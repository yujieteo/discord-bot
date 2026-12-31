from __future__ import annotations

import contextlib
import ctypes
import math
import sys
import threading
import time
from array import array
from collections import deque
from collections.abc import Callable
from typing import Protocol, override, runtime_checkable

import discord
from discord.enums import SpeakingState
from discord.player import AudioPlayer

from friendbot import fast, kokoro_audio

FRAME_BYTES = kokoro_audio.VOICE_FRAME_BYTES
SAMPLES_PER_CHANNEL = FRAME_BYTES // 4
SILENCE_FRAME = b"\x00" * FRAME_BYTES
MASTER_CEILING = 26600.0
TRUE_PEAK_FAST_THRESHOLD = 24500
OPUS_PASSTHROUGH_GAIN_TOLERANCE_DB = 1.0
OPUS_MUSIC_MIN_BITRATE_KBPS = 192
OPUS_HISTORY_FRAMES = 5
FADE_TAIL_SAMPLES = 288
NONBLOCKING_BUFFER_FRAMES = 25

_COS_RAMP_LUT: tuple[float, ...] = tuple(
    0.5 * (1.0 - math.cos(math.pi * s / SAMPLES_PER_CHANNEL))
    for s in range(SAMPLES_PER_CHANNEL)
)
_FADE_TAIL_LUT: tuple[float, ...] = tuple(
    0.5 * (1.0 + math.cos(math.pi * (s + 1) / FADE_TAIL_SAMPLES))
    for s in range(FADE_TAIL_SAMPLES)
)
_SPEECH_FADE_IN_SAMPLES = 96
_SPEECH_FADE_IN_LUT: tuple[float, ...] = tuple(
    0.5 * (1.0 - math.cos(math.pi * s / _SPEECH_FADE_IN_SAMPLES))
    for s in range(_SPEECH_FADE_IN_SAMPLES)
)
_COS_RAMP_LUT_F32: array[float] = array("f", _COS_RAMP_LUT)
_SPEECH_FADE_IN_LUT_F32: array[float] = array("f", _SPEECH_FADE_IN_LUT)

_OPUS_GET_BITRATE = 4003
_OPUS_SET_VBR = 4006
_OPUS_GET_VBR = 4007
_OPUS_GET_BANDWIDTH = 4009
_OPUS_SET_COMPLEXITY = 4010
_OPUS_GET_COMPLEXITY = 4011
_OPUS_GET_INBAND_FEC = 4013
_OPUS_GET_PACKET_LOSS_PERC = 4015
_OPUS_SET_VBR_CONSTRAINT = 4020
_OPUS_GET_VBR_CONSTRAINT = 4021
_OPUS_GET_SIGNAL = 4025
_DEFAULT_SPIN_MARGIN_S = 0.0015 if sys.platform.startswith("linux") else 0.008


@runtime_checkable
class _NoWaitAudioSource(Protocol):
    def read_nowait(self) -> tuple[bytes, bool]: ...


def _pad_frame(chunk: bytes) -> bytes:
    if len(chunk) == FRAME_BYTES:
        return chunk
    if len(chunk) > FRAME_BYTES:
        return chunk[:FRAME_BYTES]
    return chunk + b"\x00" * (FRAME_BYTES - len(chunk))


def _bytes_to_pcm16(chunk: bytes) -> array[int]:
    samps = array("h")
    samps.frombytes(_pad_frame(chunk))
    if sys.byteorder != "little":
        samps.byteswap()
    return samps


def _pcm16_to_bytes(samps: array[int]) -> bytes:
    if sys.byteorder != "little":
        out = array("h", samps)
        out.byteswap()
        return out.tobytes()
    return samps.tobytes()


def _clamp_sample(val: float, ceiling: float) -> int:
    if val > ceiling:
        return round(ceiling)
    if val < -ceiling:
        return round(-ceiling)
    return round(val)


class _MasterStereoLimiter:
    """Stereo-linked true-peak-aware envelope limiter for the VoiceMixer bus."""

    def __init__(self, ceiling: float = MASTER_CEILING) -> None:
        self.ceiling = ceiling
        self._gain = 1.0
        self._attack = math.exp(-1.0 / (48000 * 0.0005))
        self._release = math.exp(-1.0 / (48000 * 0.045))
        self._hist_l = (0.0, 0.0)
        self._hist_r = (0.0, 0.0)
        self._native_state: array[float] = array("d", [1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.engaged_frames = 0

    @staticmethod
    def _cubic_peak_4x(y0: float, y1: float, y2: float, y3: float) -> float:
        """Estimate 4x oversampled inter-sample peak between y1 and y2."""
        p25 = abs(-0.0703125 * y0 + 0.8671875 * y1 + 0.2265625 * y2 - 0.0234375 * y3)
        p50 = abs(-0.0625 * y0 + 0.5625 * y1 + 0.5625 * y2 - 0.0625 * y3)
        p75 = abs(-0.0234375 * y0 + 0.2265625 * y1 + 0.8671875 * y2 - 0.0703125 * y3)
        m = p25 if p25 > p50 else p50
        return p75 if p75 > m else m

    def _sync_to_native_state(self) -> array[float]:
        st = self._native_state
        st[0] = self._gain
        st[1], st[2] = self._hist_l
        st[3], st[4] = self._hist_r
        st[5] = 0.0
        return st

    def _sync_from_native_state(self, st: array[float]) -> None:
        self._gain = float(st[0])
        self._hist_l = (float(st[1]), float(st[2]))
        self._hist_r = (float(st[3]), float(st[4]))
        if st[5] > 0.5:
            self.engaged_frames += 1

    def mix_and_limit_native(
        self,
        speech_padded: bytes | None,
        music_padded: bytes | None,
        start_gain: float,
        end_gain: float,
        speech_gain: float,
        fade_in_samples: int,
    ) -> bytes | None:
        st = self._sync_to_native_state()
        fused = fast.mix_and_limit_frame(
            speech_padded,
            music_padded,
            SAMPLES_PER_CHANNEL,
            start_gain,
            end_gain,
            speech_gain,
            fade_in_samples,
            _COS_RAMP_LUT_F32,
            _SPEECH_FADE_IN_LUT_F32,
            self.ceiling,
            self._attack,
            self._release,
            st,
        )
        if fused is not None:
            self._sync_from_native_state(st)
        return fused

    def _process_stereo_python(self, buf: list[float]) -> array[int]:
        ceiling = self.ceiling
        tp_guard = ceiling * 0.82
        g = self._gain
        att = self._attack
        rel = self._release
        n = len(buf)
        out = array("h", (0,)) * n
        engaged = False
        hl0, hl1 = self._hist_l
        hr0, hr1 = self._hist_r
        for i in range(0, n, 2):
            l_val = buf[i]
            r_val = buf[i + 1]
            peak = max(abs(l_val), abs(r_val))
            if peak > tp_guard and i + 3 < n:
                tp_l = self._cubic_peak_4x(hl0, hl1, l_val, buf[i + 2])
                tp_r = self._cubic_peak_4x(hr0, hr1, r_val, buf[i + 3])
                peak = max(peak, tp_l, tp_r)
            hl0, hl1 = hl1, l_val
            hr0, hr1 = hr1, r_val
            desired = ceiling / peak if peak > ceiling else 1.0
            if desired < g:
                engaged = True
                g = att * g + (1.0 - att) * desired
            else:
                g = rel * g + (1.0 - rel) * desired
            out[i] = _clamp_sample(l_val * g, ceiling)
            out[i + 1] = _clamp_sample(r_val * g, ceiling)
        self._hist_l = (hl0, hl1)
        self._hist_r = (hr0, hr1)
        self._gain = g
        if engaged:
            self.engaged_frames += 1
        return out

    def process_stereo_floats(self, buf: list[float]) -> array[int]:
        st = self._sync_to_native_state()
        native_out = fast.limiter_process_stereo(
            buf, self.ceiling, self._attack, self._release, st
        )
        if native_out is not None:
            self._sync_from_native_state(st)
            return native_out
        return self._process_stereo_python(buf)


class NonBlockingAudioSource(discord.AudioSource):
    """Decouples a blocking AudioSource into a non-blocking ring buffer."""

    def __init__(
        self,
        inner: discord.AudioSource,
        *,
        max_frames: int = NONBLOCKING_BUFFER_FRAMES,
    ) -> None:
        self.inner = inner
        self._is_opus = bool(inner.is_opus())
        self._cond = threading.Condition()
        self._buf: deque[bytes] = deque()
        self._max_frames = max(2, max_frames)
        self._eof = False
        self._closed = False
        self.underruns = 0
        self.first_frame_at: float | None = None
        self._thread = threading.Thread(
            target=self._pump, name="voice-mixer-reader", daemon=True
        )
        self._thread.start()

    def _wait_for_slot(self) -> bool:
        with self._cond:
            while len(self._buf) >= self._max_frames and not self._closed:
                self._cond.wait(timeout=0.05)
            return not self._closed

    def _read_inner_frame(self) -> bytes:
        try:
            return self.inner.read()
        except (OSError, RuntimeError, ValueError, discord.ClientException):
            return b""

    def _pump(self) -> None:
        try:
            while self._wait_for_slot():
                frame = self._read_inner_frame()
                if not frame:
                    with self._cond:
                        self._eof = True
                        self._cond.notify_all()
                    return
                stored = frame if self._is_opus else _pad_frame(frame)
                with self._cond:
                    if self._closed:
                        return
                    if self.first_frame_at is None:
                        self.first_frame_at = time.perf_counter()
                    self._buf.append(stored)
                    self._cond.notify_all()
        finally:
            with contextlib.suppress(Exception):
                self.inner.cleanup()

    def wait_preroll(self, min_frames: int = 3, timeout: float = 0.25) -> int:
        """Block briefly until ``min_frames`` are buffered or timeout/EOF occurs."""
        target = max(1, min(min_frames, self._max_frames))
        deadline = time.monotonic() + max(0.0, timeout)
        with self._cond:
            while len(self._buf) < target and not self._eof and not self._closed:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                self._cond.wait(timeout=rem)
            return len(self._buf)

    def read_nowait(self) -> tuple[bytes, bool]:
        """Return ``(frame, is_eof)`` immediately without blocking."""
        with self._cond:
            if self._buf:
                frame = self._buf.popleft()
                self._cond.notify()
                return frame, False
            if self._eof or self._closed:
                return b"", True
            self.underruns += 1
            return b"", False

    @override
    def read(self) -> bytes:
        with self._cond:
            while not self._buf and not self._eof and not self._closed:
                self._cond.wait(timeout=0.1)
            if self._buf:
                frame = self._buf.popleft()
                self._cond.notify()
                return frame
            return b""

    @override
    def is_opus(self) -> bool:
        return self._is_opus

    @override
    def cleanup(self) -> None:
        with self._cond:
            self._closed = True
            self._eof = True
            self._buf.clear()
            self._cond.notify_all()
        with contextlib.suppress(Exception):
            self.inner.cleanup()


def _safe_cleanup(source: discord.AudioSource) -> None:
    with contextlib.suppress(Exception):
        source.cleanup()


def _cleanup_async(
    source: discord.AudioSource | None,
    on_done: Callable[[], object] | None,
    *,
    async_cleanup: bool,
) -> None:
    if source is not None:
        if async_cleanup:
            threading.Thread(
                target=_safe_cleanup,
                args=(source,),
                name="voice-mixer-cleanup",
                daemon=True,
            ).start()
        else:
            _safe_cleanup(source)
    if on_done is not None:
        with contextlib.suppress(Exception):
            on_done()


def _is_blocking_source(source: discord.AudioSource) -> bool:
    return isinstance(source, (NonBlockingAudioSource, discord.FFmpegAudio))


def _pull_frame(source: discord.AudioSource) -> tuple[bytes, bool]:
    """Read one frame cleanly using ``read_nowait()`` when available."""
    if isinstance(source, _NoWaitAudioSource):
        return source.read_nowait()
    try:
        frame = source.read()
    except (OSError, RuntimeError, ValueError, discord.ClientException):
        return b"", True
    return (frame, False) if frame else (b"", True)


def read_opus_encoder_ctls(encoder: object) -> dict[str, int]:
    """Read actual libopus encoder CTL state directly from libopus."""
    state = getattr(encoder, "_state", None)
    lib = getattr(discord.opus, "_lib", None)
    if state is None or lib is None:
        return {}
    out: dict[str, int] = {}
    for name, req in (
        ("bitrate", _OPUS_GET_BITRATE),
        ("vbr", _OPUS_GET_VBR),
        ("vbr_constraint", _OPUS_GET_VBR_CONSTRAINT),
        ("bandwidth", _OPUS_GET_BANDWIDTH),
        ("complexity", _OPUS_GET_COMPLEXITY),
        ("inband_fec", _OPUS_GET_INBAND_FEC),
        ("packet_loss_perc", _OPUS_GET_PACKET_LOSS_PERC),
        ("signal", _OPUS_GET_SIGNAL),
    ):
        val = ctypes.c_int32(0)
        with contextlib.suppress(Exception):
            lib.opus_encoder_ctl(state, req, ctypes.byref(val))
            out[name] = int(val.value)
    return out


def _channel_target_bitrate_kbps(vc: discord.VoiceClient) -> int:
    """Return transparent music Opus bitrate (min 192 kbps, up to 384 kbps)."""
    ch = getattr(vc, "channel", None)
    ch_bps = getattr(ch, "bitrate", 0)
    if isinstance(ch_bps, int) and ch_bps > 0:
        return max(OPUS_MUSIC_MIN_BITRATE_KBPS, min(384, ch_bps // 1000))
    return OPUS_MUSIC_MIN_BITRATE_KBPS


def passthrough_tolerance_db_for_bitrate(_vc_kbps: int) -> float:
    """Return bit-exact Opus passthrough deadband (±1.0 LU around music target)."""
    return OPUS_PASSTHROUGH_GAIN_TOLERANCE_DB


def _call_encoder_setter(encoder: object, attr: str, value: object) -> None:
    setter = getattr(encoder, attr, None)
    if callable(setter):
        with contextlib.suppress(Exception):
            setter(value)


def _sync_opus_signal_type(vc: discord.VoiceClient, *, music_active: bool) -> None:
    """Dynamically tune Opus encoder CTLs for crisp music vs. resilient voice."""
    encoder = getattr(vc, "encoder", None)
    if encoder is None:
        return
    _call_encoder_setter(
        encoder, "set_signal_type", "music" if music_active else "voice"
    )
    _call_encoder_setter(encoder, "set_bandwidth", "full")
    _call_encoder_setter(encoder, "set_fec", not music_active)
    _call_encoder_setter(
        encoder, "set_expected_packet_loss_percent", 0.0 if music_active else 0.10
    )
    if music_active:
        _call_encoder_setter(encoder, "set_bitrate", _channel_target_bitrate_kbps(vc))
    state = getattr(encoder, "_state", None)
    lib = getattr(discord.opus, "_lib", None)
    if state is not None and lib is not None and not isinstance(state, type):
        with contextlib.suppress(Exception):
            lib.opus_encoder_ctl(state, _OPUS_SET_VBR, 1)
            lib.opus_encoder_ctl(
                state, _OPUS_SET_VBR_CONSTRAINT, 0 if music_active else 1
            )
            lib.opus_encoder_ctl(state, _OPUS_SET_COMPLEXITY, 10)


def _sleep_until(
    deadline: float, *, spin_margin_s: float = _DEFAULT_SPIN_MARGIN_S
) -> None:
    """Hybrid coarse-sleep + sched_yield wait to defeat OS timer coalescing."""
    rem = deadline - time.perf_counter()
    if rem > spin_margin_s:
        time.sleep(rem - spin_margin_s)
    while time.perf_counter() < deadline:
        time.sleep(0)


class _OpusMusicDecoder:
    def __init__(self) -> None:
        self.decoder: discord.opus.Decoder | None = None
        self.primed = False
        self.in_passthrough = False
        self.history: deque[bytes] = deque(maxlen=OPUS_HISTORY_FRAMES)

    def reset(self) -> None:
        self.decoder = None
        self.primed = False
        self.in_passthrough = False
        self.history.clear()

    def record_passthrough(self, pkt: bytes) -> None:
        self.history.append(pkt)
        self.in_passthrough = True
        self.primed = False

    def decode(
        self, pkt: bytes, encode_primer: Callable[[bytes], object] | None
    ) -> bytes:
        if self.decoder is None:
            self.decoder = discord.opus.Decoder()
            self.primed = False
        if not self.primed:
            last_primed = b""
            for hist_pkt in self.history:
                with contextlib.suppress(Exception):
                    last_primed = self.decoder.decode(hist_pkt, fec=False)
            self.primed = True
            if self.in_passthrough and last_primed and encode_primer is not None:
                with contextlib.suppress(Exception):
                    encode_primer(_pad_frame(last_primed))
        self.in_passthrough = False
        self.history.append(pkt)
        try:
            pcm = self.decoder.decode(pkt, fec=False)
        except (OSError, RuntimeError, ValueError, discord.opus.OpusError):
            return SILENCE_FRAME
        return _pad_frame(pcm)


class PrecisionAudioPlayer(AudioPlayer):
    """AudioPlayer with hybrid pacing (<1 ms p99 jitter vs ~9 ms stock sleep)."""

    def _handle_empty_frame(self) -> None:
        if self._current_error is None:
            source_error = getattr(self.source, "_current_error", None)
            if source_error:
                self._current_error = source_error
        self.stop()

    def _ensure_client_connected(self) -> bool:
        client = self.client
        if client.is_connected():
            return True
        connected = client.wait_until_connected(client.timeout)
        if self._end.is_set() or not connected:
            return False
        self._speak(SpeakingState.voice)
        self.loops = 0
        self._start = time.perf_counter()
        return True

    @override
    def _do_run(self) -> None:
        self.loops = 0
        self._start = time.perf_counter()
        client = self.client
        play_audio = client.send_audio_packet
        self._speak(SpeakingState.voice)

        while not self._end.is_set():
            if not self._resumed.is_set():
                self.send_silence()
                self._resumed.wait()
                self.loops = 0
                self._start = time.perf_counter()
                continue

            data = self.source.read()
            if not data:
                self._handle_empty_frame()
                break
            is_opus = self.source.is_opus()
            if not self._ensure_client_connected():
                return
            if self.loops > 0:
                _sleep_until(self._start + self.DELAY * self.loops)
            play_audio(data, encode=not is_opus)
            self.loops += 1

        if client.is_connected():
            self.send_silence()
