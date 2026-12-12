from __future__ import annotations

import asyncio
import contextlib
import ctypes
import math
import struct
import sys
import threading
import time
from array import array
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, override

import discord
from discord.enums import SpeakingState
from discord.player import AudioPlayer

try:
    import audioop as _audioop
except ImportError:  # pragma: no cover - audioop-lts is installed in Nix devShell
    _audioop = None  # type: ignore[assignment]

from friendbot import fast, kokoro_audio

FRAME_BYTES = kokoro_audio.VOICE_FRAME_BYTES
SAMPLES_PER_CHANNEL = FRAME_BYTES // 4  # 960 stereo sample pairs (20 ms @ 48 kHz)
SILENCE_FRAME = b"\x00" * FRAME_BYTES
DEFAULT_MUSIC_VOLUME = 0.86
DUCK_MUSIC_VOLUME = 0.18
DUCK_RATIO = DUCK_MUSIC_VOLUME / DEFAULT_MUSIC_VOLUME  # ~-13.6 dB relative duck
DUCK_ATTACK_STEP = (
    0.25  # smooth ~60 ms duck down (per-sample interpolated across frame)
)
DUCK_RELEASE_STEP = 0.05  # smooth ~240 ms swell back up (per-sample interpolated)
DUCK_HOLD_FRAMES = 15  # 300 ms hold so music never pumps between TTS clauses
HUB_IDLE_GRACE_FRAMES = 250  # 5 s seamless handoff across rounds and songs
SPEECH_MIX_GAIN = 0.92
# -1.81 dBFS ceiling on the mixer bus keeps 4x true peak <= -1.0 dBTP even after
# lossy Opus re-encoding adds ~0.4-0.6 dB of inter-sample overshoot.
MASTER_CEILING = 26600.0
# Any 16-bit frame with sample peak <= 24500 (-2.52 dBFS) cannot exceed -1.0 dBTP
# under 4x oversampled reconstruction, allowing zero-allocation C fast paths.
TRUE_PEAK_FAST_THRESHOLD = 24500
OPUS_PASSTHROUGH_GAIN_TOLERANCE_DB = 1.0
OPUS_MUSIC_MIN_BITRATE_KBPS = 192
OPUS_HISTORY_FRAMES = 5
FADE_TAIL_SAMPLES = 288  # 6 ms raised-cosine de-click tail on mid-speech skip/cut
NONBLOCKING_BUFFER_FRAMES = 25  # 500 ms producer ring buffer for blocking sources
KARAOKE_BACKING_GAIN = 0.80
KARAOKE_BACKING_POCKET_GAIN = 0.72  # ~0.9 dB gentle vocal pocket (well under 3 dB)
KARAOKE_VOCAL_GAIN = 0.92
CLOCK_HEARTBEAT_FRAMES = 10  # 200 ms clock anchor callback interval

# Precomputed raised-cosine LUTs (avoid 960 math.cos() calls per 20 ms frame)
_COS_RAMP_LUT: tuple[float, ...] = tuple(
    0.5 * (1.0 - math.cos(math.pi * s / SAMPLES_PER_CHANNEL))
    for s in range(SAMPLES_PER_CHANNEL)
)
_FADE_TAIL_LUT: tuple[float, ...] = tuple(
    0.5 * (1.0 + math.cos(math.pi * (s + 1) / FADE_TAIL_SAMPLES))
    for s in range(FADE_TAIL_SAMPLES)
)
_SPEECH_FADE_IN_SAMPLES = 96  # 2 ms onset ramp
_SPEECH_FADE_IN_LUT: tuple[float, ...] = tuple(
    0.5 * (1.0 - math.cos(math.pi * s / _SPEECH_FADE_IN_SAMPLES))
    for s in range(_SPEECH_FADE_IN_SAMPLES)
)
_COS_RAMP_LUT_F32: array[float] = array("f", _COS_RAMP_LUT)
_SPEECH_FADE_IN_LUT_F32: array[float] = array("f", _SPEECH_FADE_IN_LUT)

# libopus CTL request numbers (opus_defines.h)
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


@dataclass(frozen=True)
class MixerClockSnapshot:
    music_frames: int
    monotonic_ms: float
    paused: bool
    has_music: bool
    karaoke_active: bool
    karaoke_muted: bool


@dataclass(frozen=True)
class _KaraokeClip:
    clip_id: int
    start_frame: int
    pcm48: bytes
    frame_count: int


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


class _MasterStereoLimiter:
    """Stereo-linked true-peak-aware envelope limiter for the VoiceMixer bus."""

    def __init__(self, ceiling: float = MASTER_CEILING) -> None:
        self.ceiling = ceiling
        self._gain = 1.0
        self._attack = math.exp(-1.0 / (48000 * 0.0005))  # 0.5 ms fast attack
        self._release = math.exp(-1.0 / (48000 * 0.045))  # 45 ms transparent release
        # 2-sample history per channel for 4x Catmull-Rom inter-sample peak checks
        self._hist_l = (0.0, 0.0)
        self._hist_r = (0.0, 0.0)
        self._native_state: array[float] = array("d", [1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.engaged_frames = 0

    @staticmethod
    def _cubic_peak_4x(y0: float, y1: float, y2: float, y3: float) -> float:
        """Estimate 4x oversampled inter-sample peak between y1 and y2."""
        # Catmull-Rom weights for t in (0.25, 0.50, 0.75)
        p25 = abs(-0.0703125 * y0 + 0.8671875 * y1 + 0.2265625 * y2 - 0.0234375 * y3)
        p50 = abs(-0.0625 * y0 + 0.5625 * y1 + 0.5625 * y2 - 0.0625 * y3)
        p75 = abs(-0.0234375 * y0 + 0.2265625 * y1 + 0.8671875 * y2 - 0.0703125 * y3)
        m = p25 if p25 > p50 else p50
        return p75 if p75 > m else m

    def process_stereo_floats(self, buf: list[float]) -> array[int]:
        ceiling = self.ceiling
        st = self._native_state
        st[0] = self._gain
        st[1], st[2] = self._hist_l
        st[3], st[4] = self._hist_r
        st[5] = 0.0
        native_out = fast.limiter_process_stereo(
            buf, ceiling, self._attack, self._release, st
        )
        if native_out is not None:
            self._gain = float(st[0])
            self._hist_l = (float(st[1]), float(st[2]))
            self._hist_r = (float(st[3]), float(st[4]))
            if st[5] > 0.5:
                self.engaged_frames += 1
            return native_out
        tp_guard = ceiling * 0.82
        g = self._gain
        att = self._attack
        rel = self._release
        n = len(buf)
        out = array("h", (0,)) * n
        engaged = False
        hl0, hl1 = self._hist_l
        hr0, hr1 = self._hist_r
        # Stereo-linked peak detection with 4x inter-sample peak guard near ceiling
        for i in range(0, n, 2):
            l_val = buf[i]
            r_val = buf[i + 1]
            al = abs(l_val)
            ar = abs(r_val)
            peak = al if al >= ar else ar
            if peak > tp_guard and i + 3 < n:
                tp_l = self._cubic_peak_4x(hl0, hl1, l_val, buf[i + 2])
                tp_r = self._cubic_peak_4x(hr0, hr1, r_val, buf[i + 3])
                tp = tp_l if tp_l >= tp_r else tp_r
                if tp > peak:
                    peak = tp
            hl0, hl1 = hl1, l_val
            hr0, hr1 = hr1, r_val
            desired = ceiling / peak if peak > ceiling else 1.0
            if desired < g:
                engaged = True
                g = att * g + (1.0 - att) * desired
            else:
                g = rel * g + (1.0 - rel) * desired
            sl = l_val * g
            sr = r_val * g
            if sl > ceiling:
                sl = ceiling
            elif sl < -ceiling:
                sl = -ceiling
            if sr > ceiling:
                sr = ceiling
            elif sr < -ceiling:
                sr = -ceiling
            out[i] = round(sl)
            out[i + 1] = round(sr)
        self._hist_l = (hl0, hl1)
        self._hist_r = (hr0, hr1)
        self._gain = g
        if engaged:
            self.engaged_frames += 1
        return out


class NonBlockingAudioSource(discord.AudioSource):
    """Decouples a blocking AudioSource (PCM or Opus) into a non-blocking ring buffer.

    A background daemon thread reads 20 ms frames from ``inner`` into a bounded
    deque so ``VoiceMixer.read()`` never stalls the 20 ms AudioPlayer thread.
    """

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

    def _pump(self) -> None:
        try:
            while True:
                with self._cond:
                    while len(self._buf) >= self._max_frames and not self._closed:
                        self._cond.wait(timeout=0.05)
                    if self._closed:
                        return
                try:
                    frame = self.inner.read()
                except Exception:
                    frame = b""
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


def _safe_cleanup(source: discord.AudioSource) -> None:
    with contextlib.suppress(Exception):
        source.cleanup()


def _is_blocking_source(source: discord.AudioSource) -> bool:
    return isinstance(source, (NonBlockingAudioSource, discord.FFmpegAudio))


def _pull_frame(source: discord.AudioSource) -> tuple[bytes, bool]:
    """Read one frame cleanly using ``read_nowait()`` when available."""
    nowait = getattr(source, "read_nowait", None)
    if callable(nowait):
        result = nowait()
        if isinstance(result, tuple) and len(result) == 2:
            return result[0], bool(result[1])
    try:
        frame = source.read()
    except Exception:
        return b"", True
    return (frame, False) if frame else (b"", True)


class VoiceMixer(discord.AudioSource):
    """Non-blocking dual-path (Opus passthrough + float32 PCM48) stereo mixer."""

    def __init__(self, *, idle_grace_frames: int = 0) -> None:
        self._lock = threading.Lock()
        self._music: discord.AudioSource | None = None
        self._music_done: Callable[[], object] | None = None
        self._music_paused = False
        self._music_volume = DEFAULT_MUSIC_VOLUME
        self._current_music_gain = DEFAULT_MUSIC_VOLUME
        self._music_is_opus = False
        self._music_passthrough_eligible = False
        self._last_frame_is_opus = False
        self._in_opus_passthrough = False
        self._opus_decoder: discord.opus.Decoder | None = None
        self._opus_decoder_primed = False
        self._opus_history: deque[bytes] = deque(maxlen=OPUS_HISTORY_FRAMES)
        self._encode_primer: Callable[[bytes], object] | None = None
        self._duck_hold_frames = 0
        self._music_frames = 0
        self._speech: discord.AudioSource | None = None
        self._speech_done: Callable[[], object] | None = None
        self._closed = False
        self._idle_grace_frames = max(0, idle_grace_frames)
        self._idle_remaining = 0

        # Smooth de-click fade-out state when active speech or music is cut/stalled
        self._last_speech_l: float = 0.0
        self._last_speech_r: float = 0.0
        self._speech_fade_tail: tuple[float, float] | None = None
        self._speech_fade_in_needed = False
        self._last_music_l: float = 0.0
        self._last_music_r: float = 0.0
        self._music_fade_tail: tuple[float, float] | None = None

        # Frame-locked karaoke vocal bus + sample-accurate clock callbacks
        self._karaoke_mode = False
        self._karaoke_muted = False
        self._karaoke_backing_gain = KARAOKE_BACKING_GAIN
        self._karaoke_pocket_gain = KARAOKE_BACKING_POCKET_GAIN
        self._karaoke_vocal_gain = KARAOKE_VOCAL_GAIN
        self._karaoke_clips: list[_KaraokeClip] = []
        self._karaoke_next_id = 1
        self._last_karaoke_l: float = 0.0
        self._last_karaoke_r: float = 0.0
        self._karaoke_fade_tail: tuple[float, float] | None = None
        self._clock_callback: Callable[[MixerClockSnapshot], object] | None = None
        self._unpause_callback: Callable[[], object] | None = None

        # Master bus stereo true-peak limiter (single ceiling for the whole bot)
        self._limiter = _MasterStereoLimiter(ceiling=MASTER_CEILING)

        # Real-time telemetry
        self.read_count = 0
        self.speech_underruns = 0
        self.music_underruns = 0
        self.max_read_ms = 0.0
        self.karaoke_frames_mixed = 0
        self.opus_passthrough_frames = 0
        self.pcm_mixed_frames = 0
        self.read_times_ms: deque[float] = deque(maxlen=4096)

    def set_speech(
        self,
        source: discord.AudioSource,
        on_done: Callable[[], object] | None = None,
    ) -> None:
        old: discord.AudioSource | None = None
        old_done: Callable[[], object] | None = None
        with self._lock:
            old, old_done = self._speech, self._speech_done
            if old is not None and (
                abs(self._last_speech_l) > 64.0 or abs(self._last_speech_r) > 64.0
            ):
                self._speech_fade_tail = (self._last_speech_l, self._last_speech_r)
            self._speech = source
            self._speech_done = on_done
            self._speech_fade_in_needed = True
            self._closed = False
            self._idle_remaining = self._idle_grace_frames
        _cleanup_async(
            old, old_done, async_cleanup=old is not None and _is_blocking_source(old)
        )

    def stop_speech(self) -> bool:
        old: discord.AudioSource | None = None
        old_done: Callable[[], object] | None = None
        with self._lock:
            if self._speech is None:
                return False
            old, old_done = self._speech, self._speech_done
            if abs(self._last_speech_l) > 64.0 or abs(self._last_speech_r) > 64.0:
                self._speech_fade_tail = (self._last_speech_l, self._last_speech_r)
            self._last_speech_l = 0.0
            self._last_speech_r = 0.0
            self._speech = None
            self._speech_done = None
        _cleanup_async(
            old, old_done, async_cleanup=old is not None and _is_blocking_source(old)
        )
        return True

    def set_encode_primer(self, callback: Callable[[bytes], object] | None) -> None:
        with self._lock:
            self._encode_primer = callback

    def reset_opus_flag(self) -> None:
        """Ensure is_opus() is False before VoiceClient.play() creates vc.encoder."""
        with self._lock:
            self._last_frame_is_opus = False

    def set_music(
        self,
        source: discord.AudioSource,
        on_done: Callable[[], object] | None = None,
        *,
        gain_db: float | None = None,
        passthrough_tolerance_db: float = OPUS_PASSTHROUGH_GAIN_TOLERANCE_DB,
    ) -> None:
        old: discord.AudioSource | None = None
        old_done: Callable[[], object] | None = None
        is_opus = bool(source.is_opus())
        if gain_db is None:
            target_vol = 1.0 if is_opus else DEFAULT_MUSIC_VOLUME
            passthrough_ok = is_opus
        elif is_opus and abs(gain_db) <= passthrough_tolerance_db:
            target_vol = 1.0
            passthrough_ok = True
        else:
            clamped_db = max(-18.0, min(9.0, float(gain_db)))
            target_vol = 10.0 ** (clamped_db / 20.0)
            passthrough_ok = False
        with self._lock:
            old, old_done = self._music, self._music_done
            if old is not None and (
                abs(self._last_music_l) > 64.0 or abs(self._last_music_r) > 64.0
            ):
                self._music_fade_tail = (self._last_music_l, self._last_music_r)
            self._last_music_l = 0.0
            self._last_music_r = 0.0
            self._music = source
            self._music_done = on_done
            self._music_paused = False
            self._music_frames = 0
            self._music_volume = target_vol
            self._current_music_gain = target_vol
            self._music_is_opus = is_opus
            self._music_passthrough_eligible = passthrough_ok
            self._in_opus_passthrough = False
            self._opus_decoder = None
            self._opus_decoder_primed = False
            self._opus_history.clear()
            self._closed = False
            self._idle_remaining = self._idle_grace_frames
        _cleanup_async(
            old, old_done, async_cleanup=old is not None and _is_blocking_source(old)
        )

    def stop_speech_if(self, expected: discord.AudioSource) -> bool:
        old: discord.AudioSource | None = None
        old_done: Callable[[], object] | None = None
        with self._lock:
            if self._speech is not expected:
                return False
            old, old_done = self._speech, self._speech_done
            if abs(self._last_speech_l) > 64.0 or abs(self._last_speech_r) > 64.0:
                self._speech_fade_tail = (self._last_speech_l, self._last_speech_r)
            self._last_speech_l = 0.0
            self._last_speech_r = 0.0
            self._speech = None
            self._speech_done = None
        _cleanup_async(
            old, old_done, async_cleanup=old is not None and _is_blocking_source(old)
        )
        return True

    def stop_music(self) -> bool:
        old: discord.AudioSource | None = None
        old_done: Callable[[], object] | None = None
        cb: Callable[[MixerClockSnapshot], object] | None = None
        snap: MixerClockSnapshot | None = None
        with self._lock:
            if self._music is None:
                return False
            old, old_done = self._music, self._music_done
            if abs(self._last_music_l) > 64.0 or abs(self._last_music_r) > 64.0:
                self._music_fade_tail = (self._last_music_l, self._last_music_r)
            self._last_music_l = 0.0
            self._last_music_r = 0.0
            self._music = None
            self._music_done = None
            self._music_paused = False
            self._music_is_opus = False
            self._music_passthrough_eligible = False
            self._in_opus_passthrough = False
            self._opus_decoder = None
            self._opus_decoder_primed = False
            self._opus_history.clear()
            self._karaoke_clips.clear()
            self._karaoke_mode = False
            cb = self._clock_callback
            if cb is not None:
                snap = self._snapshot_locked()
        _cleanup_async(
            old, old_done, async_cleanup=old is not None and _is_blocking_source(old)
        )
        if cb is not None and snap is not None:
            with contextlib.suppress(Exception):
                cb(snap)
        return True

    def stop_music_if(self, expected: discord.AudioSource) -> bool:
        old: discord.AudioSource | None = None
        old_done: Callable[[], object] | None = None
        with self._lock:
            if self._music is not expected:
                return False
            old, old_done = self._music, self._music_done
            if abs(self._last_music_l) > 64.0 or abs(self._last_music_r) > 64.0:
                self._music_fade_tail = (self._last_music_l, self._last_music_r)
            self._last_music_l = 0.0
            self._last_music_r = 0.0
            self._music = None
            self._music_done = None
            self._music_paused = False
            self._music_is_opus = False
            self._music_passthrough_eligible = False
            self._in_opus_passthrough = False
            self._opus_decoder = None
            self._opus_decoder_primed = False
            self._opus_history.clear()
        _cleanup_async(
            old, old_done, async_cleanup=old is not None and _is_blocking_source(old)
        )
        return True

    def toggle_music_pause(self) -> bool | None:
        cb: Callable[[MixerClockSnapshot], object] | None = None
        snap: MixerClockSnapshot | None = None
        unpause_cb: Callable[[], object] | None = None
        with self._lock:
            if self._music is None:
                return None
            self._music_paused = not self._music_paused
            paused = self._music_paused
            if paused and (
                abs(self._last_karaoke_l) > 64.0 or abs(self._last_karaoke_r) > 64.0
            ):
                self._karaoke_fade_tail = (self._last_karaoke_l, self._last_karaoke_r)
                self._last_karaoke_l = 0.0
                self._last_karaoke_r = 0.0
            if not paused:
                unpause_cb = self._unpause_callback
            cb = self._clock_callback
            if cb is not None:
                snap = self._snapshot_locked()
        if unpause_cb is not None:
            with contextlib.suppress(Exception):
                unpause_cb()
        if cb is not None and snap is not None:
            with contextlib.suppress(Exception):
                cb(snap)
        return paused

    def set_music_paused(self, *, paused: bool) -> bool:
        cb: Callable[[MixerClockSnapshot], object] | None = None
        snap: MixerClockSnapshot | None = None
        unpause_cb: Callable[[], object] | None = None
        with self._lock:
            if self._music is None:
                return False
            self._music_paused = paused
            if paused and (
                abs(self._last_karaoke_l) > 64.0 or abs(self._last_karaoke_r) > 64.0
            ):
                self._karaoke_fade_tail = (self._last_karaoke_l, self._last_karaoke_r)
                self._last_karaoke_l = 0.0
                self._last_karaoke_r = 0.0
            if not paused:
                unpause_cb = self._unpause_callback
            cb = self._clock_callback
            if cb is not None:
                snap = self._snapshot_locked()
        if unpause_cb is not None:
            with contextlib.suppress(Exception):
                unpause_cb()
        if cb is not None and snap is not None:
            with contextlib.suppress(Exception):
                cb(snap)
        return True

    def set_karaoke_mode(
        self,
        enabled: bool,
        *,
        backing_gain: float = KARAOKE_BACKING_GAIN,
        vocal_gain: float = KARAOKE_VOCAL_GAIN,
        pocket_gain: float = KARAOKE_BACKING_POCKET_GAIN,
    ) -> None:
        cb: Callable[[MixerClockSnapshot], object] | None = None
        snap: MixerClockSnapshot | None = None
        with self._lock:
            self._karaoke_mode = enabled
            self._karaoke_backing_gain = max(0.0, min(1.2, backing_gain))
            self._karaoke_vocal_gain = max(0.0, min(1.5, vocal_gain))
            self._karaoke_pocket_gain = max(
                0.0, min(self._karaoke_backing_gain, pocket_gain)
            )
            if enabled:
                self._current_music_gain = self._karaoke_backing_gain
            else:
                self._karaoke_clips.clear()
                self._karaoke_muted = False
            cb = self._clock_callback
            if cb is not None:
                snap = self._snapshot_locked()
        if cb is not None and snap is not None:
            with contextlib.suppress(Exception):
                cb(snap)

    def set_karaoke_muted(self, muted: bool) -> None:
        cb: Callable[[MixerClockSnapshot], object] | None = None
        snap: MixerClockSnapshot | None = None
        with self._lock:
            if (
                muted
                and not self._karaoke_muted
                and (
                    abs(self._last_karaoke_l) > 64.0 or abs(self._last_karaoke_r) > 64.0
                )
            ):
                self._karaoke_fade_tail = (self._last_karaoke_l, self._last_karaoke_r)
                self._last_karaoke_l = 0.0
                self._last_karaoke_r = 0.0
            self._karaoke_muted = muted
            cb = self._clock_callback
            if cb is not None:
                snap = self._snapshot_locked()
        if cb is not None and snap is not None:
            with contextlib.suppress(Exception):
                cb(snap)

    def schedule_karaoke_clip(self, start_frame: int, pcm48_stereo: bytes) -> int:
        if not pcm48_stereo:
            return 0
        rem = len(pcm48_stereo) % FRAME_BYTES
        padded = (
            pcm48_stereo if rem == 0 else pcm48_stereo + b"\x00" * (FRAME_BYTES - rem)
        )
        frame_count = len(padded) // FRAME_BYTES
        with self._lock:
            clip_id = self._karaoke_next_id
            self._karaoke_next_id += 1
            self._karaoke_clips.append(
                _KaraokeClip(
                    clip_id=clip_id,
                    start_frame=max(0, start_frame),
                    pcm48=padded,
                    frame_count=frame_count,
                )
            )
            return clip_id

    def clear_karaoke_clips(self) -> None:
        with self._lock:
            self._karaoke_clips.clear()
            if abs(self._last_karaoke_l) > 64.0 or abs(self._last_karaoke_r) > 64.0:
                self._karaoke_fade_tail = (self._last_karaoke_l, self._last_karaoke_r)
                self._last_karaoke_l = 0.0
                self._last_karaoke_r = 0.0

    def _snapshot_locked(self) -> MixerClockSnapshot:
        return MixerClockSnapshot(
            music_frames=self._music_frames,
            monotonic_ms=time.monotonic() * 1000.0,
            paused=self._music is not None and self._music_paused,
            has_music=self._music is not None,
            karaoke_active=self._karaoke_mode,
            karaoke_muted=self._karaoke_muted,
        )

    def get_clock_snapshot(self) -> MixerClockSnapshot:
        with self._lock:
            return self._snapshot_locked()

    def set_clock_callback(
        self, callback: Callable[[MixerClockSnapshot], object] | None
    ) -> None:
        with self._lock:
            self._clock_callback = callback

    def set_unpause_callback(self, callback: Callable[[], object] | None) -> None:
        with self._lock:
            self._unpause_callback = callback

    @property
    def has_speech(self) -> bool:
        with self._lock:
            return self._speech is not None

    @property
    def has_music(self) -> bool:
        with self._lock:
            return self._music is not None

    @property
    def music_paused(self) -> bool:
        with self._lock:
            return self._music is not None and self._music_paused

    @property
    def music_frames(self) -> int:
        with self._lock:
            return self._music_frames

    @property
    def music_elapsed_seconds(self) -> float:
        return self.music_frames * 0.02

    @property
    def karaoke_active(self) -> bool:
        with self._lock:
            return self._karaoke_mode

    @property
    def karaoke_muted(self) -> bool:
        with self._lock:
            return self._karaoke_muted

    @property
    def limiter_engaged_frames(self) -> int:
        return self._limiter.engaged_frames

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._speech_fade_tail = None
            self._karaoke_fade_tail = None
            self._music_fade_tail = None
            self._last_frame_is_opus = False
            self._karaoke_clips.clear()
            self._karaoke_mode = False
        self.stop_speech()
        self.stop_music()

    def _pull_karaoke_frame_locked(self, frame_idx: int) -> list[bytes]:
        if not self._karaoke_clips:
            return []
        slices: list[bytes] = []
        keep: list[_KaraokeClip] = []
        for clip in self._karaoke_clips:
            end_frame = clip.start_frame + clip.frame_count
            if end_frame <= frame_idx:
                continue
            keep.append(clip)
            if clip.start_frame <= frame_idx and not self._karaoke_muted:
                off = (frame_idx - clip.start_frame) * FRAME_BYTES
                slices.append(clip.pcm48[off : off + FRAME_BYTES])
        self._karaoke_clips = keep
        return slices

    def _decode_opus_music_frame(self, pkt: bytes) -> bytes:
        """Decode one 20 ms Opus music packet to 48 kHz stereo s16le PCM.

        When transitioning out of bit-exact Opus passthrough, primes the libopus
        decoder with up to 5 recent packets (CELT MDCT/de-emphasis state) and
        primes the voice client's Opus encoder once to avoid a cold-start click.
        """
        if self._opus_decoder is None:
            self._opus_decoder = discord.opus.Decoder()
            self._opus_decoder_primed = False
        if not self._opus_decoder_primed:
            last_primed = b""
            for hist_pkt in self._opus_history:
                with contextlib.suppress(Exception):
                    last_primed = self._opus_decoder.decode(hist_pkt, fec=False)
            self._opus_decoder_primed = True
            if self._in_opus_passthrough and last_primed:
                primer = self._encode_primer
                if primer is not None:
                    with contextlib.suppress(Exception):
                        primer(_pad_frame(last_primed))
        self._in_opus_passthrough = False
        self._opus_history.append(pkt)
        try:
            pcm = self._opus_decoder.decode(pkt, fec=False)
        except Exception:
            return SILENCE_FRAME
        return _pad_frame(pcm)

    def _mix_frame(
        self,
        speech_frame: bytes,
        music_frame: bytes,
        start_gain: float,
        end_gain: float,
        fade_tail: tuple[float, float] | None,
        *,
        karaoke_slices: list[bytes] | None = None,
        karaoke_gain: float = KARAOKE_VOCAL_GAIN,
        karaoke_fade_tail: tuple[float, float] | None = None,
        music_fade_tail: tuple[float, float] | None = None,
    ) -> bytes:
        has_karaoke = bool(karaoke_slices)
        has_tails = (
            fade_tail is not None
            or karaoke_fade_tail is not None
            or music_fade_tail is not None
        )
        const_gain = abs(end_gain - start_gain) < 1e-6

        # Fast C path 1: clean unclipped speech alone with no fade tails
        if speech_frame and not music_frame and not has_karaoke and not has_tails:
            padded = _pad_frame(speech_frame)
            ll, rr = struct.unpack_from("<hh", padded, FRAME_BYTES - 4)
            self._last_speech_l = float(ll)
            self._last_speech_r = float(rr)
            self._last_music_l = 0.0
            self._last_music_r = 0.0
            if _audioop is not None:
                if _audioop.max(padded, 2) <= TRUE_PEAK_FAST_THRESHOLD:
                    return padded
            else:
                samps = _bytes_to_pcm16(padded)
                if max(abs(min(samps)), abs(max(samps))) <= TRUE_PEAK_FAST_THRESHOLD:
                    return padded
            samps = _bytes_to_pcm16(padded)
            floats = [float(v) for v in samps]
            return _pcm16_to_bytes(self._limiter.process_stereo_floats(floats))

        # Fast C path 2: solo music at constant static gain (no ramp, no tails)
        if (
            music_frame
            and not speech_frame
            and not has_karaoke
            and not has_tails
            and const_gain
            and _audioop is not None
        ):
            padded_m = _pad_frame(music_frame)
            raw_peak = _audioop.max(padded_m, 2)
            if raw_peak * start_gain <= TRUE_PEAK_FAST_THRESHOLD:
                scaled = (
                    padded_m
                    if abs(start_gain - 1.0) < 1e-6
                    else _audioop.mul(padded_m, 2, start_gain)
                )
                ml, mr = struct.unpack_from("<hh", scaled, FRAME_BYTES - 4)
                self._last_music_l = float(ml)
                self._last_music_r = float(mr)
                self._last_speech_l = 0.0
                self._last_speech_r = 0.0
                return scaled

        # Fast C path 3: steady-state music + speech mix (no ramp/onset/tails)
        if (
            music_frame
            and speech_frame
            and not has_karaoke
            and not has_tails
            and const_gain
            and not self._speech_fade_in_needed
            and _audioop is not None
        ):
            padded_m = _pad_frame(music_frame)
            padded_s = _pad_frame(speech_frame)
            mu_peak = _audioop.max(padded_m, 2)
            sp_peak = _audioop.max(padded_s, 2)
            if (
                mu_peak * start_gain + sp_peak * SPEECH_MIX_GAIN
                <= TRUE_PEAK_FAST_THRESHOLD
            ):
                scaled_m = (
                    padded_m
                    if abs(start_gain - 1.0) < 1e-6
                    else _audioop.mul(padded_m, 2, start_gain)
                )
                scaled_s = _audioop.mul(padded_s, 2, SPEECH_MIX_GAIN)
                ml, mr = struct.unpack_from("<hh", scaled_m, FRAME_BYTES - 4)
                sl, sr = struct.unpack_from("<hh", padded_s, FRAME_BYTES - 4)
                self._last_music_l = float(ml)
                self._last_music_r = float(mr)
                self._last_speech_l = float(sl)
                self._last_speech_r = float(sr)
                return _audioop.add(scaled_m, scaled_s, 2)

        # Fast C path 4: smooth 16-slice (1.25 ms/slice) audioop gain ramp
        # when below true-peak ceiling (avoids Python loops on ducking ramps)
        if (
            music_frame
            and not has_karaoke
            and not has_tails
            and not self._speech_fade_in_needed
            and not const_gain
            and _audioop is not None
        ):
            padded_m = _pad_frame(music_frame)
            max_mg = start_gain if start_gain >= end_gain else end_gain
            mu_peak = _audioop.max(padded_m, 2)
            padded_s = _pad_frame(speech_frame) if speech_frame else b""
            sp_peak = _audioop.max(padded_s, 2) if padded_s else 0
            if mu_peak * max_mg + sp_peak * SPEECH_MIX_GAIN <= TRUE_PEAK_FAST_THRESHOLD:
                # 16 slices of 60 stereo pairs (1.25 ms each) along raised cosine
                slice_bytes = FRAME_BYTES // 16
                gain_delta = end_gain - start_gain
                out_parts: list[bytes] = []
                ramp_lut = _COS_RAMP_LUT
                for k in range(16):
                    off = k * slice_bytes
                    mid_s = k * 60 + 30
                    mg = start_gain + gain_delta * ramp_lut[mid_s]
                    m_seg = _audioop.mul(padded_m[off : off + slice_bytes], 2, mg)
                    if padded_s:
                        s_seg = _audioop.mul(
                            padded_s[off : off + slice_bytes], 2, SPEECH_MIX_GAIN
                        )
                        out_parts.append(_audioop.add(m_seg, s_seg, 2))
                    else:
                        out_parts.append(m_seg)
                out_bytes = b"".join(out_parts)
                ml, mr = struct.unpack_from("<hh", padded_m, FRAME_BYTES - 4)
                self._last_music_l = float(ml) * end_gain
                self._last_music_r = float(mr) * end_gain
                if padded_s:
                    sl, sr = struct.unpack_from("<hh", padded_s, FRAME_BYTES - 4)
                    self._last_speech_l = float(sl)
                    self._last_speech_r = float(sr)
                else:
                    self._last_speech_l = 0.0
                    self._last_speech_r = 0.0
                return out_bytes

        # Fast C path 5: fused bytes->bytes mix + cosine ramp + onset fade + 4x limiter
        # Covers hot frames, onset fades, and ducking ramps with zero list[float] allocs
        if not has_karaoke and not has_tails and fast.is_available():
            padded_s = _pad_frame(speech_frame) if speech_frame else None
            padded_m = _pad_frame(music_frame) if music_frame else None
            if padded_s is not None:
                sl, sr = struct.unpack_from("<hh", padded_s, FRAME_BYTES - 4)
                self._last_speech_l = float(sl)
                self._last_speech_r = float(sr)
            else:
                self._last_speech_l = 0.0
                self._last_speech_r = 0.0
            if padded_m is not None:
                ml, mr = struct.unpack_from("<hh", padded_m, FRAME_BYTES - 4)
                self._last_music_l = float(ml) * end_gain
                self._last_music_r = float(mr) * end_gain
            else:
                self._last_music_l = 0.0
                self._last_music_r = 0.0
            sp_gain = (
                SPEECH_MIX_GAIN
                if (padded_s is not None and padded_m is not None)
                else 1.0
            )
            fade_in_n = (
                _SPEECH_FADE_IN_SAMPLES
                if (padded_s is not None and self._speech_fade_in_needed)
                else 0
            )
            if padded_s is not None:
                self._speech_fade_in_needed = False
            lim = self._limiter
            st = lim._native_state
            st[0] = lim._gain
            st[1], st[2] = lim._hist_l
            st[3], st[4] = lim._hist_r
            st[5] = 0.0
            fused = fast.mix_and_limit_frame(
                padded_s,
                padded_m,
                SAMPLES_PER_CHANNEL,
                start_gain,
                end_gain,
                sp_gain,
                fade_in_n,
                _COS_RAMP_LUT_F32,
                _SPEECH_FADE_IN_LUT_F32,
                lim.ceiling,
                lim._attack,
                lim._release,
                st,
            )
            if fused is not None:
                lim._gain = float(st[0])
                lim._hist_l = (float(st[1]), float(st[2]))
                lim._hist_r = (float(st[3]), float(st[4]))
                if st[5] > 0.5:
                    lim.engaged_frames += 1
                return fused

        sp_samps = _bytes_to_pcm16(speech_frame) if speech_frame else None
        mu_samps = _bytes_to_pcm16(music_frame) if music_frame else None

        if sp_samps is not None:
            self._last_speech_l = float(sp_samps[-2])
            self._last_speech_r = float(sp_samps[-1])
        else:
            self._last_speech_l = 0.0
            self._last_speech_r = 0.0

        if mu_samps is not None:
            self._last_music_l = float(mu_samps[-2]) * end_gain
            self._last_music_r = float(mu_samps[-1]) * end_gain
        else:
            self._last_music_l = 0.0
            self._last_music_r = 0.0

        n_pairs = SAMPLES_PER_CHANNEL
        mixed = [0.0] * (n_pairs * 2)
        gain_delta = end_gain - start_gain
        ramp_lut = _COS_RAMP_LUT
        sp_gain = (
            SPEECH_MIX_GAIN if (sp_samps is not None and mu_samps is not None) else 1.0
        )

        if mu_samps is not None and sp_samps is not None:
            fade_in_n = _SPEECH_FADE_IN_SAMPLES if self._speech_fade_in_needed else 0
            self._speech_fade_in_needed = False
            fi_lut = _SPEECH_FADE_IN_LUT
            for s in range(n_pairs):
                mg = start_gain + gain_delta * ramp_lut[s]
                sg = sp_gain * fi_lut[s] if s < fade_in_n else sp_gain
                idx = s * 2
                mixed[idx] = mu_samps[idx] * mg + sp_samps[idx] * sg
                mixed[idx + 1] = mu_samps[idx + 1] * mg + sp_samps[idx + 1] * sg
        elif mu_samps is not None:
            if const_gain:
                for i in range(n_pairs * 2):
                    mixed[i] = mu_samps[i] * start_gain
            else:
                for s in range(n_pairs):
                    mg = start_gain + gain_delta * ramp_lut[s]
                    idx = s * 2
                    mixed[idx] = mu_samps[idx] * mg
                    mixed[idx + 1] = mu_samps[idx + 1] * mg
        elif sp_samps is not None:
            for i in range(n_pairs * 2):
                mixed[i] = float(sp_samps[i])

        if karaoke_slices:
            last_kl = 0.0
            last_kr = 0.0
            for k_raw in karaoke_slices:
                k_samps = _bytes_to_pcm16(k_raw)
                for i in range(n_pairs * 2):
                    mixed[i] += k_samps[i] * karaoke_gain
                last_kl += k_samps[-2] * karaoke_gain
                last_kr += k_samps[-1] * karaoke_gain
            self._last_karaoke_l = last_kl
            self._last_karaoke_r = last_kr
        else:
            self._last_karaoke_l = 0.0
            self._last_karaoke_r = 0.0

        # Smooth 6 ms raised-cosine decay from interrupted speech/music/karaoke cuts
        tail_lut = _FADE_TAIL_LUT
        for tail in (fade_tail, karaoke_fade_tail, music_fade_tail):
            if tail is None:
                continue
            tl, tr = tail
            for s in range(FADE_TAIL_SAMPLES):
                decay = tail_lut[s]
                idx = s * 2
                mixed[idx] += tl * decay
                mixed[idx + 1] += tr * decay

        # Skip the Python per-sample limiter pass whenever the mixed frame is
        # guaranteed below -1.0 dBTP (cuts ramp/ducking CPU by >2x).
        peak = max(abs(min(mixed)), abs(max(mixed)))
        if peak <= TRUE_PEAK_FAST_THRESHOLD:
            return _pcm16_to_bytes(array("h", (round(v) for v in mixed)))
        return _pcm16_to_bytes(self._limiter.process_stereo_floats(mixed))

    @override
    def read(self) -> bytes:
        t0 = time.perf_counter()
        clock_cb: Callable[[MixerClockSnapshot], object] | None = None
        clock_snap: MixerClockSnapshot | None = None
        self._last_frame_is_opus = False
        try:
            with self._lock:
                if self._closed:
                    return b""
                speech = self._speech
                music = self._music
                paused = self._music_paused
                vol = self._music_volume
                music_is_opus = self._music_is_opus
                passthrough_ok = self._music_passthrough_eligible
                karaoke_mode = self._karaoke_mode
                karaoke_backing = self._karaoke_backing_gain
                karaoke_pocket = self._karaoke_pocket_gain
                karaoke_vocal_gain = self._karaoke_vocal_gain
                fade_tail = self._speech_fade_tail
                self._speech_fade_tail = None
                karaoke_fade_tail = self._karaoke_fade_tail
                self._karaoke_fade_tail = None
                music_fade_tail = self._music_fade_tail
                self._music_fade_tail = None
            if (
                speech is None
                and music is None
                and fade_tail is None
                and karaoke_fade_tail is None
                and music_fade_tail is None
            ):
                with self._lock:
                    if (
                        not self._closed
                        and self._speech is None
                        and self._music is None
                        and self._idle_remaining > 0
                    ):
                        self._idle_remaining -= 1
                        return SILENCE_FRAME
                return b""

            speech_frame = b""
            speech_stalled = False
            if speech is not None:
                speech_frame, speech_eof = _pull_frame(speech)
                if speech_eof:
                    self._finish_speech(speech)
                elif not speech_frame:
                    speech_stalled = True
                    self.speech_underruns += 1
                    if fade_tail is None and (
                        abs(self._last_speech_l) > 64.0
                        or abs(self._last_speech_r) > 64.0
                    ):
                        fade_tail = (self._last_speech_l, self._last_speech_r)
                        self._last_speech_l = 0.0
                        self._last_speech_r = 0.0
                        self._speech_fade_in_needed = True

            music_frame = b""
            if music is not None and not paused:
                music_frame, music_eof = _pull_frame(music)
                if music_eof:
                    self._finish_music(music)
                elif not music_frame:
                    self.music_underruns += 1
                    if music_fade_tail is None and (
                        abs(self._last_music_l) > 64.0 or abs(self._last_music_r) > 64.0
                    ):
                        music_fade_tail = (self._last_music_l, self._last_music_r)
                        self._last_music_l = 0.0
                        self._last_music_r = 0.0

            karaoke_slices: list[bytes] = []
            if music_frame:
                with self._lock:
                    frame_idx = self._music_frames
                    self._music_frames += 1
                    if self._karaoke_mode:
                        karaoke_slices = self._pull_karaoke_frame_locked(frame_idx)
                        if karaoke_slices:
                            self.karaoke_frames_mixed += 1
                    if self._clock_callback is not None and (
                        frame_idx == 0 or frame_idx % CLOCK_HEARTBEAT_FRAMES == 0
                    ):
                        clock_cb = self._clock_callback
                        clock_snap = MixerClockSnapshot(
                            music_frames=frame_idx,
                            monotonic_ms=time.monotonic() * 1000.0,
                            paused=self._music is not None and self._music_paused,
                            has_music=self._music is not None,
                            karaoke_active=self._karaoke_mode,
                            karaoke_muted=self._karaoke_muted,
                        )
            if speech_frame or music_frame:
                with self._lock:
                    self._idle_remaining = self._idle_grace_frames

            # Relative duck target & steps so quiet/loud tracks duck uniformly
            scale = vol / DEFAULT_MUSIC_VOLUME if DEFAULT_MUSIC_VOLUME > 0 else 1.0
            duck_target = vol * DUCK_RATIO
            attack_step = DUCK_ATTACK_STEP * scale
            release_step = DUCK_RELEASE_STEP * scale

            start_gain = self._current_music_gain
            if speech_frame or speech_stalled:
                self._duck_hold_frames = DUCK_HOLD_FRAMES
                self._current_music_gain = max(
                    duck_target,
                    self._current_music_gain - attack_step,
                )
            elif self._duck_hold_frames > 0:
                self._duck_hold_frames -= 1
                self._current_music_gain = max(
                    duck_target,
                    self._current_music_gain - attack_step,
                )
            elif karaoke_mode:
                target_gain = karaoke_pocket if karaoke_slices else karaoke_backing
                if self._current_music_gain > target_gain:
                    self._current_music_gain = max(
                        target_gain, self._current_music_gain - 0.04
                    )
                else:
                    self._current_music_gain = min(
                        target_gain, self._current_music_gain + 0.04
                    )
            else:
                self._current_music_gain = min(
                    vol,
                    self._current_music_gain + release_step,
                )
            end_gain = self._current_music_gain

            # Bit-exact Opus passthrough when solo music is at unity gain
            if (
                music_frame
                and music_is_opus
                and passthrough_ok
                and not speech_frame
                and not speech_stalled
                and not karaoke_mode
                and not karaoke_slices
                and fade_tail is None
                and karaoke_fade_tail is None
                and music_fade_tail is None
                and abs(start_gain - 1.0) < 1e-4
                and abs(end_gain - 1.0) < 1e-4
            ):
                self._opus_history.append(music_frame)
                self._in_opus_passthrough = True
                self._opus_decoder_primed = False
                self._last_frame_is_opus = True
                self.opus_passthrough_frames += 1
                return music_frame

            if music_frame and music_is_opus:
                music_frame = self._decode_opus_music_frame(music_frame)

            if (
                speech_frame
                or music_frame
                or karaoke_slices
                or fade_tail is not None
                or karaoke_fade_tail is not None
                or music_fade_tail is not None
            ):
                self.pcm_mixed_frames += 1
                return self._mix_frame(
                    speech_frame,
                    music_frame,
                    start_gain,
                    end_gain,
                    fade_tail,
                    karaoke_slices=karaoke_slices,
                    karaoke_gain=karaoke_vocal_gain,
                    karaoke_fade_tail=karaoke_fade_tail,
                    music_fade_tail=music_fade_tail,
                )

            with self._lock:
                still_alive = not self._closed and (
                    self._speech is not None
                    or self._music is not None
                    or self._idle_remaining > 0
                )
                if still_alive and self._speech is None and self._music is None:
                    self._idle_remaining -= 1
            return SILENCE_FRAME if still_alive else b""
        finally:
            self.read_count += 1
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.read_times_ms.append(dt_ms)
            if dt_ms > self.max_read_ms:
                self.max_read_ms = dt_ms
            if clock_cb is not None and clock_snap is not None:
                with contextlib.suppress(Exception):
                    clock_cb(clock_snap)

    def _finish_speech(self, expected: discord.AudioSource) -> None:
        done: Callable[[], object] | None = None
        with self._lock:
            if self._speech is not expected:
                return
            self._speech = None
            done = self._speech_done
            self._speech_done = None
        _cleanup_async(expected, done, async_cleanup=_is_blocking_source(expected))

    def _finish_music(self, expected: discord.AudioSource) -> None:
        done: Callable[[], object] | None = None
        cb: Callable[[MixerClockSnapshot], object] | None = None
        snap: MixerClockSnapshot | None = None
        with self._lock:
            if self._music is not expected:
                return
            self._music = None
            done = self._music_done
            self._music_done = None
            self._music_paused = False
            self._music_is_opus = False
            self._music_passthrough_eligible = False
            self._in_opus_passthrough = False
            self._opus_decoder = None
            self._opus_decoder_primed = False
            self._opus_history.clear()
            self._karaoke_clips.clear()
            self._karaoke_mode = False
            cb = self._clock_callback
            if cb is not None:
                snap = self._snapshot_locked()
        _cleanup_async(expected, done, async_cleanup=_is_blocking_source(expected))
        if cb is not None and snap is not None:
            with contextlib.suppress(Exception):
                cb(snap)

    @override
    def is_opus(self) -> bool:
        return self._last_frame_is_opus

    @override
    def cleanup(self) -> None:
        return None


def read_opus_encoder_ctls(encoder: Any) -> dict[str, int]:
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
    """Return transparent music Opus bitrate (min 192 kbps, up to 384 kbps).

    Discord's SFU forwards Opus RTP packets without transcoding, and libopus
    requires >=192 kbps unconstrained VBR to avoid attenuating 16-20 kHz air
    (-3.2 dB at 128k vs +0.04 dB at 192k).
    """
    ch = getattr(vc, "channel", None)
    ch_bps = getattr(ch, "bitrate", 0)
    if isinstance(ch_bps, int) and ch_bps > 0:
        return max(OPUS_MUSIC_MIN_BITRATE_KBPS, min(384, ch_bps // 1000))
    return OPUS_MUSIC_MIN_BITRATE_KBPS


def passthrough_tolerance_db_for_bitrate(_vc_kbps: int) -> float:
    """Return bit-exact Opus passthrough deadband (±1.0 LU around music target)."""
    return OPUS_PASSTHROUGH_GAIN_TOLERANCE_DB


def _sync_opus_signal_type(vc: discord.VoiceClient, *, music_active: bool) -> None:
    """Dynamically tune Opus encoder CTLs for crisp music vs. resilient voice."""
    encoder = getattr(vc, "encoder", None)
    if encoder is None:
        return
    setter = getattr(encoder, "set_signal_type", None)
    if callable(setter):
        with contextlib.suppress(Exception):
            setter("music" if music_active else "voice")
    bw_setter = getattr(encoder, "set_bandwidth", None)
    if callable(bw_setter):
        with contextlib.suppress(Exception):
            bw_setter("full")
    fec_setter = getattr(encoder, "set_fec", None)
    if callable(fec_setter):
        with contextlib.suppress(Exception):
            # Disable speech in-band FEC on music so 100% of bitrate goes to CELT audio
            fec_setter(not music_active)
    loss_setter = getattr(encoder, "set_expected_packet_loss_percent", None)
    if callable(loss_setter):
        with contextlib.suppress(Exception):
            loss_setter(0.0 if music_active else 0.10)
    bitrate_setter = getattr(encoder, "set_bitrate", None)
    if callable(bitrate_setter) and music_active:
        with contextlib.suppress(Exception):
            bitrate_setter(_channel_target_bitrate_kbps(vc))
    # Directly set libopus VBR/constraint/complexity when backed by real libopus
    state = getattr(encoder, "_state", None)
    lib = getattr(discord.opus, "_lib", None)
    if state is not None and lib is not None and not isinstance(state, type):
        with contextlib.suppress(Exception):
            lib.opus_encoder_ctl(state, _OPUS_SET_VBR, 1)
            lib.opus_encoder_ctl(
                state, _OPUS_SET_VBR_CONSTRAINT, 0 if music_active else 1
            )
            lib.opus_encoder_ctl(state, _OPUS_SET_COMPLEXITY, 10)


_DEFAULT_SPIN_MARGIN_S = 0.0015 if sys.platform.startswith("linux") else 0.008


def _sleep_until(
    deadline: float, *, spin_margin_s: float = _DEFAULT_SPIN_MARGIN_S
) -> None:
    """Hybrid coarse-sleep + sched_yield wait to defeat OS timer coalescing."""
    rem = deadline - time.perf_counter()
    if rem > spin_margin_s:
        time.sleep(rem - spin_margin_s)
    while time.perf_counter() < deadline:
        time.sleep(0)


class PrecisionAudioPlayer(AudioPlayer):
    """AudioPlayer with hybrid pacing (<1 ms p99 jitter vs ~9 ms stock sleep)."""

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
                if self._current_error is None:
                    source_error = getattr(self.source, "_current_error", None)
                    if source_error:
                        self._current_error = source_error
                self.stop()
                break
            is_opus = self.source.is_opus()

            if not client.is_connected():
                connected = client.wait_until_connected(client.timeout)
                if self._end.is_set() or not connected:
                    return
                self._speak(SpeakingState.voice)
                self.loops = 0
                self._start = time.perf_counter()

            # Sleep AFTER read() so any frame-prep variance stays inside the 20 ms
            # budget and packets depart right on the 20.000 ms clock grid.
            if self.loops > 0:
                _sleep_until(self._start + self.DELAY * self.loops)
            play_audio(data, encode=not is_opus)
            self.loops += 1

        if client.is_connected():
            self.send_silence()


class GuildAudioHub:
    """Coordinates shared VoiceMixer playback per guild across TTS, Music, and Shows."""

    def __init__(self) -> None:
        self._mixers: dict[int, VoiceMixer] = {}
        self._speech_locks: dict[int, asyncio.Lock] = {}
        self._voice_clients: dict[int, discord.VoiceClient] = {}

    def _speech_lock(self, guild_id: int) -> asyncio.Lock:
        lock = self._speech_locks.get(guild_id)
        if lock is None:
            lock = asyncio.Lock()
            self._speech_locks[guild_id] = lock
        return lock

    def _on_mixer_unpaused(self, guild_id: int) -> None:
        vc = self._voice_clients.get(guild_id)
        if vc is not None and vc.is_connected():
            self.ensure_playing(guild_id, vc)

    def _prime_guild_encoder(self, guild_id: int, pcm48: bytes) -> None:
        vc = self._voice_clients.get(guild_id)
        encoder = getattr(vc, "encoder", None) if vc is not None else None
        if encoder is None:
            return
        encode_fn = getattr(encoder, "encode", None)
        samples_per_frame = getattr(encoder, "SAMPLES_PER_FRAME", SAMPLES_PER_CHANNEL)
        if callable(encode_fn):
            with contextlib.suppress(Exception):
                encode_fn(pcm48, samples_per_frame)

    def mixer_for(self, guild_id: int) -> VoiceMixer:
        mixer = self._mixers.get(guild_id)
        if mixer is None:
            mixer = VoiceMixer(idle_grace_frames=HUB_IDLE_GRACE_FRAMES)
            mixer.set_unpause_callback(
                lambda gid=guild_id: self._on_mixer_unpaused(gid)
            )
            mixer.set_encode_primer(
                lambda pcm, gid=guild_id: self._prime_guild_encoder(gid, pcm)
            )
            self._mixers[guild_id] = mixer
        return mixer

    def ensure_playing(self, guild_id: int, vc: discord.VoiceClient) -> VoiceMixer:
        mixer = self.mixer_for(guild_id)
        if not vc.is_connected():
            return mixer
        self._voice_clients[guild_id] = vc
        if vc.is_playing() or vc.is_paused():
            _sync_opus_signal_type(vc, music_active=mixer.has_music)
            return mixer
        # If the previous AudioPlayer thread is still inside send_silence()/cleanup,
        # let its on_after callback restart playback once teardown completes instead
        # of spawning a second concurrent AudioPlayer on the same VoiceClient.
        prev = getattr(vc, "_player", None)
        is_alive = getattr(prev, "is_alive", None)
        if callable(is_alive) and is_alive():
            return mixer
        try:
            loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        def _recover() -> None:
            if not vc.is_connected():
                mixer.stop_speech()
                mixer.stop_music()
                return
            if mixer.has_speech or (mixer.has_music and not mixer.music_paused):
                self.ensure_playing(guild_id, vc)

        def on_after(_error: Exception | None) -> None:
            if loop is not None and not loop.is_closed():
                loop.call_soon_threadsafe(_recover)
            else:
                _recover()

        # Always start with is_opus()==False so discord.py instantiates vc.encoder
        # for seamless per-frame switching between Opus passthrough and PCM mixing.
        mixer.reset_opus_flag()
        music_active = mixer.has_music
        if type(vc) is discord.VoiceClient:
            target_kbps = _channel_target_bitrate_kbps(vc) if music_active else 128
            vc.encoder = discord.opus.Encoder(
                application="audio",
                bitrate=target_kbps,
                fec=not music_active,
                expected_packet_loss=0.01 if music_active else 0.10,
                bandwidth="full",
                signal_type="music" if music_active else "voice",
            )
            _sync_opus_signal_type(vc, music_active=music_active)
            player = PrecisionAudioPlayer(mixer, vc, after=on_after)
            vc._player = player
            player.start()
        else:
            vc.play(
                mixer,
                after=on_after,
                signal_type="music" if music_active else "voice",
            )
            _sync_opus_signal_type(vc, music_active=music_active)
        return mixer

    async def play_speech(
        self, guild_id: int, vc: discord.VoiceClient, source: discord.AudioSource
    ) -> None:
        if not vc.is_connected():
            return
        async with self._speech_lock(guild_id):
            if not vc.is_connected():
                return
            loop = asyncio.get_running_loop()
            done = asyncio.Event()
            mixer = self.mixer_for(guild_id)
            mixer.set_speech(
                source, on_done=lambda: loop.call_soon_threadsafe(done.set)
            )
            self.ensure_playing(guild_id, vc)
            try:
                await done.wait()
            finally:
                mixer.stop_speech_if(source)
                if vc.is_connected():
                    _sync_opus_signal_type(vc, music_active=mixer.has_music)

    def play_music(
        self,
        guild_id: int,
        vc: discord.VoiceClient,
        source: discord.AudioSource,
        on_done: Callable[[], object] | None = None,
        *,
        gain_db: float | None = None,
        passthrough_tolerance_db: float | None = None,
    ) -> None:
        if not vc.is_connected():
            if on_done is not None:
                on_done()
            return
        mixer = self.mixer_for(guild_id)
        # Wrap blocking FFmpeg sources so pipe stalls never freeze VoiceMixer.read()
        wrapped: discord.AudioSource = (
            NonBlockingAudioSource(source)
            if isinstance(source, discord.FFmpegAudio)
            else source
        )
        tol = (
            passthrough_tolerance_db
            if passthrough_tolerance_db is not None
            else passthrough_tolerance_db_for_bitrate(_channel_target_bitrate_kbps(vc))
        )
        mixer.set_music(
            wrapped,
            on_done=on_done,
            gain_db=gain_db,
            passthrough_tolerance_db=tol,
        )
        self.ensure_playing(guild_id, vc)
        _sync_opus_signal_type(vc, music_active=True)

    def shutdown_guild(self, guild_id: int) -> None:
        mixer = self._mixers.pop(guild_id, None)
        self._speech_locks.pop(guild_id, None)
        self._voice_clients.pop(guild_id, None)
        if mixer is not None:
            mixer.set_unpause_callback(None)
            mixer.set_encode_primer(None)
            mixer.close()
