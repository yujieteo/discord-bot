from __future__ import annotations

import asyncio
import contextlib
import math
import sys
import threading
import time
from array import array
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import override

import discord

from friendbot import kokoro_audio

FRAME_BYTES = kokoro_audio.VOICE_FRAME_BYTES
SAMPLES_PER_CHANNEL = FRAME_BYTES // 4  # 960 stereo sample pairs (20 ms @ 48 kHz)
SILENCE_FRAME = b"\x00" * FRAME_BYTES
DEFAULT_MUSIC_VOLUME = 0.86
DUCK_MUSIC_VOLUME = 0.18
DUCK_ATTACK_STEP = (
    0.25  # smooth ~60 ms duck down (per-sample interpolated across frame)
)
DUCK_RELEASE_STEP = 0.05  # smooth ~240 ms swell back up (per-sample interpolated)
DUCK_HOLD_FRAMES = 15  # 300 ms hold so music never pumps between TTS clauses
HUB_IDLE_GRACE_FRAMES = 250  # 5 s seamless handoff across rounds and songs
SPEECH_MIX_GAIN = 0.92
MASTER_CEILING = kokoro_audio.LIMITER_CEILING  # -1.41 dBFS -> <= -1.0 dBTP
FADE_TAIL_SAMPLES = 288  # 6 ms raised-cosine de-click tail on mid-speech skip/cut
NONBLOCKING_BUFFER_FRAMES = 25  # 500 ms producer ring buffer for blocking sources
KARAOKE_BACKING_GAIN = 0.80
KARAOKE_BACKING_POCKET_GAIN = 0.72  # ~0.9 dB gentle vocal pocket (well under 3 dB)
KARAOKE_VOCAL_GAIN = 0.92
CLOCK_HEARTBEAT_FRAMES = 10  # 200 ms clock anchor callback interval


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
    """Zero-allocation per-frame stereo peak/envelope limiter for the VoiceMixer bus."""

    def __init__(self, ceiling: float = MASTER_CEILING) -> None:
        self.ceiling = ceiling
        self._gain = 1.0
        self._attack = math.exp(-1.0 / (48000 * 0.0005))  # 0.5 ms fast attack
        self._release = math.exp(-1.0 / (48000 * 0.045))  # 45 ms transparent release
        self.engaged_frames = 0

    def process_stereo_floats(self, buf: list[float]) -> array[int]:
        ceiling = self.ceiling
        g = self._gain
        att = self._attack
        rel = self._release
        out = array("h", (0,)) * len(buf)
        engaged = False
        # Stereo-linked peak detection (keeps L/R image centered)
        for i in range(0, len(buf), 2):
            l_val = buf[i]
            r_val = buf[i + 1]
            peak = abs(l_val)
            ar = abs(r_val)
            if ar > peak:
                peak = ar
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
        self._gain = g
        if engaged:
            self.engaged_frames += 1
        return out


class NonBlockingAudioSource(discord.AudioSource):
    """Decouples a blocking AudioSource into a non-blocking ring buffer.

    A background daemon thread reads 20 ms PCM frames from ``inner`` into a bounded
    deque so ``VoiceMixer.read()`` never stalls the 20 ms AudioPlayer thread.
    """

    def __init__(
        self,
        inner: discord.AudioSource,
        *,
        max_frames: int = NONBLOCKING_BUFFER_FRAMES,
    ) -> None:
        self.inner = inner
        self._cond = threading.Condition()
        self._buf: deque[bytes] = deque()
        self._max_frames = max(2, max_frames)
        self._eof = False
        self._closed = False
        self.underruns = 0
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
                with self._cond:
                    if self._closed:
                        return
                    self._buf.append(_pad_frame(frame))
                    self._cond.notify_all()
        finally:
            with contextlib.suppress(Exception):
                self.inner.cleanup()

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
        return False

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
    """Non-blocking dual-channel float32 PCM48 stereo mixer with smooth ducking."""

    def __init__(self, *, idle_grace_frames: int = 0) -> None:
        self._lock = threading.Lock()
        self._music: discord.AudioSource | None = None
        self._music_done: Callable[[], object] | None = None
        self._music_paused = False
        self._music_volume = DEFAULT_MUSIC_VOLUME
        self._current_music_gain = DEFAULT_MUSIC_VOLUME
        self._duck_hold_frames = 0
        self._music_frames = 0
        self._speech: discord.AudioSource | None = None
        self._speech_done: Callable[[], object] | None = None
        self._closed = False
        self._idle_grace_frames = max(0, idle_grace_frames)
        self._idle_remaining = 0

        # Smooth de-click fade-out state when active speech is cut (skip or stall)
        self._last_speech_l: float = 0.0
        self._last_speech_r: float = 0.0
        self._speech_fade_tail: tuple[float, float] | None = None
        self._speech_fade_in_needed = False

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

        # Master bus stereo true-peak limiter
        self._limiter = _MasterStereoLimiter(ceiling=MASTER_CEILING)

        # Real-time telemetry
        self.read_count = 0
        self.speech_underruns = 0
        self.music_underruns = 0
        self.max_read_ms = 0.0
        self.karaoke_frames_mixed = 0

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

    def set_music(
        self,
        source: discord.AudioSource,
        on_done: Callable[[], object] | None = None,
    ) -> None:
        old: discord.AudioSource | None = None
        old_done: Callable[[], object] | None = None
        with self._lock:
            old, old_done = self._music, self._music_done
            self._music = source
            self._music_done = on_done
            self._music_paused = False
            self._music_frames = 0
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
            self._music = None
            self._music_done = None
            self._music_paused = False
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
            self._music = None
            self._music_done = None
            self._music_paused = False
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
    ) -> bytes:
        has_karaoke = bool(karaoke_slices)
        # Fast passthrough when clean, unclipped speech plays alone with no fade tail
        if (
            speech_frame
            and not music_frame
            and not has_karaoke
            and fade_tail is None
            and karaoke_fade_tail is None
        ):
            padded = _pad_frame(speech_frame)
            samps = _bytes_to_pcm16(padded)
            self._last_speech_l = float(samps[-2])
            self._last_speech_r = float(samps[-1])
            peak = max(abs(min(samps)), abs(max(samps)))
            if peak <= MASTER_CEILING:
                return padded
            floats = [float(v) for v in samps]
            return _pcm16_to_bytes(self._limiter.process_stereo_floats(floats))

        sp_samps = _bytes_to_pcm16(speech_frame) if speech_frame else None
        mu_samps = _bytes_to_pcm16(music_frame) if music_frame else None

        if sp_samps is not None:
            self._last_speech_l = float(sp_samps[-2])
            self._last_speech_r = float(sp_samps[-1])
        else:
            self._last_speech_l = 0.0
            self._last_speech_r = 0.0

        n_pairs = SAMPLES_PER_CHANNEL
        mixed = [0.0] * (n_pairs * 2)
        gain_delta = end_gain - start_gain
        inv_n = 1.0 / n_pairs
        sp_gain = (
            SPEECH_MIX_GAIN if (sp_samps is not None and mu_samps is not None) else 1.0
        )

        if mu_samps is not None and sp_samps is not None:
            fade_in_n = 96 if self._speech_fade_in_needed else 0  # 2 ms onset ramp
            self._speech_fade_in_needed = False
            for s in range(n_pairs):
                # Smooth raised-cosine per-sample gain transition (zero staircase click)
                frac = 0.5 * (1.0 - math.cos(math.pi * s * inv_n))
                mg = start_gain + gain_delta * frac
                sg = (
                    sp_gain * 0.5 * (1.0 - math.cos(math.pi * s / fade_in_n))
                    if s < fade_in_n
                    else sp_gain
                )
                idx = s * 2
                mixed[idx] = mu_samps[idx] * mg + sp_samps[idx] * sg
                mixed[idx + 1] = mu_samps[idx + 1] * mg + sp_samps[idx + 1] * sg
        elif mu_samps is not None:
            for s in range(n_pairs):
                frac = 0.5 * (1.0 - math.cos(math.pi * s * inv_n))
                mg = start_gain + gain_delta * frac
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

        # Smooth 6 ms raised-cosine decay from any interrupted speech or karaoke cut
        for tail in (fade_tail, karaoke_fade_tail):
            if tail is None:
                continue
            tl, tr = tail
            tail_n = min(FADE_TAIL_SAMPLES, n_pairs)
            inv_tail = 1.0 / tail_n
            for s in range(tail_n):
                decay = 0.5 * (1.0 + math.cos(math.pi * (s + 1) * inv_tail))
                idx = s * 2
                mixed[idx] += tl * decay
                mixed[idx + 1] += tr * decay

        return _pcm16_to_bytes(self._limiter.process_stereo_floats(mixed))

    @override
    def read(self) -> bytes:
        t0 = time.perf_counter()
        clock_cb: Callable[[MixerClockSnapshot], object] | None = None
        clock_snap: MixerClockSnapshot | None = None
        try:
            with self._lock:
                if self._closed:
                    return b""
                speech = self._speech
                music = self._music
                paused = self._music_paused
                vol = self._music_volume
                karaoke_mode = self._karaoke_mode
                karaoke_backing = self._karaoke_backing_gain
                karaoke_pocket = self._karaoke_pocket_gain
                karaoke_vocal_gain = self._karaoke_vocal_gain
                fade_tail = self._speech_fade_tail
                self._speech_fade_tail = None
                karaoke_fade_tail = self._karaoke_fade_tail
                self._karaoke_fade_tail = None
            if (
                speech is None
                and music is None
                and fade_tail is None
                and karaoke_fade_tail is None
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

            start_gain = self._current_music_gain
            if speech_frame or speech_stalled:
                self._duck_hold_frames = DUCK_HOLD_FRAMES
                self._current_music_gain = max(
                    DUCK_MUSIC_VOLUME,
                    self._current_music_gain - DUCK_ATTACK_STEP,
                )
            elif self._duck_hold_frames > 0:
                self._duck_hold_frames -= 1
                self._current_music_gain = max(
                    DUCK_MUSIC_VOLUME,
                    self._current_music_gain - DUCK_ATTACK_STEP,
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
                    self._current_music_gain + DUCK_RELEASE_STEP,
                )
            end_gain = self._current_music_gain

            if (
                speech_frame
                or music_frame
                or karaoke_slices
                or fade_tail is not None
                or karaoke_fade_tail is not None
            ):
                return self._mix_frame(
                    speech_frame,
                    music_frame,
                    start_gain,
                    end_gain,
                    fade_tail,
                    karaoke_slices=karaoke_slices,
                    karaoke_gain=karaoke_vocal_gain,
                    karaoke_fade_tail=karaoke_fade_tail,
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
        return False

    @override
    def cleanup(self) -> None:
        return None


def _sync_opus_signal_type(vc: discord.VoiceClient, *, music_active: bool) -> None:
    """Dynamically tune Opus encoder for crisp music vs. resilient voice."""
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
    loss_setter = getattr(encoder, "set_expected_packet_loss_percent", None)
    if callable(loss_setter):
        with contextlib.suppress(Exception):
            # discord.py defaults to 15% packet loss, which dedicates heavy
            # bitrate to in-band FEC and noticeably dulls music highs.
            loss_setter(0.02 if music_active else 0.10)
    bitrate_setter = getattr(encoder, "set_bitrate", None)
    if callable(bitrate_setter) and music_active:
        ch = getattr(vc, "channel", None)
        ch_bps = getattr(ch, "bitrate", 0)
        ch_kbps = int(ch_bps) // 1000 if isinstance(ch_bps, int) and ch_bps > 0 else 128
        target_kbps = max(128, min(384, ch_kbps))
        with contextlib.suppress(Exception):
            bitrate_setter(target_kbps)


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

    def mixer_for(self, guild_id: int) -> VoiceMixer:
        mixer = self._mixers.get(guild_id)
        if mixer is None:
            mixer = VoiceMixer(idle_grace_frames=HUB_IDLE_GRACE_FRAMES)
            mixer.set_unpause_callback(
                lambda gid=guild_id: self._on_mixer_unpaused(gid)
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

        vc.play(
            mixer,
            after=on_after,
            signal_type="music" if mixer.has_music else "voice",
        )
        _sync_opus_signal_type(vc, music_active=mixer.has_music)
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
        mixer.set_music(wrapped, on_done=on_done)
        self.ensure_playing(guild_id, vc)
        _sync_opus_signal_type(vc, music_active=True)

    def shutdown_guild(self, guild_id: int) -> None:
        mixer = self._mixers.pop(guild_id, None)
        self._speech_locks.pop(guild_id, None)
        self._voice_clients.pop(guild_id, None)
        if mixer is not None:
            mixer.set_unpause_callback(None)
            mixer.close()
