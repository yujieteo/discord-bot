from __future__ import annotations

import contextlib
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import override

import discord

from friendbot.voice_frame_mix import (
    CLOCK_HEARTBEAT_FRAMES,
    DEFAULT_MUSIC_VOLUME,
    KARAOKE_BACKING_GAIN,
    KARAOKE_BACKING_POCKET_GAIN,
    KARAOKE_VOCAL_GAIN,
    KaraokeClipQueue,
    MixerClockSnapshot,
    ReadStateSnapshot,
    above_declick,
    can_opus_passthrough,
    mix_audio_frame,
    resolve_music_gain,
    step_music_gain,
)
from friendbot.voice_limiter import (
    MASTER_CEILING,
    OPUS_PASSTHROUGH_GAIN_TOLERANCE_DB,
    SILENCE_FRAME,
    _cleanup_async,
    _is_blocking_source,
    _MasterStereoLimiter,
    _OpusMusicDecoder,
    _pull_frame,
)


def _notify_clock(
    cb: Callable[[MixerClockSnapshot], object] | None,
    snap: MixerClockSnapshot | None,
) -> None:
    if cb is not None and snap is not None:
        with contextlib.suppress(Exception):
            cb(snap)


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
        self._opus = _OpusMusicDecoder()
        self._encode_primer: Callable[[bytes], object] | None = None
        self._duck_hold_frames = 0
        self._music_frames = 0
        self._speech: discord.AudioSource | None = None
        self._speech_done: Callable[[], object] | None = None
        self._closed = False
        self._idle_grace_frames = max(0, idle_grace_frames)
        self._idle_remaining = 0

        self._last_speech_l: float = 0.0
        self._last_speech_r: float = 0.0
        self._speech_fade_tail: tuple[float, float] | None = None
        self._speech_fade_in_needed = False
        self._last_music_l: float = 0.0
        self._last_music_r: float = 0.0
        self._music_fade_tail: tuple[float, float] | None = None

        self._karaoke_mode = False
        self._karaoke_muted = False
        self._karaoke_backing_gain = KARAOKE_BACKING_GAIN
        self._karaoke_pocket_gain = KARAOKE_BACKING_POCKET_GAIN
        self._karaoke_vocal_gain = KARAOKE_VOCAL_GAIN
        self._karaoke_clips = KaraokeClipQueue()
        self._last_karaoke_l: float = 0.0
        self._last_karaoke_r: float = 0.0
        self._karaoke_fade_tail: tuple[float, float] | None = None
        self._clock_callback: Callable[[MixerClockSnapshot], object] | None = None
        self._unpause_callback: Callable[[], object] | None = None
        self._limiter = _MasterStereoLimiter(ceiling=MASTER_CEILING)

        self.read_count = 0
        self.speech_underruns = 0
        self.music_underruns = 0
        self.max_read_ms = 0.0
        self.karaoke_frames_mixed = 0
        self.opus_passthrough_frames = 0
        self.pcm_mixed_frames = 0
        self.read_times_ms: deque[float] = deque(maxlen=4096)

    def _arm_karaoke_tail_locked(self) -> None:
        if above_declick(self._last_karaoke_l, self._last_karaoke_r):
            self._karaoke_fade_tail = (self._last_karaoke_l, self._last_karaoke_r)
            self._last_karaoke_l = 0.0
            self._last_karaoke_r = 0.0

    def _clear_speech_locked(
        self,
    ) -> tuple[discord.AudioSource, Callable[[], object] | None]:
        old = self._speech
        old_done = self._speech_done
        assert old is not None
        if above_declick(self._last_speech_l, self._last_speech_r):
            self._speech_fade_tail = (self._last_speech_l, self._last_speech_r)
        self._last_speech_l = 0.0
        self._last_speech_r = 0.0
        self._speech = None
        self._speech_done = None
        return old, old_done

    def set_speech(
        self,
        source: discord.AudioSource,
        on_done: Callable[[], object] | None = None,
    ) -> None:
        with self._lock:
            old, old_done = self._speech, self._speech_done
            if old is not None and above_declick(
                self._last_speech_l, self._last_speech_r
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
        with self._lock:
            if self._speech is None:
                return False
            old, old_done = self._clear_speech_locked()
        _cleanup_async(old, old_done, async_cleanup=_is_blocking_source(old))
        return True

    def stop_speech_if(self, expected: discord.AudioSource) -> bool:
        with self._lock:
            if self._speech is not expected:
                return False
            old, old_done = self._clear_speech_locked()
        _cleanup_async(old, old_done, async_cleanup=_is_blocking_source(old))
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
        is_opus = bool(source.is_opus())
        target_vol, passthrough_ok = resolve_music_gain(
            is_opus=is_opus,
            gain_db=gain_db,
            passthrough_tolerance_db=passthrough_tolerance_db,
        )
        with self._lock:
            old, old_done = self._music, self._music_done
            if old is not None and above_declick(
                self._last_music_l, self._last_music_r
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
            self._opus.reset()
            self._closed = False
            self._idle_remaining = self._idle_grace_frames
        _cleanup_async(
            old, old_done, async_cleanup=old is not None and _is_blocking_source(old)
        )

    def _reset_music_state_locked(
        self, *, arm_fade_tail: bool = False, clear_karaoke: bool = False
    ) -> None:
        if arm_fade_tail and above_declick(self._last_music_l, self._last_music_r):
            self._music_fade_tail = (self._last_music_l, self._last_music_r)
        if arm_fade_tail:
            self._last_music_l = 0.0
            self._last_music_r = 0.0
        self._music = None
        self._music_done = None
        self._music_paused = False
        self._music_is_opus = False
        self._music_passthrough_eligible = False
        self._opus.reset()
        if clear_karaoke:
            self._karaoke_clips.clear()
            self._karaoke_mode = False

    def stop_music(self) -> bool:
        cb: Callable[[MixerClockSnapshot], object] | None = None
        snap: MixerClockSnapshot | None = None
        with self._lock:
            if self._music is None:
                return False
            old, old_done = self._music, self._music_done
            self._reset_music_state_locked(arm_fade_tail=True, clear_karaoke=True)
            cb = self._clock_callback
            if cb is not None:
                snap = self._snapshot_locked()
        _cleanup_async(old, old_done, async_cleanup=_is_blocking_source(old))
        _notify_clock(cb, snap)
        return True

    def stop_music_if(self, expected: discord.AudioSource) -> bool:
        with self._lock:
            if self._music is not expected:
                return False
            old_done = self._music_done
            self._reset_music_state_locked(arm_fade_tail=True)
        _cleanup_async(expected, old_done, async_cleanup=_is_blocking_source(expected))
        return True

    def _apply_pause_state(self, paused: bool | None) -> bool | None:
        cb: Callable[[MixerClockSnapshot], object] | None = None
        snap: MixerClockSnapshot | None = None
        unpause_cb: Callable[[], object] | None = None
        with self._lock:
            if self._music is None:
                return None
            new_paused = not self._music_paused if paused is None else paused
            self._music_paused = new_paused
            if new_paused:
                self._arm_karaoke_tail_locked()
            else:
                unpause_cb = self._unpause_callback
            cb = self._clock_callback
            if cb is not None:
                snap = self._snapshot_locked()
        if unpause_cb is not None:
            with contextlib.suppress(Exception):
                unpause_cb()
        _notify_clock(cb, snap)
        return new_paused

    def toggle_music_pause(self) -> bool | None:
        return self._apply_pause_state(None)

    def set_music_paused(self, *, paused: bool) -> bool:
        return self._apply_pause_state(paused) is not None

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
        _notify_clock(cb, snap)

    def set_karaoke_muted(self, muted: bool) -> None:
        cb: Callable[[MixerClockSnapshot], object] | None = None
        snap: MixerClockSnapshot | None = None
        with self._lock:
            if muted and not self._karaoke_muted:
                self._arm_karaoke_tail_locked()
            self._karaoke_muted = muted
            cb = self._clock_callback
            if cb is not None:
                snap = self._snapshot_locked()
        _notify_clock(cb, snap)

    def schedule_karaoke_clip(self, start_frame: int, pcm48_stereo: bytes) -> int:
        with self._lock:
            return self._karaoke_clips.schedule(start_frame, pcm48_stereo)

    def clear_karaoke_clips(self) -> None:
        with self._lock:
            self._karaoke_clips.clear()
            self._arm_karaoke_tail_locked()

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
        result = mix_audio_frame(
            speech_frame,
            music_frame,
            start_gain,
            end_gain,
            fade_tail,
            speech_fade_in_needed=self._speech_fade_in_needed,
            limiter=self._limiter,
            karaoke_slices=karaoke_slices,
            karaoke_gain=karaoke_gain,
            karaoke_fade_tail=karaoke_fade_tail,
            music_fade_tail=music_fade_tail,
        )
        self._last_speech_l, self._last_speech_r = result.last_speech
        self._last_music_l, self._last_music_r = result.last_music
        if result.last_karaoke is not None:
            self._last_karaoke_l, self._last_karaoke_r = result.last_karaoke
        if result.consumed_fade_in:
            self._speech_fade_in_needed = False
        return result.pcm

    def _capture_read_state(self) -> ReadStateSnapshot:
        with self._lock:
            snap = ReadStateSnapshot(
                closed=self._closed,
                speech=self._speech,
                music=self._music,
                paused=self._music_paused,
                vol=self._music_volume,
                music_is_opus=self._music_is_opus,
                passthrough_ok=self._music_passthrough_eligible,
                karaoke_mode=self._karaoke_mode,
                karaoke_backing=self._karaoke_backing_gain,
                karaoke_pocket=self._karaoke_pocket_gain,
                karaoke_vocal_gain=self._karaoke_vocal_gain,
                fade_tail=self._speech_fade_tail,
                karaoke_fade_tail=self._karaoke_fade_tail,
                music_fade_tail=self._music_fade_tail,
            )
            self._speech_fade_tail = None
            self._karaoke_fade_tail = None
            self._music_fade_tail = None
            return snap

    def _poll_speech_source(
        self,
        speech: discord.AudioSource | None,
        fade_tail: tuple[float, float] | None,
    ) -> tuple[bytes, bool, tuple[float, float] | None]:
        if speech is None:
            return b"", False, fade_tail
        speech_frame, speech_eof = _pull_frame(speech)
        if speech_eof:
            self._finish_speech(speech)
            return b"", False, fade_tail
        if not speech_frame:
            self.speech_underruns += 1
            if fade_tail is None and above_declick(
                self._last_speech_l, self._last_speech_r
            ):
                fade_tail = (self._last_speech_l, self._last_speech_r)
                self._last_speech_l = 0.0
                self._last_speech_r = 0.0
                self._speech_fade_in_needed = True
            return b"", True, fade_tail
        return speech_frame, False, fade_tail

    def _poll_music_source(
        self,
        music: discord.AudioSource | None,
        paused: bool,
        music_fade_tail: tuple[float, float] | None,
    ) -> tuple[bytes, tuple[float, float] | None]:
        if music is None or paused:
            return b"", music_fade_tail
        music_frame, music_eof = _pull_frame(music)
        if music_eof:
            self._finish_music(music)
            return b"", music_fade_tail
        if not music_frame:
            self.music_underruns += 1
            if music_fade_tail is None and above_declick(
                self._last_music_l, self._last_music_r
            ):
                music_fade_tail = (self._last_music_l, self._last_music_r)
                self._last_music_l = 0.0
                self._last_music_r = 0.0
            return b"", music_fade_tail
        return music_frame, music_fade_tail

    def _advance_music_clock(
        self,
    ) -> tuple[
        list[bytes],
        Callable[[MixerClockSnapshot], object] | None,
        MixerClockSnapshot | None,
    ]:
        with self._lock:
            frame_idx = self._music_frames
            self._music_frames += 1
            karaoke_slices = (
                self._karaoke_clips.pull_frame(frame_idx, muted=self._karaoke_muted)
                if self._karaoke_mode
                else []
            )
            if karaoke_slices:
                self.karaoke_frames_mixed += 1
            if self._clock_callback is not None and (
                frame_idx == 0 or frame_idx % CLOCK_HEARTBEAT_FRAMES == 0
            ):
                snap = MixerClockSnapshot(
                    music_frames=frame_idx,
                    monotonic_ms=time.monotonic() * 1000.0,
                    paused=self._music is not None and self._music_paused,
                    has_music=self._music is not None,
                    karaoke_active=self._karaoke_mode,
                    karaoke_muted=self._karaoke_muted,
                )
                return karaoke_slices, self._clock_callback, snap
            return karaoke_slices, None, None

    def _try_idle_silence(self) -> bytes:
        with self._lock:
            still_alive = not self._closed and (
                self._speech is not None
                or self._music is not None
                or self._idle_remaining > 0
            )
            if still_alive and self._speech is None and self._music is None:
                self._idle_remaining -= 1
        return SILENCE_FRAME if still_alive else b""

    def _render_active_frame(
        self,
        state: ReadStateSnapshot,
        speech_frame: bytes,
        music_frame: bytes,
        speech_active: bool,
        karaoke_slices: list[bytes],
        fade_tail: tuple[float, float] | None,
        music_fade_tail: tuple[float, float] | None,
    ) -> bytes:
        start_gain = self._current_music_gain
        end_gain, self._duck_hold_frames = step_music_gain(
            current_gain=start_gain,
            duck_hold_frames=self._duck_hold_frames,
            vol=state.vol,
            karaoke_mode=state.karaoke_mode,
            karaoke_backing=state.karaoke_backing,
            karaoke_pocket=state.karaoke_pocket,
            speech_active=speech_active,
            has_karaoke_slices=bool(karaoke_slices),
        )
        self._current_music_gain = end_gain
        has_tails = (
            fade_tail is not None
            or state.karaoke_fade_tail is not None
            or music_fade_tail is not None
        )
        if can_opus_passthrough(
            music_frame=music_frame,
            music_is_opus=state.music_is_opus,
            passthrough_ok=state.passthrough_ok,
            karaoke_mode=state.karaoke_mode,
            speech_active=speech_active,
            has_karaoke_slices=bool(karaoke_slices),
            has_tails=has_tails,
            start_gain=start_gain,
            end_gain=end_gain,
        ):
            self._opus.record_passthrough(music_frame)
            self._last_frame_is_opus = True
            self.opus_passthrough_frames += 1
            return music_frame

        if music_frame and state.music_is_opus:
            music_frame = self._opus.decode(music_frame, self._encode_primer)
        if speech_frame or music_frame or karaoke_slices or has_tails:
            self.pcm_mixed_frames += 1
            return self._mix_frame(
                speech_frame,
                music_frame,
                start_gain,
                end_gain,
                fade_tail,
                karaoke_slices=karaoke_slices,
                karaoke_gain=state.karaoke_vocal_gain,
                karaoke_fade_tail=state.karaoke_fade_tail,
                music_fade_tail=music_fade_tail,
            )
        return self._try_idle_silence()

    def _read_frame_inner(
        self,
    ) -> tuple[
        bytes,
        Callable[[MixerClockSnapshot], object] | None,
        MixerClockSnapshot | None,
    ]:
        state = self._capture_read_state()
        if state.closed:
            return b"", None, None
        if (
            state.speech is None
            and state.music is None
            and state.fade_tail is None
            and state.karaoke_fade_tail is None
            and state.music_fade_tail is None
        ):
            return self._try_idle_silence(), None, None

        speech_frame, speech_stalled, fade_tail = self._poll_speech_source(
            state.speech, state.fade_tail
        )
        music_frame, music_fade_tail = self._poll_music_source(
            state.music, state.paused, state.music_fade_tail
        )
        karaoke_slices: list[bytes] = []
        clock_cb: Callable[[MixerClockSnapshot], object] | None = None
        clock_snap: MixerClockSnapshot | None = None
        if music_frame:
            karaoke_slices, clock_cb, clock_snap = self._advance_music_clock()
        if speech_frame or music_frame:
            with self._lock:
                self._idle_remaining = self._idle_grace_frames

        frame = self._render_active_frame(
            state,
            speech_frame,
            music_frame,
            bool(speech_frame) or speech_stalled,
            karaoke_slices,
            fade_tail,
            music_fade_tail,
        )
        return frame, clock_cb, clock_snap

    @override
    def read(self) -> bytes:
        t0 = time.perf_counter()
        clock_cb: Callable[[MixerClockSnapshot], object] | None = None
        clock_snap: MixerClockSnapshot | None = None
        self._last_frame_is_opus = False
        try:
            frame, clock_cb, clock_snap = self._read_frame_inner()
            return frame
        finally:
            self.read_count += 1
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.read_times_ms.append(dt_ms)
            if dt_ms > self.max_read_ms:
                self.max_read_ms = dt_ms
            _notify_clock(clock_cb, clock_snap)

    def _finish_speech(self, expected: discord.AudioSource) -> None:
        with self._lock:
            if self._speech is not expected:
                return
            self._speech = None
            done = self._speech_done
            self._speech_done = None
        _cleanup_async(expected, done, async_cleanup=_is_blocking_source(expected))

    def _finish_music(self, expected: discord.AudioSource) -> None:
        cb: Callable[[MixerClockSnapshot], object] | None = None
        snap: MixerClockSnapshot | None = None
        with self._lock:
            if self._music is not expected:
                return
            done = self._music_done
            self._reset_music_state_locked(clear_karaoke=True)
            cb = self._clock_callback
            if cb is not None:
                snap = self._snapshot_locked()
        _cleanup_async(expected, done, async_cleanup=_is_blocking_source(expected))
        _notify_clock(cb, snap)

    @override
    def is_opus(self) -> bool:
        return self._last_frame_is_opus

    @override
    def cleanup(self) -> None:
        return None
