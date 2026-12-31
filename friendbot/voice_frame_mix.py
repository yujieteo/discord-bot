from __future__ import annotations

import struct
from array import array
from dataclasses import dataclass
from typing import Protocol

import discord

from friendbot import fast
from friendbot.voice_limiter import (
    _COS_RAMP_LUT,
    _FADE_TAIL_LUT,
    _SPEECH_FADE_IN_LUT,
    _SPEECH_FADE_IN_SAMPLES,
    FADE_TAIL_SAMPLES,
    FRAME_BYTES,
    SAMPLES_PER_CHANNEL,
    TRUE_PEAK_FAST_THRESHOLD,
    _bytes_to_pcm16,
    _MasterStereoLimiter,
    _pad_frame,
    _pcm16_to_bytes,
)

DEFAULT_MUSIC_VOLUME = 0.86
DUCK_MUSIC_VOLUME = 0.18
DUCK_RATIO = DUCK_MUSIC_VOLUME / DEFAULT_MUSIC_VOLUME
DUCK_ATTACK_STEP = 0.25
DUCK_RELEASE_STEP = 0.05
DUCK_HOLD_FRAMES = 15
HUB_IDLE_GRACE_FRAMES = 250
SPEECH_MIX_GAIN = 0.92
KARAOKE_BACKING_GAIN = 0.80
KARAOKE_BACKING_POCKET_GAIN = 0.72
KARAOKE_VOCAL_GAIN = 0.92
CLOCK_HEARTBEAT_FRAMES = 10
DECLICK_THRESHOLD = 64.0


@dataclass(frozen=True, slots=True)
class MixerClockSnapshot:
    music_frames: int
    monotonic_ms: float
    paused: bool
    has_music: bool
    karaoke_active: bool
    karaoke_muted: bool


@dataclass(frozen=True, slots=True)
class KaraokeClip:
    clip_id: int
    start_frame: int
    pcm48: bytes
    frame_count: int


@dataclass(frozen=True, slots=True)
class ReadStateSnapshot:
    closed: bool
    speech: discord.AudioSource | None
    music: discord.AudioSource | None
    paused: bool
    vol: float
    music_is_opus: bool
    passthrough_ok: bool
    karaoke_mode: bool
    karaoke_backing: float
    karaoke_pocket: float
    karaoke_vocal_gain: float
    fade_tail: tuple[float, float] | None
    karaoke_fade_tail: tuple[float, float] | None
    music_fade_tail: tuple[float, float] | None


class KaraokeClipQueue:
    def __init__(self) -> None:
        self._clips: list[KaraokeClip] = []
        self._next_id = 1

    def schedule(self, start_frame: int, pcm48_stereo: bytes) -> int:
        if not pcm48_stereo:
            return 0
        rem = len(pcm48_stereo) % FRAME_BYTES
        padded = (
            pcm48_stereo if rem == 0 else pcm48_stereo + b"\x00" * (FRAME_BYTES - rem)
        )
        clip_id = self._next_id
        self._next_id += 1
        self._clips.append(
            KaraokeClip(
                clip_id=clip_id,
                start_frame=max(0, start_frame),
                pcm48=padded,
                frame_count=len(padded) // FRAME_BYTES,
            )
        )
        return clip_id

    def clear(self) -> None:
        self._clips.clear()

    def pull_frame(self, frame_idx: int, *, muted: bool) -> list[bytes]:
        if not self._clips:
            return []
        slices: list[bytes] = []
        keep: list[KaraokeClip] = []
        for clip in self._clips:
            if clip.start_frame + clip.frame_count <= frame_idx:
                continue
            keep.append(clip)
            if clip.start_frame <= frame_idx and not muted:
                off = (frame_idx - clip.start_frame) * FRAME_BYTES
                slices.append(clip.pcm48[off : off + FRAME_BYTES])
        self._clips = keep
        return slices


def resolve_music_gain(
    *,
    is_opus: bool,
    gain_db: float | None,
    passthrough_tolerance_db: float,
) -> tuple[float, bool]:
    if gain_db is None:
        return (1.0 if is_opus else DEFAULT_MUSIC_VOLUME), is_opus
    if is_opus and abs(gain_db) <= passthrough_tolerance_db:
        return 1.0, True
    clamped_db = max(-18.0, min(9.0, float(gain_db)))
    return 10.0 ** (clamped_db / 20.0), False


def above_declick(left: float, right: float) -> bool:
    return abs(left) > DECLICK_THRESHOLD or abs(right) > DECLICK_THRESHOLD


def step_music_gain(
    *,
    current_gain: float,
    duck_hold_frames: int,
    vol: float,
    karaoke_mode: bool,
    karaoke_backing: float,
    karaoke_pocket: float,
    speech_active: bool,
    has_karaoke_slices: bool,
) -> tuple[float, int]:
    scale = vol / DEFAULT_MUSIC_VOLUME if DEFAULT_MUSIC_VOLUME > 0 else 1.0
    duck_target = vol * DUCK_RATIO
    attack_step = DUCK_ATTACK_STEP * scale
    release_step = DUCK_RELEASE_STEP * scale
    if speech_active:
        return max(duck_target, current_gain - attack_step), DUCK_HOLD_FRAMES
    if duck_hold_frames > 0:
        return max(duck_target, current_gain - attack_step), duck_hold_frames - 1
    if karaoke_mode:
        target = karaoke_pocket if has_karaoke_slices else karaoke_backing
        if current_gain > target:
            return max(target, current_gain - 0.04), 0
        return min(target, current_gain + 0.04), 0
    return min(vol, current_gain + release_step), 0


def can_opus_passthrough(
    *,
    music_frame: bytes,
    music_is_opus: bool,
    passthrough_ok: bool,
    karaoke_mode: bool,
    speech_active: bool,
    has_karaoke_slices: bool,
    has_tails: bool,
    start_gain: float,
    end_gain: float,
) -> bool:
    return (
        bool(music_frame)
        and music_is_opus
        and passthrough_ok
        and not speech_active
        and not karaoke_mode
        and not has_karaoke_slices
        and not has_tails
        and abs(start_gain - 1.0) < 1e-4
        and abs(end_gain - 1.0) < 1e-4
    )


class _AudioopModule(Protocol):
    def max(self, fragment: bytes, width: int, /) -> int: ...
    def mul(self, fragment: bytes, width: int, factor: float, /) -> bytes: ...
    def add(self, fragment1: bytes, fragment2: bytes, width: int, /) -> bytes: ...


_audioop: _AudioopModule | None
try:
    import audioop as _audioop_mod
except ImportError:  # pragma: no cover
    _audioop = None
else:
    _audioop = _audioop_mod


@dataclass(frozen=True, slots=True)
class FrameMixResult:
    pcm: bytes
    last_speech: tuple[float, float]
    last_music: tuple[float, float]
    last_karaoke: tuple[float, float] | None
    consumed_fade_in: bool


def _last_stereo_pair(padded: bytes, scale: float = 1.0) -> tuple[float, float]:
    left, right = struct.unpack_from("<hh", padded, FRAME_BYTES - 4)
    return float(left) * scale, float(right) * scale


def _mix_solo_speech_fast(
    speech_frame: bytes, limiter: _MasterStereoLimiter
) -> FrameMixResult:
    padded = _pad_frame(speech_frame)
    last_speech = _last_stereo_pair(padded)
    if _audioop is not None:
        if _audioop.max(padded, 2) <= TRUE_PEAK_FAST_THRESHOLD:
            return FrameMixResult(padded, last_speech, (0.0, 0.0), None, False)
    else:
        samps = _bytes_to_pcm16(padded)
        if max(abs(min(samps)), abs(max(samps))) <= TRUE_PEAK_FAST_THRESHOLD:
            return FrameMixResult(padded, last_speech, (0.0, 0.0), None, False)
    samps = _bytes_to_pcm16(padded)
    floats = [float(v) for v in samps]
    limited = _pcm16_to_bytes(limiter.process_stereo_floats(floats))
    return FrameMixResult(limited, last_speech, (0.0, 0.0), None, False)


def _try_solo_music_fast(
    music_frame: bytes, start_gain: float
) -> FrameMixResult | None:
    if _audioop is None:
        return None
    padded_m = _pad_frame(music_frame)
    if _audioop.max(padded_m, 2) * start_gain > TRUE_PEAK_FAST_THRESHOLD:
        return None
    scaled = (
        padded_m
        if abs(start_gain - 1.0) < 1e-6
        else _audioop.mul(padded_m, 2, start_gain)
    )
    return FrameMixResult(scaled, (0.0, 0.0), _last_stereo_pair(scaled), None, False)


def _try_steady_mix_fast(
    speech_frame: bytes, music_frame: bytes, start_gain: float
) -> FrameMixResult | None:
    if _audioop is None:
        return None
    padded_m = _pad_frame(music_frame)
    padded_s = _pad_frame(speech_frame)
    bound = (
        _audioop.max(padded_m, 2) * start_gain
        + _audioop.max(padded_s, 2) * SPEECH_MIX_GAIN
    )
    if bound > TRUE_PEAK_FAST_THRESHOLD:
        return None
    scaled_m = (
        padded_m
        if abs(start_gain - 1.0) < 1e-6
        else _audioop.mul(padded_m, 2, start_gain)
    )
    scaled_s = _audioop.mul(padded_s, 2, SPEECH_MIX_GAIN)
    mixed = _audioop.add(scaled_m, scaled_s, 2)
    return FrameMixResult(
        mixed,
        _last_stereo_pair(padded_s),
        _last_stereo_pair(scaled_m),
        None,
        False,
    )


def _try_ramp_mix_fast(
    speech_frame: bytes,
    music_frame: bytes,
    start_gain: float,
    end_gain: float,
) -> FrameMixResult | None:
    if _audioop is None:
        return None
    padded_m = _pad_frame(music_frame)
    max_mg = max(start_gain, end_gain)
    padded_s = _pad_frame(speech_frame) if speech_frame else b""
    sp_peak = _audioop.max(padded_s, 2) if padded_s else 0
    if _audioop.max(padded_m, 2) * max_mg + sp_peak * SPEECH_MIX_GAIN > (
        TRUE_PEAK_FAST_THRESHOLD
    ):
        return None
    slice_bytes = FRAME_BYTES // 16
    gain_delta = end_gain - start_gain
    out_parts: list[bytes] = []
    for k in range(16):
        off = k * slice_bytes
        mg = start_gain + gain_delta * _COS_RAMP_LUT[k * 60 + 30]
        m_seg = _audioop.mul(padded_m[off : off + slice_bytes], 2, mg)
        if padded_s:
            s_seg = _audioop.mul(padded_s[off : off + slice_bytes], 2, SPEECH_MIX_GAIN)
            out_parts.append(_audioop.add(m_seg, s_seg, 2))
        else:
            out_parts.append(m_seg)
    last_music = _last_stereo_pair(padded_m, end_gain)
    last_speech = _last_stereo_pair(padded_s) if padded_s else (0.0, 0.0)
    return FrameMixResult(b"".join(out_parts), last_speech, last_music, None, False)


def _try_fused_native_mix(
    speech_frame: bytes,
    music_frame: bytes,
    start_gain: float,
    end_gain: float,
    speech_fade_in_needed: bool,
    limiter: _MasterStereoLimiter,
) -> FrameMixResult | None:
    if not fast.is_available():
        return None
    padded_s = _pad_frame(speech_frame) if speech_frame else None
    padded_m = _pad_frame(music_frame) if music_frame else None
    sp_gain = (
        SPEECH_MIX_GAIN if (padded_s is not None and padded_m is not None) else 1.0
    )
    fade_in_n = (
        _SPEECH_FADE_IN_SAMPLES
        if (padded_s is not None and speech_fade_in_needed)
        else 0
    )
    fused = limiter.mix_and_limit_native(
        padded_s, padded_m, start_gain, end_gain, sp_gain, fade_in_n
    )
    if fused is None:
        return None
    last_speech = _last_stereo_pair(padded_s) if padded_s is not None else (0.0, 0.0)
    last_music = (
        _last_stereo_pair(padded_m, end_gain) if padded_m is not None else (0.0, 0.0)
    )
    return FrameMixResult(fused, last_speech, last_music, None, padded_s is not None)


def _try_fast_paths(
    speech_frame: bytes,
    music_frame: bytes,
    start_gain: float,
    end_gain: float,
    speech_fade_in_needed: bool,
    limiter: _MasterStereoLimiter,
) -> FrameMixResult | None:
    const_gain = abs(end_gain - start_gain) < 1e-6
    if speech_frame and not music_frame:
        return _mix_solo_speech_fast(speech_frame, limiter)
    if music_frame and not speech_frame and const_gain:
        solo = _try_solo_music_fast(music_frame, start_gain)
        if solo is not None:
            return solo
    if music_frame and speech_frame and const_gain and not speech_fade_in_needed:
        steady = _try_steady_mix_fast(speech_frame, music_frame, start_gain)
        if steady is not None:
            return steady
    if music_frame and not const_gain and not speech_fade_in_needed:
        ramped = _try_ramp_mix_fast(speech_frame, music_frame, start_gain, end_gain)
        if ramped is not None:
            return ramped
    return _try_fused_native_mix(
        speech_frame,
        music_frame,
        start_gain,
        end_gain,
        speech_fade_in_needed,
        limiter,
    )


def _fill_base_mix_buffer(
    sp_samps: array[int] | None,
    mu_samps: array[int] | None,
    start_gain: float,
    end_gain: float,
    speech_fade_in_needed: bool,
) -> tuple[list[float], bool]:
    n_pairs = SAMPLES_PER_CHANNEL
    mixed = [0.0] * (n_pairs * 2)
    gain_delta = end_gain - start_gain
    const_gain = abs(gain_delta) < 1e-6
    if mu_samps is not None and sp_samps is not None:
        fade_in_n = _SPEECH_FADE_IN_SAMPLES if speech_fade_in_needed else 0
        for s in range(n_pairs):
            mg = start_gain + gain_delta * _COS_RAMP_LUT[s]
            sg = (
                SPEECH_MIX_GAIN * _SPEECH_FADE_IN_LUT[s]
                if s < fade_in_n
                else SPEECH_MIX_GAIN
            )
            idx = s * 2
            mixed[idx] = mu_samps[idx] * mg + sp_samps[idx] * sg
            mixed[idx + 1] = mu_samps[idx + 1] * mg + sp_samps[idx + 1] * sg
        return mixed, True
    if mu_samps is not None:
        if const_gain:
            for i in range(n_pairs * 2):
                mixed[i] = mu_samps[i] * start_gain
        else:
            for s in range(n_pairs):
                mg = start_gain + gain_delta * _COS_RAMP_LUT[s]
                idx = s * 2
                mixed[idx] = mu_samps[idx] * mg
                mixed[idx + 1] = mu_samps[idx + 1] * mg
    elif sp_samps is not None:
        for i in range(n_pairs * 2):
            mixed[i] = float(sp_samps[i])
    return mixed, False


def _add_karaoke_slices(
    mixed: list[float],
    karaoke_slices: list[bytes] | None,
    karaoke_gain: float,
) -> tuple[float, float]:
    if not karaoke_slices:
        return 0.0, 0.0
    n_total = SAMPLES_PER_CHANNEL * 2
    last_kl = 0.0
    last_kr = 0.0
    for k_raw in karaoke_slices:
        k_samps = _bytes_to_pcm16(k_raw)
        for i in range(n_total):
            mixed[i] += k_samps[i] * karaoke_gain
        last_kl += k_samps[-2] * karaoke_gain
        last_kr += k_samps[-1] * karaoke_gain
    return last_kl, last_kr


def _add_fade_tails(
    mixed: list[float],
    tails: tuple[tuple[float, float] | None, ...],
) -> None:
    for tail in tails:
        if tail is None:
            continue
        tl, tr = tail
        for s in range(FADE_TAIL_SAMPLES):
            decay = _FADE_TAIL_LUT[s]
            idx = s * 2
            mixed[idx] += tl * decay
            mixed[idx + 1] += tr * decay


def mix_audio_frame(
    speech_frame: bytes,
    music_frame: bytes,
    start_gain: float,
    end_gain: float,
    fade_tail: tuple[float, float] | None,
    *,
    speech_fade_in_needed: bool,
    limiter: _MasterStereoLimiter,
    karaoke_slices: list[bytes] | None = None,
    karaoke_gain: float = KARAOKE_VOCAL_GAIN,
    karaoke_fade_tail: tuple[float, float] | None = None,
    music_fade_tail: tuple[float, float] | None = None,
) -> FrameMixResult:
    has_karaoke = bool(karaoke_slices)
    has_tails = (
        fade_tail is not None
        or karaoke_fade_tail is not None
        or music_fade_tail is not None
    )
    if not has_karaoke and not has_tails:
        fast_result = _try_fast_paths(
            speech_frame,
            music_frame,
            start_gain,
            end_gain,
            speech_fade_in_needed,
            limiter,
        )
        if fast_result is not None:
            return fast_result

    sp_samps = _bytes_to_pcm16(speech_frame) if speech_frame else None
    mu_samps = _bytes_to_pcm16(music_frame) if music_frame else None
    last_speech = (
        (float(sp_samps[-2]), float(sp_samps[-1]))
        if sp_samps is not None
        else (0.0, 0.0)
    )
    last_music = (
        (float(mu_samps[-2]) * end_gain, float(mu_samps[-1]) * end_gain)
        if mu_samps is not None
        else (0.0, 0.0)
    )
    mixed, consumed_fade_in = _fill_base_mix_buffer(
        sp_samps, mu_samps, start_gain, end_gain, speech_fade_in_needed
    )
    last_karaoke = _add_karaoke_slices(mixed, karaoke_slices, karaoke_gain)
    _add_fade_tails(mixed, (fade_tail, karaoke_fade_tail, music_fade_tail))

    peak = max(abs(min(mixed)), abs(max(mixed)))
    if peak <= TRUE_PEAK_FAST_THRESHOLD:
        pcm = _pcm16_to_bytes(array("h", (round(v) for v in mixed)))
    else:
        pcm = _pcm16_to_bytes(limiter.process_stereo_floats(mixed))
    return FrameMixResult(pcm, last_speech, last_music, last_karaoke, consumed_fade_in)
