"""Native audio DSP, autotune, limiter, stream converter, and SFX bindings."""

from __future__ import annotations

import ctypes
import sys
from array import array
from collections.abc import Sequence

from friendbot.fast_loader import (
    _TLS,
    _ext,
    _f32,
    _f32_map,
    _load,
    _ptr,
    call_int,
)


def yin_diff_cmndf(
    ds_f32: array[float], start: int, win: int, max_lag: int
) -> tuple[float, array[float]] | None:
    if _load() is None:
        return None
    cmndf = array("d", [0.0]) * (max_lag + 1)
    rms = ctypes.c_double(0.0)
    rc = call_int(
        "capy_yin_diff_cmndf",
        _ptr(ds_f32),
        len(ds_f32),
        start,
        win,
        max_lag,
        _ptr(cmndf),
        ctypes.byref(rms),
    )
    return (float(rms.value), cmndf) if rc == 0 else None


def biquad_lowpass(
    samples: Sequence[float], rate: int, cutoff_hz: float
) -> list[float] | None:
    out = _f32_map("capy_biquad_lowpass", samples, rate, cutoff_hz)
    return out.tolist() if out is not None else None


def biquad_highpass(
    samples: Sequence[float], rate: int, cutoff_hz: float
) -> list[float] | None:
    out = _f32_map("capy_biquad_highpass", samples, rate, cutoff_hz)
    return out.tolist() if out is not None else None


def dc_block(samples: Sequence[float], rate: int) -> list[float] | None:
    out = _f32_map("capy_dc_block", samples, rate)
    return out.tolist() if out is not None else None


def schroeder_reverb_arr(
    samples: array[float], rate: int, wet: float
) -> array[float] | None:
    return _f32_map("capy_schroeder_reverb", samples, rate, ctypes.c_float(wet))


def schroeder_reverb(
    samples: Sequence[float], rate: int, wet: float
) -> list[float] | None:
    ext = _ext()
    if ext is not None and rate > 0:
        res = ext.schroeder_reverb(samples, rate, wet)
        if res is not None:
            return res
    out = _f32_map("capy_schroeder_reverb", samples, rate, ctypes.c_float(wet))
    return out.tolist() if out is not None else None


def lookahead_limit_f32(
    samples: Sequence[float],
    rate: int,
    ceiling: float,
    lookahead_ms: float = 2.5,
    release_ms: float = 45.0,
) -> list[float] | None:
    if rate <= 0:
        return None
    out = _f32_map(
        "capy_lookahead_limit_f32", samples, rate, ceiling, lookahead_ms, release_ms
    )
    return out.tolist() if out is not None else None


def limiter_process_stereo(
    buf: Sequence[float],
    ceiling: float,
    att: float,
    rel: float,
    state: array[float],
) -> array[int] | None:
    if not buf:
        return None
    ext = _ext()
    if ext is not None and sys.byteorder == "little":
        raw = ext.limiter_process_stereo_bytes(buf, ceiling, att, rel, state)
        if raw is not None:
            out_a = array("h")
            out_a.frombytes(raw)
            return out_a
    if _load() is None:
        return None
    in_arr = _f32(buf)
    out = array("h", [0]) * len(in_arr)
    rc = call_int(
        "capy_limiter_process_stereo",
        _ptr(in_arr),
        len(in_arr),
        ceiling,
        att,
        rel,
        _ptr(state),
        _ptr(out),
    )
    return out if rc == 0 else None


def synth_note_array(
    kind: str,
    lut_f32: array[float],
    n: int,
    rate: int,
    freq: float,
    seconds: float,
    amp: float,
) -> array[float] | None:
    """Return raw float32 array without boxing into Python list[float]."""
    if _load() is None or len(lut_f32) != 4096 or n <= 0:
        return None
    out = array("f", [0.0]) * n
    lp, op = _ptr(lut_f32), _ptr(out)
    if kind == "epiano":
        rc = call_int("capy_synth_epiano_note", lp, n, rate, freq, seconds, amp, op)
    elif kind == "bass":
        rc = call_int("capy_synth_bass_note", lp, n, rate, freq, amp, op)
    elif kind == "bell":
        rc = call_int("capy_synth_bell_guide", lp, n, rate, freq, amp, op)
    else:
        return None
    return out if rc == 0 else None


def synth_notes_batch(
    lut_f32: array[float],
    kinds: array[int],
    ns: array[int],
    rate: int,
    freqs: array[float],
    secs: array[float],
    amps: array[float],
    out_ptrs: array[int],
) -> bool:
    """Parallel multi-core batch note synthesis for parody backing tracks."""
    n_notes = len(kinds)
    if _load() is None or n_notes <= 0 or len(lut_f32) != 4096:
        return False
    return (
        call_int(
            "capy_synth_notes_batch",
            _ptr(lut_f32),
            _ptr(kinds),
            _ptr(ns),
            rate,
            _ptr(freqs),
            _ptr(secs),
            _ptr(amps),
            _ptr(out_ptrs),
            n_notes,
        )
        == 0
    )


def synth_note(
    kind: str,
    lut_f32: array[float],
    n: int,
    rate: int,
    freq: float,
    seconds: float,
    amp: float,
) -> list[float] | None:
    ext = _ext()
    if ext is not None and len(lut_f32) == 4096 and n > 0:
        kid = {"epiano": 0, "bass": 1, "bell": 2}.get(kind, -1)
        if kid >= 0:
            res = ext.synth_note_list(kid, lut_f32, n, rate, freq, seconds, amp)
            if res is not None:
                return res
    out = synth_note_array(kind, lut_f32, n, rate, freq, seconds, amp)
    return out.tolist() if out is not None else None


def frame_rms(
    samples: Sequence[float], hop: int, win: int, n_frames: int
) -> list[float] | None:
    if not samples or n_frames <= 0:
        return None
    ext = _ext()
    if ext is not None:
        return ext.frame_rms(samples, hop, win, n_frames)
    if _load() is None:
        return None
    in_arr = _f32(samples)
    out = array("f", [0.0]) * n_frames
    rc = call_int(
        "capy_frame_rms", _ptr(in_arr), len(in_arr), hop, win, n_frames, _ptr(out)
    )
    return out.tolist() if rc == 0 else None


def estimate_f0_track(
    samples: Sequence[float], rate: int
) -> tuple[list[float], int] | None:
    """Single-call fused biquad + decimate + SIMD YIN + Viterbi + median F0 tracker."""
    if not samples or rate <= 0:
        return None
    ext = _ext()
    if ext is not None:
        return ext.estimate_f0_track(samples, rate)
    if _load() is None:
        return None
    in_arr = _f32(samples)
    n = len(in_arr)
    max_frames = max(64, n // max(1, round(rate * 0.010)) + 16)
    f0_arr = array("f", [0.0]) * max_frames
    hop_out = ctypes.c_int32(0)
    cnt = call_int(
        "capy_estimate_f0_track",
        _ptr(in_arr),
        n,
        rate,
        _ptr(f0_arr),
        max_frames,
        ctypes.byref(hop_out),
    )
    return (f0_arr[:cnt].tolist(), int(hop_out.value)) if cnt >= 0 else None


def measure_lufs_mono(
    samples: array[int],
    rate: int,
    biquad1: tuple[float, float, float, float, float],
    biquad2: tuple[float, float, float, float, float],
) -> float | None:
    if _load() is None or samples.typecode != "h":
        return None
    lufs = ctypes.c_double(-70.0)
    rc = call_int(
        "capy_measure_lufs_mono",
        _ptr(samples),
        len(samples),
        rate,
        *biquad1,
        *biquad2,
        ctypes.byref(lufs),
    )
    return float(lufs.value) if rc == 0 else None


def lookahead_limit_pcm16(
    samples: array[int],
    rate: int,
    gain: float,
    ceiling: float,
    lookahead_ms: float = 2.5,
    release_ms: float = 45.0,
) -> array[int] | None:
    if _load() is None or not samples or samples.typecode != "h":
        return None
    out = array("h", [0]) * len(samples)
    rc = call_int(
        "capy_lookahead_limit_pcm16",
        _ptr(samples),
        _ptr(out),
        len(samples),
        rate,
        gain,
        ceiling,
        lookahead_ms,
        release_ms,
    )
    return out if rc == 0 else None


def halfband_upsample_2x_offline(
    samples: array[int], taps_f32: array[float]
) -> array[int] | None:
    half = len(taps_f32)
    if (
        _load() is None
        or not samples
        or samples.typecode != "h"
        or not (0 < half <= 32)
    ):
        return None
    out = array("h", [0]) * (2 * len(samples))
    rc = call_int(
        "capy_halfband_upsample_2x_offline",
        _ptr(samples),
        _ptr(out),
        len(samples),
        _ptr(taps_f32),
        half,
    )
    return out if rc == 0 else None


def halfband_upsample_2x_stream(
    samples: array[int], taps_f32: array[float], hist: array[float]
) -> array[int] | None:
    half = len(taps_f32)
    if (
        _load() is None
        or not samples
        or samples.typecode != "h"
        or not (0 < half <= 32)
        or len(hist) != 2 * half
    ):
        return None
    out = array("h", [0]) * (2 * len(samples))
    rc = call_int(
        "capy_halfband_upsample_2x_stream",
        _ptr(samples),
        _ptr(out),
        len(samples),
        _ptr(taps_f32),
        half,
        _ptr(hist),
    )
    return out if rc == 0 else None


def mono_to_stereo_pcm16(mono: array[int]) -> bytes | None:
    if _load() is None or mono.typecode != "h":
        return None
    if not mono:
        return b""
    out = array("h", [0]) * (2 * len(mono))
    if call_int("capy_mono_to_stereo_pcm16", _ptr(mono), _ptr(out), len(mono)) != 0:
        return None
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


def mix_and_limit_frame(
    speech_pcm: bytes | None,
    music_pcm: bytes | None,
    n_pairs: int,
    start_gain: float,
    end_gain: float,
    sp_gain: float,
    fade_in_n: int,
    cos_ramp_f32: array[float],
    fade_in_f32: array[float],
    ceiling: float,
    att: float,
    rel: float,
    state: array[float],
) -> bytes | None:
    """Single-call fused speech+music mix, cosine ramp, and 4x true-peak limiter."""
    if sys.byteorder != "little":
        return None
    ext = _ext()
    if ext is not None:
        return ext.mix_and_limit_frame(
            speech_pcm,
            music_pcm,
            n_pairs,
            start_gain,
            end_gain,
            sp_gain,
            fade_in_n,
            cos_ramp_f32,
            fade_in_f32,
            ceiling,
            att,
            rel,
            state,
        )
    if _load() is None:
        return None
    need = n_pairs * 2
    out: array[int] | None = getattr(_TLS, "mix_out", None)
    if out is None or len(out) != need:
        out = array("h", [0]) * need
        _TLS.mix_out = out
    rc = call_int(
        "capy_mix_and_limit_frame",
        speech_pcm if speech_pcm else None,
        1 if speech_pcm else 0,
        music_pcm if music_pcm else None,
        1 if music_pcm else 0,
        n_pairs,
        start_gain,
        end_gain,
        sp_gain,
        fade_in_n,
        _ptr(cos_ramp_f32),
        _ptr(fade_in_f32),
        ceiling,
        att,
        rel,
        _ptr(state),
        _ptr(out),
    )
    return out.tobytes() if rc == 0 else None


def extract_vocal_features_pcm16(
    pcm_raw: bytes, rate: int
) -> tuple[list[float], list[float], int] | None:
    """Single-call vocal decode -> DC-block -> 2x HP(260Hz) -> RMS + fused F0."""
    n = len(pcm_raw) // 2
    if _load() is None or n <= 0 or rate <= 0 or sys.byteorder != "little":
        return None
    max_frames = max(64, n // max(1, round(rate * 0.010)) + 32)
    rms_arr = array("f", [0.0]) * max_frames
    f0_arr = array("f", [0.0]) * max_frames
    nf_out, hop_out = ctypes.c_int32(0), ctypes.c_int32(0)
    rc = call_int(
        "capy_extract_vocal_features_pcm16",
        pcm_raw,
        n,
        rate,
        _ptr(rms_arr),
        _ptr(f0_arr),
        max_frames,
        ctypes.byref(nf_out),
        ctypes.byref(hop_out),
    )
    if rc != 0:
        return None
    nf = int(nf_out.value)
    return rms_arr[:nf].tolist(), f0_arr[:nf].tolist(), int(hop_out.value)


def extract_vocal_features_pcm16_full(
    pcm_raw: bytes, rate: int
) -> tuple[list[float], list[float], list[float], list[float], int] | None:
    """Single-call vocal decode -> DC -> 2x HPF -> YIN + RMS + smooth/onset/activity."""
    if rate <= 0 or sys.byteorder != "little" or len(pcm_raw) < 2:
        return None
    ext = _ext()
    if ext is not None:
        return ext.extract_vocal_features_pcm16_full(pcm_raw, rate)
    n = len(pcm_raw) // 2
    if _load() is None or n <= 0:
        return None
    max_frames = max(64, n // max(1, round(rate * 0.010)) + 32)
    rms_arr = array("f", [0.0]) * max_frames
    ons_arr = array("f", [0.0]) * max_frames
    act_arr = array("f", [0.0]) * max_frames
    f0_arr = array("f", [0.0]) * max_frames
    nf_out, hop_out = ctypes.c_int32(0), ctypes.c_int32(0)
    rc = call_int(
        "capy_extract_vocal_features_pcm16_full",
        pcm_raw,
        n,
        rate,
        _ptr(rms_arr),
        _ptr(ons_arr),
        _ptr(act_arr),
        _ptr(f0_arr),
        max_frames,
        ctypes.byref(nf_out),
        ctypes.byref(hop_out),
    )
    if rc != 0:
        return None
    nf = int(nf_out.value)
    return (
        rms_arr[:nf].tolist(),
        ons_arr[:nf].tolist(),
        act_arr[:nf].tolist(),
        f0_arr[:nf].tolist(),
        int(hop_out.value),
    )


def pcm16_to_f32_dc_block(raw: bytes, rate: int) -> array[float] | None:
    if _load() is None or not raw or rate <= 0 or sys.byteorder != "little":
        return None
    n = len(raw) // 2
    if n <= 0:
        return array("f")
    out = array("f", [0.0]) * n
    rc = call_int("capy_pcm16_to_f32_dc_block", raw, _ptr(out), n, rate)
    return out if rc == 0 else None


def f32_to_pcm16_bytes(samples: Sequence[float]) -> bytes | None:
    if _load() is None or sys.byteorder != "little":
        return None
    if not samples:
        return b""
    in_arr = _f32(samples)
    out = array("h", [0]) * len(in_arr)
    rc = call_int("capy_f32_to_pcm16", _ptr(in_arr), _ptr(out), len(in_arr))
    return out.tobytes() if rc == 0 else None


def place_pitch_marks_arrays(
    samples: Sequence[float],
    f0s: Sequence[float],
    hop: int,
    rate: int,
    seg_start: int,
    seg_end: int,
) -> tuple[array[int], array[int]] | None:
    if _load() is None or seg_end <= seg_start or not f0s:
        return None
    s_arr, f_arr = _f32(samples), _f32(f0s)
    max_marks = max(16, (seg_end - seg_start) // 16 + 16)
    pos_arr, per_arr = array("i", [0]) * max_marks, array("i", [0]) * max_marks
    nm = call_int(
        "capy_place_pitch_marks",
        _ptr(s_arr),
        len(s_arr),
        _ptr(f_arr),
        len(f_arr),
        hop,
        rate,
        seg_start,
        seg_end,
        _ptr(pos_arr),
        _ptr(per_arr),
        max_marks,
    )
    return (pos_arr[:nm], per_arr[:nm]) if nm >= 0 else None


def td_psola_segment_arr(
    samples: array[float],
    m_pos: array[int],
    m_per: array[int],
    targets: Sequence[float],
    hop: int,
    rate: int,
    seg_start: int,
    seg_end: int,
) -> array[float] | None:
    if _load() is None or len(m_pos) < 2 or seg_end <= seg_start or not targets:
        return None
    t_arr = _f32(targets)
    out = array("f", [0.0]) * (seg_end - seg_start)
    rc = call_int(
        "capy_td_psola_segment",
        _ptr(samples),
        len(samples),
        _ptr(m_pos),
        _ptr(m_per),
        len(m_pos),
        _ptr(t_arr),
        len(t_arr),
        hop,
        rate,
        seg_start,
        seg_end,
        _ptr(out),
    )
    return out if rc == 0 else None


def td_psola_segment(
    samples: Sequence[float],
    marks: Sequence[tuple[int, int]],
    targets: Sequence[float],
    hop: int,
    rate: int,
    seg_start: int,
    seg_end: int,
) -> list[float] | None:
    if len(marks) < 2:
        return None
    out = td_psola_segment_arr(
        _f32(samples),
        array("i", (m[0] for m in marks)),
        array("i", (m[1] for m in marks)),
        targets,
        hop,
        rate,
        seg_start,
        seg_end,
    )
    return out.tolist() if out is not None else None


def td_psola_warp_segment(
    samples: Sequence[float],
    marks: Sequence[tuple[int, int]],
    out_len: int,
    target_hz_at_out: Sequence[float],
    fallback_hz: float,
    rate: int,
    *,
    min_f0: float,
    max_f0: float,
    min_ratio: float,
    max_ratio: float,
) -> list[float] | None:
    if _load() is None or len(marks) < 2 or out_len <= 0 or rate <= 0:
        return None
    s_arr = _f32(samples)
    t_arr = _f32(
        target_hz_at_out
        if isinstance(target_hz_at_out, array)
        else target_hz_at_out[:out_len]
    )
    m_pos = array("i", (m[0] for m in marks))
    m_per = array("i", (m[1] for m in marks))
    out = array("f", [0.0]) * out_len
    rc = call_int(
        "capy_td_psola_warp_segment",
        _ptr(s_arr),
        len(s_arr),
        _ptr(m_pos),
        _ptr(m_per),
        len(marks),
        out_len,
        _ptr(t_arr),
        fallback_hz,
        rate,
        min_f0,
        max_f0,
        min_ratio,
        max_ratio,
        _ptr(out),
    )
    return out.tolist() if rc == 0 else None


def crossfade_segment_inplace(
    result: array[float],
    orig: array[float],
    shifted: array[float],
    seg_start: int,
    fade: int,
) -> bool:
    if _load() is None or not shifted:
        return False
    return (
        call_int(
            "capy_crossfade_segment",
            _ptr(result),
            _ptr(orig),
            _ptr(shifted),
            seg_start,
            len(shifted),
            fade,
        )
        == 0
    )
