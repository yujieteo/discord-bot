"""Zero-copy ctypes wrapper over libcapyfast (Zen 3 AVX2/FMA3/BMI1/POPCNT kernels).

Automatically releases the Python GIL on every native call and falls back cleanly
to pure Python whenever the shared library is absent or disabled (`CAPYSLOP_FAST=0`).
"""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import threading
from array import array
from collections.abc import Sequence
from pathlib import Path

log = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent
_LIB_EXT = ".dylib" if sys.platform == "darwin" else ".so"

_LIB: ctypes.CDLL | None = None
_ISA: str = "python-fallback"
_LOADED: bool = False

_C_FLOAT_P = ctypes.POINTER(ctypes.c_float)
_C_DOUBLE_P = ctypes.POINTER(ctypes.c_double)
_C_INT16_P = ctypes.POINTER(ctypes.c_int16)
_NULL_I16 = _C_INT16_P()
_TLS = threading.local()
_U8_ARRAY_TYPES: dict[int, type[ctypes.Array[ctypes.c_uint8]]] = {}


def _u8_view(rows: bytearray) -> ctypes.Array[ctypes.c_uint8]:
    n = len(rows)
    arr_t = _U8_ARRAY_TYPES.get(n)
    if arr_t is None:
        arr_t = ctypes.c_uint8 * n
        if len(_U8_ARRAY_TYPES) < 64:
            _U8_ARRAY_TYPES[n] = arr_t
    return arr_t.from_buffer(rows)


def _env_enabled() -> bool:
    raw = os.environ.get("CAPYSLOP_FAST", "1").strip().casefold()
    return raw not in {"0", "false", "no", "off"}


def _configure_signatures(lib: ctypes.CDLL) -> None:
    c_float_p = ctypes.POINTER(ctypes.c_float)
    c_double_p = ctypes.POINTER(ctypes.c_double)
    c_int16_p = ctypes.POINTER(ctypes.c_int16)
    c_int32_p = ctypes.POINTER(ctypes.c_int32)
    c_uint8_p = ctypes.POINTER(ctypes.c_uint8)
    c_uint32_p = ctypes.POINTER(ctypes.c_uint32)

    lib.capy_fast_isa_info.argtypes = []
    lib.capy_fast_isa_info.restype = ctypes.c_char_p

    lib.capy_yin_diff_cmndf.argtypes = [
        c_float_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        c_double_p,
        c_double_p,
    ]
    lib.capy_yin_diff_cmndf.restype = ctypes.c_int

    lib.capy_biquad_lowpass.argtypes = [
        c_float_p,
        c_float_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
    ]
    lib.capy_biquad_lowpass.restype = ctypes.c_int

    lib.capy_schroeder_reverb.argtypes = [
        c_float_p,
        c_float_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
    ]
    lib.capy_schroeder_reverb.restype = ctypes.c_int

    lib.capy_limiter_process_stereo.argtypes = [
        c_float_p,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        c_double_p,
        c_int16_p,
    ]
    lib.capy_limiter_process_stereo.restype = ctypes.c_int

    lib.capy_canvas_downsample_2x.argtypes = [
        c_uint8_p,
        c_uint8_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.capy_canvas_downsample_2x.restype = ctypes.c_int

    lib.capy_wordle_histogram.argtypes = [
        c_uint8_p,
        ctypes.c_int,
        c_uint8_p,
        c_int32_p,
        c_int32_p,
        c_int32_p,
    ]
    lib.capy_wordle_histogram.restype = ctypes.c_int

    lib.capy_wordle_eval_stats.argtypes = [
        c_uint8_p,
        ctypes.c_int,
        c_uint8_p,
        c_int32_p,
        c_double_p,
    ]
    lib.capy_wordle_eval_stats.restype = ctypes.c_int

    lib.capy_wordle_filter_indices.argtypes = [
        c_uint8_p,
        ctypes.c_int,
        c_uint8_p,
        ctypes.c_int,
        c_int32_p,
    ]
    lib.capy_wordle_filter_indices.restype = ctypes.c_int

    lib.capy_hanabi_distribution.argtypes = [
        c_uint8_p,
        c_uint32_p,
        ctypes.c_int,
        ctypes.c_int,
        c_double_p,
        c_double_p,
    ]
    lib.capy_hanabi_distribution.restype = ctypes.c_int

    lib.capy_hanabi_can_match_slot.argtypes = [
        c_int32_p,
        c_uint32_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint32,
    ]
    lib.capy_hanabi_can_match_slot.restype = ctypes.c_int

    lib.capy_synth_epiano_note.argtypes = [
        c_float_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        c_float_p,
    ]
    lib.capy_synth_epiano_note.restype = ctypes.c_int

    lib.capy_synth_bass_note.argtypes = [
        c_float_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        c_float_p,
    ]
    lib.capy_synth_bass_note.restype = ctypes.c_int

    lib.capy_synth_bell_guide.argtypes = [
        c_float_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        c_float_p,
    ]
    lib.capy_synth_bell_guide.restype = ctypes.c_int

    lib.capy_dc_block.argtypes = [c_float_p, c_float_p, ctypes.c_int, ctypes.c_int]
    lib.capy_dc_block.restype = ctypes.c_int

    lib.capy_biquad_highpass.argtypes = [
        c_float_p,
        c_float_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
    ]
    lib.capy_biquad_highpass.restype = ctypes.c_int

    lib.capy_frame_rms.argtypes = [
        c_float_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        c_float_p,
    ]
    lib.capy_frame_rms.restype = ctypes.c_int

    lib.capy_estimate_f0_track.argtypes = [
        c_float_p,
        ctypes.c_int,
        ctypes.c_int,
        c_float_p,
        ctypes.c_int,
        c_int32_p,
    ]
    lib.capy_estimate_f0_track.restype = ctypes.c_int

    lib.capy_measure_lufs_mono.argtypes = [
        c_int16_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        c_double_p,
    ]
    lib.capy_measure_lufs_mono.restype = ctypes.c_int

    lib.capy_lookahead_limit_pcm16.argtypes = [
        c_int16_p,
        c_int16_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.capy_lookahead_limit_pcm16.restype = ctypes.c_int

    lib.capy_halfband_upsample_2x_offline.argtypes = [
        c_int16_p,
        c_int16_p,
        ctypes.c_int,
        c_float_p,
        ctypes.c_int,
    ]
    lib.capy_halfband_upsample_2x_offline.restype = ctypes.c_int

    lib.capy_halfband_upsample_2x_stream.argtypes = [
        c_int16_p,
        c_int16_p,
        ctypes.c_int,
        c_float_p,
        ctypes.c_int,
        c_float_p,
    ]
    lib.capy_halfband_upsample_2x_stream.restype = ctypes.c_int

    lib.capy_mono_to_stereo_pcm16.argtypes = [c_int16_p, c_int16_p, ctypes.c_int]
    lib.capy_mono_to_stereo_pcm16.restype = ctypes.c_int

    lib.capy_mix_into_stereo.argtypes = [
        c_float_p,
        c_float_p,
        ctypes.c_int,
        c_float_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
    ]
    lib.capy_mix_into_stereo.restype = ctypes.c_int

    lib.capy_mix_and_limit_frame.argtypes = [
        c_int16_p,
        ctypes.c_int,
        c_int16_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        c_float_p,
        c_float_p,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        c_double_p,
        c_int16_p,
    ]
    lib.capy_mix_and_limit_frame.restype = ctypes.c_int

    lib.capy_wordle_eval_batch.argtypes = [
        c_uint8_p,
        ctypes.c_int,
        c_uint8_p,
        ctypes.c_int,
        c_double_p,
        c_int32_p,
    ]
    lib.capy_wordle_eval_batch.restype = ctypes.c_int

    lib.capy_hanabi_distribution_from_pool.argtypes = [
        c_int32_p,
        c_uint32_p,
        ctypes.c_int,
        c_double_p,
        c_double_p,
    ]
    lib.capy_hanabi_distribution_from_pool.restype = ctypes.c_int

    lib.capy_wordle_prefilter_scores.argtypes = [
        c_uint8_p,
        ctypes.c_int,
        c_uint8_p,
        ctypes.c_int,
        c_double_p,
    ]
    lib.capy_wordle_prefilter_scores.restype = ctypes.c_int

    lib.capy_extract_vocal_features_pcm16.argtypes = [
        c_int16_p,
        ctypes.c_int,
        ctypes.c_int,
        c_float_p,
        c_float_p,
        ctypes.c_int,
        c_int32_p,
        c_int32_p,
    ]
    lib.capy_extract_vocal_features_pcm16.restype = ctypes.c_int

    lib.capy_raw_mono_to_voice_pcm_2x.argtypes = [
        c_int16_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        c_float_p,
        ctypes.c_int,
        c_int16_p,
    ]
    lib.capy_raw_mono_to_voice_pcm_2x.restype = ctypes.c_int

    lib.capy_td_psola_segment.argtypes = [
        c_float_p,
        ctypes.c_int,
        c_int32_p,
        c_int32_p,
        ctypes.c_int,
        c_float_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        c_float_p,
    ]
    lib.capy_td_psola_segment.restype = ctypes.c_int

    lib.capy_lookahead_limit_f32.argtypes = [
        c_float_p,
        c_float_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.capy_lookahead_limit_f32.restype = ctypes.c_int

    lib.capy_normalize_pack_stereo_2x.argtypes = [
        c_float_p,
        c_float_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        c_float_p,
        ctypes.c_int,
        c_int16_p,
    ]
    lib.capy_normalize_pack_stereo_2x.restype = ctypes.c_int

    lib.capy_td_psola_warp_segment.argtypes = [
        c_float_p,
        ctypes.c_int,
        c_int32_p,
        c_int32_p,
        ctypes.c_int,
        ctypes.c_int,
        c_float_p,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        c_float_p,
    ]
    lib.capy_td_psola_warp_segment.restype = ctypes.c_int

    lib.capy_canvas_fill_rect.argtypes = [
        c_uint8_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.c_uint8,
    ]
    lib.capy_canvas_fill_rect.restype = ctypes.c_int

    lib.capy_canvas_fill_ellipse.argtypes = [
        c_uint8_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.c_uint8,
    ]
    lib.capy_canvas_fill_ellipse.restype = ctypes.c_int

    lib.capy_pcm16_to_f32_dc_block.argtypes = [
        c_int16_p,
        c_float_p,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.capy_pcm16_to_f32_dc_block.restype = ctypes.c_int

    lib.capy_f32_to_pcm16.argtypes = [c_float_p, c_int16_p, ctypes.c_int]
    lib.capy_f32_to_pcm16.restype = ctypes.c_int

    lib.capy_place_pitch_marks.argtypes = [
        c_float_p,
        ctypes.c_int,
        c_float_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        c_int32_p,
        c_int32_p,
        ctypes.c_int,
    ]
    lib.capy_place_pitch_marks.restype = ctypes.c_int

    lib.capy_crossfade_segment.argtypes = [
        c_float_p,
        c_float_p,
        c_float_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.capy_crossfade_segment.restype = ctypes.c_int

    lib.capy_parody_add_vocal_phrase.argtypes = [
        c_float_p,
        c_float_p,
        ctypes.c_int,
        c_int16_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
    ]
    lib.capy_parody_add_vocal_phrase.restype = ctypes.c_int

    lib.capy_parody_mix_vocal_pocket.argtypes = [
        c_float_p,
        c_float_p,
        c_float_p,
        c_float_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        c_float_p,
        c_float_p,
    ]
    lib.capy_parody_mix_vocal_pocket.restype = ctypes.c_int

    lib.capy_canvas_fill_ring.argtypes = [
        c_uint8_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.c_uint8,
    ]
    lib.capy_canvas_fill_ring.restype = ctypes.c_int

    lib.capy_canvas_fill_polygon.argtypes = [
        c_uint8_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        c_double_p,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.c_uint8,
    ]
    lib.capy_canvas_fill_polygon.restype = ctypes.c_int

    lib.capy_warp_word_into_mix.argtypes = [
        c_float_p,
        ctypes.c_int,
        c_float_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        c_float_p,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        c_float_p,
        ctypes.c_int,
    ]
    lib.capy_warp_word_into_mix.restype = ctypes.c_int


def _load() -> ctypes.CDLL | None:
    global _LIB, _ISA, _LOADED
    if not _env_enabled():
        return None
    if _LOADED:
        return _LIB
    _LOADED = True
    candidates: list[Path] = []
    # Prefer host-compiled local library (-march=native / znver3) over generic env lib
    candidates.append(_HERE / f"libcapyfast{_LIB_EXT}")
    env_lib = os.environ.get("CAPY_FAST_LIB", "").strip()
    if env_lib:
        candidates.append(Path(env_lib))
    for path in candidates:
        if not path.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(path))
            _configure_signatures(lib)
            raw_isa = lib.capy_fast_isa_info()
            _ISA = raw_isa.decode("ascii", "replace") if raw_isa else "native"
            _LIB = lib
            log.info("Loaded libcapyfast (%s) from %s", _ISA, path)
            return _LIB
        except OSError:
            log.warning("Failed to load libcapyfast from %s", path, exc_info=True)
    return None


def is_available() -> bool:
    return _load() is not None


def isa_info() -> str:
    return _ISA if _load() is not None else "python-fallback"


# ---------------------------------------------------------------------------
# Public kernel entry points (return None when native library unavailable)
# ---------------------------------------------------------------------------


def yin_diff_cmndf(
    ds_f32: array[float],
    start: int,
    win: int,
    max_lag: int,
) -> tuple[float, array[float]] | None:
    lib = _load()
    if lib is None:
        return None
    cmndf = array("d", [0.0]) * (max_lag + 1)
    rms = ctypes.c_double(0.0)
    ds_ptr = ctypes.cast(ds_f32.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
    cm_ptr = ctypes.cast(cmndf.buffer_info()[0], ctypes.POINTER(ctypes.c_double))
    rc = lib.capy_yin_diff_cmndf(
        ds_ptr, len(ds_f32), start, win, max_lag, cm_ptr, ctypes.byref(rms)
    )
    if rc != 0:
        return None
    return float(rms.value), cmndf


def biquad_lowpass(
    samples: Sequence[float], rate: int, cutoff_hz: float
) -> list[float] | None:
    lib = _load()
    if lib is None or not samples:
        return None
    n = len(samples)
    in_arr = (
        samples
        if isinstance(samples, array) and samples.typecode == "f"
        else array("f", samples)
    )
    out_arr = array("f", [0.0]) * n
    in_ptr = ctypes.cast(in_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
    out_ptr = ctypes.cast(out_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
    rc = lib.capy_biquad_lowpass(in_ptr, out_ptr, n, rate, cutoff_hz)
    if rc != 0:
        return None
    return out_arr.tolist()


def schroeder_reverb(
    samples: Sequence[float], rate: int, wet: float
) -> list[float] | None:
    lib = _load()
    if lib is None or not samples:
        return None
    n = len(samples)
    in_arr = (
        samples
        if isinstance(samples, array) and samples.typecode == "f"
        else array("f", samples)
    )
    out_arr = array("f", [0.0]) * n
    in_ptr = ctypes.cast(in_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
    out_ptr = ctypes.cast(out_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
    rc = lib.capy_schroeder_reverb(in_ptr, out_ptr, n, rate, ctypes.c_float(wet))
    if rc != 0:
        return None
    return out_arr.tolist()


def limiter_process_stereo(
    buf: Sequence[float],
    ceiling: float,
    att: float,
    rel: float,
    state: array[float],
) -> array[int] | None:
    lib = _load()
    if lib is None or not buf:
        return None
    n = len(buf)
    in_arr = buf if isinstance(buf, array) and buf.typecode == "f" else array("f", buf)
    out_pcm = array("h", [0]) * n
    in_ptr = ctypes.cast(in_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
    st_ptr = ctypes.cast(state.buffer_info()[0], ctypes.POINTER(ctypes.c_double))
    out_ptr = ctypes.cast(out_pcm.buffer_info()[0], ctypes.POINTER(ctypes.c_int16))
    rc = lib.capy_limiter_process_stereo(in_ptr, n, ceiling, att, rel, st_ptr, out_ptr)
    if rc != 0:
        return None
    return out_pcm


def canvas_downsample_2x(
    src_rows: bytearray | bytes, width: int, height: int
) -> bytes | None:
    lib = _load()
    if lib is None:
        return None
    expected = width * 2 * height * 2 * 3
    if len(src_rows) != expected:
        return None
    dst = bytearray(width * height * 3)
    src_buf = (
        (ctypes.c_uint8 * expected).from_buffer(src_rows)
        if isinstance(src_rows, bytearray)
        else (ctypes.c_uint8 * expected).from_buffer_copy(src_rows)
    )
    dst_buf = (ctypes.c_uint8 * len(dst)).from_buffer(dst)
    rc = lib.capy_canvas_downsample_2x(src_buf, dst_buf, width, height)
    if rc != 0:
        return None
    return bytes(dst)


def wordle_pack_candidates(candidates: Sequence[str]) -> bytes:
    """Pack 5-letter ASCII words into a flat contiguous N*5 bytes buffer."""
    return "".join(candidates).encode("ascii")


def wordle_histogram(
    packed_cands: bytes, n_cands: int, guess: str
) -> tuple[array[int], int, int] | None:
    lib = _load()
    if lib is None or len(guess) != 5 or len(packed_cands) != n_cands * 5:
        return None
    counts = array("i", [0]) * 243
    max_b = ctypes.c_int32(0)
    b_cnt = ctypes.c_int32(0)
    guess_b = guess.encode("ascii")
    c_ptr = ctypes.cast(ctypes.c_char_p(packed_cands), ctypes.POINTER(ctypes.c_uint8))
    g_ptr = ctypes.cast(ctypes.c_char_p(guess_b), ctypes.POINTER(ctypes.c_uint8))
    cnt_ptr = ctypes.cast(counts.buffer_info()[0], ctypes.POINTER(ctypes.c_int32))
    rc = lib.capy_wordle_histogram(
        c_ptr,
        n_cands,
        g_ptr,
        cnt_ptr,
        ctypes.byref(max_b),
        ctypes.byref(b_cnt),
    )
    if rc != 0:
        return None
    return counts, int(max_b.value), int(b_cnt.value)


def wordle_eval_stats(
    packed_cands: bytes, n_cands: int, guess: str
) -> tuple[int, array[int], array[float]] | None:
    """Return `(rc, counts_243, stats_13)` where `rc==1` means useless guess."""
    lib = _load()
    if lib is None or len(guess) != 5 or len(packed_cands) != n_cands * 5:
        return None
    counts = array("i", [0]) * 243
    stats = array("d", [0.0]) * 13
    guess_b = guess.encode("ascii")
    c_ptr = ctypes.cast(ctypes.c_char_p(packed_cands), ctypes.POINTER(ctypes.c_uint8))
    g_ptr = ctypes.cast(ctypes.c_char_p(guess_b), ctypes.POINTER(ctypes.c_uint8))
    cnt_ptr = ctypes.cast(counts.buffer_info()[0], ctypes.POINTER(ctypes.c_int32))
    st_ptr = ctypes.cast(stats.buffer_info()[0], ctypes.POINTER(ctypes.c_double))
    rc = lib.capy_wordle_eval_stats(c_ptr, n_cands, g_ptr, cnt_ptr, st_ptr)
    if rc < 0:
        return None
    return int(rc), counts, stats


def wordle_filter_indices(
    packed_cands: bytes, n_cands: int, guess: str, target_pat: int
) -> list[int] | None:
    lib = _load()
    if lib is None or len(guess) != 5 or len(packed_cands) != n_cands * 5:
        return None
    out_idx = array("i", [0]) * n_cands
    guess_b = guess.encode("ascii")
    c_ptr = ctypes.cast(ctypes.c_char_p(packed_cands), ctypes.POINTER(ctypes.c_uint8))
    g_ptr = ctypes.cast(ctypes.c_char_p(guess_b), ctypes.POINTER(ctypes.c_uint8))
    out_ptr = ctypes.cast(out_idx.buffer_info()[0], ctypes.POINTER(ctypes.c_int32))
    kept = lib.capy_wordle_filter_indices(c_ptr, n_cands, g_ptr, target_pat, out_ptr)
    if kept < 0:
        return None
    return out_idx[:kept].tolist()


def hanabi_distribution(
    deck: Sequence[int],
    masks: Sequence[int],
    hand_len: int,
) -> tuple[float, list[list[float]]] | None:
    lib = _load()
    if lib is None or hand_len <= 0 or hand_len > 6 or len(deck) > 64:
        return None
    deck_arr = array("B", deck)
    mask_arr = array("I", masks)
    prob_flat = array("d", [0.0]) * (hand_len * 25)
    total = ctypes.c_double(0.0)
    d_ptr = ctypes.cast(deck_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_uint8))
    m_ptr = ctypes.cast(mask_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_uint32))
    p_ptr = ctypes.cast(prob_flat.buffer_info()[0], ctypes.POINTER(ctypes.c_double))
    rc = lib.capy_hanabi_distribution(
        d_ptr, m_ptr, len(deck), hand_len, p_ptr, ctypes.byref(total)
    )
    if rc != 0:
        return None
    tot = float(total.value)
    if tot <= 0.0:
        return 0.0, []
    rows = [prob_flat[i * 25 : (i + 1) * 25].tolist() for i in range(hand_len)]
    return tot, rows


def hanabi_can_match_slot(
    copies: Sequence[int],
    own_masks: Sequence[int],
    slot: int,
    target_mask: int,
) -> bool | None:
    lib = _load()
    if lib is None or len(own_masks) > 6 or len(copies) != 25:
        return None
    c_arr = array("i", copies)
    m_arr = array("I", own_masks)
    c_ptr = ctypes.cast(c_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_int32))
    m_ptr = ctypes.cast(m_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_uint32))
    return bool(
        lib.capy_hanabi_can_match_slot(
            c_ptr, m_ptr, len(own_masks), slot, ctypes.c_uint32(target_mask)
        )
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
    lib = _load()
    if lib is None or len(lut_f32) != 4096 or n <= 0:
        return None
    out = array("f", [0.0]) * n
    l_ptr = ctypes.cast(lut_f32.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
    o_ptr = ctypes.cast(out.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
    if kind == "epiano":
        rc = lib.capy_synth_epiano_note(l_ptr, n, rate, freq, seconds, amp, o_ptr)
    elif kind == "bass":
        rc = lib.capy_synth_bass_note(l_ptr, n, rate, freq, amp, o_ptr)
    elif kind == "bell":
        rc = lib.capy_synth_bell_guide(l_ptr, n, rate, freq, amp, o_ptr)
    else:
        return None
    if rc != 0:
        return None
    return out.tolist()


# ---------------------------------------------------------------------------
# Pass 2: Fused zero-boxing native entry points
# ---------------------------------------------------------------------------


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
    lib = _load()
    if lib is None or len(lut_f32) != 4096 or n <= 0:
        return None
    out = array("f", [0.0]) * n
    l_ptr = ctypes.cast(lut_f32.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
    o_ptr = ctypes.cast(out.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
    if kind == "epiano":
        rc = lib.capy_synth_epiano_note(l_ptr, n, rate, freq, seconds, amp, o_ptr)
    elif kind == "bass":
        rc = lib.capy_synth_bass_note(l_ptr, n, rate, freq, amp, o_ptr)
    elif kind == "bell":
        rc = lib.capy_synth_bell_guide(l_ptr, n, rate, freq, amp, o_ptr)
    else:
        return None
    if rc != 0:
        return None
    return out


def dc_block(samples: Sequence[float], rate: int) -> list[float] | None:
    lib = _load()
    if lib is None or not samples:
        return None
    n = len(samples)
    in_arr = (
        samples
        if isinstance(samples, array) and samples.typecode == "f"
        else array("f", samples)
    )
    out_arr = array("f", [0.0]) * n
    in_p = ctypes.cast(in_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
    out_p = ctypes.cast(out_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
    if lib.capy_dc_block(in_p, out_p, n, rate) != 0:
        return None
    return out_arr.tolist()


def biquad_highpass(
    samples: Sequence[float], rate: int, cutoff_hz: float
) -> list[float] | None:
    lib = _load()
    if lib is None or not samples:
        return None
    n = len(samples)
    in_arr = (
        samples
        if isinstance(samples, array) and samples.typecode == "f"
        else array("f", samples)
    )
    out_arr = array("f", [0.0]) * n
    in_p = ctypes.cast(in_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
    out_p = ctypes.cast(out_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
    if lib.capy_biquad_highpass(in_p, out_p, n, rate, cutoff_hz) != 0:
        return None
    return out_arr.tolist()


def frame_rms(
    samples: Sequence[float], hop: int, win: int, n_frames: int
) -> list[float] | None:
    lib = _load()
    if lib is None or not samples or n_frames <= 0:
        return None
    in_arr = (
        samples
        if isinstance(samples, array) and samples.typecode == "f"
        else array("f", samples)
    )
    out_arr = array("f", [0.0]) * n_frames
    in_p = ctypes.cast(in_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
    out_p = ctypes.cast(out_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
    if lib.capy_frame_rms(in_p, len(in_arr), hop, win, n_frames, out_p) != 0:
        return None
    return out_arr.tolist()


def estimate_f0_track(
    samples: Sequence[float], rate: int
) -> tuple[list[float], int] | None:
    """Single-call fused biquad + decimate + AVX2 YIN + Viterbi + median F0 tracker."""
    lib = _load()
    if lib is None or not samples or rate <= 0:
        return None
    in_arr = (
        samples
        if isinstance(samples, array) and samples.typecode == "f"
        else array("f", samples)
    )
    n = len(in_arr)
    max_frames = max(64, n // max(1, round(rate * 0.010)) + 16)
    f0_arr = array("f", [0.0]) * max_frames
    hop_out = ctypes.c_int32(0)
    in_p = ctypes.cast(in_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
    f0_p = ctypes.cast(f0_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
    cnt = lib.capy_estimate_f0_track(
        in_p, n, rate, f0_p, max_frames, ctypes.byref(hop_out)
    )
    if cnt < 0:
        return None
    return f0_arr[:cnt].tolist(), int(hop_out.value)


def measure_lufs_mono(
    samples: array[int],
    rate: int,
    biquad1: tuple[float, float, float, float, float],
    biquad2: tuple[float, float, float, float, float],
) -> float | None:
    lib = _load()
    if lib is None or samples.typecode != "h":
        return None
    lufs = ctypes.c_double(-70.0)
    s_p = ctypes.cast(samples.buffer_info()[0], ctypes.POINTER(ctypes.c_int16))
    rc = lib.capy_measure_lufs_mono(
        s_p,
        len(samples),
        rate,
        *biquad1,
        *biquad2,
        ctypes.byref(lufs),
    )
    if rc != 0:
        return None
    return float(lufs.value)


def lookahead_limit_pcm16(
    samples: array[int],
    rate: int,
    gain: float,
    ceiling: float,
    lookahead_ms: float = 2.5,
    release_ms: float = 45.0,
) -> array[int] | None:
    lib = _load()
    if lib is None or not samples or samples.typecode != "h":
        return None
    n = len(samples)
    out = array("h", [0]) * n
    in_p = ctypes.cast(samples.buffer_info()[0], ctypes.POINTER(ctypes.c_int16))
    out_p = ctypes.cast(out.buffer_info()[0], ctypes.POINTER(ctypes.c_int16))
    rc = lib.capy_lookahead_limit_pcm16(
        in_p, out_p, n, rate, gain, ceiling, lookahead_ms, release_ms
    )
    if rc != 0:
        return None
    return out


def halfband_upsample_2x_offline(
    samples: array[int], taps_f32: array[float]
) -> array[int] | None:
    lib = _load()
    half = len(taps_f32)
    if lib is None or not samples or samples.typecode != "h" or not (0 < half <= 32):
        return None
    n = len(samples)
    out = array("h", [0]) * (2 * n)
    in_p = ctypes.cast(samples.buffer_info()[0], ctypes.POINTER(ctypes.c_int16))
    out_p = ctypes.cast(out.buffer_info()[0], ctypes.POINTER(ctypes.c_int16))
    t_p = ctypes.cast(taps_f32.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
    if lib.capy_halfband_upsample_2x_offline(in_p, out_p, n, t_p, half) != 0:
        return None
    return out


def halfband_upsample_2x_stream(
    samples: array[int], taps_f32: array[float], hist: array[float]
) -> array[int] | None:
    lib = _load()
    half = len(taps_f32)
    if (
        lib is None
        or not samples
        or samples.typecode != "h"
        or not (0 < half <= 32)
        or len(hist) != 2 * half
    ):
        return None
    n = len(samples)
    out = array("h", [0]) * (2 * n)
    in_p = ctypes.cast(samples.buffer_info()[0], ctypes.POINTER(ctypes.c_int16))
    out_p = ctypes.cast(out.buffer_info()[0], ctypes.POINTER(ctypes.c_int16))
    t_p = ctypes.cast(taps_f32.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
    h_p = ctypes.cast(hist.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
    if lib.capy_halfband_upsample_2x_stream(in_p, out_p, n, t_p, half, h_p) != 0:
        return None
    return out


def mono_to_stereo_pcm16(mono: array[int]) -> bytes | None:
    lib = _load()
    if lib is None or mono.typecode != "h":
        return None
    n = len(mono)
    if n == 0:
        return b""
    out = array("h", [0]) * (2 * n)
    m_p = ctypes.cast(mono.buffer_info()[0], ctypes.POINTER(ctypes.c_int16))
    s_p = ctypes.cast(out.buffer_info()[0], ctypes.POINTER(ctypes.c_int16))
    if lib.capy_mono_to_stereo_pcm16(m_p, s_p, n) != 0:
        return None
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


def mix_into_stereo(
    left: array[float],
    right: array[float],
    buf: array[float],
    offset: int,
    gl: float,
    gr: float,
) -> bool:
    lib = _load()
    if lib is None or not buf:
        return False
    l_p = ctypes.cast(left.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
    r_p = ctypes.cast(right.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
    b_p = ctypes.cast(buf.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
    return (
        lib.capy_mix_into_stereo(
            l_p,
            r_p,
            len(left),
            b_p,
            len(buf),
            offset,
            ctypes.c_float(gl),
            ctypes.c_float(gr),
        )
        == 0
    )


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
    lib = _load()
    if lib is None or sys.byteorder != "little":
        return None
    need = n_pairs * 2
    out: array[int] | None = getattr(_TLS, "mix_out", None)
    if out is None or len(out) != need:
        out = array("h", [0]) * need
        _TLS.mix_out = out
    sp_p = (
        ctypes.cast(ctypes.c_char_p(speech_pcm), _C_INT16_P)
        if speech_pcm
        else _NULL_I16
    )
    mu_p = (
        ctypes.cast(ctypes.c_char_p(music_pcm), _C_INT16_P) if music_pcm else _NULL_I16
    )
    cr_p = ctypes.cast(cos_ramp_f32.buffer_info()[0], _C_FLOAT_P)
    fi_p = ctypes.cast(fade_in_f32.buffer_info()[0], _C_FLOAT_P)
    st_p = ctypes.cast(state.buffer_info()[0], _C_DOUBLE_P)
    out_p = ctypes.cast(out.buffer_info()[0], _C_INT16_P)
    rc = lib.capy_mix_and_limit_frame(
        sp_p,
        1 if speech_pcm else 0,
        mu_p,
        1 if music_pcm else 0,
        n_pairs,
        start_gain,
        end_gain,
        sp_gain,
        fade_in_n,
        cr_p,
        fi_p,
        ceiling,
        att,
        rel,
        st_p,
        out_p,
    )
    if rc != 0:
        return None
    return out.tobytes()


def wordle_eval_batch(
    packed_cands: bytes, n_cands: int, packed_pool: bytes, n_pool: int
) -> tuple[array[float], array[int]] | None:
    """Single-call batch Wordle evaluator for all `n_pool` guesses at once."""
    lib = _load()
    if (
        lib is None
        or n_cands <= 0
        or n_pool <= 0
        or len(packed_cands) != n_cands * 5
        or len(packed_pool) != n_pool * 5
    ):
        return None
    stats = array("d", [0.0]) * (n_pool * 13)
    rcs = array("i", [0]) * n_pool
    c_p = ctypes.cast(ctypes.c_char_p(packed_cands), ctypes.POINTER(ctypes.c_uint8))
    p_p = ctypes.cast(ctypes.c_char_p(packed_pool), ctypes.POINTER(ctypes.c_uint8))
    s_p = ctypes.cast(stats.buffer_info()[0], ctypes.POINTER(ctypes.c_double))
    r_p = ctypes.cast(rcs.buffer_info()[0], ctypes.POINTER(ctypes.c_int32))
    if lib.capy_wordle_eval_batch(c_p, n_cands, p_p, n_pool, s_p, r_p) != 0:
        return None
    return stats, rcs


def hanabi_distribution_from_pool(
    pool_25: Sequence[int], allowed_masks: Sequence[int]
) -> tuple[float, list[list[float]]] | None:
    lib = _load()
    hand_len = len(allowed_masks)
    if lib is None or hand_len <= 0 or hand_len > 6 or len(pool_25) != 25:
        return None
    p_arr = array("i", pool_25)
    m_arr = array("I", allowed_masks)
    prob_flat = array("d", [0.0]) * (hand_len * 25)
    total = ctypes.c_double(0.0)
    p_p = ctypes.cast(p_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_int32))
    m_p = ctypes.cast(m_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_uint32))
    o_p = ctypes.cast(prob_flat.buffer_info()[0], ctypes.POINTER(ctypes.c_double))
    if (
        lib.capy_hanabi_distribution_from_pool(
            p_p, m_p, hand_len, o_p, ctypes.byref(total)
        )
        != 0
    ):
        return None
    tot = float(total.value)
    if tot <= 0.0:
        return 0.0, []
    return tot, [prob_flat[i * 25 : (i + 1) * 25].tolist() for i in range(hand_len)]


# ---------------------------------------------------------------------------
# Pass 3: Single-call zero-copy pipelines
# ---------------------------------------------------------------------------


def wordle_prefilter_scores(
    packed_cands: bytes, n_cands: int, packed_allowed: bytes, n_allowed: int
) -> array[float] | None:
    lib = _load()
    if (
        lib is None
        or n_cands <= 0
        or n_allowed <= 0
        or len(packed_cands) != n_cands * 5
        or len(packed_allowed) != n_allowed * 5
    ):
        return None
    out = array("d", [0.0]) * n_allowed
    c_p = ctypes.cast(ctypes.c_char_p(packed_cands), ctypes.POINTER(ctypes.c_uint8))
    a_p = ctypes.cast(ctypes.c_char_p(packed_allowed), ctypes.POINTER(ctypes.c_uint8))
    o_p = ctypes.cast(out.buffer_info()[0], ctypes.POINTER(ctypes.c_double))
    if lib.capy_wordle_prefilter_scores(c_p, n_cands, a_p, n_allowed, o_p) != 0:
        return None
    return out


def extract_vocal_features_pcm16(
    pcm_raw: bytes, rate: int
) -> tuple[list[float], list[float], int] | None:
    """Single-call vocal decode -> DC-block -> 2x HP(260Hz) -> RMS + fused F0."""
    lib = _load()
    if lib is None or not pcm_raw or rate <= 0 or sys.byteorder != "little":
        return None
    n = len(pcm_raw) // 2
    if n <= 0:
        return None
    max_frames = max(64, n // max(1, round(rate * 0.010)) + 32)
    rms_arr = array("f", [0.0]) * max_frames
    f0_arr = array("f", [0.0]) * max_frames
    n_frames_out = ctypes.c_int32(0)
    hop_out = ctypes.c_int32(0)
    in_p = ctypes.cast(ctypes.c_char_p(pcm_raw), ctypes.POINTER(ctypes.c_int16))
    r_p = ctypes.cast(rms_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
    f_p = ctypes.cast(f0_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
    rc = lib.capy_extract_vocal_features_pcm16(
        in_p,
        n,
        rate,
        r_p,
        f_p,
        max_frames,
        ctypes.byref(n_frames_out),
        ctypes.byref(hop_out),
    )
    if rc != 0:
        return None
    nf = int(n_frames_out.value)
    return rms_arr[:nf].tolist(), f0_arr[:nf].tolist(), int(hop_out.value)


def raw_mono_to_voice_pcm_2x(
    raw_pcm: bytes,
    rate: int,
    *,
    target_lufs: float,
    fixed_gain: float | None,
    apply_fades: bool,
    bq1: tuple[float, float, float, float, float],
    bq2: tuple[float, float, float, float, float],
    ceiling: float,
    min_gain: float,
    max_gain: float,
    hb_taps_f32: array[float],
) -> bytes | None:
    """Single-call LUFS -> lookahead limit -> fades -> AVX2 2x upsample -> stereo."""
    lib = _load()
    if lib is None or not raw_pcm or rate <= 0 or sys.byteorder != "little":
        return None
    n = len(raw_pcm) // 2
    if n <= 0:
        return b""
    out = array("h", [0]) * (4 * n)
    in_p = ctypes.cast(ctypes.c_char_p(raw_pcm), ctypes.POINTER(ctypes.c_int16))
    t_p = ctypes.cast(hb_taps_f32.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
    o_p = ctypes.cast(out.buffer_info()[0], ctypes.POINTER(ctypes.c_int16))
    rc = lib.capy_raw_mono_to_voice_pcm_2x(
        in_p,
        n,
        rate,
        target_lufs,
        1 if fixed_gain is not None else 0,
        float(fixed_gain) if fixed_gain is not None else 1.0,
        1 if apply_fades else 0,
        *bq1,
        *bq2,
        ceiling,
        min_gain,
        max_gain,
        t_p,
        len(hb_taps_f32),
        o_p,
    )
    if rc != 0:
        return None
    return out.tobytes()


def td_psola_segment(
    samples: Sequence[float],
    marks: Sequence[tuple[int, int]],
    targets: Sequence[float],
    hop: int,
    rate: int,
    seg_start: int,
    seg_end: int,
) -> list[float] | None:
    lib = _load()
    if lib is None or len(marks) < 2 or seg_end <= seg_start or not targets:
        return None
    s_arr = (
        samples
        if isinstance(samples, array) and samples.typecode == "f"
        else array("f", samples)
    )
    t_arr = (
        targets
        if isinstance(targets, array) and targets.typecode == "f"
        else array("f", targets)
    )
    m_pos = array("i", (m[0] for m in marks))
    m_per = array("i", (m[1] for m in marks))
    out = array("f", [0.0]) * (seg_end - seg_start)
    rc = lib.capy_td_psola_segment(
        ctypes.cast(s_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
        len(s_arr),
        ctypes.cast(m_pos.buffer_info()[0], ctypes.POINTER(ctypes.c_int32)),
        ctypes.cast(m_per.buffer_info()[0], ctypes.POINTER(ctypes.c_int32)),
        len(marks),
        ctypes.cast(t_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
        len(t_arr),
        hop,
        rate,
        seg_start,
        seg_end,
        ctypes.cast(out.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        return None
    return out.tolist()


def lookahead_limit_f32(
    samples: Sequence[float],
    rate: int,
    ceiling: float,
    lookahead_ms: float = 2.5,
    release_ms: float = 45.0,
) -> list[float] | None:
    lib = _load()
    if lib is None or not samples or rate <= 0:
        return None
    n = len(samples)
    in_arr = (
        samples
        if isinstance(samples, array) and samples.typecode == "f"
        else array("f", samples)
    )
    out = array("f", [0.0]) * n
    rc = lib.capy_lookahead_limit_f32(
        ctypes.cast(in_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
        ctypes.cast(out.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
        n,
        rate,
        ceiling,
        lookahead_ms,
        release_ms,
    )
    if rc != 0:
        return None
    return out.tolist()


def normalize_pack_stereo_2x(
    left_24k: Sequence[float],
    right_24k: Sequence[float],
    n: int,
    rate: int,
    *,
    target_lufs: float,
    dual_mono_offset: float,
    bq1: tuple[float, float, float, float, float],
    bq2: tuple[float, float, float, float, float],
    ceiling: float,
    hb_taps_f32: array[float],
) -> tuple[int, bytes] | None:
    """Return `(rc, stereo_pcm48_bytes)` where `rc==1` means silent track."""
    lib = _load()
    if lib is None or n <= 0 or rate <= 0 or sys.byteorder != "little":
        return None
    l_arr = (
        left_24k
        if isinstance(left_24k, array) and left_24k.typecode == "f"
        else array("f", left_24k[:n])
    )
    r_arr = (
        right_24k
        if isinstance(right_24k, array) and right_24k.typecode == "f"
        else array("f", right_24k[:n])
    )
    out = array("h", [0]) * (4 * n)
    rc = lib.capy_normalize_pack_stereo_2x(
        ctypes.cast(l_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
        ctypes.cast(r_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
        n,
        rate,
        target_lufs,
        dual_mono_offset,
        *bq1,
        *bq2,
        ceiling,
        ctypes.cast(hb_taps_f32.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
        len(hb_taps_f32),
        ctypes.cast(out.buffer_info()[0], ctypes.POINTER(ctypes.c_int16)),
    )
    if rc < 0:
        return None
    if rc == 1:
        return 1, b""
    return 0, out.tobytes()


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
    lib = _load()
    if lib is None or len(marks) < 2 or out_len <= 0 or rate <= 0:
        return None
    s_arr = (
        samples
        if isinstance(samples, array) and samples.typecode == "f"
        else array("f", samples)
    )
    t_arr = (
        target_hz_at_out
        if isinstance(target_hz_at_out, array) and target_hz_at_out.typecode == "f"
        else array("f", target_hz_at_out[:out_len])
    )
    m_pos = array("i", (m[0] for m in marks))
    m_per = array("i", (m[1] for m in marks))
    out = array("f", [0.0]) * out_len
    rc = lib.capy_td_psola_warp_segment(
        ctypes.cast(s_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
        len(s_arr),
        ctypes.cast(m_pos.buffer_info()[0], ctypes.POINTER(ctypes.c_int32)),
        ctypes.cast(m_per.buffer_info()[0], ctypes.POINTER(ctypes.c_int32)),
        len(marks),
        out_len,
        ctypes.cast(t_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
        fallback_hz,
        rate,
        min_f0,
        max_f0,
        min_ratio,
        max_ratio,
        ctypes.cast(out.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        return None
    return out.tolist()


def canvas_fill_rect(
    rows: bytearray,
    wide: int,
    clip: tuple[int, int, int, int],
    left: int,
    right: int,
    first_y: int,
    last_y: int,
    colour: tuple[int, int, int],
) -> bool:
    lib = _load()
    if lib is None:
        return False
    buf = _u8_view(rows)
    return (
        lib.capy_canvas_fill_rect(
            buf,
            wide,
            clip[0],
            clip[1],
            clip[2],
            clip[3],
            left,
            right,
            first_y,
            last_y,
            colour[0],
            colour[1],
            colour[2],
        )
        == 0
    )


def canvas_fill_ellipse(
    rows: bytearray,
    wide: int,
    clip: tuple[int, int, int, int],
    cx_s: float,
    cy_s: float,
    rx_s: float,
    ry_s: float,
    first_y: int,
    last_y: int,
    colour: tuple[int, int, int],
) -> bool:
    lib = _load()
    if lib is None:
        return False
    buf = _u8_view(rows)
    return (
        lib.capy_canvas_fill_ellipse(
            buf,
            wide,
            clip[0],
            clip[1],
            clip[2],
            clip[3],
            cx_s,
            cy_s,
            rx_s,
            ry_s,
            first_y,
            last_y,
            colour[0],
            colour[1],
            colour[2],
        )
        == 0
    )


# ---------------------------------------------------------------------------
# Pass 6: Zero-boxing Autotune pipeline & Parody vocal-pocket mixer
# ---------------------------------------------------------------------------


def pcm16_to_f32_dc_block(raw: bytes, rate: int) -> array[float] | None:
    lib = _load()
    if lib is None or not raw or rate <= 0 or sys.byteorder != "little":
        return None
    n = len(raw) // 2
    if n <= 0:
        return array("f")
    out = array("f", [0.0]) * n
    in_p = ctypes.cast(ctypes.c_char_p(raw), ctypes.POINTER(ctypes.c_int16))
    out_p = ctypes.cast(out.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
    if lib.capy_pcm16_to_f32_dc_block(in_p, out_p, n, rate) != 0:
        return None
    return out


def f32_to_pcm16_bytes(samples: Sequence[float]) -> bytes | None:
    lib = _load()
    if lib is None or sys.byteorder != "little":
        return None
    n = len(samples)
    if n == 0:
        return b""
    in_arr = (
        samples
        if isinstance(samples, array) and samples.typecode == "f"
        else array("f", samples)
    )
    out = array("h", [0]) * n
    in_p = ctypes.cast(in_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
    out_p = ctypes.cast(out.buffer_info()[0], ctypes.POINTER(ctypes.c_int16))
    if lib.capy_f32_to_pcm16(in_p, out_p, n) != 0:
        return None
    return out.tobytes()


def place_pitch_marks_arrays(
    samples: Sequence[float],
    f0s: Sequence[float],
    hop: int,
    rate: int,
    seg_start: int,
    seg_end: int,
) -> tuple[array[int], array[int]] | None:
    lib = _load()
    if lib is None or seg_end <= seg_start or not f0s:
        return None
    s_arr = (
        samples
        if isinstance(samples, array) and samples.typecode == "f"
        else array("f", samples)
    )
    f_arr = f0s if isinstance(f0s, array) and f0s.typecode == "f" else array("f", f0s)
    max_marks = max(16, (seg_end - seg_start) // 16 + 16)
    pos_arr = array("i", [0]) * max_marks
    per_arr = array("i", [0]) * max_marks
    n_marks = lib.capy_place_pitch_marks(
        ctypes.cast(s_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
        len(s_arr),
        ctypes.cast(f_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
        len(f_arr),
        hop,
        rate,
        seg_start,
        seg_end,
        ctypes.cast(pos_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_int32)),
        ctypes.cast(per_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_int32)),
        max_marks,
    )
    if n_marks < 0:
        return None
    return pos_arr[:n_marks], per_arr[:n_marks]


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
    lib = _load()
    n_marks = len(m_pos)
    if lib is None or n_marks < 2 or seg_end <= seg_start or not targets:
        return None
    t_arr = (
        targets
        if isinstance(targets, array) and targets.typecode == "f"
        else array("f", targets)
    )
    out = array("f", [0.0]) * (seg_end - seg_start)
    rc = lib.capy_td_psola_segment(
        ctypes.cast(samples.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
        len(samples),
        ctypes.cast(m_pos.buffer_info()[0], ctypes.POINTER(ctypes.c_int32)),
        ctypes.cast(m_per.buffer_info()[0], ctypes.POINTER(ctypes.c_int32)),
        n_marks,
        ctypes.cast(t_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
        len(t_arr),
        hop,
        rate,
        seg_start,
        seg_end,
        ctypes.cast(out.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        return None
    return out


def crossfade_segment_inplace(
    result: array[float],
    orig: array[float],
    shifted: array[float],
    seg_start: int,
    fade: int,
) -> bool:
    lib = _load()
    if lib is None or not shifted:
        return False
    return (
        lib.capy_crossfade_segment(
            ctypes.cast(result.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(orig.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(shifted.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
            seg_start,
            len(shifted),
            fade,
        )
        == 0
    )


def schroeder_reverb_arr(
    samples: array[float], rate: int, wet: float
) -> array[float] | None:
    lib = _load()
    if lib is None or not samples:
        return None
    n = len(samples)
    out_arr = array("f", [0.0]) * n
    rc = lib.capy_schroeder_reverb(
        ctypes.cast(samples.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
        ctypes.cast(out_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
        n,
        rate,
        ctypes.c_float(wet),
    )
    if rc != 0:
        return None
    return out_arr


def parody_add_vocal_phrase(
    vocal_bus: array[float],
    vocal_env: array[float],
    phrase_pcm: bytes,
    off: int,
    target_peak: float = 0.78,
) -> int | None:
    lib = _load()
    if lib is None or not phrase_pcm or sys.byteorder != "little":
        return None
    n_phrase = len(phrase_pcm) // 2
    if n_phrase <= 0:
        return 0
    rc = lib.capy_parody_add_vocal_phrase(
        ctypes.cast(vocal_bus.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
        ctypes.cast(vocal_env.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
        len(vocal_bus),
        ctypes.cast(ctypes.c_char_p(phrase_pcm), ctypes.POINTER(ctypes.c_int16)),
        n_phrase,
        off,
        target_peak,
    )
    if rc < 0:
        return None
    return int(rc)


def parody_mix_vocal_pocket(
    back_l: array[float],
    back_r: array[float],
    vocal_bus: array[float] | None,
    vocal_env: array[float] | None,
    *,
    has_vocals: bool,
    attack: float,
    release: float,
    bg_hi: float,
    bg_lo: float,
    vg: float,
    inst_gain: float,
) -> tuple[array[float], array[float]] | None:
    lib = _load()
    n = min(len(back_l), len(back_r))
    if lib is None or n <= 0:
        return None
    mix_l = array("f", [0.0]) * n
    mix_r = array("f", [0.0]) * n
    null_f = ctypes.POINTER(ctypes.c_float)()
    vb_p = (
        ctypes.cast(vocal_bus.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
        if has_vocals and vocal_bus is not None
        else null_f
    )
    ve_p = (
        ctypes.cast(vocal_env.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
        if has_vocals and vocal_env is not None
        else null_f
    )
    rc = lib.capy_parody_mix_vocal_pocket(
        ctypes.cast(back_l.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
        ctypes.cast(back_r.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
        vb_p,
        ve_p,
        n,
        1 if has_vocals else 0,
        attack,
        release,
        bg_hi,
        bg_lo,
        vg,
        inst_gain,
        ctypes.cast(mix_l.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
        ctypes.cast(mix_r.buffer_info()[0], ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        return None
    return mix_l, mix_r


# ---------------------------------------------------------------------------
# Pass 7: Canvas ring/polygon scanlines & fused warp_and_pitch_wav word step
# ---------------------------------------------------------------------------


def canvas_fill_ring(
    rows: bytearray,
    wide: int,
    clip: tuple[int, int, int, int],
    cx_s: float,
    cy_s: float,
    outer_s: float,
    inner_s: float,
    first_y: int,
    last_y: int,
    colour: tuple[int, int, int],
) -> bool:
    lib = _load()
    if lib is None:
        return False
    buf = _u8_view(rows)
    return (
        lib.capy_canvas_fill_ring(
            buf,
            wide,
            clip[0],
            clip[1],
            clip[2],
            clip[3],
            cx_s,
            cy_s,
            outer_s,
            inner_s,
            first_y,
            last_y,
            colour[0],
            colour[1],
            colour[2],
        )
        == 0
    )


def canvas_fill_polygon(
    rows: bytearray,
    wide: int,
    clip: tuple[int, int, int, int],
    points: Sequence[tuple[float, float]],
    scale: float,
    first_y: int,
    last_y: int,
    colour: tuple[int, int, int],
) -> bool:
    lib = _load()
    n_pts = len(points)
    if lib is None or n_pts < 3:
        return False
    pts_arr = array("d")
    for px, py in points:
        pts_arr.append(px)
        pts_arr.append(py)
    buf = _u8_view(rows)
    return (
        lib.capy_canvas_fill_polygon(
            buf,
            wide,
            clip[0],
            clip[1],
            clip[2],
            clip[3],
            ctypes.cast(pts_arr.buffer_info()[0], _C_DOUBLE_P),
            n_pts,
            scale,
            first_y,
            last_y,
            colour[0],
            colour[1],
            colour[2],
        )
        == 0
    )


def warp_word_into_mix(
    samples: array[float],
    f0s_arr: array[float],
    hop: int,
    rate: int,
    smooth_ref_arr: array[float],
    target_f0_hop_sec: float,
    voice_med_hz: float,
    src_s: int,
    src_e: int,
    tgt_s: int,
    tgt_len: int,
    fade_samples: int,
    *,
    min_f0: float,
    max_f0: float,
    min_ratio: float,
    max_ratio: float,
    out_mix: array[float],
) -> bool:
    lib = _load()
    if lib is None or tgt_len <= 0 or src_e <= src_s:
        return False
    ref_p = (
        ctypes.cast(smooth_ref_arr.buffer_info()[0], _C_FLOAT_P)
        if len(smooth_ref_arr) > 0
        else ctypes.POINTER(ctypes.c_float)()
    )
    rc = lib.capy_warp_word_into_mix(
        ctypes.cast(samples.buffer_info()[0], _C_FLOAT_P),
        len(samples),
        ctypes.cast(f0s_arr.buffer_info()[0], _C_FLOAT_P),
        len(f0s_arr),
        hop,
        rate,
        ref_p,
        len(smooth_ref_arr),
        target_f0_hop_sec,
        voice_med_hz,
        src_s,
        src_e,
        tgt_s,
        tgt_len,
        fade_samples,
        min_f0,
        max_f0,
        min_ratio,
        max_ratio,
        ctypes.cast(out_mix.buffer_info()[0], _C_FLOAT_P),
        len(out_mix),
    )
    return rc == 0
