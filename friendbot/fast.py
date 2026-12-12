"""Zero-copy ctypes wrapper over libcapyfast (Zen 3 AVX2/FMA3/BMI1/POPCNT kernels).

Automatically releases the Python GIL on every native call and falls back cleanly
to pure Python whenever the shared library is absent or disabled (`CAPYSLOP_FAST=0`).
"""

from __future__ import annotations

import ctypes
import logging
import os
import sys
from array import array
from collections.abc import Sequence
from pathlib import Path

log = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent
_LIB_EXT = ".dylib" if sys.platform == "darwin" else ".so"

_LIB: ctypes.CDLL | None = None
_ISA: str = "python-fallback"
_LOADED: bool = False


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
