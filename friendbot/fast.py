"""Zero-copy ctypes wrapper over libcapyfast (Zen 3 AVX2/FMA3/BMI2 & ARM NEON).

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
from typing import Any

log = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent
_LIB_EXT = ".dylib" if sys.platform == "darwin" else ".so"

_LIB: ctypes.CDLL | None = None
_EXT: Any = None
_EXT_LOADED: bool = False
_ISA: str = "python-fallback"
_LOADED: bool = False

_VP = ctypes.c_void_p
_NULL_H: Any = None
_NULL_F: Any = None
_TLS = threading.local()
_U8_TYPES: dict[int, type[ctypes.Array[ctypes.c_uint8]]] = {}

_CTYPES: dict[str, Any] = {
    "f*": _VP,
    "d*": _VP,
    "h*": _VP,
    "i*": _VP,
    "B*": _VP,
    "I*": _VP,
    "q*": _VP,
    "Q*": _VP,
    "v*": _VP,
    "i": ctypes.c_int,
    "d": ctypes.c_double,
    "f": ctypes.c_float,
    "B": ctypes.c_uint8,
    "I": ctypes.c_uint32,
    "q": ctypes.c_int64,
    "Q": ctypes.c_uint64,
    "s": ctypes.c_char_p,
    "v": None,
}

# Declarative C ABI table: symbol -> (space-separated arg tokens, return token).
# Numeric prefixes (e.g. "10d", "8i") repeat the trailing type token.
_ABI_SPECS: dict[str, tuple[str, str]] = {
    "capy_fast_isa_info": ("", "s"),
    "capy_yin_diff_cmndf": ("f* 4i d* d*", "i"),
    "capy_biquad_lowpass": ("f* f* 2i d", "i"),
    "capy_biquad_highpass": ("f* f* 2i d", "i"),
    "capy_dc_block": ("f* f* 2i", "i"),
    "capy_schroeder_reverb": ("f* f* 2i f", "i"),
    "capy_limiter_process_stereo": ("f* i 3d d* h*", "i"),
    "capy_canvas_downsample_2x": ("B* B* 2i", "i"),
    "capy_canvas_fill_rect": ("B* 9i 3B", "i"),
    "capy_canvas_fill_fade": ("B* 7i 6B", "i"),
    "capy_canvas_fill_ellipse": ("B* 5i 4d 2i 3B", "i"),
    "capy_canvas_fill_ring": ("B* 5i 4d 2i 3B", "i"),
    "capy_canvas_fill_polygon": ("B* 5i d* i d 2i 3B", "i"),
    "capy_wordle_histogram": ("B* i B* i* i* i*", "i"),
    "capy_wordle_eval_stats": ("B* i B* i* d*", "i"),
    "capy_wordle_filter_indices": ("B* i B* i i*", "i"),
    "capy_wordle_eval_batch": ("B* i B* i d* i*", "i"),
    "capy_wordle_prefilter_scores": ("B* i B* i d*", "i"),
    "capy_wordle_rank_avg_top_k": ("B* i B* 2i i* d*", "i"),
    "capy_wordle_rank_strategy_top_k": ("B* i B* 3i i* d*", "i"),
    "capy_wordle_rank_full_top_k": ("B* i B* 3i B* 2i d* i* d*", "i"),
    "capy_png_pack_scanlines": ("B* B* 2i", "i"),
    "capy_stream_conv_create": ("i 3d f* i", "v*"),
    "capy_stream_conv_destroy": ("v*", "v"),
    "capy_stream_conv_process_2x": ("v* h* i d h*", "i"),
    "capy_resample_poly_sinc": ("h* 3i h* i", "i"),
    "capy_waveform_rms": ("h* 2i B*", "i"),
    "capy_active_rms": ("h* 2i d", "d"),
    "capy_fade_mono_pcm": ("h* 3i", "i"),
    "capy_sfx_chord_samples": ("d* 3i d i h*", "i"),
    "capy_sfx_bitcrushed_waiting": ("2i h*", "i"),
    "capy_damerau_levenshtein_bounded_u32": ("I* i I* 2i", "i"),
    "capy_fuzzy_min_dist_batch_ascii": ("B* 2i B* 2i* I* i", "i"),
    "capy_karaoke_fuzzy_catalog_scan": (
        "B* 2i* I* i* i B* i B* 2i* I* i* B* 2i* I* B* 2i* I* i 2f*",
        "i",
    ),
    "capy_karaoke_stage3_catalog_scan": (
        "B* i B* i B* 2i* i B* 2i* B* 2i* B* 2i* B* 2i* B* 3i* B* 3i* i 3f*",
        "i",
    ),
    "capy_encode_png_rgb24": ("B* 2i B* q", "q"),
    "capy_synth_notes_batch": ("f* 2i* i 3d* Q* i", "i"),
    "capy_hanabi_distribution": ("B* I* 2i d* d*", "i"),
    "capy_hanabi_distribution_from_pool": ("i* I* i d* d*", "i"),
    "capy_hanabi_can_match_slot": ("i* I* 2i I", "i"),
    "capy_synth_epiano_note": ("f* 2i 3d f*", "i"),
    "capy_synth_bass_note": ("f* 2i 2d f*", "i"),
    "capy_synth_bell_guide": ("f* 2i 2d f*", "i"),
    "capy_frame_rms": ("f* 4i f*", "i"),
    "capy_estimate_f0_track": ("f* 2i f* i i*", "i"),
    "capy_measure_lufs_mono": ("h* 2i 10d d*", "i"),
    "capy_lookahead_limit_pcm16": ("h* h* 2i 4d", "i"),
    "capy_lookahead_limit_f32": ("f* f* 2i 3d", "i"),
    "capy_halfband_upsample_2x_offline": ("h* h* i f* i", "i"),
    "capy_halfband_upsample_2x_stream": ("h* h* i f* i f*", "i"),
    "capy_mono_to_stereo_pcm16": ("h* h* i", "i"),
    "capy_mix_into_stereo": ("f* f* i f* 2i 2f", "i"),
    "capy_mix_into_stereo_batch": ("f* f* i Q* 2i* 2f* i", "i"),
    "capy_stereo_cosine_fade_tail": ("f* f* 2i", "i"),
    "capy_mix_and_limit_frame": ("h* i h* 2i 3d i f* f* 3d d* h*", "i"),
    "capy_extract_vocal_features_pcm16": ("h* 2i f* f* i i* i*", "i"),
    "capy_extract_vocal_features_pcm16_full": ("h* 2i 4f* i i* i*", "i"),
    "capy_raw_mono_to_voice_pcm_2x": ("h* 2i d i d i 13d f* i h*", "i"),
    "capy_normalize_pack_stereo_2x": ("f* f* 2i 13d f* i h*", "i"),
    "capy_td_psola_segment": ("f* i i* i* i f* 5i f*", "i"),
    "capy_td_psola_warp_segment": ("f* i i* i* 2i f* d i 4d f*", "i"),
    "capy_pcm16_to_f32_dc_block": ("h* f* 2i", "i"),
    "capy_f32_to_pcm16": ("f* h* i", "i"),
    "capy_place_pitch_marks": ("f* i f* 5i i* i* i", "i"),
    "capy_crossfade_segment": ("f* f* f* 3i", "i"),
    "capy_parody_add_vocal_phrase": ("f* f* i h* 2i d", "i"),
    "capy_parody_mix_vocal_pocket": ("f* f* f* f* 2i 6d f* f*", "i"),
    "capy_warp_word_into_mix": ("f* i f* 3i f* i 2d 5i 4d f* i", "i"),
    "capy_karaoke_align_grid": ("f* f* i d d* d* i 2d d*", "i"),
    "capy_gcra_create": ("i", "v*"),
    "capy_gcra_destroy": ("v*", "v"),
    "capy_gcra_reset": ("v*", "v"),
    "capy_gcra_check_pair": ("v* 2Q q i 4q q*", "i"),
    "capy_gcra_eval_batch": ("v* 2Q* q* i* i 4q B* q*", "i"),
    "capy_wc_plan_deletes": ("2Q* B* i Q i Q* 3i* Q* i*", "i"),
    "capy_wheel_create": ("i q", "v*"),
    "capy_wheel_destroy": ("v*", "v"),
    "capy_wheel_size": ("v*", "i"),
    "capy_wheel_enqueue": ("v* 2Q q B", "i"),
    "capy_wheel_enqueue_batch": ("v* 2Q* q* B* i", "i"),
    "capy_wheel_cancel": ("v* Q", "i"),
    "capy_wheel_cancel_batch": ("v* Q* i", "i"),
    "capy_wheel_set_lease": ("v* Q i q", "i"),
    "capy_wheel_advance": ("v* q 2Q* B* i", "i"),
}


def _parse_sig(spec: str) -> list[Any]:
    out: list[Any] = []
    for tok in spec.split():
        i = 0
        while i < len(tok) and tok[i].isdigit():
            i += 1
        rep = int(tok[:i]) if i else 1
        out.extend([_CTYPES[tok[i:]]] * rep)
    return out


_FNS: dict[str, Any] = {}
_ENV_DISABLED = frozenset({"0", "false", "no", "off"})
_ENVIRON_GET = os.environ.get


def _configure_signatures(lib: ctypes.CDLL) -> None:
    _FNS.clear()
    for name, (args_spec, res_spec) in _ABI_SPECS.items():
        fn = getattr(lib, name)
        fn.argtypes = _parse_sig(args_spec)
        fn.restype = _CTYPES[res_spec]
        _FNS[name] = fn


def _u8_view(rows: bytearray) -> ctypes.Array[ctypes.c_uint8]:
    n = len(rows)
    arr_t = _U8_TYPES.get(n)
    if arr_t is None:
        arr_t = ctypes.c_uint8 * n
        if len(_U8_TYPES) < 64:
            _U8_TYPES[n] = arr_t
    return arr_t.from_buffer(rows)


def _env_enabled() -> bool:
    val = _ENVIRON_GET("CAPYSLOP_FAST")
    if val is None or val == "1":
        return True
    if val == "0":
        return False
    return val.strip().casefold() not in _ENV_DISABLED


def _ext() -> Any:
    global _EXT, _EXT_LOADED
    if not _env_enabled():
        return None
    if _EXT_LOADED:
        return _EXT
    _EXT_LOADED = True
    try:
        from friendbot import _capyfast_ext  # type: ignore[attr-defined]

        _EXT = _capyfast_ext
        log.info("Loaded _capyfast_ext (%s)", _EXT.isa_info())
    except ImportError:
        _EXT = None
    return _EXT


def _load() -> ctypes.CDLL | None:
    global _LIB, _ISA, _LOADED
    if not _env_enabled():
        return None
    if _LOADED:
        return _LIB
    _LOADED = True
    candidates = [_HERE / f"libcapyfast{_LIB_EXT}"]
    if env_lib := os.environ.get("CAPY_FAST_LIB", "").strip():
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


def has_c_ext() -> bool:
    return _ext() is not None


def isa_info() -> str:
    return _ISA if _load() is not None else "python-fallback"


# ---------------------------------------------------------------------------
# Zero-copy buffer & pointer helpers
# ---------------------------------------------------------------------------


def _f32(seq: Sequence[float]) -> array[float]:
    return seq if isinstance(seq, array) and seq.typecode == "f" else array("f", seq)


def _pf(a: array[Any]) -> int:
    return a.buffer_info()[0]


def _pd(a: array[Any]) -> int:
    return a.buffer_info()[0]


def _ph(a: array[Any]) -> int:
    return a.buffer_info()[0]


def _pi(a: array[Any]) -> int:
    return a.buffer_info()[0]


def _pB(a: array[Any]) -> int:
    return a.buffer_info()[0]


def _pI(a: array[Any]) -> int:
    return a.buffer_info()[0]


def _bh(b: bytes) -> bytes:
    return b


def _bB(b: bytes) -> bytes:
    return b


def _f32_map(
    fn_name: str, samples: Sequence[float], *extra: Any
) -> array[float] | None:
    lib = _load()
    if lib is None or not samples:
        return None
    in_arr = _f32(samples)
    out = array("f", [0.0]) * len(in_arr)
    if getattr(lib, fn_name)(_pf(in_arr), _pf(out), len(in_arr), *extra) != 0:
        return None
    return out


def _canvas_fill(
    fn_name: str,
    rows: bytearray,
    wide: int,
    clip: tuple[int, int, int, int],
    *args: Any,
    rows_view: ctypes.Array[ctypes.c_uint8] | None = None,
) -> bool:
    lib = _load()
    if lib is None:
        return False
    fn = _FNS.get(fn_name) or getattr(lib, fn_name)
    return (
        fn(rows_view if rows_view is not None else _u8_view(rows), wide, *clip, *args)
        == 0
    )


# ---------------------------------------------------------------------------
# Public kernel entry points (return None / False when native unavailable)
# ---------------------------------------------------------------------------


def yin_diff_cmndf(
    ds_f32: array[float], start: int, win: int, max_lag: int
) -> tuple[float, array[float]] | None:
    lib = _load()
    if lib is None:
        return None
    cmndf = array("d", [0.0]) * (max_lag + 1)
    rms = ctypes.c_double(0.0)
    rc = lib.capy_yin_diff_cmndf(
        _pf(ds_f32), len(ds_f32), start, win, max_lag, _pd(cmndf), ctypes.byref(rms)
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
    lib = _load()
    if lib is None:
        return None
    in_arr = _f32(buf)
    out = array("h", [0]) * len(in_arr)
    rc = lib.capy_limiter_process_stereo(
        _pf(in_arr), len(in_arr), ceiling, att, rel, _pd(state), _ph(out)
    )
    return out if rc == 0 else None


def canvas_downsample_2x(
    src_rows: bytearray | bytes, width: int, height: int
) -> bytes | None:
    expected = width * 2 * height * 2 * 3
    if len(src_rows) != expected:
        return None
    ext = _ext()
    if ext is not None:
        return ext.canvas_downsample_2x(src_rows, width, height)
    lib = _load()
    if lib is None:
        return None
    dst = bytearray(width * height * 3)
    src_t = ctypes.c_uint8 * expected
    src_buf = (
        src_t.from_buffer(src_rows)
        if isinstance(src_rows, bytearray)
        else src_t.from_buffer_copy(src_rows)
    )
    rc = lib.capy_canvas_downsample_2x(
        src_buf, (ctypes.c_uint8 * len(dst)).from_buffer(dst), width, height
    )
    return bytes(dst) if rc == 0 else None


def encode_png_rgb24(pixels: bytes, width: int, height: int) -> bytes | None:
    """Multi-core SIMD RFC 2083/1951 PNG encoder (bit-exact decode, 20-35x faster)."""
    if width <= 0 or height <= 0 or len(pixels) != width * height * 3:
        return None
    ext = _ext()
    if ext is not None:
        return ext.encode_png_rgb24(pixels, width, height)
    lib = _load()
    if lib is None:
        return None
    raw_total = height * (width * 3 + 1)
    cap = raw_total + (raw_total >> 3) + 4096
    out = bytearray(cap)
    n = int(
        lib.capy_encode_png_rgb24(
            pixels, width, height, (ctypes.c_uint8 * cap).from_buffer(out), cap
        )
    )
    return bytes(memoryview(out)[:n]) if n > 0 else None


def canvas_u8_view(rows: bytearray) -> ctypes.Array[ctypes.c_uint8]:
    """Return a reusable ctypes u8 view over a Canvas bytearray (zero-copy)."""
    return _u8_view(rows)


def canvas_fill_rect(
    rows: bytearray,
    wide: int,
    clip: tuple[int, int, int, int],
    left: int,
    right: int,
    first_y: int,
    last_y: int,
    colour: tuple[int, int, int],
    *,
    rows_view: ctypes.Array[ctypes.c_uint8] | None = None,
) -> bool:
    ext = _ext()
    if ext is not None:
        return bool(
            ext.canvas_fill_rect(
                rows,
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
        )
    return _canvas_fill(
        "capy_canvas_fill_rect",
        rows,
        wide,
        clip,
        left,
        right,
        first_y,
        last_y,
        *colour,
        rows_view=rows_view,
    )


def canvas_fill_fade(
    rows: bytearray,
    wide: int,
    clip: tuple[int, int, int, int],
    first_y: int,
    last_y: int,
    first: tuple[int, int, int],
    last: tuple[int, int, int],
    *,
    rows_view: ctypes.Array[ctypes.c_uint8] | None = None,
) -> bool:
    ext = _ext()
    if ext is not None:
        return bool(
            ext.canvas_fill_fade(
                rows,
                wide,
                clip[0],
                clip[1],
                clip[2],
                clip[3],
                first_y,
                last_y,
                first[0],
                first[1],
                first[2],
                last[0],
                last[1],
                last[2],
            )
        )
    return _canvas_fill(
        "capy_canvas_fill_fade",
        rows,
        wide,
        clip,
        first_y,
        last_y,
        *first,
        *last,
        rows_view=rows_view,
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
    *,
    rows_view: ctypes.Array[ctypes.c_uint8] | None = None,
) -> bool:
    ext = _ext()
    if ext is not None:
        return bool(
            ext.canvas_fill_ellipse(
                rows,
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
        )
    return _canvas_fill(
        "capy_canvas_fill_ellipse",
        rows,
        wide,
        clip,
        cx_s,
        cy_s,
        rx_s,
        ry_s,
        first_y,
        last_y,
        *colour,
        rows_view=rows_view,
    )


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
    *,
    rows_view: ctypes.Array[ctypes.c_uint8] | None = None,
) -> bool:
    ext = _ext()
    if ext is not None:
        return bool(
            ext.canvas_fill_ring(
                rows,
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
        )
    return _canvas_fill(
        "capy_canvas_fill_ring",
        rows,
        wide,
        clip,
        cx_s,
        cy_s,
        outer_s,
        inner_s,
        first_y,
        last_y,
        *colour,
        rows_view=rows_view,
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
    if len(points) < 3:
        return False
    ext = _ext()
    if ext is not None:
        return bool(
            ext.canvas_fill_polygon(
                rows,
                wide,
                clip[0],
                clip[1],
                clip[2],
                clip[3],
                points,
                scale,
                first_y,
                last_y,
                colour[0],
                colour[1],
                colour[2],
            )
        )
    pts_arr = array("d", (c for pt in points for c in pt))
    return _canvas_fill(
        "capy_canvas_fill_polygon",
        rows,
        wide,
        clip,
        _pd(pts_arr),
        len(points),
        scale,
        first_y,
        last_y,
        *colour,
    )


_WORDLE_PACK_CACHE: dict[int, tuple[tuple[str, ...], bytes]] = {}


def wordle_pack_candidates(candidates: Sequence[str]) -> bytes:
    """Pack 5-letter ASCII words into a flat contiguous N*5 bytes buffer."""
    if isinstance(candidates, tuple):
        cid = id(candidates)
        hit = _WORDLE_PACK_CACHE.get(cid)
        if hit is not None and hit[0] is candidates:
            return hit[1]
        ext = _ext()
        packed = (
            ext.wordle_pack_candidates(candidates) if ext is not None else None
        ) or "".join(candidates).encode("ascii")
        if len(_WORDLE_PACK_CACHE) >= 32:
            _WORDLE_PACK_CACHE.pop(next(iter(_WORDLE_PACK_CACHE)))
        _WORDLE_PACK_CACHE[cid] = (candidates, packed)
        return packed
    ext = _ext()
    if ext is not None:
        res = ext.wordle_pack_candidates(candidates)
        if res is not None:
            return res
    return "".join(candidates).encode("ascii")


def wordle_histogram(
    packed_cands: bytes, n_cands: int, guess: str
) -> tuple[array[int], int, int] | None:
    lib = _load()
    if lib is None or len(guess) != 5 or len(packed_cands) != n_cands * 5:
        return None
    counts = array("i", [0]) * 243
    max_b, b_cnt = ctypes.c_int32(0), ctypes.c_int32(0)
    rc = lib.capy_wordle_histogram(
        _bB(packed_cands),
        n_cands,
        _bB(guess.encode("ascii")),
        _pi(counts),
        ctypes.byref(max_b),
        ctypes.byref(b_cnt),
    )
    return (counts, int(max_b.value), int(b_cnt.value)) if rc == 0 else None


def wordle_eval_stats(
    packed_cands: bytes, n_cands: int, guess: str
) -> tuple[int, array[int], array[float]] | None:
    """Return `(rc, counts_243, stats_13)` where `rc==1` means useless guess."""
    lib = _load()
    if lib is None or len(guess) != 5 or len(packed_cands) != n_cands * 5:
        return None
    counts, stats = array("i", [0]) * 243, array("d", [0.0]) * 13
    rc = lib.capy_wordle_eval_stats(
        _bB(packed_cands), n_cands, _bB(guess.encode("ascii")), _pi(counts), _pd(stats)
    )
    return (int(rc), counts, stats) if rc >= 0 else None


def wordle_filter_indices(
    packed_cands: bytes, n_cands: int, guess: str, target_pat: int
) -> list[int] | None:
    lib = _load()
    if lib is None or len(guess) != 5 or len(packed_cands) != n_cands * 5:
        return None
    out = array("i", [0]) * n_cands
    kept = lib.capy_wordle_filter_indices(
        _bB(packed_cands), n_cands, _bB(guess.encode("ascii")), target_pat, _pi(out)
    )
    return out[:kept].tolist() if kept >= 0 else None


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
    stats, rcs = array("d", [0.0]) * (n_pool * 13), array("i", [0]) * n_pool
    rc = lib.capy_wordle_eval_batch(
        _bB(packed_cands), n_cands, _bB(packed_pool), n_pool, _pd(stats), _pi(rcs)
    )
    return (stats, rcs) if rc == 0 else None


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
    rc = lib.capy_wordle_prefilter_scores(
        _bB(packed_cands), n_cands, _bB(packed_allowed), n_allowed, _pd(out)
    )
    return out if rc == 0 else None


def wordle_rank_avg_top_k(
    packed_cands: bytes,
    n_cands: int,
    packed_allowed: bytes,
    n_allowed: int,
    limit: int,
) -> tuple[array[int], array[float], int] | None:
    """Single-call C11 Wordle prefilter + 32-way AVX2 SoA + exact top-K ranker."""
    lib = _load()
    if (
        lib is None
        or n_cands <= 2
        or n_allowed <= 0
        or limit <= 0
        or len(packed_cands) != n_cands * 5
        or len(packed_allowed) != n_allowed * 5
    ):
        return None
    out_idx = array("i", [0]) * limit
    out_sum = array("d", [0.0]) * (limit * 5)
    got = _FNS["capy_wordle_rank_avg_top_k"](
        packed_cands,
        n_cands,
        packed_allowed,
        n_allowed,
        limit,
        out_idx.buffer_info()[0],
        out_sum.buffer_info()[0],
    )
    if got < 0:
        return None
    return out_idx, out_sum, int(got)


def png_pack_scanlines(pixels: bytes, width: int, height: int) -> bytearray | None:
    lib = _load()
    if lib is None or width <= 0 or height <= 0 or len(pixels) != width * height * 3:
        return None
    raw = bytearray(height * (width * 3 + 1))
    if _FNS["capy_png_pack_scanlines"](pixels, _u8_view(raw), width, height) != 0:
        return None
    return raw


def _unpack_hanabi(
    tot: float, prob_flat: array[float], hand_len: int
) -> tuple[float, list[list[float]]]:
    if tot <= 0.0:
        return 0.0, []
    return tot, [prob_flat[i * 25 : (i + 1) * 25].tolist() for i in range(hand_len)]


def hanabi_distribution(
    deck: Sequence[int], masks: Sequence[int], hand_len: int
) -> tuple[float, list[list[float]]] | None:
    lib = _load()
    if lib is None or not (0 < hand_len <= 6) or len(deck) > 64:
        return None
    d_arr, m_arr = array("B", deck), array("I", masks)
    prob_flat = array("d", [0.0]) * (hand_len * 25)
    total = ctypes.c_double(0.0)
    rc = lib.capy_hanabi_distribution(
        _pB(d_arr), _pI(m_arr), len(deck), hand_len, _pd(prob_flat), ctypes.byref(total)
    )
    return _unpack_hanabi(float(total.value), prob_flat, hand_len) if rc == 0 else None


def hanabi_distribution_from_pool(
    pool_25: Sequence[int], allowed_masks: Sequence[int]
) -> tuple[float, list[list[float]]] | None:
    lib = _load()
    hand_len = len(allowed_masks)
    if lib is None or not (0 < hand_len <= 6) or len(pool_25) != 25:
        return None
    p_arr, m_arr = array("i", pool_25), array("I", allowed_masks)
    prob_flat: array[float] | None = getattr(_TLS, "hanabi_prob", None)
    if prob_flat is None:
        prob_flat = array("d", [0.0]) * 150
        _TLS.hanabi_prob = prob_flat
    total = ctypes.c_double(0.0)
    rc = _FNS["capy_hanabi_distribution_from_pool"](
        p_arr.buffer_info()[0],
        m_arr.buffer_info()[0],
        hand_len,
        prob_flat.buffer_info()[0],
        ctypes.byref(total),
    )
    return _unpack_hanabi(float(total.value), prob_flat, hand_len) if rc == 0 else None


def hanabi_can_match_slot(
    copies: Sequence[int], own_masks: Sequence[int], slot: int, target_mask: int
) -> bool | None:
    lib = _load()
    if lib is None or len(own_masks) > 6 or len(copies) != 25:
        return None
    c_arr, m_arr = array("i", copies), array("I", own_masks)
    return bool(
        lib.capy_hanabi_can_match_slot(
            _pi(c_arr), _pI(m_arr), len(own_masks), slot, ctypes.c_uint32(target_mask)
        )
    )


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
    lp, op = _pf(lut_f32), _pf(out)
    if kind == "epiano":
        rc = lib.capy_synth_epiano_note(lp, n, rate, freq, seconds, amp, op)
    elif kind == "bass":
        rc = lib.capy_synth_bass_note(lp, n, rate, freq, amp, op)
    elif kind == "bell":
        rc = lib.capy_synth_bell_guide(lp, n, rate, freq, amp, op)
    else:
        return None
    return out if rc == 0 else None


def hanabi_distribution_py(
    allowed: Sequence[Sequence[int]], pool: Sequence[int]
) -> tuple[float, list[list[float]]] | None:
    """Direct CPython C-API Hanabi mask-grouped DP (zero ctypes/array marshalling)."""
    ext = _ext()
    if ext is not None:
        return ext.hanabi_distribution_py(allowed, pool)
    return None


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
        int(
            _FNS["capy_synth_notes_batch"](
                lut_f32.buffer_info()[0],
                kinds.buffer_info()[0],
                ns.buffer_info()[0],
                rate,
                freqs.buffer_info()[0],
                secs.buffer_info()[0],
                amps.buffer_info()[0],
                out_ptrs.buffer_info()[0],
                n_notes,
            )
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
        kid = (
            0
            if kind == "epiano"
            else (1 if kind == "bass" else (2 if kind == "bell" else -1))
        )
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
    lib = _load()
    if lib is None:
        return None
    in_arr = _f32(samples)
    out = array("f", [0.0]) * n_frames
    rc = lib.capy_frame_rms(_pf(in_arr), len(in_arr), hop, win, n_frames, _pf(out))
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
    lib = _load()
    if lib is None:
        return None
    in_arr = _f32(samples)
    n = len(in_arr)
    max_frames = max(64, n // max(1, round(rate * 0.010)) + 16)
    f0_arr = array("f", [0.0]) * max_frames
    hop_out = ctypes.c_int32(0)
    cnt = lib.capy_estimate_f0_track(
        _pf(in_arr), n, rate, _pf(f0_arr), max_frames, ctypes.byref(hop_out)
    )
    return (f0_arr[:cnt].tolist(), int(hop_out.value)) if cnt >= 0 else None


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
    rc = lib.capy_measure_lufs_mono(
        _ph(samples), len(samples), rate, *biquad1, *biquad2, ctypes.byref(lufs)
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
    lib = _load()
    if lib is None or not samples or samples.typecode != "h":
        return None
    out = array("h", [0]) * len(samples)
    rc = lib.capy_lookahead_limit_pcm16(
        _ph(samples),
        _ph(out),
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
    lib = _load()
    half = len(taps_f32)
    if lib is None or not samples or samples.typecode != "h" or not (0 < half <= 32):
        return None
    out = array("h", [0]) * (2 * len(samples))
    rc = lib.capy_halfband_upsample_2x_offline(
        _ph(samples), _ph(out), len(samples), _pf(taps_f32), half
    )
    return out if rc == 0 else None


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
    out = array("h", [0]) * (2 * len(samples))
    rc = lib.capy_halfband_upsample_2x_stream(
        _ph(samples), _ph(out), len(samples), _pf(taps_f32), half, _pf(hist)
    )
    return out if rc == 0 else None


def mono_to_stereo_pcm16(mono: array[int]) -> bytes | None:
    lib = _load()
    if lib is None or mono.typecode != "h":
        return None
    if not mono:
        return b""
    out = array("h", [0]) * (2 * len(mono))
    if lib.capy_mono_to_stereo_pcm16(_ph(mono), _ph(out), len(mono)) != 0:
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
    if _load() is None or not buf:
        return False
    return (
        _FNS["capy_mix_into_stereo"](
            left.buffer_info()[0],
            right.buffer_info()[0],
            len(left),
            buf.buffer_info()[0],
            len(buf),
            offset,
            gl,
            gr,
        )
        == 0
    )


def mix_into_stereo_batch(
    left: array[float],
    right: array[float],
    buf_ptrs: array[int],
    buf_lens: array[int],
    offsets: array[int],
    gls: array[float],
    grs: array[float],
) -> bool:
    """Single-call batch stereo overlap-add for backing track synthesis."""
    n_events = len(buf_ptrs)
    if _load() is None or n_events <= 0:
        return False
    return (
        _FNS["capy_mix_into_stereo_batch"](
            left.buffer_info()[0],
            right.buffer_info()[0],
            len(left),
            buf_ptrs.buffer_info()[0],
            buf_lens.buffer_info()[0],
            offsets.buffer_info()[0],
            gls.buffer_info()[0],
            grs.buffer_info()[0],
            n_events,
        )
        == 0
    )


def stereo_cosine_fade_tail(
    left: array[float], right: array[float], fade_n: int
) -> bool:
    """Vectorized cosine-recurrence tail fade-out on stereo float32 buffers."""
    if _load() is None:
        return False
    return (
        _FNS["capy_stereo_cosine_fade_tail"](
            left.buffer_info()[0], right.buffer_info()[0], len(left), fade_n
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
    rc = _FNS["capy_mix_and_limit_frame"](
        speech_pcm if speech_pcm else None,
        1 if speech_pcm else 0,
        music_pcm if music_pcm else None,
        1 if music_pcm else 0,
        n_pairs,
        start_gain,
        end_gain,
        sp_gain,
        fade_in_n,
        cos_ramp_f32.buffer_info()[0],
        fade_in_f32.buffer_info()[0],
        ceiling,
        att,
        rel,
        state.buffer_info()[0],
        out.buffer_info()[0],
    )
    return out.tobytes() if rc == 0 else None


def extract_vocal_features_pcm16(
    pcm_raw: bytes, rate: int
) -> tuple[list[float], list[float], int] | None:
    """Single-call vocal decode -> DC-block -> 2x HP(260Hz) -> RMS + fused F0."""
    lib = _load()
    n = len(pcm_raw) // 2
    if lib is None or n <= 0 or rate <= 0 or sys.byteorder != "little":
        return None
    max_frames = max(64, n // max(1, round(rate * 0.010)) + 32)
    rms_arr, f0_arr = array("f", [0.0]) * max_frames, array("f", [0.0]) * max_frames
    nf_out, hop_out = ctypes.c_int32(0), ctypes.c_int32(0)
    rc = lib.capy_extract_vocal_features_pcm16(
        _bh(pcm_raw),
        n,
        rate,
        _pf(rms_arr),
        _pf(f0_arr),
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
    if _load() is None:
        return None
    n = len(pcm_raw) // 2
    if n <= 0:
        return None
    max_frames = max(64, n // max(1, round(rate * 0.010)) + 32)
    rms_arr = array("f", [0.0]) * max_frames
    ons_arr = array("f", [0.0]) * max_frames
    act_arr = array("f", [0.0]) * max_frames
    f0_arr = array("f", [0.0]) * max_frames
    nf_out, hop_out = ctypes.c_int32(0), ctypes.c_int32(0)
    rc = _FNS["capy_extract_vocal_features_pcm16_full"](
        pcm_raw,
        n,
        rate,
        rms_arr.buffer_info()[0],
        ons_arr.buffer_info()[0],
        act_arr.buffer_info()[0],
        f0_arr.buffer_info()[0],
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
    """Single-call LUFS -> lookahead limit -> fades -> SIMD 2x upsample -> stereo."""
    if not raw_pcm or rate <= 0 or sys.byteorder != "little":
        return None
    n = len(raw_pcm) // 2
    if n <= 0:
        return b""
    ext = _ext()
    if ext is not None:
        return ext.raw_mono_to_voice_pcm_2x(
            raw_pcm,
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
            hb_taps_f32,
            len(hb_taps_f32),
        )
    lib = _load()
    if lib is None:
        return None
    out = array("h", [0]) * (4 * n)
    rc = lib.capy_raw_mono_to_voice_pcm_2x(
        _bh(raw_pcm),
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
        _pf(hb_taps_f32),
        len(hb_taps_f32),
        _ph(out),
    )
    return out.tobytes() if rc == 0 else None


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
    if n <= 0 or rate <= 0 or sys.byteorder != "little":
        return None
    ext = _ext()
    if ext is not None and isinstance(left_24k, array) and isinstance(right_24k, array):
        res = ext.normalize_pack_stereo_2x(
            left_24k,
            right_24k,
            n,
            rate,
            target_lufs,
            dual_mono_offset,
            *bq1,
            *bq2,
            ceiling,
            hb_taps_f32,
            len(hb_taps_f32),
        )
        if res is not None:
            return (1, b"") if len(res) == 0 else (0, res)
    lib = _load()
    if lib is None:
        return None
    l_arr = _f32(left_24k if isinstance(left_24k, array) else left_24k[:n])
    r_arr = _f32(right_24k if isinstance(right_24k, array) else right_24k[:n])
    out = array("h", [0]) * (4 * n)
    rc = lib.capy_normalize_pack_stereo_2x(
        _pf(l_arr),
        _pf(r_arr),
        n,
        rate,
        target_lufs,
        dual_mono_offset,
        *bq1,
        *bq2,
        ceiling,
        _pf(hb_taps_f32),
        len(hb_taps_f32),
        _ph(out),
    )
    if rc < 0:
        return None
    return (1, b"") if rc == 1 else (0, out.tobytes())


def pcm16_to_f32_dc_block(raw: bytes, rate: int) -> array[float] | None:
    lib = _load()
    if lib is None or not raw or rate <= 0 or sys.byteorder != "little":
        return None
    n = len(raw) // 2
    if n <= 0:
        return array("f")
    out = array("f", [0.0]) * n
    rc = lib.capy_pcm16_to_f32_dc_block(_bh(raw), _pf(out), n, rate)
    return out if rc == 0 else None


def f32_to_pcm16_bytes(samples: Sequence[float]) -> bytes | None:
    lib = _load()
    if lib is None or sys.byteorder != "little":
        return None
    if not samples:
        return b""
    in_arr = _f32(samples)
    out = array("h", [0]) * len(in_arr)
    rc = lib.capy_f32_to_pcm16(_pf(in_arr), _ph(out), len(in_arr))
    return out.tobytes() if rc == 0 else None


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
    s_arr, f_arr = _f32(samples), _f32(f0s)
    max_marks = max(16, (seg_end - seg_start) // 16 + 16)
    pos_arr, per_arr = array("i", [0]) * max_marks, array("i", [0]) * max_marks
    nm = lib.capy_place_pitch_marks(
        _pf(s_arr),
        len(s_arr),
        _pf(f_arr),
        len(f_arr),
        hop,
        rate,
        seg_start,
        seg_end,
        _pi(pos_arr),
        _pi(per_arr),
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
    lib = _load()
    if lib is None or len(m_pos) < 2 or seg_end <= seg_start or not targets:
        return None
    t_arr = _f32(targets)
    out = array("f", [0.0]) * (seg_end - seg_start)
    rc = lib.capy_td_psola_segment(
        _pf(samples),
        len(samples),
        _pi(m_pos),
        _pi(m_per),
        len(m_pos),
        _pf(t_arr),
        len(t_arr),
        hop,
        rate,
        seg_start,
        seg_end,
        _pf(out),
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
    lib = _load()
    if lib is None or len(marks) < 2 or out_len <= 0 or rate <= 0:
        return None
    s_arr = _f32(samples)
    t_arr = _f32(
        target_hz_at_out
        if isinstance(target_hz_at_out, array)
        else target_hz_at_out[:out_len]
    )
    m_pos, m_per = array("i", (m[0] for m in marks)), array("i", (m[1] for m in marks))
    out = array("f", [0.0]) * out_len
    rc = lib.capy_td_psola_warp_segment(
        _pf(s_arr),
        len(s_arr),
        _pi(m_pos),
        _pi(m_per),
        len(marks),
        out_len,
        _pf(t_arr),
        fallback_hz,
        rate,
        min_f0,
        max_f0,
        min_ratio,
        max_ratio,
        _pf(out),
    )
    return out.tolist() if rc == 0 else None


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
            _pf(result), _pf(orig), _pf(shifted), seg_start, len(shifted), fade
        )
        == 0
    )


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
        _pf(vocal_bus),
        _pf(vocal_env),
        len(vocal_bus),
        _bh(phrase_pcm),
        n_phrase,
        off,
        target_peak,
    )
    return int(rc) if rc >= 0 else None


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
    mix_l, mix_r = array("f", [0.0]) * n, array("f", [0.0]) * n
    vb_p = _pf(vocal_bus) if has_vocals and vocal_bus is not None else _NULL_F
    ve_p = _pf(vocal_env) if has_vocals and vocal_env is not None else _NULL_F
    rc = lib.capy_parody_mix_vocal_pocket(
        _pf(back_l),
        _pf(back_r),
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
        _pf(mix_l),
        _pf(mix_r),
    )
    return (mix_l, mix_r) if rc == 0 else None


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
    ref_p = _pf(smooth_ref_arr) if smooth_ref_arr else _NULL_F
    return (
        lib.capy_warp_word_into_mix(
            _pf(samples),
            len(samples),
            _pf(f0s_arr),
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
            _pf(out_mix),
            len(out_mix),
        )
        == 0
    )


def karaoke_align_grid(
    activity: Sequence[float],
    onset: Sequence[float],
    hop_sec: float,
    line_starts: Sequence[float],
    line_ends: Sequence[float],
    search_bound: float,
    step_coarse: float = 0.04,
) -> tuple[float, float, float, float, float, float] | None:
    """O(N + G*L) prefix-sum + sliding-max forced-alignment coarse+fine grid search."""
    n = min(len(activity), len(onset))
    n_lines = min(len(line_starts), len(line_ends))
    if n <= 0 or n_lines <= 0 or hop_sec <= 0.0:
        return None
    ext = _ext()
    if ext is not None:
        return ext.karaoke_align_grid(
            activity, onset, hop_sec, line_starts, line_ends, search_bound, step_coarse
        )
    lib = _load()
    if lib is None:
        return None
    act_a, ons_a = _f32(activity), _f32(onset)
    ls_a, le_a = array("d", line_starts), array("d", line_ends)
    out = array("d", [0.0]) * 6
    rc = lib.capy_karaoke_align_grid(
        _pf(act_a),
        _pf(ons_a),
        n,
        hop_sec,
        _pd(ls_a),
        _pd(le_a),
        n_lines,
        search_bound,
        step_coarse,
        _pd(out),
    )
    if rc != 0:
        return None
    return (out[0], out[1], out[2], out[3], out[4], out[5])


# ---------------------------------------------------------------------------
# Channel Governor microarchitectural kernels (GCRA, WC planner, Timing Wheel)
# ---------------------------------------------------------------------------

WC_FLAG_USER_MSG = 1
WC_FLAG_CAN_MANAGE = 2
WC_FLAG_LEASED = 4


def _pq(a: array[Any]) -> int:
    return a.buffer_info()[0]


def _pqq(a: array[Any]) -> int:
    return a.buffer_info()[0]


def _pb(a: array[Any]) -> int:
    return a.buffer_info()[0]


class NativeGcraTable:
    """L1d-resident 32B-slot open-addressed hierarchical GCRA table."""

    __slots__ = (
        "_fn_batch",
        "_fn_check",
        "_fn_destroy",
        "_fn_reset",
        "_handle",
        "_retry_buf",
        "_retry_ref",
    )

    def __init__(self, capacity_pow2: int = 1024) -> None:
        lib = _load()
        if lib is None:
            raise RuntimeError("libcapyfast unavailable")
        handle = lib.capy_gcra_create(capacity_pow2)
        if not handle:
            raise MemoryError("capy_gcra_create failed")
        self._handle: Any = handle
        self._fn_destroy = lib.capy_gcra_destroy
        self._fn_reset = lib.capy_gcra_reset
        self._fn_check = lib.capy_gcra_check_pair
        self._fn_batch = lib.capy_gcra_eval_batch
        self._retry_buf = ctypes.c_int64(0)
        self._retry_ref = ctypes.byref(self._retry_buf)

    def close(self) -> None:
        h = self._handle
        if h:
            self._handle = None
            self._fn_destroy(h)

    def __del__(self) -> None:
        self.close()

    def reset(self) -> None:
        if self._handle:
            self._fn_reset(self._handle)

    def check_pair(
        self,
        channel_id: int,
        user_id: int,
        now_ns: int,
        cost: int,
        u_emission_ns: int,
        u_burst_cap_ns: int,
        c_emission_ns: int,
        c_burst_cap_ns: int,
    ) -> tuple[int, int]:
        rc = int(
            self._fn_check(
                self._handle,
                channel_id,
                user_id,
                now_ns,
                cost,
                u_emission_ns,
                u_burst_cap_ns,
                c_emission_ns,
                c_burst_cap_ns,
                self._retry_ref,
            )
        )
        return rc, int(self._retry_buf.value)

    def eval_batch(
        self,
        channel_ids: array[int],
        user_ids: array[int],
        now_ns: array[int],
        costs: array[int],
        u_emission_ns: int,
        u_burst_cap_ns: int,
        c_emission_ns: int,
        c_burst_cap_ns: int,
    ) -> tuple[int, bytearray, array[int]]:
        n = len(channel_ids)
        verdicts = bytearray(n)
        retries = array("q", [0]) * n
        if n == 0:
            return 0, verdicts, retries
        v_view = _u8_view(verdicts)
        admitted = int(
            self._fn_batch(
                self._handle,
                _pqq(channel_ids),
                _pqq(user_ids),
                _pq(now_ns),
                _pi(costs),
                n,
                u_emission_ns,
                u_burst_cap_ns,
                c_emission_ns,
                c_burst_cap_ns,
                v_view,
                _pq(retries),
            )
        )
        return admitted, verdicts, retries


def wc_plan_deletes(
    channel_ids: array[int],
    msg_ids: array[int],
    flags: array[int],
    now_ms: int,
    max_batch: int = 100,
) -> tuple[list[tuple[int, int, list[int]]], tuple[int, ...]] | None:
    """Plan write-combined bulk-delete & single-delete REST ops in C11."""
    lib = _load()
    if lib is None:
        return None
    n = len(msg_ids)
    if n == 0:
        return [], (0, 0, 0, 0, 0, 0, 0, 0)
    out_ch = array("Q", [0]) * n
    out_kind = array("i", [0]) * n
    out_off = array("i", [0]) * n
    out_cnt = array("i", [0]) * n
    out_mids = array("Q", [0]) * n
    stats = array("i", [0]) * 8
    n_ops = int(
        lib.capy_wc_plan_deletes(
            _pqq(channel_ids),
            _pqq(msg_ids),
            _pb(flags),
            n,
            now_ms,
            max_batch,
            _pqq(out_ch),
            _pi(out_kind),
            _pi(out_off),
            _pi(out_cnt),
            _pqq(out_mids),
            _pi(stats),
        )
    )
    if n_ops < 0:
        return None
    ops: list[tuple[int, int, list[int]]] = []
    for i in range(n_ops):
        off = out_off[i]
        cnt = out_cnt[i]
        ops.append((int(out_ch[i]), int(out_kind[i]), list(out_mids[off : off + cnt])))
    return ops, tuple(int(x) for x in stats)


def wc_plan_deletes_raw(
    channel_ids: array[int],
    msg_ids: array[int],
    flags: array[int],
    now_ms: int,
    max_batch: int = 100,
) -> (
    tuple[int, array[int], array[int], array[int], array[int], array[int], array[int]]
    | None
):
    """Zero-boxing raw SoA delete planner for benchmark/hot-path inspection."""
    lib = _load()
    if lib is None:
        return None
    n = len(msg_ids)
    out_ch = array("Q", [0]) * max(1, n)
    out_kind = array("i", [0]) * max(1, n)
    out_off = array("i", [0]) * max(1, n)
    out_cnt = array("i", [0]) * max(1, n)
    out_mids = array("Q", [0]) * max(1, n)
    stats = array("i", [0]) * 8
    if n == 0:
        return 0, out_ch, out_kind, out_off, out_cnt, out_mids, stats
    n_ops = int(
        lib.capy_wc_plan_deletes(
            _pqq(channel_ids),
            _pqq(msg_ids),
            _pb(flags),
            n,
            now_ms,
            max_batch,
            _pqq(out_ch),
            _pi(out_kind),
            _pi(out_off),
            _pi(out_cnt),
            _pqq(out_mids),
            _pi(stats),
        )
    )
    if n_ops < 0:
        return None
    return n_ops, out_ch, out_kind, out_off, out_cnt, out_mids, stats


class NativeTimingWheel:
    """512-slot flat hashed timing wheel with O(1) cancel & hazard-pointer leases."""

    __slots__ = (
        "_buf_cap",
        "_fn_advance",
        "_fn_cancel",
        "_fn_cancel_batch",
        "_fn_destroy",
        "_fn_enqueue",
        "_fn_enqueue_batch",
        "_fn_lease",
        "_fn_size",
        "_handle",
        "_out_ch",
        "_out_fl",
        "_out_mid",
        "_p_ch",
        "_p_fl",
        "_p_mid",
    )

    def __init__(self, capacity_pow2: int = 4096, start_sec: int = 0) -> None:
        lib = _load()
        if lib is None:
            raise RuntimeError("libcapyfast unavailable")
        handle = lib.capy_wheel_create(capacity_pow2, start_sec)
        if not handle:
            raise MemoryError("capy_wheel_create failed")
        self._handle: Any = handle
        self._fn_destroy = lib.capy_wheel_destroy
        self._fn_size = lib.capy_wheel_size
        self._fn_enqueue = lib.capy_wheel_enqueue
        self._fn_enqueue_batch = lib.capy_wheel_enqueue_batch
        self._fn_cancel = lib.capy_wheel_cancel
        self._fn_cancel_batch = lib.capy_wheel_cancel_batch
        self._fn_lease = lib.capy_wheel_set_lease
        self._fn_advance = lib.capy_wheel_advance
        self._buf_cap = 0
        self._out_ch: array[int] = array("Q")
        self._out_mid: array[int] = array("Q")
        self._out_fl: array[int] = array("B")
        self._p_ch: Any = None
        self._p_mid: Any = None
        self._p_fl: Any = None
        self._ensure_scratch(2048)

    def _ensure_scratch(self, size: int) -> None:
        if size <= self._buf_cap:
            return
        self._buf_cap = size
        self._out_ch = array("Q", [0]) * size
        self._out_mid = array("Q", [0]) * size
        self._out_fl = array("B", [0]) * size
        self._p_ch = _pqq(self._out_ch)
        self._p_mid = _pqq(self._out_mid)
        self._p_fl = _pb(self._out_fl)

    def close(self) -> None:
        h = self._handle
        if h:
            self._handle = None
            self._fn_destroy(h)

    def __del__(self) -> None:
        self.close()

    def __len__(self) -> int:
        return int(self._fn_size(self._handle)) if self._handle else 0

    def enqueue(self, channel_id: int, msg_id: int, expire_sec: int, flags: int) -> int:
        return int(
            self._fn_enqueue(self._handle, channel_id, msg_id, expire_sec, flags)
        )

    def enqueue_batch(
        self,
        channel_ids: array[int],
        msg_ids: array[int],
        expire_secs: array[int],
        flags: array[int],
    ) -> int:
        n = len(msg_ids)
        if n == 0:
            return 0
        return int(
            self._fn_enqueue_batch(
                self._handle,
                _pqq(channel_ids),
                _pqq(msg_ids),
                _pq(expire_secs),
                _pb(flags),
                n,
            )
        )

    def cancel(self, msg_id: int) -> bool:
        return bool(self._fn_cancel(self._handle, msg_id))

    def cancel_batch(self, msg_ids: array[int]) -> int:
        n = len(msg_ids)
        if n == 0:
            return 0
        return int(self._fn_cancel_batch(self._handle, _pqq(msg_ids), n))

    def set_lease(self, msg_id: int, *, leased: bool, new_expire_sec: int = 0) -> bool:
        return bool(
            self._fn_lease(self._handle, msg_id, 1 if leased else 0, new_expire_sec)
        )

    def advance(
        self, now_sec: int, max_out: int = 2048
    ) -> tuple[array[int], array[int], array[int]]:
        self._ensure_scratch(max_out)
        n = int(
            self._fn_advance(
                self._handle,
                now_sec,
                self._p_ch,
                self._p_mid,
                self._p_fl,
                max_out,
            )
        )
        if n == 0:
            return array("Q"), array("Q"), array("B")
        return self._out_ch[:n], self._out_mid[:n], self._out_fl[:n]


_WORDLE_STRATEGY_IDS: dict[str, int] = {
    "avg": 0,
    "minimax": 1,
    "greedy": 1,
    "weighted": 2,
    "top3": 3,
    "p3": 4,
    "uniform": 5,
    "bayes": 6,
}


def wordle_rank_strategy_top_k_fast(
    packed_cands: bytes,
    n_cands: int,
    packed_allowed: bytes,
    n_allowed: int,
    limit: int,
    strategy: str = "avg",
    *,
    packed_anchors: bytes = b"",
    n_anchors: int = 0,
    rem_budget: int = 4,
    bayes_weights_5: tuple[float, float, float, float, float] | None = None,
) -> list[tuple[int, float, float, int, int, int]] | None:
    """Direct C-API Wordle ranker: (idx, entropy, exp_rem, buckets, max_b, in_c)."""
    sid = _WORDLE_STRATEGY_IDS.get(strategy)
    ext = _ext()
    if (
        sid is None
        or ext is None
        or n_cands <= 2
        or n_allowed <= 0
        or limit <= 0
        or len(packed_cands) != n_cands * 5
        or len(packed_allowed) != n_allowed * 5
    ):
        return None
    return ext.wordle_rank_full_top_k(
        packed_cands,
        n_cands,
        packed_allowed,
        n_allowed,
        limit,
        sid,
        packed_anchors if n_anchors > 0 else None,
        n_anchors,
        rem_budget,
        bayes_weights_5,
    )


def wordle_rank_strategy_top_k(
    packed_cands: bytes,
    n_cands: int,
    packed_allowed: bytes,
    n_allowed: int,
    limit: int,
    strategy: str = "avg",
    *,
    packed_anchors: bytes = b"",
    n_anchors: int = 0,
    rem_budget: int = 4,
    bayes_weights_5: tuple[float, float, float, float, float] | None = None,
) -> tuple[array[int], array[float], int] | None:
    """Single-call C11 Wordle ranker for ALL 8 strategies (incl. uniform & bayes)."""
    sid = _WORDLE_STRATEGY_IDS.get(strategy)
    if (
        sid is None
        or _load() is None
        or n_cands <= 2
        or n_allowed <= 0
        or limit <= 0
        or len(packed_cands) != n_cands * 5
        or len(packed_allowed) != n_allowed * 5
    ):
        return None
    out_idx = array("i", [0]) * limit
    out_sum = array("d", [0.0]) * (limit * 5)
    bw_arr = array("d", bayes_weights_5) if bayes_weights_5 is not None else None
    got = int(
        _FNS["capy_wordle_rank_full_top_k"](
            packed_cands,
            n_cands,
            packed_allowed,
            n_allowed,
            limit,
            sid,
            packed_anchors if n_anchors > 0 else None,
            n_anchors,
            rem_budget,
            bw_arr.buffer_info()[0] if bw_arr is not None else 0,
            out_idx.buffer_info()[0],
            out_sum.buffer_info()[0],
        )
    )
    if got < 0:
        return None
    return out_idx, out_sum, got


class NativeStreamConverter2x:
    """Stateful single-call C11 gain + lookahead limiter + 2x half-band + stereo."""

    __slots__ = (
        "_ext_cap",
        "_ext_proc",
        "_fn_destroy",
        "_fn_proc",
        "_handle",
        "_out_buf",
        "_out_cap",
    )

    def __init__(
        self,
        rate: int,
        ceiling: float,
        lookahead_ms: float,
        release_ms: float,
        hb_taps_f32: array[float],
    ) -> None:
        ext = _ext()
        self._ext_cap: Any = None
        self._ext_proc: Any = None
        self._handle: Any = None
        self._fn_destroy: Any = None
        self._fn_proc: Any = None
        self._out_cap = 0
        self._out_buf: array[int] = array("h")
        if ext is not None:
            self._ext_cap = ext.stream_conv_create(
                rate, ceiling, lookahead_ms, release_ms, hb_taps_f32
            )
            self._ext_proc = ext.stream_conv_process_2x
            return
        if _load() is None:
            raise RuntimeError("libcapyfast unavailable")
        handle = _FNS["capy_stream_conv_create"](
            rate,
            ceiling,
            lookahead_ms,
            release_ms,
            hb_taps_f32.buffer_info()[0],
            len(hb_taps_f32),
        )
        if not handle:
            raise MemoryError("capy_stream_conv_create failed")
        self._handle = handle
        self._fn_destroy = _FNS["capy_stream_conv_destroy"]
        self._fn_proc = _FNS["capy_stream_conv_process_2x"]

    def process_chunk(self, raw_pcm: bytes, gain: float) -> bytes | None:
        if not raw_pcm or sys.byteorder != "little":
            return None
        if self._ext_cap is not None:
            return self._ext_proc(self._ext_cap, raw_pcm, gain)
        if not self._handle:
            return None
        n = len(raw_pcm) // 2
        if n <= 0:
            return b""
        need = 4 * n
        if need > self._out_cap:
            self._out_buf = array("h", [0]) * need
            self._out_cap = need
        rc = int(
            self._fn_proc(
                self._handle, raw_pcm, n, gain, self._out_buf.buffer_info()[0]
            )
        )
        if rc != 0:
            return None
        return memoryview(self._out_buf)[:need].tobytes()

    def close(self) -> None:
        self._ext_cap = None
        h = self._handle
        if h:
            self._handle = None
            self._fn_destroy(h)

    def __del__(self) -> None:
        self.close()


def resample_poly_sinc(
    samples: array[int], src_rate: int, dst_rate: int
) -> array[int] | None:
    """256-phase L1d Blackman-sinc resampler (AVX2+FMA3/NEON 16-tap dot product)."""
    n = len(samples)
    if _load() is None or n <= 0 or src_rate <= 0 or dst_rate <= 0:
        return None
    out_len = max(1, round(n * dst_rate / src_rate))
    out = array("h", [0]) * out_len
    rc = int(
        _FNS["capy_resample_poly_sinc"](
            samples.buffer_info()[0],
            n,
            src_rate,
            dst_rate,
            out.buffer_info()[0],
            out_len,
        )
    )
    return out if rc == 0 else None


def waveform_rms(samples: array[int], count: int) -> bytes | None:
    """SIMD int16->uint8 RMS waveform envelope bars."""
    n = len(samples)
    if _load() is None or n <= 0 or count <= 0 or count > 1024:
        return None
    out = array("B", [0]) * count
    rc = int(
        _FNS["capy_waveform_rms"](
            samples.buffer_info()[0], n, count, out.buffer_info()[0]
        )
    )
    return out.tobytes() if rc == 0 else None


def active_rms(samples: array[int], rate: int, gate_rms: float) -> float | None:
    """SIMD active-block RMS above speech gate."""
    n = len(samples)
    if _load() is None or n <= 0 or rate <= 0:
        return None
    return float(_FNS["capy_active_rms"](samples.buffer_info()[0], n, rate, gate_rms))


def fade_mono_pcm(samples: array[int], fi: int, fo: int) -> bool:
    """In-place cosine-recurrence fade-in/fade-out on int16 array."""
    n = len(samples)
    if _load() is None or n <= 0:
        return False
    return int(_FNS["capy_fade_mono_pcm"](samples.buffer_info()[0], n, fi, fo)) == 0


def sfx_chord_samples(
    freqs: Sequence[float],
    n_samples: int,
    rate: int,
    amp: float,
    wave_kind: int,
) -> array[int] | None:
    """Native SFX additive chord synthesizer (0=sine, 1=saw, 2=tri)."""
    if _load() is None or not freqs or len(freqs) > 16 or n_samples <= 0 or rate <= 0:
        return None
    f_arr = array("d", freqs)
    out = array("h", [0]) * n_samples
    rc = int(
        _FNS["capy_sfx_chord_samples"](
            f_arr.buffer_info()[0],
            len(f_arr),
            n_samples,
            rate,
            amp,
            wave_kind,
            out.buffer_info()[0],
        )
    )
    return out if rc == 0 else None


def sfx_bitcrushed_waiting_bytes(n_samples: int, rate: int) -> bytes | None:
    """Direct PyBytes 8-bit waiting jingle synthesizer (zero array->bytes copy)."""
    if n_samples <= 0 or rate <= 0 or sys.byteorder != "little":
        return None
    ext = _ext()
    if ext is not None:
        return ext.sfx_bitcrushed_waiting_bytes(n_samples, rate)
    arr = sfx_bitcrushed_waiting(n_samples, rate)
    return arr.tobytes() if arr is not None else None


def sfx_bitcrushed_waiting(n_samples: int, rate: int) -> array[int] | None:
    """Native 8-bit sample-and-hold thinking jingle synthesizer."""
    if _load() is None or n_samples <= 0 or rate <= 0:
        return None
    out = array("h", [0]) * n_samples
    rc = int(_FNS["capy_sfx_bitcrushed_waiting"](n_samples, rate, out.buffer_info()[0]))
    return out if rc == 0 else None


def damerau_levenshtein_bounded(a: str, b: str, max_dist: int = 2) -> int | None:
    """Banded stack-resident OSA Damerau-Levenshtein distance in C11."""
    if _load() is None:
        return None
    ba = a.encode("utf-32-le")
    bb = b.encode("utf-32-le")
    return int(
        _FNS["capy_damerau_levenshtein_bounded_u32"](ba, len(a), bb, len(b), max_dist)
    )


def pack_ascii_fuzzy_tokens(
    tokens: Sequence[str],
) -> tuple[bytes, array[int], array[int], array[int]]:
    """Pack ASCII tokens + 32-bit character-presence bitmasks for POPCNT pruning."""
    parts: list[bytes] = []
    offs: array[int] = array("i")
    lens: array[int] = array("i")
    masks: array[int] = array("I")
    pos = 0
    for tok in tokens:
        if not tok or not tok.isascii():
            continue
        tb = tok.encode("ascii")
        tl = len(tb)
        if tl >= 126:
            continue
        m = 0
        for b in tb:
            if 97 <= b <= 122:
                m |= 1 << (b - 97)
            elif 48 <= b <= 57:
                m |= 1 << (26 + (b - 48) % 6)
        parts.append(tb)
        offs.append(pos)
        lens.append(tl)
        masks.append(m)
        pos += tl
    return b"".join(parts), offs, lens, masks


def fuzzy_min_dist_batch_ascii(
    query: str,
    max_d: int,
    tok_buf: bytes,
    tok_offs: array[int],
    tok_lens: array[int],
    tok_masks: array[int],
) -> int | None:
    """Single-call POPCNT-pruned banded OSA min-distance over packed ASCII tokens."""
    n_toks = len(tok_offs)
    if _load() is None or n_toks <= 0 or not query or not query.isascii():
        return None
    qb = query.encode("ascii")
    return int(
        _FNS["capy_fuzzy_min_dist_batch_ascii"](
            qb,
            len(qb),
            max_d,
            tok_buf,
            tok_offs.buffer_info()[0],
            tok_lens.buffer_info()[0],
            tok_masks.buffer_info()[0],
            n_toks,
        )
    )


def karaoke_fuzzy_catalog_scan(
    q_buf: bytes,
    q_offs: array[int],
    q_lens: array[int],
    q_masks: array[int],
    q_max_ds: array[int],
    q_comp: bytes,
    tok_buf: bytes,
    tok_offs: array[int],
    tok_lens: array[int],
    tok_masks: array[int],
    track_tok_start: array[int],
    title_buf: bytes,
    title_offs: array[int],
    title_lens: array[int],
    title_masks: array[int],
    artist_buf: bytes,
    artist_offs: array[int],
    artist_lens: array[int],
    artist_masks: array[int],
    n_tracks: int,
) -> tuple[array[float], array[float]] | None:
    """Single-call catalog-wide karaoke fuzzy Stage 4 scorer."""
    if _load() is None or n_tracks <= 0:
        return None
    out_hits = array("f", [0.0]) * n_tracks
    out_cbonus = array("f", [0.0]) * n_tracks
    rc = int(
        _FNS["capy_karaoke_fuzzy_catalog_scan"](
            q_buf or b"\x00",
            q_offs.buffer_info()[0] if q_offs else 0,
            q_lens.buffer_info()[0] if q_lens else 0,
            q_masks.buffer_info()[0] if q_masks else 0,
            q_max_ds.buffer_info()[0] if q_max_ds else 0,
            len(q_offs),
            q_comp or b"\x00",
            len(q_comp),
            tok_buf or b"\x00",
            tok_offs.buffer_info()[0] if tok_offs else 0,
            tok_lens.buffer_info()[0] if tok_lens else 0,
            tok_masks.buffer_info()[0] if tok_masks else 0,
            track_tok_start.buffer_info()[0],
            title_buf or b"\x00",
            title_offs.buffer_info()[0],
            title_lens.buffer_info()[0],
            title_masks.buffer_info()[0],
            artist_buf or b"\x00",
            artist_offs.buffer_info()[0],
            artist_lens.buffer_info()[0],
            artist_masks.buffer_info()[0],
            n_tracks,
            out_hits.buffer_info()[0],
            out_cbonus.buffer_info()[0],
        )
    )
    return (out_hits, out_cbonus) if rc == 0 else None


def karaoke_stage3_catalog_scan(
    raw_norm: bytes,
    q_comp: bytes,
    q_buf: bytes,
    q_offs: array[int],
    q_lens: array[int],
    raw_f_buf: bytes,
    raw_f_offs: array[int],
    raw_f_lens: array[int],
    title_c_buf: bytes,
    title_c_offs: array[int],
    title_c_lens: array[int],
    meta_c_buf: bytes,
    meta_c_offs: array[int],
    meta_c_lens: array[int],
    lyrics_c_buf: bytes,
    lyrics_c_offs: array[int],
    lyrics_c_lens: array[int],
    ttok_buf: bytes,
    ttok_offs: array[int],
    ttok_lens: array[int],
    ttok_starts: array[int],
    atok_buf: bytes,
    atok_offs: array[int],
    atok_lens: array[int],
    atok_starts: array[int],
    n_tracks: int,
) -> tuple[array[float], array[float], array[float]] | None:
    """Single-call catalog-wide Stage 3 exact/compact/title+artist scanner."""
    if _load() is None or n_tracks <= 0:
        return None
    out_exact = array("f", [0.0]) * n_tracks
    out_compact = array("f", [0.0]) * n_tracks
    out_ta = array("f", [0.0]) * n_tracks
    rc = int(
        _FNS["capy_karaoke_stage3_catalog_scan"](
            raw_norm or b"\x00",
            len(raw_norm),
            q_comp or b"\x00",
            len(q_comp),
            q_buf or b"\x00",
            q_offs.buffer_info()[0] if q_offs else 0,
            q_lens.buffer_info()[0] if q_lens else 0,
            len(q_offs),
            raw_f_buf or b"\x00",
            raw_f_offs.buffer_info()[0],
            raw_f_lens.buffer_info()[0],
            title_c_buf or b"\x00",
            title_c_offs.buffer_info()[0],
            title_c_lens.buffer_info()[0],
            meta_c_buf or b"\x00",
            meta_c_offs.buffer_info()[0],
            meta_c_lens.buffer_info()[0],
            lyrics_c_buf or b"\x00",
            lyrics_c_offs.buffer_info()[0],
            lyrics_c_lens.buffer_info()[0],
            ttok_buf or b"\x00",
            ttok_offs.buffer_info()[0] if ttok_offs else 0,
            ttok_lens.buffer_info()[0] if ttok_lens else 0,
            ttok_starts.buffer_info()[0],
            atok_buf or b"\x00",
            atok_offs.buffer_info()[0] if atok_offs else 0,
            atok_lens.buffer_info()[0] if atok_lens else 0,
            atok_starts.buffer_info()[0],
            n_tracks,
            out_exact.buffer_info()[0],
            out_compact.buffer_info()[0],
            out_ta.buffer_info()[0],
        )
    )
    return (out_exact, out_compact, out_ta) if rc == 0 else None


def canvas_new_filled(
    wide: int, high: int, colour: tuple[int, int, int]
) -> bytearray | None:
    """Allocate an uninitialized RGB24 canvas and fill it via multi-core SIMD."""
    ext = _ext()
    if ext is None or wide <= 0 or high <= 0:
        return None
    return ext.canvas_new_filled(wide, high, colour[0], colour[1], colour[2])


def phonetic_skeleton_ascii(token: str) -> str | None:
    """Exact ASCII phonetic skeleton folding in C (mirrors _PHONETIC_SUBS)."""
    ext = _ext()
    if ext is None or not token.isascii():
        return None
    return ext.phonetic_skeleton_ascii(token)


def parody_pocket_and_master_2x(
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
    rate: int,
    target_lufs: float,
    dual_mono_offset: float,
    bq1: tuple[float, float, float, float, float],
    bq2: tuple[float, float, float, float, float],
    ceiling: float,
    hb_taps_f32: array[float],
) -> tuple[int, bytes] | None:
    """Fused multi-core vocal-pocket mix + BS.1770 LUFS + limit + 2x stereo pack."""
    ext = _ext()
    n = min(len(back_l), len(back_r))
    if ext is None or n <= 0 or rate <= 0 or sys.byteorder != "little":
        return None
    raw = ext.parody_pocket_and_master_2x(
        back_l,
        back_r,
        vocal_bus if has_vocals else None,
        vocal_env if has_vocals else None,
        n,
        1 if has_vocals else 0,
        attack,
        release,
        bg_hi,
        bg_lo,
        vg,
        inst_gain,
        rate,
        target_lufs,
        dual_mono_offset,
        *bq1,
        *bq2,
        ceiling,
        hb_taps_f32,
        len(hb_taps_f32),
    )
    if raw is None:
        return None
    return (1, b"") if not raw else (0, raw)


def karaoke_stage34_scan_sparse(
    raw_norm: bytes,
    q_comp_s3: bytes,
    q_ptoks: Sequence[str],
    s3_pack: tuple[Any, ...],
    *,
    run_s4: bool,
    q_comp_s4: bytes,
    s4_pack: tuple[Any, ...],
    n_tracks: int,
) -> (
    tuple[
        list[tuple[int, float, float, float]],
        list[tuple[int, float, float]] | None,
    ]
    | None
):
    """Fused C-API Stage 3 + Stage 4 scanner returning sparse non-zero track hits."""
    ext = _ext()
    if ext is None or n_tracks <= 0:
        return None
    return ext.karaoke_stage34_scan_sparse(
        raw_norm,
        q_comp_s3,
        q_ptoks,
        s3_pack,
        1 if run_s4 else 0,
        q_comp_s4,
        s4_pack,
        n_tracks,
    )
