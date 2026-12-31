"""Native libcapyfast CDLL / C-extension loader, ABI registry, and buffer helpers."""

from __future__ import annotations

import ctypes
import importlib
import logging
import os
import sys
import threading
from array import array
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol, cast

log = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent
_LIB_EXT = ".dylib" if sys.platform == "darwin" else ".so"

_LIB: ctypes.CDLL | None = None
_EXT: CapyFastExt | None = None
_EXT_LOADED: bool = False
_ISA: str = "python-fallback"
_LOADED: bool = False

_VP = ctypes.c_void_p
_TLS = threading.local()
_U8_TYPES: dict[int, type[ctypes.Array[ctypes.c_uint8]]] = {}

_CTYPES: dict[str, object] = {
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


class CapyFastExt(Protocol):
    def isa_info(self) -> str: ...

    def schroeder_reverb(
        self, samples: Sequence[float], rate: int, wet: float
    ) -> list[float] | None: ...

    def limiter_process_stereo_bytes(
        self,
        buf: Sequence[float],
        ceiling: float,
        att: float,
        rel: float,
        state: array[float],
    ) -> bytes | None: ...

    def canvas_downsample_2x(
        self, src_rows: bytearray | bytes, width: int, height: int
    ) -> bytes | None: ...

    def encode_png_rgb24(
        self, pixels: bytes, width: int, height: int
    ) -> bytes | None: ...

    def canvas_fill_rect(self, *args: object) -> int: ...

    def canvas_fill_fade(self, *args: object) -> int: ...

    def canvas_fill_ellipse(self, *args: object) -> int: ...

    def canvas_fill_ring(self, *args: object) -> int: ...

    def canvas_fill_polygon(self, *args: object) -> int: ...

    def wordle_pack_candidates(self, candidates: Sequence[str]) -> bytes | None: ...

    def hanabi_distribution_py(
        self, allowed: Sequence[Sequence[int]], pool: Sequence[int]
    ) -> tuple[float, list[list[float]]] | None: ...

    def synth_note_list(
        self,
        kid: int,
        lut_f32: array[float],
        n: int,
        rate: int,
        freq: float,
        seconds: float,
        amp: float,
    ) -> list[float] | None: ...

    def frame_rms(
        self, samples: Sequence[float], hop: int, win: int, n_frames: int
    ) -> list[float] | None: ...

    def estimate_f0_track(
        self, samples: Sequence[float], rate: int
    ) -> tuple[list[float], int] | None: ...

    def mix_and_limit_frame(self, *args: object) -> bytes | None: ...

    def extract_vocal_features_pcm16_full(
        self, pcm_raw: bytes, rate: int
    ) -> tuple[list[float], list[float], list[float], list[float], int] | None: ...

    def raw_mono_to_voice_pcm_2x(self, *args: object) -> bytes | None: ...

    def normalize_pack_stereo_2x(self, *args: object) -> bytes | None: ...

    def karaoke_align_grid(
        self,
        activity: Sequence[float],
        onset: Sequence[float],
        hop_sec: float,
        line_starts: Sequence[float],
        line_ends: Sequence[float],
        search_bound: float,
        step_coarse: float,
    ) -> tuple[float, float, float, float, float, float] | None: ...

    def wordle_rank_full_top_k(
        self, *args: object
    ) -> list[tuple[int, float, float, int, int, int]] | None: ...

    def stream_conv_create(
        self,
        rate: int,
        ceiling: float,
        lookahead_ms: float,
        release_ms: float,
        hb_taps_f32: array[float],
    ) -> object: ...

    def stream_conv_process_2x(
        self, cap: object, raw_pcm: bytes, gain: float
    ) -> bytes | None: ...

    def sfx_bitcrushed_waiting_bytes(
        self, n_samples: int, rate: int
    ) -> bytes | None: ...

    def canvas_new_filled(
        self, wide: int, high: int, r: int, g: int, b: int
    ) -> bytearray | None: ...

    def phonetic_skeleton_ascii(self, token: str) -> str | None: ...

    def parody_pocket_and_master_2x(self, *args: object) -> bytes | None: ...

    def karaoke_stage34_scan_sparse(
        self, *args: object
    ) -> (
        tuple[
            list[tuple[int, float, float, float]],
            list[tuple[int, float, float]] | None,
        ]
        | None
    ): ...


_FNS: dict[str, Callable[..., object]] = {}
_ENV_DISABLED = frozenset({"0", "false", "no", "off"})
_ENVIRON_GET = os.environ.get


def _parse_sig(spec: str) -> list[object]:
    out: list[object] = []
    for tok in spec.split():
        i = 0
        while i < len(tok) and tok[i].isdigit():
            i += 1
        rep = int(tok[:i]) if i else 1
        out.extend([_CTYPES[tok[i:]]] * rep)
    return out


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


def _ext() -> CapyFastExt | None:
    global _EXT, _EXT_LOADED
    if not _env_enabled():
        return None
    if _EXT_LOADED:
        return _EXT
    _EXT_LOADED = True
    try:
        mod = importlib.import_module("friendbot._capyfast_ext")
        _EXT = cast(CapyFastExt, mod)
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


def _f32(seq: Sequence[float]) -> array[float]:
    return seq if isinstance(seq, array) and seq.typecode == "f" else array("f", seq)


def _ptr(a: array[int] | array[float]) -> int:
    return a.buffer_info()[0]


def get_int_fn(name: str) -> Callable[..., int]:
    return cast(Callable[..., int], _FNS[name])


def get_float_fn(name: str) -> Callable[..., float]:
    return cast(Callable[..., float], _FNS[name])


def get_ptr_fn(name: str) -> Callable[..., int | None]:
    return cast(Callable[..., int | None], _FNS[name])


def get_void_fn(name: str) -> Callable[..., None]:
    return cast(Callable[..., None], _FNS[name])


def call_int(name: str, *args: object) -> int:
    return int(get_int_fn(name)(*args))


def _f32_map(
    fn_name: str, samples: Sequence[float], *extra: object
) -> array[float] | None:
    if _load() is None or not samples:
        return None
    in_arr = _f32(samples)
    out = array("f", [0.0]) * len(in_arr)
    if call_int(fn_name, _ptr(in_arr), _ptr(out), len(in_arr), *extra) != 0:
        return None
    return out


def _canvas_fill(
    fn_name: str,
    rows: bytearray,
    wide: int,
    clip: tuple[int, int, int, int],
    *args: object,
    rows_view: ctypes.Array[ctypes.c_uint8] | None = None,
) -> bool:
    if _load() is None:
        return False
    view = rows_view if rows_view is not None else _u8_view(rows)
    return call_int(fn_name, view, wide, *clip, *args) == 0
