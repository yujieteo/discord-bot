"""Zero-copy ctypes wrapper over libcapyfast (Zen 3 AVX2/FMA3/BMI2 & ARM NEON).

Automatically releases the Python GIL on every native call and falls back cleanly
to pure Python whenever the shared library is absent or disabled (`CAPYSLOP_FAST=0`).
"""

from __future__ import annotations

import ctypes
import sys
from array import array
from collections.abc import Callable, Sequence

from friendbot.fast_dsp import (
    biquad_highpass,
    biquad_lowpass,
    crossfade_segment_inplace,
    dc_block,
    estimate_f0_track,
    extract_vocal_features_pcm16,
    extract_vocal_features_pcm16_full,
    f32_to_pcm16_bytes,
    frame_rms,
    halfband_upsample_2x_offline,
    halfband_upsample_2x_stream,
    limiter_process_stereo,
    lookahead_limit_f32,
    lookahead_limit_pcm16,
    measure_lufs_mono,
    mix_and_limit_frame,
    mono_to_stereo_pcm16,
    pcm16_to_f32_dc_block,
    place_pitch_marks_arrays,
    schroeder_reverb,
    schroeder_reverb_arr,
    synth_note,
    synth_note_array,
    synth_notes_batch,
    td_psola_segment,
    td_psola_segment_arr,
    td_psola_warp_segment,
    yin_diff_cmndf,
)
from friendbot.fast_games import (
    WC_FLAG_CAN_MANAGE,
    WC_FLAG_LEASED,
    WC_FLAG_USER_MSG,
    NativeGcraTable,
    NativeTimingWheel,
    hanabi_can_match_slot,
    hanabi_distribution,
    hanabi_distribution_from_pool,
    hanabi_distribution_py,
    wc_plan_deletes,
    wc_plan_deletes_raw,
    wordle_eval_batch,
    wordle_eval_stats,
    wordle_filter_indices,
    wordle_histogram,
    wordle_pack_candidates,
    wordle_prefilter_scores,
    wordle_rank_avg_top_k,
    wordle_rank_strategy_top_k,
    wordle_rank_strategy_top_k_fast,
)
from friendbot.fast_loader import (
    _ABI_SPECS,
    _FNS,
    _TLS,
    _canvas_fill,
    _ext,
    _f32,
    _load,
    _ptr,
    _u8_view,
    call_int,
    get_float_fn,
    get_int_fn,
    get_ptr_fn,
    get_void_fn,
    has_c_ext,
    is_available,
    isa_info,
)

__all__ = [
    "WC_FLAG_CAN_MANAGE",
    "WC_FLAG_LEASED",
    "WC_FLAG_USER_MSG",
    "_ABI_SPECS",
    "_FNS",
    "_TLS",
    "NativeGcraTable",
    "NativeStreamConverter2x",
    "NativeTimingWheel",
    "_ext",
    "_load",
    "active_rms",
    "biquad_highpass",
    "biquad_lowpass",
    "canvas_downsample_2x",
    "canvas_fill_ellipse",
    "canvas_fill_fade",
    "canvas_fill_polygon",
    "canvas_fill_rect",
    "canvas_fill_ring",
    "canvas_new_filled",
    "canvas_u8_view",
    "crossfade_segment_inplace",
    "damerau_levenshtein_bounded",
    "dc_block",
    "encode_png_rgb24",
    "estimate_f0_track",
    "extract_vocal_features_pcm16",
    "extract_vocal_features_pcm16_full",
    "f32_to_pcm16_bytes",
    "fade_mono_pcm",
    "frame_rms",
    "fuzzy_min_dist_batch_ascii",
    "halfband_upsample_2x_offline",
    "halfband_upsample_2x_stream",
    "hanabi_can_match_slot",
    "hanabi_distribution",
    "hanabi_distribution_from_pool",
    "hanabi_distribution_py",
    "has_c_ext",
    "is_available",
    "isa_info",
    "karaoke_align_grid",
    "karaoke_fuzzy_catalog_scan",
    "karaoke_stage3_catalog_scan",
    "karaoke_stage34_scan_sparse",
    "limiter_process_stereo",
    "lookahead_limit_f32",
    "lookahead_limit_pcm16",
    "measure_lufs_mono",
    "mix_and_limit_frame",
    "mix_into_stereo",
    "mix_into_stereo_batch",
    "mono_to_stereo_pcm16",
    "normalize_pack_stereo_2x",
    "pack_ascii_fuzzy_tokens",
    "parody_add_vocal_phrase",
    "parody_mix_vocal_pocket",
    "parody_pocket_and_master_2x",
    "pcm16_to_f32_dc_block",
    "phonetic_skeleton_ascii",
    "place_pitch_marks_arrays",
    "png_pack_scanlines",
    "raw_mono_to_voice_pcm_2x",
    "resample_poly_sinc",
    "schroeder_reverb",
    "schroeder_reverb_arr",
    "sfx_bitcrushed_waiting",
    "sfx_bitcrushed_waiting_bytes",
    "sfx_chord_samples",
    "stereo_cosine_fade_tail",
    "synth_note",
    "synth_note_array",
    "synth_notes_batch",
    "td_psola_segment",
    "td_psola_segment_arr",
    "td_psola_warp_segment",
    "warp_word_into_mix",
    "waveform_rms",
    "wc_plan_deletes",
    "wc_plan_deletes_raw",
    "wordle_eval_batch",
    "wordle_eval_stats",
    "wordle_filter_indices",
    "wordle_histogram",
    "wordle_pack_candidates",
    "wordle_prefilter_scores",
    "wordle_rank_avg_top_k",
    "wordle_rank_strategy_top_k",
    "wordle_rank_strategy_top_k_fast",
    "yin_diff_cmndf",
]


def canvas_downsample_2x(
    src_rows: bytearray | bytes, width: int, height: int
) -> bytes | None:
    expected = width * 2 * height * 2 * 3
    if len(src_rows) != expected:
        return None
    ext = _ext()
    if ext is not None:
        return ext.canvas_downsample_2x(src_rows, width, height)
    if _load() is None:
        return None
    dst = bytearray(width * height * 3)
    src_t = ctypes.c_uint8 * expected
    src_buf = (
        src_t.from_buffer(src_rows)
        if isinstance(src_rows, bytearray)
        else src_t.from_buffer_copy(src_rows)
    )
    rc = call_int(
        "capy_canvas_downsample_2x",
        src_buf,
        (ctypes.c_uint8 * len(dst)).from_buffer(dst),
        width,
        height,
    )
    return bytes(dst) if rc == 0 else None


def encode_png_rgb24(pixels: bytes, width: int, height: int) -> bytes | None:
    """Multi-core SIMD RFC 2083/1951 PNG encoder (bit-exact decode, 20-35x faster)."""
    if width <= 0 or height <= 0 or len(pixels) != width * height * 3:
        return None
    ext = _ext()
    if ext is not None:
        return ext.encode_png_rgb24(pixels, width, height)
    if _load() is None:
        return None
    raw_total = height * (width * 3 + 1)
    cap = raw_total + (raw_total >> 3) + 4096
    out = bytearray(cap)
    n = call_int(
        "capy_encode_png_rgb24",
        pixels,
        width,
        height,
        (ctypes.c_uint8 * cap).from_buffer(out),
        cap,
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
                rows, wide, *clip, left, right, first_y, last_y, *colour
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
            ext.canvas_fill_fade(rows, wide, *clip, first_y, last_y, *first, *last)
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
                rows, wide, *clip, cx_s, cy_s, rx_s, ry_s, first_y, last_y, *colour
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
                *clip,
                cx_s,
                cy_s,
                outer_s,
                inner_s,
                first_y,
                last_y,
                *colour,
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
                rows, wide, *clip, points, scale, first_y, last_y, *colour
            )
        )
    pts_arr = array("d", (c for pt in points for c in pt))
    return _canvas_fill(
        "capy_canvas_fill_polygon",
        rows,
        wide,
        clip,
        _ptr(pts_arr),
        len(points),
        scale,
        first_y,
        last_y,
        *colour,
    )


def png_pack_scanlines(pixels: bytes, width: int, height: int) -> bytearray | None:
    if (
        _load() is None
        or width <= 0
        or height <= 0
        or len(pixels) != width * height * 3
    ):
        return None
    raw = bytearray(height * (width * 3 + 1))
    if call_int("capy_png_pack_scanlines", pixels, _u8_view(raw), width, height) != 0:
        return None
    return raw


def canvas_new_filled(
    wide: int, high: int, colour: tuple[int, int, int]
) -> bytearray | None:
    """Allocate an uninitialized RGB24 canvas and fill it via multi-core SIMD."""
    ext = _ext()
    if ext is None or wide <= 0 or high <= 0:
        return None
    return ext.canvas_new_filled(wide, high, colour[0], colour[1], colour[2])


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
        call_int(
            "capy_mix_into_stereo",
            _ptr(left),
            _ptr(right),
            len(left),
            _ptr(buf),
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
        call_int(
            "capy_mix_into_stereo_batch",
            _ptr(left),
            _ptr(right),
            len(left),
            _ptr(buf_ptrs),
            _ptr(buf_lens),
            _ptr(offsets),
            _ptr(gls),
            _ptr(grs),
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
        call_int(
            "capy_stereo_cosine_fade_tail", _ptr(left), _ptr(right), len(left), fade_n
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
    if _load() is None or not phrase_pcm or sys.byteorder != "little":
        return None
    n_phrase = len(phrase_pcm) // 2
    if n_phrase <= 0:
        return 0
    rc = call_int(
        "capy_parody_add_vocal_phrase",
        _ptr(vocal_bus),
        _ptr(vocal_env),
        len(vocal_bus),
        phrase_pcm,
        n_phrase,
        off,
        target_peak,
    )
    return rc if rc >= 0 else None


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
    n = min(len(back_l), len(back_r))
    if _load() is None or n <= 0:
        return None
    mix_l, mix_r = array("f", [0.0]) * n, array("f", [0.0]) * n
    vb_p = _ptr(vocal_bus) if has_vocals and vocal_bus is not None else None
    ve_p = _ptr(vocal_env) if has_vocals and vocal_env is not None else None
    rc = call_int(
        "capy_parody_mix_vocal_pocket",
        _ptr(back_l),
        _ptr(back_r),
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
        _ptr(mix_l),
        _ptr(mix_r),
    )
    return (mix_l, mix_r) if rc == 0 else None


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
    if _load() is None or tgt_len <= 0 or src_e <= src_s:
        return False
    ref_p = _ptr(smooth_ref_arr) if smooth_ref_arr else None
    return (
        call_int(
            "capy_warp_word_into_mix",
            _ptr(samples),
            len(samples),
            _ptr(f0s_arr),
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
            _ptr(out_mix),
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
    if _load() is None:
        return None
    act_a, ons_a = _f32(activity), _f32(onset)
    ls_a, le_a = array("d", line_starts), array("d", line_ends)
    out = array("d", [0.0]) * 6
    rc = call_int(
        "capy_karaoke_align_grid",
        _ptr(act_a),
        _ptr(ons_a),
        n,
        hop_sec,
        _ptr(ls_a),
        _ptr(le_a),
        n_lines,
        search_bound,
        step_coarse,
        _ptr(out),
    )
    return (out[0], out[1], out[2], out[3], out[4], out[5]) if rc == 0 else None


def damerau_levenshtein_bounded(a: str, b: str, max_dist: int = 2) -> int | None:
    """Banded stack-resident OSA Damerau-Levenshtein distance in C11."""
    if _load() is None:
        return None
    return call_int(
        "capy_damerau_levenshtein_bounded_u32",
        a.encode("utf-32-le"),
        len(a),
        b.encode("utf-32-le"),
        len(b),
        max_dist,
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
    return call_int(
        "capy_fuzzy_min_dist_batch_ascii",
        qb,
        len(qb),
        max_d,
        tok_buf,
        _ptr(tok_offs),
        _ptr(tok_lens),
        _ptr(tok_masks),
        n_toks,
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
    rc = call_int(
        "capy_karaoke_fuzzy_catalog_scan",
        q_buf or b"\x00",
        _ptr(q_offs) if q_offs else 0,
        _ptr(q_lens) if q_lens else 0,
        _ptr(q_masks) if q_masks else 0,
        _ptr(q_max_ds) if q_max_ds else 0,
        len(q_offs),
        q_comp or b"\x00",
        len(q_comp),
        tok_buf or b"\x00",
        _ptr(tok_offs) if tok_offs else 0,
        _ptr(tok_lens) if tok_lens else 0,
        _ptr(tok_masks) if tok_masks else 0,
        _ptr(track_tok_start),
        title_buf or b"\x00",
        _ptr(title_offs),
        _ptr(title_lens),
        _ptr(title_masks),
        artist_buf or b"\x00",
        _ptr(artist_offs),
        _ptr(artist_lens),
        _ptr(artist_masks),
        n_tracks,
        _ptr(out_hits),
        _ptr(out_cbonus),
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
    rc = call_int(
        "capy_karaoke_stage3_catalog_scan",
        raw_norm or b"\x00",
        len(raw_norm),
        q_comp or b"\x00",
        len(q_comp),
        q_buf or b"\x00",
        _ptr(q_offs) if q_offs else 0,
        _ptr(q_lens) if q_lens else 0,
        len(q_offs),
        raw_f_buf or b"\x00",
        _ptr(raw_f_offs),
        _ptr(raw_f_lens),
        title_c_buf or b"\x00",
        _ptr(title_c_offs),
        _ptr(title_c_lens),
        meta_c_buf or b"\x00",
        _ptr(meta_c_offs),
        _ptr(meta_c_lens),
        lyrics_c_buf or b"\x00",
        _ptr(lyrics_c_offs),
        _ptr(lyrics_c_lens),
        ttok_buf or b"\x00",
        _ptr(ttok_offs) if ttok_offs else 0,
        _ptr(ttok_lens) if ttok_lens else 0,
        _ptr(ttok_starts),
        atok_buf or b"\x00",
        _ptr(atok_offs) if atok_offs else 0,
        _ptr(atok_lens) if atok_lens else 0,
        _ptr(atok_starts),
        n_tracks,
        _ptr(out_exact),
        _ptr(out_compact),
        _ptr(out_ta),
    )
    return (out_exact, out_compact, out_ta) if rc == 0 else None


def phonetic_skeleton_ascii(token: str) -> str | None:
    """Exact ASCII phonetic skeleton folding in C (mirrors _PHONETIC_SUBS)."""
    ext = _ext()
    if ext is None or not token.isascii():
        return None
    return ext.phonetic_skeleton_ascii(token)


def karaoke_stage34_scan_sparse(
    raw_norm: bytes,
    q_comp_s3: bytes,
    q_ptoks: Sequence[str],
    s3_pack: tuple[object, ...],
    *,
    run_s4: bool,
    q_comp_s4: bytes,
    s4_pack: tuple[object, ...],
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
    has_fg = 1 if fixed_gain is not None else 0
    fg_val = float(fixed_gain) if fixed_gain is not None else 1.0
    fades = 1 if apply_fades else 0
    ext = _ext()
    if ext is not None:
        return ext.raw_mono_to_voice_pcm_2x(
            raw_pcm,
            rate,
            target_lufs,
            has_fg,
            fg_val,
            fades,
            *bq1,
            *bq2,
            ceiling,
            min_gain,
            max_gain,
            hb_taps_f32,
            len(hb_taps_f32),
        )
    if _load() is None:
        return None
    out = array("h", [0]) * (4 * n)
    rc = call_int(
        "capy_raw_mono_to_voice_pcm_2x",
        raw_pcm,
        n,
        rate,
        target_lufs,
        has_fg,
        fg_val,
        fades,
        *bq1,
        *bq2,
        ceiling,
        min_gain,
        max_gain,
        _ptr(hb_taps_f32),
        len(hb_taps_f32),
        _ptr(out),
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
    if _load() is None:
        return None
    l_arr = _f32(left_24k if isinstance(left_24k, array) else left_24k[:n])
    r_arr = _f32(right_24k if isinstance(right_24k, array) else right_24k[:n])
    out = array("h", [0]) * (4 * n)
    rc = call_int(
        "capy_normalize_pack_stereo_2x",
        _ptr(l_arr),
        _ptr(r_arr),
        n,
        rate,
        target_lufs,
        dual_mono_offset,
        *bq1,
        *bq2,
        ceiling,
        _ptr(hb_taps_f32),
        len(hb_taps_f32),
        _ptr(out),
    )
    if rc < 0:
        return None
    return (1, b"") if rc == 1 else (0, out.tobytes())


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
        self._ext_cap: object = None
        self._ext_proc: Callable[[object, bytes, float], bytes | None] | None = None
        self._handle: int | None = None
        self._fn_destroy: Callable[[int], None] | None = None
        self._fn_proc: Callable[..., int] | None = None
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
        handle = get_ptr_fn("capy_stream_conv_create")(
            rate, ceiling, lookahead_ms, release_ms, _ptr(hb_taps_f32), len(hb_taps_f32)
        )
        if not handle:
            raise MemoryError("capy_stream_conv_create failed")
        self._handle = handle
        self._fn_destroy = get_void_fn("capy_stream_conv_destroy")
        self._fn_proc = get_int_fn("capy_stream_conv_process_2x")

    def process_chunk(self, raw_pcm: bytes, gain: float) -> bytes | None:
        if not raw_pcm or sys.byteorder != "little":
            return None
        if self._ext_cap is not None and self._ext_proc is not None:
            return self._ext_proc(self._ext_cap, raw_pcm, gain)
        if not self._handle or self._fn_proc is None:
            return None
        n = len(raw_pcm) // 2
        if n <= 0:
            return b""
        need = 4 * n
        if need > self._out_cap:
            self._out_buf = array("h", [0]) * need
            self._out_cap = need
        rc = int(self._fn_proc(self._handle, raw_pcm, n, gain, _ptr(self._out_buf)))
        return memoryview(self._out_buf)[:need].tobytes() if rc == 0 else None

    def close(self) -> None:
        self._ext_cap = None
        h = self._handle
        if h and self._fn_destroy is not None:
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
    rc = call_int(
        "capy_resample_poly_sinc",
        _ptr(samples),
        n,
        src_rate,
        dst_rate,
        _ptr(out),
        out_len,
    )
    return out if rc == 0 else None


def waveform_rms(samples: array[int], count: int) -> bytes | None:
    """SIMD int16->uint8 RMS waveform envelope bars."""
    n = len(samples)
    if _load() is None or n <= 0 or count <= 0 or count > 1024:
        return None
    out = array("B", [0]) * count
    rc = call_int("capy_waveform_rms", _ptr(samples), n, count, _ptr(out))
    return out.tobytes() if rc == 0 else None


def active_rms(samples: array[int], rate: int, gate_rms: float) -> float | None:
    """SIMD active-block RMS above speech gate."""
    n = len(samples)
    if _load() is None or n <= 0 or rate <= 0:
        return None
    return float(get_float_fn("capy_active_rms")(_ptr(samples), n, rate, gate_rms))


def fade_mono_pcm(samples: array[int], fi: int, fo: int) -> bool:
    """In-place cosine-recurrence fade-in/fade-out on int16 array."""
    n = len(samples)
    if _load() is None or n <= 0:
        return False
    return call_int("capy_fade_mono_pcm", _ptr(samples), n, fi, fo) == 0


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
    rc = call_int(
        "capy_sfx_chord_samples",
        _ptr(f_arr),
        len(f_arr),
        n_samples,
        rate,
        amp,
        wave_kind,
        _ptr(out),
    )
    return out if rc == 0 else None


def sfx_bitcrushed_waiting(n_samples: int, rate: int) -> array[int] | None:
    """Native 8-bit sample-and-hold thinking jingle synthesizer."""
    if _load() is None or n_samples <= 0 or rate <= 0:
        return None
    out = array("h", [0]) * n_samples
    rc = call_int("capy_sfx_bitcrushed_waiting", n_samples, rate, _ptr(out))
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
