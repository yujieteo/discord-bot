"""Native Wordle, Hanabi, and Channel Governor (GCRA / WC / Timing Wheel) bindings."""

from __future__ import annotations

import ctypes
from array import array
from collections.abc import Sequence

from friendbot.fast_loader import (
    _TLS,
    _ext,
    _load,
    _ptr,
    _u8_view,
    call_int,
    get_int_fn,
    get_ptr_fn,
    get_void_fn,
)

WC_FLAG_USER_MSG = 1
WC_FLAG_CAN_MANAGE = 2
WC_FLAG_LEASED = 4

_WORDLE_PACK_CACHE: dict[int, tuple[tuple[str, ...], bytes]] = {}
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
    if _load() is None or len(guess) != 5 or len(packed_cands) != n_cands * 5:
        return None
    counts = array("i", [0]) * 243
    max_b, b_cnt = ctypes.c_int32(0), ctypes.c_int32(0)
    rc = call_int(
        "capy_wordle_histogram",
        packed_cands,
        n_cands,
        guess.encode("ascii"),
        _ptr(counts),
        ctypes.byref(max_b),
        ctypes.byref(b_cnt),
    )
    return (counts, int(max_b.value), int(b_cnt.value)) if rc == 0 else None


def wordle_eval_stats(
    packed_cands: bytes, n_cands: int, guess: str
) -> tuple[int, array[int], array[float]] | None:
    """Return `(rc, counts_243, stats_13)` where `rc==1` means useless guess."""
    if _load() is None or len(guess) != 5 or len(packed_cands) != n_cands * 5:
        return None
    counts, stats = array("i", [0]) * 243, array("d", [0.0]) * 13
    rc = call_int(
        "capy_wordle_eval_stats",
        packed_cands,
        n_cands,
        guess.encode("ascii"),
        _ptr(counts),
        _ptr(stats),
    )
    return (rc, counts, stats) if rc >= 0 else None


def wordle_filter_indices(
    packed_cands: bytes, n_cands: int, guess: str, target_pat: int
) -> list[int] | None:
    if _load() is None or len(guess) != 5 or len(packed_cands) != n_cands * 5:
        return None
    out = array("i", [0]) * n_cands
    kept = call_int(
        "capy_wordle_filter_indices",
        packed_cands,
        n_cands,
        guess.encode("ascii"),
        target_pat,
        _ptr(out),
    )
    return out[:kept].tolist() if kept >= 0 else None


def wordle_eval_batch(
    packed_cands: bytes, n_cands: int, packed_pool: bytes, n_pool: int
) -> tuple[array[float], array[int]] | None:
    """Single-call batch Wordle evaluator for all `n_pool` guesses at once."""
    if (
        _load() is None
        or n_cands <= 0
        or n_pool <= 0
        or len(packed_cands) != n_cands * 5
        or len(packed_pool) != n_pool * 5
    ):
        return None
    stats, rcs = array("d", [0.0]) * (n_pool * 13), array("i", [0]) * n_pool
    rc = call_int(
        "capy_wordle_eval_batch",
        packed_cands,
        n_cands,
        packed_pool,
        n_pool,
        _ptr(stats),
        _ptr(rcs),
    )
    return (stats, rcs) if rc == 0 else None


def wordle_prefilter_scores(
    packed_cands: bytes, n_cands: int, packed_allowed: bytes, n_allowed: int
) -> array[float] | None:
    if (
        _load() is None
        or n_cands <= 0
        or n_allowed <= 0
        or len(packed_cands) != n_cands * 5
        or len(packed_allowed) != n_allowed * 5
    ):
        return None
    out = array("d", [0.0]) * n_allowed
    rc = call_int(
        "capy_wordle_prefilter_scores",
        packed_cands,
        n_cands,
        packed_allowed,
        n_allowed,
        _ptr(out),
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
    if (
        _load() is None
        or n_cands <= 2
        or n_allowed <= 0
        or limit <= 0
        or len(packed_cands) != n_cands * 5
        or len(packed_allowed) != n_allowed * 5
    ):
        return None
    out_idx = array("i", [0]) * limit
    out_sum = array("d", [0.0]) * (limit * 5)
    got = call_int(
        "capy_wordle_rank_avg_top_k",
        packed_cands,
        n_cands,
        packed_allowed,
        n_allowed,
        limit,
        _ptr(out_idx),
        _ptr(out_sum),
    )
    return (out_idx, out_sum, got) if got >= 0 else None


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
    got = call_int(
        "capy_wordle_rank_full_top_k",
        packed_cands,
        n_cands,
        packed_allowed,
        n_allowed,
        limit,
        sid,
        packed_anchors if n_anchors > 0 else None,
        n_anchors,
        rem_budget,
        _ptr(bw_arr) if bw_arr is not None else 0,
        _ptr(out_idx),
        _ptr(out_sum),
    )
    return (out_idx, out_sum, got) if got >= 0 else None


def _unpack_hanabi(
    tot: float, prob_flat: array[float], hand_len: int
) -> tuple[float, list[list[float]]]:
    if tot <= 0.0:
        return 0.0, []
    return tot, [prob_flat[i * 25 : (i + 1) * 25].tolist() for i in range(hand_len)]


def hanabi_distribution(
    deck: Sequence[int], masks: Sequence[int], hand_len: int
) -> tuple[float, list[list[float]]] | None:
    if _load() is None or not (0 < hand_len <= 6) or len(deck) > 64:
        return None
    d_arr, m_arr = array("B", deck), array("I", masks)
    prob_flat = array("d", [0.0]) * (hand_len * 25)
    total = ctypes.c_double(0.0)
    rc = call_int(
        "capy_hanabi_distribution",
        _ptr(d_arr),
        _ptr(m_arr),
        len(deck),
        hand_len,
        _ptr(prob_flat),
        ctypes.byref(total),
    )
    return _unpack_hanabi(float(total.value), prob_flat, hand_len) if rc == 0 else None


def hanabi_distribution_from_pool(
    pool_25: Sequence[int], allowed_masks: Sequence[int]
) -> tuple[float, list[list[float]]] | None:
    hand_len = len(allowed_masks)
    if _load() is None or not (0 < hand_len <= 6) or len(pool_25) != 25:
        return None
    p_arr, m_arr = array("i", pool_25), array("I", allowed_masks)
    prob_flat: array[float] | None = getattr(_TLS, "hanabi_prob", None)
    if prob_flat is None:
        prob_flat = array("d", [0.0]) * 150
        _TLS.hanabi_prob = prob_flat
    total = ctypes.c_double(0.0)
    rc = call_int(
        "capy_hanabi_distribution_from_pool",
        _ptr(p_arr),
        _ptr(m_arr),
        hand_len,
        _ptr(prob_flat),
        ctypes.byref(total),
    )
    return _unpack_hanabi(float(total.value), prob_flat, hand_len) if rc == 0 else None


def hanabi_can_match_slot(
    copies: Sequence[int], own_masks: Sequence[int], slot: int, target_mask: int
) -> bool | None:
    if _load() is None or len(own_masks) > 6 or len(copies) != 25:
        return None
    c_arr, m_arr = array("i", copies), array("I", own_masks)
    return bool(
        call_int(
            "capy_hanabi_can_match_slot",
            _ptr(c_arr),
            _ptr(m_arr),
            len(own_masks),
            slot,
            ctypes.c_uint32(target_mask),
        )
    )


def hanabi_distribution_py(
    allowed: Sequence[Sequence[int]], pool: Sequence[int]
) -> tuple[float, list[list[float]]] | None:
    """Direct CPython C-API Hanabi mask-grouped DP (zero ctypes/array marshalling)."""
    ext = _ext()
    return ext.hanabi_distribution_py(allowed, pool) if ext is not None else None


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
        if _load() is None:
            raise RuntimeError("libcapyfast unavailable")
        handle = get_ptr_fn("capy_gcra_create")(capacity_pow2)
        if not handle:
            raise MemoryError("capy_gcra_create failed")
        self._handle: int | None = handle
        self._fn_destroy = get_void_fn("capy_gcra_destroy")
        self._fn_reset = get_void_fn("capy_gcra_reset")
        self._fn_check = get_int_fn("capy_gcra_check_pair")
        self._fn_batch = get_int_fn("capy_gcra_eval_batch")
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
        admitted = int(
            self._fn_batch(
                self._handle,
                _ptr(channel_ids),
                _ptr(user_ids),
                _ptr(now_ns),
                _ptr(costs),
                n,
                u_emission_ns,
                u_burst_cap_ns,
                c_emission_ns,
                c_burst_cap_ns,
                _u8_view(verdicts),
                _ptr(retries),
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
    raw = wc_plan_deletes_raw(channel_ids, msg_ids, flags, now_ms, max_batch)
    if raw is None:
        return None
    n_ops, out_ch, out_kind, out_off, out_cnt, out_mids, stats = raw
    ops: list[tuple[int, int, list[int]]] = [
        (
            int(out_ch[i]),
            int(out_kind[i]),
            list(out_mids[out_off[i] : out_off[i] + out_cnt[i]]),
        )
        for i in range(n_ops)
    ]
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
    if _load() is None:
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
    n_ops = call_int(
        "capy_wc_plan_deletes",
        _ptr(channel_ids),
        _ptr(msg_ids),
        _ptr(flags),
        n,
        now_ms,
        max_batch,
        _ptr(out_ch),
        _ptr(out_kind),
        _ptr(out_off),
        _ptr(out_cnt),
        _ptr(out_mids),
        _ptr(stats),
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
        if _load() is None:
            raise RuntimeError("libcapyfast unavailable")
        handle = get_ptr_fn("capy_wheel_create")(capacity_pow2, start_sec)
        if not handle:
            raise MemoryError("capy_wheel_create failed")
        self._handle: int | None = handle
        self._fn_destroy = get_void_fn("capy_wheel_destroy")
        self._fn_size = get_int_fn("capy_wheel_size")
        self._fn_enqueue = get_int_fn("capy_wheel_enqueue")
        self._fn_enqueue_batch = get_int_fn("capy_wheel_enqueue_batch")
        self._fn_cancel = get_int_fn("capy_wheel_cancel")
        self._fn_cancel_batch = get_int_fn("capy_wheel_cancel_batch")
        self._fn_lease = get_int_fn("capy_wheel_set_lease")
        self._fn_advance = get_int_fn("capy_wheel_advance")
        self._buf_cap = 0
        self._out_ch: array[int] = array("Q")
        self._out_mid: array[int] = array("Q")
        self._out_fl: array[int] = array("B")
        self._p_ch: int = 0
        self._p_mid: int = 0
        self._p_fl: int = 0
        self._ensure_scratch(2048)

    def _ensure_scratch(self, size: int) -> None:
        if size <= self._buf_cap:
            return
        self._buf_cap = size
        self._out_ch = array("Q", [0]) * size
        self._out_mid = array("Q", [0]) * size
        self._out_fl = array("B", [0]) * size
        self._p_ch = _ptr(self._out_ch)
        self._p_mid = _ptr(self._out_mid)
        self._p_fl = _ptr(self._out_fl)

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
                _ptr(channel_ids),
                _ptr(msg_ids),
                _ptr(expire_secs),
                _ptr(flags),
                n,
            )
        )

    def cancel(self, msg_id: int) -> bool:
        return bool(self._fn_cancel(self._handle, msg_id))

    def cancel_batch(self, msg_ids: array[int]) -> int:
        n = len(msg_ids)
        if n == 0:
            return 0
        return int(self._fn_cancel_batch(self._handle, _ptr(msg_ids), n))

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
