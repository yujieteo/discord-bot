"""Wordle pattern scoring and live guess ranking engine."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from friendbot import fast

type LiveStrategy = Literal[
    "bayes", "avg", "minimax", "greedy", "weighted", "top3", "uniform", "p3"
]
type AdversaryHypothesis = Literal["uniform", "linear", "weighted", "top3", "greedy"]

ALL_GREEN = "22222"
ALL_GREEN_INT = 242
PATTERNS = 243
ADVERSARY_HYPOTHESES: tuple[AdversaryHypothesis, ...] = (
    "uniform",
    "linear",
    "weighted",
    "top3",
    "greedy",
)
UNIFORM_BAYES_WEIGHTS: dict[AdversaryHypothesis, float] = dict.fromkeys(
    ADVERSARY_HYPOTHESES, 0.2
)
BAYES_ANCHOR_GUESSES: tuple[str, ...] = (
    "layer",
    "shunt",
    "clamp",
    "jambu",
    "taler",
    "rated",
    "ratel",
    "alter",
    "tarse",
    "salet",
    "wizzo",
)
_POW3: tuple[int, ...] = (1, 3, 9, 27, 81)


@dataclass(frozen=True, slots=True)
class LiveSuggestion:
    guess: str
    entropy: float
    expected_remaining: float
    buckets: int
    max_bucket: int
    in_candidates: bool


@dataclass(frozen=True, slots=True)
class _RankedCandidate:
    guess: str
    entropy: float
    expected_remaining: float
    buckets: int
    max_bucket: int
    in_candidates: bool
    max_bucket_ties: int
    weighted_exp: float
    top3_exp: float
    uniform_exp: float
    singletons: int
    bayes_p4: float


def compute_score_int(answer: str, guess: str) -> int:
    tiles = [0, 0, 0, 0, 0]
    rem = [0] * 26
    for i in range(5):
        if guess[i] == answer[i]:
            tiles[i] = 2
        else:
            idx = ord(answer[i]) - 97
            if 0 <= idx < 26:
                rem[idx] += 1
    code = 0
    for i in range(5):
        t = tiles[i]
        if t == 0:
            idx = ord(guess[i]) - 97
            if 0 <= idx < 26 and rem[idx] > 0:
                t = 1
                rem[idx] -= 1
        code += t * _POW3[i]
    return code


def pattern_from_int(pat: int) -> str:
    out: list[str] = []
    v = pat
    for _ in range(5):
        out.append(str(v % 3))
        v //= 3
    return "".join(out)


def int_from_pattern(pat: str) -> int:
    return (
        (ord(pat[0]) - 48)
        + 3 * (ord(pat[1]) - 48)
        + 9 * (ord(pat[2]) - 48)
        + 27 * (ord(pat[3]) - 48)
        + 81 * (ord(pat[4]) - 48)
    )


def compute_score(answer: str, guess: str) -> str:
    return pattern_from_int(compute_score_int(answer, guess))


def _estimate_remaining(bucket_size: int) -> float:
    if bucket_size <= 1:
        return float(bucket_size)
    if bucket_size == 2:
        return 1.5
    return 1.0 + 0.36 * math.log2(bucket_size)


def _bucket_win_prob(bucket_size: int, remaining_guesses: int) -> float:
    if bucket_size <= 1:
        return 1.0
    if remaining_guesses <= 2:
        return 0.0
    if bucket_size == 2:
        return 1.0
    if remaining_guesses == 3:
        if bucket_size <= 10:
            return 0.985 - 0.004 * (bucket_size - 2)
        return max(0.05, 1.0 - 0.013 * (bucket_size - 6))
    return max(0.1, 1.0 - 0.0014 * bucket_size)


def _python_prefilter_scores(
    candidates: Sequence[str], allowed_guesses: Sequence[str]
) -> list[tuple[float, str]]:
    pos_freq = [0] * (5 * 26)
    any_freq = [0] * 26
    for w in candidates:
        seen_mask = 0
        for p in range(5):
            ch = ord(w[p]) - 97
            pos_freq[p * 26 + ch] += 1
            bit = 1 << ch
            if (seen_mask & bit) == 0:
                seen_mask |= bit
                any_freq[ch] += 1
    scored: list[tuple[float, str]] = []
    for w in allowed_guesses:
        seen_mask = 0
        s = 0.0
        for p in range(5):
            ch = ord(w[p]) - 97
            s += pos_freq[p * 26 + ch] * 1.4
            bit = 1 << ch
            if (seen_mask & bit) == 0:
                seen_mask |= bit
                s += any_freq[ch]
        scored.append((s, w))
    return scored


def _prefilter_guess_pool(
    candidates: Sequence[str],
    allowed_guesses: Sequence[str],
    strategy: LiveStrategy,
    *,
    packed_cands: bytes | None = None,
) -> list[str]:
    if len(candidates) <= 400 and len(allowed_guesses) <= 800:
        return list(allowed_guesses)
    scored: list[tuple[float, str]] = []
    if fast.is_available():
        packed_c = (
            packed_cands
            if packed_cands is not None
            else fast.wordle_pack_candidates(candidates)
        )
        packed_a = fast.wordle_pack_candidates(allowed_guesses)
        native_scores = fast.wordle_prefilter_scores(
            packed_c, len(candidates), packed_a, len(allowed_guesses)
        )
        if native_scores is not None:
            scored = list(zip(native_scores, allowed_guesses, strict=True))
    if not scored:
        scored = _python_prefilter_scores(candidates, allowed_guesses)
    scored.sort(key=lambda item: item[0], reverse=True)
    cap = 260 if len(candidates) > 500 else 500
    if strategy == "uniform":
        return list(
            dict.fromkeys(
                [*(w for _, w in scored[-220:]), *(w for _, w in scored[:120])]
            )
        )
    if strategy == "bayes":
        allow_set = set(allowed_guesses)
        anchors = [w for w in BAYES_ANCHOR_GUESSES if w in allow_set]
        return list(
            dict.fromkeys(
                [
                    *anchors,
                    *(w for _, w in scored[:200]),
                    *(w for _, w in scored[-100:]),
                ]
            )
        )
    cand_top = list(candidates[:120]) if len(candidates) <= 120 else []
    return list(dict.fromkeys([*cand_top, *(w for _, w in scored[:cap])]))


def _compute_bayes_win_prob(
    counts: Sequence[int],
    non_win_count: int,
    max_bucket: int,
    max_bucket_ties: int,
    w_denom: float,
    top_sizes: tuple[int, int, int],
    top_k: int,
    rem_budget: int,
    weights: Mapping[AdversaryHypothesis, float],
) -> float:
    if non_win_count == 0:
        return 0.0
    u_win = l_win = l_den = w_win = g_win = 0.0
    for p, c in enumerate(counts):
        if c == 0 or p == ALL_GREEN_INT:
            continue
        v = _bucket_win_prob(c, rem_budget)
        u_win += v
        l_den += c
        l_win += c * v
        w_win += c * c * v
        if c == max_bucket:
            g_win += v
    t1, t2, t3 = top_sizes
    p_u = u_win / non_win_count
    p_l = (l_win / l_den) if l_den > 0 else 1.0
    p_w = (w_win / w_denom) if w_denom > 0 else 1.0
    p_t = (
        (
            (_bucket_win_prob(t1, rem_budget) if t1 > 0 else 0.0)
            + (_bucket_win_prob(t2, rem_budget) if t2 > 0 else 0.0)
            + (_bucket_win_prob(t3, rem_budget) if t3 > 0 else 0.0)
        )
        / top_k
        if top_k > 0
        else 1.0
    )
    p_g = (g_win / max_bucket_ties) if max_bucket_ties > 0 else 1.0
    return (
        weights["uniform"] * p_u
        + weights["linear"] * p_l
        + weights["weighted"] * p_w
        + weights["top3"] * p_t
        + weights["greedy"] * p_g
    )


def _update_top3(c: int, t1: int, t2: int, t3: int) -> tuple[int, int, int]:
    if c >= t1:
        return c, t1, t2
    if c >= t2:
        return t1, c, t2
    if c > t3:
        return t1, t2, c
    return t1, t2, t3


def _python_eval_stats(
    guess: str, candidates: Sequence[str], inv_n: float
) -> tuple[Sequence[int], tuple[float, ...]] | None:
    counts = [0] * PATTERNS
    max_bucket = bucket_count = 0
    for cand in candidates:
        p = compute_score_int(cand, guess)
        nxt = counts[p] + 1
        counts[p] = nxt
        if nxt == 1:
            bucket_count += 1
        if p != ALL_GREEN_INT and nxt > max_bucket:
            max_bucket = nxt
    if max_bucket == len(candidates):
        return None
    entropy = w_denom = w_numer = unif_sum = 0.0
    exp_rem = 1.0
    max_bucket_ties = non_win_count = singletons = 0
    t1 = t2 = t3 = 0
    for p, c in enumerate(counts):
        if c == 0:
            continue
        prob = c * inv_n
        entropy -= prob * math.log2(prob)
        if p == ALL_GREEN_INT:
            continue
        est = _estimate_remaining(c)
        exp_rem += prob * est
        w2 = float(c * c)
        w_denom += w2
        w_numer += w2 * est
        unif_sum += 1.0 if c == 1 else (2.0 if c == 2 else 2.15 + 0.06 * math.log2(c))
        non_win_count += 1
        singletons += 1 if c == 1 else 0
        max_bucket_ties += 1 if c == max_bucket else 0
        t1, t2, t3 = _update_top3(c, t1, t2, t3)
    stats = (
        float(max_bucket),
        float(bucket_count),
        entropy,
        exp_rem,
        float(max_bucket_ties),
        w_denom,
        w_numer,
        unif_sum,
        float(non_win_count),
        float(singletons),
        float(t1),
        float(t2),
        float(t3),
    )
    return counts, stats


def _candidate_from_stats(
    guess: str,
    st: Sequence[float],
    *,
    in_candidates: bool,
    bayes_p4: float = 0.0,
) -> _RankedCandidate:
    max_bucket, bucket_count = int(st[0]), int(st[1])
    entropy, exp_rem = float(st[2]), float(st[3])
    max_bucket_ties = int(st[4])
    w_denom, w_numer, unif_sum = float(st[5]), float(st[6]), float(st[7])
    non_win_count, singletons = int(st[8]), int(st[9])
    t1, t2, t3 = int(st[10]), int(st[11]), int(st[12])
    weighted_exp = 1.0 + (w_numer / w_denom if w_denom > 0 else 0.0)
    uniform_exp = 1.0 + (unif_sum / non_win_count if non_win_count > 0 else 0.0)
    top_k = min(3, non_win_count)
    top_sum = (
        (_estimate_remaining(t1) if t1 > 0 else 0.0)
        + (_estimate_remaining(t2) if t2 > 0 else 0.0)
        + (_estimate_remaining(t3) if t3 > 0 else 0.0)
    )
    top3_exp = 1.0 + (top_sum / top_k if top_k > 0 else 0.0)
    return _RankedCandidate(
        guess=guess,
        entropy=entropy,
        expected_remaining=exp_rem,
        buckets=bucket_count,
        max_bucket=max_bucket,
        in_candidates=in_candidates,
        max_bucket_ties=max_bucket_ties,
        weighted_exp=weighted_exp,
        top3_exp=top3_exp,
        uniform_exp=uniform_exp,
        singletons=singletons,
        bayes_p4=bayes_p4,
    )


def _evaluate_live_guess(
    guess: str,
    candidates: Sequence[str],
    cand_set: frozenset[str],
    inv_n: float,
    strategy: LiveStrategy,
    rem_budget: int,
    bayes_w: Mapping[AdversaryHypothesis, float],
    *,
    packed_cands: bytes | None = None,
) -> _RankedCandidate | None:
    native_eval = (
        fast.wordle_eval_stats(packed_cands, len(candidates), guess)
        if packed_cands is not None
        else None
    )
    if native_eval is not None:
        rc, counts, st = native_eval
        if rc == 1:
            return None
    else:
        py_eval = _python_eval_stats(guess, candidates, inv_n)
        if py_eval is None:
            return None
        counts, st = py_eval
    non_win_count = int(st[8])
    bayes_p4 = (
        _compute_bayes_win_prob(
            counts,
            non_win_count,
            int(st[0]),
            int(st[4]),
            float(st[5]),
            (int(st[10]), int(st[11]), int(st[12])),
            min(3, non_win_count),
            rem_budget,
            bayes_w,
        )
        if strategy == "bayes"
        else 0.0
    )
    return _candidate_from_stats(
        guess, st, in_candidates=guess in cand_set, bayes_p4=bayes_p4
    )


type _RankKeyFn = Callable[[_RankedCandidate], tuple[float | int, ...]]

_RANK_KEYS: dict[str, _RankKeyFn] = {
    "bayes": lambda c: (-round(c.bayes_p4, 9), c.max_bucket, -c.entropy),
    "minimax": lambda c: (
        c.max_bucket,
        c.max_bucket_ties,
        round(c.expected_remaining, 9),
        0 if c.in_candidates else 1,
        -c.entropy,
    ),
    "greedy": lambda c: (
        c.max_bucket,
        c.max_bucket_ties,
        round(c.expected_remaining, 9),
        0 if c.in_candidates else 1,
        -c.entropy,
    ),
    "weighted": lambda c: (round(c.weighted_exp, 9), c.max_bucket, -c.entropy),
    "top3": lambda c: (round(c.top3_exp, 9), c.max_bucket, -c.entropy),
    "uniform": lambda c: (round(c.uniform_exp, 9), -c.buckets),
    "p3": lambda c: (
        -(c.singletons + (1 if c.in_candidates else 0)),
        round(c.expected_remaining, 9),
        -c.entropy,
    ),
    "avg": lambda c: (
        round(c.expected_remaining, 9),
        0 if c.in_candidates else 1,
        -c.entropy,
    ),
}


def _rank_key(strategy: LiveStrategy) -> _RankKeyFn:
    return _RANK_KEYS.get(strategy, _RANK_KEYS["avg"])


def _to_suggestions(
    ranked: Sequence[_RankedCandidate], limit: int
) -> list[LiveSuggestion]:
    return [
        LiveSuggestion(
            guess=c.guess,
            entropy=c.entropy,
            expected_remaining=c.expected_remaining,
            buckets=c.buckets,
            max_bucket=c.max_bucket,
            in_candidates=c.in_candidates,
        )
        for c in ranked[:limit]
    ]


def _rows_to_suggestions(
    fast_rows: Sequence[tuple[int, float, float, int, int, int]],
    candidates: Sequence[str],
    allowed_guesses: Sequence[str],
) -> list[LiveSuggestion]:
    return [
        LiveSuggestion(
            guess=allowed_guesses[ri] if ri >= 0 else candidates[-(ri + 1)],
            entropy=ent,
            expected_remaining=er,
            buckets=bk,
            max_bucket=mb,
            in_candidates=bool(ic),
        )
        for ri, ent, er, bk, mb, ic in fast_rows
    ]


def _rank_native_bayes(
    packed_c: bytes,
    packed_a: bytes,
    candidates: Sequence[str],
    allowed_guesses: Sequence[str],
    limit: int,
    bayes_weights: Mapping[AdversaryHypothesis, float] | None,
    remaining_guesses: int,
) -> tuple[
    list[tuple[int, float, float, int, int, int]] | None,
    tuple[Sequence[int], Sequence[float], int] | None,
]:
    bw = bayes_weights or UNIFORM_BAYES_WEIGHTS
    bw5 = (
        float(bw["uniform"]),
        float(bw["linear"]),
        float(bw["weighted"]),
        float(bw["top3"]),
        float(bw["greedy"]),
    )
    packed_anc = fast.wordle_pack_candidates(BAYES_ANCHOR_GUESSES)
    n, n_a, n_anc = len(candidates), len(allowed_guesses), len(BAYES_ANCHOR_GUESSES)
    fast_rows = fast.wordle_rank_strategy_top_k_fast(
        packed_c,
        n,
        packed_a,
        n_a,
        limit,
        "bayes",
        packed_anchors=packed_anc,
        n_anchors=n_anc,
        rem_budget=remaining_guesses,
        bayes_weights_5=bw5,
    )
    if fast_rows is not None:
        return fast_rows, None
    top_res = fast.wordle_rank_strategy_top_k(
        packed_c,
        n,
        packed_a,
        n_a,
        limit,
        "bayes",
        packed_anchors=packed_anc,
        n_anchors=n_anc,
        rem_budget=remaining_guesses,
        bayes_weights_5=bw5,
    )
    return None, top_res


def _rank_via_native_topk(
    candidates: Sequence[str],
    allowed_guesses: Sequence[str],
    limit: int,
    strategy: LiveStrategy,
    bayes_weights: Mapping[AdversaryHypothesis, float] | None,
    remaining_guesses: int,
) -> list[LiveSuggestion] | None:
    if not (fast.is_available() and allowed_guesses):
        return None
    n = len(candidates)
    packed_c = fast.wordle_pack_candidates(candidates)
    packed_a = fast.wordle_pack_candidates(allowed_guesses)
    if strategy == "bayes":
        fast_rows, top_res = _rank_native_bayes(
            packed_c,
            packed_a,
            candidates,
            allowed_guesses,
            limit,
            bayes_weights,
            remaining_guesses,
        )
    else:
        fast_rows = fast.wordle_rank_strategy_top_k_fast(
            packed_c, n, packed_a, len(allowed_guesses), limit, strategy
        )
        top_res = (
            None
            if fast_rows is not None
            else fast.wordle_rank_strategy_top_k(
                packed_c, n, packed_a, len(allowed_guesses), limit, strategy
            )
        )
    if fast_rows is not None:
        return _rows_to_suggestions(fast_rows, candidates, allowed_guesses)
    if top_res is None:
        return None
    out_idx, out_sum, got = top_res
    return [
        LiveSuggestion(
            guess=(
                allowed_guesses[int(out_idx[k])]
                if int(out_idx[k]) >= 0
                else candidates[-(int(out_idx[k]) + 1)]
            ),
            entropy=float(out_sum[k * 5]),
            expected_remaining=float(out_sum[k * 5 + 1]),
            buckets=int(out_sum[k * 5 + 2]),
            max_bucket=int(out_sum[k * 5 + 3]),
            in_candidates=out_sum[k * 5 + 4] > 0.5,
        )
        for k in range(got)
    ]


def _rank_via_native_batch(
    packed: bytes,
    n: int,
    pool: Sequence[str],
    cand_set: frozenset[str],
    limit: int,
    strategy: LiveStrategy,
) -> list[LiveSuggestion] | None:
    packed_pool = fast.wordle_pack_candidates(pool)
    batch = fast.wordle_eval_batch(packed, n, packed_pool, len(pool))
    if batch is None:
        return None
    stats_all, rcs = batch
    if strategy == "avg":
        fast_keys = sorted(
            (
                round(stats_all[i * 13 + 3], 9),
                0 if guess in cand_set else 1,
                -stats_all[i * 13 + 2],
                i,
            )
            for i, guess in enumerate(pool)
            if rcs[i] == 0
        )
        return [
            LiveSuggestion(
                guess=pool[idx],
                entropy=float(stats_all[idx * 13 + 2]),
                expected_remaining=float(stats_all[idx * 13 + 3]),
                buckets=int(stats_all[idx * 13 + 1]),
                max_bucket=int(stats_all[idx * 13 + 0]),
                in_candidates=in_c_flag == 0,
            )
            for _, in_c_flag, _, idx in fast_keys[:limit]
        ]
    ranked = [
        _candidate_from_stats(
            guess, stats_all[i * 13 : i * 13 + 13], in_candidates=guess in cand_set
        )
        for i, guess in enumerate(pool)
        if rcs[i] == 0
    ]
    ranked.sort(key=_rank_key(strategy))
    return _to_suggestions(ranked, limit)


def rank_live_guesses(
    candidates: Sequence[str],
    allowed_guesses: Sequence[str],
    limit: int = 6,
    strategy: LiveStrategy = "avg",
    *,
    bayes_weights: Mapping[AdversaryHypothesis, float] | None = None,
    remaining_guesses: int = 4,
) -> list[LiveSuggestion]:
    n = len(candidates)
    if n == 0:
        return []
    if n == 1:
        return [LiveSuggestion(candidates[0], 0.0, 1.0, 1, 1, True)]
    if n == 2:
        return [
            LiveSuggestion(candidates[i], 1.0, 1.5, 2, 1, True)
            for i in range(min(2, limit))
        ]
    native_top = _rank_via_native_topk(
        candidates, allowed_guesses, limit, strategy, bayes_weights, remaining_guesses
    )
    if native_top is not None:
        return native_top

    cand_set = frozenset(candidates)
    packed = fast.wordle_pack_candidates(candidates) if fast.is_available() else None
    pool = _prefilter_guess_pool(
        candidates, allowed_guesses, strategy, packed_cands=packed
    )
    if packed is not None and strategy != "bayes" and pool:
        batch_res = _rank_via_native_batch(packed, n, pool, cand_set, limit, strategy)
        if batch_res is not None:
            return batch_res

    weights = bayes_weights or UNIFORM_BAYES_WEIGHTS
    inv_n = 1.0 / n
    ranked = [
        ev
        for guess in pool
        if (
            ev := _evaluate_live_guess(
                guess,
                candidates,
                cand_set,
                inv_n,
                strategy,
                remaining_guesses,
                weights,
                packed_cands=packed,
            )
        )
        is not None
    ]
    ranked.sort(key=_rank_key(strategy))
    return _to_suggestions(ranked, limit)
