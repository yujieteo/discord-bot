"""Wordle scoring, Bellman tree tracing, Bayesian adversary tracking, and live solver.

Ported from wordle-solver (src/engine.ts).
"""

import json
import math
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from friendbot import fast
from friendbot.wordle_exact import (
    ExactSolveResult,
    ExactWordleCache,
    default_cache_dir,
)
from friendbot.wordle_exact import is_available as exact_is_available

type CompactTree = str | tuple[str, dict[str, "CompactTree"]]
type TreeGroup = Literal["avg", "adv", "luck", "hard", "adv-hard", "luck-hard"]
type LiveStrategy = Literal[
    "bayes", "avg", "minimax", "greedy", "weighted", "top3", "uniform", "p3"
]
type AdversaryHypothesis = Literal["uniform", "linear", "weighted", "top3", "greedy"]

ALL_GREEN = "22222"
ALL_GREEN_INT = 242
PATTERNS = 243
DEFAULT_DICT = "nyt-3209"
ALL_GUESSES_DICT = "all-14855"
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
DATA_DIR = Path(__file__).resolve().parent.parent / "wordle"

TILE_MAP: dict[str, str] = {
    "0": "0",
    "b": "0",
    "x": "0",
    "w": "0",
    ".": "0",
    "-": "0",
    "_": "0",
    "⬛": "0",
    "⬜": "0",
    "▪": "0",
    "▫": "0",
    "1": "1",
    "y": "1",
    "🟨": "1",
    "🟦": "1",
    "2": "2",
    "g": "2",
    "🟩": "2",
    "🟧": "2",
}
EMOJI_BY_DIGIT: dict[str, str] = {"0": "⬛", "1": "🟨", "2": "🟩"}


@dataclass(frozen=True, slots=True)
class BayesBelief:
    log_l: dict[AdversaryHypothesis, float]
    turns: int = 0
    games: int = 0


@dataclass(frozen=True, slots=True)
class TreeMeta:
    file: str
    dict_id: str
    group: str
    hard: bool
    word: str
    label: str
    words: int
    total: int
    avg: float
    max_depth: int
    counts: tuple[int, ...]
    stoch_exp: float | None = None
    p4: float | None = None
    exact: bool = False


@dataclass(frozen=True, slots=True)
class DictionaryMeta:
    dict_id: str
    label: str
    words: int
    file: str
    note: str


@dataclass(frozen=True, slots=True)
class SubtreeStats:
    words: int
    total: int
    avg: float
    max_depth: int
    worst_count: int
    colorings: int
    worst_patterns: frozenset[str]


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


def create_bayes_belief() -> BayesBelief:
    return BayesBelief(
        log_l={h: 0.0 for h in ADVERSARY_HYPOTHESES},
        turns=0,
        games=0,
    )


def bayes_posterior(belief: BayesBelief) -> dict[AdversaryHypothesis, float]:
    max_ll = max(belief.log_l[h] for h in ADVERSARY_HYPOTHESES)
    exps: dict[AdversaryHypothesis, float] = {}
    z = 0.0
    for h in ADVERSARY_HYPOTHESES:
        e = math.exp(belief.log_l[h] - max_ll)
        exps[h] = e
        z += e
    if z <= 0.0:
        return dict(UNIFORM_BAYES_WEIGHTS)
    return {h: exps[h] / z for h in ADVERSARY_HYPOTHESES}


def parse_pattern(raw: str) -> str | None:
    cleaned = raw.strip().replace("\ufe0f", "")
    digits: list[str] = []
    for ch in cleaned:
        if ch.isspace():
            continue
        mapped = TILE_MAP.get(ch.lower())
        if mapped is None:
            return None
        digits.append(mapped)
    if len(digits) != 5:
        return None
    return "".join(digits)


def format_pattern_emoji(pat: str) -> str:
    return "".join(EMOJI_BY_DIGIT.get(ch, "⬛") for ch in pat)


def compute_score_int(answer: str, guess: str) -> int:
    r0 = r1 = r2 = r3 = r4 = 0
    rem = [0] * 26
    g0, g1, g2, g3, g4 = guess
    a0, a1, a2, a3, a4 = answer
    if g0 == a0:
        r0 = 2
    else:
        idx = ord(a0) - 97
        if 0 <= idx < 26:
            rem[idx] += 1
    if g1 == a1:
        r1 = 2
    else:
        idx = ord(a1) - 97
        if 0 <= idx < 26:
            rem[idx] += 1
    if g2 == a2:
        r2 = 2
    else:
        idx = ord(a2) - 97
        if 0 <= idx < 26:
            rem[idx] += 1
    if g3 == a3:
        r3 = 2
    else:
        idx = ord(a3) - 97
        if 0 <= idx < 26:
            rem[idx] += 1
    if g4 == a4:
        r4 = 2
    else:
        idx = ord(a4) - 97
        if 0 <= idx < 26:
            rem[idx] += 1
    if r0 == 0:
        idx = ord(g0) - 97
        if 0 <= idx < 26 and rem[idx] > 0:
            r0 = 1
            rem[idx] -= 1
    if r1 == 0:
        idx = ord(g1) - 97
        if 0 <= idx < 26 and rem[idx] > 0:
            r1 = 1
            rem[idx] -= 1
    if r2 == 0:
        idx = ord(g2) - 97
        if 0 <= idx < 26 and rem[idx] > 0:
            r2 = 1
            rem[idx] -= 1
    if r3 == 0:
        idx = ord(g3) - 97
        if 0 <= idx < 26 and rem[idx] > 0:
            r3 = 1
            rem[idx] -= 1
    if r4 == 0:
        idx = ord(g4) - 97
        if 0 <= idx < 26 and rem[idx] > 0:
            r4 = 1
            rem[idx] -= 1
    return r0 + 3 * r1 + 9 * r2 + 27 * r3 + 81 * r4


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


def hard_compatible(candidate: str, prev_guess: str, pattern: str) -> bool:
    needed = [0] * 26
    for i in range(5):
        t = pattern[i]
        ch = ord(prev_guess[i]) - 97
        if t == "2":
            if candidate[i] != prev_guess[i]:
                return False
            if 0 <= ch < 26:
                needed[ch] += 1
        elif t == "1" and 0 <= ch < 26:
            needed[ch] += 1
    have = [0] * 26
    for i in range(5):
        ch = ord(candidate[i]) - 97
        if 0 <= ch < 26:
            have[ch] += 1
    for i in range(5):
        ch = ord(prev_guess[i]) - 97
        if 0 <= ch < 26 and have[ch] < needed[ch]:
            return False
    return True


def filter_candidates(words: Sequence[str], guess: str, pattern: str) -> list[str]:
    target = int_from_pattern(pattern)
    if len(words) >= 32 and len(guess) == 5 and fast.is_available():
        packed = fast.wordle_pack_candidates(words)
        idxs = fast.wordle_filter_indices(packed, len(words), guess, target)
        if idxs is not None:
            return [words[i] for i in idxs]
    return [w for w in words if compute_score_int(w, guess) == target]


def filter_hard_allowed(
    words: Sequence[str], history: Sequence[tuple[str, str]]
) -> list[str]:
    if not history:
        return list(words)
    out: list[str] = []
    for w in words:
        if all(hard_compatible(w, g, p) for g, p in history):
            out.append(w)
    return out


def partition_words(words: Sequence[str], guess: str) -> dict[str, list[str]]:
    buckets: dict[str, list[str]] = {}
    for w in words:
        pat = compute_score(w, guess)
        buckets.setdefault(pat, []).append(w)
    return buckets


def update_bayes_belief(
    belief: BayesBelief,
    candidates: Sequence[str],
    guess: str,
    observed_pattern: str,
) -> BayesBelief:
    if len(candidates) <= 1 or observed_pattern == ALL_GREEN:
        return belief
    obs_int = int_from_pattern(observed_pattern)
    counts = [0] * PATTERNS
    non_win_count = 0
    sum_linear = 0
    max_b = 0
    for cand in candidates:
        p = compute_score_int(cand, guess)
        if p == ALL_GREEN_INT:
            continue
        c = counts[p] + 1
        counts[p] = c
        if c == 1:
            non_win_count += 1
        sum_linear += 1
        if c > max_b:
            max_b = c
    obs_count = counts[obs_int]
    if non_win_count <= 1 or obs_count == 0:
        return belief
    sum_sq = 0
    max_ties = 0
    sizes: list[int] = []
    for c in counts:
        if c == 0:
            continue
        sum_sq += c * c
        if c == max_b:
            max_ties += 1
        sizes.append(c)
    sizes.sort(reverse=True)
    top_k = min(3, len(sizes))
    third_threshold = sizes[top_k - 1] if top_k > 0 else 1
    top_count = sum(1 for s in sizes if s >= third_threshold)

    eps = 1e-6
    p_uniform = 1.0 / non_win_count
    p_linear = obs_count / sum_linear
    p_weighted = (obs_count * obs_count) / sum_sq
    p_top3 = (1.0 / top_count) if obs_count >= third_threshold else eps
    p_greedy = (1.0 / max_ties) if obs_count == max_b else eps

    return BayesBelief(
        log_l={
            "uniform": belief.log_l["uniform"] + math.log(max(eps, p_uniform)),
            "linear": belief.log_l["linear"] + math.log(max(eps, p_linear)),
            "weighted": belief.log_l["weighted"] + math.log(max(eps, p_weighted)),
            "top3": belief.log_l["top3"] + math.log(max(eps, p_top3)),
            "greedy": belief.log_l["greedy"] + math.log(max(eps, p_greedy)),
        },
        turns=belief.turns + 1,
        games=belief.games,
    )


def _decode_tree(raw: Any) -> CompactTree:
    if isinstance(raw, str):
        return raw
    guess = str(raw[0])
    children: dict[str, CompactTree] = {
        str(k): _decode_tree(v) for k, v in raw[1].items()
    }
    return (guess, children)


def tree_guess(node: CompactTree) -> str:
    return node if isinstance(node, str) else node[0]


def tree_step(node: CompactTree, pattern: str) -> CompactTree | None:
    if isinstance(node, str):
        return None
    return node[1].get(pattern)


def _trace_answer(root: CompactTree, answer: str) -> tuple[int, str]:
    cur: CompactTree = root
    depth = 0
    first_pat = ""
    while True:
        depth += 1
        guess = cur if isinstance(cur, str) else cur[0]
        pat = compute_score(answer, guess)
        if depth == 1:
            first_pat = pat
        if pat == ALL_GREEN or isinstance(cur, str):
            break
        nxt = cur[1].get(pat)
        if nxt is None:
            break
        cur = nxt
    return depth, first_pat


def compute_subtree_stats(node: CompactTree, candidates: Sequence[str]) -> SubtreeStats:
    if isinstance(node, str):
        return SubtreeStats(
            words=1,
            total=1,
            avg=1.0,
            max_depth=1,
            worst_count=1,
            colorings=1,
            worst_patterns=frozenset({ALL_GREEN}),
        )
    total = 0
    max_depth = 0
    worst_count = 0
    first_patterns: set[str] = set()
    pat_max_depth: dict[str, int] = {}
    for cand in candidates:
        depth, first_pat = _trace_answer(node, cand)
        first_patterns.add(first_pat)
        total += depth
        prev = pat_max_depth.get(first_pat, 0)
        if depth > prev:
            pat_max_depth[first_pat] = depth
        if depth > max_depth:
            max_depth = depth
            worst_count = 1
        elif depth == max_depth:
            worst_count += 1
    worst_patterns = frozenset(p for p, d in pat_max_depth.items() if d == max_depth)
    words = len(candidates)
    return SubtreeStats(
        words=words,
        total=total,
        avg=(total / words) if words > 0 else 0.0,
        max_depth=max_depth,
        worst_count=worst_count,
        colorings=len(first_patterns),
        worst_patterns=worst_patterns,
    )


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
    scored.sort(key=lambda item: item[0], reverse=True)
    cap = 260 if len(candidates) > 500 else 500
    if strategy == "uniform":
        top_high = [w for _, w in scored[:120]]
        top_rare = [w for _, w in scored[-220:]]
        return list(dict.fromkeys([*top_rare, *top_high]))
    if strategy == "bayes":
        allow_set = set(allowed_guesses)
        anchors = [w for w in BAYES_ANCHOR_GUESSES if w in allow_set]
        top_high = [w for _, w in scored[:200]]
        top_rare = [w for _, w in scored[-100:]]
        return list(dict.fromkeys([*anchors, *top_high, *top_rare]))
    cand_top = list(candidates[:120]) if len(candidates) <= 120 else []
    top = [w for _, w in scored[:cap]]
    return list(dict.fromkeys([*cand_top, *top]))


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
    u_win = 0.0
    l_win = 0.0
    l_den = 0.0
    w_win = 0.0
    g_win = 0.0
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
    n = len(candidates)
    native_eval = (
        fast.wordle_eval_stats(packed_cands, n, guess)
        if packed_cands is not None
        else None
    )
    if native_eval is not None:
        rc, counts, st = native_eval
        if rc == 1:
            return None
        max_bucket = int(st[0])
        bucket_count = int(st[1])
        entropy = float(st[2])
        exp_rem = float(st[3])
        max_bucket_ties = int(st[4])
        w_denom = float(st[5])
        w_numer = float(st[6])
        unif_sum = float(st[7])
        non_win_count = int(st[8])
        singletons = int(st[9])
        t1, t2, t3 = int(st[10]), int(st[11]), int(st[12])
    else:
        counts_list = [0] * PATTERNS
        max_bucket = 0
        bucket_count = 0
        for cand in candidates:
            p = compute_score_int(cand, guess)
            nxt = counts_list[p] + 1
            counts_list[p] = nxt
            if nxt == 1:
                bucket_count += 1
            if p != ALL_GREEN_INT and nxt > max_bucket:
                max_bucket = nxt
        if max_bucket == n:
            return None
        counts = counts_list
        entropy = 0.0
        exp_rem = 1.0
        max_bucket_ties = 0
        w_denom = 0.0
        w_numer = 0.0
        unif_sum = 0.0
        non_win_count = 0
        singletons = 0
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
            unif_sum += (
                1.0 if c == 1 else (2.0 if c == 2 else 2.15 + 0.06 * math.log2(c))
            )
            non_win_count += 1
            if c == 1:
                singletons += 1
            if c == max_bucket:
                max_bucket_ties += 1
            if c >= t1:
                t3, t2, t1 = t2, t1, c
            elif c >= t2:
                t3, t2 = t2, c
            elif c > t3:
                t3 = c
    weighted_exp = 1.0 + (w_numer / w_denom if w_denom > 0 else 0.0)
    uniform_exp = 1.0 + (unif_sum / non_win_count if non_win_count > 0 else 0.0)
    top_k = min(3, non_win_count)
    top_sum = (
        (_estimate_remaining(t1) if t1 > 0 else 0.0)
        + (_estimate_remaining(t2) if t2 > 0 else 0.0)
        + (_estimate_remaining(t3) if t3 > 0 else 0.0)
    )
    top3_exp = 1.0 + (top_sum / top_k if top_k > 0 else 0.0)
    bayes_p4 = (
        _compute_bayes_win_prob(
            counts,
            non_win_count,
            max_bucket,
            max_bucket_ties,
            w_denom,
            (t1, t2, t3),
            top_k,
            rem_budget,
            bayes_w,
        )
        if strategy == "bayes"
        else 0.0
    )
    return _RankedCandidate(
        guess=guess,
        entropy=entropy,
        expected_remaining=exp_rem,
        buckets=bucket_count,
        max_bucket=max_bucket,
        in_candidates=guess in cand_set,
        max_bucket_ties=max_bucket_ties,
        weighted_exp=weighted_exp,
        top3_exp=top3_exp,
        uniform_exp=uniform_exp,
        singletons=singletons,
        bayes_p4=bayes_p4,
    )


def _rank_key(strategy: LiveStrategy):
    if strategy == "bayes":
        return lambda c: (-round(c.bayes_p4, 9), c.max_bucket, -c.entropy)
    if strategy in {"minimax", "greedy"}:
        return lambda c: (
            c.max_bucket,
            c.max_bucket_ties,
            round(c.expected_remaining, 9),
            0 if c.in_candidates else 1,
            -c.entropy,
        )
    if strategy == "weighted":
        return lambda c: (round(c.weighted_exp, 9), c.max_bucket, -c.entropy)
    if strategy == "top3":
        return lambda c: (round(c.top3_exp, 9), c.max_bucket, -c.entropy)
    if strategy == "uniform":
        return lambda c: (round(c.uniform_exp, 9), -c.buckets)
    if strategy == "p3":
        return lambda c: (
            -(c.singletons + (1 if c.in_candidates else 0)),
            round(c.expected_remaining, 9),
            -c.entropy,
        )
    return lambda c: (
        round(c.expected_remaining, 9),
        0 if c.in_candidates else 1,
        -c.entropy,
    )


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
        return [
            LiveSuggestion(
                guess=candidates[0],
                entropy=0.0,
                expected_remaining=1.0,
                buckets=1,
                max_bucket=1,
                in_candidates=True,
            )
        ]
    if n == 2:
        return [
            LiveSuggestion(
                guess=candidates[i],
                entropy=1.0,
                expected_remaining=1.5,
                buckets=2,
                max_bucket=1,
                in_candidates=True,
            )
            for i in range(min(2, limit))
        ]
    if (
        strategy
        in {"avg", "minimax", "greedy", "weighted", "top3", "p3", "uniform", "bayes"}
        and fast.is_available()
        and allowed_guesses
    ):
        packed_c = fast.wordle_pack_candidates(candidates)
        packed_a = fast.wordle_pack_candidates(allowed_guesses)
        if strategy == "bayes":
            bw = bayes_weights or UNIFORM_BAYES_WEIGHTS
            bw5 = (
                float(bw["uniform"]),
                float(bw["linear"]),
                float(bw["weighted"]),
                float(bw["top3"]),
                float(bw["greedy"]),
            )
            packed_anc = fast.wordle_pack_candidates(BAYES_ANCHOR_GUESSES)
            fast_rows = fast.wordle_rank_strategy_top_k_fast(
                packed_c,
                n,
                packed_a,
                len(allowed_guesses),
                limit,
                strategy,
                packed_anchors=packed_anc,
                n_anchors=len(BAYES_ANCHOR_GUESSES),
                rem_budget=remaining_guesses,
                bayes_weights_5=bw5,
            )
            if fast_rows is not None:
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
            top_res = fast.wordle_rank_strategy_top_k(
                packed_c,
                n,
                packed_a,
                len(allowed_guesses),
                limit,
                strategy,
                packed_anchors=packed_anc,
                n_anchors=len(BAYES_ANCHOR_GUESSES),
                rem_budget=remaining_guesses,
                bayes_weights_5=bw5,
            )
        else:
            fast_rows = fast.wordle_rank_strategy_top_k_fast(
                packed_c, n, packed_a, len(allowed_guesses), limit, strategy
            )
            if fast_rows is not None:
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
            top_res = fast.wordle_rank_strategy_top_k(
                packed_c, n, packed_a, len(allowed_guesses), limit, strategy
            )
        if top_res is not None:
            out_idx, out_sum, got = top_res
            fast_sugg: list[LiveSuggestion] = []
            for k in range(got):
                raw_i = int(out_idx[k])
                word = (
                    allowed_guesses[raw_i] if raw_i >= 0 else candidates[-(raw_i + 1)]
                )
                off = k * 5
                fast_sugg.append(
                    LiveSuggestion(
                        guess=word,
                        entropy=float(out_sum[off + 0]),
                        expected_remaining=float(out_sum[off + 1]),
                        buckets=int(out_sum[off + 2]),
                        max_bucket=int(out_sum[off + 3]),
                        in_candidates=out_sum[off + 4] > 0.5,
                    )
                )
            return fast_sugg

    cand_set = frozenset(candidates)
    inv_n = 1.0 / n
    packed = fast.wordle_pack_candidates(candidates) if fast.is_available() else None
    pool = _prefilter_guess_pool(
        candidates, allowed_guesses, strategy, packed_cands=packed
    )
    weights = bayes_weights or UNIFORM_BAYES_WEIGHTS
    ranked: list[_RankedCandidate] = []
    if packed is not None and strategy != "bayes" and pool:
        packed_pool = fast.wordle_pack_candidates(pool)
        batch = fast.wordle_eval_batch(packed, n, packed_pool, len(pool))
        if batch is not None:
            stats_all, rcs = batch
            if strategy == "avg":
                fast_keys: list[tuple[float, int, float, int]] = []
                for i, guess in enumerate(pool):
                    if rcs[i] != 0:
                        continue
                    off = i * 13
                    fast_keys.append(
                        (
                            round(stats_all[off + 3], 9),
                            0 if guess in cand_set else 1,
                            -stats_all[off + 2],
                            i,
                        )
                    )
                fast_keys.sort()
                out_sugg: list[LiveSuggestion] = []
                for _, in_c_flag, _, idx in fast_keys[:limit]:
                    off = idx * 13
                    out_sugg.append(
                        LiveSuggestion(
                            guess=pool[idx],
                            entropy=float(stats_all[off + 2]),
                            expected_remaining=float(stats_all[off + 3]),
                            buckets=int(stats_all[off + 1]),
                            max_bucket=int(stats_all[off + 0]),
                            in_candidates=in_c_flag == 0,
                        )
                    )
                return out_sugg
            for i, guess in enumerate(pool):
                if rcs[i] != 0:
                    continue
                off = i * 13
                max_bucket = int(stats_all[off + 0])
                bucket_count = int(stats_all[off + 1])
                entropy = float(stats_all[off + 2])
                exp_rem = float(stats_all[off + 3])
                max_bucket_ties = int(stats_all[off + 4])
                w_denom = float(stats_all[off + 5])
                w_numer = float(stats_all[off + 6])
                unif_sum = float(stats_all[off + 7])
                non_win_count = int(stats_all[off + 8])
                singletons = int(stats_all[off + 9])
                t1 = int(stats_all[off + 10])
                t2 = int(stats_all[off + 11])
                t3 = int(stats_all[off + 12])
                weighted_exp = 1.0 + (w_numer / w_denom if w_denom > 0 else 0.0)
                uniform_exp = 1.0 + (
                    unif_sum / non_win_count if non_win_count > 0 else 0.0
                )
                top_k = min(3, non_win_count)
                top_sum = (
                    (_estimate_remaining(t1) if t1 > 0 else 0.0)
                    + (_estimate_remaining(t2) if t2 > 0 else 0.0)
                    + (_estimate_remaining(t3) if t3 > 0 else 0.0)
                )
                top3_exp = 1.0 + (top_sum / top_k if top_k > 0 else 0.0)
                ranked.append(
                    _RankedCandidate(
                        guess=guess,
                        entropy=entropy,
                        expected_remaining=exp_rem,
                        buckets=bucket_count,
                        max_bucket=max_bucket,
                        max_bucket_ties=max_bucket_ties,
                        in_candidates=guess in cand_set,
                        weighted_exp=weighted_exp,
                        uniform_exp=uniform_exp,
                        top3_exp=top3_exp,
                        singletons=singletons,
                        bayes_p4=0.0,
                    )
                )
            ranked.sort(key=_rank_key(strategy))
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
    for guess in pool:
        ev = _evaluate_live_guess(
            guess,
            candidates,
            cand_set,
            inv_n,
            strategy,
            remaining_guesses,
            weights,
            packed_cands=packed,
        )
        if ev is not None:
            ranked.append(ev)
    ranked.sort(key=_rank_key(strategy))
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


class WordleBank:
    """Loads packaged NYT dictionaries, verified trees, and exact minisum cache."""

    def __init__(
        self,
        data_dir: Path = DATA_DIR,
        *,
        exact_cache_dir: Path | None = None,
    ) -> None:
        self.data_dir = data_dir
        manifest_raw: dict[str, Any] = json.loads(
            (data_dir / "manifest.json").read_text(encoding="utf-8")
        )
        self.as_of: str = str(manifest_raw.get("asOf", ""))
        self.updated_at: str = str(manifest_raw.get("updatedAt", ""))
        self.dictionaries: dict[str, DictionaryMeta] = {}
        for item in manifest_raw.get("dictionaries", ()):
            meta = DictionaryMeta(
                dict_id=str(item["id"]),
                label=str(item["label"]),
                words=int(item["words"]),
                file=str(item["file"]),
                note=str(item.get("note", "")),
            )
            self.dictionaries[meta.dict_id] = meta
        self.trees: tuple[TreeMeta, ...] = tuple(
            TreeMeta(
                file=str(t["file"]),
                dict_id=str(t["dict"]),
                group=str(t["group"]),
                hard=bool(t["hard"]),
                word=str(t["word"]),
                label=str(t.get("label", "")),
                words=int(t["words"]),
                total=int(t["total"]),
                avg=float(t["avg"]),
                max_depth=int(t["maxDepth"]),
                counts=tuple(int(c) for c in t.get("counts", ())),
                stoch_exp=(
                    float(t["stochExp"]) if t.get("stochExp") is not None else None
                ),
                p4=float(t["p4"]) if t.get("p4") is not None else None,
                exact=bool(t.get("exact", False)),
            )
            for t in manifest_raw.get("trees", ())
        )
        self._words_cache: dict[str, tuple[str, ...]] = {}
        self._tree_cache: dict[str, CompactTree] = {}
        self._valid_guess_set: frozenset[str] | None = None
        self.exact_cache = ExactWordleCache(
            exact_cache_dir
            if exact_cache_dir is not None
            else default_cache_dir(data_dir)
        )

    def supports_exact(self, dict_id: str) -> bool:
        return (
            dict_id in self.dictionaries
            and dict_id != ALL_GUESSES_DICT
            and exact_is_available()
        )

    def solve_exact_starter(
        self,
        dict_id: str,
        starter: str,
        *,
        hard: bool = False,
        max_depth: int = 6,
    ) -> ExactSolveResult | None:
        if not self.supports_exact(dict_id):
            return None
        guesses_meta = self.dictionaries.get(ALL_GUESSES_DICT)
        answers_meta = self.dictionaries.get(dict_id)
        if guesses_meta is None or answers_meta is None:
            return None
        return self.exact_cache.solve_starter(
            dict_id,
            self.data_dir / guesses_meta.file,
            self.data_dir / answers_meta.file,
            starter,
            hard=hard,
            max_depth=max_depth,
        )

    def solve_exact_subset(
        self,
        dict_id: str,
        candidates: Sequence[str],
        history: Sequence[tuple[str, str]] = (),
        *,
        hard: bool = False,
        max_depth: int = 6,
    ) -> ExactSolveResult | None:
        if not self.supports_exact(dict_id):
            return None
        guesses_meta = self.dictionaries.get(ALL_GUESSES_DICT)
        answers_meta = self.dictionaries.get(dict_id)
        if guesses_meta is None or answers_meta is None:
            return None
        return self.exact_cache.solve_subset(
            dict_id,
            self.data_dir / guesses_meta.file,
            self.data_dir / answers_meta.file,
            candidates,
            history,
            hard=hard,
            max_depth=max_depth,
        )

    def words_for(self, dict_id: str) -> tuple[str, ...]:
        cached = self._words_cache.get(dict_id)
        if cached is not None:
            return cached
        meta = self.dictionaries.get(dict_id) or self.dictionaries[DEFAULT_DICT]
        lines = (self.data_dir / meta.file).read_text(encoding="utf-8").splitlines()
        words = tuple(w.strip().lower() for w in lines if len(w.strip()) == 5)
        self._words_cache[dict_id] = words
        return words

    def valid_guesses(self) -> tuple[str, ...]:
        return self.words_for(ALL_GUESSES_DICT)

    def is_valid_guess(self, word: str) -> bool:
        if self._valid_guess_set is None:
            self._valid_guess_set = frozenset(self.valid_guesses())
        return word.lower() in self._valid_guess_set

    def load_tree(self, filename: str) -> CompactTree:
        cached = self._tree_cache.get(filename)
        if cached is not None:
            return cached
        zip_path = self.data_dir / "trees.zip"
        with zipfile.ZipFile(zip_path, "r") as zf:
            raw: dict[str, Any] = json.loads(zf.read(filename).decode("utf-8"))
        tree = _decode_tree(raw["tree"])
        self._tree_cache[filename] = tree
        return tree

    def trees_matching(
        self,
        dict_id: str,
        strategy: LiveStrategy,
        *,
        hard: bool = False,
    ) -> list[TreeMeta]:
        if strategy == "avg":
            group = "hard" if hard else "avg"
            return [t for t in self.trees if t.dict_id == dict_id and t.group == group]
        if strategy == "minimax":
            group = "adv-hard" if hard else "adv"
            return [t for t in self.trees if t.dict_id == dict_id and t.group == group]
        if strategy in {"greedy", "weighted", "top3", "uniform", "p3"}:
            group = "luck-hard" if hard else "luck"
            prefix = f"{dict_id}.{group}.{strategy}."
            return [t for t in self.trees if t.file.startswith(prefix)]
        return []

    def pick_tree(
        self,
        dict_id: str,
        strategy: LiveStrategy,
        *,
        hard: bool = False,
        starter: str = "",
    ) -> TreeMeta | None:
        matches = self.trees_matching(dict_id, strategy, hard=hard)
        if starter:
            wanted = starter.lower()
            for t in matches:
                if t.word == wanted:
                    return t
            # Also check any tree in this dict/hard matching the starter if strategy=avg
            if strategy == "avg":
                for t in self.trees:
                    if t.dict_id == dict_id and t.hard == hard and t.word == wanted:
                        return t
            return None
        return matches[0] if matches else None


@lru_cache(maxsize=1)
def default_bank() -> WordleBank:
    return WordleBank()
