"""Scoring primitives, Hard Mode detection, and optimal-path replay for analysis."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from friendbot import fast
from friendbot.capywordle_engine import (
    GuessTurn,
    explain_hard_mode_violation,
)
from friendbot.wordle_engine import (
    ALL_GREEN,
    DEFAULT_DICT,
    CompactTree,
    LiveSuggestion,
    WordleBank,
    compute_score,
    filter_candidates,
    filter_hard_allowed,
    hard_compatible,
    partition_words,
    rank_live_guesses,
    tree_guess,
    tree_step,
)

type MoveGrade = Literal[
    "brilliant", "great", "good", "inaccuracy", "mistake", "blunder", "forced"
]

_TURN1_CACHE: dict[tuple[str, str, bool, bool], LiveSuggestion] = {}
_ADV_PATH_CACHE: dict[tuple[str, str, bool, bool, int], OptimalPath] = {}
_OPENER_WORST_CACHE: dict[tuple[str, str, str, bool], tuple[int, tuple[str, ...]]] = {}

_ADV_HUMAN_MINIMAX_OPENERS_NORMAL: tuple[str, ...] = (
    "slate",
    "stare",
    "clamp",
    "rated",
)
_ADV_HUMAN_MINIMAX_OPENERS_HARD: tuple[str, ...] = ("clamp", "cramp", "tramp", "rated")

_SKILL_GRADE_THRESHOLDS: tuple[tuple[int, MoveGrade], ...] = (
    (95, "brilliant"),
    (85, "great"),
    (70, "good"),
    (50, "inaccuracy"),
    (25, "mistake"),
)


@dataclass(frozen=True, slots=True)
class MoveOption:
    word: str
    skill: int
    entropy: float
    expected_remaining: float
    max_bucket: int
    buckets: int
    in_candidates: bool


@dataclass(frozen=True, slots=True)
class HardModeDetection:
    hard: bool
    source: Literal["explicit", "auto"]
    reason: str
    violations: tuple[tuple[int, str, str], ...]


@dataclass(frozen=True, slots=True)
class TurnAnalysis:
    turn_index: int
    guess: str
    pattern: str
    candidates_before: int
    candidates_after: int
    skill: int
    luck: int
    grade: MoveGrade
    player_option: MoveOption
    human_best: MoveOption
    machine_best: MoveOption
    hard_violation: str | None
    matched_adversary_dodge: bool
    note: str


@dataclass(frozen=True, slots=True)
class OptimalPath:
    guesses: tuple[str, ...]
    solved: bool


@dataclass(frozen=True, slots=True)
class GameAnalysis:
    answer: str
    guesses: tuple[str, ...]
    won: bool
    adversarial: bool
    dict_id: str
    hard_info: HardModeDetection
    turns: tuple[TurnAnalysis, ...]
    overall_skill: int
    overall_luck: int
    human_skill_avg: int
    machine_skill_avg: int
    human_path: OptimalPath
    machine_path: OptimalPath
    blunders: int
    brilliant_moves: int
    adversarial_dodge_rate: float


def _bucket_expected_cost(pat: str, size: int) -> float:
    if pat == ALL_GREEN:
        return 1.0
    if size == 1:
        return 2.0
    if size == 2:
        return 2.5
    return 2.0 + 0.36 * math.log2(size)


def _evaluate_single_guess(
    candidates: Sequence[str], guess: str
) -> tuple[float, float, int, int, bool]:
    """Return ``(entropy, expected_remaining, max_bucket, buckets, in_cands)``."""
    n = len(candidates)
    if n <= 0:
        return 0.0, 0.0, 0, 0, False
    in_cands = guess in candidates
    if n == 1:
        return 0.0, 1.0 if in_cands else 2.0, 1, 1, in_cands

    if n >= 32 and len(guess) == 5 and fast.is_available():
        packed = fast.wordle_pack_candidates(candidates)
        ev = fast.wordle_eval_stats(packed, n, guess)
        if ev is not None:
            rc, _counts, stats = ev
            if rc == 0:
                return (
                    float(stats[2]),
                    float(stats[3]),
                    int(stats[0]),
                    int(stats[1]),
                    in_cands,
                )
            return 0.0, 2.0 + 0.36 * math.log2(n), n, 1, in_cands

    buckets_map = partition_words(candidates, guess)
    inv_n = 1.0 / n
    entropy = exp_rem = 0.0
    max_b = 0
    for pat, grp in buckets_map.items():
        c = len(grp)
        if c > max_b:
            max_b = c
        p = c * inv_n
        entropy -= p * math.log2(p)
        exp_rem += p * _bucket_expected_cost(pat, c)
    return entropy, exp_rem, max_b, len(buckets_map), in_cands


def _compute_turn_luck(
    candidates: Sequence[str], guess: str, observed_pattern: str
) -> int:
    """Return exact 0-99 luck percentile for the observed bucket size."""
    n = len(candidates)
    if n <= 1:
        return 50
    if observed_pattern == ALL_GREEN:
        return 99
    buckets_map = partition_words(candidates, guess)
    obs_size = len(buckets_map.get(observed_pattern, ()))
    if obs_size <= 0:
        return 0
    worse_answers = tied_answers = 0
    for pat, grp in buckets_map.items():
        if pat == ALL_GREEN:
            continue
        sz = len(grp)
        if sz > obs_size:
            worse_answers += sz
        elif sz == obs_size:
            tied_answers += sz
    pct = (worse_answers + 0.5 * tied_answers) / n
    return max(0, min(99, round(99.0 * pct)))


def score_move(
    *,
    candidates_before: int,
    entropy: float,
    expected_remaining: float,
    max_bucket: int,
    in_candidates: bool,
    opt_entropy: float,
    opt_exp_rem: float,
    opt_max_bucket: int,
    adversarial: bool,
) -> int:
    """Score any candidate move on a 0-99 Skill scale against machine-optimal."""
    if candidates_before <= 1:
        return 99 if in_candidates else 0
    if candidates_before == 2:
        return 99 if in_candidates else 25

    h_ratio = min(1.0, entropy / max(1e-6, opt_entropy)) if opt_entropy > 1e-6 else 1.0

    if adversarial:
        if max_bucket <= opt_max_bucket and entropy >= opt_entropy - 1e-5:
            return 99
        log_n = math.log2(candidates_before)
        log_opt = math.log2(max(1, opt_max_bucket))
        log_ply = math.log2(max(1, max_bucket))
        denom = max(1e-6, log_n - log_opt)
        worst_cut = max(0.0, min(1.0, (log_n - log_ply) / denom))
        raw = 0.75 * worst_cut + 0.25 * h_ratio
        return max(0, min(99, round(99.0 * raw)))

    if expected_remaining <= opt_exp_rem + 1e-6 and entropy >= opt_entropy - 1e-5:
        return 99
    gap = max(0.0, expected_remaining - opt_exp_rem)
    exp_part = max(0.0, 1.0 - min(1.0, gap / 0.85))
    raw = 0.65 * exp_part + 0.35 * h_ratio
    return max(0, min(99, round(99.0 * raw)))


def classify_move(
    skill: int, *, candidates_before: int, in_candidates: bool
) -> MoveGrade:
    if candidates_before <= 1 and in_candidates:
        return "forced"
    for threshold, grade in _SKILL_GRADE_THRESHOLDS:
        if skill >= threshold:
            return grade
    return "blunder"


def detect_hard_mode(
    guesses: Sequence[str],
    answer: str,
    *,
    hard_override: bool | None = None,
) -> HardModeDetection:
    """Auto-detect NYT Hard Mode from ``guesses`` unless explicitly overridden."""
    turns_so_far: list[GuessTurn] = []
    violations: list[tuple[int, str, str]] = []
    had_constraints = False

    for idx, word in enumerate(guesses, start=1):
        if turns_so_far:
            v_msg = explain_hard_mode_violation(word, turns_so_far)
            if v_msg is not None:
                violations.append((idx, word, v_msg))
        pat = compute_score(answer, word)
        if idx < len(guesses) and ("1" in pat or "2" in pat):
            had_constraints = True
        turns_so_far.append(GuessTurn(word=word, pattern=pat, remaining_after=0))

    if hard_override is not None:
        if hard_override and violations:
            reason = (
                f"Hard Mode (forced; {len(violations)} violation"
                f"{'s' if len(violations) != 1 else ''} flagged)"
            )
        elif hard_override:
            reason = "Hard Mode (explicit flag)"
        else:
            reason = "Normal Mode (explicit flag)"
        return HardModeDetection(
            hard=hard_override,
            source="explicit",
            reason=reason,
            violations=tuple(violations),
        )

    if violations:
        first_t, first_w, _ = violations[0]
        return HardModeDetection(
            hard=False,
            source="auto",
            reason=(
                f"Auto-detected Normal Mode "
                f"(turn {first_t} `{first_w.upper()}` broke Hard Mode clues)"
            ),
            violations=tuple(violations),
        )
    if len(guesses) >= 2 and had_constraints:
        return HardModeDetection(
            hard=True,
            source="auto",
            reason="Auto-detected Hard Mode (every turn obeyed all clues)",
            violations=(),
        )
    return HardModeDetection(
        hard=False,
        source="auto",
        reason="Auto-detected Normal Mode (no prior coloured clues constrained turns)",
        violations=(),
    )


def _move_rank_key(
    sugg: LiveSuggestion,
    *,
    candidates_before: int,
    adversarial: bool,
) -> tuple[float, ...]:
    """Strict total-order comparison key aligned with ``score_move``."""
    in_pen = 0.0 if sugg.in_candidates else 1.0
    ent = round(sugg.entropy, 9)
    exp = round(sugg.expected_remaining, 9)
    if candidates_before <= 2:
        return (in_pen, float(sugg.max_bucket), exp, -ent)
    if adversarial:
        return (float(sugg.max_bucket), -ent, exp, in_pen)
    return (exp, -ent, float(sugg.max_bucket), in_pen)


def _best_from_pool(
    bank: WordleBank,
    candidates: Sequence[str],
    allowed: Sequence[str],
    *,
    turn_idx: int,
    dict_id: str,
    adversarial: bool,
    hard: bool,
    human_only: bool,
    remaining_guesses: int,
) -> LiveSuggestion:
    del hard
    n = len(candidates)
    if n == 1:
        return LiveSuggestion(candidates[0], 0.0, 1.0, 1, 1, True)
    if n == 2:
        first = candidates[0]
        ent, exp_r, max_b, bkts, in_c = _evaluate_single_guess(candidates, first)
        return LiveSuggestion(first, ent, exp_r, bkts, max_b, in_c)

    strat_live = "minimax" if adversarial else "avg"
    is_t1 = turn_idx == 1 and n == len(bank.words_for(dict_id))
    cache_key = (str(bank.data_dir), dict_id, adversarial, human_only)
    if is_t1 and cache_key in _TURN1_CACHE:
        return _TURN1_CACHE[cache_key]

    ranked = rank_live_guesses(
        candidates,
        allowed,
        limit=1,
        strategy=strat_live,
        remaining_guesses=remaining_guesses,
    )
    if not ranked:
        ranked = rank_live_guesses(
            candidates,
            candidates,
            limit=1,
            strategy=strat_live,
            remaining_guesses=remaining_guesses,
        )
    if ranked:
        if is_t1:
            _TURN1_CACHE[cache_key] = ranked[0]
        return ranked[0]
    fallback = candidates[0]
    ent, exp_r, max_b, bkts, in_c = _evaluate_single_guess(candidates, fallback)
    return LiveSuggestion(fallback, ent, exp_r, bkts, max_b, in_c)


def _win_turn_note(cands_before: int) -> str:
    if cands_before == 1:
        return "clean forced finish!"
    if cands_before == 2:
        return "50/50 guess landed!"
    return f"sniped the answer out of {cands_before:,} words!"


def _grade_turn_note(
    *,
    guess: str,
    cands_before: int,
    cands_after: int,
    grade: MoveGrade,
    player_option: MoveOption,
    human_best: MoveOption,
    machine_best: MoveOption,
    adversarial: bool,
    matched_dodge: bool,
) -> str | None:
    if grade == "brilliant":
        return (
            f"top adversarial cut (worst case <= {player_option.max_bucket})"
            if adversarial
            else "near-optimal split!"
        )
    if grade == "great":
        return (
            f"strong play even against capy's dodge ({cands_after} left)"
            if adversarial and matched_dodge
            else f"strong info gain ({cands_before:,} -> {cands_after:,})"
        )
    if grade in {"mistake", "blunder"} and human_best.word != guess:
        if human_best.word == machine_best.word:
            return f"`{human_best.word.upper()}` split the pond much better"
        return (
            f"`{human_best.word.upper()}` (human) or "
            f"`{machine_best.word.upper()}` (machine) split the pond much better"
        )
    return None


def _turn_note(
    *,
    guess: str,
    pattern: str,
    cands_before: int,
    cands_after: int,
    skill: int,
    luck: int,
    grade: MoveGrade,
    player_option: MoveOption,
    human_best: MoveOption,
    machine_best: MoveOption,
    hard_violation: str | None,
    adversarial: bool,
    matched_dodge: bool,
) -> str:
    del skill
    if hard_violation is not None:
        return "broke Hard Mode constraints"
    if pattern == ALL_GREEN:
        return _win_turn_note(cands_before)
    if cands_before == 2 and not player_option.in_candidates:
        return "wasted turn on 2-word endgame (pick one of the 2 answers)"
    graded = _grade_turn_note(
        guess=guess,
        cands_before=cands_before,
        cands_after=cands_after,
        grade=grade,
        player_option=player_option,
        human_best=human_best,
        machine_best=machine_best,
        adversarial=adversarial,
        matched_dodge=matched_dodge,
    )
    if graded is not None:
        return graded
    if luck <= 18 and cands_after >= 5:
        return f"unlucky bucket ({cands_after} left) despite decent move"
    return (
        f"lucky break cut the pond to {cands_after}!"
        if luck >= 85 and cands_after <= 3
        else f"cut pond {cands_before:,} -> {cands_after:,}"
    )


def _worst_case_tree_path(node: CompactTree) -> tuple[str, ...]:
    """Return the deepest (omniscient-adversary worst-case) guess sequence of a tree."""
    if isinstance(node, str):
        return (node,)
    guess, children = node
    best_tail: tuple[str, ...] = ()
    for pat, child in children.items():
        if pat == ALL_GREEN:
            continue
        tail = _worst_case_tree_path(child)
        if len(tail) > len(best_tail):
            best_tail = tail
    return (guess, *best_tail)


def _pick_human_minimax_guess(
    rem: list[str], allowed: list[str], opener: str, depth: int
) -> str:
    if depth == 0:
        return opener
    pool = allowed if allowed else rem
    ranked = rank_live_guesses(rem, pool, limit=1, strategy="minimax")
    if not ranked and pool is not rem:
        ranked = rank_live_guesses(rem, rem, limit=1, strategy="minimax")
    return ranked[0].guess if ranked else rem[0]


def _human_worst_case_dfs(
    rem: list[str],
    allowed: list[str],
    *,
    opener: str,
    hard: bool,
    beam_width: int,
    max_depth_cap: int,
    depth: int,
    path: list[str],
    best: list[tuple[int, list[str]]],
) -> None:
    max_d = best[0][0]
    n = len(rem)
    if depth + n <= max_d:
        return
    if depth >= max_depth_cap or n <= 2:
        tail = [] if depth >= max_depth_cap else (rem[:1] if n == 1 else rem[:2])
        end_d = depth + len(tail)
        if end_d > max_d:
            best[0] = (end_d, [*path, *tail])
        return

    g = _pick_human_minimax_guess(rem, allowed, opener, depth)
    buckets = sorted(
        partition_words(rem, g).items(), key=lambda kv: len(kv[1]), reverse=True
    )
    if beam_width > 0:
        buckets = buckets[:beam_width]
    for pat, grp in buckets:
        if pat == ALL_GREEN:
            if depth + 1 > best[0][0]:
                best[0] = (depth + 1, [*path, g])
        elif depth + 1 + len(grp) > best[0][0]:
            next_allowed = (
                [w for w in allowed if hard_compatible(w, g, pat)] if hard else allowed
            )
            _human_worst_case_dfs(
                grp,
                next_allowed,
                opener=opener,
                hard=hard,
                beam_width=beam_width,
                max_depth_cap=max_depth_cap,
                depth=depth + 1,
                path=[*path, g],
                best=best,
            )


def _worst_case_human_for_opener(
    bank: WordleBank,
    dict_id: str,
    opener: str,
    *,
    hard: bool,
    max_depth_cap: int = 12,
) -> tuple[int, tuple[str, ...]]:
    """Compute omniscient-adversary worst-case depth & path for an everyday opener."""
    cache_key = (str(bank.data_dir), dict_id, opener, hard)
    cached = _OPENER_WORST_CACHE.get(cache_key)
    if cached is not None:
        return cached

    cands0 = list(bank.words_for(dict_id))
    everyday0 = list(bank.words_for(DEFAULT_DICT))
    best: list[tuple[int, list[str]]] = [(0, [])]
    _human_worst_case_dfs(
        cands0,
        everyday0,
        opener=opener,
        hard=hard,
        beam_width=0 if len(cands0) <= 4000 else 3,
        max_depth_cap=max_depth_cap,
        depth=0,
        path=[],
        best=best,
    )
    result = (best[0][0], tuple(best[0][1]))
    _OPENER_WORST_CACHE[cache_key] = result
    return result


def _simulate_adversarial_path(
    bank: WordleBank,
    *,
    dict_id: str,
    hard: bool,
    human_only: bool,
    max_turns: int = 12,
) -> OptimalPath:
    """Return the true worst-case solve path against an omniscient adversary."""
    cache_key = (str(bank.data_dir), dict_id, hard, human_only, max_turns)
    cached = _ADV_PATH_CACHE.get(cache_key)
    if cached is not None:
        return cached

    if not human_only:
        meta = bank.pick_tree(dict_id, "minimax", hard=hard)
        if meta is not None:
            worst_seq = _worst_case_tree_path(bank.load_tree(meta.file))
            res = OptimalPath(guesses=worst_seq, solved=True)
            _ADV_PATH_CACHE[cache_key] = res
            return res

    openers = (
        _ADV_HUMAN_MINIMAX_OPENERS_HARD if hard else _ADV_HUMAN_MINIMAX_OPENERS_NORMAL
    )
    best_depth, best_seq = _worst_case_human_for_opener(
        bank, dict_id, openers[0], hard=hard, max_depth_cap=max_turns
    )
    res = OptimalPath(
        guesses=best_seq,
        solved=bool(best_seq) and best_depth <= max_turns,
    )
    _ADV_PATH_CACHE[cache_key] = res
    return res


def _replay_classic_tree(
    bank: WordleBank,
    answer: str,
    *,
    dict_id: str,
    hard: bool,
    max_turns: int,
) -> OptimalPath | None:
    meta = bank.pick_tree(dict_id, "avg", hard=hard)
    if meta is None or answer not in bank.words_for(dict_id):
        return None
    node = bank.load_tree(meta.file)
    path: list[str] = []
    for _ in range(max_turns):
        g = tree_guess(node)
        path.append(g)
        pat = compute_score(answer, g)
        if pat == ALL_GREEN:
            return OptimalPath(guesses=tuple(path), solved=True)
        nxt = tree_step(node, pat)
        if nxt is None:
            return None
        node = nxt
    return None


def simulate_optimal_path(
    bank: WordleBank,
    answer: str,
    *,
    dict_id: str,
    adversarial: bool,
    hard: bool,
    human_only: bool,
    max_turns: int = 10,
) -> OptimalPath:
    """Simulate a full Human-Optimal or Machine-Optimal solve."""
    if adversarial:
        return _simulate_adversarial_path(
            bank,
            dict_id=dict_id,
            hard=hard,
            human_only=human_only,
            max_turns=max_turns,
        )
    if not human_only:
        tree_path = _replay_classic_tree(
            bank, answer, dict_id=dict_id, hard=hard, max_turns=max_turns
        )
        if tree_path is not None:
            return tree_path

    cands: list[str] = list(bank.words_for(dict_id))
    if answer not in cands:
        cands.append(answer)
    base_allowed = bank.words_for(DEFAULT_DICT) if human_only else bank.valid_guesses()
    history: list[tuple[str, str]] = []
    path: list[str] = []

    for t in range(1, max_turns + 1):
        allowed = filter_hard_allowed(base_allowed, history) if hard else base_allowed
        best = _best_from_pool(
            bank,
            cands,
            allowed or cands,
            turn_idx=t,
            dict_id=dict_id,
            adversarial=False,
            hard=hard,
            human_only=human_only,
            remaining_guesses=max(1, max_turns - t + 1),
        )
        g = best.guess
        path.append(g)
        pat = compute_score(answer, g)
        if pat == ALL_GREEN:
            return OptimalPath(guesses=tuple(path), solved=True)
        history.append((g, pat))
        cands = filter_candidates(cands, g, pat)
        if not cands:
            break
    return OptimalPath(guesses=tuple(path), solved=False)
