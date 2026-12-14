"""Post-game Wordle & Adversarial Wordle analysis engine.

Grades every turn (0-99 Skill, 0-99 Luck, chess-style move verdict),
auto-detects NYT Hard Mode from the guess sequence, and computes both
human-optimal (everyday ``nyt-3209`` words) and machine-optimal (full
``all-14855`` pool / Bellman trees) alternatives and full replay paths.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from friendbot import fast
from friendbot.capywordle_engine import (
    GuessTurn,
    choose_adversarial_pattern,
    explain_hard_mode_violation,
)
from friendbot.wordle_engine import (
    ALL_GREEN,
    ALL_GUESSES_DICT,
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

# Cache exact Turn-1 best 1-ply move per (data_dir, dict_id, adversarial, human_only)
_TURN1_CACHE: dict[tuple[str, str, bool, bool], LiveSuggestion] = {}
# Cache zero-hindsight omniscient-adversary worst-case paths per
# (data_dir, dict_id, hard, human_only, max_turns)
_ADV_PATH_CACHE: dict[tuple[str, str, bool, bool, int], OptimalPath] = {}
# Cache pruned omniscient-adversary worst-case depth per
# (data_dir, dict_id, opener, hard)
_OPENER_WORST_CACHE: dict[tuple[str, str, str, bool], tuple[int, tuple[str, ...]]] = {}

# Everyday openers that hold worst-case depth to minimum under 1-ply human minimax
_ADV_HUMAN_MINIMAX_OPENERS_NORMAL: tuple[str, ...] = (
    "slate",
    "stare",
    "clamp",
    "rated",
)
_ADV_HUMAN_MINIMAX_OPENERS_HARD: tuple[str, ...] = ("clamp", "cramp", "tramp", "rated")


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
    violations: tuple[tuple[int, str, str], ...]  # (1-based turn, word, detail)


@dataclass(frozen=True, slots=True)
class TurnAnalysis:
    turn_index: int  # 1-based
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
            # rc == 1: useless guess (all candidates in one non-win bucket)
            return 0.0, 2.0 + 0.36 * math.log2(n), n, 1, in_cands

    buckets_map = partition_words(candidates, guess)
    inv_n = 1.0 / n
    entropy = 0.0
    exp_rem = 0.0
    max_b = 0
    for pat, grp in buckets_map.items():
        c = len(grp)
        if c > max_b:
            max_b = c
        p = c * inv_n
        entropy -= p * math.log2(p)
        if pat == ALL_GREEN:
            exp_rem += p * 1.0
        elif c == 1:
            exp_rem += p * 2.0
        elif c == 2:
            exp_rem += p * 2.5
        else:
            exp_rem += p * (2.0 + 0.36 * math.log2(c))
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
    worse_answers = 0
    tied_answers = 0
    for pat, grp in buckets_map.items():
        sz = len(grp)
        if pat == ALL_GREEN:
            continue
        if sz > obs_size:
            worse_answers += sz
        elif sz == obs_size:
            tied_answers += sz
    # Answers in larger buckets would have been worse luck than ours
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
    if skill >= 95:
        return "brilliant"
    if skill >= 85:
        return "great"
    if skill >= 70:
        return "good"
    if skill >= 50:
        return "inaccuracy"
    if skill >= 25:
        return "mistake"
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
        if hard_override:
            if violations:
                reason = (
                    f"Hard Mode (forced; {len(violations)} violation"
                    f"{'s' if len(violations) != 1 else ''} flagged)"
                )
            else:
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
    del hard  # Hard Mode constraints are already encoded in `allowed`
    n = len(candidates)
    if n == 1:
        only = candidates[0]
        return LiveSuggestion(only, 0.0, 1.0, 1, 1, True)
    if n == 2:
        first = candidates[0]
        ent, exp_r, max_b, bkts, in_c = _evaluate_single_guess(candidates, first)
        return LiveSuggestion(first, ent, exp_r, bkts, max_b, in_c)

    strat_live = "minimax" if adversarial else "avg"

    # Cached Turn-1 evaluation using the exact same objective as score_move
    if turn_idx == 1 and n == len(bank.words_for(dict_id)):
        cache_key = (str(bank.data_dir), dict_id, adversarial, human_only)
        cached = _TURN1_CACHE.get(cache_key)
        if cached is not None:
            return cached
        ranked_t1 = rank_live_guesses(
            candidates,
            allowed,
            limit=1,
            strategy=strat_live,
            remaining_guesses=remaining_guesses,
        )
        if ranked_t1:
            _TURN1_CACHE[cache_key] = ranked_t1[0]
            return ranked_t1[0]

    ranked = rank_live_guesses(
        candidates,
        allowed,
        limit=1,
        strategy=strat_live,
        remaining_guesses=remaining_guesses,
    )
    if ranked:
        return ranked[0]
    # If every word in `allowed` fails to split `candidates`, search `candidates` itself
    ranked_fb = rank_live_guesses(
        candidates,
        candidates,
        limit=1,
        strategy=strat_live,
        remaining_guesses=remaining_guesses,
    )
    if ranked_fb:
        return ranked_fb[0]
    fallback = candidates[0]
    ent, exp_r, max_b, bkts, in_c = _evaluate_single_guess(candidates, fallback)
    return LiveSuggestion(fallback, ent, exp_r, bkts, max_b, in_c)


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
    if hard_violation is not None:
        return "broke Hard Mode constraints"
    if pattern == ALL_GREEN:
        if cands_before == 1:
            return "clean forced finish!"
        if cands_before == 2:
            return "50/50 guess landed!"
        return f"sniped the answer out of {cands_before:,} words!"
    if cands_before == 2 and not player_option.in_candidates:
        return "wasted turn on 2-word endgame (pick one of the 2 answers)"
    if grade == "brilliant":
        if adversarial:
            return f"top adversarial cut (worst case <= {player_option.max_bucket})"
        return "near-optimal split!"
    if grade == "great":
        if adversarial and matched_dodge:
            return f"strong play even against capy's dodge ({cands_after} left)"
        return f"strong info gain ({cands_before:,} -> {cands_after:,})"
    if grade in {"mistake", "blunder"} and human_best.word != guess:
        if human_best.word == machine_best.word:
            return f"`{human_best.word.upper()}` split the pond much better"
        return (
            f"`{human_best.word.upper()}` (human) or "
            f"`{machine_best.word.upper()}` (machine) split the pond much better"
        )
    if luck <= 18 and cands_after >= 5:
        return f"unlucky bucket ({cands_after} left) despite decent move"
    if luck >= 85 and cands_after <= 3:
        return f"lucky break cut the pond to {cands_after}!"
    return f"cut pond {cands_before:,} -> {cands_after:,}"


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


def _worst_case_human_for_opener(
    bank: WordleBank,
    dict_id: str,
    opener: str,
    *,
    hard: bool,
    max_depth_cap: int = 12,
) -> tuple[int, tuple[str, ...]]:
    """Compute exact omniscient-adversary worst-case depth & path for ``opener``
    under the everyday-word (``nyt-3209``) 1-ply minimax human policy.

    For large dictionaries (> 4,000 words, e.g. ``all-14855``), searches the top-3
    largest buckets per ply to return a fast, honest lower bound.
    """
    cache_key = (str(bank.data_dir), dict_id, opener, hard)
    cached = _OPENER_WORST_CACHE.get(cache_key)
    if cached is not None:
        return cached

    cands0 = list(bank.words_for(dict_id))
    everyday0 = list(bank.words_for(DEFAULT_DICT))
    beam_width = 0 if len(cands0) <= 4000 else 3
    max_d = 0
    worst_path: list[str] = []

    def dfs(rem: list[str], allowed: list[str], depth: int, path: list[str]) -> None:
        nonlocal max_d, worst_path
        n = len(rem)
        if depth + n <= max_d:
            return
        if depth >= max_depth_cap:
            if depth > max_d:
                max_d = depth
                worst_path = list(path)
            return
        if n == 1:
            d = depth + 1
            if d > max_d:
                max_d = d
                worst_path = [*path, rem[0]]
            return
        if n == 2:
            d = depth + 2
            if d > max_d:
                max_d = d
                worst_path = [*path, rem[0], rem[1]]
            return
        if depth == 0:
            g = opener
        else:
            pool = allowed if allowed else rem
            ranked = rank_live_guesses(rem, pool, limit=1, strategy="minimax")
            if not ranked and pool is not rem:
                ranked = rank_live_guesses(rem, rem, limit=1, strategy="minimax")
            g = ranked[0].guess if ranked else rem[0]

        buckets = sorted(
            partition_words(rem, g).items(),
            key=lambda kv: len(kv[1]),
            reverse=True,
        )
        if beam_width > 0:
            buckets = buckets[:beam_width]
        for pat, grp in buckets:
            if pat == ALL_GREEN:
                d = depth + 1
                if d > max_d:
                    max_d = d
                    worst_path = [*path, g]
            elif depth + 1 + len(grp) > max_d:
                next_allowed = (
                    [w for w in allowed if hard_compatible(w, g, pat)]
                    if hard
                    else allowed
                )
                dfs(grp, next_allowed, depth + 1, [*path, g])

    dfs(cands0, everyday0, 0, [])
    result = (max_d, tuple(worst_path))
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
    """Return the true worst-case solve path against an omniscient adversary.

    Never inspects any player answer and never uses myopic anti-greedy exploits
    (like ``luck.greedy.layer``):
    - Machine-Optimal replays the deepest branch of the packaged exact minimax
      tree (``adv`` / ``adv-hard``), giving the proven mathematical lower bound
      (e.g., 5 Normal / 6 Hard on ``nyt-3209``, 7 Normal / 11 Hard on ``all-14855``).
    - Human-Optimal computes the exact worst-case branch of the everyday-word
      1-ply minimax policy across all candidates in ``dict_id``.
    """
    cache_key = (str(bank.data_dir), dict_id, hard, human_only, max_turns)
    cached = _ADV_PATH_CACHE.get(cache_key)
    if cached is not None:
        return cached

    if not human_only:
        meta = bank.pick_tree(dict_id, "minimax", hard=hard)
        if meta is not None:
            node = bank.load_tree(meta.file)
            worst_seq = _worst_case_tree_path(node)
            res = OptimalPath(guesses=worst_seq, solved=True)
            _ADV_PATH_CACHE[cache_key] = res
            return res

    # Human-Optimal (or dict without packaged minimax tree, e.g. orig-2315):
    # pick the everyday minimax opener with the lowest true omniscient worst-case.
    openers = (
        _ADV_HUMAN_MINIMAX_OPENERS_HARD if hard else _ADV_HUMAN_MINIMAX_OPENERS_NORMAL
    )
    opener = openers[0]
    best_depth, best_seq = _worst_case_human_for_opener(
        bank, dict_id, opener, hard=hard, max_depth_cap=max_turns
    )
    res = OptimalPath(
        guesses=best_seq,
        solved=bool(best_seq) and best_depth <= max_turns,
    )
    _ADV_PATH_CACHE[cache_key] = res
    return res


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
    """Simulate a full Human-Optimal or Machine-Optimal solve.

    In Adversarial mode, plays strictly against ``choose_adversarial_pattern``
    with zero hindsight (never uses ``answer``). In Classic mode, plays a fixed
    no-hindsight solver against ``answer``'s tiles.
    """
    if adversarial:
        return _simulate_adversarial_path(
            bank,
            dict_id=dict_id,
            hard=hard,
            human_only=human_only,
            max_turns=max_turns,
        )

    # Fast exact Bellman tree replay for Classic Machine-Optimal when packaged
    if not human_only:
        meta = bank.pick_tree(dict_id, "avg", hard=hard)
        if meta is not None and answer in bank.words_for(dict_id):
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
                    break
                node = nxt

    cands: list[str] = list(bank.words_for(dict_id))
    if answer not in cands:
        cands.append(answer)
    base_allowed = bank.words_for(DEFAULT_DICT) if human_only else bank.valid_guesses()
    history: list[tuple[str, str]] = []
    path = []

    for t in range(1, max_turns + 1):
        allowed = filter_hard_allowed(base_allowed, history) if hard else base_allowed
        if not allowed:
            allowed = cands
        best = _best_from_pool(
            bank,
            cands,
            allowed,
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


def analyse_wordle_game(
    bank: WordleBank,
    words: Sequence[str],
    *,
    adversarial: bool = False,
    hard_override: bool | None = None,
    dict_id: str = DEFAULT_DICT,
    is_loss: bool = False,
) -> tuple[GameAnalysis | None, str | None]:
    """Analyse a completed Wordle game where the last word in ``words`` is the answer.

    Returns ``(GameAnalysis, None)`` on success or ``(None, error_message)``.
    """
    cleaned = [w.strip().lower() for w in words if w.strip()]
    if not cleaned:
        return None, (
            "Provide at least 1 five-letter word (last word = answer), e.g. "
            "`?wordle_analyse CRANE SLOTH CRISP`."
        )
    if is_loss and len(cleaned) < 2:
        return None, (
            "With `--loss`, pass your guesses followed by the missed answer, e.g. "
            "`?wordle_analyse --loss CRANE SLOTH DUMPY CRISP`."
        )
    if len(cleaned) > 12:
        return None, "Please pass at most 12 words to analyse."

    for w in cleaned:
        if len(w) != 5 or not (w.isascii() and w.isalpha()):
            return None, f"`{w}` is not a 5-letter English word."
        if not bank.is_valid_guess(w):
            return None, f"`{w.upper()}` is not in the NYT 14,855 valid word list."

    answer = cleaned[-1]
    guesses = tuple(cleaned[:-1]) if is_loss else tuple(cleaned)
    won = bool(guesses and guesses[-1] == answer)

    # Auto-widen dictionary if the answer is outside the chosen answer list
    effective_dict = dict_id
    if answer not in bank.words_for(effective_dict):
        effective_dict = ALL_GUESSES_DICT

    hard_info = detect_hard_mode(guesses, answer, hard_override=hard_override)
    hard = hard_info.hard
    violation_by_turn = {t: msg for t, _w, msg in hard_info.violations}

    candidates: list[str] = list(bank.words_for(effective_dict))
    everyday_pool = bank.words_for(DEFAULT_DICT)
    everyday_set = frozenset(everyday_pool)
    all_guesses_pool = bank.valid_guesses()
    history_pairs: list[tuple[str, str]] = []
    turns_out: list[TurnAnalysis] = []

    max_budget = 8 if adversarial else 6
    dodge_checks = 0
    dodge_matches = 0

    for idx, guess in enumerate(guesses, start=1):
        cands_before = len(candidates)
        pat = compute_score(answer, guess)

        # Check whether this turn's actual pattern matched greedy adversarial dodging
        matched_dodge = False
        if cands_before >= 2 and pat != ALL_GREEN:
            dodge_checks += 1
            adv_pat, _ = choose_adversarial_pattern(candidates, guess)
            matched_dodge = pat == adv_pat
            if matched_dodge:
                dodge_matches += 1

        allowed_machine = (
            filter_hard_allowed(all_guesses_pool, history_pairs)
            if hard
            else all_guesses_pool
        )
        if not allowed_machine:
            allowed_machine = candidates
        allowed_human = (
            filter_hard_allowed(everyday_pool, history_pairs) if hard else everyday_pool
        )
        if not allowed_human:
            allowed_human = [w for w in candidates if w in everyday_pool] or candidates

        rem_g = max(1, max_budget - idx + 1)
        m_sugg = _best_from_pool(
            bank,
            candidates,
            allowed_machine,
            turn_idx=idx,
            dict_id=effective_dict,
            adversarial=adversarial,
            hard=hard,
            human_only=False,
            remaining_guesses=rem_g,
        )
        h_sugg = _best_from_pool(
            bank,
            candidates,
            allowed_human,
            turn_idx=idx,
            dict_id=effective_dict,
            adversarial=adversarial,
            hard=hard,
            human_only=True,
            remaining_guesses=rem_g,
        )

        p_ent, p_exp, p_max, p_bkts, p_in = _evaluate_single_guess(candidates, guess)
        p_sugg = LiveSuggestion(guess, p_ent, p_exp, p_bkts, p_max, p_in)
        h_viol = violation_by_turn.get(idx) if hard else None

        # On Turn 1 in Adversarial mode, use proven minimax-optimal openers
        # (from packaged omniscient-adversary `adv`/`adv-hard` trees) so Hard
        # Mode trap-dodgers like CLAMP (worst=6) beat 1-ply traps like LAYER.
        minimax_t1_trees = (
            bank.trees_matching(effective_dict, "minimax", hard=hard)
            if (idx == 1 and adversarial)
            else []
        )
        minimax_t1_note: str | None = None
        if minimax_t1_trees:
            opt_minimax_words = frozenset(m.word for m in minimax_t1_trees)
            opt_meta = minimax_t1_trees[0]
            opt_m_w = guess if guess in opt_minimax_words else opt_meta.word
            me, mx, mm, mb, mi = _evaluate_single_guess(candidates, opt_m_w)
            m_sugg = LiveSuggestion(opt_m_w, me, mx, mb, mm, mi)

            everyday_minimax = [
                m.word for m in minimax_t1_trees if m.word in everyday_set
            ]
            if everyday_minimax:
                opt_h_w = (
                    guess
                    if (guess in opt_minimax_words and guess in everyday_set)
                    else everyday_minimax[0]
                )
                he, hx, hm, hb, hi = _evaluate_single_guess(candidates, opt_h_w)
                h_sugg = LiveSuggestion(opt_h_w, he, hx, hb, hm, hi)

            # Reference 1-ply minimax move for scoring non-minimax Turn-1 guesses
            ref_1ply = _best_from_pool(
                bank,
                candidates,
                allowed_machine,
                turn_idx=1,
                dict_id=effective_dict,
                adversarial=True,
                hard=hard,
                human_only=False,
                remaining_guesses=rem_g,
            )
            m_skill = 99
            h_skill = (
                99
                if h_sugg.guess in opt_minimax_words
                else min(
                    96,
                    score_move(
                        candidates_before=cands_before,
                        entropy=h_sugg.entropy,
                        expected_remaining=h_sugg.expected_remaining,
                        max_bucket=h_sugg.max_bucket,
                        in_candidates=h_sugg.in_candidates,
                        opt_entropy=ref_1ply.entropy,
                        opt_exp_rem=ref_1ply.expected_remaining,
                        opt_max_bucket=ref_1ply.max_bucket,
                        adversarial=True,
                    ),
                )
            )
            if guess in opt_minimax_words:
                p_skill = 99
                minimax_t1_note = (
                    f"proven minimax-optimal opener (worst-case {opt_meta.max_depth})"
                )
            else:
                one_ply_skill = score_move(
                    candidates_before=cands_before,
                    entropy=p_ent,
                    expected_remaining=p_exp,
                    max_bucket=p_max,
                    in_candidates=p_in,
                    opt_entropy=ref_1ply.entropy,
                    opt_exp_rem=ref_1ply.expected_remaining,
                    opt_max_bucket=ref_1ply.max_bucket,
                    adversarial=True,
                )
                if hard:
                    # Penalize Hard Mode rhyme-trap depth (LAYER=10 vs CLAMP=6)
                    guess_wd, _ = _worst_case_human_for_opener(
                        bank, effective_dict, guess, hard=True
                    )
                    # Baseline human-policy depth of the proven optimal opener (e.g. 8)
                    opt_human_wd, _ = _worst_case_human_for_opener(
                        bank, effective_dict, opt_meta.word, hard=True
                    )
                    extra_depth = max(0, guess_wd - opt_human_wd)
                    trap_cap = max(25, 84 - 11 * extra_depth)
                    p_skill = min(one_ply_skill, trap_cap)
                    if extra_depth > 0 and p_skill < 75:
                        minimax_t1_note = (
                            f"Hard Mode trap risk (human worst-case {guess_wd} vs "
                            f"`{opt_meta.word.upper()}` minimax {opt_meta.max_depth})"
                        )
                else:
                    p_skill = min(96, one_ply_skill)
        else:
            # Enforce strict subset dominance (allowed_human <= allowed_machine) and
            # credit tied-optimal picks cleanly (including 2-word/3-word endgames).
            p_key = _move_rank_key(
                p_sugg, candidates_before=cands_before, adversarial=adversarial
            )
            h_key = _move_rank_key(
                h_sugg, candidates_before=cands_before, adversarial=adversarial
            )
            m_key = _move_rank_key(
                m_sugg, candidates_before=cands_before, adversarial=adversarial
            )
            if h_viol is None:
                if guess in everyday_set and p_key <= h_key:
                    h_sugg = p_sugg
                    h_key = p_key
                if p_key <= m_key:
                    m_sugg = p_sugg
                    m_key = p_key
            if h_key < m_key:
                m_sugg = h_sugg
                m_key = h_key

            # Score strictly against the actual achievable machine-optimal move
            opt_ent = m_sugg.entropy
            opt_exp = m_sugg.expected_remaining
            opt_max = m_sugg.max_bucket

            m_skill = score_move(
                candidates_before=cands_before,
                entropy=m_sugg.entropy,
                expected_remaining=m_sugg.expected_remaining,
                max_bucket=m_sugg.max_bucket,
                in_candidates=m_sugg.in_candidates,
                opt_entropy=opt_ent,
                opt_exp_rem=opt_exp,
                opt_max_bucket=opt_max,
                adversarial=adversarial,
            )
            h_skill = score_move(
                candidates_before=cands_before,
                entropy=h_sugg.entropy,
                expected_remaining=h_sugg.expected_remaining,
                max_bucket=h_sugg.max_bucket,
                in_candidates=h_sugg.in_candidates,
                opt_entropy=opt_ent,
                opt_exp_rem=opt_exp,
                opt_max_bucket=opt_max,
                adversarial=adversarial,
            )
            p_skill = score_move(
                candidates_before=cands_before,
                entropy=p_ent,
                expected_remaining=p_exp,
                max_bucket=p_max,
                in_candidates=p_in,
                opt_entropy=opt_ent,
                opt_exp_rem=opt_exp,
                opt_max_bucket=opt_max,
                adversarial=adversarial,
            )

            # Keep human-optimal >= legal everyday player score under the blended scale
            if h_viol is None and guess in everyday_set and p_skill > h_skill:
                h_sugg = p_sugg
                h_skill = p_skill

        if h_viol is not None:
            p_skill = max(0, p_skill - 35)

        luck = _compute_turn_luck(candidates, guess, pat)
        next_candidates = filter_candidates(candidates, guess, pat)
        cands_after = len(next_candidates)
        grade = classify_move(
            p_skill, candidates_before=cands_before, in_candidates=p_in
        )

        p_opt = MoveOption(guess, p_skill, p_ent, p_exp, p_max, p_bkts, p_in)
        h_opt = MoveOption(
            h_sugg.guess,
            h_skill,
            h_sugg.entropy,
            h_sugg.expected_remaining,
            h_sugg.max_bucket,
            h_sugg.buckets,
            h_sugg.in_candidates,
        )
        m_opt = MoveOption(
            m_sugg.guess,
            m_skill,
            m_sugg.entropy,
            m_sugg.expected_remaining,
            m_sugg.max_bucket,
            m_sugg.buckets,
            m_sugg.in_candidates,
        )

        note = minimax_t1_note or _turn_note(
            guess=guess,
            pattern=pat,
            cands_before=cands_before,
            cands_after=cands_after,
            skill=p_skill,
            luck=luck,
            grade=grade,
            player_option=p_opt,
            human_best=h_opt,
            machine_best=m_opt,
            hard_violation=h_viol,
            adversarial=adversarial,
            matched_dodge=matched_dodge,
        )

        turns_out.append(
            TurnAnalysis(
                turn_index=idx,
                guess=guess,
                pattern=pat,
                candidates_before=cands_before,
                candidates_after=cands_after,
                skill=p_skill,
                luck=luck,
                grade=grade,
                player_option=p_opt,
                human_best=h_opt,
                machine_best=m_opt,
                hard_violation=h_viol,
                matched_adversary_dodge=matched_dodge,
                note=note,
            )
        )
        history_pairs.append((guess, pat))
        candidates = next_candidates
        if pat == ALL_GREEN:
            break

    decision_turns = [t for t in turns_out if t.candidates_before >= 2]
    if decision_turns:
        overall_skill = round(
            sum(t.skill for t in decision_turns) / len(decision_turns)
        )
        overall_luck = round(sum(t.luck for t in decision_turns) / len(decision_turns))
        human_skill_avg = round(
            sum(t.human_best.skill for t in decision_turns) / len(decision_turns)
        )
        machine_skill_avg = round(
            sum(t.machine_best.skill for t in decision_turns) / len(decision_turns)
        )
    else:
        overall_skill = turns_out[0].skill if turns_out else 0
        overall_luck = turns_out[0].luck if turns_out else 50
        human_skill_avg = 99
        machine_skill_avg = 99

    human_path = simulate_optimal_path(
        bank,
        answer,
        dict_id=effective_dict,
        adversarial=adversarial,
        hard=hard,
        human_only=True,
    )
    machine_path = simulate_optimal_path(
        bank,
        answer,
        dict_id=effective_dict,
        adversarial=adversarial,
        hard=hard,
        human_only=False,
    )
    blunders = sum(1 for t in turns_out if t.grade in {"mistake", "blunder"})
    brilliants = sum(1 for t in turns_out if t.grade == "brilliant")
    dodge_rate = (dodge_matches / dodge_checks) if dodge_checks > 0 else 0.0

    return (
        GameAnalysis(
            answer=answer,
            guesses=guesses,
            won=won,
            adversarial=adversarial,
            dict_id=effective_dict,
            hard_info=hard_info,
            turns=tuple(turns_out),
            overall_skill=overall_skill,
            overall_luck=overall_luck,
            human_skill_avg=human_skill_avg,
            machine_skill_avg=machine_skill_avg,
            human_path=human_path,
            machine_path=machine_path,
            blunders=blunders,
            brilliant_moves=brilliants,
            adversarial_dodge_rate=dodge_rate,
        ),
        None,
    )
