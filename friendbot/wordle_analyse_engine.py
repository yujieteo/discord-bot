"""Post-game Wordle & Adversarial Wordle analysis engine.

Grades every turn (0-99 Skill, 0-99 Luck, chess-style move verdict),
auto-detects NYT Hard Mode from the guess sequence, and computes both
human-optimal (everyday ``nyt-3209`` words) and machine-optimal (full
``all-14855`` pool / Bellman trees) alternatives and full replay paths.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from friendbot.capywordle_engine import choose_adversarial_pattern
from friendbot.wordle_analyse_helpers import (
    GameAnalysis,
    HardModeDetection,
    MoveGrade,
    MoveOption,
    OptimalPath,
    TurnAnalysis,
    _best_from_pool,
    _compute_turn_luck,
    _evaluate_single_guess,
    _move_rank_key,
    _turn_note,
    _worst_case_human_for_opener,
    classify_move,
    detect_hard_mode,
    score_move,
    simulate_optimal_path,
)
from friendbot.wordle_engine import (
    ALL_GREEN,
    ALL_GUESSES_DICT,
    DEFAULT_DICT,
    LiveSuggestion,
    TreeMeta,
    WordleBank,
    compute_score,
    filter_candidates,
    filter_hard_allowed,
)

__all__ = [
    "GameAnalysis",
    "HardModeDetection",
    "MoveGrade",
    "MoveOption",
    "OptimalPath",
    "TurnAnalysis",
    "analyse_wordle_game",
    "classify_move",
    "detect_hard_mode",
    "score_move",
    "simulate_optimal_path",
]


def _validate_analyse_words(
    bank: WordleBank, words: Sequence[str], *, is_loss: bool
) -> tuple[list[str] | None, str | None]:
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
    return cleaned, None


@dataclass(frozen=True, slots=True)
class _AnalysisContext:
    bank: WordleBank
    answer: str
    everyday_pool: tuple[str, ...]
    everyday_set: frozenset[str]
    all_guesses_pool: tuple[str, ...]
    effective_dict: str
    adversarial: bool
    hard: bool
    violation_by_turn: dict[int, str]
    max_budget: int


def _score_non_minimax_opener(
    bank: WordleBank,
    *,
    cands_before: int,
    guess: str,
    p_sugg: LiveSuggestion,
    ref_1ply: LiveSuggestion,
    opt_meta: TreeMeta,
    effective_dict: str,
    hard: bool,
) -> tuple[int, str | None]:
    one_ply_skill = score_move(
        candidates_before=cands_before,
        entropy=p_sugg.entropy,
        expected_remaining=p_sugg.expected_remaining,
        max_bucket=p_sugg.max_bucket,
        in_candidates=p_sugg.in_candidates,
        opt_entropy=ref_1ply.entropy,
        opt_exp_rem=ref_1ply.expected_remaining,
        opt_max_bucket=ref_1ply.max_bucket,
        adversarial=True,
    )
    if not hard:
        return min(96, one_ply_skill), None
    guess_wd, _ = _worst_case_human_for_opener(bank, effective_dict, guess, hard=True)
    opt_human_wd, _ = _worst_case_human_for_opener(
        bank, effective_dict, opt_meta.word, hard=True
    )
    extra_depth = max(0, guess_wd - opt_human_wd)
    p_skill = min(one_ply_skill, max(25, 84 - 11 * extra_depth))
    trap_note = (
        f"Hard Mode trap risk (human worst-case {guess_wd} vs "
        f"`{opt_meta.word.upper()}` minimax {opt_meta.max_depth})"
        if extra_depth > 0 and p_skill < 75
        else None
    )
    return p_skill, trap_note


def _score_turn1_minimax(
    ctx: _AnalysisContext,
    candidates: Sequence[str],
    allowed_machine: Sequence[str],
    guess: str,
    p_sugg: LiveSuggestion,
    h_sugg: LiveSuggestion,
    minimax_trees: Sequence[TreeMeta],
    rem_g: int,
) -> tuple[LiveSuggestion, LiveSuggestion, int, int, int, str | None]:
    opt_minimax_words = frozenset(m.word for m in minimax_trees)
    opt_meta = minimax_trees[0]
    opt_m_w = guess if guess in opt_minimax_words else opt_meta.word
    me, mx, mm, mb, mi = _evaluate_single_guess(candidates, opt_m_w)
    m_sugg = LiveSuggestion(opt_m_w, me, mx, mb, mm, mi)

    everyday_minimax = [m.word for m in minimax_trees if m.word in ctx.everyday_set]
    if everyday_minimax:
        opt_h_w = (
            guess
            if (guess in opt_minimax_words and guess in ctx.everyday_set)
            else everyday_minimax[0]
        )
        he, hx, hm, hb, hi = _evaluate_single_guess(candidates, opt_h_w)
        h_sugg = LiveSuggestion(opt_h_w, he, hx, hb, hm, hi)

    ref_1ply = _best_from_pool(
        ctx.bank,
        candidates,
        allowed_machine,
        turn_idx=1,
        dict_id=ctx.effective_dict,
        adversarial=True,
        hard=ctx.hard,
        human_only=False,
        remaining_guesses=rem_g,
    )
    cands_before = len(candidates)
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
        note = f"proven minimax-optimal opener (worst-case {opt_meta.max_depth})"
        return m_sugg, h_sugg, 99, 99, h_skill, note
    p_skill, trap_note = _score_non_minimax_opener(
        ctx.bank,
        cands_before=cands_before,
        guess=guess,
        p_sugg=p_sugg,
        ref_1ply=ref_1ply,
        opt_meta=opt_meta,
        effective_dict=ctx.effective_dict,
        hard=ctx.hard,
    )
    return m_sugg, h_sugg, p_skill, 99, h_skill, trap_note


def _score_standard_turn(
    *,
    cands_before: int,
    guess: str,
    p_sugg: LiveSuggestion,
    h_sugg: LiveSuggestion,
    m_sugg: LiveSuggestion,
    everyday_set: frozenset[str],
    h_viol: str | None,
    adversarial: bool,
) -> tuple[LiveSuggestion, LiveSuggestion, int, int, int]:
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
            h_sugg, h_key = p_sugg, p_key
        if p_key <= m_key:
            m_sugg, m_key = p_sugg, p_key
    if h_key < m_key:
        m_sugg = h_sugg

    opt_ent, opt_exp, opt_max = (
        m_sugg.entropy,
        m_sugg.expected_remaining,
        m_sugg.max_bucket,
    )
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
        entropy=p_sugg.entropy,
        expected_remaining=p_sugg.expected_remaining,
        max_bucket=p_sugg.max_bucket,
        in_candidates=p_sugg.in_candidates,
        opt_entropy=opt_ent,
        opt_exp_rem=opt_exp,
        opt_max_bucket=opt_max,
        adversarial=adversarial,
    )
    if h_viol is None and guess in everyday_set and p_skill > h_skill:
        h_sugg, h_skill = p_sugg, p_skill
    return m_sugg, h_sugg, p_skill, m_skill, h_skill


def _to_option(sugg: LiveSuggestion, skill: int) -> MoveOption:
    return MoveOption(
        sugg.guess,
        skill,
        sugg.entropy,
        sugg.expected_remaining,
        sugg.max_bucket,
        sugg.buckets,
        sugg.in_candidates,
    )


def _resolve_turn_scores(
    ctx: _AnalysisContext,
    idx: int,
    guess: str,
    candidates: list[str],
    history_pairs: list[tuple[str, str]],
    h_viol: str | None,
) -> tuple[LiveSuggestion, LiveSuggestion, LiveSuggestion, int, int, int, str | None]:
    rem_g = max(1, ctx.max_budget - idx + 1)
    allowed_machine = (
        filter_hard_allowed(ctx.all_guesses_pool, history_pairs)
        if ctx.hard
        else ctx.all_guesses_pool
    ) or candidates
    allowed_human = (
        filter_hard_allowed(ctx.everyday_pool, history_pairs)
        if ctx.hard
        else ctx.everyday_pool
    ) or ([w for w in candidates if w in ctx.everyday_set] or candidates)
    m_sugg = _best_from_pool(
        ctx.bank,
        candidates,
        allowed_machine,
        turn_idx=idx,
        dict_id=ctx.effective_dict,
        adversarial=ctx.adversarial,
        hard=ctx.hard,
        human_only=False,
        remaining_guesses=rem_g,
    )
    h_sugg = _best_from_pool(
        ctx.bank,
        candidates,
        allowed_human,
        turn_idx=idx,
        dict_id=ctx.effective_dict,
        adversarial=ctx.adversarial,
        hard=ctx.hard,
        human_only=True,
        remaining_guesses=rem_g,
    )
    p_ent, p_exp, p_max, p_bkts, p_in = _evaluate_single_guess(candidates, guess)
    p_sugg = LiveSuggestion(guess, p_ent, p_exp, p_bkts, p_max, p_in)
    minimax_t1_trees = (
        ctx.bank.trees_matching(ctx.effective_dict, "minimax", hard=ctx.hard)
        if (idx == 1 and ctx.adversarial)
        else []
    )
    if minimax_t1_trees:
        m_sugg, h_sugg, p_skill, m_skill, h_skill, note = _score_turn1_minimax(
            ctx,
            candidates,
            allowed_machine,
            guess,
            p_sugg,
            h_sugg,
            minimax_t1_trees,
            rem_g,
        )
        return p_sugg, h_sugg, m_sugg, p_skill, m_skill, h_skill, note
    m_sugg, h_sugg, p_skill, m_skill, h_skill = _score_standard_turn(
        cands_before=len(candidates),
        guess=guess,
        p_sugg=p_sugg,
        h_sugg=h_sugg,
        m_sugg=m_sugg,
        everyday_set=ctx.everyday_set,
        h_viol=h_viol,
        adversarial=ctx.adversarial,
    )
    return p_sugg, h_sugg, m_sugg, p_skill, m_skill, h_skill, None


def _analyse_turn(
    ctx: _AnalysisContext,
    idx: int,
    guess: str,
    candidates: list[str],
    history_pairs: list[tuple[str, str]],
) -> tuple[TurnAnalysis, list[str], bool]:
    cands_before = len(candidates)
    pat = compute_score(ctx.answer, guess)
    checked_dodge = cands_before >= 2 and pat != ALL_GREEN
    matched_dodge = (
        pat == choose_adversarial_pattern(candidates, guess)[0]
        if checked_dodge
        else False
    )
    h_viol = ctx.violation_by_turn.get(idx) if ctx.hard else None
    p_sugg, h_sugg, m_sugg, p_skill, m_skill, h_skill, t1_note = _resolve_turn_scores(
        ctx, idx, guess, candidates, history_pairs, h_viol
    )
    if h_viol is not None:
        p_skill = max(0, p_skill - 35)
    luck = _compute_turn_luck(candidates, guess, pat)
    next_candidates = filter_candidates(candidates, guess, pat)
    grade = classify_move(
        p_skill, candidates_before=cands_before, in_candidates=p_sugg.in_candidates
    )
    p_opt, h_opt, m_opt = (
        _to_option(p_sugg, p_skill),
        _to_option(h_sugg, h_skill),
        _to_option(m_sugg, m_skill),
    )
    note = t1_note or _turn_note(
        guess=guess,
        pattern=pat,
        cands_before=cands_before,
        cands_after=len(next_candidates),
        skill=p_skill,
        luck=luck,
        grade=grade,
        player_option=p_opt,
        human_best=h_opt,
        machine_best=m_opt,
        hard_violation=h_viol,
        adversarial=ctx.adversarial,
        matched_dodge=matched_dodge,
    )
    turn = TurnAnalysis(
        idx,
        guess,
        pat,
        cands_before,
        len(next_candidates),
        p_skill,
        luck,
        grade,
        p_opt,
        h_opt,
        m_opt,
        h_viol,
        matched_dodge,
        note,
    )
    return turn, next_candidates, checked_dodge


def _aggregate_turn_scores(turns: Sequence[TurnAnalysis]) -> tuple[int, int, int, int]:
    decision_turns = [t for t in turns if t.candidates_before >= 2]
    if not decision_turns:
        return (
            turns[0].skill if turns else 0,
            turns[0].luck if turns else 50,
            99,
            99,
        )
    n_dec = len(decision_turns)
    return (
        round(sum(t.skill for t in decision_turns) / n_dec),
        round(sum(t.luck for t in decision_turns) / n_dec),
        round(sum(t.human_best.skill for t in decision_turns) / n_dec),
        round(sum(t.machine_best.skill for t in decision_turns) / n_dec),
    )


def _build_game_analysis(
    ctx: _AnalysisContext,
    guesses: tuple[str, ...],
    hard_info: HardModeDetection,
    turns_out: list[TurnAnalysis],
    dodge_matches: int,
    dodge_checks: int,
) -> GameAnalysis:
    overall_skill, overall_luck, human_avg, machine_avg = _aggregate_turn_scores(
        turns_out
    )
    human_path = simulate_optimal_path(
        ctx.bank,
        ctx.answer,
        dict_id=ctx.effective_dict,
        adversarial=ctx.adversarial,
        hard=ctx.hard,
        human_only=True,
    )
    machine_path = simulate_optimal_path(
        ctx.bank,
        ctx.answer,
        dict_id=ctx.effective_dict,
        adversarial=ctx.adversarial,
        hard=ctx.hard,
        human_only=False,
    )
    return GameAnalysis(
        answer=ctx.answer,
        guesses=guesses,
        won=bool(guesses and guesses[-1] == ctx.answer),
        adversarial=ctx.adversarial,
        dict_id=ctx.effective_dict,
        hard_info=hard_info,
        turns=tuple(turns_out),
        overall_skill=overall_skill,
        overall_luck=overall_luck,
        human_skill_avg=human_avg,
        machine_skill_avg=machine_avg,
        human_path=human_path,
        machine_path=machine_path,
        blunders=sum(1 for t in turns_out if t.grade in {"mistake", "blunder"}),
        brilliant_moves=sum(1 for t in turns_out if t.grade == "brilliant"),
        adversarial_dodge_rate=(dodge_matches / dodge_checks if dodge_checks else 0.0),
    )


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
    cleaned, err = _validate_analyse_words(bank, words, is_loss=is_loss)
    if err is not None or cleaned is None:
        return None, err

    answer = cleaned[-1]
    guesses = tuple(cleaned[:-1]) if is_loss else tuple(cleaned)
    effective_dict = dict_id if answer in bank.words_for(dict_id) else ALL_GUESSES_DICT
    hard_info = detect_hard_mode(guesses, answer, hard_override=hard_override)
    everyday_pool = bank.words_for(DEFAULT_DICT)
    ctx = _AnalysisContext(
        bank=bank,
        answer=answer,
        everyday_pool=everyday_pool,
        everyday_set=frozenset(everyday_pool),
        all_guesses_pool=bank.valid_guesses(),
        effective_dict=effective_dict,
        adversarial=adversarial,
        hard=hard_info.hard,
        violation_by_turn={t: msg for t, _w, msg in hard_info.violations},
        max_budget=8 if adversarial else 6,
    )

    candidates = list(bank.words_for(effective_dict))
    history_pairs: list[tuple[str, str]] = []
    turns_out: list[TurnAnalysis] = []
    dodge_checks = dodge_matches = 0
    for idx, guess in enumerate(guesses, start=1):
        turn, candidates, checked = _analyse_turn(
            ctx, idx, guess, candidates, history_pairs
        )
        dodge_checks += int(checked)
        dodge_matches += int(checked and turn.matched_adversary_dodge)
        turns_out.append(turn)
        history_pairs.append((guess, turn.pattern))
        if turn.pattern == ALL_GREEN:
            break

    return (
        _build_game_analysis(
            ctx, guesses, hard_info, turns_out, dodge_matches, dodge_checks
        ),
        None,
    )
