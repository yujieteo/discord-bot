"""Wordle solver session state, evaluation, formatting, and argument parsing."""

from __future__ import annotations

from dataclasses import dataclass, field

from friendbot.wordle_engine import (
    ADVERSARY_HYPOTHESES,
    ALL_GREEN,
    ALL_GUESSES_DICT,
    DEFAULT_DICT,
    BayesBelief,
    CompactTree,
    LiveStrategy,
    LiveSuggestion,
    SubtreeStats,
    TreeMeta,
    WordleBank,
    bayes_posterior,
    compute_subtree_stats,
    create_bayes_belief,
    filter_candidates,
    filter_hard_allowed,
    format_pattern_emoji,
    hard_compatible,
    parse_pattern,
    rank_live_guesses,
    tree_guess,
    tree_step,
    update_bayes_belief,
)

MAX_INLINE_WORDS = 16
MAX_VISIBLE_HISTORY = 12
MAX_BOARD_CHARS = 1950

STRATEGY_ALIASES: dict[str, LiveStrategy] = {
    "avg": "avg",
    "average": "avg",
    "fast": "avg",
    "adv": "minimax",
    "minimax": "minimax",
    "worst": "minimax",
    "greedy": "greedy",
    "absurdle": "greedy",
    "weighted": "weighted",
    "top3": "top3",
    "uniform": "uniform",
    "p3": "p3",
    "bayes": "bayes",
}
DICT_ALIASES: dict[str, str] = {
    "nyt": "nyt-3209",
    "3209": "nyt-3209",
    "nyt-3209": "nyt-3209",
    "expanded": "nyt-3209",
    "core": "nyt-2983",
    "2983": "nyt-2983",
    "nyt-2983": "nyt-2983",
    "orig": "orig-2315",
    "2315": "orig-2315",
    "orig-2315": "orig-2315",
    "classic": "orig-2315",
    "all": ALL_GUESSES_DICT,
    "14855": ALL_GUESSES_DICT,
    "all-14855": ALL_GUESSES_DICT,
}
STRATEGY_LABELS: dict[LiveStrategy, str] = {
    "avg": "Fastest avg",
    "minimax": "Strict minimax",
    "greedy": "Greedy (Absurdle)",
    "weighted": "Luck (weighted)",
    "top3": "Luck (top-3)",
    "uniform": "Luck (uniform)",
    "p3": "Luck (P≤3)",
    "bayes": "Bayes opponent",
}
PRESET_OPTIONS: tuple[tuple[str, str, str, LiveStrategy, bool], ...] = (
    ("avg-3209", "⚡ Fastest Avg (NYT 3,209 · TARSE)", "nyt-3209", "avg", False),
    ("adv-3209", "🛡️ Minimax ≤5 (NYT 3,209 · RATED)", "nyt-3209", "minimax", False),
    ("hard-3209", "🔥 Hard Mode Avg (NYT 3,209 · TARSE)", "nyt-3209", "avg", True),
    (
        "adv-hard-3209",
        "🛡️🔥 Hard Minimax ≤6 (NYT 3,209 · CLAMP)",
        "nyt-3209",
        "minimax",
        True,
    ),
    (
        "greedy-3209",
        "😈 Absurdle Greedy ≤4 (NYT 3,209 · LAYER)",
        "nyt-3209",
        "greedy",
        False,
    ),
    ("bayes-3209", "🧠 Bayes Opponent Tracker (NYT 3,209)", "nyt-3209", "bayes", False),
    ("avg-2983", "📚 NYT Core 2,983 (no -ED · TARSE)", "nyt-2983", "avg", False),
    ("avg-2315", "🏆 Classic 2,315 Exact (TARSE · 3.416)", "orig-2315", "avg", False),
    ("avg-all", "📖 All 14,855 NYT Words (SALET)", ALL_GUESSES_DICT, "avg", False),
)
PRESETS_BY_KEY: dict[str, tuple[str, LiveStrategy, bool]] = {
    key: (dict_id, strat, hard) for key, _, dict_id, strat, hard in PRESET_OPTIONS
}

_SIMPLE_WORDLE_ACTIONS: dict[str, str] = {
    "trees": "trees",
    "undo": "undo",
    "reset": "reset",
    "new": "reset",
    "clear": "reset",
}


@dataclass(slots=True)
class WordleSession:
    dict_id: str = DEFAULT_DICT
    strategy: LiveStrategy = "avg"
    hard: bool = False
    starter: str = ""
    tree_meta: TreeMeta | None = None
    exact_tree: CompactTree | None = None
    exact_tree_turn: int = 0
    history: list[tuple[str, str]] = field(default_factory=list)
    belief: BayesBelief = field(default_factory=create_bayes_belief)
    initial_belief: BayesBelief = field(default_factory=create_bayes_belief)

    @property
    def solved(self) -> bool:
        return bool(self.history and self.history[-1][1] == ALL_GREEN)


@dataclass(frozen=True, slots=True)
class EvaluatedBoard:
    candidates: tuple[str, ...]
    on_tree: bool
    recommended: str
    subtree_stats: SubtreeStats | None
    live_suggestions: tuple[LiveSuggestion, ...]
    solved: bool
    exact_cached: bool = False


def coerce_live_strategy(value: object, fallback: LiveStrategy) -> LiveStrategy:
    if isinstance(value, str):
        mapped = STRATEGY_ALIASES.get(value)
        if mapped is not None:
            return mapped
    return fallback


def _rank_session_guesses(
    bank: WordleBank, session: WordleSession, candidates: list[str]
) -> list[LiveSuggestion]:
    allowed = (
        filter_hard_allowed(bank.valid_guesses(), session.history)
        if session.hard
        else bank.valid_guesses()
    )
    return rank_live_guesses(
        candidates,
        allowed,
        limit=5,
        strategy=session.strategy,
        bayes_weights=bayes_posterior(session.belief),
        remaining_guesses=max(1, 6 - len(session.history)),
    )


def _trace_session_state(
    bank: WordleBank, session: WordleSession
) -> tuple[list[str], CompactTree | None, bool]:
    candidates: list[str] = list(bank.words_for(session.dict_id))
    node: CompactTree | None = None
    using_exact_cache = False
    if session.tree_meta is not None:
        node = bank.load_tree(session.tree_meta.file)
    elif session.exact_tree is not None and session.exact_tree_turn == 0:
        node, using_exact_cache = session.exact_tree, True
    for turn_idx, (guess, pat) in enumerate(session.history):
        if (
            node is None
            and session.exact_tree is not None
            and turn_idx == session.exact_tree_turn
        ):
            node, using_exact_cache = session.exact_tree, True
        candidates = filter_candidates(candidates, guess, pat)
        if node is not None:
            if tree_guess(node) == guess:
                node = None if pat == ALL_GREEN else tree_step(node, pat)
            else:
                node, using_exact_cache = None, False
    if (
        node is None
        and session.exact_tree is not None
        and len(session.history) == session.exact_tree_turn
    ):
        node, using_exact_cache = session.exact_tree, True
    return candidates, node, using_exact_cache


def _solve_off_tree_exact(
    bank: WordleBank, session: WordleSession, candidates: list[str]
) -> CompactTree | None:
    if session.strategy != "avg" or not bank.supports_exact(session.dict_id):
        return None
    exact_res = None
    if not session.history and session.starter:
        if not session.hard or session.dict_id == "orig-2315":
            exact_res = bank.solve_exact_starter(
                session.dict_id, session.starter, hard=session.hard, max_depth=6
            )
    else:
        subset_cap = 250 if session.hard else 500
        if len(candidates) <= subset_cap:
            exact_res = bank.solve_exact_subset(
                session.dict_id,
                candidates,
                session.history,
                hard=session.hard,
                max_depth=max(2, 6 - len(session.history)),
            )
    if exact_res is None:
        return None
    session.exact_tree = exact_res.tree
    session.exact_tree_turn = len(session.history)
    return exact_res.tree


def evaluate_session(bank: WordleBank, session: WordleSession) -> EvaluatedBoard:
    candidates, node, using_exact_cache = _trace_session_state(bank, session)
    solved = bool(session.history and session.history[-1][1] == ALL_GREEN)
    if solved or not candidates:
        return EvaluatedBoard(
            candidates=tuple(candidates),
            on_tree=node is not None,
            recommended="",
            subtree_stats=None,
            live_suggestions=(),
            solved=solved,
            exact_cached=using_exact_cache,
        )
    if len(candidates) == 1:
        only = candidates[0]
        return EvaluatedBoard(
            candidates=(only,),
            on_tree=node is not None,
            recommended=only,
            subtree_stats=SubtreeStats(
                words=1,
                total=1,
                avg=1.0,
                max_depth=1,
                worst_count=1,
                colorings=1,
                worst_patterns=frozenset({ALL_GREEN}),
            ),
            live_suggestions=(LiveSuggestion(only, 0.0, 1.0, 1, 1, True),),
            solved=False,
            exact_cached=using_exact_cache,
        )

    if node is None:
        exact_node = _solve_off_tree_exact(bank, session, candidates)
        if exact_node is not None:
            node, using_exact_cache = exact_node, True

    if node is not None:
        live = (
            _rank_session_guesses(bank, session, candidates)
            if len(candidates) <= 25
            else []
        )
        return EvaluatedBoard(
            candidates=tuple(candidates),
            on_tree=True,
            recommended=tree_guess(node),
            subtree_stats=compute_subtree_stats(node, candidates),
            live_suggestions=tuple(live),
            solved=False,
            exact_cached=using_exact_cache,
        )
    live = _rank_session_guesses(bank, session, candidates)
    return EvaluatedBoard(
        candidates=tuple(candidates),
        on_tree=False,
        recommended=live[0].guess if live else candidates[0],
        subtree_stats=None,
        live_suggestions=tuple(live),
        solved=False,
        exact_cached=False,
    )


def validate_step(
    bank: WordleBank,
    session: WordleSession,
    guess: str,
) -> tuple[str, str | None]:
    word = guess.strip().lower()
    if len(word) != 5 or not (word.isascii() and word.isalpha()):
        return word, "Guess must be a 5-letter English word."
    if not bank.is_valid_guess(word):
        return word, f"`{word.upper()}` is not in the NYT 14,855 valid guess list."
    if session.hard:
        for prev_g, prev_p in session.history:
            if not hard_compatible(word, prev_g, prev_p):
                tiles = format_pattern_emoji(prev_p)
                return (
                    word,
                    f"`{word.upper()}` breaks NYT Hard Mode "
                    f"(conflicts with `{prev_g.upper()}` {tiles}).",
                )
    return word, None


def apply_step(
    bank: WordleBank,
    session: WordleSession,
    guess: str,
    pattern: str,
) -> str | None:
    word, err = validate_step(bank, session, guess)
    if err is not None:
        return err
    if session.strategy == "bayes":
        cur_cands: list[str] = list(bank.words_for(session.dict_id))
        for g, p in session.history:
            cur_cands = filter_candidates(cur_cands, g, p)
        session.belief = update_bayes_belief(session.belief, cur_cands, word, pattern)
    session.history.append((word, pattern))
    return None


def undo_step(bank: WordleBank, session: WordleSession) -> bool:
    if not session.history:
        return False
    session.history.pop()
    if (
        session.exact_tree is not None
        and len(session.history) < session.exact_tree_turn
    ):
        session.exact_tree = None
        session.exact_tree_turn = 0
    if session.strategy == "bayes":
        belief = session.initial_belief
        cur_cands: list[str] = list(bank.words_for(session.dict_id))
        for g, p in session.history:
            belief = update_bayes_belief(belief, cur_cands, g, p)
            cur_cands = filter_candidates(cur_cands, g, p)
        session.belief = belief
    return True


def _render_history_lines(bank: WordleBank, session: WordleSession) -> list[str]:
    if not session.history:
        return []
    lines = [""]
    running: list[str] = list(bank.words_for(session.dict_id))
    history_lines: list[str] = []
    for idx, (g, p) in enumerate(session.history, start=1):
        running = filter_candidates(running, g, p)
        suffix = "🎉" if p == ALL_GREEN else f"→ `{len(running):,}` left"
        history_lines.append(
            f"`{idx}.` **`{g.upper()}`** {format_pattern_emoji(p)} {suffix}"
        )
    if len(history_lines) > MAX_VISIBLE_HISTORY:
        hidden = len(history_lines) - MAX_VISIBLE_HISTORY
        lines.append(f"-# … ({hidden} earlier turns hidden)")
        history_lines = history_lines[-MAX_VISIBLE_HISTORY:]
    lines.extend(history_lines)
    return lines


def _render_recommendation_lines(
    session: WordleSession, board: EvaluatedBoard
) -> list[str]:
    if board.solved:
        win_word = session.history[-1][0].upper()
        return [f"🎉 **Solved in {len(session.history)}!** Answer: **`{win_word}`**"]
    if not board.candidates:
        return [
            "⚠️ **0 matching words** in this dictionary. Double-check your tiles, "
            "hit **Undo**, or switch to **All 14,855 NYT Words**."
        ]
    if len(board.candidates) == 1:
        return [f"✅ **Only 1 candidate left:** **`{board.candidates[0].upper()}`**"]

    lines = [
        f"👉 **Best next guess:** **`{board.recommended.upper()}`** "
        f"(`{len(board.candidates):,}` candidates left)"
    ]
    if board.subtree_stats is not None:
        st = board.subtree_stats
        lines.append(
            f"-# Exact subtree: avg **{st.avg:.3f}** · max **{st.max_depth}** · "
            f"worst-case **{st.worst_count}** in {st.max_depth}"
        )
    elif board.live_suggestions:
        top = board.live_suggestions[0]
        lines.append(
            f"-# Live score: entropy **{top.entropy:.2f}** bits · "
            f"E[rem] **{top.expected_remaining:.2f}** · "
            f"max bucket **{top.max_bucket}**"
        )
    alts = [s for s in board.live_suggestions if s.guess != board.recommended][:4]
    if alts:
        alt_text = ", ".join(
            f"`{s.guess.upper()}`{'*' if s.in_candidates else ''} "
            f"(H={s.entropy:.2f}, max={s.max_bucket})"
            for s in alts
        )
        lines.append(f"**Alternatives:** {alt_text}")
    if len(board.candidates) <= MAX_INLINE_WORDS:
        words_list = ", ".join(f"`{w.upper()}`" for w in board.candidates)
        lines.append(f"**Candidates:** {words_list}")
    return lines


def render_board_text(
    bank: WordleBank, session: WordleSession, board: EvaluatedBoard
) -> str:
    dict_meta = bank.dictionaries[session.dict_id]
    strat_name = STRATEGY_LABELS[session.strategy]
    hard_tag = " · Hard Mode" if session.hard else ""
    engine_tag = (
        "🌲 Exact tree (cached)"
        if board.on_tree and board.exact_cached
        else ("🌲 Optimal tree" if board.on_tree else "⚡ Live solver")
    )
    lines: list[str] = [
        f"## 🟩 Wordle Solver · {strat_name}{hard_tag}",
        f"-# {dict_meta.label} ({dict_meta.words:,} words) · {engine_tag}",
        *_render_history_lines(bank, session),
        "",
        *_render_recommendation_lines(session, board),
    ]
    if session.strategy == "bayes":
        post = bayes_posterior(session.belief)
        parts = [f"{h} `{post[h] * 100:.0f}%`" for h in ADVERSARY_HYPOTHESES]
        lines.append(
            f"-# 🧠 Opponent posterior ({session.belief.turns} turns): "
            + " · ".join(parts)
        )
    if not board.solved and board.candidates:
        lines.append(
            "-# Reply `?wordle 01200` / `?wordle bygyb` / `?wordle ⬛🟨🟩⬛⬛` "
            "or click **Enter Feedback** below."
        )
    rendered = "\n".join(lines)
    return (
        rendered[: MAX_BOARD_CHARS - 1] + "…"
        if len(rendered) > MAX_BOARD_CHARS
        else rendered
    )


def format_trees_summary(bank: WordleBank, dict_id: str) -> str:
    dict_meta = bank.dictionaries[dict_id]
    updated = f" · Updated `{bank.updated_at[:10]}`" if bank.updated_at else ""
    lines = [
        f"## 🌲 Verified Optimal Trees · {dict_meta.label}",
        f"-# Snapshot `{bank.as_of}`{updated} · {len(bank.trees)} total trees",
    ]
    groups: tuple[tuple[LiveStrategy, bool, str], ...] = (
        ("avg", False, "Fastest Average (Normal)"),
        ("minimax", False, "Strict Minimax (Normal)"),
        ("avg", True, "Fastest Average (Hard Mode)"),
        ("minimax", True, "Strict Minimax (Hard Mode)"),
        ("greedy", False, "Greedy 4-Guess Absurdle"),
    )
    for strat, hard, heading in groups:
        trees = bank.trees_matching(dict_id, strat, hard=hard)
        if not trees:
            continue
        items = ", ".join(
            f"`{t.word.upper()}` ({t.avg:.3f} avg / max {t.max_depth})"
            for t in trees[:5]
        )
        lines.append(f"**{heading}:** {items}")
    lines.append(
        "-# Start any tree with `?wordle [avg|adv|hard|greedy|bayes] "
        "[core|all] [starter]`."
    )
    return "\n".join(lines)


@dataclass(slots=True)
class _ParsedTokens:
    dict_id: str | None = None
    strategy: LiveStrategy | None = None
    hard: bool | None = None
    starter: str = ""
    steps: list[tuple[str | None, str]] = field(default_factory=list)


def _consume_token(
    bank: WordleBank, tokens: list[str], idx: int, parsed: _ParsedTokens
) -> int | None:
    tok = tokens[idx]
    low = tok.casefold()
    next_idx: int | None = None
    if low in {"hard", "hardmode"}:
        parsed.hard = True
        next_idx = idx + 1
    elif low in {"normal", "easy"}:
        parsed.hard = False
        next_idx = idx + 1
    elif low in STRATEGY_ALIASES:
        parsed.strategy = STRATEGY_ALIASES[low]
        next_idx = idx + 1
    elif low in DICT_ALIASES:
        parsed.dict_id = DICT_ALIASES[low]
        next_idx = idx + 1
    elif (pat_here := parse_pattern(tok)) is not None:
        parsed.steps.append((None, pat_here))
        next_idx = idx + 1
    elif len(low) == 5 and low.isascii() and low.isalpha():
        if (
            idx + 1 < len(tokens)
            and (next_pat := parse_pattern(tokens[idx + 1])) is not None
        ):
            parsed.steps.append((low, next_pat))
            next_idx = idx + 2
        elif bank.is_valid_guess(low):
            parsed.starter = low
            next_idx = idx + 1
    return next_idx


def parse_wordle_args(
    bank: WordleBank,
    raw: str,
    existing: WordleSession | None,
) -> tuple[str, dict[str, object]]:
    """Parse `?wordle ...` into an action ('show'|'trees'|'undo'|'reset'|'step')."""
    tokens = raw.strip().split()
    if not tokens:
        return "show", {}
    simple = _SIMPLE_WORDLE_ACTIONS.get(tokens[0].casefold())
    if simple is not None:
        return simple, {}
    if (single_pat := parse_pattern("".join(tokens))) is not None:
        return "step", {"steps": [(None, single_pat)]}

    parsed = _ParsedTokens()
    i = 0
    while i < len(tokens):
        nxt = _consume_token(bank, tokens, i, parsed)
        if nxt is None:
            return "error", {
                "message": (
                    f"Could not understand `{tokens[i]}`.\n"
                    "Examples: `?wordle`, `?wordle 01200`, `?wordle tarse bygyb`, "
                    "`?wordle adv hard`, `?wordle greedy`, `?wordle trees`."
                )
            }
        i = nxt
    return "run", {
        "dict_id": parsed.dict_id,
        "strategy": parsed.strategy,
        "hard": parsed.hard,
        "starter": parsed.starter,
        "steps": parsed.steps,
        "has_config": any(
            x is not None for x in (parsed.dict_id, parsed.strategy, parsed.hard)
        )
        or bool(parsed.starter),
        "had_existing": existing is not None,
    }
