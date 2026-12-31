import asyncio
import contextlib
import logging
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, override

import discord
from discord.ext import commands

from friendbot import ui

if TYPE_CHECKING:
    from friendbot.capywordle import CapyWordle
    from friendbot.wordle_analyse import WordleAnalyse
from friendbot.limits import can_post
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
    default_bank,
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

log = logging.getLogger(__name__)

MAX_SESSIONS = 128
MAX_INLINE_WORDS = 16
MAX_VISIBLE_HISTORY = 12
MAX_BOARD_CHARS = 1950
VIEW_TIMEOUT = 900.0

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


def evaluate_session(bank: WordleBank, session: WordleSession) -> EvaluatedBoard:
    candidates: list[str] = list(bank.words_for(session.dict_id))
    node: CompactTree | None = None
    using_exact_cache = False
    if session.tree_meta is not None:
        node = bank.load_tree(session.tree_meta.file)
    elif session.exact_tree is not None and session.exact_tree_turn == 0:
        node = session.exact_tree
        using_exact_cache = True
    for turn_idx, (guess, pat) in enumerate(session.history):
        if (
            node is None
            and session.exact_tree is not None
            and turn_idx == session.exact_tree_turn
        ):
            node = session.exact_tree
            using_exact_cache = True
        candidates = filter_candidates(candidates, guess, pat)
        if node is not None:
            if tree_guess(node) == guess:
                node = None if pat == ALL_GREEN else tree_step(node, pat)
            else:
                node = None
                using_exact_cache = False
    if (
        node is None
        and session.exact_tree is not None
        and len(session.history) == session.exact_tree_turn
    ):
        node = session.exact_tree
        using_exact_cache = True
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
            live_suggestions=(
                LiveSuggestion(
                    guess=only,
                    entropy=0.0,
                    expected_remaining=1.0,
                    buckets=1,
                    max_bucket=1,
                    in_candidates=True,
                ),
            ),
            solved=False,
            exact_cached=using_exact_cache,
        )

    # On-demand exact minisum solver + persistent cache for off-tree avg states!
    if (
        node is None
        and session.strategy == "avg"
        and bank.supports_exact(session.dict_id)
    ):
        exact_res = None
        if not session.history and session.starter:
            if not session.hard or session.dict_id == "orig-2315":
                exact_res = bank.solve_exact_starter(
                    session.dict_id,
                    session.starter,
                    hard=session.hard,
                    max_depth=6,
                )
        else:
            subset_cap = 250 if session.hard else 500
            if len(candidates) <= subset_cap:
                rem_d = max(2, 6 - len(session.history))
                exact_res = bank.solve_exact_subset(
                    session.dict_id,
                    candidates,
                    session.history,
                    hard=session.hard,
                    max_depth=rem_d,
                )
        if exact_res is not None:
            session.exact_tree = exact_res.tree
            session.exact_tree_turn = len(session.history)
            node = exact_res.tree
            using_exact_cache = True

    if node is not None:
        rec = tree_guess(node)
        stats = compute_subtree_stats(node, candidates)
        live = (
            _rank_session_guesses(bank, session, candidates)
            if len(candidates) <= 25
            else []
        )
        return EvaluatedBoard(
            candidates=tuple(candidates),
            on_tree=True,
            recommended=rec,
            subtree_stats=stats,
            live_suggestions=tuple(live),
            solved=False,
            exact_cached=using_exact_cache,
        )
    live = _rank_session_guesses(bank, session, candidates)
    rec = live[0].guess if live else candidates[0]
    return EvaluatedBoard(
        candidates=tuple(candidates),
        on_tree=False,
        recommended=rec,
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
    ]
    if session.history:
        lines.append("")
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
    lines.append("")
    if board.solved:
        win_word = session.history[-1][0].upper()
        lines.append(
            f"🎉 **Solved in {len(session.history)}!** Answer: **`{win_word}`**"
        )
    elif not board.candidates:
        lines.append(
            "⚠️ **0 matching words** in this dictionary. Double-check your tiles, "
            "hit **Undo**, or switch to **All 14,855 NYT Words**."
        )
    elif len(board.candidates) == 1:
        lines.append(
            f"✅ **Only 1 candidate left:** **`{board.candidates[0].upper()}`**"
        )
    else:
        lines.append(
            f"👉 **Best next guess:** **`{board.recommended.upper()}`** "
            f"(`{len(board.candidates):,}` candidates left)"
        )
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
    if len(rendered) > MAX_BOARD_CHARS:
        return rendered[: MAX_BOARD_CHARS - 1] + "…"
    return rendered


def parse_wordle_args(
    bank: WordleBank,
    raw: str,
    existing: WordleSession | None,
) -> tuple[str, dict[str, object]]:
    """Parse `?wordle ...` into an action ('show'|'trees'|'undo'|'reset'|'step')."""
    tokens = raw.strip().split()
    if not tokens:
        return "show", {}
    first = tokens[0].casefold()
    if first == "trees":
        return "trees", {}
    if first == "undo":
        return "undo", {}
    if first in {"reset", "new", "clear"}:
        return "reset", {}

    # Pure feedback pattern on active session: `?wordle 01200` / `⬛🟨🟩⬛⬛`
    joined = "".join(tokens)
    single_pat = parse_pattern(joined)
    if single_pat is not None:
        return "step", {"steps": [(None, single_pat)]}

    dict_id: str | None = None
    strategy: LiveStrategy | None = None
    hard: bool | None = None
    starter = ""
    steps: list[tuple[str | None, str]] = []

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        low = tok.casefold()
        if low in {"hard", "hardmode"}:
            hard = True
            i += 1
            continue
        if low in {"normal", "easy"}:
            hard = False
            i += 1
            continue
        if low in STRATEGY_ALIASES:
            strategy = STRATEGY_ALIASES[low]
            i += 1
            continue
        if low in DICT_ALIASES:
            dict_id = DICT_ALIASES[low]
            i += 1
            continue
        pat_here = parse_pattern(tok)
        if pat_here is not None:
            steps.append((None, pat_here))
            i += 1
            continue
        if len(low) == 5 and low.isascii() and low.isalpha():
            if i + 1 < len(tokens):
                next_pat = parse_pattern(tokens[i + 1])
                if next_pat is not None:
                    steps.append((low, next_pat))
                    i += 2
                    continue
            if bank.is_valid_guess(low):
                starter = low
                i += 1
                continue
        return "error", {
            "message": (
                f"Could not understand `{tok}`.\n"
                "Examples: `?wordle`, `?wordle 01200`, `?wordle tarse bygyb`, "
                "`?wordle adv hard`, `?wordle greedy`, `?wordle trees`."
            )
        }
    return "run", {
        "dict_id": dict_id,
        "strategy": strategy,
        "hard": hard,
        "starter": starter,
        "steps": steps,
        "has_config": any(x is not None for x in (dict_id, strategy, hard))
        or bool(starter),
        "had_existing": existing is not None,
    }


async def _safe_ephemeral(interaction: discord.Interaction, text: str) -> None:
    with contextlib.suppress(discord.HTTPException):
        if interaction.response.is_done():
            await interaction.followup.send(
                text, ephemeral=True, allowed_mentions=ui.NONE
            )
        else:
            await interaction.response.send_message(
                text, ephemeral=True, allowed_mentions=ui.NONE
            )


async def _safe_defer_update(interaction: discord.Interaction) -> bool:
    if interaction.response.is_done():
        return True
    try:
        await interaction.response.defer()
        return True
    except discord.HTTPException:
        return False


async def _safe_send_modal(
    interaction: discord.Interaction, modal: discord.ui.Modal
) -> None:
    with contextlib.suppress(discord.HTTPException):
        await interaction.response.send_modal(modal)


async def _safe_edit_board(
    interaction: discord.Interaction,
    *,
    content: str,
    view: "WordleView",
) -> None:
    try:
        if interaction.response.is_done():
            edited = await interaction.edit_original_response(
                content=content, view=view, allowed_mentions=ui.NONE
            )
            view.message = interaction.message or edited
        else:
            await interaction.response.edit_message(
                content=content, view=view, allowed_mentions=ui.NONE
            )
            if interaction.message is not None:
                view.message = interaction.message
        return
    except discord.HTTPException:
        pass
    msg = interaction.message
    if msg is not None:
        with contextlib.suppress(discord.HTTPException):
            await msg.edit(content=content, view=view, allowed_mentions=ui.NONE)
            view.message = msg


class WordleFeedbackModal(discord.ui.Modal, title="Wordle Feedback"):
    guess_input: discord.ui.TextInput["WordleFeedbackModal"] = discord.ui.TextInput(
        label="5-letter guess",
        placeholder="TARSE",
        min_length=5,
        max_length=5,
    )
    pattern_input: discord.ui.TextInput["WordleFeedbackModal"] = discord.ui.TextInput(
        label="Feedback (01200, bygyb, or ⬛🟨🟩⬛⬛)",
        placeholder="0=grey · 1=yellow · 2=green (e.g. 01200 or bygyb)",
        min_length=5,
        max_length=20,
    )

    def __init__(
        self,
        cog: "Wordle",
        key: tuple[int, int],
        recommended: str,
        parent_view: "WordleView | None" = None,
    ) -> None:
        super().__init__()
        self.cog = cog
        self.key = key
        self.parent_view = parent_view
        if recommended:
            self.guess_input.default = recommended.upper()

    @override
    async def on_submit(self, interaction: discord.Interaction) -> None:
        if not can_post(interaction.channel):
            await ui.deny_interaction(
                interaction, "Capyslop isn't enabled in this channel."
            )
            return
        pat = parse_pattern(self.pattern_input.value)
        if pat is None:
            await _safe_ephemeral(
                interaction,
                "Feedback must be 5 tiles using `0/1/2`, `b/y/g`, or `⬛/🟨/🟩`.",
            )
            return
        async with self.cog.lock_for(self.key):
            session = self.cog.get_session(self.key)
            if session is None:
                await _safe_ephemeral(
                    interaction,
                    "Session expired — start a new one with `?wordle`.",
                )
                return
            if session.solved:
                await _safe_ephemeral(
                    interaction,
                    "🎉 This board is already solved! Tap **New Game** or **Undo**.",
                )
                return
            _, err = validate_step(self.cog.bank, session, self.guess_input.value)
            if err is not None:
                await _safe_ephemeral(interaction, err)
                return
            if not await _safe_defer_update(interaction):
                return
            err = apply_step(self.cog.bank, session, self.guess_input.value, pat)
            if err is not None:
                await _safe_ephemeral(interaction, err)
                return
            board = await asyncio.to_thread(evaluate_session, self.cog.bank, session)
            content = render_board_text(self.cog.bank, session, board)
            view = WordleView(
                self.cog, self.key, interaction.user.id, board.recommended
            )
            if self.parent_view is not None:
                self.parent_view.stop()
            await _safe_edit_board(interaction, content=content, view=view)

    @override
    async def on_error(
        self, interaction: discord.Interaction, error: Exception, /
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            message="⚠️ Could not apply Wordle feedback — try again.",
        )


async def _require_board_owner(interaction: discord.Interaction, owner_id: int) -> bool:
    if not can_post(interaction.channel):
        return await ui.deny_interaction(
            interaction, "Capyslop isn't enabled in this channel."
        )
    if interaction.user.id != owner_id:
        return await ui.deny_interaction(
            interaction, "Start your own solver board with `?wordle`!"
        )
    return True


async def _edit_board_for_session(
    interaction: discord.Interaction,
    cog: "Wordle",
    key: tuple[int, int],
    owner_id: int,
    session: WordleSession,
    old_view: discord.ui.View | None,
) -> None:
    board = await asyncio.to_thread(evaluate_session, cog.bank, session)
    content = render_board_text(cog.bank, session, board)
    view = WordleView(cog, key, owner_id, board.recommended)
    if old_view is not None:
        old_view.stop()
    await _safe_edit_board(interaction, content=content, view=view)


class WordlePresetSelect(discord.ui.Select["WordleView"]):
    def __init__(self, cog: "Wordle", key: tuple[int, int], owner_id: int) -> None:
        options = [
            discord.SelectOption(label=label[:100], value=pkey)
            for pkey, label, _, _, _ in PRESET_OPTIONS
        ]
        super().__init__(placeholder="Switch mode / dictionary…", options=options)
        self.cog = cog
        self.key = key
        self.owner_id = owner_id

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        if not await _require_board_owner(interaction, self.owner_id):
            return
        chosen = PRESETS_BY_KEY.get(self.values[0]) if self.values else None
        if chosen is None:
            await _safe_ephemeral(
                interaction, "Could not switch preset — try picking one again."
            )
            return
        async with self.cog.lock_for(self.key):
            if not await _safe_defer_update(interaction):
                return
            dict_id, strategy, hard = chosen
            session = self.cog.new_session(
                dict_id=dict_id, strategy=strategy, hard=hard
            )
            self.cog.save_session(self.key, session)
            await _edit_board_for_session(
                interaction, self.cog, self.key, self.owner_id, session, self.view
            )


class WordleView(discord.ui.View):
    def __init__(
        self,
        cog: "Wordle",
        key: tuple[int, int],
        owner_id: int,
        recommended: str,
    ) -> None:
        super().__init__(timeout=VIEW_TIMEOUT)
        self.cog = cog
        self.key = key
        self.owner_id = owner_id
        self.recommended = recommended
        self.message: discord.Message | None = None
        self.add_item(WordlePresetSelect(cog, key, owner_id))

    @override
    async def on_error(
        self,
        interaction: discord.Interaction,
        error: Exception,
        item: discord.ui.Item["WordleView"],
        /,
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            item,
            message="⚠️ That Wordle action hit a snag — try again.",
        )

    @discord.ui.button(label="🟩 Enter Feedback", style=discord.ButtonStyle.primary)
    async def feedback_btn(
        self, interaction: discord.Interaction, _button: discord.ui.Button["WordleView"]
    ) -> None:
        if not await _require_board_owner(interaction, self.owner_id):
            return
        session = self.cog.get_session(self.key)
        if session is None:
            await _safe_ephemeral(
                interaction, "Session expired — start a new one with `?wordle`."
            )
            return
        if session.solved:
            await _safe_ephemeral(
                interaction,
                "🎉 This board is already solved! Tap **New Game** or **Undo**.",
            )
            return
        await _safe_send_modal(
            interaction,
            WordleFeedbackModal(self.cog, self.key, self.recommended, parent_view=self),
        )

    @discord.ui.button(label="↩️ Undo", style=discord.ButtonStyle.secondary)
    async def undo_btn(
        self, interaction: discord.Interaction, _button: discord.ui.Button["WordleView"]
    ) -> None:
        if not await _require_board_owner(interaction, self.owner_id):
            return
        async with self.cog.lock_for(self.key):
            session = self.cog.get_session(self.key)
            if session is None or not session.history:
                await _safe_ephemeral(interaction, "Nothing to undo yet.")
                return
            if not await _safe_defer_update(interaction):
                return
            undo_step(self.cog.bank, session)
            await _edit_board_for_session(
                interaction, self.cog, self.key, self.owner_id, session, self
            )

    @discord.ui.button(label="🔄 New Game", style=discord.ButtonStyle.secondary)
    async def reset_btn(
        self, interaction: discord.Interaction, _button: discord.ui.Button["WordleView"]
    ) -> None:
        if not await _require_board_owner(interaction, self.owner_id):
            return
        async with self.cog.lock_for(self.key):
            if not await _safe_defer_update(interaction):
                return
            old = self.cog.get_session(self.key)
            session = self.cog.reset_session(old)
            self.cog.save_session(self.key, session)
            await _edit_board_for_session(
                interaction, self.cog, self.key, self.owner_id, session, self
            )

    @override
    async def on_timeout(self) -> None:
        await ui.expire_view(self)


class Wordle(commands.Cog):
    def __init__(self, bank: WordleBank | None = None) -> None:
        super().__init__()
        self.bank = bank or default_bank()
        self.capywordle: CapyWordle | None = None
        self.wordle_analyse: WordleAnalyse | None = None
        self.sessions: OrderedDict[tuple[int, int], WordleSession] = OrderedDict()
        self._locks: dict[tuple[int, int], asyncio.Lock] = {}

    def get_session(self, key: tuple[int, int]) -> WordleSession | None:
        session = self.sessions.get(key)
        if session is not None:
            self.sessions.move_to_end(key)
        return session

    def lock_for(self, key: tuple[int, int]) -> asyncio.Lock:
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        return lock

    def new_session(
        self,
        *,
        dict_id: str = DEFAULT_DICT,
        strategy: LiveStrategy = "avg",
        hard: bool = False,
        starter: str = "",
        belief: BayesBelief | None = None,
    ) -> WordleSession:
        meta = self.bank.pick_tree(dict_id, strategy, hard=hard, starter=starter)
        start_belief = belief or create_bayes_belief()
        return WordleSession(
            dict_id=dict_id,
            strategy=strategy,
            hard=hard,
            starter=starter,
            tree_meta=meta,
            belief=start_belief,
            initial_belief=start_belief,
        )

    def reset_session(self, old: WordleSession | None) -> WordleSession:
        if old is None:
            return self.new_session()
        next_belief = (
            BayesBelief(
                log_l=dict(old.belief.log_l),
                turns=old.belief.turns,
                games=old.belief.games + 1,
            )
            if old.strategy == "bayes"
            else create_bayes_belief()
        )
        return self.new_session(
            dict_id=old.dict_id,
            strategy=old.strategy,
            hard=old.hard,
            starter=old.starter,
            belief=next_belief,
        )

    def save_session(self, key: tuple[int, int], session: WordleSession) -> None:
        self.sessions[key] = session
        self.sessions.move_to_end(key)
        while len(self.sessions) > MAX_SESSIONS:
            oldest, _ = self.sessions.popitem(last=False)
            self._locks.pop(oldest, None)

    def _trees_summary(self, dict_id: str) -> str:
        dict_meta = self.bank.dictionaries[dict_id]
        updated = (
            f" · Updated `{self.bank.updated_at[:10]}`" if self.bank.updated_at else ""
        )
        lines = [
            f"## 🌲 Verified Optimal Trees · {dict_meta.label}",
            f"-# Snapshot `{self.bank.as_of}`{updated} · "
            f"{len(self.bank.trees)} total trees",
        ]
        groups: tuple[tuple[LiveStrategy, bool, str], ...] = (
            ("avg", False, "Fastest Average (Normal)"),
            ("minimax", False, "Strict Minimax (Normal)"),
            ("avg", True, "Fastest Average (Hard Mode)"),
            ("minimax", True, "Strict Minimax (Hard Mode)"),
            ("greedy", False, "Greedy 4-Guess Absurdle"),
        )
        for strat, hard, heading in groups:
            trees = self.bank.trees_matching(dict_id, strat, hard=hard)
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

    @commands.command(
        aliases=("ws", "wsolve"),
        usage="[guess pattern | play | classic | adv | bayes | trees]",
        brief="Solve NYT Wordle and Absurdle with exact and Bellman trees.",
        help=(
            "Solve NYT 2026 Wordle and Absurdle with 115 exact and Bellman trees, "
            "an on-demand exact solver cache, and a Bayesian opponent tracker.\n"
            "Try: `?wordle`, `?wordle tarse 01200`, `?wordle classic`, "
            "`?wordle adv hard`, `?wordle greedy`, `?wordle trees`, or "
            "`?wordle play` (`?cw`) to play CapyWordle."
        ),
    )
    async def wordle(
        self, ctx: commands.Context[commands.Bot], *, args: str = ""
    ) -> None:
        parts = args.strip().split(maxsplit=1)
        if parts and parts[0].casefold() == "play" and self.capywordle is not None:
            rest = parts[1] if len(parts) > 1 else ""
            await self.capywordle.handle_command(ctx, args=rest)
            return
        if (
            parts
            and parts[0].casefold() in {"analyse", "analyze"}
            and self.wordle_analyse is not None
        ):
            rest = parts[1] if len(parts) > 1 else ""
            await self.wordle_analyse.handle_command(ctx, args=rest)
            return
        key = (ctx.channel.id, ctx.author.id)
        existing = self.get_session(key)
        action, data = parse_wordle_args(self.bank, args, existing)
        if action == "error":
            await ui.show(ctx, ui.card(str(data["message"]), ui.ART))
            return
        if action == "trees":
            dict_id = existing.dict_id if existing is not None else DEFAULT_DICT
            await ui.show(ctx, ui.card(self._trees_summary(dict_id), ui.ART))
            return
        if action == "undo":
            async with self.lock_for(key):
                existing = self.get_session(key)
                if existing is None or not undo_step(self.bank, existing):
                    await ui.show(ctx, ui.card("No Wordle turns to undo yet.", ui.ART))
                    return
                session = existing
        elif action == "reset":
            session = self.reset_session(existing)
            self.save_session(key, session)
        elif action == "show":
            session = existing or self.new_session()
            self.save_session(key, session)
        elif action == "step":
            session = existing or self.new_session()
            self.save_session(key, session)
            steps = data["steps"]
            assert isinstance(steps, list)
            for maybe_word, pat in steps:
                board_now = await asyncio.to_thread(
                    evaluate_session, self.bank, session
                )
                guess = maybe_word or board_now.recommended
                if not guess:
                    await ui.show(
                        ctx,
                        ui.card("Start a new game with `?wordle reset` first!", ui.ART),
                    )
                    return
                err = apply_step(self.bank, session, guess, pat)
                if err is not None:
                    await ui.show(ctx, ui.card(err, ui.ART))
                    return
        else:
            has_config = bool(data["has_config"])
            steps = data["steps"]
            assert isinstance(steps, list)
            if has_config or existing is None:
                dict_id = str(
                    data["dict_id"]
                    or (existing.dict_id if existing is not None else DEFAULT_DICT)
                )
                strategy_val = data["strategy"]
                strategy: LiveStrategy = (
                    strategy_val  # type: ignore[assignment]
                    if strategy_val is not None
                    else (existing.strategy if existing is not None else "avg")
                )
                hard_val = data["hard"]
                hard = (
                    bool(hard_val)
                    if hard_val is not None
                    else (existing.hard if existing is not None else False)
                )
                starter = str(data["starter"] or "")
                session = self.new_session(
                    dict_id=dict_id,
                    strategy=strategy,
                    hard=hard,
                    starter=starter,
                )
                if not starter and steps and steps[0][0]:
                    # Auto-pick verified tree matching the user's opening guess!
                    matched = self.bank.pick_tree(
                        dict_id, strategy, hard=hard, starter=steps[0][0]
                    )
                    if matched is not None:
                        session.tree_meta = matched
                        session.starter = steps[0][0]
                self.save_session(key, session)
            else:
                session = existing
            for maybe_word, pat in steps:
                board_now = await asyncio.to_thread(
                    evaluate_session, self.bank, session
                )
                guess = maybe_word or board_now.recommended
                if not guess:
                    await ui.show(
                        ctx,
                        ui.card("Start a new game with `?wordle reset` first!", ui.ART),
                    )
                    return
                err = apply_step(self.bank, session, guess, pat)
                if err is not None:
                    await ui.show(ctx, ui.card(err, ui.ART))
                    return

        async with ctx.typing():
            board = await asyncio.to_thread(evaluate_session, self.bank, session)
        content = render_board_text(self.bank, session, board)
        view = WordleView(self, key, ctx.author.id, board.recommended)
        sent = await ctx.reply(content=content, view=view, allowed_mentions=ui.NONE)
        view.message = sent
