"""Discord Cog for the NYT Wordle & Absurdle optimal solver (?wordle)."""

from __future__ import annotations

import asyncio
import logging
from collections import OrderedDict

from discord.ext import commands

from friendbot import ui
from friendbot.limits import can_post
from friendbot.wordle_engine import (
    DEFAULT_DICT,
    BayesBelief,
    LiveStrategy,
    WordleBank,
    create_bayes_belief,
    default_bank,
)
from friendbot.wordle_format import (
    DICT_ALIASES,
    MAX_BOARD_CHARS,
    MAX_INLINE_WORDS,
    MAX_VISIBLE_HISTORY,
    PRESET_OPTIONS,
    PRESETS_BY_KEY,
    STRATEGY_ALIASES,
    STRATEGY_LABELS,
    EvaluatedBoard,
    WordleSession,
    apply_step,
    coerce_live_strategy,
    evaluate_session,
    format_trees_summary,
    parse_wordle_args,
    render_board_text,
    undo_step,
    validate_step,
)
from friendbot.wordle_protocols import CommandHandlerCog
from friendbot.wordle_views import (
    VIEW_TIMEOUT,
    WordleFeedbackModal,
    WordlePresetSelect,
    WordleView,
)

__all__ = [
    "DICT_ALIASES",
    "MAX_BOARD_CHARS",
    "MAX_INLINE_WORDS",
    "MAX_SESSIONS",
    "MAX_VISIBLE_HISTORY",
    "PRESETS_BY_KEY",
    "PRESET_OPTIONS",
    "STRATEGY_ALIASES",
    "STRATEGY_LABELS",
    "VIEW_TIMEOUT",
    "EvaluatedBoard",
    "Wordle",
    "WordleFeedbackModal",
    "WordlePresetSelect",
    "WordleSession",
    "WordleView",
    "apply_step",
    "evaluate_session",
    "parse_wordle_args",
    "render_board_text",
    "undo_step",
    "validate_step",
]

log = logging.getLogger(__name__)

MAX_SESSIONS = 128


def _extract_steps(raw: object) -> list[tuple[str | None, str]]:
    if not isinstance(raw, list):
        return []
    out: list[tuple[str | None, str]] = []
    for item in raw:
        if isinstance(item, tuple) and len(item) == 2:
            word = str(item[0]) if item[0] is not None else None
            out.append((word, str(item[1])))
    return out


class Wordle(commands.Cog):
    def __init__(self, bank: WordleBank | None = None) -> None:
        super().__init__()
        self.bank = bank or default_bank()
        self.capywordle: CommandHandlerCog | None = None
        self.wordle_analyse: CommandHandlerCog | None = None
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

    def can_post_channel(self, channel: object) -> bool:
        return can_post(channel)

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
        return format_trees_summary(self.bank, dict_id)

    async def _delegate_subcommand(
        self, ctx: commands.Context[commands.Bot], args: str
    ) -> bool:
        parts = args.strip().split(maxsplit=1)
        if not parts:
            return False
        head = parts[0].casefold()
        rest = parts[1] if len(parts) > 1 else ""
        if head == "play" and self.capywordle is not None:
            await self.capywordle.handle_command(ctx, args=rest)
            return True
        if head in {"analyse", "analyze"} and self.wordle_analyse is not None:
            await self.wordle_analyse.handle_command(ctx, args=rest)
            return True
        return False

    async def _apply_steps(
        self,
        ctx: commands.Context[commands.Bot],
        session: WordleSession,
        steps: list[tuple[str | None, str]],
    ) -> bool:
        for maybe_word, pat in steps:
            board_now = await asyncio.to_thread(evaluate_session, self.bank, session)
            guess = maybe_word or board_now.recommended
            if not guess:
                await ui.show(
                    ctx,
                    ui.card("Start a new game with `?wordle reset` first!", ui.ART),
                )
                return False
            err = apply_step(self.bank, session, guess, pat)
            if err is not None:
                await ui.show(ctx, ui.card(err, ui.ART))
                return False
        return True

    def _prepare_run_session(
        self,
        key: tuple[int, int],
        existing: WordleSession | None,
        data: dict[str, object],
        steps: list[tuple[str | None, str]],
    ) -> WordleSession:
        if not bool(data["has_config"]) and existing is not None:
            return existing
        dict_id = str(
            data["dict_id"]
            or (existing.dict_id if existing is not None else DEFAULT_DICT)
        )
        fallback_strat: LiveStrategy = (
            existing.strategy if existing is not None else "avg"
        )
        strategy = coerce_live_strategy(data["strategy"], fallback_strat)
        hard_val = data["hard"]
        hard = (
            bool(hard_val)
            if hard_val is not None
            else (existing.hard if existing is not None else False)
        )
        starter = str(data["starter"] or "")
        session = self.new_session(
            dict_id=dict_id, strategy=strategy, hard=hard, starter=starter
        )
        if not starter and steps and steps[0][0]:
            matched = self.bank.pick_tree(
                dict_id, strategy, hard=hard, starter=steps[0][0]
            )
            if matched is not None:
                session.tree_meta = matched
                session.starter = steps[0][0]
        self.save_session(key, session)
        return session

    async def _resolve_action_session(
        self,
        ctx: commands.Context[commands.Bot],
        key: tuple[int, int],
        existing: WordleSession | None,
        action: str,
        data: dict[str, object],
    ) -> WordleSession | None:
        if action == "undo":
            async with self.lock_for(key):
                cur = self.get_session(key)
                if cur is None or not undo_step(self.bank, cur):
                    await ui.show(ctx, ui.card("No Wordle turns to undo yet.", ui.ART))
                    return None
                return cur
        if action == "reset":
            session = self.reset_session(existing)
            self.save_session(key, session)
            return session
        if action == "show":
            session = existing or self.new_session()
            self.save_session(key, session)
            return session
        steps = _extract_steps(data.get("steps"))
        if action == "step":
            session = existing or self.new_session()
            self.save_session(key, session)
        else:
            session = self._prepare_run_session(key, existing, data, steps)
        ok = await self._apply_steps(ctx, session, steps)
        return session if ok else None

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
        if await self._delegate_subcommand(ctx, args):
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
        session = await self._resolve_action_session(ctx, key, existing, action, data)
        if session is None:
            return
        async with ctx.typing():
            board = await asyncio.to_thread(evaluate_session, self.bank, session)
        content = render_board_text(self.bank, session, board)
        view = WordleView(self, key, ctx.author.id, board.recommended)
        sent = await ctx.reply(content=content, view=view, allowed_mentions=ui.NONE)
        view.message = sent
