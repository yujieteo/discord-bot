"""Interactive Capybara-themed Adversarial Wordle Discord game.

Anyone in a channel (or solo in DMs) can play against an honest dodging
capybara (Absurdle-style) or Classic fixed-word mode, toggle Normal vs. Hard
Mode right on the board, and ask Grandpa Capy for human-friendly strategy
clues or everyday-word hints.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import random
from collections import OrderedDict

import discord
from discord.ext import commands

from friendbot import capywordle_text as cw_text
from friendbot import ui
from friendbot.capywordle_engine import (
    CapyWordleGame,
    build_capy_hint,
    create_game,
    submit_guess,
)
from friendbot.capywordle_views import (
    VIEW_TIMEOUT,
    CapyGuessModal,
    CapyHintView,
    CapyWordleView,
)
from friendbot.limits import can_post
from friendbot.quip_judge import name_of
from friendbot.wordle_engine import DEFAULT_DICT, WordleBank, default_bank
from friendbot.wordle_protocols import WordleAnalyseCog

__all__ = [
    "CAPYWORDLE_MODE_OPTIONS",
    "MAX_GAMES",
    "VIEW_TIMEOUT",
    "CapyGuessModal",
    "CapyHintView",
    "CapyWordle",
    "CapyWordleView",
    "parse_capywordle_args",
]

log = logging.getLogger(__name__)

MAX_GAMES = 256

CAPYWORDLE_MODE_OPTIONS: tuple[tuple[str, str, bool, bool], ...] = (
    ("adv-normal", "😈 Adversarial · Normal Mode (default)", True, False),
    ("adv-hard", "😈🔥 Adversarial · Hard Mode", True, True),
    ("classic-normal", "🌿 Classic · Normal Mode", False, False),
    ("classic-hard", "🌿🔥 Classic · Hard Mode", False, True),
)

_MODE_FLAGS: dict[str, tuple[str, bool]] = {
    **dict.fromkeys(("hard", "hardmode", "h"), ("hard", True)),
    **dict.fromkeys(("normal", "norm", "easy", "n"), ("hard", False)),
    **dict.fromkeys(("adv", "adversarial", "absurdle", "evil", "dodge"), ("adv", True)),
    **dict.fromkeys(("classic", "regular", "standard", "fair"), ("adv", False)),
    **dict.fromkeys(("new", "reset", "restart", "start"), ("force_new", True)),
}
_ACTION_TOKENS: dict[str, str] = {
    **dict.fromkeys(("hint", "clue", "clues", "tips"), "hint"),
    **dict.fromkeys(("stronghint", "strong", "wordhint", "words"), "strong_hint"),
    **dict.fromkeys(("guide", "help", "how", "howto", "rules", "strategy"), "guide"),
    **dict.fromkeys(("giveup", "forfeit", "quit", "stop", "surrender"), "giveup"),
    **dict.fromkeys(("share", "grid"), "share"),
}


def parse_capywordle_args(raw: str) -> tuple[str, dict[str, object]]:
    """Parse ``?capywordle`` / ``?cw`` arguments into an action + options."""
    tokens = raw.strip().split()
    if not tokens:
        return "show", {}

    flags: dict[str, bool | None] = {"adv": None, "hard": None, "force_new": False}
    guesses: list[str] = []
    action = ""

    for tok in tokens:
        low = tok.casefold()
        if low in _MODE_FLAGS:
            key, val = _MODE_FLAGS[low]
            flags[key] = val
        elif low in _ACTION_TOKENS:
            action = _ACTION_TOKENS[low]
        elif len(low) == 5 and low.isascii() and low.isalpha():
            guesses.append(low)
        else:
            return "error", {
                "message": (
                    f"capy tilted its head at `{tok}`.\n"
                    "Try `?cw` (play!), `?cw hard`, `?cw normal`, `?cw classic`, "
                    "`?cw crane` (guess), `?cw hint`, `?cw guide`, or `?cw new`."
                )
            }

    opts: dict[str, object] = {
        "adversarial": flags["adv"],
        "hard": flags["hard"],
        "force_new": bool(flags["force_new"]),
    }
    if action:
        return action, opts
    opts["guesses"] = guesses
    return "play", opts


class CapyWordle(commands.Cog):
    """Play Capybara-themed Adversarial Wordle with Normal/Hard toggles & hints."""

    def __init__(
        self,
        bank: WordleBank | None = None,
        rng: random.Random | None = None,
    ) -> None:
        super().__init__()
        self.bank = bank or default_bank()
        self.rng = rng or random.Random()
        self.wordle_analyse: WordleAnalyseCog | None = None
        self.games: OrderedDict[int, CapyWordleGame] = OrderedDict()
        self._locks: dict[int, asyncio.Lock] = {}
        self._board_messages: dict[int, discord.Message] = {}
        self._board_views: dict[int, CapyWordleView] = {}

    def _touch_game(self, channel_id: int) -> CapyWordleGame | None:
        game = self.games.get(channel_id)
        if game is not None:
            self.games.move_to_end(channel_id)
        return game

    def lock_for(self, channel_id: int) -> asyncio.Lock:
        lock = self._locks.get(channel_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[channel_id] = lock
        return lock

    def start_game(
        self,
        channel_id: int,
        *,
        adversarial: bool = True,
        hard: bool = False,
        started_by: str = "",
    ) -> CapyWordleGame:
        game = create_game(
            self.bank,
            adversarial=adversarial,
            hard=hard,
            dict_id=DEFAULT_DICT,
            started_by=started_by,
            rng=self.rng,
        )
        self.games[channel_id] = game
        self.games.move_to_end(channel_id)
        while len(self.games) > MAX_GAMES:
            oldest, _ = self.games.popitem(last=False)
            self._locks.pop(oldest, None)
            self._board_messages.pop(oldest, None)
            old_view = self._board_views.pop(oldest, None)
            if old_view is not None:
                old_view.stop()
        return game

    def track_board_view(self, channel_id: int, view: CapyWordleView) -> None:
        old_view = self._board_views.get(channel_id)
        if old_view is not None and old_view is not view:
            old_view.stop()
        self._board_views[channel_id] = view

    def clear_board_view(self, channel_id: int, view: CapyWordleView) -> None:
        if self._board_views.get(channel_id) is view:
            self._board_views.pop(channel_id, None)

    def track_board_message(
        self,
        channel_id: int,
        game: CapyWordleGame,
        msg: discord.Message,
        view: CapyWordleView | None = None,
    ) -> None:
        game.message_id = msg.id
        self._board_messages[channel_id] = msg
        if view is not None:
            self.track_board_view(channel_id, view)

    def _extract_reply_guess(self, message: discord.Message) -> tuple[int, str] | None:
        if message.author.bot or not can_post(message.channel):
            return None
        ref = message.reference
        if ref is None or ref.message_id is None:
            return None
        existing = self.games.get(message.channel.id)
        if existing is None or existing.over or existing.message_id != ref.message_id:
            return None
        raw = message.content.strip()
        if not raw or raw.startswith("?"):
            return None
        word = raw.lower()
        if len(word) != 5 or not (word.isascii() and word.isalpha()):
            return None
        return ref.message_id, word

    async def _publish_reply_board(
        self,
        message: discord.Message,
        channel_id: int,
        game: CapyWordleGame,
        content: str,
    ) -> None:
        view = CapyWordleView(self, channel_id, game)
        board_msg = self._board_messages.get(channel_id)
        if board_msg is not None and board_msg.id == game.message_id:
            try:
                await board_msg.edit(
                    content=content, view=view, allowed_mentions=ui.NONE
                )
                view.message = board_msg
                self.track_board_view(channel_id, view)
                with contextlib.suppress(discord.HTTPException):
                    await message.add_reaction("🍊" if game.won else "🦫")
                return
            except discord.HTTPException:
                pass
        with contextlib.suppress(discord.HTTPException):
            sent = await message.reply(
                content=content, view=view, allowed_mentions=ui.NONE
            )
            view.message = sent
            self.track_board_message(channel_id, game, sent, view=view)

    @commands.Cog.listener("on_message")
    async def on_reply_guess(self, message: discord.Message) -> None:
        """Let players reply directly to the CapyWordle board with a 5-letter word."""
        extracted = self._extract_reply_guess(message)
        if extracted is None:
            return
        ref_id, word = extracted
        channel_id = message.channel.id

        async with self.lock_for(channel_id):
            game = self._touch_game(channel_id)
            if game is None or game.over or game.message_id != ref_id:
                return
            prev_rem = len(game.candidates)
            turn, err = await asyncio.to_thread(
                submit_guess,
                self.bank,
                game,
                word,
                author_name=name_of(message.author),
                author_id=message.author.id,
            )
            if err is not None or turn is None:
                with contextlib.suppress(discord.HTTPException):
                    await message.reply(
                        f"🦫 {err or 'Invalid guess.'}",
                        allowed_mentions=ui.NONE,
                        delete_after=12.0,
                    )
                return
            reaction = cw_text.turn_reaction(game, prev_rem, turn)
            content = cw_text.render_board(game, last_reaction=reaction)
            await self._publish_reply_board(message, channel_id, game, content)

    @commands.command(
        aliases=("cw", "playwordle", "absurdle", "cwordle"),
        usage="[guess | hard | classic | hint | guide | new]",
        brief="Play Capybara Adversarial Wordle with Normal/Hard toggles and hints.",
        help=(
            "Play Capybara Adversarial Wordle with Normal and Hard Mode toggles, "
            "everyday-word hints, and Grandpa Capy's strategy clues.\n"
            "Try: `?cw`, `?cw hard`, `?cw classic`, `?cw layer`, `?cw hint`, "
            "`?cw guide`, or `?cw new`."
        ),
    )
    async def capywordle(
        self, ctx: commands.Context[commands.Bot], *, args: str = ""
    ) -> None:
        await self.handle_command(ctx, args=args)

    async def _send_board_reply(
        self,
        ctx: commands.Context[commands.Bot],
        channel_id: int,
        game: CapyWordleGame,
        *,
        last_reaction: str = "",
        notice: str = "",
    ) -> None:
        content = cw_text.render_board(game, last_reaction=last_reaction, notice=notice)
        view = CapyWordleView(self, channel_id, game)
        sent = await ctx.reply(content=content, view=view, allowed_mentions=ui.NONE)
        view.message = sent
        self.track_board_message(channel_id, game, sent, view=view)

    async def _handle_utility_action(
        self,
        ctx: commands.Context[commands.Bot],
        channel_id: int,
        game: CapyWordleGame | None,
        action: str,
        data: dict[str, object],
        who: str,
    ) -> None:
        adv = True if data["adversarial"] is None else bool(data["adversarial"])
        hard = bool(data["hard"]) if data["hard"] is not None else False
        if action == "guide":
            target = game or create_game(self.bank, adversarial=adv, hard=hard)
            await ctx.reply(
                content=cw_text.render_how_to_play(target), allowed_mentions=ui.NONE
            )
            return
        if action in {"hint", "strong_hint"}:
            if game is None or game.over:
                game = self.start_game(
                    channel_id, adversarial=adv, hard=hard, started_by=who
                )
            bundle = await asyncio.to_thread(build_capy_hint, self.bank, game)
            game.hints_used += 1
            await ctx.reply(
                content=cw_text.render_hint_card(
                    game, bundle, strong=(action == "strong_hint")
                ),
                allowed_mentions=ui.NONE,
            )
            return
        if action == "share":
            if game is None or not game.history:
                await ui.show(
                    ctx,
                    ui.card(
                        "🦫 No CapyWordle board to share yet — run `?cw`!", ui.CAPY
                    ),
                )
                return
            await ctx.reply(
                content=cw_text.render_share_grid(game), allowed_mentions=ui.NONE
            )
            return
        if game is None or game.over:
            await ui.show(
                ctx,
                ui.card(
                    "🦫 No active CapyWordle round here — run `?cw` to start!", ui.CAPY
                ),
            )
            return
        game.gave_up = True
        await self._send_board_reply(
            ctx, channel_id, game, notice=f"{who} waved the white yuzu flag."
        )

    def _resolve_play_game(
        self,
        channel_id: int,
        game: CapyWordleGame | None,
        data: dict[str, object],
        guesses: list[str],
        who: str,
    ) -> tuple[CapyWordleGame, str]:
        want_adv = data.get("adversarial")
        want_hard = data.get("hard")
        force_new = bool(data.get("force_new"))
        if game is None or force_new or (game.over and not guesses):
            adv = (
                bool(want_adv)
                if want_adv is not None
                else (game.adversarial if game is not None else True)
            )
            hard = (
                bool(want_hard)
                if want_hard is not None
                else (game.hard if game is not None else False)
            )
            return (
                self.start_game(channel_id, adversarial=adv, hard=hard, started_by=who),
                "",
            )
        if want_adv is not None and bool(want_adv) != game.adversarial:
            hard = bool(want_hard) if want_hard is not None else game.hard
            game = self.start_game(
                channel_id, adversarial=bool(want_adv), hard=hard, started_by=who
            )
            mode = "Adversarial" if game.adversarial else "Classic"
            return game, f"{who} switched to {mode} mode."
        if want_hard is not None and bool(want_hard) != game.hard:
            game.hard = bool(want_hard)
            notice = (
                f"🔥 {who} switched **Hard Mode ON**."
                if game.hard
                else f"🍊 {who} switched to **Normal Mode**."
            )
            return game, notice
        return game, ""

    async def handle_command(
        self, ctx: commands.Context[commands.Bot], *, args: str = ""
    ) -> None:
        channel_id = ctx.channel.id
        action, data = parse_capywordle_args(args)
        if action == "error":
            await ui.show(ctx, ui.card(str(data["message"]), ui.CAPY))
            return

        who = name_of(ctx.author)
        async with self.lock_for(channel_id):
            game = self._touch_game(channel_id)
            if action in {"guide", "hint", "strong_hint", "share", "giveup"}:
                await self._handle_utility_action(
                    ctx, channel_id, game, action, data, who
                )
                return

            guesses_raw = data.get("guesses", [])
            guesses: list[str] = (
                [str(g) for g in guesses_raw] if isinstance(guesses_raw, list) else []
            )
            game, notice = self._resolve_play_game(channel_id, game, data, guesses, who)
            last_reaction = ""
            for g in guesses:
                prev_rem = len(game.candidates)
                turn, err = await asyncio.to_thread(
                    submit_guess,
                    self.bank,
                    game,
                    g,
                    author_name=who,
                    author_id=ctx.author.id,
                )
                if err is not None or turn is None:
                    await ui.show(
                        ctx, ui.card(f"🦫 {err or 'Invalid guess.'}", ui.CAPY)
                    )
                    return
                last_reaction = cw_text.turn_reaction(game, prev_rem, turn)
            await self._send_board_reply(
                ctx, channel_id, game, last_reaction=last_reaction, notice=notice
            )
