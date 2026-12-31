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
from typing import Any, override

import discord
from discord.ext import commands

from friendbot import capywordle_text as cw_text
from friendbot import ui
from friendbot.capywordle_engine import (
    CapyHintBundle,
    CapyWordleGame,
    build_capy_hint,
    create_game,
    submit_guess,
)
from friendbot.limits import can_post
from friendbot.quip_judge import name_of
from friendbot.wordle_engine import DEFAULT_DICT, WordleBank, default_bank

log = logging.getLogger(__name__)

MAX_GAMES = 256
VIEW_TIMEOUT = 1200.0

CAPYWORDLE_MODE_OPTIONS: tuple[tuple[str, str, bool, bool], ...] = (
    ("adv-normal", "😈 Adversarial · Normal Mode (default)", True, False),
    ("adv-hard", "😈🔥 Adversarial · Hard Mode", True, True),
    ("classic-normal", "🌿 Classic · Normal Mode", False, False),
    ("classic-hard", "🌿🔥 Classic · Hard Mode", False, True),
)


async def _safe_ephemeral(
    interaction: discord.Interaction,
    text: str,
    *,
    view: discord.ui.View | None = None,
) -> None:
    kwargs: dict[str, object] = {
        "content": text,
        "ephemeral": True,
        "allowed_mentions": ui.NONE,
    }
    if view is not None:
        kwargs["view"] = view
    with contextlib.suppress(discord.HTTPException):
        if interaction.response.is_done():
            await interaction.followup.send(**kwargs)  # type: ignore[arg-type]
        else:
            await interaction.response.send_message(**kwargs)  # type: ignore[arg-type]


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
    view: CapyWordleView,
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


class CapyGuessModal(discord.ui.Modal, title="🦫 Guess a 5-Letter Word"):
    guess_input: discord.ui.TextInput[CapyGuessModal] = discord.ui.TextInput(
        label="Your 5-letter word",
        placeholder="e.g. LAYER, CRANE, CLAMP",
        min_length=5,
        max_length=5,
    )

    def __init__(
        self,
        cog: CapyWordle,
        channel_id: int,
        parent_view: CapyWordleView | None = None,
    ) -> None:
        super().__init__()
        self.cog = cog
        self.channel_id = channel_id
        self.parent_view = parent_view

    @override
    async def on_submit(self, interaction: discord.Interaction) -> None:
        if not can_post(interaction.channel):
            await ui.deny_interaction(
                interaction, "Capyslop isn't enabled in this channel."
            )
            return
        if not await _safe_defer_update(interaction):
            return
        async with self.cog.lock_for(self.channel_id):
            game = self.cog._touch_game(self.channel_id)
            if game is None:
                await _safe_ephemeral(
                    interaction,
                    "🦫 That pond dried up — start a new game with `?cw`!",
                )
                return
            prev_rem = len(game.candidates)
            turn, err = await asyncio.to_thread(
                submit_guess,
                self.cog.bank,
                game,
                self.guess_input.value,
                author_name=name_of(interaction.user),
                author_id=interaction.user.id,
            )
            if err is not None or turn is None:
                await _safe_ephemeral(interaction, f"🦫 {err or 'Invalid guess.'}")
                return
            reaction = cw_text.turn_reaction(game, prev_rem, turn)
            content = cw_text.render_board(game, last_reaction=reaction)
            view = CapyWordleView(self.cog, self.channel_id, game)
            if self.parent_view is not None:
                self.parent_view.stop()
            self.cog.track_board_view(self.channel_id, view)
            await _safe_edit_board(interaction, content=content, view=view)
            if view.message is not None:
                self.cog.track_board_message(
                    self.channel_id, game, view.message, view=view
                )

    @override
    async def on_error(
        self, interaction: discord.Interaction, error: Exception, /
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            message="⚠️ Capy dropped the tile — try guessing again!",
        )


class CapyHintView(discord.ui.View):
    """Ephemeral hint view letting players escalate to stronger hints or share."""

    def __init__(
        self,
        cog: CapyWordle,
        channel_id: int,
        game: CapyWordleGame,
        bundle: CapyHintBundle,
        *,
        strong: bool = False,
    ) -> None:
        super().__init__(timeout=300.0)
        self.cog = cog
        self.channel_id = channel_id
        self.game = game
        self.bundle = bundle
        self.strong = strong
        self._shared = False
        if strong or game.over or not bundle.suggestions:
            self.stronger_btn.disabled = True

    @discord.ui.button(
        label="🔍 Stronger Word Hints", style=discord.ButtonStyle.primary
    )
    async def stronger_btn(
        self,
        interaction: discord.Interaction,
        button: discord.ui.Button[CapyHintView],
    ) -> None:
        if not can_post(interaction.channel):
            return
        self.strong = True
        button.disabled = True
        text = cw_text.render_hint_card(self.game, self.bundle, strong=True)
        with contextlib.suppress(discord.HTTPException):
            await interaction.response.edit_message(
                content=text, view=self, allowed_mentions=ui.NONE
            )

    @discord.ui.button(
        label="📢 Share Hint in Chat", style=discord.ButtonStyle.secondary
    )
    async def share_btn(
        self,
        interaction: discord.Interaction,
        button: discord.ui.Button[CapyHintView],
    ) -> None:
        if not can_post(interaction.channel):
            return
        if self._shared:
            await _safe_ephemeral(interaction, "This hint has already been shared.")
            return
        self._shared = True
        button.disabled = True
        text = cw_text.render_hint_card(self.game, self.bundle, strong=self.strong)
        header = f"-# Shared by **{name_of(interaction.user)}**\n{text}"
        with contextlib.suppress(discord.HTTPException):
            await interaction.response.edit_message(view=self)
            await interaction.followup.send(
                header, ephemeral=False, allowed_mentions=ui.NONE
            )

    @override
    async def interaction_check(self, interaction: discord.Interaction, /) -> bool:
        if not can_post(interaction.channel):
            return await ui.deny_interaction(
                interaction, "Capyslop isn't enabled in this channel."
            )
        return True

    @override
    async def on_error(
        self,
        interaction: discord.Interaction,
        error: Exception,
        item: discord.ui.Item[CapyHintView],
        /,
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            item,
            message="⚠️ That CapyWordle hint button hit a ripple — try again!",
        )

    @override
    async def on_timeout(self) -> None:
        await ui.expire_view(self)


class CapyWordleView(discord.ui.View):
    """Interactive Discord buttons for a live CapyWordle board (open to all players)."""

    def __init__(self, cog: CapyWordle, channel_id: int, game: CapyWordleGame) -> None:
        super().__init__(timeout=VIEW_TIMEOUT)
        self.cog = cog
        self.channel_id = channel_id
        self.message: discord.Message | None = None

        # Row 0: Play & coaching actions
        guess_btn: discord.ui.Button[CapyWordleView] = discord.ui.Button(
            label="✏️ Guess Word",
            style=discord.ButtonStyle.primary,
            disabled=game.over,
            row=0,
        )
        guess_btn.callback = self._on_guess  # type: ignore[method-assign]
        self.add_item(guess_btn)

        hint_btn: discord.ui.Button[CapyWordleView] = discord.ui.Button(
            label="💡 Capy Hint",
            style=discord.ButtonStyle.success,
            disabled=game.over,
            row=0,
        )
        hint_btn.callback = self._on_hint  # type: ignore[method-assign]
        self.add_item(hint_btn)

        guide_btn: discord.ui.Button[CapyWordleView] = discord.ui.Button(
            label="📖 How to Beat Capy",
            style=discord.ButtonStyle.secondary,
            row=0,
        )
        guide_btn.callback = self._on_guide  # type: ignore[method-assign]
        self.add_item(guide_btn)

        # Row 1: Mode toggles & round controls
        hard_btn: discord.ui.Button[CapyWordleView] = discord.ui.Button(
            label="🔥 Hard Mode: ON" if game.hard else "🍊 Hard Mode: OFF",
            style=(
                discord.ButtonStyle.danger
                if game.hard
                else discord.ButtonStyle.secondary
            ),
            row=1,
        )
        hard_btn.callback = self._on_toggle_hard  # type: ignore[method-assign]
        self.add_item(hard_btn)

        adv_btn: discord.ui.Button[CapyWordleView] = discord.ui.Button(
            label="😈 Adversarial" if game.adversarial else "🌿 Classic",
            style=discord.ButtonStyle.secondary,
            row=1,
        )
        adv_btn.callback = self._on_toggle_adversarial  # type: ignore[method-assign]
        self.add_item(adv_btn)

        new_btn: discord.ui.Button[CapyWordleView] = discord.ui.Button(
            label="🔄 New Game",
            style=(
                discord.ButtonStyle.primary
                if game.over
                else discord.ButtonStyle.secondary
            ),
            row=1,
        )
        new_btn.callback = self._on_new_game  # type: ignore[method-assign]
        self.add_item(new_btn)

        if game.over:
            share_btn: discord.ui.Button[CapyWordleView] = discord.ui.Button(
                label="📋 Share Result",
                style=discord.ButtonStyle.success,
                row=1,
            )
            share_btn.callback = self._on_share  # type: ignore[method-assign]
            self.add_item(share_btn)
            if game.history and cog.wordle_analyse is not None:
                analyse_btn: discord.ui.Button[CapyWordleView] = discord.ui.Button(
                    label="📊 Analyse Game",
                    style=discord.ButtonStyle.primary,
                    row=0,
                )
                analyse_btn.callback = self._on_analyse  # type: ignore[method-assign]
                self.add_item(analyse_btn)
        else:
            giveup_btn: discord.ui.Button[CapyWordleView] = discord.ui.Button(
                label="🏳️ Give Up",
                style=discord.ButtonStyle.secondary,
                row=1,
            )
            giveup_btn.callback = self._on_give_up  # type: ignore[method-assign]
            self.add_item(giveup_btn)

    @override
    async def interaction_check(self, interaction: discord.Interaction, /) -> bool:
        if not can_post(interaction.channel):
            return await ui.deny_interaction(
                interaction, "Capyslop isn't enabled in this channel."
            )
        return True

    @override
    async def on_error(
        self,
        interaction: discord.Interaction,
        error: Exception,
        item: discord.ui.Item[CapyWordleView],
        /,
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            item,
            message="⚠️ That CapyWordle button hit a ripple — try again!",
        )

    async def _on_guess(self, interaction: discord.Interaction) -> None:
        if not can_post(interaction.channel):
            return
        game = self.cog.games.get(self.channel_id)
        if game is None:
            await _safe_ephemeral(
                interaction, "🦫 No active pond here — start one with `?cw`!"
            )
            return
        if game.over:
            await _safe_ephemeral(
                interaction, "🍊 Round is already finished — tap **New Game**!"
            )
            return
        await _safe_send_modal(
            interaction, CapyGuessModal(self.cog, self.channel_id, parent_view=self)
        )

    async def _on_hint(self, interaction: discord.Interaction) -> None:
        if not can_post(interaction.channel):
            return
        if not interaction.response.is_done():
            try:
                await interaction.response.defer(ephemeral=True)
            except discord.HTTPException:
                return
        async with self.cog.lock_for(self.channel_id):
            game = self.cog.games.get(self.channel_id)
            if game is None or game.over:
                await _safe_ephemeral(
                    interaction,
                    "🦫 Start a fresh round with **New Game** (or `?cw`) first!",
                )
                return
            bundle = await asyncio.to_thread(build_capy_hint, self.cog.bank, game)
            game.hints_used += 1
        text = cw_text.render_hint_card(game, bundle, strong=False)
        hint_view = CapyHintView(self.cog, self.channel_id, game, bundle, strong=False)
        await _safe_ephemeral(interaction, text, view=hint_view)

    async def _on_guide(self, interaction: discord.Interaction) -> None:
        if not can_post(interaction.channel):
            return
        game = self.cog.games.get(self.channel_id) or create_game(
            self.cog.bank, adversarial=True, hard=False
        )
        await _safe_ephemeral(interaction, cw_text.render_how_to_play(game))

    async def _on_toggle_hard(self, interaction: discord.Interaction) -> None:
        if not can_post(interaction.channel):
            return
        async with self.cog.lock_for(self.channel_id):
            if not await _safe_defer_update(interaction):
                return
            game = self.cog._touch_game(self.channel_id)
            who = name_of(interaction.user)
            if game is None or game.over:
                new_hard = not game.hard if game is not None else True
                adv = game.adversarial if game is not None else True
                game = self.cog.start_game(
                    self.channel_id,
                    adversarial=adv,
                    hard=new_hard,
                    started_by=who,
                )
                mode_name = "Hard" if new_hard else "Normal"
                notice = f"{who} started a fresh {mode_name} Mode round."
            else:
                game.hard = not game.hard
                if game.hard:
                    notice = (
                        f"🔥 {who} toggled **Hard Mode ON** — future guesses must "
                        "reuse all revealed 🟩/🟨 clues."
                    )
                else:
                    notice = (
                        f"🍊 {who} toggled **Normal Mode** — splitter/burner words "
                        "are allowed again."
                    )
            content = cw_text.render_board(game, notice=notice)
            view = CapyWordleView(self.cog, self.channel_id, game)
            self.stop()
            self.cog.track_board_view(self.channel_id, view)
            await _safe_edit_board(interaction, content=content, view=view)
            if view.message is not None:
                self.cog.track_board_message(
                    self.channel_id, game, view.message, view=view
                )

    async def _on_toggle_adversarial(self, interaction: discord.Interaction) -> None:
        if not can_post(interaction.channel):
            return
        async with self.cog.lock_for(self.channel_id):
            if not await _safe_defer_update(interaction):
                return
            old = self.cog._touch_game(self.channel_id)
            new_adv = not old.adversarial if old is not None else False
            hard = old.hard if old is not None else False
            who = name_of(interaction.user)
            game = self.cog.start_game(
                self.channel_id, adversarial=new_adv, hard=hard, started_by=who
            )
            label = "Adversarial (dodging capy!)" if new_adv else "Classic (fixed word)"
            notice = f"{who} switched to **{label}** with a fresh pond."
            content = cw_text.render_board(game, notice=notice)
            view = CapyWordleView(self.cog, self.channel_id, game)
            self.stop()
            self.cog.track_board_view(self.channel_id, view)
            await _safe_edit_board(interaction, content=content, view=view)
            if view.message is not None:
                self.cog.track_board_message(
                    self.channel_id, game, view.message, view=view
                )

    async def _on_new_game(self, interaction: discord.Interaction) -> None:
        if not can_post(interaction.channel):
            return
        async with self.cog.lock_for(self.channel_id):
            if not await _safe_defer_update(interaction):
                return
            old = self.cog._touch_game(self.channel_id)
            adv = old.adversarial if old is not None else True
            hard = old.hard if old is not None else False
            who = name_of(interaction.user)
            game = self.cog.start_game(
                self.channel_id, adversarial=adv, hard=hard, started_by=who
            )
            content = cw_text.render_board(
                game, notice=f"{who} splashed into a brand-new pond!"
            )
            view = CapyWordleView(self.cog, self.channel_id, game)
            self.stop()
            self.cog.track_board_view(self.channel_id, view)
            await _safe_edit_board(interaction, content=content, view=view)
            if view.message is not None:
                self.cog.track_board_message(
                    self.channel_id, game, view.message, view=view
                )

    async def _on_give_up(self, interaction: discord.Interaction) -> None:
        if not can_post(interaction.channel):
            return
        async with self.cog.lock_for(self.channel_id):
            if not await _safe_defer_update(interaction):
                return
            game = self.cog._touch_game(self.channel_id)
            if game is None or game.over:
                await _safe_ephemeral(interaction, "This round is already finished.")
                return
            game.gave_up = True
            content = cw_text.render_board(
                game,
                notice=f"{name_of(interaction.user)} waved the white yuzu flag.",
            )
            view = CapyWordleView(self.cog, self.channel_id, game)
            self.stop()
            self.cog.track_board_view(self.channel_id, view)
            await _safe_edit_board(interaction, content=content, view=view)
            if view.message is not None:
                self.cog.track_board_message(
                    self.channel_id, game, view.message, view=view
                )

    async def _on_share(self, interaction: discord.Interaction) -> None:
        if not can_post(interaction.channel):
            return
        game = self.cog.games.get(self.channel_id)
        if game is None or not game.history:
            await _safe_ephemeral(interaction, "No finished board to share yet!")
            return
        grid = cw_text.render_share_grid(game)
        with contextlib.suppress(discord.HTTPException):
            await interaction.response.send_message(
                grid, ephemeral=False, allowed_mentions=ui.NONE
            )

    async def _on_analyse(self, interaction: discord.Interaction) -> None:
        if not can_post(interaction.channel):
            return
        game = self.cog.games.get(self.channel_id)
        analyser = self.cog.wordle_analyse
        if game is None or not game.history or analyser is None:
            await _safe_ephemeral(interaction, "No finished game to analyse yet!")
            return
        with contextlib.suppress(discord.HTTPException):
            if not interaction.response.is_done():
                await interaction.response.defer()
        await analyser.post_analysis_for_game(interaction, game)

    @override
    async def on_timeout(self) -> None:
        if self.cog._board_views.get(self.channel_id) is self:
            self.cog._board_views.pop(self.channel_id, None)
        await ui.expire_view(self)


def parse_capywordle_args(raw: str) -> tuple[str, dict[str, object]]:
    """Parse ``?capywordle`` / ``?cw`` arguments into an action + options."""
    tokens = raw.strip().split()
    if not tokens:
        return "show", {}

    adversarial: bool | None = None
    hard: bool | None = None
    force_new = False
    guesses: list[str] = []
    action = ""

    for tok in tokens:
        low = tok.casefold()
        if low in {"hard", "hardmode", "h"}:
            hard = True
        elif low in {"normal", "norm", "easy", "n"}:
            hard = False
        elif low in {"adv", "adversarial", "absurdle", "evil", "dodge"}:
            adversarial = True
        elif low in {"classic", "regular", "standard", "fair"}:
            adversarial = False
        elif low in {"new", "reset", "restart", "start"}:
            force_new = True
        elif low in {"hint", "clue", "clues", "tips"}:
            action = "hint"
        elif low in {"stronghint", "strong", "wordhint", "words"}:
            action = "strong_hint"
        elif low in {"guide", "help", "how", "howto", "rules", "strategy"}:
            action = "guide"
        elif low in {"giveup", "forfeit", "quit", "stop", "surrender"}:
            action = "giveup"
        elif low in {"share", "grid"}:
            action = "share"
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

    if action:
        return action, {
            "adversarial": adversarial,
            "hard": hard,
            "force_new": force_new,
        }
    return "play", {
        "adversarial": adversarial,
        "hard": hard,
        "force_new": force_new,
        "guesses": guesses,
    }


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
        self.wordle_analyse: Any = None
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

    @commands.Cog.listener("on_message")
    async def on_reply_guess(self, message: discord.Message) -> None:
        """Let players reply directly to the CapyWordle board with a 5-letter word."""
        if message.author.bot or not can_post(message.channel):
            return
        ref = message.reference
        if ref is None or ref.message_id is None:
            return
        channel_id = message.channel.id
        existing = self.games.get(channel_id)
        if existing is None or existing.over or existing.message_id != ref.message_id:
            return
        raw = message.content.strip()
        if not raw or raw.startswith("?"):
            return
        word = raw.lower()
        if len(word) != 5 or not (word.isascii() and word.isalpha()):
            return

        async with self.lock_for(channel_id):
            game = self._touch_game(channel_id)
            if game is None or game.over or game.message_id != ref.message_id:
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

            if action == "guide":
                target = game or create_game(
                    self.bank,
                    adversarial=True
                    if data["adversarial"] is None
                    else bool(data["adversarial"]),
                    hard=bool(data["hard"]) if data["hard"] is not None else False,
                )
                await ctx.reply(
                    content=cw_text.render_how_to_play(target),
                    allowed_mentions=ui.NONE,
                )
                return

            if action in {"hint", "strong_hint"}:
                if game is None or game.over:
                    game = self.start_game(
                        channel_id,
                        adversarial=(
                            True
                            if data["adversarial"] is None
                            else bool(data["adversarial"])
                        ),
                        hard=(
                            bool(data["hard"]) if data["hard"] is not None else False
                        ),
                        started_by=who,
                    )
                bundle = await asyncio.to_thread(build_capy_hint, self.bank, game)
                game.hints_used += 1
                strong = action == "strong_hint"
                await ctx.reply(
                    content=cw_text.render_hint_card(game, bundle, strong=strong),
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
                    content=cw_text.render_share_grid(game),
                    allowed_mentions=ui.NONE,
                )
                return

            if action == "giveup":
                if game is None or game.over:
                    await ui.show(
                        ctx,
                        ui.card(
                            "🦫 No active CapyWordle round here — run `?cw` to start!",
                            ui.CAPY,
                        ),
                    )
                    return
                game.gave_up = True
                content = cw_text.render_board(
                    game, notice=f"{who} waved the white yuzu flag."
                )
                view = CapyWordleView(self, channel_id, game)
                sent = await ctx.reply(
                    content=content, view=view, allowed_mentions=ui.NONE
                )
                view.message = sent
                self.track_board_message(channel_id, game, sent, view=view)
                return

            # "show" or "play"
            want_adv = data.get("adversarial")
            want_hard = data.get("hard")
            force_new = bool(data.get("force_new"))
            guesses_raw = data.get("guesses", [])
            guesses: list[str] = (
                list(guesses_raw) if isinstance(guesses_raw, list) else []
            )

            notice = ""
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
                game = self.start_game(
                    channel_id, adversarial=adv, hard=hard, started_by=who
                )
            else:
                if want_adv is not None and bool(want_adv) != game.adversarial:
                    hard = bool(want_hard) if want_hard is not None else game.hard
                    game = self.start_game(
                        channel_id,
                        adversarial=bool(want_adv),
                        hard=hard,
                        started_by=who,
                    )
                    notice = (
                        f"{who} switched to "
                        f"{'Adversarial' if game.adversarial else 'Classic'} mode."
                    )
                elif want_hard is not None and bool(want_hard) != game.hard:
                    game.hard = bool(want_hard)
                    notice = (
                        f"🔥 {who} switched **Hard Mode ON**."
                        if game.hard
                        else f"🍊 {who} switched to **Normal Mode**."
                    )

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

            content = cw_text.render_board(
                game, last_reaction=last_reaction, notice=notice
            )
            view = CapyWordleView(self, channel_id, game)
            sent = await ctx.reply(content=content, view=view, allowed_mentions=ui.NONE)
            view.message = sent
            self.track_board_message(channel_id, game, sent, view=view)
