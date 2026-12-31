"""Interactive Discord views and modals for CapyWordle."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable, Mapping
from typing import Protocol, override

import discord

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
from friendbot.wordle_engine import WordleBank
from friendbot.wordle_protocols import WordleAnalyseCog

VIEW_TIMEOUT = 1200.0


class CapyWordleCogProtocol(Protocol):
    bank: WordleBank
    wordle_analyse: WordleAnalyseCog | None

    @property
    def games(self) -> Mapping[int, CapyWordleGame]: ...

    def _touch_game(self, channel_id: int) -> CapyWordleGame | None: ...

    def lock_for(self, channel_id: int) -> asyncio.Lock: ...

    def start_game(
        self,
        channel_id: int,
        *,
        adversarial: bool = True,
        hard: bool = False,
        started_by: str = "",
    ) -> CapyWordleGame: ...

    def track_board_view(self, channel_id: int, view: CapyWordleView) -> None: ...

    def clear_board_view(self, channel_id: int, view: CapyWordleView) -> None: ...

    def track_board_message(
        self,
        channel_id: int,
        game: CapyWordleGame,
        msg: discord.Message,
        view: CapyWordleView | None = None,
    ) -> None: ...


async def _safe_ephemeral(
    interaction: discord.Interaction,
    text: str,
    *,
    view: discord.ui.View | None = None,
) -> None:
    resolved_view = view if view is not None else discord.utils.MISSING
    with contextlib.suppress(discord.HTTPException):
        if interaction.response.is_done():
            await interaction.followup.send(
                content=text,
                ephemeral=True,
                allowed_mentions=ui.NONE,
                view=resolved_view,
            )
        else:
            await interaction.response.send_message(
                content=text,
                ephemeral=True,
                allowed_mentions=ui.NONE,
                view=resolved_view,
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


class _CapyButton(discord.ui.Button["CapyWordleView"]):
    def __init__(
        self,
        *,
        label: str,
        style: discord.ButtonStyle,
        handler: Callable[[discord.Interaction], Awaitable[None]],
        disabled: bool = False,
        row: int = 0,
    ) -> None:
        super().__init__(label=label, style=style, disabled=disabled, row=row)
        self._handler = handler

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        await self._handler(interaction)


class CapyGuessModal(discord.ui.Modal, title="🦫 Guess a 5-Letter Word"):
    guess_input: discord.ui.TextInput[CapyGuessModal] = discord.ui.TextInput(
        label="Your 5-letter word",
        placeholder="e.g. LAYER, CRANE, CLAMP",
        min_length=5,
        max_length=5,
    )

    def __init__(
        self,
        cog: CapyWordleCogProtocol,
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
        cog: CapyWordleCogProtocol,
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

    def __init__(
        self, cog: CapyWordleCogProtocol, channel_id: int, game: CapyWordleGame
    ) -> None:
        super().__init__(timeout=VIEW_TIMEOUT)
        self.cog = cog
        self.channel_id = channel_id
        self.message: discord.Message | None = None
        self._add_play_buttons(game)
        self._add_mode_buttons(game)

    def _add_play_buttons(self, game: CapyWordleGame) -> None:
        self.add_item(
            _CapyButton(
                label="✏️ Guess Word",
                style=discord.ButtonStyle.primary,
                disabled=game.over,
                row=0,
                handler=self._on_guess,
            )
        )
        self.add_item(
            _CapyButton(
                label="💡 Capy Hint",
                style=discord.ButtonStyle.success,
                disabled=game.over,
                row=0,
                handler=self._on_hint,
            )
        )
        self.add_item(
            _CapyButton(
                label="📖 How to Beat Capy",
                style=discord.ButtonStyle.secondary,
                row=0,
                handler=self._on_guide,
            )
        )

    def _add_mode_buttons(self, game: CapyWordleGame) -> None:
        self.add_item(
            _CapyButton(
                label="🔥 Hard Mode: ON" if game.hard else "🍊 Hard Mode: OFF",
                style=(
                    discord.ButtonStyle.danger
                    if game.hard
                    else discord.ButtonStyle.secondary
                ),
                row=1,
                handler=self._on_toggle_hard,
            )
        )
        self.add_item(
            _CapyButton(
                label="😈 Adversarial" if game.adversarial else "🌿 Classic",
                style=discord.ButtonStyle.secondary,
                row=1,
                handler=self._on_toggle_adversarial,
            )
        )
        self.add_item(
            _CapyButton(
                label="🔄 New Game",
                style=(
                    discord.ButtonStyle.primary
                    if game.over
                    else discord.ButtonStyle.secondary
                ),
                row=1,
                handler=self._on_new_game,
            )
        )
        if game.over:
            self.add_item(
                _CapyButton(
                    label="📋 Share Result",
                    style=discord.ButtonStyle.success,
                    row=1,
                    handler=self._on_share,
                )
            )
            if game.history and self.cog.wordle_analyse is not None:
                self.add_item(
                    _CapyButton(
                        label="📊 Analyse Game",
                        style=discord.ButtonStyle.primary,
                        row=0,
                        handler=self._on_analyse,
                    )
                )
        else:
            self.add_item(
                _CapyButton(
                    label="🏳️ Give Up",
                    style=discord.ButtonStyle.secondary,
                    row=1,
                    handler=self._on_give_up,
                )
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

    async def _replace_board(
        self,
        interaction: discord.Interaction,
        game: CapyWordleGame,
        *,
        notice: str = "",
    ) -> None:
        content = cw_text.render_board(game, notice=notice)
        view = CapyWordleView(self.cog, self.channel_id, game)
        self.stop()
        self.cog.track_board_view(self.channel_id, view)
        await _safe_edit_board(interaction, content=content, view=view)
        if view.message is not None:
            self.cog.track_board_message(self.channel_id, game, view.message, view=view)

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
                    self.channel_id, adversarial=adv, hard=new_hard, started_by=who
                )
                mode_name = "Hard" if new_hard else "Normal"
                notice = f"{who} started a fresh {mode_name} Mode round."
            else:
                game.hard = not game.hard
                notice = (
                    f"🔥 {who} toggled **Hard Mode ON** — future guesses must "
                    "reuse all revealed 🟩/🟨 clues."
                    if game.hard
                    else f"🍊 {who} toggled **Normal Mode** — splitter/burner words "
                    "are allowed again."
                )
            await self._replace_board(interaction, game, notice=notice)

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
            await self._replace_board(interaction, game, notice=notice)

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
            await self._replace_board(
                interaction, game, notice=f"{who} splashed into a brand-new pond!"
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
            await self._replace_board(
                interaction,
                game,
                notice=f"{name_of(interaction.user)} waved the white yuzu flag.",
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
        self.cog.clear_board_view(self.channel_id, self)
        await ui.expire_view(self)
