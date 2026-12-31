"""Interactive Discord views and feedback modal for the Wordle solver."""

from __future__ import annotations

import asyncio
import contextlib
from typing import Protocol, override

import discord

from friendbot import ui
from friendbot.wordle_engine import (
    DEFAULT_DICT,
    BayesBelief,
    LiveStrategy,
    WordleBank,
    parse_pattern,
)
from friendbot.wordle_format import (
    PRESET_OPTIONS,
    PRESETS_BY_KEY,
    WordleSession,
    apply_step,
    evaluate_session,
    render_board_text,
    undo_step,
    validate_step,
)

VIEW_TIMEOUT = 900.0


class WordleCogProtocol(Protocol):
    bank: WordleBank

    def get_session(self, key: tuple[int, int]) -> WordleSession | None: ...

    def lock_for(self, key: tuple[int, int]) -> asyncio.Lock: ...

    def can_post_channel(self, channel: object) -> bool: ...

    def new_session(
        self,
        *,
        dict_id: str = DEFAULT_DICT,
        strategy: LiveStrategy = "avg",
        hard: bool = False,
        starter: str = "",
        belief: BayesBelief | None = None,
    ) -> WordleSession: ...

    def reset_session(self, old: WordleSession | None) -> WordleSession: ...

    def save_session(self, key: tuple[int, int], session: WordleSession) -> None: ...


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
    view: WordleView,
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


async def _require_board_owner(
    cog: WordleCogProtocol, interaction: discord.Interaction, owner_id: int
) -> bool:
    if not cog.can_post_channel(interaction.channel):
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
    cog: WordleCogProtocol,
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


class WordleFeedbackModal(discord.ui.Modal, title="Wordle Feedback"):
    guess_input: discord.ui.TextInput[WordleFeedbackModal] = discord.ui.TextInput(
        label="5-letter guess",
        placeholder="TARSE",
        min_length=5,
        max_length=5,
    )
    pattern_input: discord.ui.TextInput[WordleFeedbackModal] = discord.ui.TextInput(
        label="Feedback (01200, bygyb, or ⬛🟨🟩⬛⬛)",
        placeholder="0=grey · 1=yellow · 2=green (e.g. 01200 or bygyb)",
        min_length=5,
        max_length=20,
    )

    def __init__(
        self,
        cog: WordleCogProtocol,
        key: tuple[int, int],
        recommended: str,
        parent_view: WordleView | None = None,
    ) -> None:
        super().__init__()
        self.cog = cog
        self.key = key
        self.parent_view = parent_view
        if recommended:
            self.guess_input.default = recommended.upper()

    def _check_session_step(self) -> tuple[WordleSession | None, str | None]:
        session = self.cog.get_session(self.key)
        if session is None:
            return None, "Session expired — start a new one with `?wordle`."
        if session.solved:
            return (
                None,
                "🎉 This board is already solved! Tap **New Game** or **Undo**.",
            )
        _, err = validate_step(self.cog.bank, session, self.guess_input.value)
        return (None, err) if err is not None else (session, None)

    @override
    async def on_submit(self, interaction: discord.Interaction) -> None:
        if not self.cog.can_post_channel(interaction.channel):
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
            session, err = self._check_session_step()
            if err is not None or session is None:
                await _safe_ephemeral(interaction, err or "Invalid Wordle step.")
                return
            if not await _safe_defer_update(interaction):
                return
            step_err = apply_step(self.cog.bank, session, self.guess_input.value, pat)
            if step_err is not None:
                await _safe_ephemeral(interaction, step_err)
                return
            await _edit_board_for_session(
                interaction,
                self.cog,
                self.key,
                interaction.user.id,
                session,
                self.parent_view,
            )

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


class WordlePresetSelect(discord.ui.Select["WordleView"]):
    def __init__(
        self, cog: WordleCogProtocol, key: tuple[int, int], owner_id: int
    ) -> None:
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
        if not await _require_board_owner(self.cog, interaction, self.owner_id):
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
        cog: WordleCogProtocol,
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
        item: discord.ui.Item[WordleView],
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
        self, interaction: discord.Interaction, _button: discord.ui.Button[WordleView]
    ) -> None:
        if not await _require_board_owner(self.cog, interaction, self.owner_id):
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
        self, interaction: discord.Interaction, _button: discord.ui.Button[WordleView]
    ) -> None:
        if not await _require_board_owner(self.cog, interaction, self.owner_id):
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
        self, interaction: discord.Interaction, _button: discord.ui.Button[WordleView]
    ) -> None:
        if not await _require_board_owner(self.cog, interaction, self.owner_id):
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
