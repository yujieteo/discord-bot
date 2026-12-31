"""Shared Discord UI views and formatters for cooperative Priorities.

Used identically by both standalone text-channel play (``friendbot/priorities.py``)
and the live voice game show (``friendbot/gameshow.py``).

Discord v10 hard limits enforced by construction:
- Every view uses at most 2 ActionRows (well under the 5-row cap)
- At most 5 buttons per row
- Every button label trimmed to <= 80 characters
- Secret rankings are collected exclusively in ephemeral views and never placed
  into public messages before reveal.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable, Mapping, Sequence
from typing import override

import discord

from friendbot import bot_players, ui
from friendbot.limits import can_post
from friendbot.phases import PrioritiesPhase
from friendbot.priorities_engine import (
    HAND_SIZE,
    CardReveal,
    LetterBoard,
    PrioritiesState,
    RoundOutcome,
    public_view,
)
from friendbot.quip_judge import clean_answer

RANK_LABELS: tuple[str, ...] = (
    "1️⃣ #1 Love",
    "2️⃣ #2",
    "3️⃣ #3",
    "4️⃣ #4",
    "5️⃣ #5 Loathe",
)
RANK_SHORT: tuple[str, ...] = ("#1", "#2", "#3", "#4", "#5")
MAX_BUTTON_LABEL = 80


def trim_label(text: str, limit: int = MAX_BUTTON_LABEL) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    cut = cleaned[: limit - 1].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return (cut or cleaned[: limit - 1]).rstrip() + "…"


def render_boards(
    players_board: LetterBoard,
    capy_board: LetterBoard,
    *,
    team_label: str = "👥 Players",
    capy_label: str = "🦫 Capyslop",
) -> str:
    return (
        f"{team_label}: {players_board.render()}\n{capy_label}: {capy_board.render()}"
    )


def render_reveal_progress(
    outcome: RoundOutcome,
    names: Mapping[int, str],
    *,
    revealed_count: int,
    bot_quip: str = "",
) -> str:
    """Render card-by-card reveal up to ``revealed_count`` positions (1..5)."""
    ranker_name = names.get(outcome.ranker_id, "Ranker")
    lines: list[str] = [
        f"## 🎴 Round {outcome.round_num} Reveal — **{ranker_name}**'s Priorities",
        "",
    ]
    # Reconstruct incremental boards so earlier flip beats don't spoil later letters.
    p_board = outcome.players_board
    c_board = outcome.capy_board
    if revealed_count < len(outcome.reveals):
        # Step forward from the pre-round boards by undoing unrevealed flips.
        p_counts = outcome.players_board.as_dict()
        c_counts = outcome.capy_board.as_dict()
        for rev in outcome.reveals[revealed_count:]:
            if rev.awarded_to == "players":
                p_counts[rev.letter] = max(0, p_counts[rev.letter] - 1)
            else:
                c_counts[rev.letter] = max(0, c_counts[rev.letter] - 1)
        p_board = LetterBoard(
            tuple((ch, p_counts[ch]) for ch in ("P", "R", "I", "O", "T", "E", "S"))
        )
        c_board = LetterBoard(
            tuple((ch, c_counts[ch]) for ch in ("P", "R", "I", "O", "T", "E", "S"))
        )

    for rev in outcome.reveals[:revealed_count]:
        lines.append(_format_reveal_line(rev))
    for pos in range(revealed_count + 1, HAND_SIZE + 1):
        lines.append(f"{RANK_LABELS[pos - 1]}: ❓ *flipping...*")

    lines.append("")
    lines.append(render_boards(p_board, c_board))
    if revealed_count >= len(outcome.reveals):
        lines.append("")
        lines.append(
            f"Round score: **✅ {outcome.matches} Players** vs "
            f"**🦫 {outcome.misses} Capyslop**"
        )
        if bot_quip:
            lines.append(f"💬 *{ranker_name}: “{bot_quip}”*")
        if outcome.winner == "players":
            lines.append("🎉 **PLAYERS SPELLED PRIORITIES FIRST — YOU WIN!**")
        elif outcome.winner == "capy":
            lines.append("😈 **CAPYSLOP SPELLED PRIORITIES FIRST — CAPY WINS!**")
    return "\n".join(lines)[:1950]


def _format_reveal_line(rev: CardReveal) -> str:
    tag = f"[`{rev.letter}`]"
    if rev.matched:
        new_mark = " ✨" if rev.filled_new_slot else " *(dup)*"
        return (
            f"{RANK_LABELS[rev.rank - 1]}: **{rev.card_text}** — "
            f"✅ **MATCH!** → Players get {tag}{new_mark}"
        )
    new_mark = " 💀" if rev.filled_new_slot else " *(dup)*"
    return (
        f"{RANK_LABELS[rev.rank - 1]}: **{rev.card_text}** "
        f"*(team guessed: {rev.team_card_text})* — "
        f"❌ → Capy steals {tag}{new_mark}"
    )


class PrioritiesLobbyView(discord.ui.View):
    """Join / +Bot / -Bot / Start lobby shared by standalone and VC GameShow."""

    def __init__(
        self,
        *,
        host_id: int,
        host_name: str,
        initial_humans: Mapping[int, str] | None = None,
        initial_bots: Sequence[bot_players.BotContestant] = (),
        timeout: float = 45.0,
        subtitle: str = "Team up to spell **P-R-I-O-R-I-T-I-E-S** before Capyslop!",
        on_update: Callable[[dict[int, str]], None] | None = None,
    ) -> None:
        super().__init__(timeout=timeout)
        self.host_id = host_id
        self.humans: dict[int, str] = {host_id: host_name}
        if initial_humans:
            self.humans.update(initial_humans)
        self.bots: list[bot_players.BotContestant] = list(initial_bots)
        self.subtitle = subtitle
        self.on_update = on_update
        self.ready = asyncio.Event()
        self.cancelled = False
        self.closed = False
        self.message: discord.Message | None = None

        join_btn: discord.ui.Button[PrioritiesLobbyView] = discord.ui.Button(
            label="🙋 Join Team", style=discord.ButtonStyle.success, row=0
        )
        join_btn.callback = self._join_cb
        self.add_item(join_btn)

        leave_btn: discord.ui.Button[PrioritiesLobbyView] = discord.ui.Button(
            label="🚪 Leave", style=discord.ButtonStyle.secondary, row=0
        )
        leave_btn.callback = self._leave_cb
        self.add_item(leave_btn)

        add_bot_btn: discord.ui.Button[PrioritiesLobbyView] = discord.ui.Button(
            label="🤖 +Bot Ranker", style=discord.ButtonStyle.secondary, row=0
        )
        add_bot_btn.callback = self._add_bot_cb
        self.add_item(add_bot_btn)

        rem_bot_btn: discord.ui.Button[PrioritiesLobbyView] = discord.ui.Button(
            label="🤖 -Bot", style=discord.ButtonStyle.secondary, row=0
        )
        rem_bot_btn.callback = self._rem_bot_cb
        self.add_item(rem_bot_btn)

        start_btn: discord.ui.Button[PrioritiesLobbyView] = discord.ui.Button(
            label="▶️ Start Priorities", style=discord.ButtonStyle.primary, row=1
        )
        start_btn.callback = self._start_cb
        self.add_item(start_btn)

    def all_players(self) -> dict[int, str]:
        out = dict(self.humans)
        for b in self.bots:
            out[b.bot_id] = b.display_name
        return out

    def render_text(self) -> str:
        roster = self.all_players()
        names = ", ".join(f"**{n}**" for n in roster.values())
        note = ""
        if len(self.humans) == 1 and not self.bots:
            note = (
                "\n-# Solo? Add a 🤖 **+Bot Ranker** (or start to auto-add one) "
                "so you can guess a capybara's priorities!"
            )
        return (
            "## 🎴 Priorities Lobby\n"
            f"{self.subtitle}\n"
            f"Players ({len(roster)}): {names}{note}"
        )

    async def _update_lobby_message(self) -> None:
        if self.on_update is not None:
            self.on_update(self.all_players())
        if self.message is not None:
            with contextlib.suppress(discord.HTTPException):
                await self.message.edit(content=self.render_text(), view=self)

    async def _join_cb(self, interaction: discord.Interaction) -> None:
        if self.closed:
            await ui.deny_interaction(
                interaction, "This Priorities lobby has already closed."
            )
            return
        if not can_post(interaction.channel):
            await ui.deny_interaction(
                interaction, "Capyslop isn't enabled in this channel."
            )
            return
        uid = interaction.user.id
        if uid in self.humans:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "You're already on the team!", ephemeral=True
                )
            return
        name = clean_answer(interaction.user.display_name) or "Friend"
        self.humans[uid] = name
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.send_message(
                f"Welcome to Priorities, **{name}**!", ephemeral=True
            )
        await self._update_lobby_message()

    async def _leave_cb(self, interaction: discord.Interaction) -> None:
        if self.closed:
            await ui.deny_interaction(
                interaction, "This Priorities lobby has already closed."
            )
            return
        if not can_post(interaction.channel):
            await ui.deny_interaction(
                interaction, "Capyslop isn't enabled in this channel."
            )
            return
        uid = interaction.user.id
        if uid == self.host_id:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "You started the lobby — use `?priorities stop` "
                    "(or `?gameshow stop` in VC) to cancel instead.",
                    ephemeral=True,
                )
            return
        if self.humans.pop(uid, None) is None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "You weren't in this lobby.", ephemeral=True
                )
            return
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.send_message(
                "Left the Priorities lobby.", ephemeral=True
            )
        await self._update_lobby_message()

    async def _add_bot_cb(self, interaction: discord.Interaction) -> None:
        if self.closed:
            await ui.deny_interaction(
                interaction, "This Priorities lobby has already closed."
            )
            return
        if not can_post(interaction.channel):
            await ui.deny_interaction(
                interaction, "Capyslop isn't enabled in this channel."
            )
            return
        taken = {b.bot_id for b in self.bots}
        avail = [b for b in bot_players.BOT_ROSTER if b.bot_id not in taken]
        if not avail:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "All capybara bots are already in the lobby!", ephemeral=True
                )
            return
        added = avail[0]
        self.bots.append(added)
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.send_message(
                f"Added **{added.display_name}**!", ephemeral=True
            )
        await self._update_lobby_message()

    async def _rem_bot_cb(self, interaction: discord.Interaction) -> None:
        if self.closed:
            await ui.deny_interaction(
                interaction, "This Priorities lobby has already closed."
            )
            return
        if not can_post(interaction.channel):
            await ui.deny_interaction(
                interaction, "Capyslop isn't enabled in this channel."
            )
            return
        if not self.bots:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "No bots in the lobby to remove.", ephemeral=True
                )
            return
        removed = self.bots.pop()
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.send_message(
                f"Removed **{removed.display_name}**.", ephemeral=True
            )
        await self._update_lobby_message()

    async def _start_cb(self, interaction: discord.Interaction) -> None:
        if self.closed:
            await ui.deny_interaction(
                interaction, "This Priorities lobby has already closed."
            )
            return
        if not can_post(interaction.channel):
            await ui.deny_interaction(
                interaction, "Capyslop isn't enabled in this channel."
            )
            return
        if interaction.user.id != self.host_id:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Only the host who opened the lobby can start early.",
                    ephemeral=True,
                )
            return
        self.ready.set()
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.send_message(
                "Starting Priorities now!", ephemeral=True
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
        item: discord.ui.Item[PrioritiesLobbyView],
        /,
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            item,
            message="⚠️ That Priorities lobby action failed — try again.",
        )

    @override
    async def on_timeout(self) -> None:
        await ui.expire_view(self)


class SecretRankPickerView(discord.ui.View):
    """Ephemeral 5-tap picker so the Ranker's secret 1..5 order never leaks
    and invalid/duplicate rankings are unrepresentable."""

    def __init__(
        self,
        *,
        round_num: int,
        ranker_id: int,
        card_texts: Sequence[str],
        on_submit: Callable[[int, int, tuple[int, ...]], bool],
        timeout: float = 120.0,
    ) -> None:
        super().__init__(timeout=timeout)
        self.round_num = round_num
        self.ranker_id = ranker_id
        self.card_texts = tuple(card_texts)
        self.on_submit = on_submit
        self.picks: list[int] = []
        self.submitted = False
        self.closed = False
        self._rebuild()

    def _rebuild(self) -> None:
        self.clear_items()
        for idx, card_text in enumerate(self.card_texts[:HAND_SIZE]):
            picked_rank = self.picks.index(idx) + 1 if idx in self.picks else None
            if picked_rank is not None:
                label = trim_label(f"{RANK_SHORT[picked_rank - 1]} {card_text}")
                style = discord.ButtonStyle.success
                disabled = True
            else:
                label = trim_label(f"{idx + 1}. {card_text}")
                style = discord.ButtonStyle.secondary
                disabled = self.submitted or self.closed
            btn: discord.ui.Button[SecretRankPickerView] = discord.ui.Button(
                label=label, style=style, disabled=disabled, row=0
            )
            btn.callback = self._make_pick_cb(idx)
            self.add_item(btn)

        undo_btn: discord.ui.Button[SecretRankPickerView] = discord.ui.Button(
            label="↩️ Undo",
            style=discord.ButtonStyle.secondary,
            disabled=self.submitted or self.closed or not self.picks,
            row=1,
        )
        undo_btn.callback = self._undo_cb
        self.add_item(undo_btn)

        clear_btn: discord.ui.Button[SecretRankPickerView] = discord.ui.Button(
            label="🔄 Clear",
            style=discord.ButtonStyle.danger,
            disabled=self.submitted or self.closed or not self.picks,
            row=1,
        )
        clear_btn.callback = self._clear_cb
        self.add_item(clear_btn)

        lock_btn: discord.ui.Button[SecretRankPickerView] = discord.ui.Button(
            label="🔒 Lock Secret Ranking",
            style=discord.ButtonStyle.primary,
            disabled=self.submitted or self.closed or len(self.picks) != HAND_SIZE,
            row=1,
        )
        lock_btn.callback = self._lock_cb
        self.add_item(lock_btn)

    def render_text(self) -> str:
        lines = [
            f"🔒 **Secret Ranking — Round {self.round_num}** *(only you can see this)*",
            "Tap the 5 cards in order from **#1 (Most Loved)** to **#5 (Most Hated)**:",
            "",
        ]
        for pos in range(HAND_SIZE):
            if pos < len(self.picks):
                lines.append(
                    f"{RANK_LABELS[pos]}: **{self.card_texts[self.picks[pos]]}**"
                )
            elif pos == len(self.picks):
                lines.append(f"{RANK_LABELS[pos]}: 👈 *tap next card*")
            else:
                lines.append(f"{RANK_LABELS[pos]}: ·")
        if self.submitted:
            lines.append(
                "\n✅ **Secret ranking locked in!** Stay quiet while they guess!"
            )
        return "\n".join(lines)

    def _make_pick_cb(self, idx: int):
        async def callback(interaction: discord.Interaction) -> None:
            if self.closed or self.submitted or interaction.user.id != self.ranker_id:
                with contextlib.suppress(discord.NotFound, discord.HTTPException):
                    await interaction.response.send_message(
                        "This secret ranking panel is no longer active.",
                        ephemeral=True,
                    )
                return
            if idx not in self.picks and len(self.picks) < HAND_SIZE:
                self.picks.append(idx)
            self._rebuild()
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.edit_message(
                    content=self.render_text(), view=self
                )

        return callback

    async def _undo_cb(self, interaction: discord.Interaction) -> None:
        if self.closed or self.submitted or interaction.user.id != self.ranker_id:
            await ui.deny_interaction(
                interaction, "This secret ranking panel is no longer active."
            )
            return
        if self.picks:
            self.picks.pop()
        self._rebuild()
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.edit_message(
                content=self.render_text(), view=self
            )

    async def _clear_cb(self, interaction: discord.Interaction) -> None:
        if self.closed or self.submitted or interaction.user.id != self.ranker_id:
            await ui.deny_interaction(
                interaction, "This secret ranking panel is no longer active."
            )
            return
        self.picks.clear()
        self._rebuild()
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.edit_message(
                content=self.render_text(), view=self
            )

    async def _lock_cb(self, interaction: discord.Interaction) -> None:
        if self.closed or self.submitted or interaction.user.id != self.ranker_id:
            await ui.deny_interaction(
                interaction, "This secret ranking panel is no longer active."
            )
            return
        if len(self.picks) != HAND_SIZE:
            await ui.deny_interaction(
                interaction, f"Pick all {HAND_SIZE} cards before locking in."
            )
            return
        accepted = self.on_submit(
            self.round_num, interaction.user.id, tuple(self.picks)
        )
        if not accepted:
            self.closed = True
            self._rebuild()
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.edit_message(
                    content="⏱️ That ranking step has already ended.", view=None
                )
            return
        self.submitted = True
        self._rebuild()
        self.stop()
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.edit_message(
                content=self.render_text(), view=None
            )

    @override
    async def on_error(
        self,
        interaction: discord.Interaction,
        error: Exception,
        item: discord.ui.Item[SecretRankPickerView],
        /,
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            item,
            message="⚠️ That ranking picker hit a snag — try tapping again.",
        )

    @override
    async def on_timeout(self) -> None:
        await ui.expire_view(self)


class RankerOpenView(discord.ui.View):
    """Public channel prompt during RANKING: Ranker clicks to open private picker."""

    def __init__(
        self,
        *,
        state: PrioritiesState,
        names: Mapping[int, str],
        host_id: int,
        on_secret_locked: Callable[[int, int, tuple[int, ...]], bool],
        on_skip_ranker: Callable[[int], bool] | None = None,
        timeout: float = 90.0,
    ) -> None:
        super().__init__(timeout=timeout)
        self.round_num = state.round_num
        self.ranker_id = state.ranker_id
        self.host_id = host_id
        self.card_texts = public_view(state).card_texts
        self.players_board = state.players_board
        self.capy_board = state.capy_board
        self.names = dict(names)
        self.on_secret_locked = on_secret_locked
        self.on_skip_ranker = on_skip_ranker
        self.closed = False
        self.message: discord.Message | None = None
        self._ephemeral_pickers: list[SecretRankPickerView] = []

        open_btn: discord.ui.Button[RankerOpenView] = discord.ui.Button(
            label="🔒 Rank Secretly (Ranker Only)",
            style=discord.ButtonStyle.primary,
            row=0,
        )
        open_btn.callback = self._open_picker_cb
        self.add_item(open_btn)

        if on_skip_ranker is not None and len(state.players) > 1:
            skip_btn: discord.ui.Button[RankerOpenView] = discord.ui.Button(
                label="⏭️ Swap Ranker (AFK)",
                style=discord.ButtonStyle.secondary,
                row=0,
            )
            skip_btn.callback = self._skip_cb
            self.add_item(skip_btn)

    def render_text(self) -> str:
        ranker_name = self.names.get(self.ranker_id or 0, "Ranker")
        cards_block = "\n".join(
            f"**{i}.** {text}" for i, text in enumerate(self.card_texts, start=1)
        )
        return (
            f"## 🎴 Round {self.round_num} — **{ranker_name}** is ranking secretly!\n"
            f"{render_boards(self.players_board, self.capy_board)}\n\n"
            "**Today's 5 Cards:**\n"
            f"{cards_block}\n\n"
            f"👉 **{ranker_name}**, click **Rank Secretly** to privately order them "
            "from **#1 (Most Loved)** to **#5 (Most Hated)**."
        )

    def close_all(self) -> None:
        self.closed = True
        self.stop()
        for picker in self._ephemeral_pickers:
            picker.closed = True
            picker.stop()
        self._ephemeral_pickers.clear()

    async def _open_picker_cb(self, interaction: discord.Interaction) -> None:
        if self.closed or not can_post(interaction.channel):
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "This ranking step is already closed.", ephemeral=True
                )
            return
        if interaction.user.id != self.ranker_id:
            ranker_name = self.names.get(self.ranker_id or 0, "the Ranker")
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    f"Only **{ranker_name}** can enter the secret ranking this round! "
                    "Start scheming with the team!",
                    ephemeral=True,
                )
            return
        picker = SecretRankPickerView(
            round_num=self.round_num,
            ranker_id=interaction.user.id,
            card_texts=self.card_texts,
            on_submit=self.on_secret_locked,
            timeout=self.timeout or 120.0,
        )
        self._ephemeral_pickers.append(picker)
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.send_message(
                picker.render_text(), view=picker, ephemeral=True
            )

    async def _skip_cb(self, interaction: discord.Interaction) -> None:
        if self.closed or self.on_skip_ranker is None:
            await ui.deny_interaction(
                interaction, "This ranking step is already closed."
            )
            return
        if interaction.user.id not in (self.host_id, self.ranker_id):
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Only the host or current Ranker can swap the Ranker.",
                    ephemeral=True,
                )
            return
        if self.on_skip_ranker(self.round_num):
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Swapping to the next Ranker!", ephemeral=True
                )
        else:
            await ui.deny_interaction(
                interaction, "This ranking step is already closed."
            )

    @override
    async def on_error(
        self,
        interaction: discord.Interaction,
        error: Exception,
        item: discord.ui.Item[RankerOpenView],
        /,
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            item,
            message="⚠️ That Priorities button hit a snag — try again.",
        )

    @override
    async def on_timeout(self) -> None:
        await ui.expire_view(self)


class TeamDraftView(discord.ui.View):
    """Public live-draft board during DISCUSSING.

    Everyone talks it out together while the designated Captain arranges #1..#5
    live on the shared message before locking in. Any non-Ranker teammate can
    click Take Over if the Captain is AFK. The Ranker is locked out.
    """

    def __init__(
        self,
        *,
        state: PrioritiesState,
        names: Mapping[int, str],
        on_draft_change: Callable[[int, int, tuple[int, ...]], PrioritiesState | None],
        on_take_over: Callable[[int, int], PrioritiesState | None],
        on_lock: Callable[[int, int, tuple[int, ...]], bool],
        timeout: float = 150.0,
    ) -> None:
        super().__init__(timeout=timeout)
        pub = public_view(state)
        self.round_num = pub.round_num
        self.ranker_id = pub.ranker_id
        self.captain_id = pub.captain_id
        self.card_texts = pub.card_texts
        self.players_board = pub.players_board
        self.capy_board = pub.capy_board
        self.draft: list[int] = list(pub.team_draft)
        self.names = dict(names)
        self.multi_player = len(state.players) > 1
        self.on_draft_change = on_draft_change
        self.on_take_over = on_take_over
        self.on_lock = on_lock
        self.locked = False
        self.closed = False
        self.message: discord.Message | None = None
        self._rebuild()

    def _rebuild(self) -> None:
        self.clear_items()
        for idx, card_text in enumerate(self.card_texts[:HAND_SIZE]):
            slot = self.draft.index(idx) + 1 if idx in self.draft else None
            if slot is not None:
                label = trim_label(f"{RANK_SHORT[slot - 1]} {card_text}")
                style = discord.ButtonStyle.success
                disabled = True
            else:
                label = trim_label(f"{idx + 1}. {card_text}")
                style = discord.ButtonStyle.secondary
                disabled = self.locked or self.closed
            btn: discord.ui.Button[TeamDraftView] = discord.ui.Button(
                label=label, style=style, disabled=disabled, row=0
            )
            btn.callback = self._make_pick_cb(idx)
            self.add_item(btn)

        undo_btn: discord.ui.Button[TeamDraftView] = discord.ui.Button(
            label="↩️ Undo",
            style=discord.ButtonStyle.secondary,
            disabled=self.locked or self.closed or not self.draft,
            row=1,
        )
        undo_btn.callback = self._undo_cb
        self.add_item(undo_btn)

        clear_btn: discord.ui.Button[TeamDraftView] = discord.ui.Button(
            label="🔄 Clear",
            style=discord.ButtonStyle.danger,
            disabled=self.locked or self.closed or not self.draft,
            row=1,
        )
        clear_btn.callback = self._clear_cb
        self.add_item(clear_btn)

        lock_btn: discord.ui.Button[TeamDraftView] = discord.ui.Button(
            label="✅ Lock Team Guess",
            style=discord.ButtonStyle.primary,
            disabled=self.locked or self.closed or len(self.draft) != HAND_SIZE,
            row=1,
        )
        lock_btn.callback = self._lock_cb
        self.add_item(lock_btn)

        if self.multi_player:
            takeover_btn: discord.ui.Button[TeamDraftView] = discord.ui.Button(
                label="🫡 Take Over",
                style=discord.ButtonStyle.secondary,
                disabled=self.locked or self.closed,
                row=1,
            )
            takeover_btn.callback = self._takeover_cb
            self.add_item(takeover_btn)

    def render_text(self) -> str:
        ranker_name = self.names.get(self.ranker_id or 0, "Ranker")
        captain_name = self.names.get(self.captain_id or 0, "Captain")
        lines = [
            f"## 🗣️ Round {self.round_num} — Guess **{ranker_name}**'s Priorities!",
            render_boards(self.players_board, self.capy_board),
            "",
            f"🤫 **{ranker_name}** has locked in (no hints!). "
            f"Discuss together — **{captain_name}** arranges the board:",
            "",
        ]
        for pos in range(HAND_SIZE):
            if pos < len(self.draft):
                lines.append(
                    f"{RANK_LABELS[pos]}: **{self.card_texts[self.draft[pos]]}**"
                )
            elif pos == len(self.draft):
                lines.append(f"{RANK_LABELS[pos]}: 👈 *next pick*")
            else:
                lines.append(f"{RANK_LABELS[pos]}: ·")
        unplaced = [
            f"`{i + 1}. {text}`"
            for i, text in enumerate(self.card_texts)
            if i not in self.draft
        ]
        if unplaced:
            lines.append("")
            lines.append("Remaining cards: " + " · ".join(unplaced))
        return "\n".join(lines)[:1950]

    def _reject_reason(self, user_id: int) -> str | None:
        if self.closed or self.locked:
            return "This round's board is already locked!"
        if self.multi_player and user_id == self.ranker_id:
            return "Shhh — you're the Ranker! Keep a poker face and let the team guess!"
        if user_id != self.captain_id:
            captain_name = self.names.get(self.captain_id or 0, "the Captain")
            return (
                f"**{captain_name}** currently holds the controls — "
                "talk it out, or click **🫡 Take Over** if they're AFK!"
            )
        return None

    def _make_pick_cb(self, idx: int):
        async def callback(interaction: discord.Interaction) -> None:
            if not can_post(interaction.channel):
                return
            reason = self._reject_reason(interaction.user.id)
            if reason is not None:
                with contextlib.suppress(discord.NotFound, discord.HTTPException):
                    await interaction.response.send_message(reason, ephemeral=True)
                return
            if idx in self.draft or len(self.draft) >= HAND_SIZE:
                with contextlib.suppress(discord.NotFound, discord.HTTPException):
                    await interaction.response.defer()
                return
            candidate = (*self.draft, idx)
            updated = self.on_draft_change(
                self.round_num, interaction.user.id, candidate
            )
            if updated is None:
                with contextlib.suppress(discord.NotFound, discord.HTTPException):
                    await interaction.response.send_message(
                        "That board update is no longer valid.", ephemeral=True
                    )
                return
            self.draft = list(updated.team_draft)
            self._rebuild()
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.edit_message(
                    content=self.render_text(), view=self
                )

        return callback

    async def _undo_cb(self, interaction: discord.Interaction) -> None:
        if not can_post(interaction.channel):
            return
        reason = self._reject_reason(interaction.user.id)
        if reason is not None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(reason, ephemeral=True)
            return
        if not self.draft:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.defer()
            return
        candidate = tuple(self.draft[:-1])
        updated = self.on_draft_change(self.round_num, interaction.user.id, candidate)
        if updated is None:
            await ui.deny_interaction(
                interaction, "That board update is no longer valid."
            )
            return
        self.draft = list(updated.team_draft)
        self._rebuild()
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.edit_message(
                content=self.render_text(), view=self
            )

    async def _clear_cb(self, interaction: discord.Interaction) -> None:
        if not can_post(interaction.channel):
            return
        reason = self._reject_reason(interaction.user.id)
        if reason is not None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(reason, ephemeral=True)
            return
        updated = self.on_draft_change(self.round_num, interaction.user.id, ())
        if updated is None:
            await ui.deny_interaction(
                interaction, "That board update is no longer valid."
            )
            return
        self.draft = []
        self._rebuild()
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.edit_message(
                content=self.render_text(), view=self
            )

    async def _takeover_cb(self, interaction: discord.Interaction) -> None:
        if not can_post(interaction.channel):
            await ui.deny_interaction(
                interaction, "Capyslop isn't enabled in this channel."
            )
            return
        if self.closed or self.locked:
            await ui.deny_interaction(
                interaction, "This round's board is already locked!"
            )
            return
        uid = interaction.user.id
        if self.multi_player and uid == self.ranker_id:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Nice try — the Ranker can't hijack the team board!",
                    ephemeral=True,
                )
            return
        updated = self.on_take_over(self.round_num, uid)
        if updated is None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Only players in this game can take over Captain controls.",
                    ephemeral=True,
                )
            return
        self.captain_id = updated.captain_id
        self.names.setdefault(
            uid, clean_answer(interaction.user.display_name) or "Friend"
        )
        self._rebuild()
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.edit_message(
                content=self.render_text(), view=self
            )

    async def _lock_cb(self, interaction: discord.Interaction) -> None:
        if not can_post(interaction.channel):
            return
        reason = self._reject_reason(interaction.user.id)
        if reason is not None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(reason, ephemeral=True)
            return
        if len(self.draft) != HAND_SIZE:
            await ui.deny_interaction(
                interaction, f"Place all {HAND_SIZE} cards before locking in."
            )
            return
        if not self.on_lock(self.round_num, interaction.user.id, tuple(self.draft)):
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "This round is already finished!", ephemeral=True
                )
            return
        self.locked = True
        self.closed = True
        self._rebuild()
        self.stop()
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.edit_message(
                content=self.render_text() + "\n\n🔒 **Team guess locked in!**",
                view=None,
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
        item: discord.ui.Item[TeamDraftView],
        /,
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            item,
            message="⚠️ That Priorities board action failed — try again.",
        )

    @override
    async def on_timeout(self) -> None:
        await ui.expire_view(self)


def assert_view_v10_limits(view: discord.ui.View) -> None:
    """Verify Discord API v10 component invariants programmatically."""
    rows: dict[int, int] = {}
    for item in view.children:
        row = item.row if item.row is not None else 0
        rows[row] = rows.get(row, 0) + 1
        if isinstance(item, discord.ui.Button) and item.label is not None:
            assert len(item.label) <= MAX_BUTTON_LABEL, (
                f"Button label exceeds {MAX_BUTTON_LABEL} chars: {item.label!r}"
            )
            if item.custom_id is not None:
                assert len(item.custom_id) <= 100
    assert len(rows) <= 5, f"View exceeds 5 ActionRows: {rows}"
    for row_idx, count in rows.items():
        assert 0 <= row_idx < 5, f"Invalid ActionRow index: {row_idx}"
        assert count <= 5, f"ActionRow {row_idx} exceeds 5 items: {count}"


def check_phase_is_public_safe(state: PrioritiesState, rendered: str) -> None:
    """Helper assertion used by tests: no hidden letters leaked pre-reveal."""
    if state.phase in (
        PrioritiesPhase.LOBBY,
        PrioritiesPhase.RANKING,
        PrioritiesPhase.DISCUSSING,
    ):
        assert "→ Players get" not in rendered
        assert "→ Capy steals" not in rendered
