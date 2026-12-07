"""Playable five-colour Hanabi for Discord: solo with bots and multiplayer."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import random
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Literal, override

import discord
from discord.ext import commands

from friendbot import hanabi_text as text
from friendbot import say, ui
from friendbot.hanabi_engine import (
    BOT_NAMES,
    MAX_CLUES,
    MAX_PLAYERS,
    MIN_PLAYERS,
    ClueMove,
    HanabiState,
    Move,
    Rules,
    Seat,
    TurnRecord,
    clue_preview,
    deal,
    legal_moves,
    memory_move,
    move_warning,
    over,
    quick_play_slot,
    slot_analysis,
)
from friendbot.limits import can_post
from friendbot.party import name_of
from friendbot.phases import HanabiPhase
from friendbot.storage import Store

log = logging.getLogger(__name__)

IDLE_SECONDS = 3600.0
EPHEMERAL_TIMEOUT = 840.0
BUMP_COOLDOWN = 10.0
DEFAULT_SOLO_PLAYERS = 3
MAX_BOT_TURNS = 120
RECENT_LIMIT = 6
MAX_BODY_CHARS = 3950
MENTION_RE = re.compile(r"^<@!?(\d+)>$")

COLOUR_ALIASES: dict[str, int] = {
    "r": 0,
    "red": 0,
    "y": 1,
    "yellow": 1,
    "g": 2,
    "green": 2,
    "b": 3,
    "blue": 3,
    "w": 4,
    "white": 4,
}


def _next_bot_name(seats: list[Seat]) -> str:
    taken = {s.name for s in seats}
    for name in BOT_NAMES:
        if name not in taken:
            return name
    return f"Bot {len(seats) + 1}"


def _fill_bots(seats: list[Seat], total: int) -> tuple[Seat, ...]:
    result = list(seats)
    while len(result) < total:
        result.append(Seat(_next_bot_name(result)))
    return tuple(result)


def _static_card(body: str) -> discord.ui.LayoutView:
    safe_body = body or "🎆 Hanabi"
    if len(safe_body) > MAX_BODY_CHARS:
        safe_body = safe_body[: MAX_BODY_CHARS - 1] + "…"
    view = discord.ui.LayoutView(timeout=None)
    view.add_item(
        discord.ui.Container(
            discord.ui.TextDisplay(safe_body),
            accent_colour=ui.FRIENDS,
        )
    )
    return view


async def _send_ephemeral_view(
    interaction: discord.Interaction, view: discord.ui.LayoutView
) -> None:
    """Send an ephemeral view without crashing if the interaction token expired."""
    with contextlib.suppress(discord.HTTPException):
        if interaction.response.is_done():
            await interaction.followup.send(
                view=view, ephemeral=True, allowed_mentions=ui.NONE
            )
        else:
            await interaction.response.send_message(
                view=view, ephemeral=True, allowed_mentions=ui.NONE
            )


async def _reply_ephemeral(interaction: discord.Interaction, body: str) -> None:
    await _send_ephemeral_view(interaction, _static_card(body))


async def _edit_public_or_fallback(
    interaction: discord.Interaction,
    view: discord.ui.LayoutView,
    message: discord.Message | None,
) -> None:
    """Edit the interaction's public message, falling back to direct message edit."""
    try:
        await interaction.response.edit_message(view=view, allowed_mentions=ui.NONE)
        return
    except discord.HTTPException:
        pass
    if message is not None:
        with contextlib.suppress(discord.HTTPException):
            await message.edit(view=view, allowed_mentions=ui.NONE)


async def _edit_or_ephemeral(
    interaction: discord.Interaction, view: discord.ui.LayoutView
) -> None:
    """Edit interaction message, falling back to a fresh ephemeral if token expired."""
    try:
        await interaction.response.edit_message(view=view, allowed_mentions=ui.NONE)
    except discord.HTTPException:
        await _send_ephemeral_view(interaction, view)


@dataclass
class HanabiSession:
    channel_id: int
    guild_id: int | None
    host_id: int
    host_name: str
    phase: HanabiPhase
    rules: Rules = field(default_factory=Rules)
    lobby_seats: list[Seat] = field(default_factory=list)
    state: HanabiState | None = None
    recent: list[TurnRecord] = field(default_factory=list)
    moved: float = field(default_factory=time.monotonic)
    last_bump: float = 0.0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    view: _HanabiCard | None = None
    message: discord.Message | None = None
    abandoned: bool = False

    def is_live(self) -> bool:
        return (
            self.phase is not HanabiPhase.ENDED
            and time.monotonic() - self.moved < IDLE_SECONDS
        )

    def has_user(self, user_id: int) -> bool:
        if self.state is not None:
            return self.state.seat_of(user_id) is not None
        return any(s.user_id == user_id for s in self.lobby_seats)

    def seat_count(self) -> int:
        return self.state.players if self.state is not None else len(self.lobby_seats)

    def rules_locked(self) -> bool:
        return self.state is not None and len(self.state.history) > 0


def advance_bots(session: HanabiSession) -> list[TurnRecord]:
    state = session.state
    if state is None:
        return []
    bot_turns: list[TurnRecord] = []
    for _ in range(MAX_BOT_TURNS):
        if over(state.board):
            break
        if not state.seats[state.board.p].is_bot:
            break
        advice = memory_move(state)
        rec = state.step(advice.move)
        bot_turns.append(rec)
    if bot_turns:
        session.recent = [*session.recent, *bot_turns][-RECENT_LIMIT:]
    return bot_turns


class _HanabiCard(discord.ui.LayoutView):
    def __init__(
        self, *, timeout: float | None = IDLE_SECONDS, ephemeral: bool = False
    ) -> None:
        super().__init__(timeout=timeout)
        self.closed = False
        self.ephemeral = ephemeral
        self.message: discord.Message | None = None

    def render_body(self) -> str:
        return ""

    def action_rows(self) -> list[discord.ui.ActionRow[_HanabiCard]]:
        return []

    def rebuild(self) -> None:
        self.clear_items()
        body = self.render_body() or "🎆 Hanabi"
        if len(body) > MAX_BODY_CHARS:
            body = body[: MAX_BODY_CHARS - 1] + "…"
        parts: list[discord.ui.Item[_HanabiCard]] = [discord.ui.TextDisplay(body)]
        if not self.closed:
            rows = self.action_rows()
            if rows:
                parts.append(discord.ui.Separator(visible=False))
                parts.extend(rows)
        self.add_item(discord.ui.Container(*parts, accent_colour=ui.FRIENDS))

    @override
    async def interaction_check(self, interaction: discord.Interaction, /) -> bool:
        return can_post(interaction.channel)

    @override
    async def on_error(
        self,
        interaction: discord.Interaction,
        error: Exception,
        item: discord.ui.Item[_HanabiCard],
        /,
    ) -> None:
        if isinstance(error, discord.NotFound):
            log.warning("Hanabi interaction expired on %s", type(item).__name__)
            return
        log.exception("Hanabi view error on %s", type(item).__name__, exc_info=error)
        await _reply_ephemeral(
            interaction, "⚠️ That Hanabi action hit a snag — tap Refresh and try again."
        )

    @override
    async def on_timeout(self) -> None:
        self.closed = True
        self.rebuild()
        if self.ephemeral:
            return
        message = self.message
        if message is None or not can_post(message.channel):
            return
        with contextlib.suppress(discord.HTTPException):
            await message.edit(view=self, allowed_mentions=ui.NONE)


async def close_card(view: _HanabiCard) -> None:
    view.stop()
    await view.on_timeout()


class _CallbackButton(discord.ui.Button[_HanabiCard]):
    def __init__(
        self,
        label: str,
        *,
        style: discord.ButtonStyle = ui.SECONDARY,
        disabled: bool = False,
        handler: Callable[[discord.Interaction], Awaitable[None]],
    ) -> None:
        super().__init__(label=label[: ui.BUTTON], style=style, disabled=disabled)
        self._handler = handler

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        await self._handler(interaction)


class _MoveSelect(discord.ui.Select[_HanabiCard]):
    def __init__(
        self,
        placeholder: str,
        options: list[discord.SelectOption],
        moves_by_value: dict[str, Move],
        cog: Hanabi,
        session: HanabiSession,
        viewer: int,
        expected_turn: int,
        *,
        ephemeral: bool,
    ) -> None:
        super().__init__(placeholder=placeholder[: ui.OPTION], options=options[:25])
        self._moves = moves_by_value
        self._cog = cog
        self._session = session
        self._viewer = viewer
        self._expected_turn = expected_turn
        self._ephemeral = ephemeral

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        if not self.values or self.values[0] not in self._moves:
            await _reply_ephemeral(interaction, text.STALE_MENU)
            return
        move = self._moves[self.values[0]]
        await self._cog.handle_move_interaction(
            interaction,
            self._session,
            self._viewer,
            move,
            expected_turn=self._expected_turn,
            ephemeral=self._ephemeral,
        )


class HanabiConfirmView(_HanabiCard):
    """Selective preview-before-commit confirmation for risky moves."""

    def __init__(
        self,
        cog: Hanabi,
        session: HanabiSession,
        viewer: int,
        move: Move,
        warning: str,
        expected_turn: int,
    ) -> None:
        super().__init__(timeout=ui.TIMEOUT, ephemeral=True)
        self.cog = cog
        self.session = session
        self.viewer = viewer
        self.move = move
        self.warning = warning
        self.expected_turn = expected_turn
        self.rebuild()

    @override
    def render_body(self) -> str:
        state = self.session.state
        if state is None:
            return text.NONE
        return text.render_risk_confirm(state, self.move, self.warning)

    @override
    def action_rows(self) -> list[discord.ui.ActionRow[_HanabiCard]]:
        return [
            discord.ui.ActionRow(
                _CallbackButton(
                    "⚠️ Confirm anyway",
                    style=discord.ButtonStyle.danger,
                    handler=self._confirm,
                ),
                _CallbackButton("↩️ Cancel", style=ui.SECONDARY, handler=self._cancel),
            )
        ]

    async def _confirm(self, interaction: discord.Interaction) -> None:
        await self.cog.handle_move_interaction(
            interaction,
            self.session,
            self.viewer,
            self.move,
            expected_turn=self.expected_turn,
            ephemeral=True,
            confirmed=True,
        )

    async def _cancel(self, interaction: discord.Interaction) -> None:
        self.closed = True
        self.stop()
        done = _static_card("↩️ Move cancelled — pick another move on the table.")
        await _edit_or_ephemeral(interaction, done)


class HanabiRulesView(_HanabiCard):
    def __init__(
        self,
        cog: Hanabi,
        session: HanabiSession,
        *,
        can_edit: bool,
    ) -> None:
        super().__init__(timeout=ui.TIMEOUT, ephemeral=True)
        self.cog = cog
        self.session = session
        self.can_edit = can_edit
        self.rebuild()

    @override
    def render_body(self) -> str:
        return text.render_rules(
            self.session.rules,
            max(self.session.seat_count(), MIN_PLAYERS),
            locked=self.session.rules_locked(),
        )

    @override
    def action_rows(self) -> list[discord.ui.ActionRow[_HanabiCard]]:
        if not self.can_edit or self.session.rules_locked():
            return []
        rules = self.session.rules
        players = self.session.seat_count()
        num_btn = _CallbackButton(
            f"Number play clues: {'On' if rules.number_play else 'Off'}",
            style=ui.PRIMARY if rules.number_play else ui.SECONDARY,
            handler=self._toggle_number,
        )
        rem_btn = _CallbackButton(
            f"Colour to anyone: {'On' if rules.remember_colour else 'Off'}",
            style=ui.PRIMARY if rules.remember_colour else ui.SECONDARY,
            disabled=players < 3,
            handler=self._toggle_remember,
        )
        return [discord.ui.ActionRow(num_btn, rem_btn)]

    async def _apply_rules(
        self, interaction: discord.Interaction, new_rules: Rules
    ) -> None:
        async with self.session.lock:
            if self.session.rules_locked() or self.session.phase is HanabiPhase.ENDED:
                await _reply_ephemeral(interaction, text.ONLY_BEFORE_START)
                return
            self.session.rules = new_rules
            if self.session.state is not None:
                self.session.state.rules = new_rules
            self.session.moved = time.monotonic()
            self.rebuild()
            await _edit_or_ephemeral(interaction, self)
            await self.cog.refresh_public(self.session)

    async def _toggle_number(self, interaction: discord.Interaction) -> None:
        r = self.session.rules
        await self._apply_rules(
            interaction,
            Rules(
                use_signal=r.use_signal,
                number_play=not r.number_play,
                remember_colour=r.remember_colour,
            ),
        )

    async def _toggle_remember(self, interaction: discord.Interaction) -> None:
        r = self.session.rules
        await self._apply_rules(
            interaction,
            Rules(
                use_signal=r.use_signal,
                number_play=r.number_play,
                remember_colour=not r.remember_colour,
            ),
        )


class HanabiLobbyView(_HanabiCard):
    def __init__(self, cog: Hanabi, session: HanabiSession) -> None:
        super().__init__(timeout=IDLE_SECONDS)
        self.cog = cog
        self.session = session
        self.rebuild()

    @override
    def render_body(self) -> str:
        return text.render_lobby(
            self.session.lobby_seats, self.session.rules, self.session.host_name
        )

    @override
    def action_rows(self) -> list[discord.ui.ActionRow[_HanabiCard]]:
        seats = self.session.lobby_seats
        full = len(seats) >= MAX_PLAYERS
        has_bot = any(s.is_bot for s in seats)
        can_start = MIN_PLAYERS <= len(seats) <= MAX_PLAYERS
        only_host = len(seats) == 1
        row1_buttons: list[discord.ui.Button[_HanabiCard]] = [
            _CallbackButton("✋ Join", disabled=full, handler=self._join),
        ]
        if only_host:
            row1_buttons.append(
                _CallbackButton(
                    "🤖 Solo (3p)", style=ui.PRIMARY, handler=self._start_solo
                )
            )
        row1_buttons.append(
            _CallbackButton(
                "🎆 Start",
                style=ui.SECONDARY if only_host else ui.PRIMARY,
                disabled=not can_start,
                handler=self._start,
            )
        )
        row1_buttons.append(_CallbackButton("⚙️ Rules", handler=self._rules))
        row1_buttons.append(
            _CallbackButton(
                "🛑 Cancel",
                style=discord.ButtonStyle.danger,
                handler=self._cancel,
            )
        )
        row2 = discord.ui.ActionRow(
            _CallbackButton("🚪 Leave", handler=self._leave),
            _CallbackButton("🤖 +Bot", disabled=full, handler=self._add_bot),
            _CallbackButton("🤖 -Bot", disabled=not has_bot, handler=self._remove_bot),
        )
        return [discord.ui.ActionRow(*row1_buttons[: ui.ROW]), row2]

    async def _join(self, interaction: discord.Interaction) -> None:
        async with self.session.lock:
            if self.session.phase is not HanabiPhase.LOBBY:
                await _reply_ephemeral(interaction, text.LOBBY_CLOSED)
                return
            uid = interaction.user.id
            if self.session.has_user(uid):
                await _reply_ephemeral(interaction, "🎆 You are already at this table.")
                return
            if len(self.session.lobby_seats) >= MAX_PLAYERS:
                await _reply_ephemeral(interaction, text.LOBBY_FULL)
                return
            self.session.lobby_seats.append(Seat(name_of(interaction.user), uid))
            self.session.moved = time.monotonic()
            self.rebuild()
            await _edit_public_or_fallback(interaction, self, self.session.message)

    async def _leave(self, interaction: discord.Interaction) -> None:
        async with self.session.lock:
            if self.session.phase is not HanabiPhase.LOBBY:
                await _reply_ephemeral(interaction, text.LOBBY_CLOSED)
                return
            uid = interaction.user.id
            if uid == self.session.host_id:
                await _reply_ephemeral(
                    interaction, "🎆 Host cannot leave — tap Cancel to close the lobby."
                )
                return
            before = len(self.session.lobby_seats)
            self.session.lobby_seats = [
                s for s in self.session.lobby_seats if s.user_id != uid
            ]
            if len(self.session.lobby_seats) == before:
                await _reply_ephemeral(interaction, text.NOT_PLAYER)
                return
            self.session.moved = time.monotonic()
            self.rebuild()
            await _edit_public_or_fallback(interaction, self, self.session.message)

    async def _add_bot(self, interaction: discord.Interaction) -> None:
        async with self.session.lock:
            if self.session.phase is not HanabiPhase.LOBBY:
                await _reply_ephemeral(interaction, text.LOBBY_CLOSED)
                return
            if interaction.user.id != self.session.host_id:
                await _reply_ephemeral(
                    interaction, "🎆 Only the table host can add bots."
                )
                return
            if len(self.session.lobby_seats) >= MAX_PLAYERS:
                await _reply_ephemeral(interaction, text.LOBBY_FULL)
                return
            self.session.lobby_seats.append(
                Seat(_next_bot_name(self.session.lobby_seats))
            )
            self.session.moved = time.monotonic()
            self.rebuild()
            await _edit_public_or_fallback(interaction, self, self.session.message)

    async def _remove_bot(self, interaction: discord.Interaction) -> None:
        async with self.session.lock:
            if self.session.phase is not HanabiPhase.LOBBY:
                await _reply_ephemeral(interaction, text.LOBBY_CLOSED)
                return
            if interaction.user.id != self.session.host_id:
                await _reply_ephemeral(
                    interaction, "🎆 Only the table host can remove bots."
                )
                return
            removed = False
            for i in range(len(self.session.lobby_seats) - 1, -1, -1):
                if self.session.lobby_seats[i].is_bot:
                    self.session.lobby_seats.pop(i)
                    removed = True
                    break
            if not removed:
                await _reply_ephemeral(interaction, text.NO_BOTS)
                return
            self.session.moved = time.monotonic()
            self.rebuild()
            await _edit_public_or_fallback(interaction, self, self.session.message)

    async def _rules(self, interaction: discord.Interaction) -> None:
        can_edit = interaction.user.id == self.session.host_id
        view = HanabiRulesView(self.cog, self.session, can_edit=can_edit)
        await _send_ephemeral_view(interaction, view)

    async def _launch_with_seats(
        self, interaction: discord.Interaction, seats: tuple[Seat, ...]
    ) -> None:
        self.session.state = deal(seats, self.cog.rng, self.session.rules)
        self.session.phase = HanabiPhase.PLAYING
        self.session.recent = []
        self.session.moved = time.monotonic()
        advance_bots(self.session)
        new_view = self.cog.build_public_view(self.session)
        new_view.message = self.session.message
        self.stop()
        self.session.view = new_view
        await _edit_public_or_fallback(interaction, new_view, self.session.message)

    async def _start_solo(self, interaction: discord.Interaction) -> None:
        async with self.session.lock:
            if self.session.phase is not HanabiPhase.LOBBY:
                await _reply_ephemeral(interaction, text.LOBBY_CLOSED)
                return
            if interaction.user.id != self.session.host_id:
                await _reply_ephemeral(
                    interaction, "🎆 Only the table host can start solo."
                )
                return
            seats = _fill_bots(self.session.lobby_seats[:1], DEFAULT_SOLO_PLAYERS)
            await self._launch_with_seats(interaction, seats)

    async def _start(self, interaction: discord.Interaction) -> None:
        async with self.session.lock:
            if self.session.phase is not HanabiPhase.LOBBY:
                await _reply_ephemeral(interaction, text.LOBBY_CLOSED)
                return
            if interaction.user.id != self.session.host_id:
                await _reply_ephemeral(
                    interaction, "🎆 Only the table host can start the game."
                )
                return
            if len(self.session.lobby_seats) < MIN_PLAYERS:
                await _reply_ephemeral(interaction, text.LOBBY_NEED_TWO)
                return
            await self._launch_with_seats(interaction, tuple(self.session.lobby_seats))

    async def _cancel(self, interaction: discord.Interaction) -> None:
        async with self.session.lock:
            if self.session.phase is not HanabiPhase.LOBBY:
                await _reply_ephemeral(interaction, text.LOBBY_CLOSED)
                return
            if interaction.user.id != self.session.host_id:
                await _reply_ephemeral(
                    interaction, "🎆 Only the table host can cancel the lobby."
                )
                return
            self.session.phase = HanabiPhase.ENDED
            self.cog.sessions.pop(self.session.channel_id, None)
            self.closed = True
            self.stop()
            done = _static_card("🎆 Hanabi lobby cancelled.")
            await _edit_public_or_fallback(interaction, done, self.session.message)


class HanabiPlayView(_HanabiCard):
    """Player table view: public in solo mode, ephemeral in multiplayer."""

    def __init__(
        self,
        cog: Hanabi,
        session: HanabiSession,
        viewer: int,
        *,
        ephemeral: bool,
        solo: bool,
    ) -> None:
        super().__init__(
            timeout=EPHEMERAL_TIMEOUT if ephemeral else IDLE_SECONDS,
            ephemeral=ephemeral,
        )
        self.cog = cog
        self.session = session
        self.viewer = viewer
        self.solo = solo
        self.expected_turn = (
            len(session.state.history) if session.state is not None else 0
        )
        self.rebuild()

    @override
    def render_body(self) -> str:
        state = self.session.state
        if state is None:
            return text.NONE
        if self.session.phase is HanabiPhase.ENDED:
            return text.render_game_over(
                state, self.session.recent, abandoned=self.session.abandoned
            )
        return text.render_player_view(
            state, self.viewer, self.session.recent, solo=self.solo
        )

    def _clue_select(
        self, state: HanabiState, kind: Literal["color", "rank"]
    ) -> _MoveSelect | None:
        # Order clues by turn offset so the next player is always at the top.
        raw_clues: list[ClueMove] = []
        for move in legal_moves(state.board):
            if move[0] == "play" or move[0] == "discard":
                continue
            if move[0] == kind:
                raw_clues.append(move)
        n = state.players
        actor = state.board.p
        raw_clues.sort(key=lambda m: ((m[2] - actor) % n, m[1]))

        options: list[discord.SelectOption] = []
        mapping: dict[str, Move] = {}
        for clue in raw_clues:
            preview = clue_preview(state, clue)
            label, desc = text.clue_option_text(state, preview)
            key = f"{kind}:{clue[1]}:{clue[2]}"
            mapping[key] = clue
            emoji = text.SUIT_EMOJI[clue[1]] if kind == "color" else None
            options.append(
                discord.SelectOption(
                    label=label, value=key, description=desc, emoji=emoji
                )
            )
        if not options:
            return None
        placeholder = (
            "🎨 Clue a colour..." if kind == "color" else "🔢 Clue a number..."
        )
        return _MoveSelect(
            placeholder,
            options,
            mapping,
            self.cog,
            self.session,
            self.viewer,
            self.expected_turn,
            ephemeral=self.ephemeral,
        )

    @override
    def action_rows(self) -> list[discord.ui.ActionRow[_HanabiCard]]:
        state = self.session.state
        if state is None or self.session.phase is not HanabiPhase.PLAYING:
            return []
        self.expected_turn = len(state.history)
        rows: list[discord.ui.ActionRow[_HanabiCard]] = []
        my_turn = self.viewer == state.board.p
        quick = quick_play_slot(state, self.viewer) if my_turn else None

        if my_turn:
            infos = slot_analysis(state, self.viewer)
            play_opts: list[discord.SelectOption] = []
            play_map: dict[str, Move] = {}
            for info in infos:
                label, desc = text.play_option_text(info)
                key = f"play:{info.slot}"
                play_map[key] = ("play", info.slot)
                play_opts.append(
                    discord.SelectOption(label=label, value=key, description=desc)
                )
            if play_opts:
                rows.append(
                    discord.ui.ActionRow(
                        _MoveSelect(
                            "▶ Play a card...",
                            play_opts,
                            play_map,
                            self.cog,
                            self.session,
                            self.viewer,
                            self.expected_turn,
                            ephemeral=self.ephemeral,
                        )
                    )
                )
            if state.board.k < MAX_CLUES:
                disc_opts: list[discord.SelectOption] = []
                disc_map: dict[str, Move] = {}
                for info in infos:
                    label, desc = text.discard_option_text(info)
                    key = f"discard:{info.slot}"
                    disc_map[key] = ("discard", info.slot)
                    disc_opts.append(
                        discord.SelectOption(label=label, value=key, description=desc)
                    )
                if disc_opts:
                    rows.append(
                        discord.ui.ActionRow(
                            _MoveSelect(
                                "♻️ Discard a card...",
                                disc_opts,
                                disc_map,
                                self.cog,
                                self.session,
                                self.viewer,
                                self.expected_turn,
                                ephemeral=self.ephemeral,
                            )
                        )
                    )
            if state.board.k > 0:
                colour_sel = self._clue_select(state, "color")
                if colour_sel is not None:
                    rows.append(discord.ui.ActionRow(colour_sel))
                rank_sel = self._clue_select(state, "rank")
                if rank_sel is not None:
                    rows.append(discord.ui.ActionRow(rank_sel))

        buttons: list[discord.ui.Button[_HanabiCard]] = []
        if quick is not None:
            q_slot, q_kind = quick
            q_label = (
                f"▶ Play #{q_slot + 1}"
                if q_kind == "signalled"
                else f"✓ Play #{q_slot + 1}"
            )
            buttons.append(
                _CallbackButton(
                    q_label,
                    style=ui.PRIMARY,
                    handler=self._make_quick_play(q_slot),
                )
            )
        if self.ephemeral:
            buttons.append(
                _CallbackButton(
                    "🔄 Refresh",
                    style=ui.SECONDARY if quick is not None else ui.PRIMARY,
                    handler=self._refresh_view,
                )
            )
        if my_turn:
            buttons.append(_CallbackButton("💡 Hint", handler=self._hint))
        buttons.append(_CallbackButton("📊 Odds", handler=self._odds))
        if self.solo:
            buttons.append(_CallbackButton("⚙️ Rules", handler=self._rules))
            if len(buttons) < ui.ROW:
                buttons.append(
                    _CallbackButton(
                        "🛑 End", style=discord.ButtonStyle.danger, handler=self._end
                    )
                )
        if buttons:
            rows.append(discord.ui.ActionRow(*buttons[: ui.ROW]))
        return rows

    def _make_quick_play(
        self, slot: int
    ) -> Callable[[discord.Interaction], Awaitable[None]]:
        turn_stamp = self.expected_turn

        async def _handler(interaction: discord.Interaction) -> None:
            await self.cog.handle_move_interaction(
                interaction,
                self.session,
                self.viewer,
                ("play", slot),
                expected_turn=turn_stamp,
                ephemeral=self.ephemeral,
            )

        return _handler

    def _is_owner(self, interaction: discord.Interaction) -> bool:
        state = self.session.state
        if state is None:
            return False
        return state.seats[self.viewer].user_id == interaction.user.id

    async def _refresh_view(self, interaction: discord.Interaction) -> None:
        if not self._is_owner(interaction):
            await _reply_ephemeral(interaction, text.NOT_PLAYER)
            return
        self.rebuild()
        await _edit_or_ephemeral(interaction, self)

    async def _hint(self, interaction: discord.Interaction) -> None:
        state = self.session.state
        if state is None or self.session.phase is not HanabiPhase.PLAYING:
            await _reply_ephemeral(interaction, text.NONE)
            return
        if not self._is_owner(interaction):
            await _reply_ephemeral(interaction, text.NOT_PLAYER)
            return
        if state.board.p != self.viewer:
            await _reply_ephemeral(interaction, text.NOT_TURN)
            return
        advice = memory_move(state)
        await _reply_ephemeral(interaction, text.render_hint(state, advice))

    async def _odds(self, interaction: discord.Interaction) -> None:
        state = self.session.state
        if state is None or self.session.phase is not HanabiPhase.PLAYING:
            await _reply_ephemeral(interaction, text.NONE)
            return
        if not self._is_owner(interaction):
            await _reply_ephemeral(interaction, text.NOT_PLAYER)
            return
        await _reply_ephemeral(interaction, text.render_odds(state, self.viewer))

    async def _rules(self, interaction: discord.Interaction) -> None:
        can_edit = interaction.user.id == self.session.host_id
        view = HanabiRulesView(self.cog, self.session, can_edit=can_edit)
        await _send_ephemeral_view(interaction, view)

    async def _end(self, interaction: discord.Interaction) -> None:
        if not self._is_owner(interaction):
            await _reply_ephemeral(interaction, text.NOT_PLAYER)
            return
        await self.cog.end_session_interaction(interaction, self.session)


class HanabiPublicView(_HanabiCard):
    """Public channel card for multiplayer Hanabi (hides all human hands)."""

    def __init__(self, cog: Hanabi, session: HanabiSession) -> None:
        super().__init__(timeout=IDLE_SECONDS)
        self.cog = cog
        self.session = session
        self.rebuild()

    @override
    def render_body(self) -> str:
        state = self.session.state
        if state is None:
            return text.NONE
        return text.render_public_table(state, self.session.recent)

    @override
    def action_rows(self) -> list[discord.ui.ActionRow[_HanabiCard]]:
        if self.session.phase is not HanabiPhase.PLAYING:
            return []
        return [
            discord.ui.ActionRow(
                _CallbackButton(
                    "👀 My view & play", style=ui.PRIMARY, handler=self._peek
                ),
                _CallbackButton("📊 Odds", handler=self._odds),
                _CallbackButton("📌 Bump", handler=self._bump),
                _CallbackButton("⚙️ Rules", handler=self._rules),
                _CallbackButton(
                    "🛑 End", style=discord.ButtonStyle.danger, handler=self._end
                ),
            )
        ]

    async def _peek(self, interaction: discord.Interaction) -> None:
        state = self.session.state
        if state is None or self.session.phase is not HanabiPhase.PLAYING:
            await _reply_ephemeral(interaction, text.NONE)
            return
        seat = state.seat_of(interaction.user.id)
        if seat is None:
            await _reply_ephemeral(interaction, text.NOT_PLAYER)
            return
        private_view = HanabiPlayView(
            self.cog, self.session, seat, ephemeral=True, solo=False
        )
        await _send_ephemeral_view(interaction, private_view)

    async def _odds(self, interaction: discord.Interaction) -> None:
        state = self.session.state
        if state is None or self.session.phase is not HanabiPhase.PLAYING:
            await _reply_ephemeral(interaction, text.NONE)
            return
        seat = state.seat_of(interaction.user.id)
        if seat is None:
            await _reply_ephemeral(interaction, text.NOT_PLAYER)
            return
        await _reply_ephemeral(interaction, text.render_odds(state, seat))

    async def _bump(self, interaction: discord.Interaction) -> None:
        if not self.session.has_user(interaction.user.id):
            await _reply_ephemeral(interaction, text.NOT_PLAYER)
            return
        now = time.monotonic()
        if now - self.session.last_bump < BUMP_COOLDOWN:
            await _reply_ephemeral(
                interaction, "📌 Table was just bumped — scroll right below!"
            )
            return
        try:
            await interaction.response.defer()
        except discord.HTTPException:
            return
        channel = interaction.channel
        if isinstance(channel, discord.abc.Messageable):
            await self.cog.bump_public(self.session, channel)

    async def _rules(self, interaction: discord.Interaction) -> None:
        can_edit = interaction.user.id == self.session.host_id
        view = HanabiRulesView(self.cog, self.session, can_edit=can_edit)
        await _send_ephemeral_view(interaction, view)

    async def _end(self, interaction: discord.Interaction) -> None:
        if not self.session.has_user(interaction.user.id):
            await _reply_ephemeral(interaction, text.NOT_PLAYER)
            return
        await self.cog.end_session_interaction(interaction, self.session)


class HanabiEndView(_HanabiCard):
    """Final revealed table with a one-click rematch button."""

    def __init__(self, cog: Hanabi, session: HanabiSession) -> None:
        super().__init__(timeout=ui.TIMEOUT)
        self.cog = cog
        self.session = session
        self.rebuild()

    @override
    def render_body(self) -> str:
        state = self.session.state
        if state is None:
            return text.NONE
        return text.render_game_over(
            state, self.session.recent, abandoned=self.session.abandoned
        )

    @override
    def action_rows(self) -> list[discord.ui.ActionRow[_HanabiCard]]:
        if self.session.state is None:
            return []
        return [
            discord.ui.ActionRow(
                _CallbackButton(
                    "🎆 Play again", style=ui.PRIMARY, handler=self._rematch
                )
            )
        ]

    async def _rematch(self, interaction: discord.Interaction) -> None:
        async with self.session.lock:
            state = self.session.state
            if state is None or self.closed:
                await _reply_ephemeral(
                    interaction,
                    "🎆 A rematch was already started or this table closed.",
                )
                return
            if not self.session.has_user(interaction.user.id):
                await _reply_ephemeral(interaction, text.NOT_PLAYER)
                return
            existing = self.cog.sessions.get(self.session.channel_id)
            if existing is not None and existing.is_live():
                await _reply_ephemeral(interaction, text.BUSY)
                return
            self.closed = True
            self.stop()
            self.rebuild()
            await _edit_public_or_fallback(interaction, self, self.session.message)
            if existing is not None and existing.view is not None:
                await close_card(existing.view)
            fresh = HanabiSession(
                channel_id=self.session.channel_id,
                guild_id=self.session.guild_id,
                host_id=self.session.host_id,
                host_name=self.session.host_name,
                phase=HanabiPhase.PLAYING,
                rules=self.session.rules,
                state=deal(state.seats, self.cog.rng, self.session.rules),
            )
            advance_bots(fresh)
            self.cog.sessions[fresh.channel_id] = fresh
            view = self.cog.build_public_view(fresh)
            fresh.view = view
            channel = interaction.channel
            if isinstance(channel, discord.abc.Messageable):
                try:
                    msg = await channel.send(view=view, allowed_mentions=ui.NONE)
                except discord.HTTPException:
                    self.cog.sessions.pop(fresh.channel_id, None)
                    log.warning("Could not post Hanabi rematch table", exc_info=True)
                    return
                fresh.message = msg
                view.message = msg


def _find_clue_target(state: HanabiState, target_raw: str) -> int:
    mention = MENTION_RE.match(target_raw)
    if mention is not None:
        uid = int(mention.group(1))
        for idx, seat in enumerate(state.seats):
            if idx != state.board.p and seat.user_id == uid:
                return idx
        return -1
    needle = target_raw.lstrip("@").casefold()
    if not needle:
        return -1
    for idx, seat in enumerate(state.seats):
        if idx != state.board.p and seat.name.casefold() == needle:
            return idx
    for idx, seat in enumerate(state.seats):
        if idx != state.board.p and seat.name.casefold().startswith(needle):
            return idx
    return -1


def parse_text_move(state: HanabiState, tokens: list[str]) -> Move | None:
    if not tokens:
        return None
    verb = tokens[0].casefold()
    if (
        verb in ("play", "p")
        and len(tokens) == 2
        and tokens[1].isascii()
        and tokens[1].isdigit()
    ):
        return ("play", int(tokens[1]) - 1)
    if (
        verb in ("discard", "d", "disc")
        and len(tokens) == 2
        and tokens[1].isascii()
        and tokens[1].isdigit()
    ):
        return ("discard", int(tokens[1]) - 1)
    if verb in ("clue", "c") and len(tokens) >= 3:
        target_raw = " ".join(tokens[1:-1]).strip()
        attr_tok = tokens[-1].casefold()
        target = _find_clue_target(state, target_raw)
        if target < 0:
            return None
        if attr_tok.isascii() and attr_tok.isdigit():
            val = int(attr_tok)
            if 1 <= val <= 5:
                return ("rank", val, target)
            return None
        colour = COLOUR_ALIASES.get(attr_tok)
        if colour is not None:
            return ("color", colour, target)
    return None


class Hanabi(commands.Cog):
    def __init__(self, store: Store, rng: random.Random) -> None:
        super().__init__()
        self.store = store
        self.rng = rng
        self.sessions: dict[int, HanabiSession] = {}

    def build_public_view(self, session: HanabiSession) -> _HanabiCard:
        state = session.state
        if state is None:
            return HanabiLobbyView(self, session)
        if session.phase is HanabiPhase.ENDED:
            return HanabiEndView(self, session)
        if state.human_count == 1:
            viewer = next(i for i, s in enumerate(state.seats) if not s.is_bot)
            return HanabiPlayView(self, session, viewer, ephemeral=False, solo=True)
        return HanabiPublicView(self, session)

    async def refresh_public(self, session: HanabiSession) -> None:
        msg = session.message
        if msg is None:
            return
        new_view = self.build_public_view(session)
        new_view.message = msg
        old = session.view
        session.view = new_view
        if old is not None and old is not new_view:
            old.stop()
        with contextlib.suppress(discord.HTTPException):
            await msg.edit(view=new_view, allowed_mentions=ui.NONE)

    async def bump_public(
        self, session: HanabiSession, channel: discord.abc.Messageable
    ) -> None:
        """Close the scrolled-up public table and repost a fresh one at the bottom."""
        async with session.lock:
            if session.phase is HanabiPhase.ENDED:
                return
            old = session.view
            new_view = self.build_public_view(session)
            session.view = new_view
            session.last_bump = time.monotonic()
            if old is not None:
                await close_card(old)
            msg = await channel.send(view=new_view, allowed_mentions=ui.NONE)
            session.message = msg
            new_view.message = msg

    def _finish_session(
        self, session: HanabiSession, *, abandoned: bool = False
    ) -> None:
        session.phase = HanabiPhase.ENDED
        session.abandoned = abandoned
        if self.sessions.get(session.channel_id) is session:
            del self.sessions[session.channel_id]
        if not abandoned and session.state is not None and session.guild_id is not None:
            self.store.add_news(
                session.guild_id, int(time.time()), text.hanabi_news(session.state)
            )

    async def handle_move_interaction(
        self,
        interaction: discord.Interaction,
        session: HanabiSession,
        viewer: int,
        move: Move,
        *,
        expected_turn: int,
        ephemeral: bool,
        confirmed: bool = False,
    ) -> None:
        async with session.lock:
            state = session.state
            if state is None or session.phase is not HanabiPhase.PLAYING:
                await _reply_ephemeral(interaction, text.NONE)
                return
            if state.seats[viewer].user_id != interaction.user.id:
                await _reply_ephemeral(interaction, text.NOT_PLAYER)
                return
            if state.board.p != viewer:
                await _reply_ephemeral(interaction, text.NOT_TURN)
                return
            if len(state.history) != expected_turn:
                if ephemeral:
                    refreshed = HanabiPlayView(
                        self, session, viewer, ephemeral=True, solo=False
                    )
                    await _edit_or_ephemeral(interaction, refreshed)
                else:
                    await _reply_ephemeral(interaction, text.STALE_MENU)
                return

            if not confirmed:
                warning = move_warning(state, move)
                if warning is not None:
                    confirm_view = HanabiConfirmView(
                        self, session, viewer, move, warning, expected_turn
                    )
                    await _send_ephemeral_view(interaction, confirm_view)
                    return

            try:
                rec = state.step(move)
            except ValueError as exc:
                await _reply_ephemeral(interaction, f"⚠️ {exc}")
                return
            session.recent = (
                [rec]
                if state.human_count == 1
                else [*session.recent, rec][-RECENT_LIMIT:]
            )
            advance_bots(session)
            session.moved = time.monotonic()
            finished = over(state.board)
            if finished:
                self._finish_session(session)

            if confirmed:
                done = _static_card(
                    "✅ Move committed."
                    if not finished
                    else text.render_game_over(state, session.recent)
                )
                await _edit_or_ephemeral(interaction, done)
                await self.refresh_public(session)
                return

            if ephemeral:
                if finished:
                    priv_done = _static_card(
                        text.render_game_over(state, session.recent)
                    )
                    await _edit_or_ephemeral(interaction, priv_done)
                else:
                    priv = HanabiPlayView(
                        self, session, viewer, ephemeral=True, solo=False
                    )
                    await _edit_or_ephemeral(interaction, priv)
                await self.refresh_public(session)
            else:
                new_view = self.build_public_view(session)
                new_view.message = session.message
                old = session.view
                session.view = new_view
                if old is not None and old is not new_view:
                    old.stop()
                await _edit_public_or_fallback(interaction, new_view, session.message)

    async def end_session_interaction(
        self, interaction: discord.Interaction, session: HanabiSession
    ) -> None:
        async with session.lock:
            if session.phase is HanabiPhase.ENDED:
                await _reply_ephemeral(interaction, text.NONE)
                return
            self._finish_session(session, abandoned=True)
            new_view = self.build_public_view(session)
            new_view.message = session.message
            old = session.view
            session.view = new_view
            if old is not None and old is not new_view:
                old.stop()
            await _edit_public_or_fallback(interaction, new_view, session.message)

    async def _post_session(
        self, ctx: commands.Context[commands.Bot], session: HanabiSession
    ) -> None:
        view = self.build_public_view(session)
        session.view = view
        msg = await ctx.send(view=view, allowed_mentions=ui.NONE)
        session.message = msg
        view.message = msg

    async def _replace_stale(self, channel_id: int) -> bool:
        old = self.sessions.get(channel_id)
        if old is None:
            return True
        if old.is_live():
            return False
        if old.view is not None:
            await close_card(old.view)
        self.sessions.pop(channel_id, None)
        return True

    async def _open_lobby(self, ctx: commands.Context[commands.Bot]) -> None:
        if not await self._replace_stale(ctx.channel.id):
            await say.say(ctx, text.BUSY)
            return
        guild_id = ctx.guild.id if ctx.guild is not None else None
        host_seat = Seat(name_of(ctx.author), ctx.author.id)
        session = HanabiSession(
            channel_id=ctx.channel.id,
            guild_id=guild_id,
            host_id=ctx.author.id,
            host_name=host_seat.name,
            phase=HanabiPhase.LOBBY,
            lobby_seats=[host_seat],
        )
        self.sessions[ctx.channel.id] = session
        await self._post_session(ctx, session)

    async def _start_game(
        self,
        ctx: commands.Context[commands.Bot],
        seats: tuple[Seat, ...],
        rules: Rules | None = None,
    ) -> None:
        if not await self._replace_stale(ctx.channel.id):
            await say.say(ctx, text.BUSY)
            return
        guild_id = ctx.guild.id if ctx.guild is not None else None
        chosen_rules = rules if rules is not None else Rules()
        state = deal(seats, self.rng, chosen_rules)
        session = HanabiSession(
            channel_id=ctx.channel.id,
            guild_id=guild_id,
            host_id=ctx.author.id,
            host_name=name_of(ctx.author),
            phase=HanabiPhase.PLAYING,
            rules=chosen_rules,
            state=state,
        )
        advance_bots(session)
        self.sessions[ctx.channel.id] = session
        await self._post_session(ctx, session)

    async def _stop_command(self, ctx: commands.Context[commands.Bot]) -> None:
        session = self.sessions.get(ctx.channel.id)
        if session is None or session.phase is HanabiPhase.ENDED:
            await say.say(ctx, text.NONE)
            return
        if session.is_live() and not session.has_user(ctx.author.id):
            await say.say(ctx, text.NOT_PLAYER)
            return
        async with session.lock:
            if session.phase is HanabiPhase.LOBBY:
                session.phase = HanabiPhase.ENDED
                self.sessions.pop(ctx.channel.id, None)
                if session.view is not None:
                    await close_card(session.view)
                await say.say(ctx, "🎆 Hanabi lobby closed.")
                return
            self._finish_session(session, abandoned=True)
            await self.refresh_public(session)

    async def _bump_command(self, ctx: commands.Context[commands.Bot]) -> None:
        session = self.sessions.get(ctx.channel.id)
        if session is None or session.phase is HanabiPhase.ENDED:
            await say.say(ctx, text.NONE)
            return
        if not session.has_user(ctx.author.id):
            await say.say(ctx, text.NOT_PLAYER)
            return
        await self.bump_public(session, ctx.channel)

    async def _text_move(
        self, ctx: commands.Context[commands.Bot], tokens: list[str]
    ) -> None:
        session = self.sessions.get(ctx.channel.id)
        if (
            session is None
            or session.state is None
            or session.phase is not HanabiPhase.PLAYING
        ):
            await say.say(ctx, text.NONE)
            return
        async with session.lock:
            state = session.state
            seat = state.seat_of(ctx.author.id)
            if seat is None:
                await say.say(ctx, text.NOT_PLAYER)
                return
            if state.board.p != seat:
                await say.say(ctx, text.NOT_TURN)
                return
            move = parse_text_move(state, tokens)
            if move is None:
                await say.say(
                    ctx,
                    "🎆 Could not read that move. Try `play 1`, `discard 1`, or "
                    "`clue Name red` / `clue Name 5`.",
                )
                return
            try:
                rec = state.step(move)
            except ValueError as exc:
                await say.say(ctx, f"⚠️ {exc}")
                return
            session.recent = (
                [rec]
                if state.human_count == 1
                else [*session.recent, rec][-RECENT_LIMIT:]
            )
            advance_bots(session)
            session.moved = time.monotonic()
            if over(state.board):
                self._finish_session(session)
            await self.refresh_public(session)

    async def _hint_command(self, ctx: commands.Context[commands.Bot]) -> None:
        session = self.sessions.get(ctx.channel.id)
        if (
            session is None
            or session.state is None
            or session.phase is not HanabiPhase.PLAYING
        ):
            await say.say(ctx, text.NONE)
            return
        state = session.state
        if state.human_count > 1:
            await say.say(
                ctx,
                "💡 Tap **👀 My view & play → 💡 Hint** on the table "
                "so your hint stays private.",
            )
            return
        if state.seat_of(ctx.author.id) != state.board.p:
            await say.say(ctx, text.NOT_TURN)
            return
        advice = memory_move(state)
        await say.say(ctx, text.render_hint(state, advice))

    async def _parse_start_args(
        self, ctx: commands.Context[commands.Bot], tokens: list[str]
    ) -> tuple[Seat, ...] | None:
        humans: list[Seat] = [Seat(name_of(ctx.author), ctx.author.id)]
        seen_ids: set[int] = {ctx.author.id}
        target_total: int | None = None
        converter = commands.MemberConverter()
        for tok in tokens:
            if tok.lower() == "solo":
                target_total = target_total or DEFAULT_SOLO_PLAYERS
                continue
            if tok.isascii() and tok.isdigit():
                val = int(tok)
                if not (MIN_PLAYERS <= val <= MAX_PLAYERS):
                    await say.say(ctx, text.BAD_SEATS)
                    return None
                target_total = val
                continue
            member = await converter.convert(ctx, tok)
            if member.bot:
                await say.say(
                    ctx,
                    "🎆 Mention real people — add a seat count (2-5) to fill bots.",
                )
                return None
            if member.id not in seen_ids:
                seen_ids.add(member.id)
                humans.append(Seat(name_of(member), member.id))
        if len(humans) > MAX_PLAYERS:
            await say.say(ctx, text.BAD_SEATS)
            return None
        total = (
            target_total
            if target_total is not None
            else (DEFAULT_SOLO_PLAYERS if len(humans) == 1 else len(humans))
        )
        if total < len(humans) or not (MIN_PLAYERS <= total <= MAX_PLAYERS):
            await say.say(ctx, text.BAD_SEATS)
            return None
        return _fill_bots(humans, total)

    @commands.command(
        aliases=("hana",),
        help="Play five-colour Hanabi solo with bots or multiplayer in the channel: "
        "?hanabi (lobby), ?hanabi solo / 2-5 (solo), "
        "?hanabi @friend ... (multiplayer), ?hanabi bump, ?hanabi stop. "
        "Default rule: a colour clue to the next player means play the newest match.",
    )
    @commands.guild_only()
    async def hanabi(
        self, ctx: commands.Context[commands.Bot], *, args: str = ""
    ) -> None:
        tokens = args.split()
        if not tokens:
            await self._open_lobby(ctx)
            return
        head = tokens[0].lower()
        if head in ("help", "usage"):
            await say.say(ctx, text.USAGE)
            return
        if head in ("lobby", "open"):
            await self._open_lobby(ctx)
            return
        if head in ("stop", "end", "quit"):
            await self._stop_command(ctx)
            return
        if head in ("bump", "show"):
            await self._bump_command(ctx)
            return
        if head == "rules":
            session = self.sessions.get(ctx.channel.id)
            rules = session.rules if session is not None else Rules()
            players = (
                session.seat_count() if session is not None else DEFAULT_SOLO_PLAYERS
            )
            locked = session.rules_locked() if session is not None else True
            await say.say(ctx, text.render_rules(rules, players, locked=locked))
            return
        if head == "hint":
            await self._hint_command(ctx)
            return
        if head in ("play", "p", "discard", "d", "disc", "clue", "c"):
            await self._text_move(ctx, tokens)
            return
        seats = await self._parse_start_args(ctx, tokens)
        if seats is not None:
            await self._start_game(ctx, seats)
