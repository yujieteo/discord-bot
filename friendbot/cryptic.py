"""Discord Cog for single-word cryptic crosswords (?cryptic / /cryptic)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import random
import secrets
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, override

import discord
from discord.ext import commands

from friendbot import ui
from friendbot.cryptic_engine import (
    NODE_BY_ID,
    SYLLABUS_NODES,
    CrypticClue,
    CrypticRound,
    UserProgress,
    letters_only,
    load_corpus,
    record_outcome,
    render_round,
    render_trick_list,
    resolve_trick_name,
    select_next_clue,
)
from friendbot.limits import can_post
from friendbot.quip_judge import name_of

if TYPE_CHECKING:
    from friendbot.storage import Store

log = logging.getLogger(__name__)

MAX_ROUNDS = 200
VIEW_TIMEOUT = 1800.0
AUTO_BUMP_MESSAGES = 6
AUTO_BUMP_WINDOW_S = 300.0

CRYPTIC_TRICK_CHOICES: list[tuple[str, str]] = [
    ("Auto (adaptive)", "auto"),
    *((f"{n.title}", n.id) for n in SYLLABUS_NODES),
]


async def _safe_defer_update(interaction: discord.Interaction) -> bool:
    if interaction.response.is_done():
        return True
    try:
        await interaction.response.defer()
        return True
    except discord.HTTPException:
        return False


async def _safe_ephemeral(
    interaction: discord.Interaction,
    content: str,
) -> None:
    try:
        if not interaction.response.is_done():
            await interaction.response.send_message(
                content, ephemeral=True, allowed_mentions=ui.NONE
            )
        else:
            await interaction.followup.send(
                content, ephemeral=True, allowed_mentions=ui.NONE
            )
    except discord.HTTPException:
        pass


async def _detach_old_board(board: discord.Message | None) -> None:
    """Remove buttons from a scrolled-up board message while keeping its text."""
    if board is None:
        return
    with contextlib.suppress(discord.HTTPException):
        await board.edit(view=None, allowed_mentions=ui.NONE)


async def _safe_edit_board(
    interaction: discord.Interaction, *, content: str, view: CrypticView
) -> None:
    try:
        if not interaction.response.is_done():
            await interaction.response.edit_message(
                content=content, view=view, allowed_mentions=ui.NONE
            )
            view.message = interaction.message
        elif interaction.message is not None:
            await interaction.message.edit(
                content=content, view=view, allowed_mentions=ui.NONE
            )
            view.message = interaction.message
        else:
            view.message = await interaction.edit_original_response(
                content=content, view=view, allowed_mentions=ui.NONE
            )
    except discord.HTTPException:
        pass


async def _start_and_publish(
    cog: Cryptic,
    interaction: discord.Interaction,
    channel_id: int,
    focus: str | None,
    current_view: discord.ui.View | None,
) -> None:
    old_board = cog.get_board(channel_id) or interaction.message
    rnd = cog.start_round(
        channel_id,
        user_id=interaction.user.id,
        user_name=name_of(interaction.user),
        focus_node=focus,
    )
    view = CrypticView(cog, channel_id, rnd)
    if current_view is not None:
        current_view.stop()
    await cog.publish_board(
        interaction,
        rnd,
        content=render_round(rnd),
        view=view,
        repost=True,
        old_board=old_board,
    )


class TrickSelect(discord.ui.Select["CrypticView"]):
    """Dropdown to choose adaptive mode or any specific cryptic trick to practice."""

    def __init__(
        self,
        cog: Cryptic,
        channel_id: int,
        counts: dict[str, int],
        current_focus: str | None,
    ) -> None:
        options: list[discord.SelectOption] = [
            discord.SelectOption(
                label="Auto (adaptive)",
                value="auto",
                description="Adapts trick and difficulty to you",
                default=(current_focus is None),
            )
        ]
        for node in SYLLABUS_NODES:
            cnt = counts.get(node.id, 0)
            if cnt <= 0:
                continue
            options.append(
                discord.SelectOption(
                    label=f"{node.title} ({cnt})",
                    value=node.id,
                    description=node.rule[:95],
                    default=(current_focus == node.id),
                )
            )
        super().__init__(
            placeholder="Pick a trick to practice…",
            min_values=1,
            max_values=1,
            options=options[:25],
            row=1,
        )
        self.cog = cog
        self.channel_id = channel_id

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        if not can_post(interaction.channel):
            return
        focus = None if self.values[0] == "auto" else self.values[0]
        async with self.cog.lock_for(self.channel_id):
            if await _safe_defer_update(interaction):
                await _start_and_publish(
                    self.cog, interaction, self.channel_id, focus, self.view
                )


class _ActionButton(discord.ui.Button["CrypticView"]):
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


def _reveal_next_letter(rnd: CrypticRound) -> None:
    for i in range(len(rnd.clue.answer)):
        if i not in rnd.revealed_indices:
            rnd.revealed_indices.add(i)
            return


class CrypticView(discord.ui.View):
    """Minimal controls: Definition, Trick, Rule, +1 Letter, Reveal, Next, Picker."""

    def __init__(self, cog: Cryptic, channel_id: int, rnd: CrypticRound) -> None:
        super().__init__(timeout=VIEW_TIMEOUT)
        self.cog = cog
        self.channel_id = channel_id
        self.message: discord.Message | None = None

        if not rnd.over:
            self._add_active_buttons(rnd)
        else:
            self.add_item(
                _ActionButton(
                    label="Next",
                    style=discord.ButtonStyle.success,
                    handler=self._on_next,
                )
            )
        self.add_item(TrickSelect(cog, channel_id, cog.node_counts, rnd.focus_node))

    def _add_active_buttons(self, rnd: CrypticRound) -> None:
        pri, sec = discord.ButtonStyle.primary, discord.ButtonStyle.secondary
        btns: tuple[tuple[str, discord.ButtonStyle, bool, str], ...] = (
            (
                "Definition",
                pri if rnd.show_definition else sec,
                rnd.show_definition,
                "def",
            ),
            ("Trick", pri if rnd.show_trick else sec, rnd.show_trick, "trick"),
            ("Rule", pri if rnd.show_rule else sec, rnd.show_rule, "rule"),
            (
                "+1 Letter",
                sec,
                len(rnd.revealed_indices) >= len(rnd.clue.answer) - 1,
                "letter",
            ),
            ("Reveal", discord.ButtonStyle.danger, False, "reveal"),
        )
        for label, style, disabled, action in btns:
            self.add_item(
                _ActionButton(
                    label=label,
                    style=style,
                    disabled=disabled,
                    handler=lambda i, act=action: self._update_active(i, act),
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
        item: discord.ui.Item[CrypticView],
        /,
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            item,
            message="That button hit a snag — try `?cryptic` again.",
        )

    async def _update_active(
        self, interaction: discord.Interaction, action: str
    ) -> None:
        if not can_post(interaction.channel):
            return
        async with self.cog.lock_for(self.channel_id):
            if not await _safe_defer_update(interaction):
                return
            rnd = self.cog._touch_round(self.channel_id)
            if rnd is None or rnd.over:
                await _safe_ephemeral(
                    interaction,
                    "This clue is already finished — tap **Next** or run `?cryptic`!",
                )
                return
            self.cog.apply_hint_action(rnd, action, user_id=interaction.user.id)
            old_board = self.cog.get_board(self.channel_id) or interaction.message
            should_repost = action == "reveal" or rnd.messages_since_board > 0
            content = render_round(rnd)
            view = CrypticView(self.cog, self.channel_id, rnd)
            self.stop()
            await self.cog.publish_board(
                interaction,
                rnd,
                content=content,
                view=view,
                repost=should_repost,
                old_board=old_board,
            )

    async def _on_next(self, interaction: discord.Interaction) -> None:
        if not can_post(interaction.channel):
            return
        async with self.cog.lock_for(self.channel_id):
            if not await _safe_defer_update(interaction):
                return
            old = self.cog.rounds.get(self.channel_id)
            focus = old.focus_node if old is not None else None
            await _start_and_publish(
                self.cog, interaction, self.channel_id, focus, self
            )

    @override
    async def on_timeout(self) -> None:
        if self.cog._board_views.get(self.channel_id) is self:
            self.cog._board_views.pop(self.channel_id, None)
        await ui.expire_view(self)


_SIMPLE_CRYPTIC_ACTIONS: dict[str, str] = {
    **dict.fromkeys(("next", "new", "skip"), "next"),
    **dict.fromkeys(("auto", "mix", "all", "random", "adaptive"), "auto"),
    **dict.fromkeys(("tricks", "list", "topics", "syllabus", "help"), "tricks"),
    **dict.fromkeys(("def", "definition"), "def"),
    "trick": "trick",
    "rule": "rule",
    **dict.fromkeys(("letter", "+1", "hint"), "letter"),
    **dict.fromkeys(("reveal", "giveup", "answer", "solve"), "reveal"),
}


def _parse_prefixed_trick(cleaned: str) -> tuple[str, str] | None:
    parts = cleaned.split(maxsplit=1)
    if len(parts) != 2 or parts[0].lower() not in ("trick", "practice", "pick", "type"):
        return None
    sub = resolve_trick_name(parts[1])
    if sub is not None:
        return "focus", sub
    if parts[1].strip().lower() in ("auto", "mix", "all"):
        return "auto", ""
    return None


def parse_cryptic_args(raw: str) -> tuple[str, str]:
    """Parse `?cryptic` arguments into `(action, value)`.

    Actions:
      - ``show``: start or show current clue
      - ``next``: start a fresh clue (keeping current trick filter)
      - ``auto``: switch to adaptive mode and start a fresh clue
      - ``focus``: switch to a specific trick node ID and start a fresh clue
      - ``tricks``: list available tricks
      - ``def`` / ``trick`` / ``rule`` / ``letter`` / ``reveal``: hint actions
      - ``guess``: submit a single-word answer guess
    """
    cleaned = raw.strip()
    if not cleaned:
        return "show", ""
    simple = _SIMPLE_CRYPTIC_ACTIONS.get(cleaned.lower())
    if simple is not None:
        return simple, ""

    resolved = resolve_trick_name(cleaned)
    if resolved is not None:
        return "focus", resolved

    prefixed = _parse_prefixed_trick(cleaned)
    if prefixed is not None:
        return prefixed

    word = letters_only(cleaned)
    if word and cleaned.replace(" ", "").isalpha():
        return "guess", word
    return (
        "error",
        f"Unknown option `{cleaned}`. Try `?cryptic tricks` or type an answer.",
    )


class Cryptic(commands.Cog):
    """Single-word cryptic crossword puzzles with per-player adaptive progression."""

    def __init__(
        self,
        store: Store,
        corpus: tuple[CrypticClue, ...] | None = None,
        *,
        rng: random.Random | None = None,
    ) -> None:
        self.store = store
        self.corpus: tuple[CrypticClue, ...] = (
            corpus if corpus is not None else load_corpus()
        )
        self.rng: random.Random = rng if rng is not None else secrets.SystemRandom()
        counts: dict[str, int] = {}
        for c in self.corpus:
            counts[c.node] = counts.get(c.node, 0) + 1
        self.node_counts = counts
        self.rounds: OrderedDict[int, CrypticRound] = OrderedDict()
        self._locks: dict[int, asyncio.Lock] = {}
        self._boards: dict[int, discord.Message] = {}
        self._board_views: dict[int, CrypticView] = {}
        self._channel_recent: dict[int, list[str]] = {}

    def _touch_round(self, channel_id: int) -> CrypticRound | None:
        rnd = self.rounds.get(channel_id)
        if rnd is not None:
            self.rounds.move_to_end(channel_id)
        return rnd

    def lock_for(self, channel_id: int) -> asyncio.Lock:
        lock = self._locks.get(channel_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[channel_id] = lock
        return lock

    def load_progress(self, user_id: int) -> UserProgress:
        return UserProgress.from_json(self.store.load_cryptic_state(user_id))

    def save_progress(self, user_id: int, progress: UserProgress) -> None:
        self.store.save_cryptic_state(user_id, progress.to_json())

    def record_user_result(
        self,
        user_id: int,
        clue: CrypticClue,
        *,
        passed: bool,
        quality: float,
    ) -> UserProgress:
        progress = self.load_progress(user_id)
        record_outcome(progress, clue, passed=passed, quality=quality)
        self.save_progress(user_id, progress)
        return progress

    def start_round(
        self,
        channel_id: int,
        *,
        user_id: int,
        user_name: str,
        focus_node: str | None = None,
    ) -> CrypticRound:
        progress = self.load_progress(user_id)
        recent = self._channel_recent.get(channel_id, [])
        clue = select_next_clue(
            progress,
            self.corpus,
            focus_node=focus_node,
            rng=self.rng,
            exclude_ids=frozenset(recent),
        )
        self._channel_recent[channel_id] = [
            clue.id,
            *[cid for cid in recent if cid != clue.id],
        ][:64]
        rnd = CrypticRound(
            clue=clue,
            channel_id=channel_id,
            started_by_id=user_id,
            started_by_name=user_name,
            focus_node=focus_node,
        )
        self.rounds[channel_id] = rnd
        self.rounds.move_to_end(channel_id)
        while len(self.rounds) > MAX_ROUNDS:
            oldest, _ = self.rounds.popitem(last=False)
            self._locks.pop(oldest, None)
            self._boards.pop(oldest, None)
            old_view = self._board_views.pop(oldest, None)
            if old_view is not None:
                old_view.stop()
            self._channel_recent.pop(oldest, None)
        return rnd

    def get_board(self, channel_id: int) -> discord.Message | None:
        return self._boards.get(channel_id)

    def stop_board_view(
        self, channel_id: int, *, keep: CrypticView | None = None
    ) -> None:
        old_view = self._board_views.get(channel_id)
        if old_view is not None and old_view is not keep:
            old_view.stop()
            if keep is None:
                self._board_views.pop(channel_id, None)

    def track_board(
        self,
        channel_id: int,
        rnd: CrypticRound,
        message: discord.Message,
        view: CrypticView | None = None,
    ) -> None:
        rnd.message_id = message.id
        rnd.messages_since_board = 0
        rnd.last_activity = time.monotonic()
        self._boards[channel_id] = message
        if view is not None:
            self.stop_board_view(channel_id, keep=view)
            self._board_views[channel_id] = view

    async def publish_board(
        self,
        interaction: discord.Interaction,
        rnd: CrypticRound,
        *,
        content: str,
        view: CrypticView,
        repost: bool,
        old_board: discord.Message | None,
    ) -> None:
        """Edit the board in place when at bottom, or post fresh at channel bottom."""
        ch = interaction.channel
        self.stop_board_view(rnd.channel_id, keep=view)
        if repost and isinstance(ch, discord.abc.Messageable):
            await _detach_old_board(old_board)
            try:
                sent = await ch.send(
                    content=content, view=view, allowed_mentions=ui.NONE
                )
                view.message = sent
                self.track_board(rnd.channel_id, rnd, sent, view=view)
                return
            except discord.HTTPException:
                pass
        await _safe_edit_board(interaction, content=content, view=view)
        if view.message is not None:
            self.track_board(rnd.channel_id, rnd, view.message, view=view)
        elif interaction.message is not None:
            view.message = interaction.message
            self.track_board(rnd.channel_id, rnd, interaction.message, view=view)
        else:
            self._board_views[rnd.channel_id] = view

    def submit_answer(
        self,
        rnd: CrypticRound,
        guess: str,
        *,
        user_id: int,
        user_name: str,
    ) -> bool:
        """Check a guess; if right, mark solved and update solver progress."""
        clean = letters_only(guess)
        rnd.attempts += 1
        if clean != rnd.clue.answer:
            return False
        rnd.solved = True
        rnd.show_definition = True
        rnd.show_trick = True
        rnd.show_rule = True
        rnd.solver_name = user_name
        self.record_user_result(
            user_id, rnd.clue, passed=True, quality=rnd.quality_score()
        )
        return True

    def _extract_chat_guess(
        self, message: discord.Message, existing: CrypticRound
    ) -> tuple[str, bool, bool] | None:
        raw = message.content.strip()
        if not raw or raw.startswith("?") or not (raw.isascii() and raw.isalpha()):
            return None
        guess = raw.upper()
        ref = message.reference
        is_reply_to_board = (
            ref is not None
            and ref.message_id is not None
            and existing.message_id == ref.message_id
        )
        same_length = len(guess) == len(existing.clue.answer)
        if not same_length and not is_reply_to_board:
            return None
        return guess, is_reply_to_board, same_length

    async def _repost_board(
        self,
        channel_id: int,
        rnd: CrypticRound,
        *,
        channel: discord.abc.Messageable | None = None,
        reply_to: discord.Message | None = None,
    ) -> None:
        content, view = render_round(rnd), CrypticView(self, channel_id, rnd)
        self.stop_board_view(channel_id, keep=view)
        await _detach_old_board(self.get_board(channel_id))
        with contextlib.suppress(discord.HTTPException):
            if reply_to is not None:
                sent = await reply_to.reply(
                    content=content, view=view, allowed_mentions=ui.NONE
                )
            elif channel is not None:
                sent = await channel.send(
                    content=content, view=view, allowed_mentions=ui.NONE
                )
            else:
                return
            view.message = sent
            self.track_board(channel_id, rnd, sent, view=view)

    async def _handle_wrong_chat_guess(
        self,
        message: discord.Message,
        rnd: CrypticRound,
        channel_id: int,
        is_reply_to_board: bool,
        same_length: bool,
    ) -> None:
        with contextlib.suppress(discord.HTTPException):
            await message.add_reaction("❌")
        if is_reply_to_board and not same_length:
            with contextlib.suppress(discord.HTTPException):
                await message.reply(
                    f"❌ Needs `{len(rnd.clue.answer)}` letters.",
                    allowed_mentions=ui.NONE,
                    delete_after=8.0,
                )
        elif (
            rnd.messages_since_board >= AUTO_BUMP_MESSAGES
            and (time.monotonic() - rnd.last_activity) <= AUTO_BUMP_WINDOW_S
            and isinstance(message.channel, discord.abc.Messageable)
        ):
            await self._repost_board(channel_id, rnd, channel=message.channel)

    @commands.Cog.listener("on_message")
    async def on_chat_answer(self, message: discord.Message) -> None:
        """Accept direct single-word answers typed in chat while a clue is active."""
        if message.author.bot or not can_post(message.channel):
            return
        channel_id = message.channel.id
        existing = self.rounds.get(channel_id)
        if existing is None or existing.over:
            return
        existing.messages_since_board += 1
        extracted = self._extract_chat_guess(message, existing)
        if extracted is None:
            return
        guess, is_reply_to_board, same_length = extracted
        async with self.lock_for(channel_id):
            rnd = self._touch_round(channel_id)
            if rnd is None or rnd.over:
                return
            who = name_of(message.author)
            if not self.submit_answer(
                rnd, guess, user_id=message.author.id, user_name=who
            ):
                await self._handle_wrong_chat_guess(
                    message, rnd, channel_id, is_reply_to_board, same_length
                )
                return
            with contextlib.suppress(discord.HTTPException):
                await message.add_reaction("✅")
            await self._repost_board(channel_id, rnd, reply_to=message)

    @commands.command(
        aliases=("cr",),
        usage="[answer | trick | def | rule | reveal | next | tricks]",
        brief="Single-word cryptic clues.",
        help=(
            "Type the answer in chat, tap Definition/Trick/Rule, or `?cryptic <trick>`."
        ),
    )
    async def cryptic(
        self, ctx: commands.Context[commands.Bot], *, args: str = ""
    ) -> None:
        await self.handle_command(ctx, args=args)

    def _start_or_resume_round(
        self,
        channel_id: int,
        rnd: CrypticRound | None,
        action: str,
        value: str,
        uid: int,
        who: str,
    ) -> CrypticRound:
        if action == "auto":
            return self.start_round(channel_id, user_id=uid, user_name=who)
        if action == "focus":
            return self.start_round(
                channel_id, user_id=uid, user_name=who, focus_node=value
            )
        focus = rnd.focus_node if rnd is not None else None
        if action == "next" or rnd is None or rnd.over:
            return self.start_round(
                channel_id, user_id=uid, user_name=who, focus_node=focus
            )
        return rnd

    def apply_hint_action(
        self, rnd: CrypticRound, action: str, *, user_id: int
    ) -> None:
        if action == "def":
            rnd.show_definition = True
        elif action == "trick":
            rnd.show_trick = True
        elif action == "rule":
            rnd.show_trick = rnd.show_rule = True
        elif action == "letter":
            _reveal_next_letter(rnd)
        elif action == "reveal":
            rnd.revealed = rnd.show_definition = rnd.show_trick = rnd.show_rule = True
            self.record_user_result(user_id, rnd.clue, passed=False, quality=0.0)

    async def _apply_active_command(
        self,
        ctx: commands.Context[commands.Bot],
        rnd: CrypticRound | None,
        action: str,
        value: str,
        uid: int,
        who: str,
    ) -> CrypticRound | None:
        if rnd is None or rnd.over:
            await ctx.send(
                "No active clue — run `?cryptic` to start one.",
                allowed_mentions=ui.NONE,
            )
            return None
        if action == "guess":
            return await self._handle_command_guess(ctx, rnd, value, uid, who)
        self.apply_hint_action(rnd, action, user_id=uid)
        return rnd

    async def _handle_command_guess(
        self,
        ctx: commands.Context[commands.Bot],
        rnd: CrypticRound,
        value: str,
        uid: int,
        who: str,
    ) -> CrypticRound | None:
        ok = self.submit_answer(rnd, value, user_id=uid, user_name=who)
        if getattr(ctx, "interaction", None) is None:
            with contextlib.suppress(discord.HTTPException):
                await ctx.message.add_reaction("✅" if ok else "❌")
        if not ok:
            await ctx.send(
                f"❌ Not `{value}` ({len(rnd.clue.answer)} letters) — "
                "try again or tap Definition / Trick / Rule.",
                allowed_mentions=ui.NONE,
            )
            return None
        return rnd

    async def handle_command(
        self, ctx: commands.Context[commands.Bot], *, args: str = ""
    ) -> None:
        if not can_post(ctx.channel):
            return
        channel_id = ctx.channel.id
        action, value = parse_cryptic_args(args)
        if action == "error":
            await ctx.send(value, allowed_mentions=ui.NONE)
            return
        if action == "tricks":
            await ctx.send(render_trick_list(self.corpus), allowed_mentions=ui.NONE)
            return

        async with self.lock_for(channel_id):
            who, uid = name_of(ctx.author), ctx.author.id
            current = self._touch_round(channel_id)
            if action in ("auto", "focus", "next", "show"):
                rnd: CrypticRound | None = self._start_or_resume_round(
                    channel_id, current, action, value, uid, who
                )
            else:
                rnd = await self._apply_active_command(
                    ctx, current, action, value, uid, who
                )
            if rnd is None:
                return
            self.stop_board_view(channel_id)
            await _detach_old_board(self.get_board(channel_id))
            notice = (
                f"Practising: {NODE_BY_ID[value].title}"
                if action == "focus" and value in NODE_BY_ID
                else ""
            )
            view = CrypticView(self, channel_id, rnd)
            sent = await ctx.send(
                content=render_round(rnd, notice=notice),
                view=view,
                allowed_mentions=ui.NONE,
            )
            view.message = sent
            self.track_board(channel_id, rnd, sent, view=view)
