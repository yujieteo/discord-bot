"""Discord Cog for interactive advanced-maths MCQ games (?mathgame / /mathgame)."""
# ruff: noqa: RUF001

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import random
import secrets
from typing import cast, override

import discord
from discord.ext import commands

from friendbot import ui
from friendbot.limits import can_post
from friendbot.mathgames_engine import (
    apply_probe,
    generate_round,
    parse_mathgame_args,
    render_game_list,
    render_round,
    reveal_round,
    submit_choice,
)
from friendbot.mathgames_types import (
    GAME_BY_KEY,
    GAME_SPECS,
    ChoiceKey,
    GameKey,
    MathRound,
)
from friendbot.party import name_of

log = logging.getLogger(__name__)

MAX_ROUNDS = 200
VIEW_TIMEOUT = 1800.0

MATHGAME_CHOICES: list[tuple[str, str]] = [
    ("Auto (mixed games)", "auto"),
    *((f"{spec.title} ({spec.domain})", spec.key) for spec in GAME_SPECS),
]


async def _safe_defer_update(interaction: discord.Interaction) -> bool:
    if interaction.response.is_done():
        return True
    try:
        await interaction.response.defer()
        return True
    except discord.HTTPException:
        return False


async def _detach_old_board(board: discord.Message | None) -> None:
    if board is None:
        return
    with contextlib.suppress(discord.HTTPException):
        await board.edit(view=None, allowed_mentions=ui.NONE)


def _make_file(rnd: MathRound) -> discord.File | None:
    png = rnd.active_image_png
    if not png:
        return None
    name = rnd.image_name or "mathgame.png"
    return discord.File(io.BytesIO(png), filename=name)


class GameSelect(discord.ui.Select["MathGameView"]):
    """Dropdown to switch between mixed mode and any specific maths game."""

    def __init__(
        self, cog: MathGames, channel_id: int, current_focus: GameKey | None
    ) -> None:
        options: list[discord.SelectOption] = [
            discord.SelectOption(
                label="Auto (mixed games)",
                value="auto",
                description="Rotates across all advanced maths games",
                default=(current_focus is None),
            )
        ]
        for spec in GAME_SPECS:
            options.append(
                discord.SelectOption(
                    label=f"{spec.title}"[:100],
                    value=spec.key,
                    description=f"{spec.domain}: {spec.description}"[:100],
                    default=(current_focus == spec.key),
                )
            )
        super().__init__(
            placeholder="Switch maths game…",
            min_values=1,
            max_values=1,
            options=options[:25],
            row=2,
        )
        self.cog = cog
        self.channel_id = channel_id

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        if not can_post(interaction.channel):
            return
        picked = self.values[0]
        focus: GameKey | None = None if picked == "auto" else cast(GameKey, picked)
        async with self.cog.lock_for(self.channel_id):
            if not await _safe_defer_update(interaction):
                return
            old_board = self.cog.get_board(self.channel_id) or interaction.message
            rnd = self.cog.start_round(self.channel_id, focus_game=focus)
            notice = (
                f"Mode: {GAME_BY_KEY[focus].title}"
                if focus is not None
                else "Mode: Auto (mixed)"
            )
            content = render_round(rnd, notice=notice)
            view = MathGameView(self.cog, self.channel_id, rnd)
            if self.view is not None:
                self.view.stop()
            await self.cog.publish_board(
                interaction,
                rnd,
                content=content,
                view=view,
                repost=True,
                old_board=old_board,
            )


class MathGameView(discord.ui.View):
    """1-tap MCQ buttons, probe buttons, Reveal, Next, and game switcher."""

    def __init__(self, cog: MathGames, channel_id: int, rnd: MathRound) -> None:
        super().__init__(timeout=VIEW_TIMEOUT)
        self.cog = cog
        self.channel_id = channel_id

        wrong_keys = {k for k, _ in rnd.wrong_attempts}

        if not rnd.over:
            # Row 0: A / B / C / D MCQ answer buttons
            for opt in rnd.options:
                tried_wrong = opt.key in wrong_keys
                btn: discord.ui.Button[MathGameView] = discord.ui.Button(
                    label=f"{opt.key} · {opt.button_label}"[:80],
                    style=(
                        discord.ButtonStyle.danger
                        if tried_wrong
                        else discord.ButtonStyle.primary
                    ),
                    disabled=tried_wrong,
                    row=0,
                )
                btn.callback = self._make_choice_cb(opt.key)
                self.add_item(btn)

            # Row 1: Up to 4 probe buttons + Reveal (max 5 buttons)
            for probe in rnd.probes[:4]:
                used = probe.key in rnd.revealed_probes
                p_btn: discord.ui.Button[MathGameView] = discord.ui.Button(
                    label=f"{probe.label} (−{probe.cost})"[:80],
                    style=discord.ButtonStyle.secondary,
                    disabled=used,
                    row=1,
                )
                p_btn.callback = self._make_probe_cb(probe.key)
                self.add_item(p_btn)

            rev_btn: discord.ui.Button[MathGameView] = discord.ui.Button(
                label="Reveal",
                style=discord.ButtonStyle.danger,
                row=1,
            )
            rev_btn.callback = self._on_reveal
            self.add_item(rev_btn)
        else:
            # Row 0 when solved/revealed: Next + Same Game + quick mode toggle
            next_btn: discord.ui.Button[MathGameView] = discord.ui.Button(
                label="Next Round",
                style=discord.ButtonStyle.success,
                row=0,
            )
            next_btn.callback = self._on_next
            self.add_item(next_btn)

            same_btn: discord.ui.Button[MathGameView] = discord.ui.Button(
                label=f"Another {GAME_BY_KEY[rnd.game].short}"[:80],
                style=discord.ButtonStyle.primary,
                row=0,
            )
            same_btn.callback = self._make_focus_cb(rnd.game)
            self.add_item(same_btn)

            if rnd.game in ("forge", "repair"):
                other: GameKey = "repair" if rnd.game == "forge" else "forge"
                swap_btn: discord.ui.Button[MathGameView] = discord.ui.Button(
                    label=f"Try {GAME_BY_KEY[other].short} Mode"[:80],
                    style=discord.ButtonStyle.secondary,
                    row=0,
                )
                swap_btn.callback = self._make_focus_cb(other)
                self.add_item(swap_btn)

        # Row 2: Switch game dropdown
        self.add_item(GameSelect(cog, channel_id, rnd.focus_game))

    def _make_choice_cb(self, key: ChoiceKey):
        async def _cb(interaction: discord.Interaction) -> None:
            if not can_post(interaction.channel):
                return
            async with self.cog.lock_for(self.channel_id):
                rnd = self.cog.rounds.get(self.channel_id)
                if rnd is None or rnd.over:
                    return
                if not await _safe_defer_update(interaction):
                    return
                who = name_of(interaction.user)
                submit_choice(rnd, key, user_id=interaction.user.id, user_name=who)
                content = render_round(rnd)
                view = MathGameView(self.cog, self.channel_id, rnd)
                self.stop()
                await self.cog.publish_board(
                    interaction, rnd, content=content, view=view, repost=False
                )

        return _cb

    def _make_probe_cb(self, probe_key: str):
        async def _cb(interaction: discord.Interaction) -> None:
            if not can_post(interaction.channel):
                return
            async with self.cog.lock_for(self.channel_id):
                rnd = self.cog.rounds.get(self.channel_id)
                if rnd is None or rnd.over:
                    return
                if not await _safe_defer_update(interaction):
                    return
                apply_probe(rnd, probe_key)
                content = render_round(rnd)
                view = MathGameView(self.cog, self.channel_id, rnd)
                self.stop()
                update_image = probe_key in rnd.probe_images
                await self.cog.publish_board(
                    interaction,
                    rnd,
                    content=content,
                    view=view,
                    repost=False,
                    update_image=update_image,
                )

        return _cb

    def _make_focus_cb(self, game: GameKey):
        async def _cb(interaction: discord.Interaction) -> None:
            if not can_post(interaction.channel):
                return
            async with self.cog.lock_for(self.channel_id):
                if not await _safe_defer_update(interaction):
                    return
                old_board = self.cog.get_board(self.channel_id) or interaction.message
                rnd = self.cog.start_round(self.channel_id, focus_game=game)
                content = render_round(rnd)
                view = MathGameView(self.cog, self.channel_id, rnd)
                self.stop()
                await self.cog.publish_board(
                    interaction,
                    rnd,
                    content=content,
                    view=view,
                    repost=True,
                    old_board=old_board,
                )

        return _cb

    async def _on_reveal(self, interaction: discord.Interaction) -> None:
        if not can_post(interaction.channel):
            return
        async with self.cog.lock_for(self.channel_id):
            rnd = self.cog.rounds.get(self.channel_id)
            if rnd is None or rnd.over:
                return
            if not await _safe_defer_update(interaction):
                return
            reveal_round(rnd)
            content = render_round(rnd)
            view = MathGameView(self.cog, self.channel_id, rnd)
            self.stop()
            await self.cog.publish_board(
                interaction, rnd, content=content, view=view, repost=False
            )

    async def _on_next(self, interaction: discord.Interaction) -> None:
        if not can_post(interaction.channel):
            return
        async with self.cog.lock_for(self.channel_id):
            if not await _safe_defer_update(interaction):
                return
            old = self.cog.rounds.get(self.channel_id)
            focus = old.focus_game if old is not None else None
            old_board = self.cog.get_board(self.channel_id) or interaction.message
            rnd = self.cog.start_round(self.channel_id, focus_game=focus)
            content = render_round(rnd)
            view = MathGameView(self.cog, self.channel_id, rnd)
            self.stop()
            await self.cog.publish_board(
                interaction,
                rnd,
                content=content,
                view=view,
                repost=True,
                old_board=old_board,
            )


class MathGames(commands.Cog):
    """Curated advanced-maths MCQ games with live probes and visual plots."""

    def __init__(self, *, rng: random.Random | None = None) -> None:
        self.rng: random.Random = rng if rng is not None else secrets.SystemRandom()
        self.rounds: dict[int, MathRound] = {}
        self.boards: dict[int, discord.Message] = {}
        self._locks: dict[int, asyncio.Lock] = {}

    def lock_for(self, channel_id: int) -> asyncio.Lock:
        lock = self._locks.get(channel_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[channel_id] = lock
        return lock

    def get_board(self, channel_id: int) -> discord.Message | None:
        return self.boards.get(channel_id)

    def track_board(
        self, channel_id: int, rnd: MathRound, message: discord.Message | None
    ) -> None:
        if message is None:
            return
        rnd.message_id = message.id
        self.boards[channel_id] = message
        while len(self.boards) > MAX_ROUNDS:
            oldest = next(iter(self.boards))
            self.boards.pop(oldest, None)

    def start_round(
        self,
        channel_id: int,
        *,
        focus_game: GameKey | None = None,
    ) -> MathRound:
        prev = self.rounds.get(channel_id)
        avoid = prev.game if (prev is not None and focus_game is None) else None
        rnd = generate_round(focus_game, rng=self.rng, avoid_game=avoid)
        self.rounds[channel_id] = rnd
        while len(self.rounds) > MAX_ROUNDS:
            oldest = next(iter(self.rounds))
            if oldest == channel_id:
                break
            self.rounds.pop(oldest, None)
            self.boards.pop(oldest, None)
            self._locks.pop(oldest, None)
        return rnd

    async def publish_board(
        self,
        interaction: discord.Interaction,
        rnd: MathRound,
        *,
        content: str,
        view: MathGameView,
        repost: bool,
        old_board: discord.Message | None = None,
        update_image: bool = False,
    ) -> None:
        channel_id = interaction.channel_id
        if channel_id is None:
            return
        if repost:
            await _detach_old_board(old_board or self.get_board(channel_id))
            file_obj = _make_file(rnd)
            with contextlib.suppress(discord.HTTPException):
                if file_obj is not None:
                    sent = await interaction.followup.send(
                        content=content,
                        view=view,
                        file=file_obj,
                        allowed_mentions=ui.NONE,
                        wait=True,
                    )
                else:
                    sent = await interaction.followup.send(
                        content=content,
                        view=view,
                        allowed_mentions=ui.NONE,
                        wait=True,
                    )
                self.track_board(channel_id, rnd, sent)
            return

        attachments: list[discord.File] | None = None
        if update_image:
            f = _make_file(rnd)
            if f is not None:
                attachments = [f]

        with contextlib.suppress(discord.HTTPException):
            if not interaction.response.is_done():
                if attachments is not None:
                    await interaction.response.edit_message(
                        content=content,
                        view=view,
                        attachments=attachments,
                        allowed_mentions=ui.NONE,
                    )
                else:
                    await interaction.response.edit_message(
                        content=content, view=view, allowed_mentions=ui.NONE
                    )
            elif interaction.message is not None:
                if attachments is not None:
                    await interaction.message.edit(
                        content=content,
                        view=view,
                        attachments=attachments,
                        allowed_mentions=ui.NONE,
                    )
                else:
                    await interaction.message.edit(
                        content=content, view=view, allowed_mentions=ui.NONE
                    )
            else:
                if attachments is not None:
                    await interaction.edit_original_response(
                        content=content,
                        view=view,
                        attachments=attachments,
                        allowed_mentions=ui.NONE,
                    )
                else:
                    await interaction.edit_original_response(
                        content=content, view=view, allowed_mentions=ui.NONE
                    )

    @commands.command(
        aliases=("mg",),
        usage="[game | next | reveal | list]",
        brief="Play advanced maths MCQ games.",
        help="Tap `A`–`D` or probes, or run `?mathgame list`.",
    )
    async def mathgame(
        self, ctx: commands.Context[commands.Bot], *, args: str = ""
    ) -> None:
        await self.handle_command(ctx, args=args)

    async def handle_command(
        self, ctx: commands.Context[commands.Bot], *, args: str = ""
    ) -> None:
        if not can_post(ctx.channel):
            return
        channel_id = ctx.channel.id
        action, value = parse_mathgame_args(args)

        if action == "error":
            await ctx.send(value, allowed_mentions=ui.NONE)
            return
        if action == "list":
            await ctx.send(render_game_list(), allowed_mentions=ui.NONE)
            return

        async with self.lock_for(channel_id):
            who = name_of(ctx.author)
            uid = ctx.author.id
            rnd = self.rounds.get(channel_id)
            notice = ""

            if action == "auto":
                rnd = self.start_round(channel_id, focus_game=None)
                notice = "Mode: Auto (mixed)"
            elif action == "focus":
                key = cast(GameKey, value)
                rnd = self.start_round(channel_id, focus_game=key)
                notice = f"Mode: {GAME_BY_KEY[key].title}"
            elif action == "next":
                focus = rnd.focus_game if rnd is not None else None
                rnd = self.start_round(channel_id, focus_game=focus)
            elif action == "show":
                if rnd is None or rnd.over:
                    focus = rnd.focus_game if rnd is not None else None
                    rnd = self.start_round(channel_id, focus_game=focus)
            elif action == "reveal":
                if rnd is None or rnd.over:
                    await ctx.send(
                        "No active maths round — run `?mathgame` to start one.",
                        allowed_mentions=ui.NONE,
                    )
                    return
                reveal_round(rnd)
            elif action == "guess":
                if rnd is None or rnd.over:
                    await ctx.send(
                        "No active maths round — run `?mathgame` to start one.",
                        allowed_mentions=ui.NONE,
                    )
                    return
                submit_choice(rnd, cast(ChoiceKey, value), user_id=uid, user_name=who)

            assert rnd is not None
            await _detach_old_board(self.get_board(channel_id))
            content = render_round(rnd, notice=notice)
            view = MathGameView(self, channel_id, rnd)
            file_obj = _make_file(rnd)
            if file_obj is not None:
                sent = await ctx.send(
                    content=content,
                    view=view,
                    file=file_obj,
                    allowed_mentions=ui.NONE,
                )
            else:
                sent = await ctx.send(
                    content=content, view=view, allowed_mentions=ui.NONE
                )
            self.track_board(channel_id, rnd, sent)
