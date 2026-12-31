import asyncio
import contextlib
import datetime
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import discord
from discord.ext import commands

from friendbot import config, ui

TESTER_USER_ID = 1143763744283959406
TESTER_USERNAME = "yoochechair"
MIN_PURGE_SECONDS = 60
MAX_PURGE_SECONDS = 14 * 86400
CONFIRM_DELETE_AFTER = 8.0
INDIVIDUAL_DELETE_DELAY = 0.25

_DURATION_PATTERN = re.compile(
    r"^(\d+)\s*(m|min|mins|minute|minutes|h|hr|hrs|hour|hours|d|day|days)$",
    re.IGNORECASE,
)
_UNIT_SECONDS: dict[str, int] = {
    "m": 60,
    "min": 60,
    "mins": 60,
    "minute": 60,
    "minutes": 60,
    "h": 3600,
    "hr": 3600,
    "hrs": 3600,
    "hour": 3600,
    "hours": 3600,
    "d": 86400,
    "day": 86400,
    "days": 86400,
}


@dataclass(frozen=True, slots=True)
class ParsedPurge:
    seconds: int
    label: str
    all_channels: bool = False
    bot_only: bool = False


@dataclass(frozen=True, slots=True)
class PurgeCounts:
    bot_deleted: int = 0
    tester_deleted: int = 0
    tester_skipped_perms: int = 0
    channels_touched: int = 0


def format_interval(seconds: int) -> str:
    if seconds % 86400 == 0:
        return f"{seconds // 86400}d"
    if seconds % 3600 == 0:
        return f"{seconds // 3600}h"
    return f"{max(1, seconds // 60)}m"


def parse_purge_args(raw: str) -> ParsedPurge | None:
    tokens = raw.strip().split()
    if not tokens:
        return None
    seconds: int | None = None
    all_channels = False
    bot_only = False
    for token in tokens:
        low = token.casefold()
        if low in {"all", "server", "guild"}:
            all_channels = True
            continue
        if low in {"bot", "bots", "botonly", "bot-only"}:
            bot_only = True
            continue
        match = _DURATION_PATTERN.fullmatch(low)
        if match is None or seconds is not None:
            return None
        amount = int(match.group(1))
        unit = match.group(2)
        total = amount * _UNIT_SECONDS[unit]
        if not (MIN_PURGE_SECONDS <= total <= MAX_PURGE_SECONDS):
            return None
        seconds = total
    if seconds is None:
        return None
    return ParsedPurge(
        seconds=seconds,
        label=format_interval(seconds),
        all_channels=all_channels,
        bot_only=bot_only,
    )


def active_tester() -> tuple[int | None, str]:
    return config.tester_identity(TESTER_USER_ID, TESTER_USERNAME)


def is_tester_author(author: Any) -> bool:
    tester_id, tester_name = active_tester()
    if tester_id is not None and getattr(author, "id", None) == tester_id:
        return True
    if not tester_name:
        return False
    name = str(getattr(author, "name", "") or "").casefold()
    return name == tester_name


def should_purge_message(
    message: Any,
    *,
    bot_id: int,
    include_tester: bool = True,
    skip_ids: frozenset[int] = frozenset(),
) -> bool:
    msg_id = getattr(message, "id", None)
    if msg_id in skip_ids:
        return False
    author = getattr(message, "author", None)
    if author is None:
        return False
    if getattr(author, "id", None) == bot_id:
        return True
    return include_tester and is_tester_author(author)


def _purge_picker_card() -> ui.Card:
    _tester_id, tester_name = active_tester()
    target_clause = (
        f"Deletes Capyslop's messages and **`{tester_name}`'s** messages "
        if tester_name
        else "Deletes Capyslop's messages "
    )
    body = (
        "🧹 **Purge Test Messages**\n"
        f"{target_clause}"
        "within the chosen time window (never touches anyone else).\n"
        "Use `?purge <5m|15m|1h|6h|24h|7d> [all] [bot]` or pick below:"
    )
    actions = (
        ui.Action("🧹 5m", "purge 5m"),
        ui.Action("🧹 15m", "purge 15m", main=True),
        ui.Action("🧹 1h", "purge 1h"),
        ui.Action("🧹 6h", "purge 6h"),
        ui.Action("🧹 24h", "purge 24h"),
        ui.Action("🧹 7d", "purge 7d"),
        ui.Action("🌐 1h (all channels)", "purge 1h all"),
        ui.Action("🌐 24h (all channels)", "purge 24h all"),
        ui.Action("🤖 1h (bot only)", "purge 1h bot"),
    )
    return ui.Card([body], ui.OTHER, actions=actions)


async def purge_single_channel(
    channel: Any,
    *,
    bot_id: int,
    cutoff: datetime.datetime,
    include_tester: bool,
    me: Any = None,
    skip_ids: frozenset[int] = frozenset(),
) -> PurgeCounts:
    can_manage = False
    if me is not None and hasattr(channel, "permissions_for"):
        perms = channel.permissions_for(me)
        if not getattr(perms, "read_message_history", True):
            return PurgeCounts()
        can_manage = bool(getattr(perms, "manage_messages", False))

    bot_deleted = 0
    tester_deleted = 0
    tester_skipped = 0

    if can_manage and hasattr(channel, "purge"):

        def _check(msg: Any) -> bool:
            return should_purge_message(
                msg,
                bot_id=bot_id,
                include_tester=include_tester,
                skip_ids=skip_ids,
            )

        try:
            removed = await channel.purge(
                limit=None,
                after=cutoff,
                check=_check,
                bulk=True,
                reason="Owner ?purge cleanup",
            )
            for msg in removed:
                if getattr(getattr(msg, "author", None), "id", None) == bot_id:
                    bot_deleted += 1
                else:
                    tester_deleted += 1
            touched = 1 if (bot_deleted or tester_deleted) else 0
            return PurgeCounts(bot_deleted, tester_deleted, 0, touched)
        except discord.Forbidden:
            can_manage = False
        except discord.HTTPException:
            return PurgeCounts()

    if not hasattr(channel, "history"):
        return PurgeCounts()
    try:
        async for msg in channel.history(limit=None, after=cutoff):
            if not should_purge_message(
                msg,
                bot_id=bot_id,
                include_tester=include_tester,
                skip_ids=skip_ids,
            ):
                continue
            author_id = getattr(getattr(msg, "author", None), "id", None)
            if author_id == bot_id:
                with contextlib.suppress(discord.NotFound, discord.HTTPException):
                    await msg.delete()
                    bot_deleted += 1
                    await asyncio.sleep(INDIVIDUAL_DELETE_DELAY)
            else:
                tester_skipped += 1
    except (discord.Forbidden, discord.HTTPException):
        pass

    touched = 1 if (bot_deleted or tester_deleted) else 0
    return PurgeCounts(bot_deleted, tester_deleted, tester_skipped, touched)


def _guild_purge_targets(guild: discord.Guild) -> list[Any]:
    seen: set[int] = set()
    targets: list[Any] = []
    for ch in (
        *guild.text_channels,
        *guild.voice_channels,
        *guild.stage_channels,
        *guild.threads,
    ):
        if ch.id not in seen:
            seen.add(ch.id)
            targets.append(ch)
    return targets


async def _purge_targets(
    targets: Sequence[object],
    *,
    bot_id: int,
    cutoff: datetime.datetime,
    include_tester: bool,
    me: object,
    skip_ids: frozenset[int],
) -> PurgeCounts:
    total_bot = 0
    total_tester = 0
    total_skipped = 0
    total_channels = 0
    for ch in targets:
        res = await purge_single_channel(
            ch,
            bot_id=bot_id,
            cutoff=cutoff,
            include_tester=include_tester,
            me=me,
            skip_ids=skip_ids,
        )
        total_bot += res.bot_deleted
        total_tester += res.tester_deleted
        total_skipped += res.tester_skipped_perms
        total_channels += res.channels_touched
    return PurgeCounts(total_bot, total_tester, total_skipped, total_channels)


def _format_purge_summary(
    parsed: ParsedPurge,
    counts: PurgeCounts,
    *,
    tester_deleted: int,
) -> str:
    scope = (
        f"across **{counts.channels_touched}** channel(s)"
        if parsed.all_channels
        else "in this channel"
    )
    tester_id, tester_name = active_tester()
    tester_label = f"`{tester_name}`" if tester_name else "tester"
    if parsed.bot_only or (tester_id is None and not tester_name):
        detail = f"**{counts.bot_deleted}** bot message(s)"
    else:
        detail = (
            f"**{counts.bot_deleted}** bot + **{tester_deleted}** "
            f"{tester_label} message(s)"
        )
    lines = [f"🧹 Purged {detail} from the last **{parsed.label}** {scope}."]
    if counts.tester_skipped_perms:
        lines.append(
            f"-# Skipped {counts.tester_skipped_perms} {tester_label} message(s) "
            "(grant **Manage Messages** so I can delete your messages too)."
        )
    return "\n".join(lines)


class Purge(commands.Cog):
    def __init__(self, bot: commands.Bot) -> None:
        self.bot = bot

    @commands.command(
        hidden=True,
        usage="<window> [all | bot]",
        help=(
            "Purge Capyslop test messages in a time window: "
            "`?purge 15m`, `?purge 1h all`, or `?purge 24h bot` (owner only)."
        ),
    )
    @commands.is_owner()
    @commands.guild_only()
    async def purge(
        self, ctx: commands.Context[commands.Bot], *, spec: str = ""
    ) -> None:
        guild = ctx.guild
        bot_user = self.bot.user
        if guild is None or bot_user is None:
            return
        if not spec.strip():
            await ui.show(ctx, _purge_picker_card())
            return
        parsed = parse_purge_args(spec)
        if parsed is None:
            await ui.show(
                ctx,
                ui.card(
                    "Invalid purge interval. Use `1m` to `14d` with optional `all` "
                    "or `bot`, e.g. `?purge 15m`, `?purge 1h all`, `?purge 24h bot`.",
                    ui.OTHER,
                ),
            )
            return

        cutoff = datetime.datetime.now(datetime.UTC) - datetime.timedelta(
            seconds=parsed.seconds
        )
        include_tester = not parsed.bot_only
        trigger_id = getattr(ctx.message, "id", 0)
        targets: Sequence[object] = (
            _guild_purge_targets(guild) if parsed.all_channels else [ctx.channel]
        )
        counts = await _purge_targets(
            targets,
            bot_id=bot_user.id,
            cutoff=cutoff,
            include_tester=include_tester,
            me=guild.me,
            skip_ids=frozenset({trigger_id}) if trigger_id else frozenset(),
        )

        tester_deleted = counts.tester_deleted
        if include_tester and is_tester_author(ctx.author):
            with contextlib.suppress(
                discord.Forbidden, discord.NotFound, discord.HTTPException
            ):
                await ctx.message.delete()
                tester_deleted += 1

        summary = _format_purge_summary(parsed, counts, tester_deleted=tester_deleted)
        with contextlib.suppress(discord.HTTPException):
            await ctx.send(
                view=ui.card(summary, ui.OTHER),
                allowed_mentions=ui.NONE,
                delete_after=CONFIRM_DELETE_AFTER,
            )
