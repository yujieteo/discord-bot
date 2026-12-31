"""Admin & diagnostics Cog for the Channel Governor (`?tidy`)."""

from __future__ import annotations

from dataclasses import replace

from discord.ext import commands

from friendbot import ui
from friendbot.channel_governor import ChannelGovernor
from friendbot.message_text import plural


def _can_configure(ctx: commands.Context[commands.Bot]) -> bool:
    author = ctx.author
    bot = ctx.bot
    owner_id = getattr(bot, "owner_id", None)
    if isinstance(owner_id, int) and getattr(author, "id", None) == owner_id:
        return True
    owner_ids = getattr(bot, "owner_ids", None)
    if (
        isinstance(owner_ids, set | frozenset)
        and getattr(author, "id", None) in owner_ids
    ):
        return True
    perms = getattr(author, "guild_permissions", None)
    return bool(
        perms is not None
        and (
            getattr(perms, "manage_messages", False)
            or getattr(perms, "administrator", False)
        )
    )


class Tidy(commands.Cog):
    def __init__(self, bot: commands.Bot, governor: ChannelGovernor) -> None:
        self.bot = bot
        self.governor = governor

    async def _apply_tidy_command(
        self, ch_id: int, guild_id: int, tokens: list[str]
    ) -> str:
        action = tokens[0].casefold()
        pol = self.governor.policy_for(ch_id, guild_id)

        if action in {"on", "enable", "off", "disable"}:
            enabled = action in {"on", "enable"}
            self.governor.set_policy(replace(pol, enabled=enabled, guild_id=guild_id))
            state = "enabled" if enabled else "disabled"
            return f"🧹 Channel governor & auto-delete **{state}** here."

        if action == "ttl" and len(tokens) >= 2 and tokens[1].isdigit():
            bot_s = max(0, min(86400, int(tokens[1])))
            user_s = (
                max(0, min(3600, int(tokens[2])))
                if len(tokens) >= 3 and tokens[2].isdigit()
                else pol.delete_user_after_s
            )
            self.governor.set_policy(
                replace(
                    pol,
                    guild_id=guild_id,
                    delete_bot_after_s=bot_s,
                    delete_user_after_s=user_s,
                )
            )
            return (
                f"🧹 Updated auto-delete TTLs: bot `{bot_s}s`, user calls `{user_s}s`."
            )

        if action == "window" and len(tokens) >= 2 and tokens[1].isdigit():
            win = max(0, min(50, int(tokens[1])))
            self.governor.set_policy(
                replace(pol, guild_id=guild_id, max_live_messages=win)
            )
            return f"🧹 Updated max live unleased bot messages per channel to `{win}`."

        if action == "flush":
            deleted = await self.governor.sweep_once(force=True)
            return (
                f"🧹 Flushed delete buffer (**{plural(deleted, 'message')}** removed)."
            )

        return (
            "Usage: `?tidy`, `?tidy on|off`, `?tidy ttl <bot_s> [user_s]`, "
            "`?tidy window <0-50>`, `?tidy flush`."
        )

    @commands.command(
        usage="[on | off | ttl | window | flush]",
        brief="Configure channel rate limits and auto-delete for bot replies.",
        help=(
            "Inspect or configure channel call throttling and auto-delete: "
            "`?tidy`, `?tidy on|off`, `?tidy ttl <bot_s> <user_s>`, "
            "`?tidy window <N>`, `?tidy flush`."
        ),
    )
    @commands.guild_only()
    async def tidy(
        self, ctx: commands.Context[commands.Bot], *, spec: str = ""
    ) -> None:
        guild = ctx.guild
        channel = ctx.channel
        if guild is None:
            return
        ch_id = getattr(channel, "id", 0)
        tokens = spec.strip().split()
        if not tokens or tokens[0].casefold() in {"status", "stats", "info"}:
            body = self.governor.status_summary(ch_id, guild.id)
            await ui.show(ctx, ui.card(body, ui.OTHER), reply=False)
            return

        if not _can_configure(ctx):
            await ui.show(
                ctx,
                ui.card(
                    "Only moderators with **Manage Messages** can change "
                    "`?tidy` settings.",
                    ui.OTHER,
                ),
                reply=False,
            )
            return

        body = await self._apply_tidy_command(ch_id, guild.id, tokens)
        await ui.show(ctx, ui.card(body, ui.OTHER), reply=False)
