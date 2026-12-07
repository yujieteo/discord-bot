import logging

import discord
from discord.ext import commands

from friendbot import messages, ui
from friendbot.storage import Store

log = logging.getLogger(__name__)
MAX_AWARD_NAME = 100
UNAWARD_USAGE = "🏅 Include the award name to remove: `?unaward @friend <award name>`."


async def _safe_send(ctx: commands.Context[commands.Bot], text: str) -> None:
    try:
        await ctx.send(view=ui.card(text, ui.FRIENDS), allowed_mentions=ui.NONE)
    except discord.HTTPException:
        log.warning("Could not send award card", exc_info=True)


class Awards(commands.Cog):
    def __init__(self, store: Store) -> None:
        super().__init__()
        self.store = store

    @commands.command(help="Give a friend an award.")
    @commands.guild_only()
    async def award(
        self,
        ctx: commands.Context[commands.Bot],
        friend: discord.Member,
        *,
        name: str = "",
    ) -> None:
        cleaned = " ".join(name.split())
        if not cleaned or len(cleaned) > MAX_AWARD_NAME:
            await _safe_send(ctx, messages.award_length(MAX_AWARD_NAME))
        elif friend.bot or friend.id == ctx.author.id:
            await _safe_send(ctx, messages.PICK_OTHER)
        else:
            self.store.add_award(friend.id, cleaned, ctx.author.id)
            safe_friend = discord.utils.escape_markdown(friend.display_name)
            safe_award = discord.utils.escape_markdown(cleaned)
            await _safe_send(ctx, messages.award_given(safe_friend, safe_award))

    @commands.command(help="Remove an award.")
    @commands.guild_only()
    async def unaward(
        self,
        ctx: commands.Context[commands.Bot],
        friend: discord.Member,
        *,
        name: str = "",
    ) -> None:
        cleaned = " ".join(name.split())
        if not cleaned:
            await _safe_send(ctx, UNAWARD_USAGE)
            return
        is_owner = await ctx.bot.is_owner(ctx.author)
        removed = self.store.remove_award(
            friend.id, cleaned, ctx.author.id, is_owner=is_owner
        )
        await _safe_send(
            ctx,
            messages.AWARD_REMOVED if removed else messages.AWARD_MISSING,
        )
