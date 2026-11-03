import discord
from discord.ext import commands

from friendbot.storage import Store

MAX_AWARD_NAME = 100


class Awards(commands.Cog):
    def __init__(self, store: Store) -> None:
        self.store = store

    @commands.command()
    async def award(
        self,
        ctx: commands.Context[commands.Bot],
        friend: discord.Member,
        *,
        name: str = "",
    ) -> None:
        name = name.strip()
        if not name or len(name) > MAX_AWARD_NAME:
            await ctx.send(f"An award name must have 1 to {MAX_AWARD_NAME} characters.")
        elif friend.bot or friend.id == ctx.author.id:
            await ctx.send("Pick another friend, not yourself or a bot.")
        else:
            self.store.add_award(friend.id, name, ctx.author.id)
            await ctx.send(f"{friend.display_name} received the award {name}.")

    @commands.command()
    async def unaward(
        self,
        ctx: commands.Context[commands.Bot],
        friend: discord.Member,
        *,
        name: str = "",
    ) -> None:
        is_owner = await ctx.bot.is_owner(ctx.author)
        removed = self.store.remove_award(
            friend.id, name.strip(), ctx.author.id, is_owner=is_owner
        )
        await ctx.send(
            "Award removed." if removed else "No such award that you can remove."
        )
