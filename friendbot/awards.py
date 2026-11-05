import discord
from discord.ext import commands

from friendbot import messages, ui
from friendbot.storage import Store

MAX_AWARD_NAME = 100


class Awards(commands.Cog):
    def __init__(self, store: Store) -> None:
        super().__init__()
        assert MAX_AWARD_NAME > 0, "award name limit must be positive"
        assert hasattr(store, "add_award"), "store must support awards"
        self.store = store

    @commands.command(help="Give a friend an award.")
    async def award(
        self,
        ctx: commands.Context[commands.Bot],
        friend: discord.Member,
        *,
        name: str = "",
    ) -> None:
        assert MAX_AWARD_NAME > 0, "award name limit must be positive"
        assert friend.id != 0, "friend id must be set"
        name = name.strip()
        if not name or len(name) > MAX_AWARD_NAME:
            _ = await ctx.send(
                view=ui.card(messages.award_length(MAX_AWARD_NAME), ui.FRIENDS)
            )
        elif friend.bot or friend.id == ctx.author.id:
            _ = await ctx.send(view=ui.card(messages.PICK_OTHER, ui.FRIENDS))
        else:
            self.store.add_award(friend.id, name, ctx.author.id)
            _ = await ctx.send(
                view=ui.card(
                    messages.award_given(friend.display_name, name), ui.FRIENDS
                )
            )

    @commands.command(help="Remove an award.")
    async def unaward(
        self,
        ctx: commands.Context[commands.Bot],
        friend: discord.Member,
        *,
        name: str = "",
    ) -> None:
        assert MAX_AWARD_NAME > 0, "award name limit must be positive"
        assert friend.id != 0, "friend id must be set"
        is_owner = await ctx.bot.is_owner(ctx.author)
        removed = self.store.remove_award(
            friend.id, name.strip(), ctx.author.id, is_owner=is_owner
        )
        _ = await ctx.send(
            view=ui.card(
                messages.AWARD_REMOVED if removed else messages.AWARD_MISSING,
                ui.FRIENDS,
            )
        )
