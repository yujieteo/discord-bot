from discord.ext import commands

from friendbot import messages
from friendbot.storage import Store

DEFAULT_HP = 1000
MAX_HP = 1_000_000
MAX_NUMBER = 10**9
TOP = 3
CHECK = "\N{WHITE HEAVY CHECK MARK}"


def format_top(top: list[tuple[int, int]]) -> str:
    if not top:
        return messages.NONE_YET
    return ", ".join(f"<@{user}> {damage}" for user, damage in top)


class Boss(commands.Cog):
    def __init__(self, store: Store) -> None:
        self.store = store

    @commands.group(
        invoke_without_command=True,
        help="Show the boss HP, next number and top damage.",
    )
    async def boss(self, ctx: commands.Context[commands.Bot]) -> None:
        state = self.store.boss_state()
        if state is None:
            await ctx.send(messages.BOSS_NONE)
            return
        top = format_top(self.store.boss_top(TOP))
        await ctx.send(
            messages.boss_state(
                alive=state.active,
                hp=state.hp,
                max_hp=state.max_hp,
                next_number=state.next_number,
                top=top,
            )
        )

    @boss.command(name="start", help="Start a new boss (owner only).")
    @commands.is_owner()
    async def start(
        self, ctx: commands.Context[commands.Bot], hp: int = DEFAULT_HP
    ) -> None:
        if not 1 <= hp <= MAX_HP:
            await ctx.send(messages.boss_hp_range(MAX_HP))
            return
        self.store.start_boss(hp)
        await ctx.send(messages.boss_started(hp))

    @commands.command(help="Count the next number to hit the boss.")
    @commands.guild_only()
    async def hitboss(self, ctx: commands.Context[commands.Bot], number: int) -> None:
        if not 0 <= number <= MAX_NUMBER:
            await ctx.send(messages.boss_number_range(MAX_NUMBER))
            return
        result = self.store.boss_count(ctx.author.id, number)
        if result is None:
            await ctx.send(messages.BOSS_NOT_THERE)
            return
        name = ctx.author.display_name
        if result.kind in messages.BREAKS:
            await ctx.send(
                messages.boss_chain_broken(
                    name, messages.BREAKS[result.kind], result.state.hp
                )
            )
            return
        await ctx.message.add_reaction(CHECK)
        if result.kind == "defeated":
            top = format_top(self.store.boss_top(TOP))
            await ctx.send(messages.boss_defeated(name, top))
