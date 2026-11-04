import discord
from discord.ext import commands

from friendbot.bossrules import Kind
from friendbot.storage import Store

DEFAULT_HP = 1000
MAX_HP = 1_000_000
MAX_NUMBER = 10**9
TOP = 3
CHECK = "\N{WHITE HEAVY CHECK MARK}"

BREAKS: dict[Kind, str] = {
    "wrong": "wrong number",
    "repeat": "2 counts in a row from the same friend",
}


def format_top(top: list[tuple[int, int]]) -> str:
    if not top:
        return "none yet"
    return ", ".join(f"<@{user}> {damage}" for user, damage in top)


class Boss(commands.Cog):
    def __init__(self, store: Store) -> None:
        self.store = store

    @commands.group(invoke_without_command=True)
    async def boss(self, ctx: commands.Context[commands.Bot]) -> None:
        state = self.store.boss_state()
        if state is None:
            await ctx.send("There is no boss yet. The owner can use ?boss start.")
            return
        top = format_top(self.store.boss_top(TOP))
        status = "alive" if state.active else "defeated"
        await ctx.send(
            f"Boss {status}: {state.hp}/{state.max_hp} HP.\n"
            f"Next number: {state.next_number}. Use ?hitboss <number>.\n"
            f"Top damage: {top}"
        )

    @boss.command(name="start")
    @commands.is_owner()
    async def start(
        self, ctx: commands.Context[commands.Bot], hp: int = DEFAULT_HP
    ) -> None:
        if not 1 <= hp <= MAX_HP:
            await ctx.send(f"Boss HP must be from 1 to {MAX_HP}.")
            return
        self.store.start_boss(hp)
        await ctx.send(
            f"A new boss appears with {hp} HP. Count from 1 with ?hitboss 1."
        )

    @commands.command()
    @commands.guild_only()
    async def hitboss(self, ctx: commands.Context[commands.Bot], number: int) -> None:
        if not 0 <= number <= MAX_NUMBER:
            await ctx.send(f"Use a whole number from 0 to {MAX_NUMBER}.")
            return
        result = self.store.boss_count(ctx.author.id, number)
        if result is None:
            await ctx.send("There is no boss to hit. The owner can use ?boss start.")
            return
        name = ctx.author.display_name
        if result.kind in BREAKS:
            await ctx.send(
                f"{name} broke the chain: {BREAKS[result.kind]}."
                f" The next number is 1. The boss has {result.state.hp} HP."
            )
            return
        await ctx.message.add_reaction(CHECK)
        if result.kind == "defeated":
            top = format_top(self.store.boss_top(TOP))
            await ctx.send(
                f"The boss is defeated! {name} made the last count.\n"
                f"Top 3 damage: {top}"
            )
