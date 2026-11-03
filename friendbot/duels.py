import random

import discord
from discord.ext import commands

from friendbot.storage import Outcome, Store

DUEL_MIN = 1
DUEL_MAX = 100


def duel_scores(rng: random.Random) -> tuple[int, int]:
    return rng.randint(DUEL_MIN, DUEL_MAX), rng.randint(DUEL_MIN, DUEL_MAX)


def duel_outcome(challenger: int, opponent: int) -> Outcome:
    if challenger > opponent:
        return "win"
    if challenger < opponent:
        return "loss"
    return "draw"


def format_duel(
    names: tuple[str, str], scores: tuple[int, int], outcome: Outcome
) -> str:
    results = {"win": f"{names[0]} wins!", "loss": f"{names[1]} wins!", "draw": "Draw!"}
    return f"{names[0]}: {scores[0]} | {names[1]}: {scores[1]}. {results[outcome]}"


class Duels(commands.Cog):
    def __init__(self, store: Store, rng: random.Random) -> None:
        self.store = store
        self.rng = rng

    @commands.command()
    async def duel(
        self, ctx: commands.Context[commands.Bot], friend: discord.Member
    ) -> None:
        if friend.bot or friend.id == ctx.author.id:
            await ctx.send("Duel another friend, not yourself or a bot.")
            return
        scores = duel_scores(self.rng)
        outcome = duel_outcome(*scores)
        self.store.record_duel(ctx.author.id, friend.id, outcome)
        names = (ctx.author.display_name, friend.display_name)
        await ctx.send(format_duel(names, scores, outcome))
