import random
from dataclasses import dataclass

import discord
from discord.ext import commands

from friendbot.storage import Rivalry, Store

START_HP = 100
MAX_DAMAGE = 20
DISCORD_LIMIT = 2000


@dataclass(frozen=True)
class Attack:
    attacker: int
    damage: int
    hp_after: int


@dataclass(frozen=True)
class Fight:
    attacks: list[Attack]
    winner: int


def simulate_fight(rng: random.Random) -> Fight:
    hp = [START_HP, START_HP]
    attacker = rng.randint(0, 1)
    attacks: list[Attack] = []
    while True:
        target = 1 - attacker
        damage = rng.randint(0, MAX_DAMAGE)
        hp[target] = max(0, hp[target] - damage)
        attacks.append(Attack(attacker, damage, hp[target]))
        if hp[target] == 0:
            return Fight(attacks, attacker)
        attacker = target


def attack_line(attack: Attack, names: tuple[str, str]) -> str:
    source, target = names[attack.attacker], names[1 - attack.attacker]
    if attack.damage == 0:
        return f"{source} misses {target}. {target} has {attack.hp_after} HP."
    return (
        f"{source} hits {target} for {attack.damage} damage."
        f" {target} has {attack.hp_after} HP."
    )


def rivalry_line(winner: str, loser: str, rivalry: Rivalry) -> str:
    return (
        f"Rivalry: {winner} {rivalry.wins} - {rivalry.losses} {loser}."
        f" Latest: {winner} won."
    )


def split_lines(lines: list[str], limit: int = DISCORD_LIMIT) -> list[str]:
    chunks: list[str] = []
    current = ""
    for raw in lines:
        line = raw[:limit]
        if current and len(current) + 1 + len(line) > limit:
            chunks.append(current)
            current = line
        else:
            current = f"{current}\n{line}" if current else line
    if current:
        chunks.append(current)
    return chunks


class Duels(commands.Cog):
    def __init__(self, store: Store, rng: random.Random) -> None:
        self.store = store
        self.rng = rng

    @commands.command()
    @commands.guild_only()
    async def duel(
        self, ctx: commands.Context[commands.Bot], friend: discord.Member
    ) -> None:
        if friend.bot or friend.id == ctx.author.id:
            await ctx.send("Duel another friend, not yourself or a bot.")
            return
        members = (ctx.author, friend)
        names = (ctx.author.display_name, friend.display_name)
        fight = simulate_fight(self.rng)
        winner, loser = members[fight.winner], members[1 - fight.winner]
        self.store.record_duel(winner.id, loser.id)
        lines = [attack_line(a, names) for a in fight.attacks]
        lines.append(f"{names[fight.winner]} wins!")
        rivalry = self.store.rivalry(winner.id, loser.id)
        lines.append(
            rivalry_line(names[fight.winner], names[1 - fight.winner], rivalry)
        )
        for chunk in split_lines(lines):
            await ctx.send(chunk)
