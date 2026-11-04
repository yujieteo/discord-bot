import asyncio
import logging
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import discord
from discord.ext import commands

from friendbot import messages
from friendbot.storage import Rivalry, Store

log = logging.getLogger(__name__)

START_HP = 100
MAX_DAMAGE = 20
FRAME_SECONDS = 1.5
RECENT_LINES = 3

Sleep = Callable[[float], Awaitable[None]]
Send = Callable[[str], Awaitable[None]]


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


def hp_after(fight: Fight, count: int) -> tuple[int, int]:
    hp = [START_HP, START_HP]
    for attack in fight.attacks[:count]:
        hp[1 - attack.attacker] = attack.hp_after
    return hp[0], hp[1]


def attack_line(attack: Attack, names: tuple[str, str]) -> str:
    source, target = names[attack.attacker], names[1 - attack.attacker]
    return messages.attack_text(source, target, attack.damage)


def rivalry_line(winner: str, loser: str, rivalry: Rivalry) -> str:
    return messages.rivalry_text(winner, loser, rivalry.wins, rivalry.losses)


def render_frame(
    fight: Fight, names: tuple[str, str], count: int, rivalry: str | None = None
) -> str:
    hp = hp_after(fight, count)
    lines = [messages.hp_line(names[i], hp[i], START_HP) for i in (0, 1)]
    done = count >= len(fight.attacks)
    shown = [
        attack_line(a, names)
        for a in fight.attacks[max(0, count - RECENT_LINES) : count]
    ]
    if not shown:
        lines.append(messages.DUEL_START)
    else:
        lines.extend(shown[:-1])
        lines.append(shown[-1] if done else f"**{shown[-1]}**")
    if done:
        lines.append(messages.duel_winner(names[fight.winner]))
        if rivalry:
            lines.append(rivalry)
    return "\n".join(lines)


def build_frames(
    fight: Fight, names: tuple[str, str], rivalry: str | None
) -> list[str]:
    total = len(fight.attacks)
    return [
        render_frame(fight, names, count, rivalry if count == total else None)
        for count in range(total + 1)
    ]


async def play_frames(
    frames: list[str],
    post: Send,
    edit: Send,
    sleep: Sleep = asyncio.sleep,
    delay: float = FRAME_SECONDS,
) -> None:
    await post(frames[0])
    for frame in frames[1:]:
        await sleep(delay)
        await edit(frame)


class Duels(commands.Cog):
    def __init__(
        self, store: Store, rng: random.Random, sleep: Sleep = asyncio.sleep
    ) -> None:
        self.store = store
        self.rng = rng
        self.sleep = sleep
        self.busy: set[int] = set()

    @commands.command(help="Fight a friend in a live HP duel.")
    @commands.guild_only()
    async def duel(
        self, ctx: commands.Context[commands.Bot], friend: discord.Member
    ) -> None:
        if friend.bot or friend.id == ctx.author.id:
            await ctx.send(messages.DUEL_OTHER)
            return
        if ctx.author.id in self.busy:
            await ctx.send(messages.DUEL_SELF_BUSY)
            return
        if friend.id in self.busy:
            await ctx.send(messages.duel_busy(friend.display_name))
            return
        players = {ctx.author.id, friend.id}
        self.busy |= players
        try:
            await self.run_duel(ctx, friend)
        finally:
            self.busy -= players

    async def run_duel(
        self, ctx: commands.Context[commands.Bot], friend: discord.Member
    ) -> None:
        members = (ctx.author, friend)
        names = (ctx.author.display_name, friend.display_name)
        fight = simulate_fight(self.rng)
        winner, loser = members[fight.winner], members[1 - fight.winner]
        self.store.record_duel(winner.id, loser.id)
        rivalry = rivalry_line(
            names[fight.winner],
            names[1 - fight.winner],
            self.store.rivalry(winner.id, loser.id),
        )
        frames = build_frames(fight, names, rivalry)
        holder: list[discord.Message] = []

        async def post(text: str) -> None:
            holder.append(await ctx.send(text))

        async def edit(text: str) -> None:
            await holder[0].edit(content=text)

        try:
            await play_frames(frames, post, edit, self.sleep)
        except discord.HTTPException:
            log.exception("Duel message update failed")
