import asyncio
import contextlib
import random
import time
from dataclasses import dataclass, field

import discord
from discord.ext import commands

from friendbot import arcade_text as text
from friendbot import menus, ui
from friendbot.frames import Sleep
from friendbot.party import name_of
from friendbot.quips import close
from friendbot.storage import Store

POND_SIDE = 7
POND_GEESE = 8
DUCK_LANES = 4
DUCK_TRACK = 10
DUCK_STEPS = (0, 1, 1, 2, 2, 3)
DUCK_SECONDS = 20
DUCK_FRAME_SECONDS = 1.3
MAX_FRAMES = 40
Cell = tuple[int, int]


def around(cell: Cell) -> list[Cell]:
    row, col = cell
    found = [
        (row + dr, col + dc)
        for dr in (-1, 0, 1)
        for dc in (-1, 0, 1)
        if (dr or dc) and 0 <= row + dr < POND_SIDE and 0 <= col + dc < POND_SIDE
    ]
    assert cell not in found, "a tile is not next to itself"
    return found


def open_water(geese: set[Cell], start: Cell) -> set[Cell]:
    seen = {start}
    queue = [start]
    for cell in queue:
        if any(near in geese for near in around(cell)):
            continue
        for near in around(cell):
            if near not in seen:
                seen.add(near)
                queue.append(near)
    assert not seen & geese, "open water has no goose"
    return seen


def pond_rows(rng: random.Random) -> list[str]:
    cells = [(row, col) for row in range(POND_SIDE) for col in range(POND_SIDE)]
    geese = set(rng.sample(cells, POND_GEESE))
    counts = {c: sum(near in geese for near in around(c)) for c in cells}
    calm = [c for c in cells if c not in geese and counts[c] == 0]
    safe = [c for c in cells if c not in geese]
    shown = open_water(geese, rng.choice(calm or safe))
    rows: list[str] = []
    for row in range(POND_SIDE):
        tiles: list[str] = []
        for col in range(POND_SIDE):
            cell = (row, col)
            count = counts[cell]
            mark = text.WATER if count == 0 else text.COUNTS[count - 1]
            mark = text.GOOSE if cell in geese else mark
            tiles.append(mark if cell in shown else f"||{mark}||")
        rows.append("".join(tiles))
    assert len(rows) == POND_SIDE, "one row per side"
    assert sum(row.count(text.GOOSE) for row in rows) == POND_GEESE, "geese hide"
    return rows


def run_ducks(rng: random.Random) -> tuple[list[list[int]], int]:
    places = [0] * DUCK_LANES
    frames = [list(places)]
    while max(places) < DUCK_TRACK and len(frames) < MAX_FRAMES:
        places = [min(DUCK_TRACK, place + rng.choice(DUCK_STEPS)) for place in places]
        frames.append(list(places))
    while max(places) < DUCK_TRACK:
        places[rng.randrange(DUCK_LANES)] = DUCK_TRACK
        frames.append(list(places))
    first = [lane for lane, place in enumerate(places) if place == DUCK_TRACK]
    winner = rng.choice(first)
    for lane in first:
        if lane != winner:
            frames[-1][lane] = DUCK_TRACK - 1
    assert frames[-1].count(DUCK_TRACK) == 1, "one duck wins"
    assert len(frames) <= MAX_FRAMES + 1, "the race ends"
    return frames, winner


@dataclass
class DuckRace:
    names: list[str]
    picks: dict[int, int] = field(default_factory=dict)
    fans: dict[int, str] = field(default_factory=dict)
    open: bool = True

    def fans_of(self, lane: int) -> list[str]:
        found = [self.fans[user] for user, pick in self.picks.items() if pick == lane]
        assert len(found) <= len(self.picks), "fans come from the picks"
        return found


class Arcade(commands.Cog):
    def __init__(
        self, store: Store, rng: random.Random, sleep: Sleep = asyncio.sleep
    ) -> None:
        super().__init__()
        self.store = store
        self.rng = rng
        self.sleep = sleep
        self.races: dict[int, DuckRace] = {}
        assert not self.races, "no race starts open"

    async def say(
        self,
        ctx: commands.Context[commands.Bot],
        body: str,
        actions: tuple[ui.Action, ...] = (),
    ) -> None:
        assert body, "message has text"
        await ui.show(ctx, ui.card(body, ui.FRIENDS, actions=actions), reply=False)

    @commands.command(
        help="Open a goose pond: tap the hidden tiles and wake no goose. "
        "A number counts the geese next to a tile."
    )
    async def pond(self, ctx: commands.Context[commands.Bot]) -> None:
        rows = pond_rows(self.rng)
        assert len(rows) == POND_SIDE, "one row per side"
        await self.say(ctx, text.pond_text(rows, POND_GEESE), (menus.POND,))

    @commands.command(
        help="Start a duck race in the channel: ?ducks. Friends pick a duck "
        "with the buttons, then the ducks race. No stakes."
    )
    @commands.guild_only()
    async def ducks(self, ctx: commands.Context[commands.Bot], lane: str = "") -> None:
        word = lane.strip()
        if word:
            await self.take_pick(ctx, word)
            return
        channel = ctx.channel.id
        if channel in self.races:
            await self.say(ctx, text.DUCKS_BUSY)
            return
        race = DuckRace(self.rng.sample(text.DUCK_NAMES, DUCK_LANES))
        self.races[channel] = race
        try:
            await self.run_race(ctx, race)
        finally:
            race.open = False
            del self.races[channel]

    async def take_pick(self, ctx: commands.Context[commands.Bot], word: str) -> None:
        race = self.races.get(ctx.channel.id)
        user = ctx.author.id
        lanes = [str(n) for n in range(1, DUCK_LANES + 1)]
        assert len(lanes) == DUCK_LANES, "one number per lane"
        if race is None or not race.open or word not in lanes:
            await self.say(ctx, text.DUCKS_NONE)
            return
        if user in race.picks:
            await self.say(ctx, text.DUCKS_PICKED)
            return
        race.picks[user] = int(word) - 1
        race.fans[user] = name_of(ctx.author)
        duck = race.names[race.picks[user]]
        await self.say(ctx, text.ducks_picked(race.fans[user], duck))

    async def run_race(
        self, ctx: commands.Context[commands.Bot], race: DuckRace
    ) -> None:
        assert race.open, "the race takes picks"
        page = text.ducks_open(race.names, DUCK_SECONDS)
        opening = ui.card(page, ui.FRIENDS, actions=menus.duck_picks(race.names))
        await ui.show(ctx, opening, reply=False)
        await self.sleep(DUCK_SECONDS)
        race.open = False
        await close(opening)
        frames, winner = run_ducks(self.rng)
        pages = [text.ducks_frame(race.names, places, DUCK_TRACK) for places in frames]
        message = await ctx.send(view=ui.card(pages[0], ui.FRIENDS))
        for page in pages[1:]:
            await self.sleep(DUCK_FRAME_SECONDS)
            with contextlib.suppress(discord.HTTPException):
                _ = await message.edit(
                    view=ui.card(page, ui.FRIENDS), allowed_mentions=ui.NONE
                )
        fans = race.fans_of(winner)
        duck = race.names[winner]
        line = self.rng.choice(text.DUCK_LINES)
        await self.say(ctx, text.ducks_result(duck, fans, line), (menus.DUCKS,))
        if ctx.guild is not None:
            news = text.ducks_news(duck, fans)
            self.store.add_news(ctx.guild.id, int(time.time()), news)
