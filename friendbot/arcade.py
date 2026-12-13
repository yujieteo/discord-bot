import asyncio
import contextlib
import logging
import random
import time
from dataclasses import dataclass, field

import discord
from discord.ext import commands

from friendbot import arcade_text as text
from friendbot import menus, say, ui
from friendbot.frames import Sleep
from friendbot.party import name_of
from friendbot.storage import Store
from friendbot.ui import close

log = logging.getLogger(__name__)

POND_SIDE = 7
POND_GEESE = 8
DUCK_LANES = 4
DUCK_TRACK = 10
DUCK_STEPS = (0, 1, 1, 2, 2, 3)
DUCK_SECONDS = 20
DUCK_FRAME_SECONDS = 1.3
MAX_FRAMES = 40
SPIN_REELS = 3
SPIN_SECONDS = 0.9
SCRATCH_SIDE = 3
POP_SIDE = 7
GO_ACTIONS = frozenset({"go", "start"})
CANCEL_ACTIONS = frozenset({"stop", "cancel", "quit"})
Cell = tuple[int, int]


def around(cell: Cell) -> list[Cell]:
    row, col = cell
    return [
        (row + dr, col + dc)
        for dr in (-1, 0, 1)
        for dc in (-1, 0, 1)
        if (dr or dc) and 0 <= row + dr < POND_SIDE and 0 <= col + dc < POND_SIDE
    ]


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
    return frames, winner


def scratch_rows(rng: random.Random) -> tuple[list[str], int]:
    grid = [
        [rng.choice(text.SCRATCH_SYMBOLS) for _ in range(SCRATCH_SIDE)]
        for _ in range(SCRATCH_SIDE)
    ]
    span = range(SCRATCH_SIDE)
    runs = [*grid, *([row[n] for row in grid] for n in span)]
    runs.append([grid[n][n] for n in span])
    runs.append([grid[n][SCRATCH_SIDE - 1 - n] for n in span])
    lines = sum(len(set(run)) == 1 for run in runs)
    rows = ["".join(f"||{tile}||" for tile in row) for row in grid]
    return rows, lines


def pop_rows(rng: random.Random) -> list[str]:
    duck = (rng.randrange(POP_SIDE), rng.randrange(POP_SIDE))
    return [
        "".join(
            f"||{text.DUCK if (row, col) == duck else text.BUBBLE}||"
            for col in range(POP_SIDE)
        )
        for row in range(POP_SIDE)
    ]


@dataclass(slots=True)
class DuckRace:
    names: list[str]
    picks: dict[int, int] = field(default_factory=dict)
    fans: dict[int, str] = field(default_factory=dict)
    open: bool = True
    hurry: asyncio.Event = field(default_factory=asyncio.Event)
    starter: int = 0
    cancelled: bool = False

    def fans_of(self, lane: int) -> list[str]:
        return [self.fans[user] for user, pick in self.picks.items() if pick == lane]


def resolve_lane(word: str, names: list[str]) -> int | None:
    cleaned = word.strip().rstrip(".")
    if cleaned.isascii() and cleaned.isdigit():
        idx = int(cleaned) - 1
        return idx if 0 <= idx < len(names) else None
    folded = cleaned.casefold()
    for idx, name in enumerate(names):
        if name.casefold() == folded:
            return idx
    return None


class Arcade(commands.Cog):
    def __init__(
        self, store: Store, rng: random.Random, sleep: Sleep = asyncio.sleep
    ) -> None:
        super().__init__()
        self.store = store
        self.rng = rng
        self.sleep = sleep
        self.races: dict[int, DuckRace] = {}

    async def say(
        self,
        ctx: commands.Context[commands.Bot],
        body: str,
        actions: tuple[ui.Action, ...] = (),
    ) -> None:
        try:
            await say.say(ctx, body, actions)
        except discord.NotFound:
            log.warning("Arcade reply target expired in channel %s", ctx.channel.id)
        except discord.HTTPException:
            log.warning("Arcade reply failed in channel %s", ctx.channel.id)

    async def _show(self, ctx: commands.Context[commands.Bot], view: ui.Card) -> bool:
        try:
            await ui.show(ctx, view, reply=False)
        except discord.NotFound:
            log.warning("Arcade card target expired in channel %s", ctx.channel.id)
            return False
        except discord.HTTPException:
            log.warning("Arcade card failed to send in channel %s", ctx.channel.id)
            return False
        return True

    async def _close(self, view: ui.Card) -> None:
        try:
            await close(view)
        except discord.HTTPException:
            log.warning("Arcade card failed to close cleanly")

    async def _wait_event(self, event: asyncio.Event, seconds: float) -> None:
        timer = asyncio.ensure_future(self.sleep(seconds))
        early = asyncio.ensure_future(event.wait())
        try:
            await asyncio.wait({timer, early}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            timer.cancel()
            early.cancel()

    async def play(
        self, ctx: commands.Context[commands.Bot], pages: list[str], delay: float
    ) -> None:
        try:
            message = await ctx.send(view=ui.card(pages[0], ui.FRIENDS))
        except discord.HTTPException:
            log.warning("Arcade frame failed to send in channel %s", ctx.channel.id)
            return
        for page in pages[1:]:
            await self.sleep(delay)
            with contextlib.suppress(discord.HTTPException):
                await message.edit(
                    view=ui.card(page, ui.FRIENDS), allowed_mentions=ui.NONE
                )

    @commands.command(help="Spin the hot spring machine. No coins, no stakes.")
    async def spin(self, ctx: commands.Context[commands.Bot]) -> None:
        reels = [self.rng.choice(text.REELS) for _ in range(SPIN_REELS)]
        name = name_of(ctx.author)
        pages = [
            text.spin_frame(reels[:n] + [text.HIDDEN] * (SPIN_REELS - n))
            for n in range(SPIN_REELS)
        ]
        await self.play(ctx, pages, SPIN_SECONDS)
        await self.sleep(SPIN_SECONDS)
        end = text.spin_frame(reels, text.spin_end(name, reels))
        await self.say(ctx, end, (menus.SPIN,))
        if ctx.guild is not None and len(set(reels)) == 1:
            news = text.spin_news(name, reels[0])
            self.store.add_news(ctx.guild.id, int(time.time()), news)

    @commands.command(
        help="Get a scratch card of nine hidden tiles. Three of a kind in a "
        "line wins the respect of capy."
    )
    async def scratch(self, ctx: commands.Context[commands.Bot]) -> None:
        rows, lines = scratch_rows(self.rng)
        await self.say(ctx, text.scratch_text(rows, lines), (menus.SCRATCH,))

    @commands.command(help="Get a sheet of bubble wrap. One bubble hides a duck.")
    async def pop(self, ctx: commands.Context[commands.Bot]) -> None:
        rows = pop_rows(self.rng)
        await self.say(ctx, text.pop_text(rows), (menus.POP,))

    @commands.command(
        help="Open a goose pond: tap the hidden tiles and wake no goose. "
        "A number counts the geese next to a tile."
    )
    async def pond(self, ctx: commands.Context[commands.Bot]) -> None:
        rows = pond_rows(self.rng)
        await self.say(ctx, text.pond_text(rows, POND_GEESE), (menus.POND,))

    @commands.command(
        brief="Start a duck race in the channel (no stakes).",
        help=(
            "Start a duck race in the channel: `?ducks` (no stakes).\n"
            "Pick a duck with the buttons, start early with `?ducks go`, "
            "or cancel with `?ducks stop`."
        ),
    )
    @commands.guild_only()
    async def ducks(
        self, ctx: commands.Context[commands.Bot], *, lane: str = ""
    ) -> None:
        word = lane.strip()
        if word:
            await self.take_pick(ctx, word)
            return
        channel = ctx.channel.id
        if channel in self.races:
            await self.say(ctx, text.DUCKS_BUSY)
            return
        race = DuckRace(
            self.rng.sample(text.DUCK_NAMES, DUCK_LANES), starter=ctx.author.id
        )
        self.races[channel] = race
        try:
            await self.run_race(ctx, race)
        finally:
            race.open = False
            self.races.pop(channel, None)

    async def take_pick(self, ctx: commands.Context[commands.Bot], word: str) -> None:
        race = self.races.get(ctx.channel.id)
        user = ctx.author.id
        if race is None or not race.open:
            await self.say(ctx, text.DUCKS_NONE)
            return
        folded = word.strip().casefold()
        if folded in GO_ACTIONS:
            if user != race.starter and user not in race.picks:
                await self.say(ctx, text.DUCKS_NO_GO)
                return
            race.hurry.set()
            await self.say(ctx, text.ducks_started(name_of(ctx.author)))
            return
        if folded in CANCEL_ACTIONS:
            if user != race.starter:
                await self.say(ctx, text.DUCKS_NO_CANCEL)
                return
            race.cancelled = True
            race.hurry.set()
            await self.say(ctx, text.ducks_cancelled(name_of(ctx.author)))
            return
        idx = resolve_lane(word, race.names)
        if idx is None:
            await self.say(ctx, text.ducks_invalid(len(race.names)))
            return
        if user in race.picks:
            await self.say(ctx, text.DUCKS_PICKED)
            return
        race.picks[user] = idx
        race.fans[user] = name_of(ctx.author)
        duck = race.names[idx]
        await self.say(ctx, text.ducks_picked(race.fans[user], duck))

    async def run_race(
        self, ctx: commands.Context[commands.Bot], race: DuckRace
    ) -> None:
        page = text.ducks_open(race.names, DUCK_SECONDS)
        opening = ui.card(page, ui.FRIENDS, actions=menus.duck_picks(race.names))
        if not await self._show(ctx, opening):
            return
        await self._wait_event(race.hurry, DUCK_SECONDS)
        race.open = False
        await self._close(opening)
        if race.cancelled:
            return
        frames, winner = run_ducks(self.rng)
        pages = [text.ducks_frame(race.names, places, DUCK_TRACK) for places in frames]
        await self.play(ctx, pages, DUCK_FRAME_SECONDS)
        fans = race.fans_of(winner)
        duck = race.names[winner]
        line = self.rng.choice(text.DUCK_LINES)
        await self.say(ctx, text.ducks_result(duck, fans, line), (menus.DUCKS,))
        if ctx.guild is not None:
            news = text.ducks_news(duck, fans)
            self.store.add_news(ctx.guild.id, int(time.time()), news)
