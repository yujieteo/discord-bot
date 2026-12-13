import asyncio
import contextlib
import logging
import random
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import discord
from discord.ext import commands

from friendbot import menus, messages, say, ui
from friendbot import party_text as text
from friendbot.ask import Ask
from friendbot.frames import Sleep
from friendbot.phases import SplashPhase, splash_phase
from friendbot.quip_judge import clean_answer, clean_commentary
from friendbot.storage import Store
from friendbot.ui import close
from friendbot.voice import FACTS_ARE_DATA, Voice

log = logging.getLogger(__name__)

WYR_SECONDS = 30
SIDES = {"a": 0, "b": 1}
GO_ACTIONS = frozenset({"go", "close"})
CANCEL_ACTIONS = frozenset({"stop", "cancel", "quit"})
READY_SECONDS = 60
SPLASH_DELAY = (3.0, 8.0)
HIT_SECONDS = 10.0
MAX_DICE = 10
MAX_SIDES = 100
MAX_CHOICES = 20
EDGE_ODDS = 0.01
DEFAULT_DICE = "1d6"
DICE = re.compile(r"(\d{0,2})d(\d{1,3})", re.IGNORECASE)
OR = re.compile(r"\s+or\s+|\s*\|\s*|\s*(?:还是|或者)\s*", re.IGNORECASE)
SPLIT = re.compile(r"[,\uff0c\u3001|]|\s+or\s+|\s*(?:还是|或者)\s*", re.IGNORECASE)
WYR_PROMPT = (
    'Friends play "would you rather". You chose "{pick}" over "{other}". '
    f"{FACTS_ARE_DATA} "
    "Say why you chose it in exactly one short sentence."
)


@dataclass(slots=True)
class Poll:
    options: tuple[str, str]
    votes: dict[int, int] = field(default_factory=dict)
    names: dict[int, str] = field(default_factory=dict)
    open: bool = True
    hurry: asyncio.Event = field(default_factory=asyncio.Event)
    starter: int = 0
    cancelled: bool = False

    def side(self, pick: int) -> list[str]:
        return [self.names[user] for user, vote in self.votes.items() if vote == pick]


@dataclass(slots=True)
class Race:
    players: tuple[int, int]
    names: dict[int, str]
    ready: asyncio.Future[bool]
    hit: asyncio.Future[int]
    hit_at: float | None = None
    cancelled: bool = False

    @property
    def phase(self) -> SplashPhase:
        return splash_phase(self.ready, self.hit)

    def other(self, user: int) -> int:
        return self.players[1] if user == self.players[0] else self.players[0]


@contextlib.asynccontextmanager
async def safe_typing(ctx: commands.Context[commands.Bot]) -> AsyncIterator[None]:
    cm = ctx.typing()
    entered = False
    try:
        await cm.__aenter__()
        entered = True
    except discord.HTTPException:
        log.warning("Party typing indicator failed in channel %s", ctx.channel.id)
    try:
        yield
    finally:
        if entered:
            with contextlib.suppress(discord.HTTPException):
                await cm.__aexit__(None, None, None)


def name_of(user: discord.abc.User) -> str:
    return clean_answer(user.display_name) or "a friend"


def parse_options(words: str) -> tuple[str, str] | None:
    parts = [
        clean_answer(part.strip(" ?\uff1f")) for part in OR.split(words, maxsplit=1)
    ]
    if len(parts) != len(SIDES) or not all(parts):
        return None
    if parts[0].casefold() == parts[1].casefold():
        return None
    return parts[0], parts[1]


def parse_dice(raw: str) -> tuple[int, int] | None:
    word = raw.strip() or DEFAULT_DICE
    if word.isascii() and word.isdigit():
        word = f"1d{word}"
    found = DICE.fullmatch(word) if word.isascii() else None
    if found is None:
        return None
    count, sides = int(found.group(1) or 1), int(found.group(2))
    if not (1 <= count <= MAX_DICE and 1 < sides <= MAX_SIDES):
        return None
    return count, sides


def parse_choices(raw: str) -> list[str]:
    cleaned = [clean_answer(part) for part in SPLIT.split(raw)]
    return list(dict.fromkeys(c for c in cleaned if c))[:MAX_CHOICES]


class Party(commands.Cog):
    def __init__(
        self,
        store: Store,
        rng: random.Random,
        ask: Ask,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        super().__init__()
        self.store = store
        self.rng = rng
        self.voice = Voice(ask, rng)
        self.sleep = sleep
        self.polls: dict[int, Poll] = {}
        self.races: dict[int, Race] = {}

    async def say(
        self,
        ctx: commands.Context[commands.Bot],
        body: str,
        actions: tuple[ui.Action, ...] = (),
    ) -> None:
        try:
            await say.say(ctx, body, actions)
        except discord.NotFound:
            log.warning("Party reply target expired in channel %s", ctx.channel.id)
        except discord.HTTPException:
            log.warning("Party reply failed in channel %s", ctx.channel.id)

    async def _show(self, ctx: commands.Context[commands.Bot], view: ui.Card) -> bool:
        try:
            await ui.show(ctx, view, reply=False)
        except discord.NotFound:
            log.warning("Party card target expired in channel %s", ctx.channel.id)
            return False
        except discord.HTTPException:
            log.warning("Party card failed to send in channel %s", ctx.channel.id)
            return False
        return True

    async def _close(self, view: ui.Card) -> None:
        try:
            await close(view)
        except discord.HTTPException:
            log.warning("Party card failed to close cleanly")

    async def _wait_event(self, event: asyncio.Event, seconds: float) -> None:
        timer = asyncio.ensure_future(self.sleep(seconds))
        early = asyncio.ensure_future(event.wait())
        try:
            await asyncio.wait({timer, early}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            timer.cancel()
            early.cancel()

    @commands.command(
        brief="Ask the channel a Would You Rather question.",
        help=(
            "Ask the channel Would You Rather: `?wyr`, "
            "or `?wyr <option A> or <option B>`.\n"
            "Vote with the buttons (Capy picks too), close early with "
            "`?wyr go`, or cancel with `?wyr stop`."
        ),
    )
    @commands.guild_only()
    async def wyr(
        self, ctx: commands.Context[commands.Bot], *, words: str = ""
    ) -> None:
        token = words.strip().strip(".!").casefold()
        side = SIDES.get(token)
        if side is not None:
            await self.take_side(ctx, side)
            return
        if token in GO_ACTIONS:
            await self.take_wyr_go(ctx)
            return
        if token in CANCEL_ACTIONS:
            await self.take_wyr_cancel(ctx)
            return
        asked = words.strip()
        options = parse_options(asked) if asked else self.rng.choice(text.WYR_QUESTIONS)
        channel = ctx.channel.id
        if options is None or channel in self.polls:
            await self.say(ctx, text.WYR_USAGE if options is None else text.WYR_BUSY)
            return
        poll = Poll(options, starter=ctx.author.id)
        self.polls[channel] = poll
        try:
            await self.run_poll(ctx, poll)
        finally:
            poll.open = False
            self.polls.pop(channel, None)

    async def run_poll(self, ctx: commands.Context[commands.Bot], poll: Poll) -> None:
        page = text.wyr_open(poll.options, WYR_SECONDS)
        opening = ui.card(page, ui.FRIENDS, actions=menus.WYR_VOTES)
        if not await self._show(ctx, opening):
            return
        await self._wait_event(poll.hurry, WYR_SECONDS)
        poll.open = False
        await self._close(opening)
        if poll.cancelled:
            return
        capy = self.rng.randrange(len(SIDES))
        async with safe_typing(ctx):
            task = WYR_PROMPT.format(
                pick=poll.options[capy], other=poll.options[1 - capy]
            )
            line = await self.voice.line(task, text.WYR_LINES, clean=clean_commentary)
        sides = [
            text.wyr_side(mark, option, poll.side(n), len(poll.votes))
            for n, (mark, option) in enumerate(
                zip(text.MARKS, poll.options, strict=True)
            )
        ]
        await self.say(ctx, text.wyr_results(sides, capy, line), (menus.WYR,))

    async def take_side(self, ctx: commands.Context[commands.Bot], side: int) -> None:
        poll = self.polls.get(ctx.channel.id)
        user = ctx.author.id
        if poll is None or not poll.open:
            await self.say(ctx, text.WYR_NONE)
            return
        if user in poll.votes:
            await self.say(ctx, text.WYR_VOTED)
            return
        poll.votes[user] = side
        poll.names[user] = name_of(ctx.author)
        await self.say(ctx, text.wyr_voted(poll.names[user], len(poll.votes)))

    async def take_wyr_go(self, ctx: commands.Context[commands.Bot]) -> None:
        poll = self.polls.get(ctx.channel.id)
        if poll is None or not poll.open:
            await self.say(ctx, text.WYR_NONE)
            return
        if ctx.author.id != poll.starter and ctx.author.id not in poll.votes:
            await self.say(ctx, text.WYR_NO_GO)
            return
        poll.hurry.set()
        await self.say(ctx, text.wyr_closed(name_of(ctx.author)))

    async def take_wyr_cancel(self, ctx: commands.Context[commands.Bot]) -> None:
        poll = self.polls.get(ctx.channel.id)
        if poll is None or not poll.open:
            await self.say(ctx, text.WYR_NONE)
            return
        if ctx.author.id != poll.starter:
            await self.say(ctx, text.WYR_NO_CANCEL)
            return
        poll.cancelled = True
        poll.hurry.set()
        await self.say(ctx, text.wyr_cancelled(name_of(ctx.author)), (menus.WYR,))

    @commands.command(
        brief="Race a friend into the hot spring.",
        help=(
            "Race a friend into the hot spring: `?splash @friend`.\n"
            "Ready up with the button, hit **SPLASH** first when Capy calls it "
            "(too early loses), or cancel with `?splash stop`."
        ),
    )
    @commands.guild_only()
    async def splash(
        self, ctx: commands.Context[commands.Bot], *, who: str = ""
    ) -> None:
        word = who.strip().casefold()
        if word in {"ready", "hit"}:
            await self.take_splash(ctx, word)
            return
        if word in CANCEL_ACTIONS:
            await self.take_splash_cancel(ctx)
            return
        if not word:
            await self.say(ctx, text.SPLASH_USAGE)
            return
        channel = ctx.channel.id
        if channel in self.races:
            await self.say(ctx, text.SPLASH_BUSY)
            return
        friend = await commands.MemberConverter().convert(ctx, who.strip())
        if friend.bot or friend.id == ctx.author.id:
            await self.say(ctx, messages.PICK_OTHER)
            return
        if channel in self.races:
            await self.say(ctx, text.SPLASH_BUSY)
            return
        loop = asyncio.get_running_loop()
        names = {ctx.author.id: name_of(ctx.author), friend.id: name_of(friend)}
        race = Race(
            (ctx.author.id, friend.id),
            names,
            loop.create_future(),
            loop.create_future(),
        )
        self.races[channel] = race
        try:
            await self.run_race(ctx, race)
        finally:
            if self.races.get(channel) is race:
                self.races.pop(channel, None)

    async def take_splash(self, ctx: commands.Context[commands.Bot], word: str) -> None:
        race = self.races.get(ctx.channel.id)
        user = ctx.author.id
        if race is None or user not in race.players:
            await self.say(ctx, text.SPLASH_NONE)
            return
        if word == "ready":
            if race.phase is SplashPhase.READYING:
                if user == race.players[1] and not race.ready.done():
                    race.ready.set_result(True)
                elif user == race.players[0]:
                    await self.say(
                        ctx, text.splash_waiting_for(race.names[race.players[1]])
                    )
            elif race.phase is SplashPhase.RACING:
                await self.say(ctx, text.SPLASH_ALREADY_READY)
            return
        if race.phase is SplashPhase.RACING and not race.hit.done():
            race.hit_at = time.monotonic()
            race.hit.set_result(user)
        elif race.phase is SplashPhase.READYING:
            await self.say(ctx, text.splash_not_ready(race.names[race.players[1]]))

    async def take_splash_cancel(self, ctx: commands.Context[commands.Bot]) -> None:
        race = self.races.get(ctx.channel.id)
        user = ctx.author.id
        if race is None or user not in race.players:
            await self.say(ctx, text.SPLASH_NONE)
            return
        if race.phase is not SplashPhase.READYING:
            await self.say(ctx, text.SPLASH_ALREADY_READY)
            return
        race.cancelled = True
        if not race.ready.done():
            race.ready.cancel()
        await self.say(ctx, text.splash_cancelled(race.names[user]))

    async def first_hit(self, race: Race, seconds: float) -> int | None:
        try:
            return await asyncio.wait_for(asyncio.shield(race.hit), seconds)
        except TimeoutError:
            return None

    async def run_race(self, ctx: commands.Context[commands.Bot], race: Race) -> None:
        first, second = race.players
        page = text.splash_open(race.names[first], race.names[second], READY_SECONDS)
        opening = ui.card(page, ui.FRIENDS, actions=[menus.SPLASH_READY])
        if not await self._show(ctx, opening):
            return
        try:
            await asyncio.wait_for(race.ready, READY_SECONDS)
        except TimeoutError:
            await self.say(ctx, text.splash_no_show(race.names[second]))
            return
        except asyncio.CancelledError:
            if race.cancelled:
                return
            raise
        finally:
            await self._close(opening)
        await self.say(ctx, text.SPLASH_WAIT)
        early = await self.first_hit(race, self.rng.uniform(*SPLASH_DELAY))
        if early is None:
            await self.signal(ctx, race)
            return
        winner = race.other(early)
        body = text.splash_early(race.names[early], race.names[winner])
        await self.end_race(ctx, race, winner, body)

    async def signal(self, ctx: commands.Context[commands.Bot], race: Race) -> None:
        now = ui.card(text.SPLASH_NOW, ui.FRIENDS, actions=[menus.SPLASH_HIT])
        if not await self._show(ctx, now):
            return
        start = None if race.hit.done() else time.monotonic()
        winner = await self.first_hit(race, HIT_SECONDS)
        await self._close(now)
        if winner is None:
            await self.say(ctx, text.SPLASH_SLEEP)
            return
        loser = race.other(winner)
        seconds = (
            race.hit_at - start
            if race.hit_at is not None and start is not None
            else None
        )
        body = text.splash_win(race.names[winner], race.names[loser], seconds)
        await self.end_race(ctx, race, winner, body)

    async def end_race(
        self, ctx: commands.Context[commands.Bot], race: Race, winner: int, body: str
    ) -> None:
        await self.say(ctx, body)
        if ctx.guild is None:
            return
        news = text.splash_news(race.names[winner], race.names[race.other(winner)])
        self.store.add_news(ctx.guild.id, int(time.time()), news)

    @commands.command(help="Roll dice: `?roll 2d6`. With no dice, Capy rolls 1d6.")
    async def roll(self, ctx: commands.Context[commands.Bot], dice: str = "") -> None:
        parsed = parse_dice(dice)
        if parsed is None:
            await self.say(ctx, text.ROLL_USAGE)
            return
        count, sides = parsed
        rolls = [self.rng.randint(1, sides) for _ in range(count)]
        name = f"{count}d{sides}"
        body = text.roll_text(name_of(ctx.author), name, rolls, sides)
        await self.say(ctx, body, (menus.roll_again(name),))

    @commands.command(help="Flip a coin.")
    async def flip(self, ctx: commands.Context[commands.Bot]) -> None:
        edge = self.rng.random() < EDGE_ODDS
        side = self.rng.choice(text.FLIP_SIDES)
        body = text.FLIP_EDGE if edge else text.flip_text(name_of(ctx.author), side)
        await self.say(ctx, body, (menus.FLIP,))

    @commands.command(
        help="Let Capy choose one option: `?choose pizza, soup, nap`. "
        "Separate options with commas, `|`, or `or`."
    )
    async def choose(
        self, ctx: commands.Context[commands.Bot], *, options: str = ""
    ) -> None:
        found = parse_choices(options)
        if len(found) < len(SIDES):
            await self.say(ctx, text.CHOOSE_USAGE)
            return
        pick = self.rng.choice(found)
        await self.say(ctx, text.choose_text(pick, self.rng.choice(text.CHOOSE_LINES)))
