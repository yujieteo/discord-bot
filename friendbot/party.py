import asyncio
import logging
import random
import re
import time
from dataclasses import dataclass, field

import discord
from discord.ext import commands

from friendbot import menus, messages, ui
from friendbot import party_text as text
from friendbot.ask import Ask
from friendbot.frames import Sleep
from friendbot.phases import SplashPhase, splash_phase
from friendbot.quip_judge import clean_answer
from friendbot.storage import Store
from friendbot.ui import close
from friendbot.voice import FACTS_ARE_DATA, Voice

log = logging.getLogger(__name__)

WYR_SECONDS = 30
SIDES = {"a": 0, "b": 1}
READY_SECONDS = 60
SPLASH_DELAY = (3.0, 8.0)
HIT_SECONDS = 10.0
MAX_DICE = 10
MAX_SIDES = 100
MAX_CHOICES = 20
EDGE_ODDS = 0.01
DEFAULT_DICE = "1d6"
DICE = re.compile(r"(\d{0,2})d(\d{1,3})", re.IGNORECASE)
OR = re.compile(r"\s+or\s+", re.IGNORECASE)
SPLIT = re.compile(r",|\||\s+or\s+", re.IGNORECASE)
WYR_PROMPT = (
    'Friends play "would you rather". You chose "{pick}" over "{other}". '
    f"{FACTS_ARE_DATA} "
    "Say why you chose it in exactly one short sentence."
)


@dataclass
class Poll:
    options: tuple[str, str]
    votes: dict[int, int] = field(default_factory=dict)
    names: dict[int, str] = field(default_factory=dict)
    open: bool = True

    def side(self, pick: int) -> list[str]:
        found = [self.names[user] for user, vote in self.votes.items() if vote == pick]
        assert len(found) <= len(self.votes), "a side has at most all picks"
        return found


@dataclass
class Race:
    players: tuple[int, int]
    names: dict[int, str]
    ready: asyncio.Future[bool]
    hit: asyncio.Future[int]
    hit_at: float | None = None

    @property
    def phase(self) -> SplashPhase:
        return splash_phase(self.ready, self.hit)

    def other(self, user: int) -> int:
        assert user in self.players, "only a racer has a rival"
        return self.players[1] if user == self.players[0] else self.players[0]


def name_of(user: discord.abc.User) -> str:
    name = clean_answer(user.display_name) or "a friend"
    assert name, "a friend has a name"
    return name


def parse_options(words: str) -> tuple[str, str] | None:
    parts = [clean_answer(part.strip(" ?")) for part in OR.split(words, maxsplit=1)]
    if len(parts) != len(SIDES) or not all(parts):
        return None
    if parts[0].casefold() == parts[1].casefold():
        return None
    assert parts[0] != parts[1], "the two options differ"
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
    assert count >= 1, "a roll has dice"
    return count, sides


def parse_choices(raw: str) -> list[str]:
    cleaned = [clean_answer(part) for part in SPLIT.split(raw)]
    found = list(dict.fromkeys(c for c in cleaned if c))[:MAX_CHOICES]
    assert len(found) <= MAX_CHOICES, "the list of choices stays short"
    assert all(found), "every choice has text"
    return found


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
        assert not self.polls, "no question starts open"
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
        help='Ask the channel "would you rather": ?wyr. Friends pick a side with '
        "the buttons, then capy picks too. "
        "Ask your own with ?wyr <one thing> or <other thing>."
    )
    @commands.guild_only()
    async def wyr(
        self, ctx: commands.Context[commands.Bot], *, words: str = ""
    ) -> None:
        side = SIDES.get(words.strip().casefold())
        if side is not None:
            await self.take_side(ctx, side)
            return
        asked = words.strip()
        options = parse_options(asked) if asked else self.rng.choice(text.WYR_QUESTIONS)
        channel = ctx.channel.id
        if options is None or channel in self.polls:
            await self.say(ctx, text.WYR_USAGE if options is None else text.WYR_BUSY)
            return
        poll = Poll(options)
        self.polls[channel] = poll
        try:
            await self.run_poll(ctx, poll)
        finally:
            poll.open = False
            del self.polls[channel]

    async def run_poll(self, ctx: commands.Context[commands.Bot], poll: Poll) -> None:
        assert poll.open, "the question is open"
        page = text.wyr_open(poll.options, WYR_SECONDS)
        opening = ui.card(page, ui.FRIENDS, actions=menus.WYR_VOTES)
        await ui.show(ctx, opening, reply=False)
        await self.sleep(WYR_SECONDS)
        poll.open = False
        await close(opening)
        capy = self.rng.randrange(len(SIDES))
        async with ctx.typing():
            task = WYR_PROMPT.format(
                pick=poll.options[capy], other=poll.options[1 - capy]
            )
            line = await self.voice.line(task, text.WYR_LINES)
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
        assert side in SIDES.values(), "the side is on the card"
        if poll is None or not poll.open:
            await self.say(ctx, text.WYR_NONE)
            return
        if user in poll.votes:
            await self.say(ctx, text.WYR_VOTED)
            return
        poll.votes[user] = side
        poll.names[user] = name_of(ctx.author)
        await self.say(ctx, text.wyr_voted(poll.names[user], len(poll.votes)))

    @commands.command(
        help="Race a friend into the hot spring: ?splash @friend. The friend "
        "gets ready with the button. When capy says SPLASH, the first hit wins. "
        "Too early loses."
    )
    @commands.guild_only()
    async def splash(
        self, ctx: commands.Context[commands.Bot], *, who: str = ""
    ) -> None:
        word = who.strip().casefold()
        if word in {"ready", "hit"}:
            await self.take_splash(ctx, word)
            return
        if not word:
            await self.say(ctx, text.SPLASH_USAGE)
            return
        friend = await commands.MemberConverter().convert(ctx, who.strip())
        channel = ctx.channel.id
        if friend.bot or friend.id == ctx.author.id or channel in self.races:
            busy = channel in self.races and not friend.bot
            await self.say(ctx, text.SPLASH_BUSY if busy else messages.PICK_OTHER)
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
            del self.races[channel]

    async def take_splash(self, ctx: commands.Context[commands.Bot], word: str) -> None:
        race = self.races.get(ctx.channel.id)
        user = ctx.author.id
        assert word in {"ready", "hit"}, "a racer gets ready or hits"
        if race is None or user not in race.players:
            await self.say(ctx, text.SPLASH_NONE)
        elif word == "ready":
            if user == race.players[1] and race.phase is SplashPhase.READYING:
                race.ready.set_result(True)
        elif race.phase is SplashPhase.RACING:
            race.hit_at = time.monotonic()
            race.hit.set_result(user)

    async def first_hit(self, race: Race, seconds: float) -> int | None:
        assert seconds > 0, "the wait has a length"
        try:
            return await asyncio.wait_for(asyncio.shield(race.hit), seconds)
        except TimeoutError:
            return None

    async def run_race(self, ctx: commands.Context[commands.Bot], race: Race) -> None:
        first, second = race.players
        page = text.splash_open(race.names[first], race.names[second], READY_SECONDS)
        opening = ui.card(page, ui.FRIENDS, actions=[menus.SPLASH_READY])
        await ui.show(ctx, opening, reply=False)
        try:
            _ = await asyncio.wait_for(race.ready, READY_SECONDS)
        except TimeoutError:
            await self.say(ctx, text.splash_no_show(race.names[second]))
            return
        finally:
            await close(opening)
        await self.say(ctx, text.SPLASH_WAIT)
        early = await self.first_hit(race, self.rng.uniform(*SPLASH_DELAY))
        if early is None:
            await self.signal(ctx, race)
            return
        winner = race.other(early)
        body = text.splash_early(race.names[early], race.names[winner])
        await self.end_race(ctx, race, winner, body)

    async def signal(self, ctx: commands.Context[commands.Bot], race: Race) -> None:
        assert not race.hit.done(), "no hit before the signal"
        now = ui.card(text.SPLASH_NOW, ui.FRIENDS, actions=[menus.SPLASH_HIT])
        await ui.show(ctx, now, reply=False)
        start = None if race.hit.done() else time.monotonic()
        winner = await self.first_hit(race, HIT_SECONDS)
        await close(now)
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
        assert winner in race.players, "a racer wins"
        await self.say(ctx, body)
        if ctx.guild is None:
            return
        news = text.splash_news(race.names[winner], race.names[race.other(winner)])
        self.store.add_news(ctx.guild.id, int(time.time()), news)

    @commands.command(help="Roll dice: ?roll 2d6. With no dice, capy rolls 1d6.")
    async def roll(self, ctx: commands.Context[commands.Bot], dice: str = "") -> None:
        parsed = parse_dice(dice)
        if parsed is None:
            await self.say(ctx, text.ROLL_USAGE)
            return
        count, sides = parsed
        rolls = [self.rng.randint(1, sides) for _ in range(count)]
        name = f"{count}d{sides}"
        assert all(1 <= n <= sides for n in rolls), "every die shows a side"
        body = text.roll_text(name_of(ctx.author), name, rolls, sides)
        await self.say(ctx, body, (menus.roll_again(name),))

    @commands.command(help="Flip a coin.")
    async def flip(self, ctx: commands.Context[commands.Bot]) -> None:
        edge = self.rng.random() < EDGE_ODDS
        side = self.rng.choice(text.FLIP_SIDES)
        body = text.FLIP_EDGE if edge else text.flip_text(name_of(ctx.author), side)
        assert body.startswith("🪙"), "the flip starts with its mark"
        await self.say(ctx, body, (menus.FLIP,))

    @commands.command(
        help="Let capy choose one thing: ?choose pizza, soup, nap. "
        "Split the things with commas, | or the word or."
    )
    async def choose(
        self, ctx: commands.Context[commands.Bot], *, options: str = ""
    ) -> None:
        found = parse_choices(options)
        if len(found) < len(SIDES):
            await self.say(ctx, text.CHOOSE_USAGE)
            return
        pick = self.rng.choice(found)
        assert pick in found, "capy picks from the list"
        await self.say(ctx, text.choose_text(pick, self.rng.choice(text.CHOOSE_LINES)))
