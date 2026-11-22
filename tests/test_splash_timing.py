import asyncio
import random
import unittest
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast, override
from unittest.mock import patch

from discord.ext import commands

from friendbot import party, ui

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from friendbot.ask import Ask
    from friendbot.storage import Store

type Ctx = commands.Context[commands.Bot]


@dataclass
class Member:
    id: int


@dataclass
class Channel:
    id: int


@dataclass
class FakeContext:
    channel: Channel
    author: Member


@dataclass
class Clock:
    now: float

    def monotonic(self) -> float:
        return self.now


async def nothing() -> None:
    await asyncio.sleep(0)


async def quiet_show(*_args: object, **_kwargs: object) -> None:
    await asyncio.sleep(0)


async def quiet_close(_view: ui.Card) -> None:
    await asyncio.sleep(0)


class Game(party.Party):
    def __init__(self) -> None:
        super().__init__(
            cast("Store", cast("object", None)),
            random.Random(0),
            cast("Ask", cast("object", None)),
        )
        self.said: list[str] = []
        self.ended: list[tuple[int, str]] = []
        self.signals = 0
        self.waiting = asyncio.Event()
        self.on_say: Callable[[], Awaitable[None]] = nothing
        self.on_wake: Callable[[], None] = lambda: None

    @override
    async def say(
        self, ctx: Ctx, body: str, actions: tuple[ui.Action, ...] = ()
    ) -> None:
        self.said.append(body)
        await self.on_say()

    @override
    async def end_race(
        self, ctx: Ctx, race: party.Race, winner: int, body: str
    ) -> None:
        self.ended.append((winner, body))

    @override
    async def first_hit(self, race: party.Race, seconds: float) -> int | None:
        self.waiting.set()
        winner = await super().first_hit(race, seconds)
        self.on_wake()
        return winner

    @override
    async def signal(self, ctx: Ctx, race: party.Race) -> None:
        self.signals += 1
        await super().signal(ctx, race)


@dataclass
class Room:
    game: Game
    fake: FakeContext
    race: party.Race

    @property
    def ctx(self) -> Ctx:
        return cast("Ctx", cast("object", self.fake))


def new_room() -> Room:
    loop = asyncio.get_running_loop()
    names = {1: "Ada", 2: "Ben"}
    race = party.Race((1, 2), names, loop.create_future(), loop.create_future())
    race.ready.set_result(True)
    made = Room(Game(), FakeContext(Channel(5), Member(1)), race)
    made.game.races[made.fake.channel.id] = race
    return made


class SplashTimingTest(unittest.IsolatedAsyncioTestCase):
    @override
    def setUp(self) -> None:
        _ = self.enterContext(patch.object(ui, "show", quiet_show))
        _ = self.enterContext(patch.object(party, "close", quiet_close))

    async def test_hit_while_signal_send_pending_keeps_winner_without_time(
        self,
    ) -> None:
        room = new_room()
        signal_visible = asyncio.Event()
        send_ack = asyncio.Event()

        async def show(*_args: object, **_kwargs: object) -> None:
            signal_visible.set()
            _ = await send_ack.wait()

        with patch.object(ui, "show", show):
            task = asyncio.create_task(room.game.signal(room.ctx, room.race))
            _ = await asyncio.wait_for(signal_visible.wait(), 1)
            await room.game.take_splash(room.ctx, "hit")
            room.fake.author.id = 2
            await room.game.take_splash(room.ctx, "hit")
            send_ack.set()
            await task
        assert room.game.ended == [(1, "🏆 **Ada splashes first**. Ben is still dry.")]

    async def test_normal_hit_uses_acceptance_time_not_waiter_wake_time(
        self,
    ) -> None:
        room = new_room()
        clock = Clock(6.0)

        def wake() -> None:
            clock.now = 9.0

        room.game.on_wake = wake
        with patch.object(party, "time", clock):
            task = asyncio.create_task(room.game.signal(room.ctx, room.race))
            _ = await asyncio.wait_for(room.game.waiting.wait(), 1)
            clock.now = 6.25
            await room.game.take_splash(room.ctx, "hit")
            await task
        win = "🏆 **Ada splashes first** in 0.25 s. Ben is still dry."
        assert room.game.ended == [(1, win)]

    async def test_no_hit_still_reports_miss(self) -> None:
        room = new_room()
        with patch.object(party, "HIT_SECONDS", 0.001):
            await room.game.signal(room.ctx, room.race)
        assert room.game.ended == []
        assert room.game.said == [party.text.SPLASH_SLEEP]

    async def test_early_hit_still_loses(self) -> None:
        room = new_room()

        async def hit_on_wait_prompt() -> None:
            await room.game.take_splash(room.ctx, "hit")

        room.game.on_say = hit_on_wait_prompt
        await room.game.run_race(room.ctx, room.race)
        assert room.game.signals == 0
        lose = "💦 Ada jumps too early and slips. **Ben wins.**"
        assert room.game.ended == [(2, lose)]

    async def test_hit_after_no_show_is_ignored(self) -> None:
        room = new_room()
        loop = asyncio.get_running_loop()
        room.race.ready = loop.create_future()
        assert room.race.phase is party.SplashPhase.READYING
        with patch.object(party, "READY_SECONDS", 0.001):
            await room.game.run_race(room.ctx, room.race)
        assert room.race.phase is party.SplashPhase.NO_SHOW
        await room.game.take_splash(room.ctx, "hit")
        assert not room.race.hit.done()
        assert room.game.ended == []
