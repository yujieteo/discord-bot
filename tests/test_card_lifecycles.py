import asyncio
import contextlib
import random
import unittest
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast, override
from unittest.mock import patch

from discord.ext import commands

from friendbot import court, tabletop, ui

if TYPE_CHECKING:
    import discord

    from friendbot.ask import Ask
    from friendbot.storage import Store

type Ctx = commands.Context[commands.Bot]


@dataclass
class Person:
    id: int
    display_name: str = "Friend"


@dataclass
class Place:
    id: int


@dataclass
class FakeContext:
    author: Person
    channel: Place = field(default_factory=lambda: Place(1))
    sent: list[object] = field(default_factory=list[object])

    def typing(self) -> contextlib.nullcontext[None]:
        return contextlib.nullcontext()

    async def send(self, **kwargs: object) -> None:
        self.sent.append(kwargs.get("view"))
        await asyncio.sleep(0)


@dataclass
class Screen:
    shown: list[ui.Card] = field(default_factory=list[ui.Card])
    closed: list[ui.Card] = field(default_factory=list[ui.Card])
    posted: asyncio.Event = field(default_factory=asyncio.Event)

    async def show(self, _ctx: object, view: ui.Card, **_kwargs: object) -> None:
        self.shown.append(view)
        self.posted.set()
        await asyncio.sleep(0)

    async def close(self, view: ui.Card) -> None:
        self.closed.append(view)
        if view in self.shown:
            await asyncio.sleep(0)

    def live(self) -> list[ui.Card]:
        return [view for view in self.shown if view not in self.closed]


def as_ctx(fake: FakeContext) -> Ctx:
    return cast("Ctx", cast("object", fake))


class Judge(court.Court):
    def __init__(self) -> None:
        super().__init__(
            cast("Store", cast("object", None)),
            random.Random(0),
            cast("Ask", cast("object", None)),
            self.no_wait,
        )

    async def no_wait(self, _seconds: float) -> None:
        await asyncio.sleep(0)

    @override
    async def judge(
        self, claim: str, defence: str, votes: tuple[int, int] = (0, 0)
    ) -> court.Judgement | None:
        await asyncio.sleep(0)
        return None


def new_case() -> court.Case:
    loop = asyncio.get_running_loop()
    channel = cast("discord.abc.Messageable", cast("object", Place(1)))
    return court.Case(channel, loop.create_future(), 7)


class CourtCardTests(unittest.IsolatedAsyncioTestCase):
    def __init__(self, method: str = "runTest") -> None:
        super().__init__(method)
        self.screen = Screen()

    @override
    def setUp(self) -> None:
        self.screen = Screen()
        _ = self.enterContext(patch.object(ui, "show", self.screen.show))
        _ = self.enterContext(patch.object(court, "close", self.screen.close))

    async def hear(self, case: court.Case, defence: str = "") -> FakeContext:
        fake = FakeContext(Person(7, "Ada"))
        defendant = cast("discord.Member", cast("object", Person(8, "Ben")))
        task = asyncio.create_task(
            Judge().resolve_case(as_ctx(fake), defendant, "ate the cake", case)
        )
        _ = await asyncio.wait_for(self.screen.posted.wait(), 1)
        if defence:
            case.defence.set_result(defence)
        await asyncio.wait_for(task, 1)
        return fake

    async def test_defence_buttons_last_as_long_as_the_defence_window(self) -> None:
        case = new_case()
        _ = await self.hear(case, "I was asleep.")
        opening, jury = self.screen.shown
        assert opening.timeout == court.DEFENCE_SECONDS
        assert self.screen.live() == []
        assert jury in self.screen.closed
        assert case.phase is court.CasePhase.CLOSED

    async def test_unanswered_case_closes_its_buttons(self) -> None:
        case = new_case()
        with patch.object(court, "DEFENCE_SECONDS", 0.01):
            fake = await self.hear(case)
        assert len(self.screen.shown) == 1
        assert self.screen.live() == []
        assert case.phase is court.CasePhase.CLOSED
        assert len(fake.sent) == 1


class FourCardTests(unittest.IsolatedAsyncioTestCase):
    def __init__(self, method: str = "runTest") -> None:
        super().__init__(method)
        self.screen = Screen()

    @override
    def setUp(self) -> None:
        self.screen = Screen()
        _ = self.enterContext(patch.object(ui, "show", self.screen.show))
        _ = self.enterContext(patch.object(tabletop, "close", self.screen.close))

    def new_game(self) -> tuple[tabletop.Tabletop, tabletop.Board]:
        game = tabletop.Tabletop(cast("Store", cast("object", None)), random.Random(0))
        board = tabletop.Board((1, 2), ("Ada", "Ben"))
        game.boards[1] = board
        return game, board

    async def test_board_buttons_last_as_long_as_the_board_is_kept(self) -> None:
        game, board = self.new_game()
        await game.move(as_ctx(FakeContext(Person(1))), 0)
        assert board.view is not None
        assert board.view.timeout == tabletop.IDLE_SECONDS

    async def test_quick_moves_leave_one_board_with_buttons(self) -> None:
        game, board = self.new_game()
        await game.show_board(as_ctx(FakeContext(Person(1))), board, "Ada starts.")
        first = game.move(as_ctx(FakeContext(Person(1))), 0)
        second = game.move(as_ctx(FakeContext(Person(2))), 1)
        _ = await asyncio.gather(first, second)
        assert board.cells[0] == [0]
        assert board.cells[1] == [1]
        assert self.screen.live() == [board.view]
        assert len(self.screen.shown) == 2
        assert self.screen.shown[-1] is board.view
