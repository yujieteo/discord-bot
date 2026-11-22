import asyncio
import random
import unittest
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast, override
from unittest.mock import patch

import discord
from discord.ext import commands

from friendbot import tabletop, ui
from friendbot import tabletop_text as text

if TYPE_CHECKING:
    from friendbot.storage import Store

type Ctx = commands.Context[commands.Bot]
type Listener = Callable[[discord.Message], Awaitable[None]]


@dataclass
class Author:
    bot: bool
    display_name: str


@dataclass
class Place:
    id: int


@dataclass
class FakeMessage:
    channel: Place
    guild: int
    author: Author
    content: str


async def nothing() -> None:
    await asyncio.sleep(0)


@dataclass
class GameBot:
    listeners: list[Listener] = field(default_factory=list["Listener"])
    listening: asyncio.Event = field(default_factory=asyncio.Event)

    def add_listener(self, callback: Listener, event: str) -> None:
        assert event == "on_message"
        self.listeners.append(callback)
        self.listening.set()

    def remove_listener(self, callback: Listener, event: str) -> None:
        assert event == "on_message"
        self.listeners.remove(callback)

    async def message(
        self,
        content: str,
        name: str = "Friend",
        *,
        channel: int = 1,
        guild: int = 1,
        bot: bool = False,
    ) -> None:
        fake = FakeMessage(Place(channel), guild, Author(bot, name), content)
        for listener in tuple(self.listeners):
            await listener(cast("discord.Message", cast("object", fake)))


@dataclass
class FakeCard:
    on_edit: Callable[[], Awaitable[None]] = nothing
    views: list[object] = field(default_factory=list[object])

    async def edit(self, *, view: object, **_kwargs: object) -> None:
        self.views.append(view)
        await self.on_edit()


@dataclass
class FakeContext:
    card: FakeCard
    bot: GameBot = field(default_factory=GameBot)
    channel: Place = field(default_factory=lambda: Place(1))
    guild: int = 1

    async def send(self, **_kwargs: object) -> FakeCard:
        await asyncio.sleep(0)
        return self.card


class Game(tabletop.Tabletop):
    def __init__(self) -> None:
        super().__init__(cast("Store", cast("object", None)), random.Random(0))
        self.said: list[tuple[str, tuple[ui.Action, ...]]] = []

    @override
    def word_card(self, word: tabletop.Word) -> ui.Card:
        return cast("ui.Card", cast("object", word.shown))

    @override
    async def say(
        self, ctx: Ctx, body: str, actions: tuple[ui.Action, ...] = ()
    ) -> None:
        self.said.append((body, actions))
        await asyncio.sleep(0)


class NibbleTests(unittest.IsolatedAsyncioTestCase):
    @override
    def setUp(self) -> None:
        _ = self.enterContext(
            patch.object(tabletop.messages, "SCRAMBLE_WORDS", ("pear",))
        )
        _ = self.enterContext(patch.object(text, "NIBBLE_WORDS", ()))

    async def test_guesses_are_queued_in_order_during_card_edit(self) -> None:
        editing = asyncio.Event()
        resume = asyncio.Event()

        async def edit() -> None:
            editing.set()
            _ = await resume.wait()

        fake = FakeContext(FakeCard(edit))
        bot, game = fake.bot, Game()
        with patch.object(tabletop, "NIBBLE_SECONDS", 0.1):
            running = asyncio.create_task(
                game.run_word(cast("Ctx", cast("object", fake)))
            )
            _ = await asyncio.wait_for(bot.listening.wait(), 1)
            await bot.message("p")
            _ = await asyncio.wait_for(editing.wait(), 1)
            await bot.message("pear", "Outside channel", channel=2)
            await bot.message("pear", "Outside guild", guild=2)
            await bot.message("pear", "Bot", bot=True)
            await bot.message("xyz")
            await bot.message("e")
            await bot.message("pear", "Winner")
            resume.set()
            await asyncio.wait_for(running, 1)

        assert fake.card.views == ["p _ _ _", "p e _ _", "p e a r"]
        win = text.nibble_win("Winner", "pear", tabletop.SLICES)
        assert game.said == [(win, (tabletop.menus.NIBBLE,))]
        assert bot.listeners == []

    async def test_listener_is_removed_on_timeout(self) -> None:
        fake = FakeContext(FakeCard())
        game = Game()
        with patch.object(tabletop, "NIBBLE_SECONDS", 0.01):
            await asyncio.wait_for(game.run_word(cast("Ctx", cast("object", fake))), 1)
        assert fake.bot.listeners == []
        assert fake.card.views == []
        loss = text.nibble_loss("pear", slow=True)
        assert game.said == [(loss, (tabletop.menus.NIBBLE,))]

    async def test_listener_is_removed_on_task_cancellation(self) -> None:
        fake = FakeContext(FakeCard())
        game = Game()
        running = asyncio.create_task(game.run_word(cast("Ctx", cast("object", fake))))
        _ = await asyncio.wait_for(fake.bot.listening.wait(), 1)
        _ = running.cancel()
        _ = await asyncio.gather(running, return_exceptions=True)
        assert running.cancelled()
        assert fake.bot.listeners == []
        assert game.said == []
