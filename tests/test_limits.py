import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest
from discord.ext import commands

from friendbot.app import FriendBot
from friendbot.capy import Capy
from friendbot.ipo import news_channel
from friendbot.limits import ALL_BOTS, CAPYSLOP_ONLY, TEXACKERS, can_post
from friendbot.storage import Store

if TYPE_CHECKING:
    import random

    import discord

    from friendbot.ask import Ask

OTHER = 5


def channel(guild: int | None, number: int) -> SimpleNamespace:
    return SimpleNamespace(
        id=number, guild=None if guild is None else SimpleNamespace(id=guild)
    )


def test_texackers_allows_only_two_channels_and_other_servers_stay_open() -> None:
    assert can_post(channel(TEXACKERS, CAPYSLOP_ONLY))
    assert can_post(channel(TEXACKERS, ALL_BOTS))
    assert not can_post(channel(TEXACKERS, OTHER))
    assert can_post(channel(OTHER, OTHER))
    assert can_post(channel(None, OTHER))


def test_bot_hides_blocked_channels_and_skips_their_commands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bot = FriendBot(Store(":memory:"))
    found = {n: channel(TEXACKERS, n) for n in (CAPYSLOP_ONLY, OTHER)}

    def get_channel(_: commands.Bot, number: int) -> SimpleNamespace:
        return found[number]

    ran: list[int] = []

    async def process(_: commands.Bot, message: SimpleNamespace) -> None:
        ran.append(message.channel.id)

    monkeypatch.setattr(commands.Bot, "get_channel", get_channel)
    monkeypatch.setattr(commands.Bot, "process_commands", process)
    assert bot.get_channel(CAPYSLOP_ONLY) is found[CAPYSLOP_ONLY]
    assert bot.get_channel(OTHER) is None
    for number in (CAPYSLOP_ONLY, OTHER):
        message = SimpleNamespace(channel=found[number])
        asyncio.run(bot.process_commands(cast("discord.Message", message)))
    assert ran == [CAPYSLOP_ONLY]


def test_news_skips_blocked_system_channel() -> None:
    store = Store(":memory:")

    def get_channel(_: int) -> None:
        return None

    def guild(system: SimpleNamespace) -> "discord.Guild":
        return cast(
            "discord.Guild",
            SimpleNamespace(
                id=TEXACKERS, get_channel=get_channel, system_channel=system
            ),
        )

    blocked = channel(TEXACKERS, OTHER)
    open_channel = channel(TEXACKERS, ALL_BOTS)
    assert news_channel(store, guild(blocked)) is None
    assert news_channel(store, guild(open_channel)) is open_channel


def test_capy_stays_silent_in_blocked_channel() -> None:
    class Rng:
        def random(self) -> float:
            raise AssertionError

    ask = SimpleNamespace(lock=asyncio.Lock())
    cog = Capy(
        cast("commands.Bot", SimpleNamespace()),
        Store(":memory:"),
        cast("random.Random", Rng()),
        cast("Ask", ask),
    )
    message = SimpleNamespace(
        guild=SimpleNamespace(id=TEXACKERS),
        author=SimpleNamespace(bot=False, display_name="a"),
        content="hello",
        channel=channel(TEXACKERS, OTHER),
    )
    asyncio.run(cog.on_message(cast("discord.Message", message)))
