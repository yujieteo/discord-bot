import asyncio
import random
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from friendbot import messages
from friendbot.market import INDEX_ID, START_PRICE, Market
from friendbot.shorts import (
    Cover,
    Shorts,
    cover_short,
    margin_calls,
    open_short,
)
from friendbot.storage import Ipo, Short, Stock, Store
from friendbot.wallet import START_CSD, wallet, worth
from tests.test_kalshi import Channel
from tests.test_market import CAPY, Ctx, fake_guild

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    from discord.ext import commands


def test_short_locks_150_percent_and_cover_returns_the_rest(tmp_path: Path) -> None:
    store = Store(tmp_path / "bot.db")
    store.market_add_stocks(1, [10], START_PRICE)
    made = open_short(store, 1, 7, 55, Stock(10, 100.0, 0), count=4, at=0)
    assert made == Short(7, 10, 4, 600.0, 400.0, 55)
    assert wallet(store, 1, 7, 0).cash == START_CSD - 600
    assert worth(store, 1, 7, 0).total == START_CSD
    store.market_tick(1, 1, {10: 50.0})
    assert worth(store, 1, 7, 0).shorts == 800
    done = cover_short(store, 1, 7, Stock(10, 50.0, 0), count=1, at=0)
    assert done == Cover(Short(7, 10, 3, 450.0, 300.0, 55), 200.0, START_CSD - 400)
    store.db.close()
    again = Store(tmp_path / "bot.db")
    assert again.market_shorts(1, 7) == [Short(7, 10, 3, 450.0, 300.0, 55)]
    assert isinstance(
        cover_short(again, 1, 7, Stock(10, 50.0, 0), count=3, at=0), Cover
    )
    assert again.market_shorts(1, 7) == []
    assert wallet(again, 1, 7, 0).cash == START_CSD + 200


def test_short_limits_change_nothing() -> None:
    store = Store(":memory:")
    stock = Stock(10, 400.0, 0)
    assert open_short(store, 1, 7, 55, stock, count=2, at=0) == messages.short_no_cash(
        1200, START_CSD
    )
    assert cover_short(store, 1, 7, stock, count=1, at=0) == messages.short_too_many(0)
    open_short(store, 1, 7, 55, stock, count=1, at=0)
    assert cover_short(store, 1, 7, stock, count=2, at=0) == messages.short_too_many(1)
    assert store.market_shorts(1) == [Short(7, 10, 1, 600.0, 400.0, 55)]


def test_margin_call_closes_below_110_percent() -> None:
    store = Store(":memory:")
    store.market_add_stocks(1, [10, 11], START_PRICE)
    open_short(store, 1, 7, 55, Stock(10, 100.0, 0), count=2, at=0)
    open_short(store, 1, 8, 56, Stock(11, 100.0, 0), count=2, at=0)
    store.market_tick(1, 1, {10: 119.0, 11: 120.0})
    calls = margin_calls(store, 1, at=0)
    assert [(c.short.user, c.price, c.payout) for c in calls] == [(8, 120.0, 260.0)]
    assert [s.user for s in store.market_shorts(1)] == [7]
    assert wallet(store, 1, 8, 0).cash == START_CSD - 300 + 260
    store.market_tick(1, 2, {10: 400.0})
    assert margin_calls(store, 1, at=0)[0].payout == -300
    assert wallet(store, 1, 7, 0).cash == START_CSD - 300 - 300
    assert store.market_shorts(1) == []


def test_commands_and_the_margin_call_post(monkeypatch: pytest.MonkeyPatch) -> None:
    channel = Channel(monkeypatch)

    def get_channel(_: int) -> Channel:
        return channel

    bot = cast("commands.Bot", SimpleNamespace(get_channel=get_channel))
    store = Store(":memory:")
    cog = Shorts(bot, store)
    ctx = Ctx(7)

    def run(name: str, *args: str) -> None:
        command = cast("commands.Command[Any, ..., Any]", getattr(cog, name))
        callback = cast("Callable[..., Coroutine[Any, Any, None]]", command.callback)
        asyncio.run(callback(cog, ctx, *args))

    run("short", ":capy:", "0")
    run("cover", "<:nope:1000000000000099>", "1")
    assert ctx.replies == [messages.SHORT_USAGE] * 2
    run("short", ":capy:", "2")
    assert "shorted 2 shares" in ctx.replies[-1]
    assert store.market_channel(1) == 55
    run("short", "index", "1")
    assert {s.emoji for s in store.market_shorts(1)} == {CAPY, INDEX_ID}
    run("cover", "index", "1")
    assert "bought back 1 shares" in ctx.replies[-1]
    store.ipo_open(Ipo(1, CAPY, 10**12))
    run("short", ":capy:", "1")
    assert ctx.replies[-1] == messages.MARKET_IPO
    store.market_tick(1, 1, {CAPY: 1000.0})
    asyncio.run(cog.on_market_tick(fake_guild()))
    assert channel.sent[0].startswith("📉 margin call.")
    assert store.market_shorts(1) == []


def test_portfolio_shows_shorts() -> None:
    store = Store(":memory:")
    market = Market(cast("commands.Bot", None), store, random.Random(1))
    store.market_add_stocks(1, [CAPY], START_PRICE)
    open_short(store, 1, 7, 55, Stock(CAPY, 100.0, 0), count=2)
    ctx = Ctx(7)
    command = cast("commands.Command[Any, ..., Any]", market.portfolio)
    callback = cast("Callable[..., Coroutine[Any, Any, None]]", command.callback)
    asyncio.run(callback(market, ctx, None))
    assert "- short " in ctx.replies[-1]
    assert " 2 shares at 100.00" in ctx.replies[-1]
    assert "Shorts:** 300.00 CSD" in ctx.replies[-1]
