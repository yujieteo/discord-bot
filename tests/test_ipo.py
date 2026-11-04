import asyncio
import random
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from friendbot import messages
from friendbot.ipo import IPO_SHARES, Ipos, auction, close_ipo, parse_price, place_bid
from friendbot.market import START_PRICE, Market
from friendbot.storage import Bid, Ipo, Store
from friendbot.wallet import START_CSD, wallet, worth
from tests.test_kalshi import Channel
from tests.test_market import CAPY, DUCK, Ctx

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    import discord
    from discord.ext import commands


def test_auction_fills_the_highest_bids_at_the_lowest_winning_price() -> None:
    bids = [Bid(1, 7, 5, 60), Bid(2, 8, 9, 30), Bid(3, 9, 7, 30), Bid(4, 7, 2, 50)]
    assert auction(bids, 100) == (5, {2: 30, 3: 30, 1: 40})
    assert auction([Bid(1, 7, 3, 10)], 100) == (3, {1: 10})
    assert auction([], 100) == (None, {})


def test_close_pays_uniform_price_refunds_rest_and_survives_restart(
    tmp_path: Path,
) -> None:
    store = Store(tmp_path / "bot.db")
    ipo = Ipo(1, 10, 3600)
    store.ipo_open(ipo)
    store.market_add_stocks(1, [10], START_PRICE)
    store.market_tick(1, 1, {10: 300.0})
    assert place_bid(store, ipo, 7, price=6, count=80, at=0) == START_CSD - 480
    assert place_bid(store, ipo, 8, price=5, count=50, at=0) == START_CSD - 250
    assert place_bid(store, ipo, 9, price=2, count=10, at=0) == START_CSD - 20
    assert worth(store, 1, 7, 0).total == START_CSD
    store.db.close()
    store = Store(tmp_path / "bot.db")
    done = close_ipo(store, store.ipos()[0], at=0)
    assert (done.price, done.sold, done.winners) == (5, 100, 2)
    assert store.market_shares(1, 7) == {10: 80}
    assert store.market_shares(1, 8) == {10: 20}
    assert wallet(store, 1, 7, 0).cash == START_CSD - 400
    assert wallet(store, 1, 8, 0).cash == START_CSD - 100
    assert wallet(store, 1, 9, 0).cash == START_CSD
    assert store.market_stocks(1)[10].price == 5
    assert store.market_history(1, 10, 10) == []
    assert store.ipos() == []


def test_no_bids_start_at_100_and_cash_limit() -> None:
    store = Store(":memory:")
    ipo = Ipo(1, 10, 3600)
    store.ipo_open(ipo)
    assert place_bid(store, ipo, 7, price=50, count=30, at=0) == messages.bid_no_cash(
        1500, START_CSD
    )
    done = close_ipo(store, ipo, at=0)
    assert (done.price, done.sold) == (START_PRICE, 0)
    assert store.market_stocks(1)[10].price == START_PRICE
    assert parse_price("1") == 1
    assert parse_price("0.5") is None
    assert parse_price("nan") is None
    assert parse_price("x") is None


def test_new_emoji_opens_ipo_then_bid_trade_block_and_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    channel = Channel(monkeypatch)
    ctx = Ctx(7)

    def get_channel(_: int) -> None:
        return None

    def get_emoji(_: int) -> str:
        return ":duck:"

    guild = SimpleNamespace(
        id=1,
        emojis=ctx.guild.emojis,
        system_channel=channel,
        get_channel=get_channel,
        get_emoji=get_emoji,
    )
    ctx.guild = cast("discord.Guild", guild)

    def get_guild(_: int) -> SimpleNamespace:
        return guild

    bot = cast("commands.Bot", SimpleNamespace(get_guild=get_guild))
    store = Store(":memory:")
    cog = Ipos(bot, store)
    old, new = ctx.guild.emojis
    asyncio.run(
        cog.on_guild_emojis_update(
            cast("discord.Guild", guild),
            [old],
            [old, new],
        )
    )
    assert [i.emoji for i in store.ipos()] == [DUCK]
    assert "IPO is open for 60 minutes, with 100 shares" in channel.sent[0]

    def run(*args: str) -> None:
        command = cast("commands.Command[Any, ..., Any]", cog.bid)
        callback = cast("Callable[..., Coroutine[Any, Any, None]]", command.callback)
        asyncio.run(callback(cog, ctx, *args))

    run(":duck:", "0", "5")
    run(":duck:", "10", str(IPO_SHARES + 1))
    assert ctx.replies == [messages.BID_USAGE] * 2
    run(":capy:", "10", "5")
    assert ctx.replies[-1] == messages.IPO_NONE
    run(":duck:", "10", "5")
    assert "you bid 10.00 CSD each for 5 shares" in ctx.replies[-1]
    assert store.market_channel(1) == 55
    market = Market(bot, store, random.Random(1))
    buy = cast("commands.Command[Any, ..., Any]", market.buy)
    trade = cast("Callable[..., Coroutine[Any, Any, None]]", buy.callback)
    asyncio.run(trade(market, ctx, ":duck:", "1"))
    assert ctx.replies[-1] == messages.MARKET_IPO
    store.ipo_open(Ipo(1, CAPY, 0))
    asyncio.run(cog.ipo_loop.coro(cog))
    assert [i.emoji for i in store.ipos()] == [DUCK]
    assert "ended with no bids" in channel.sent[-1]
