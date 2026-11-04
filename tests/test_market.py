import asyncio
import random
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

from friendbot import messages
from friendbot.market import (
    MIN_PRICE,
    START_COINS,
    START_PRICE,
    Market,
    find_emoji,
    market_frames,
    movers,
    next_price,
    parse_count,
    spark,
    tick,
    trade,
    worth,
)
from friendbot.storage import Store, Trade

if TYPE_CHECKING:
    import discord
    from discord.ext import commands


def test_price_follows_use_against_the_average() -> None:
    assert next_price(100, 0, 0, 1.0) == 100
    assert next_price(100, 20, 4, 1.0) > 100
    assert next_price(100, 0, 9, 1.0) < 100
    assert next_price(100, 4, 4, 1.1) == 110
    assert next_price(1.2, 0, 1000, 0.5) == MIN_PRICE


def test_tick_updates_once_per_hour_and_survives_restart(tmp_path: Path) -> None:
    path = tmp_path / "bot.db"
    store = Store(path)
    store.market_add_stocks(1, [10, 11], START_PRICE)
    for _ in range(30):
        store.market_use(1, 10)
    rng = random.Random(1)
    assert tick(store, 1, 5, rng)
    assert not tick(store, 1, 5, rng)
    prices = store.market_stocks(1)
    assert prices[10].price > prices[11].price
    assert prices[10].uses == 0
    store.db.close()
    again = Store(path)
    assert again.market_stocks(1)[10].price == prices[10].price
    assert [t.uses for t in again.market_history(1, 10, 24)] == [30]
    assert again.market_last_hour(1) == 5


def test_price_never_reaches_zero() -> None:
    store = Store(":memory:")
    store.market_add_stocks(1, [10], START_PRICE)
    rng = random.Random(2)
    for hour in range(300):
        for _ in range(50 if hour < 24 else 0):
            store.market_use(1, 10)
        tick(store, 1, hour, rng)
    assert store.market_stocks(1)[10].price >= MIN_PRICE


def test_buy_and_sell_move_coins_and_shares() -> None:
    store = Store(":memory:")
    store.market_add_stocks(1, [10], 250.0)
    stock = store.market_stocks(1)[10]
    done = trade(store, 1, 7, stock, 3, sell=False)
    assert done == Trade(10, 3, START_COINS - 750)
    assert store.market_shares(1, 7) == {10: 3}
    assert worth(store, 1, 7) == START_COINS
    sold = trade(store, 1, 7, stock, 2, sell=True)
    assert sold == Trade(10, 1, START_COINS - 250)
    assert store.market_coins(2, 7, START_COINS) == START_COINS


def test_trades_beyond_coins_or_shares_change_nothing() -> None:
    store = Store(":memory:")
    store.market_add_stocks(1, [10], 400.0)
    stock = store.market_stocks(1)[10]
    assert trade(store, 1, 7, stock, 3, sell=False) == messages.market_no_coins(
        1200, START_COINS
    )
    assert trade(store, 1, 7, stock, 1, sell=True) == messages.market_no_shares(0)
    assert store.market_shares(1, 7) == {}
    assert store.market_coins(1, 7, START_COINS) == START_COINS


def test_parse_count_rejects_zero_negative_and_text() -> None:
    assert parse_count("3") == 3
    assert parse_count("0") is None
    assert parse_count("-2") is None
    assert parse_count("many") is None


CAPY = 1000000000000010
DUCK = 1000000000000011


def fake_guild() -> "discord.Guild":
    emojis = [
        SimpleNamespace(id=CAPY, name="capy"),
        SimpleNamespace(id=DUCK, name="duck"),
    ]
    return cast("discord.Guild", SimpleNamespace(id=1, emojis=emojis))


def test_find_emoji_by_tag_or_name_only_in_this_server() -> None:
    guild = fake_guild()
    assert getattr(find_emoji(guild, f"<:capy:{CAPY}>"), "id", None) == CAPY
    assert getattr(find_emoji(guild, f"<a:other:{DUCK}>"), "id", None) == DUCK
    assert getattr(find_emoji(guild, ":duck:"), "id", None) == DUCK
    assert find_emoji(guild, "<:capy:1000000000000099>") is None
    assert find_emoji(guild, "😀") is None
    assert find_emoji(guild, "") is None


def test_spark_and_market_frames_draw_step_by_step() -> None:
    assert spark([1, 1, 1]) == "▄▄▄"
    assert spark([1, 2, 3]) == "▁▅█"
    store = Store(":memory:")
    store.market_add_stocks(1, [10, 11], START_PRICE)
    rng = random.Random(4)
    for hour in range(8):
        tick(store, 1, hour, rng)
    found = movers(store, 1, {10: ":capy:", 11: ":duck:"})
    assert len(found) == 2
    assert abs(found[0].change) >= abs(found[1].change)
    frames = market_frames(found, ["1. <@2>: 1,000.00 coins"])
    assert len(frames) == 4
    assert "Richest" not in frames[0]
    assert "Richest" in frames[-1]
    first = frames[0].split("`")[1]
    last = frames[-1].split("`")[1]
    assert len(first) < len(last) == len(found[0].series)


class Ctx:
    def __init__(self, author: int, *, bot: bool = False) -> None:
        self.guild = fake_guild()
        self.author = SimpleNamespace(id=author, bot=bot, display_name="Alex")
        self.replies: list[str] = []

    async def reply(self, text: str, **_: Any) -> None:  # noqa: ANN401
        self.replies.append(text)


def run_command(cog: Market, name: str, ctx: Ctx, *args: Any) -> None:  # noqa: ANN401
    command = cast("commands.Command[Any, ..., Any]", getattr(cog, name))
    asyncio.run(command.callback(cog, ctx, *args))


def test_commands_reject_bad_input_and_bots() -> None:
    store = Store(":memory:")
    cog = Market(cast("commands.Bot", None), store, random.Random(1))
    ctx = Ctx(7)
    run_command(cog, "buy", ctx, "<:nope:1000000000000099>", "1")
    run_command(cog, "buy", ctx, ":capy:", "0")
    run_command(cog, "sell", ctx, ":capy:", "")
    assert ctx.replies == [messages.MARKET_USAGE] * 3
    run_command(cog, "buy", ctx, ":capy:", "2")
    assert "bought 2 shares" in ctx.replies[-1]
    assert store.market_shares(1, 7) == {CAPY: 2}
    bot_ctx = Ctx(8)
    run_command(cog, "portfolio", bot_ctx, SimpleNamespace(id=9, bot=True))
    assert bot_ctx.replies == [messages.MARKET_BOT]
    run_command(cog, "portfolio", ctx, None)
    assert "Profit:** +0.00" in ctx.replies[-1]
