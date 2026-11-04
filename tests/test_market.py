import asyncio
import math
import random
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

from friendbot import messages, ui
from friendbot.market import (
    INDEX_ID,
    MAX_PRICE,
    MIN_PRICE,
    START_PRICE,
    WINDOW_TICKS,
    Market,
    Trade,
    chance,
    clamp,
    event_lines,
    find_emoji,
    find_stock,
    index_mover,
    index_price,
    margin_due,
    market_frames,
    message_uses,
    movers,
    next_price,
    noise,
    parse_count,
    shock,
    spark,
    tick,
    trade,
)
from friendbot.storage import Store
from friendbot.wallet import HOUR, SALARY_HOUR, START_CSD, richest, wallet, worth
from tests.said import said

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    import discord
    from discord.ext import commands


def over_window(price: float, uses: int, average: float, noise: float) -> float:
    for _ in range(WINDOW_TICKS):
        price = next_price(price, uses, average, noise)
    return price


def test_price_follows_use_against_the_average() -> None:
    assert next_price(100, 0, 0, 1.0) == 100
    assert next_price(100, 20, 4, 1.0) > 100
    assert next_price(100, 0, 9, 1.0) < 100
    assert next_price(100, 4, 4, 1.1) == 110
    assert next_price(1.2, 0, 1000, 0.5) == MIN_PRICE
    assert abs(over_window(100, 19, 9, 1.0) - 800) < 0.01
    assert abs(over_window(100, 29, 9, 1.0) - 2700) < 0.01
    assert abs(over_window(100, 4, 9, 1.0) - 12.5) < 0.01


def test_a_pump_rises_at_least_a_quarter_and_stops_at_max_price() -> None:
    assert abs(over_window(100, 2, 1.9, 0.5) - 125) < 0.01
    assert next_price(100, 2, 1.9, 0.5) > 100
    assert next_price(MAX_PRICE / 2, 1000, 0, 1.0) == MAX_PRICE
    assert next_price(MAX_PRICE, 1000, 0, 1.0) == MAX_PRICE


def test_a_pump_never_lowers_the_price() -> None:
    rng = random.Random(1)
    for _ in range(10000):
        price = round(rng.uniform(1, 1000), 2)
        average = rng.uniform(0, 50)
        uses = int(average) + 1
        drawn = noise(rng) * rng.uniform(0.1, 1.0)
        pumped = next_price(price, uses, average, drawn)
        assert pumped >= clamp(price * 1.25 ** (1 / WINDOW_TICKS)) > price
        assert next_price(price, uses + 5, average, drawn) > pumped


def test_message_text_counts_server_emojis_up_to_5() -> None:
    text = "<:capy:12> <a:dance:13> <:capy:12> <:other:99> hi"
    assert message_uses(text, {12, 13}) == {12: 2, 13: 1}
    assert message_uses("<:capy:12>" * 9, {12}) == {12: 5}
    assert not message_uses(":capy: 12", {12})


def test_tick_updates_once_per_tick_and_survives_restart(tmp_path: Path) -> None:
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
    assert INDEX_ID in prices
    store.db.close()
    again = Store(path)
    assert again.market_stocks(1)[10].price == prices[10].price
    assert [t.uses for t in again.market_history(1, 10, 24)] == [30]
    assert again.market_last_tick(1) == 5


def test_uses_roll_over_15_minutes_and_history_keeps_24_hours() -> None:
    store = Store(":memory:")
    store.market_add_stocks(1, [10], START_PRICE)
    rng = random.Random(1)
    store.market_use(1, 10, 30)
    tick(store, 1, 0, rng)
    pumped = store.market_stocks(1)[10].price
    assert pumped > START_PRICE
    for number in range(1, WINDOW_TICKS):
        tick(store, 1, number, rng)
        assert abs(store.market_stocks(1)[10].price / pumped - 1) < 0.01
    tick(store, 1, WINDOW_TICKS, rng)
    assert store.market_stocks(1)[10].price < pumped * 0.6
    day = 24 * 60
    for number in range(WINDOW_TICKS + 1, day + 100):
        tick(store, 1, number, rng)
    assert len(store.market_history(1, 10, 10 * day)) == day
    assert store.market_uses(1, 10, 0) == (0, day)


def test_margin_calls_run_once_per_15_minutes() -> None:
    assert margin_due(None, 7)
    assert not margin_due(30, 31)
    assert not margin_due(31, 44)
    assert margin_due(44, 45)
    assert margin_due(12, 99)


def test_noise_is_like_the_sp500_scaled_to_1_minute() -> None:
    rng = random.Random(3)
    steps = [math.log(noise(rng)) for _ in range(20000)]
    year = 365 * 24 * 60
    mean = sum(steps) / len(steps)
    spread = math.sqrt(sum((s - mean) ** 2 for s in steps) / len(steps))
    assert 0.15 < spread * math.sqrt(year) < 0.17
    assert mean < 0.001

    class Still(random.Random):
        def gauss(self, mu: float = 0, sigma: float = 1) -> float:
            return mu * sigma

    drift = math.log(noise(Still())) * year
    assert abs(drift - (0.07 - 0.16**2 / 2)) < 1e-9


def test_pumps_and_rug_pulls_are_rare_and_big() -> None:
    assert 0.00008 < chance(0.005) < 0.000085
    rng = random.Random(5)
    jumps = [j for j in (shock(rng) for _ in range(1500000)) if j is not None]
    rises = [j for j in jumps if j > 1]
    falls = [j for j in jumps if j < 1]
    assert 80 < len(rises) < 180
    assert 80 < len(falls) < 180
    assert all(1.5 <= j <= 4 for j in rises)
    assert all(0.05 <= j <= 0.2 for j in falls)


def test_rug_pull_is_stored_and_shown() -> None:
    store = Store(":memory:")
    store.market_add_stocks(1, [10], START_PRICE)

    class Rug(random.Random):
        def random(self) -> float:
            return chance(0.005) * 1.5

        def uniform(self, a: float, b: float) -> float:
            return 0.9 if (a, b) == (0.80, 0.95) else a

    assert tick(store, 1, 4, Rug(1))
    assert store.market_stocks(1)[10].price < START_PRICE * 0.2
    lines = event_lines(store, 1, {10: ":capy:"}, 4 * 60)
    assert len(lines) == 1
    assert "rug pull" in lines[0]
    assert event_lines(store, 1, {10: ":capy:"}, 4 * 60 + 2 * 86400) == []


def test_index_is_cap_weighted() -> None:
    old = {10: 100.0, 11: 100.0}
    assert index_price(old, {10: 200.0, 11: 100.0}, {}, 100) == 150
    assert index_price(old, {10: 200.0, 11: 100.0}, {10: 1000}, 100) > 160
    assert index_price({}, {}, {}, 123) == 123
    assert index_price(old, {10: 1.0, 11: 1.0}, {}, 50) == MIN_PRICE


def test_price_never_reaches_zero() -> None:
    store = Store(":memory:")
    store.market_add_stocks(1, [10], START_PRICE)
    rng = random.Random(2)
    for number in range(300):
        for _ in range(50 if number < 24 else 0):
            store.market_use(1, 10)
        tick(store, 1, number, rng)
    assert store.market_stocks(1)[10].price >= MIN_PRICE


def test_buy_and_sell_move_cash_and_shares() -> None:
    store = Store(":memory:")
    store.market_add_stocks(1, [10], 250.0)
    stock = store.market_stocks(1)[10]
    done = trade(store, 1, 7, stock, 3, sell=False, at=0)
    assert done == Trade(10, 3, START_CSD - 750)
    assert store.market_shares(1, 7) == {10: 3}
    assert worth(store, 1, 7, 0).total == START_CSD
    sold = trade(store, 1, 7, stock, 2, sell=True, at=0)
    assert sold == Trade(10, 1, START_CSD - 250)
    assert wallet(store, 2, 7, 0).cash == START_CSD


def test_index_trades_like_one_stock() -> None:
    store = Store(":memory:")
    store.market_add_stocks(1, [INDEX_ID, 10], START_PRICE)
    stock = store.market_stocks(1)[INDEX_ID]
    assert isinstance(trade(store, 1, 7, stock, 2, sell=False, at=0), Trade)
    assert store.market_shares(1, 7) == {INDEX_ID: 2}
    assert index_mover(store, 1).emoji == messages.INDEX_NAME


def test_trades_beyond_cash_or_shares_change_nothing() -> None:
    store = Store(":memory:")
    store.market_add_stocks(1, [10], 400.0)
    stock = store.market_stocks(1)[10]
    assert trade(store, 1, 7, stock, 3, sell=False, at=0) == messages.market_no_cash(
        1200, START_CSD
    )
    assert trade(store, 1, 7, stock, 1, sell=True, at=0) == messages.market_no_shares(0)
    assert store.market_shares(1, 7) == {}
    assert wallet(store, 1, 7, 0).cash == START_CSD


def test_salary_is_paid_per_whole_hour_on_read() -> None:
    store = Store(":memory:")
    assert wallet(store, 1, 7, 1000).cash == START_CSD
    assert wallet(store, 1, 7, 1000 + HOUR - 1).cash == START_CSD
    later = wallet(store, 1, 7, 1000 + 10 * HOUR + 5)
    assert later.cash == round(START_CSD + 10 * SALARY_HOUR, 2)
    assert later.earned == later.cash
    assert round(SALARY_HOUR * 365 * 24) == 200_000
    year = wallet(store, 1, 7, 1000 + 365 * 24 * HOUR)
    assert abs(year.cash - (START_CSD + 200_000)) < 1
    assert worth(store, 1, 7, 1000 + 365 * 24 * HOUR).profit == 0


def test_richest_ranks_by_net_worth() -> None:
    store = Store(":memory:")
    store.market_add_stocks(1, [10], 500.0)
    wallet(store, 1, 7, 0)
    wallet(store, 1, 8, 0)
    trade(store, 1, 8, store.market_stocks(1)[10], 1, sell=False, at=0)
    store.market_tick(1, 1, {10: 900.0})
    assert [u for u, _ in richest(store, 1, 3)] == [8, 7]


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
    assert find_stock(guild, "Index") == (INDEX_ID, messages.INDEX_NAME)


def test_spark_and_market_frames_draw_step_by_step() -> None:
    assert spark([1, 1, 1]) == "▄▄▄"
    assert spark([1, 2, 3]) == "▁▅█"
    store = Store(":memory:")
    store.market_add_stocks(1, [10, 11], START_PRICE)
    rng = random.Random(4)
    for number in range(8):
        tick(store, 1, number, rng)
    found = movers(store, 1, {10: ":capy:", 11: ":duck:"})
    assert len(found) == 2
    assert abs(found[0].change) >= abs(found[1].change)
    index = index_mover(store, 1)
    frames = market_frames(index, found, [], ["1. <@2>: 1,000.00 CSD"])
    assert len(frames) == 4
    assert "Richest" not in frames[0]
    assert "Richest" in frames[-1]
    assert messages.INDEX_NAME in frames[0]
    first = frames[0].split("`")[3]
    last = frames[-1].split("`")[3]
    assert len(first) < len(last) == len(found[0].series)


class Ctx:
    def __init__(self, author: int, *, bot: bool = False) -> None:
        self.guild = fake_guild()
        self.author = SimpleNamespace(id=author, bot=bot, display_name="Alex")
        self.channel = SimpleNamespace(id=55)
        self.replies: list[str] = []

    async def reply(self, text: str | None = None, **kw: Any) -> None:  # noqa: ANN401
        self.replies.append(said(text, kw.get("view")))


def run_command(cog: Market, name: str, ctx: Ctx, *args: Any) -> None:  # noqa: ANN401
    command = cast("commands.Command[Any, ..., Any]", getattr(cog, name))
    callback = cast("Callable[..., Coroutine[Any, Any, None]]", command.callback)
    asyncio.run(callback(cog, ctx, *args))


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
    run_command(cog, "buy", ctx, "index", "1")
    assert f"of {messages.INDEX_NAME}" in ctx.replies[-1]
    run_command(cog, "portfolio", ctx, None)
    assert "Profit:** +0.00 CSD" in ctx.replies[-1]
    assert messages.PLAY_MONEY in ctx.replies[-1]


def test_forbes_lists_the_10_richest_by_net_worth() -> None:
    store = Store(":memory:")
    cog = Market(cast("commands.Bot", None), store, random.Random(1))
    for user in range(12):
        wallet(store, 1, user, 0)
        store.set_cash(1, user, 100.0 * user)
    store.market_add_stocks(1, [CAPY], START_PRICE)
    store.set_cash(1, 0, 3000.0)
    trade(store, 1, 0, store.market_stocks(1)[CAPY], 20, sell=False, at=0)
    ctx = Ctx(7)
    run_command(cog, "forbes", ctx)
    lines = ctx.replies[-1].split("\n")
    assert "CSD Forbes 100" in lines[0]
    assert lines[2].startswith("1. <@0>: ")
    assert [line.split(" ")[1] for line in lines[2:]] == [
        f"<@{u}>:" for u in (0, 11, 10, 9, 8, 7, 6, 5, 4, 3)
    ]
    small = Store(":memory:")
    wallet(small, 1, 7, 0)
    ctx = Ctx(7)
    run_command(
        Market(cast("commands.Bot", None), small, random.Random(1)), "forbes", ctx
    )
    assert len(ctx.replies[-1].split("\n")) == 3


def test_forbes_pages_show_the_next_ten() -> None:
    store = Store(":memory:")
    cog = Market(cast("commands.Bot", None), store, random.Random(1))
    for user in range(12):
        wallet(store, 1, user, 0)
        store.set_cash(1, user, 100.0 * (user + 1))
    pages: list[list[str]] = []

    async def reply(*_: object, **kw: object) -> None:
        view = kw["view"]
        assert isinstance(view, ui.Card)
        pages.extend(p.split("\n") for p in view.pages)

    ctx = Ctx(7)
    ctx.reply = reply  # pyright: ignore[reportAttributeAccessIssue]
    run_command(cog, "forbes", ctx)
    assert len(pages) == 2
    assert [line.split(":")[0] for line in pages[1][2:]] == ["11. <@1>", "12. <@0>"]
