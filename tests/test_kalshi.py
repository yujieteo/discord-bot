import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import discord
import pytest

from friendbot import messages
from friendbot.kalshi import (
    Bets,
    Json,
    Kalshi,
    KalshiDownError,
    Market,
    parse_amount,
    parse_market,
    place_bet,
    settle,
)
from friendbot.market import INDEX_ID
from friendbot.storage import Bet, Store
from friendbot.wallet import START_CSD, wallet, worth
from tests.said import said

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    from discord.ext import commands


def market_json(ticker: str, status: str = "active", result: str = "") -> Json:
    return {
        "ticker": ticker,
        "title": "Will capy win?",
        "yes_sub_title": "Capy",
        "status": status,
        "result": result,
        "yes_ask_dollars": "0.4000",
        "no_ask_dollars": "0.6100",
        "yes_bid_dollars": "0.3900",
        "no_bid_dollars": "0.6000",
    }


class FakeApi:
    def __init__(self) -> None:
        self.down = False
        self.calls: list[str] = []
        self.markets = {"KXCAPY-1": market_json("KXCAPY-1")}

    async def __call__(self, path: str, params: dict[str, str]) -> Json | None:
        self.calls.append(path)
        if self.down:
            raise KalshiDownError(path)
        if path == "/series":
            return {
                "series": [
                    {"ticker": "KXDUCK", "title": "Duck race winner?"},
                    {"ticker": "KXCAPY", "title": "Capy race winner?"},
                ]
            }
        if path == "/markets":
            if params["series_ticker"] == "KXDUCK":
                return {"markets": []}
            return {"markets": [self.markets["KXCAPY-1"]]}
        found = self.markets.get(path.removeprefix("/markets/"))
        return None if found is None else {"market": found}


class Clock:
    def __init__(self) -> None:
        self.at = 0.0

    def __call__(self) -> float:
        return self.at


def test_parse_market_reads_dollar_prices() -> None:
    market = parse_market(market_json("KXCAPY-1"))
    assert market.label == "Will capy win?: Capy"
    assert market.is_open
    assert not market.is_settled
    assert (market.ask("yes"), market.ask("no")) == (0.4, 0.61)
    assert market.bid("no") == 0.6
    assert parse_market({"yes_ask_dollars": "bad"}).ask("yes") == 0


def test_search_matches_words_and_caches() -> None:
    fake, clock = FakeApi(), Clock()
    api = Kalshi(fake, clock)
    found = asyncio.run(api.search("CAPY race"))
    assert [m.ticker for m in found] == ["KXCAPY-1"]
    assert asyncio.run(api.search("race")) == [found[0]]
    assert fake.calls.count("/series") == 1
    assert asyncio.run(api.search("duck")) == []
    assert asyncio.run(api.search("nothing here")) == []
    assert asyncio.run(api.market("KXCAPY-1")) == found[0]
    assert "/markets/KXCAPY-1" not in fake.calls
    clock.at = 7 * 3600
    asyncio.run(api.search("capy"))
    assert fake.calls.count("/series") == 2
    assert asyncio.run(api.market("NOPE")) is None


def test_down_api_raises() -> None:
    fake = FakeApi()
    fake.down = True
    api = Kalshi(fake, Clock())
    for call in (api.search("capy"), api.market("KXCAPY-1")):
        try:
            asyncio.run(call)
        except KalshiDownError:
            continue
        raise AssertionError


def test_parse_amount() -> None:
    assert parse_amount("12.5") == 12.5
    assert parse_amount("0") is None
    assert parse_amount("-1") is None
    assert parse_amount("nan") is None
    assert parse_amount("lots") is None


def open_market() -> Market:
    return parse_market(market_json("KXCAPY-1"))


def test_bet_buys_whole_contracts_at_the_ask() -> None:
    store = Store(":memory:")
    bet = place_bet(store, 1, 7, 50, open_market(), side="yes", amount=10, at=0)
    assert isinstance(bet, Bet)
    assert (bet.count, bet.price, bet.mark) == (25, 0.4, 0.39)
    assert wallet(store, 1, 7, 0).cash == START_CSD - 10
    assert worth(store, 1, 7, 0).bets == round(25 * 0.39, 2)
    assert store.open_bets(1, 7)[0].ticker == "KXCAPY-1"


def test_bet_limits_change_nothing() -> None:
    store = Store(":memory:")
    market = open_market()
    assert place_bet(
        store, 1, 7, 50, market, side="no", amount=0.5, at=0
    ) == messages.bet_too_small(0.61)
    assert place_bet(
        store, 1, 7, 50, market, side="yes", amount=5000, at=0
    ) == messages.bet_no_cash(5000, START_CSD)
    closed = parse_market(market_json("KXCAPY-1", "finalized", "yes"))
    assert (
        place_bet(store, 1, 7, 50, closed, side="yes", amount=5, at=0)
        == messages.BET_CLOSED
    )
    assert store.open_bets() == []
    assert wallet(store, 1, 7, 0).cash == START_CSD


def test_settle_pays_winners_refunds_void() -> None:
    store = Store(":memory:")
    for side in ("yes", "no"):
        place_bet(store, 1, 7, 50, open_market(), side=side, amount=10, at=0)
    yes, no = store.open_bets()
    won = parse_market(market_json("KXCAPY-1", "finalized", "yes"))
    assert settle(store, yes, won, 0) == yes.count
    assert settle(store, no, won, 0) == 0
    assert store.open_bets() == []
    cost = yes.count * yes.price + no.count * no.price
    assert wallet(store, 1, 7, 0).cash == round(START_CSD - cost + yes.count, 2)
    place_bet(store, 1, 8, 50, open_market(), side="yes", amount=10, at=0)
    void = parse_market(market_json("KXCAPY-1", "finalized", "void"))
    assert settle(store, store.open_bets()[0], void, 0) == 10
    assert wallet(store, 1, 8, 0).cash == START_CSD


class Channel(discord.abc.Messageable):
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.id = 50
        self.sent: list[str] = []

        async def send(content: str | None = None, **kw: object) -> None:
            self.sent.append(said(content, kw.get("view")))

        monkeypatch.setattr(self, "send", send)

    async def _get_channel(self) -> discord.abc.MessageableChannel:
        raise NotImplementedError


class Ctx:
    def __init__(self, author: int, monkeypatch: pytest.MonkeyPatch) -> None:
        self.guild = SimpleNamespace(id=1, emojis=[])
        self.author = SimpleNamespace(id=author, bot=False, display_name="Alex")
        self.channel = Channel(monkeypatch)
        self.replies: list[str] = []

    async def reply(self, text: str | None = None, **kw: Any) -> None:  # noqa: ANN401
        self.replies.append(said(text, kw.get("view")))


def run_command(cog: Bets, name: str, ctx: Ctx, *args: Any, **kw: Any) -> None:  # noqa: ANN401
    command = cast("commands.Command[Any, ..., Any]", getattr(cog, name))
    callback = cast("Callable[..., Coroutine[Any, Any, None]]", command.callback)
    asyncio.run(callback(cog, ctx, *args, **kw))


def test_commands_bet_list_and_refuse_when_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, fake = Store(":memory:"), FakeApi()
    cog = Bets(cast("commands.Bot", None), store, Kalshi(fake, Clock()))
    ctx = Ctx(7, monkeypatch)
    run_command(cog, "bet", ctx, "KXCAPY-1", "maybe", "10")
    run_command(cog, "bet", ctx, "KXCAPY-1", "yes", "0")
    run_command(cog, "bet", ctx, "../x", "yes", "5")
    assert ctx.replies == [messages.BET_USAGE] * 3
    run_command(cog, "bet", ctx, "KXNOPE", "yes", "5")
    assert ctx.replies[-1] == messages.BET_UNKNOWN
    run_command(cog, "bet", ctx, "kxcapy-1", "YES", "10")
    assert "25 YES contracts" in ctx.replies[-1]
    run_command(cog, "bets", ctx, None)
    assert "`KXCAPY-1` 25 YES" in ctx.replies[-1]
    run_command(cog, "kalshi", ctx, words="capy")
    assert "`KXCAPY-1`" in ctx.replies[-1]
    run_command(cog, "kalshi", ctx, words="")
    assert ctx.replies[-1] == messages.KALSHI_USAGE
    fake.down = True
    cog.api = Kalshi(fake, Clock())
    run_command(cog, "bet", ctx, "KXCAPY-1", "yes", "10")
    run_command(cog, "kalshi", ctx, words="capy")
    assert ctx.replies[-2:] == [messages.KALSHI_DOWN] * 2
    assert len(store.open_bets()) == 1
    assert INDEX_ID not in store.market_shares(1, 7)


def test_loop_marks_open_bets_and_pays_settled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, fake = Store(":memory:"), FakeApi()
    channel = Channel(monkeypatch)

    def get_channel(_: int) -> Channel:
        return channel

    bot = cast("commands.Bot", SimpleNamespace(get_channel=get_channel))
    cog = Bets(bot, store, Kalshi(fake, Clock()))
    place_bet(store, 1, 7, 50, open_market(), side="yes", amount=10, at=0)
    fake.markets["KXCAPY-1"]["yes_bid_dollars"] = "0.5000"
    assert asyncio.run(cog.check_bets()) == []
    assert store.open_bets()[0].mark == 0.5
    fake.markets["KXCAPY-1"] = market_json("KXCAPY-1", "finalized", "yes")
    cog.api = Kalshi(fake, Clock())
    asyncio.run(cog.bet_loop.coro(cog))
    assert store.open_bets() == []
    assert channel.sent == [messages.bet_result("<@7>", "KXCAPY-1", "yes", "yes", 25)]
