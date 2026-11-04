import asyncio
from datetime import date
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import discord
import pytest

from friendbot import messages, predict
from friendbot.ask import Ask, LlmError
from friendbot.kalshi import Bets, Kalshi
from friendbot.lmsr import cost, price, shares_for
from friendbot.predict import (
    ASK,
    CASE_SECONDS,
    DAY_SECONDS,
    FAINT,
    HP,
    HP_LATE_SECONDS,
    Predict,
    future_result,
    open_futures,
    parse_day,
    parse_proposal,
    parse_ruling,
    position_items,
    round_line,
    settle,
    trade,
)
from friendbot.storage import CapyEvent, Prediction, Store
from friendbot.wallet import START_CSD, wallet, worth
from tests.said import said

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    from discord.ext import commands

T0 = 1_793_790_904


def market(store: Store, guild: int, number: int) -> Prediction:
    found = store.predict_market(guild, number)
    assert found is not None
    return found


def ask_market(store: Store, author: int = 7, closes: int = T0 + 100) -> Prediction:
    number = store.predict_open(
        1, 50, ASK, "will sam ship", author=author, opened=T0, closes=closes
    )
    return market(store, 1, number)


def test_lmsr_prices_and_cost() -> None:
    assert price(0, 0, "yes") == price(0, 0, "no") == 0.5
    shares = shares_for(0, 0, "yes", 100)
    assert cost(shares, 0) - cost(0, 0) == pytest.approx(100)
    assert shares > 100
    assert price(shares, 0, "yes") + price(shares, 0, "no") == pytest.approx(1)
    assert price(10_000, 0, "yes") == 0.99
    assert price(10_000, 0, "no") == 0.01


def test_parse_dates_and_proposals() -> None:
    wednesday = date(2026, 11, 4)
    assert parse_day("friday", wednesday) == date(2026, 11, 6)
    assert parse_day("wed", wednesday) == wednesday
    assert parse_day("tomorrow", wednesday) == date(2026, 11, 5)
    assert parse_day("2026-12-31", wednesday) == date(2026, 12, 31)
    assert parse_day("frisbee", wednesday) is None
    assert parse_proposal("will sam stand by me by friday", wednesday) == (
        "will sam stand by me",
        date(2026, 11, 6),
    )
    assert parse_proposal("will sam finish", wednesday) is None
    assert parse_proposal("by friday", wednesday) is None


def test_round_line() -> None:
    assert round_line(0) == 10
    assert round_line(57) == 60
    assert round_line(130) == 100
    assert round_line(48_000) == 50_000


def test_trade_rules_and_positions() -> None:
    store = Store(":memory:")
    found = ask_market(store)
    assert trade(store, found, 7, "yes", 10, at=T0) == messages.PREDICT_OWN
    assert trade(store, found, 8, "yes", 5000, at=T0) == messages.predict_no_cash(
        5000, START_CSD
    )
    done = trade(store, found, 8, "yes", 100, at=T0)
    assert isinstance(done, tuple)
    assert done[1] == START_CSD - 100
    assert wallet(store, 1, 8, T0).cash == START_CSD - 100
    after = market(store, 1, found.id)
    assert price(after.q_yes, after.q_no, "yes") == 0.7
    assert worth(store, 1, 8, T0).bets == pytest.approx(done[0] * 0.7, abs=0.01)
    assert "`#1`" in position_items(store, 1, 8)[0]
    assert trade(store, after, 8, "no", 10, at=T0 + 100) == messages.PREDICT_UNKNOWN


def test_settle_pays_winners_and_void_refunds() -> None:
    store = Store(":memory:")
    found = ask_market(store)
    trade(store, found, 8, "yes", 100, at=T0)
    trade(store, market(store, 1, found.id), 9, "no", 50, at=T0)
    shares = next(p.shares for p in store.predict_positions(found.id) if p.user == 8)
    paid = settle(store, market(store, 1, found.id), "yes", T0)
    assert paid == [(8, round(shares, 2))]
    assert wallet(store, 1, 8, T0).cash == round(START_CSD - 100 + shares, 2)
    assert wallet(store, 1, 9, T0).cash == START_CSD - 50
    assert store.predict_unsettled() == []
    other = ask_market(store)
    trade(store, other, 8, "no", 30, at=T0)
    assert settle(store, market(store, 1, other.id), "void", T0) == [(8, 30)]
    assert wallet(store, 1, 8, T0).cash == round(START_CSD - 100 + shares, 2)


def test_futures_open_once_a_day_and_settle(tmp_path: Any) -> None:  # noqa: ANN401
    path = tmp_path / "bot.db"
    store = Store(path)
    store.capy_state(1, T0)
    faint, hp = open_futures(store, 1, 50, T0)
    assert open_futures(store, 1, 50, T0 + 60) == []
    store = Store(path)
    assert open_futures(store, 1, 50, T0 + 60) == []
    hp_market = market(store, 1, hp)
    assert hp_market.line == 100
    assert hp_market.question == messages.future_hp(100)
    faint_market = market(store, 1, faint)
    assert faint_market.closes == T0 + DAY_SECONDS
    assert future_result(store, faint_market, T0 + 60) is None
    store.capy_event(1, CapyEvent(8, "gift", "a rock", -500), T0 + 120)
    store.capy_record_kill(1, 8, 50, T0 + 120, T0 + 999)
    assert store.capy_state(1, T0 + 120).wake is not None
    assert not predict.is_open(store, faint_market, T0 + 180)
    assert future_result(store, faint_market, T0 + 180) == "yes"
    late = hp_market.closes + HP_LATE_SECONDS + 1
    assert future_result(store, hp_market, hp_market.closes - 1) is None
    assert future_result(store, hp_market, late) == "void"
    assert future_result(store, hp_market, hp_market.closes + 60) in {"yes", "no"}


def test_faint_market_ends_no_without_faint() -> None:
    store = Store(":memory:")
    number = store.predict_open(
        1, 50, FAINT, "x", author=None, opened=T0, closes=T0 + 10
    )
    found = market(store, 1, number)
    assert future_result(store, found, T0 + 10) == "no"
    number = store.predict_open(
        1, 50, HP, "y", author=None, opened=T0, closes=T0 + 10, line=5
    )
    assert future_result(store, market(store, 1, number), T0 + 10) == "yes"


def test_parse_ruling() -> None:
    assert parse_ruling("RULING: YES\nREASON: sam sent the zip. more") == (
        predict.Ruling("yes", "sam sent the zip.")
    )
    assert parse_ruling("**RULING:** void\nREASON: no proof.") == predict.Ruling(
        "void", "no proof."
    )
    assert parse_ruling("RULING: MAYBE\nREASON: x") is None


class Channel(discord.abc.Messageable):
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.id = 50
        self.sent: list[str] = []

        async def send(content: str | None = None, **kw: object) -> None:
            self.sent.append(said(content, kw.get("view")))

        monkeypatch.setattr(self, "send", send)

    async def _get_channel(self) -> discord.abc.MessageableChannel:
        raise NotImplementedError


class FakeAsk:
    def __init__(self, replies: list[str]) -> None:
        self.lock = asyncio.Lock()
        self.replies = replies
        self.chats: list[list[dict[str, str]]] = []

    async def request(self, chat: list[dict[str, str]], _: int) -> str:
        self.chats.append(chat)
        if not self.replies:
            raise LlmError
        return self.replies.pop(0)


class Ctx:
    def __init__(self, author: int, channel: Channel) -> None:
        self.guild = SimpleNamespace(id=1)
        self.author = SimpleNamespace(id=author, bot=False, display_name="Alex")
        self.channel = channel
        self.replies: list[str] = []
        self.reactions: list[str] = []

        async def react(emoji: str) -> None:
            self.reactions.append(emoji)

        self.message = SimpleNamespace(add_reaction=react)

    async def reply(self, text: str | None = None, **kw: Any) -> None:  # noqa: ANN401
        self.replies.append(said(text, kw.get("view")))


def make_cog(
    store: Store, channel: Channel, replies: list[str]
) -> tuple[Predict, FakeAsk]:
    def get_channel(_: int) -> Channel:
        return channel

    def get_guild(_: int) -> None:
        return None

    bot = cast(
        "commands.Bot", SimpleNamespace(get_channel=get_channel, get_guild=get_guild)
    )
    fake = FakeAsk(replies)
    return Predict(bot, store, cast("Ask", fake)), fake


def run_command(cog: Predict, name: str, ctx: Ctx, *args: Any, **kw: Any) -> None:  # noqa: ANN401
    command = cast("commands.Command[Any, ..., Any]", getattr(cog, name))
    callback = cast("Callable[..., Coroutine[Any, Any, None]]", command.callback)
    asyncio.run(callback(cog, ctx, *args, **kw))


def test_propose_trade_case_and_ruling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(predict, "now", lambda: T0)
    store, channel = Store(":memory:"), Channel(monkeypatch)
    cog, fake = make_cog(store, channel, ["RULING: YES\nREASON: sam sent the zip."])
    sam, bo = Ctx(7, channel), Ctx(8, channel)
    run_command(cog, "propose", sam, text="will sam ship")
    assert sam.replies[-1] == messages.PROPOSE_USAGE
    run_command(cog, "propose", sam, text="will sam ship by 2000-01-01")
    assert sam.replies[-1] == messages.PROPOSE_PAST
    run_command(cog, "propose", sam, text="will sam ship by today")
    found = market(store, 1, 1)
    assert sam.replies[-1] == messages.proposed(1, "will sam ship", found.closes)
    run_command(cog, "trade", sam, "1", "yes", "10")
    assert sam.replies[-1] == messages.PREDICT_OWN
    run_command(cog, "trade", bo, "x", "yes", "10")
    run_command(cog, "trade", bo, "1", "maybe", "10")
    run_command(cog, "trade", bo, "1", "yes", "-3")
    assert bo.replies == [messages.TRADE_USAGE] * 3
    run_command(cog, "trade", bo, "9", "yes", "10")
    assert bo.replies[-1] == messages.PREDICT_UNKNOWN
    run_command(cog, "trade", bo, "#1", "YES", "100")
    assert "YES shares of `#1`" in bo.replies[-1]
    run_command(cog, "markets", bo)
    assert "`#1` will sam ship (yes 0.70, no 0.30)" in bo.replies[-1]
    run_command(cog, "evidence", bo, text="sam sent the zip")
    assert bo.replies[-1] == messages.NO_MARKET_CASE
    asyncio.run(cog.tick(found.closes))
    assert channel.sent[-1] == messages.predict_case(1, "will sam ship")
    monkeypatch.setattr(predict, "now", lambda: found.closes + 1)
    run_command(cog, "evidence", bo, text="1 " + "x" * 400)
    assert bo.replies[-1] == messages.evidence_length(predict.MAX_EVIDENCE)
    run_command(cog, "evidence", bo, text="sam sent the zip")
    assert bo.reactions == ["\N{WHITE HEAVY CHECK MARK}"]
    assert store.predict_evidence(1) == [(8, "sam sent the zip")]
    asyncio.run(cog.tick(found.closes + CASE_SECONDS - 1))
    assert len(channel.sent) == 1
    asyncio.run(cog.tick(found.closes + CASE_SECONDS))
    assert "a friend: sam sent the zip" in fake.chats[0][1]["content"]
    assert channel.sent[-1].startswith("⚖️ market `#1` ended YES")
    assert "sam sent the zip." in channel.sent[-1]
    assert store.predict_unsettled() == []
    assert wallet(store, 1, 8, found.closes).cash > START_CSD


def test_judge_down_voids_and_refunds(monkeypatch: pytest.MonkeyPatch) -> None:
    store, channel = Store(":memory:"), Channel(monkeypatch)
    cog, _ = make_cog(store, channel, [])
    found = ask_market(store)
    trade(store, found, 8, "no", 40, at=T0)
    asyncio.run(cog.tick(found.closes))
    asyncio.run(cog.tick(found.closes + CASE_SECONDS))
    assert messages.JUDGE_ASLEEP_VOID in channel.sent[-1]
    assert wallet(store, 1, 8, found.closes).cash == START_CSD


def test_loop_opens_futures_in_capy_channel(monkeypatch: pytest.MonkeyPatch) -> None:
    store, channel = Store(":memory:"), Channel(monkeypatch)
    store.capy_set_channel(1, 50)
    cog, _ = make_cog(store, channel, [])
    asyncio.run(cog.tick(T0))
    asyncio.run(cog.tick(T0 + 60))
    assert len(channel.sent) == 1
    assert messages.FUTURE_FAINT in channel.sent[0]
    assert messages.future_hp(100) in channel.sent[0]


def test_bets_shows_server_market_shares(monkeypatch: pytest.MonkeyPatch) -> None:
    store = Store(":memory:")
    found = ask_market(store)
    trade(store, found, 8, "yes", 100, at=T0)
    cog = Bets(cast("commands.Bot", None), store, Kalshi())
    cog.positions = lambda guild, user: position_items(store, guild, user)
    ctx = Ctx(8, Channel(monkeypatch))
    command = cast("commands.Command[Any, ..., Any]", cog.bets)
    callback = cast("Callable[..., Coroutine[Any, Any, None]]", command.callback)
    asyncio.run(callback(cog, ctx, None))
    assert "**Server markets**" in ctx.replies[-1]
    assert "`#1` 166.36 YES" in ctx.replies[-1]
