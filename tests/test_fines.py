import asyncio
import random
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

from friendbot.court import Court, Judgement, build_judge_messages, pump_evidence
from friendbot.fines import (
    CASE_SECONDS,
    LAWYER_FEE,
    LITIGATION_REFUND,
    LOSER_PAYS,
    PUMP_SECONDS,
    lawyer_fee,
    pump_case,
    record_reaction,
    sentence,
)
from friendbot.market import START_PRICE, Market, trade
from friendbot.storage import Bet, Store
from friendbot.wallet import START_CSD, now, wallet, worth

if TYPE_CHECKING:
    import discord
    from discord.ext import commands

    from friendbot.ask import Ask

CAPY = 12
DUCK = 13
THIEF = 7
ACCUSER = 8


def market(price: float = START_PRICE) -> Store:
    store = Store(":memory:")
    store.market_add_stocks(1, [CAPY, DUCK], price)
    return store


def buy(store: Store, emoji: int, count: int, at: int = 0) -> None:
    stock = store.market_stocks(1)[emoji]
    done = trade(store, 1, THIEF, stock, count, sell=False, at=at)
    assert not isinstance(done, str)


def react(store: Store, emoji: int, times: int, at: int) -> None:
    for _ in range(times):
        record_reaction(store, 1, THIEF, emoji, at)


def test_five_reactions_within_an_hour_of_a_buy_record_a_case(tmp_path: Path) -> None:
    path = tmp_path / "bot.db"
    store = Store(path)
    store.market_add_stocks(1, [CAPY, DUCK], START_PRICE)
    buy(store, CAPY, 3)
    react(store, CAPY, 4, 60)
    react(store, DUCK, 5, 60)
    record_reaction(store, 1, ACCUSER, CAPY, 60)
    assert pump_case(store, 1, THIEF, 120) is None
    react(store, CAPY, 1, 120)
    found = pump_case(Store(path), 1, THIEF, 180)
    assert found is not None
    assert (found.emoji, found.count, found.price, found.reactions) == (
        CAPY,
        3,
        START_PRICE,
        5,
    )
    assert found.bought_at == 0
    assert pump_case(store, 1, THIEF, 120 + CASE_SECONDS + 1) is None


def test_reactions_after_one_hour_do_not_count() -> None:
    store = market()
    buy(store, CAPY, 1)
    react(store, CAPY, 9, PUMP_SECONDS + 1)
    assert pump_case(store, 1, THIEF, PUMP_SECONDS + 1) is None


def test_guilty_pump_takes_the_shares_and_a_tenth_of_net_worth() -> None:
    store = market()
    buy(store, CAPY, 3)
    buy(store, DUCK, 2)
    react(store, CAPY, 5, 60)
    pump = pump_case(store, 1, THIEF, 60)
    sent = sentence(store, 1, THIEF, ACCUSER, "GUILTY", pump=pump, at=60)
    assert sent.seizure is not None
    assert (sent.seizure.emoji, sent.seizure.shares, sent.seizure.cash) == (
        CAPY,
        3,
        300,
    )
    assert sent.fine == 70
    assert store.market_shares(1, THIEF) == {DUCK: 2}
    assert wallet(store, 1, THIEF, 60).cash == 430
    assert wallet(store, 1, ACCUSER, 60).cash == START_CSD + 370
    assert pump_case(store, 1, THIEF, 60) is None


def test_fine_takes_cash_then_shares_then_bets() -> None:
    store = market()
    buy(store, CAPY, 9)
    store.add_bet(Bet(0, 1, THIEF, 5, "KXCAPY-1", "Capy?", "yes", 1000, 0.05, 0.5), 50)
    assert worth(store, 1, THIEF, 0).total == START_CSD + 450
    sent = sentence(store, 1, THIEF, ACCUSER, "GUILTY DEATH PENALTY", pump=None, at=0)
    assert sent.seizure is None
    assert sent.fine == 725
    assert store.market_shares(1, THIEF) == {CAPY: 2}
    assert len(store.open_bets(1, THIEF)) == 1
    assert wallet(store, 1, THIEF, 0).cash == 25
    assert wallet(store, 1, ACCUSER, 0).cash == START_CSD + 725
    sentence(store, 1, THIEF, ACCUSER, "GUILTY DEATH PENALTY", pump=None, at=0)
    assert store.open_bets(1, THIEF) == []
    assert store.market_shares(1, THIEF) == {}
    assert worth(store, 1, THIEF, 0).total == 362.5


def test_not_guilty_makes_the_plaintiff_pay_and_closes_the_case() -> None:
    store = market()
    buy(store, CAPY, 3)
    react(store, CAPY, 5, 60)
    pump = pump_case(store, 1, THIEF, 60)
    sent = sentence(store, 1, THIEF, ACCUSER, "NOT GUILTY", pump=pump, at=60)
    assert (sent.seizure, sent.fine) == (None, 0)
    assert sent.loser_pays == START_CSD * LOSER_PAYS
    assert store.market_shares(1, THIEF) == {CAPY: 3}
    assert wallet(store, 1, ACCUSER, 60).cash == START_CSD - 100
    assert wallet(store, 1, THIEF, 60).cash == START_CSD - 300 + 100
    assert pump_case(store, 1, THIEF, 60) is None


def test_lawyer_fee_leaves_the_economy_and_sells_shares() -> None:
    store = market()
    buy(store, CAPY, 10)
    assert wallet(store, 1, THIEF, 0).cash == 0
    assert lawyer_fee(store, 1, THIEF, at=0) == START_CSD * LAWYER_FEE
    assert store.market_shares(1, THIEF) == {CAPY: 9}
    assert wallet(store, 1, THIEF, 0).cash == 50
    assert worth(store, 1, THIEF, 0).total == START_CSD - 50
    assert wallet(store, 1, ACCUSER, 0).cash == START_CSD


def test_every_verdict_refunds_both_sides_with_new_money() -> None:
    for verdict in ("NOT GUILTY", "GUILTY", "GUILTY DEATH PENALTY"):
        store = market()
        wallet(store, 1, THIEF, 0)
        filed = (worth(store, 1, ACCUSER, 0).total, worth(store, 1, THIEF, 0).total)
        fee = lawyer_fee(store, 1, ACCUSER, at=0)
        sent = sentence(store, 1, THIEF, ACCUSER, verdict, pump=None, filed=filed, at=0)
        refund = START_CSD * LITIGATION_REFUND
        assert sent.refunds == (refund, refund)
        accuser = wallet(store, 1, ACCUSER, 0).cash
        thief = wallet(store, 1, THIEF, 0).cash
        assert accuser + thief == 2 * START_CSD - fee + 2 * refund
        if verdict == "NOT GUILTY":
            assert accuser > START_CSD
            assert thief > START_CSD
        if verdict == "GUILTY":
            assert accuser > thief > START_CSD
        if verdict == "GUILTY DEATH PENALTY":
            assert thief < START_CSD


def test_no_refund_for_a_broke_party() -> None:
    store = market()
    wallet(store, 1, THIEF, 0)
    sent = sentence(
        store, 1, THIEF, ACCUSER, "GUILTY", pump=None, filed=(START_CSD, -5), at=0
    )
    assert sent.refunds == (START_CSD * LITIGATION_REFUND, 0)


def test_no_lawyer_fee_from_an_empty_wallet() -> None:
    store = market()
    wallet(store, 1, THIEF, 0)
    store.set_cash(1, THIEF, 0)
    assert lawyer_fee(store, 1, THIEF, at=0) == 0


def test_judge_gets_the_evidence() -> None:
    store = market()
    buy(store, CAPY, 3)
    react(store, CAPY, 6, 60)
    pump = pump_case(store, 1, THIEF, 60)
    assert pump is not None
    evidence = pump_evidence(pump, ":capy:")
    chat = build_judge_messages("pump", "no", evidence)
    assert "EVIDENCE: The defendant bought 3 shares" in chat[1]["content"]
    assert "6 times within 1 hour" in chat[1]["content"]
    assert "EVIDENCE" not in build_judge_messages("x", "y")[1]["content"]


def person(user: int, name: str, guild: object) -> SimpleNamespace:
    return SimpleNamespace(id=user, display_name=name, bot=False, guild=guild)


def test_verdict_message_shows_the_amounts() -> None:
    store = market()
    buy(store, CAPY, 3, now())
    react(store, CAPY, 5, now())
    pump = pump_case(store, 1, THIEF, now())
    guild = SimpleNamespace(id=1, emojis=[])
    court = Court(store, random.Random(1), cast("Ask", None))
    thief = cast("discord.Member", person(THIEF, "Alex", guild))
    accuser = cast("discord.Member", person(ACCUSER, "Sam", guild))
    text = court.announce(thief, accuser, Judgement("GUILTY", "no cap."), pump)
    assert "pulls the a removed emoji shares" in text
    assert "Alex loses 3 shares" in text
    assert "Sam gets 300.00 CSD" in text
    assert "Alex pays 70.00 CSD to Sam" in text
    death = court.announce(thief, accuser, Judgement("GUILTY DEATH PENALTY", "x."))
    assert "half of everything. Alex pays 315.00 CSD to Sam" in death
    free = court.announce(thief, accuser, Judgement("NOT GUILTY", "fine."), fee=50)
    assert "the loser pays 10% of everything. Sam pays" in free
    assert "Sam paid 50.00 CSD in lawyer's fees" in free
    assert "Capy Revenue Service" not in free
    refunded = court.announce(
        thief, accuser, Judgement("NOT GUILTY", "ok."), fee=50, filed=(1000, 500)
    )
    assert "Sam spent 50.00 CSD and gets a refund of 200.00 CSD" in refunded
    assert "Alex spent nothing and gets a refund of 100.00 CSD" in refunded


def test_market_records_buys_and_reactions() -> None:
    store = market()
    guild = SimpleNamespace(id=1, emojis=[SimpleNamespace(id=CAPY, name="capy")])

    def get_guild(_: int) -> SimpleNamespace:
        return guild

    bot = SimpleNamespace(get_guild=get_guild)
    cog = Market(cast("commands.Bot", bot), store, random.Random(1))
    buy(store, CAPY, 2, now())
    member = SimpleNamespace(bot=False)
    payload = SimpleNamespace(
        guild_id=1, emoji=SimpleNamespace(id=CAPY), member=member, user_id=THIEF
    )
    for _ in range(5):
        asyncio.run(
            cog.on_raw_reaction_add(cast("discord.RawReactionActionEvent", payload))
        )
    found = pump_case(store, 1, THIEF, now())
    assert found is not None
    assert found.reactions == 5


def test_message_emojis_add_uses_but_not_evidence() -> None:
    store = market()
    guild = SimpleNamespace(id=1, emojis=[SimpleNamespace(id=CAPY, name="capy")])
    cog = Market(cast("commands.Bot", None), store, random.Random(1))

    def send(text: str, *, bot: bool = False) -> None:
        author = SimpleNamespace(id=THIEF, bot=bot)
        message = SimpleNamespace(guild=guild, author=author, content=text)
        asyncio.run(cog.on_message(cast("discord.Message", message)))

    send("<:capy:12> " * 7)
    send("<:capy:12>", bot=True)
    send("no emoji")
    assert store.market_stocks(1)[CAPY].uses == 5
    assert pump_case(store, 1, THIEF, now()) is None
