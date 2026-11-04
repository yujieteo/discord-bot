import math
from dataclasses import dataclass, replace

from friendbot.storage import Pump, Store
from friendbot.wallet import wallet, worth

PUMP_REACTIONS = 5
PUMP_SECONDS = 3600
CASE_SECONDS = 24 * 3600
FINES = {"GUILTY": 0.1, "GUILTY DEATH PENALTY": 0.5}
LAWYER_FEE = 0.05
LOSER_PAYS = 0.1
LITIGATION_REFUND = 0.2


@dataclass(frozen=True)
class Seizure:
    emoji: int
    shares: int
    price: float
    cash: float


@dataclass(frozen=True)
class Sentence:
    seizure: Seizure | None
    fine: float
    loser_pays: float = 0.0
    refunds: tuple[float, float] = (0.0, 0.0)


def record_reaction(store: Store, guild: int, user: int, emoji: int, at: int) -> None:
    store.market_react(
        guild, user, emoji, at, window=PUMP_SECONDS, limit=PUMP_REACTIONS
    )


def pump_case(store: Store, guild: int, user: int, at: int) -> Pump | None:
    return store.market_pump(guild, user, at - CASE_SECONDS)


def raise_cash(store: Store, guild: int, user: int, amount: float, at: int) -> float:
    cash = wallet(store, guild, user, at).cash
    stocks = store.market_stocks(guild)
    for emoji, held in sorted(store.market_shares(guild, user).items()):
        if cash >= amount:
            return cash
        if emoji not in stocks:
            continue
        price = stocks[emoji].price
        count = min(held, math.ceil((amount - cash) / price))
        cash = round(cash + count * price, 2)
        store.market_trade(guild, user, emoji, held - count, cash)
    for bet in store.open_bets(guild, user):
        if cash >= amount:
            return cash
        cash = round(cash + bet.count * bet.mark, 2)
        store.close_bet(bet, cash)
    return cash


def transfer(  # noqa: PLR0913
    store: Store, guild: int, payer: int, payee: int, amount: float, *, at: int
) -> float:
    amount = round(amount, 2)
    if amount <= 0:
        return 0.0
    taken = round(min(amount, raise_cash(store, guild, payer, amount, at)), 2)
    wallet(store, guild, payee, at)
    store.move_cash(guild, payer, payee, taken)
    return taken


def lawyer_fee(store: Store, guild: int, plaintiff: int, *, at: int) -> float:
    amount = round(worth(store, guild, plaintiff, at).total * LAWYER_FEE, 2)
    if amount <= 0:
        return 0.0
    cash = raise_cash(store, guild, plaintiff, amount, at)
    taken = round(min(amount, cash), 2)
    store.set_cash(guild, plaintiff, round(cash - taken, 2))
    return taken


def refund(store: Store, guild: int, user: int, filed: float, *, at: int) -> float:
    amount = round(max(filed, 0.0) * LITIGATION_REFUND, 2)
    if amount > 0:
        cash = wallet(store, guild, user, at).cash
        store.set_cash(guild, user, round(cash + amount, 2))
    return amount


def seize(  # noqa: PLR0913
    store: Store, guild: int, defendant: int, accuser: int, emoji: int, *, at: int
) -> Seizure | None:
    shares = store.market_shares(guild, defendant).get(emoji, 0)
    stock = store.market_stocks(guild).get(emoji)
    if not shares or stock is None:
        return None
    value = round(shares * stock.price, 2)
    cash = wallet(store, guild, defendant, at).cash
    store.market_trade(guild, defendant, emoji, 0, round(cash + value, 2))
    wallet(store, guild, accuser, at)
    store.move_cash(guild, defendant, accuser, value)
    return Seizure(emoji, shares, stock.price, value)


def sentence(  # noqa: PLR0913
    store: Store,
    guild: int,
    defendant: int,
    accuser: int,
    verdict: str,
    *,
    pump: Pump | None,
    filed: tuple[float, float] = (0.0, 0.0),
    at: int,
) -> Sentence:
    sent = judge_case(store, guild, defendant, accuser, verdict, pump=pump, at=at)
    refunds = (
        refund(store, guild, accuser, filed[0], at=at),
        refund(store, guild, defendant, filed[1], at=at),
    )
    return replace(sent, refunds=refunds)


def judge_case(  # noqa: PLR0913
    store: Store,
    guild: int,
    defendant: int,
    accuser: int,
    verdict: str,
    *,
    pump: Pump | None,
    at: int,
) -> Sentence:
    if pump is not None:
        store.market_judge_pump(pump.id)
    rate = FINES.get(verdict)
    if rate is None:
        owed = worth(store, guild, accuser, at).total * LOSER_PAYS
        paid = transfer(store, guild, accuser, defendant, owed, at=at)
        return Sentence(None, 0.0, paid)
    seized = None
    if pump is not None:
        seized = seize(store, guild, defendant, accuser, pump.emoji, at=at)
    owed = worth(store, guild, defendant, at).total * rate
    return Sentence(seized, transfer(store, guild, defendant, accuser, owed, at=at))
