import time
from dataclasses import dataclass

from friendbot.lmsr import price
from friendbot.storage import Store, Wallet

START_CSD = 1000.0
SALARY_YEAR = 200_000.0
HOUR = 3600
HOURS_YEAR = 365 * 24
SALARY_HOUR = SALARY_YEAR / HOURS_YEAR


@dataclass(frozen=True)
class Worth:
    cash: float
    stocks: float
    bets: float
    earned: float
    shorts: float = 0.0
    bids: float = 0.0

    @property
    def total(self) -> float:
        return round(self.cash + self.stocks + self.bets + self.shorts + self.bids, 2)

    @property
    def profit(self) -> float:
        return round(self.total - self.earned, 2)


def now() -> int:
    return int(time.time())


def wallet(store: Store, guild: int, user: int, at: int | None = None) -> Wallet:
    when = now() if at is None else at
    return store.wallet(
        guild, user, when, start=START_CSD, rate=SALARY_HOUR, period=HOUR
    )


def worth(store: Store, guild: int, user: int, at: int | None = None) -> Worth:
    held = wallet(store, guild, user, at)
    prices = {e: s.price for e, s in store.market_stocks(guild).items()}
    stocks = sum(
        prices[e] * n
        for e, n in store.market_shares(guild, user).items()
        if e in prices
    )
    bets = sum(b.count * b.mark for b in store.open_bets(guild, user))
    markets = {m.id: m for m in store.predict_unsettled(guild)}
    bets += sum(
        p.shares * price(markets[p.market].q_yes, markets[p.market].q_no, p.side)
        for p in store.predict_positions(guild=guild, user=user)
    )
    shorts = sum(
        s.value(prices[s.emoji])
        for s in store.market_shorts(guild, user)
        if s.emoji in prices
    )
    return Worth(
        held.cash,
        round(stocks, 2),
        round(bets, 2),
        held.earned,
        round(shorts, 2),
        store.ipo_locked(guild, user),
    )


def richest(store: Store, guild: int, limit: int) -> list[tuple[int, float]]:
    ranked = [(u, worth(store, guild, u).total) for u in store.wallet_users(guild)]
    ranked.sort(key=lambda r: -r[1])
    return ranked[:limit]
