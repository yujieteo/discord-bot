import logging
import math
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, cast

import aiohttp
import discord
from discord.ext import commands, tasks

from friendbot import menus, messages, ui
from friendbot.storage import Bet, Store
from friendbot.wallet import wallet

log = logging.getLogger(__name__)

API = "https://api.elections.kalshi.com/trade-api/v2"
TIMEOUT_SECONDS = 20
SERIES_SECONDS = 6 * 3600
MARKET_SECONDS = 60
FOUND_SERIES = 8
FOUND_MARKETS = 5
LOOP_MINUTES = 5
SIDES = ("yes", "no")
OPEN = frozenset({"active", "open"})
DONE = frozenset({"settled", "finalized"})
NOT_FOUND = 404
TICKER = re.compile(r"[A-Z0-9._-]{1,80}")

Json = dict[str, Any]
Fetch = Callable[[str, dict[str, str]], Awaitable[Json | None]]


class KalshiDownError(Exception):
    pass


@dataclass(frozen=True)
class Series:
    ticker: str
    text: str


@dataclass(frozen=True)
class Market:
    ticker: str
    label: str
    status: str
    result: str
    asks: tuple[float, float]
    bids: tuple[float, float]

    @property
    def is_open(self) -> bool:
        return self.status in OPEN

    @property
    def is_settled(self) -> bool:
        return self.status in DONE and bool(self.result)

    def ask(self, side: str) -> float:
        return self.asks[SIDES.index(side)]

    def bid(self, side: str) -> float:
        return self.bids[SIDES.index(side)]


def dollars(data: Json, key: str) -> float:
    try:
        return float(data.get(key) or 0)
    except (TypeError, ValueError):
        return 0.0


def parse_market(data: Json) -> Market:
    title = str(data.get("title") or "")
    sub = str(data.get("yes_sub_title") or "")
    label = f"{title}: {sub}" if sub and sub not in title else title
    return Market(
        str(data.get("ticker") or ""),
        label,
        str(data.get("status") or ""),
        str(data.get("result") or "").lower(),
        (dollars(data, "yes_ask_dollars"), dollars(data, "no_ask_dollars")),
        (dollars(data, "yes_bid_dollars"), dollars(data, "no_bid_dollars")),
    )


async def http_get(path: str, params: dict[str, str]) -> Json | None:
    timeout = aiohttp.ClientTimeout(total=TIMEOUT_SECONDS)
    try:
        async with (
            aiohttp.ClientSession(timeout=timeout) as session,
            session.get(API + path, params=params) as response,
        ):
            if response.status == NOT_FOUND:
                return None
            if not response.ok:
                raise KalshiDownError(response.status)
            return cast("Json", await response.json())
    except (aiohttp.ClientError, TimeoutError, ValueError) as error:
        raise KalshiDownError(str(error)) from error


class Kalshi:
    def __init__(
        self, fetch: Fetch = http_get, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.fetch = fetch
        self.clock = clock
        self.found: tuple[float, list[Series]] | None = None
        self.cache: dict[str, tuple[float, Market | None]] = {}

    async def get(self, path: str, params: dict[str, str]) -> Json:
        data = await self.fetch(path, params)
        if data is None:
            raise KalshiDownError(path)
        return data

    async def series(self) -> list[Series]:
        if self.found and self.clock() - self.found[0] < SERIES_SECONDS:
            return self.found[1]
        data = await self.get("/series", {})
        found = [
            Series(str(item.get("ticker") or ""), str(item.get("title") or "").lower())
            for item in cast("list[Json]", data.get("series") or [])
        ]
        self.found = (self.clock(), found)
        return found

    async def search(self, words: str) -> list[Market]:
        wanted = words.lower().split()
        hits = [s for s in await self.series() if all(w in s.text for w in wanted)]
        found: list[Market] = []
        for series in hits[:FOUND_SERIES]:
            if len(found) >= FOUND_MARKETS:
                break
            params = {
                "series_ticker": series.ticker,
                "status": "open",
                "limit": str(FOUND_MARKETS),
            }
            data = await self.get("/markets", params)
            for item in cast("list[Json]", data.get("markets") or []):
                market = parse_market(item)
                self.cache[market.ticker] = (self.clock(), market)
                found.append(market)
        return found[:FOUND_MARKETS]

    async def market(self, ticker: str) -> Market | None:
        held = self.cache.get(ticker)
        if held and self.clock() - held[0] < MARKET_SECONDS:
            return held[1]
        data = await self.fetch(f"/markets/{ticker}", {})
        item = None if data is None else data.get("market")
        market = parse_market(cast("Json", item)) if isinstance(item, dict) else None
        self.cache[ticker] = (self.clock(), market)
        return market


def parse_amount(text: str) -> float | None:
    try:
        amount = float(text)
    except ValueError:
        return None
    return amount if math.isfinite(amount) and amount > 0 else None


def place_bet(  # noqa: PLR0913
    store: Store,
    guild: int,
    user: int,
    channel: int,
    market: Market,
    *,
    side: str,
    amount: float,
    at: int | None = None,
) -> Bet | str:
    price = market.ask(side)
    if not market.is_open or not 0 < price < 1:
        return messages.BET_CLOSED
    count = round(amount * 100) // round(price * 100)
    if count < 1:
        return messages.bet_too_small(price)
    cost = round(count * price, 2)
    cash = wallet(store, guild, user, at).cash
    if cost > cash:
        return messages.bet_no_cash(cost, cash)
    bet = Bet(
        0,
        guild,
        user,
        channel,
        market.ticker,
        market.label,
        side,
        count,
        price,
        market.bid(side),
    )
    store.add_bet(bet, round(cash - cost, 2))
    return bet


def settle(store: Store, bet: Bet, market: Market, at: int | None = None) -> float:
    if market.result in SIDES:
        payout = float(bet.count) if market.result == bet.side else 0.0
    else:
        payout = round(bet.count * bet.price, 2)
    cash = wallet(store, bet.guild, bet.user, at).cash
    store.close_bet(bet, round(cash + payout, 2))
    return payout


class Bets(commands.Cog):
    def __init__(self, bot: commands.Bot, store: Store, api: Kalshi) -> None:
        self.bot = bot
        self.store = store
        self.api = api
        self.positions: Callable[[int, int], list[str]] | None = None

    async def cog_load(self) -> None:
        self.bet_loop.start()

    async def cog_unload(self) -> None:
        self.bet_loop.cancel()

    async def check_bets(self) -> list[tuple[Bet, Market, float]]:
        bets = self.store.open_bets()
        done: list[tuple[Bet, Market, float]] = []
        for ticker in sorted({b.ticker for b in bets}):
            try:
                market = await self.api.market(ticker)
            except KalshiDownError:
                log.warning("Kalshi is down, bets wait")
                return done
            if market is None:
                continue
            if not market.is_settled:
                for side in SIDES:
                    self.store.mark_bets(ticker, side, market.bid(side))
                continue
            done.extend(
                (b, market, settle(self.store, b, market))
                for b in bets
                if b.ticker == ticker
            )
        return done

    @tasks.loop(minutes=LOOP_MINUTES)
    async def bet_loop(self) -> None:
        for bet, market, payout in await self.check_bets():
            channel = self.bot.get_channel(bet.channel)
            if not isinstance(channel, discord.abc.Messageable):
                continue
            text = messages.bet_result(
                f"<@{bet.user}>", bet.ticker, market.result, bet.side, payout
            )
            try:
                await channel.send(view=ui.card(text, ui.BETS))
            except discord.HTTPException:
                log.exception("Bet result post failed")

    @bet_loop.before_loop
    async def before_bet_loop(self) -> None:
        await self.bot.wait_until_ready()

    @commands.command(
        help="List open Kalshi markets that match words: ?kalshi <words>."
    )
    @commands.guild_only()
    async def kalshi(
        self, ctx: commands.Context[commands.Bot], *, words: str = ""
    ) -> None:
        none = discord.AllowedMentions.none()
        if not words.strip():
            await ctx.reply(
                view=ui.card(messages.KALSHI_USAGE, ui.BETS), allowed_mentions=none
            )
            return
        try:
            found = await self.api.search(words)
        except KalshiDownError:
            await ctx.reply(
                view=ui.card(messages.KALSHI_DOWN, ui.BETS), allowed_mentions=none
            )
            return
        items = [
            messages.kalshi_item(m.ticker, m.label, m.ask("yes"), m.ask("no"))
            for m in found
        ]
        view = ui.paged(
            messages.kalshi_list,
            items,
            ui.BETS,
            choices=[menus.bet(m.ticker, m.label) for m in found],
            pick=messages.PICK_MARKET,
        )
        await ui.show(ctx, view)

    @commands.command(
        help="Bet play CSD on a Kalshi market: ?bet <ticker> yes|no <CSD>."
    )
    @commands.guild_only()
    async def bet(
        self,
        ctx: commands.Context[commands.Bot],
        ticker: str = "",
        side: str = "",
        amount: str = "",
    ) -> None:
        none = discord.AllowedMentions.none()
        guild = ctx.guild
        value = parse_amount(amount)
        if guild is None:
            return
        ticker = ticker.upper()
        if not TICKER.fullmatch(ticker) or side.lower() not in SIDES or value is None:
            await ctx.reply(
                view=ui.card(messages.BET_USAGE, ui.BETS), allowed_mentions=none
            )
            return
        try:
            market = await self.api.market(ticker)
        except KalshiDownError:
            await ctx.reply(
                view=ui.card(messages.KALSHI_DOWN, ui.BETS), allowed_mentions=none
            )
            return
        if market is None:
            await ctx.reply(
                view=ui.card(messages.BET_UNKNOWN, ui.BETS), allowed_mentions=none
            )
            return
        done = place_bet(
            self.store,
            guild.id,
            ctx.author.id,
            ctx.channel.id,
            market,
            side=side.lower(),
            amount=value,
        )
        if isinstance(done, str):
            await ctx.reply(view=ui.card(done, ui.BETS), allowed_mentions=none)
            return
        cash = wallet(self.store, guild.id, ctx.author.id).cash
        text = messages.bet_placed(done.count, done.side, done.ticker, done.price, cash)
        await ctx.reply(view=ui.card(text, ui.BETS), allowed_mentions=none)

    @commands.command(help="Show the open Kalshi and server market bets of a friend.")
    @commands.guild_only()
    async def bets(
        self, ctx: commands.Context[commands.Bot], friend: discord.Member | None = None
    ) -> None:
        none = discord.AllowedMentions.none()
        guild = ctx.guild
        if guild is None:
            return
        who = friend or ctx.author
        if who.bot:
            await ctx.reply(
                view=ui.card(messages.MARKET_BOT, ui.BETS), allowed_mentions=none
            )
            return
        items = [
            messages.bet_item(b.ticker, b.side, b.count, b.price, b.mark)
            for b in self.store.open_bets(guild.id, who.id)
        ]
        positions = [] if self.positions is None else self.positions(guild.id, who.id)
        if positions:
            items += [messages.SERVER_MARKETS, *positions]

        def render(chunk: list[str]) -> str:
            return messages.bet_list(who.display_name, chunk)

        actions = [menus.MARKETS, menus.portfolio(who.id)]
        await ui.show(ctx, ui.paged(render, items, ui.BETS, actions=actions))
