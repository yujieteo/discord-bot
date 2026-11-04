import asyncio
import logging
import math
import random
import re
from collections import Counter
from dataclasses import dataclass

import discord
from discord.ext import commands, tasks

from friendbot import menus, messages, ui
from friendbot.duels import Sleep, play_frames
from friendbot.fines import record_reaction
from friendbot.storage import Event, Stock, Store
from friendbot.wallet import now, richest, wallet, worth

log = logging.getLogger(__name__)

START_PRICE = 100.0
MIN_PRICE = 1.0
MAX_PRICE = 1e15
DEMAND = 3.0
PUMP_MIN_RISE = 1.25
MESSAGE_USES = 5
PRICE_DIGITS = 4
EMOJI_TAG = re.compile(r"<a?:\w+:(\d+)>")
TICK_SECONDS = 60
WINDOW_TICKS = 15
YEAR_SECONDS = 365 * 24 * 3600
DRIFT = 0.07
VOLATILITY = 0.16
PUMP_HOUR = 0.005
RUG_HOUR = 0.005
PUMP_RISE = (1.5, 4.0)
RUG_FALL = (0.80, 0.95)
INDEX_ID = 0
INDEX_WORD = "index"
FLOAT_SHARES = 1000
AVERAGE_TICKS = 24 * 3600 // TICK_SECONDS
CHART_TICKS = 16
EVENT_SECONDS = 24 * 3600
EVENTS_SHOWN = 3
MOVERS = 5
RICHEST = 3
FORBES = 100
FRAME_STEPS = 4
FRAME_SECONDS = 1.0
LOOP_MINUTES = 1
SPARKS = "▁▂▃▄▅▆▇█"


@dataclass(frozen=True)
class Mover:
    emoji: str
    series: list[float]
    change: float


@dataclass(frozen=True)
class Trade:
    emoji: int
    shares: int
    cash: float


def next_price(price: float, uses: int, average: float, noise: float) -> float:
    demand = ((uses + 1) / (average + 1)) ** (DEMAND / WINDOW_TICKS)
    new = price * demand * noise
    if uses > average:
        rise = PUMP_MIN_RISE ** (1 / WINDOW_TICKS)
        new = max(price * demand * max(noise, 1.0), price * rise)
    return clamp(new)


def clamp(price: float) -> float:
    return min(MAX_PRICE, max(MIN_PRICE, round(price, PRICE_DIGITS)))


def message_uses(text: str, emojis: set[int]) -> Counter[int]:
    found = [int(tag) for tag in EMOJI_TAG.findall(text)]
    return Counter([emoji for emoji in found if emoji in emojis][:MESSAGE_USES])


def noise(rng: random.Random) -> float:
    step = TICK_SECONDS / YEAR_SECONDS
    drift = (DRIFT - VOLATILITY**2 / 2) * step
    return math.exp(drift + VOLATILITY * math.sqrt(step) * rng.gauss())


def chance(per_hour: float) -> float:
    return 1 - (1 - per_hour) ** (TICK_SECONDS / 3600)


def shock(rng: random.Random) -> float | None:
    roll = rng.random()
    if roll < chance(PUMP_HOUR):
        return rng.uniform(*PUMP_RISE)
    if roll < chance(PUMP_HOUR) + chance(RUG_HOUR):
        return 1 - rng.uniform(*RUG_FALL)
    return None


def index_price(
    old: dict[int, float], new: dict[int, float], held: dict[int, int], index: float
) -> float:
    caps = {e: p * (FLOAT_SHARES + held.get(e, 0)) for e, p in old.items()}
    total = sum(caps.values())
    if not total:
        return index
    moved = sum(cap * new[e] / old[e] for e, cap in caps.items())
    return clamp(index * moved / total)


def window_uses(
    store: Store, guild: int, stock: Stock, number: int
) -> tuple[int, float]:
    total, rows = store.market_uses(guild, stock.emoji, number - AVERAGE_TICKS)
    recent, _ = store.market_uses(guild, stock.emoji, number - WINDOW_TICKS + 1)
    average = total * WINDOW_TICKS / max(rows, WINDOW_TICKS)
    return stock.uses + recent, average


def margin_due(last: int | None, number: int) -> bool:
    return last is None or last // WINDOW_TICKS != number // WINDOW_TICKS


def tick(store: Store, guild: int, number: int, rng: random.Random) -> bool:
    if store.market_last_tick(guild) == number:
        return False
    store.market_add_stocks(guild, [INDEX_ID], START_PRICE)
    stocks = store.market_stocks(guild)
    index = stocks.pop(INDEX_ID).price
    old = {e: s.price for e, s in stocks.items()}
    prices: dict[int, float] = {}
    for stock in stocks.values():
        uses, average = window_uses(store, guild, stock, number)
        price = next_price(stock.price, uses, average, noise(rng))
        jump = shock(rng)
        if jump is not None:
            price = clamp(price * jump)
            event = Event(stock.emoji, price / stock.price - 1, number * TICK_SECONDS)
            store.market_add_event(guild, event)
        prices[stock.emoji] = price
    prices[INDEX_ID] = index_price(old, prices, store.market_held(guild), index)
    store.market_tick(guild, number, prices, since=number - AVERAGE_TICKS + 1)
    return True


def trade(  # noqa: PLR0913
    store: Store,
    guild: int,
    user: int,
    stock: Stock,
    count: int,
    *,
    sell: bool,
    at: int | None = None,
) -> Trade | str:
    cash = wallet(store, guild, user, at).cash
    shares = store.market_shares(guild, user).get(stock.emoji, 0)
    total = round(stock.price * count, 2)
    if sell and count > shares:
        return messages.market_no_shares(shares)
    if not sell and total > cash:
        return messages.market_no_cash(total, cash)
    sign = 1 if sell else -1
    done = Trade(stock.emoji, shares - sign * count, round(cash + sign * total, 2))
    store.market_trade(guild, user, done.emoji, done.shares, done.cash)
    if not sell:
        when = now() if at is None else at
        store.market_add_buy(
            guild, user, stock.emoji, count=count, price=stock.price, at=when
        )
    return done


def spark(series: list[float]) -> str:
    low, high = min(series), max(series)
    if high == low:
        return SPARKS[3] * len(series)
    top = len(SPARKS) - 1
    return "".join(SPARKS[round((p - low) / (high - low) * top)] for p in series)


def mover(store: Store, guild: int, stock: Stock, name: str) -> Mover:
    series = [t.price for t in store.market_history(guild, stock.emoji, CHART_TICKS)]
    if not series or series[-1] != stock.price:
        series.append(stock.price)
    change = series[-1] / series[-2] - 1 if len(series) > 1 else 0.0
    return Mover(name, series, change)


def movers(store: Store, guild: int, names: dict[int, str]) -> list[Mover]:
    stocks = store.market_stocks(guild).values()
    found = [mover(store, guild, s, names[s.emoji]) for s in stocks if s.emoji in names]
    found.sort(key=lambda m: (-abs(m.change), -m.series[-1]))
    return found[:MOVERS]


def index_mover(store: Store, guild: int) -> Mover:
    store.market_add_stocks(guild, [INDEX_ID], START_PRICE)
    stock = store.market_stocks(guild)[INDEX_ID]
    return mover(store, guild, stock, messages.INDEX_NAME)


def event_lines(store: Store, guild: int, names: dict[int, str], at: int) -> list[str]:
    found = store.market_events(guild, at - EVENT_SECONDS, EVENTS_SHOWN)
    return [
        messages.market_event(names[e.emoji], e.change)
        for e in found
        if e.emoji in names
    ]


def chart_line(mover: Mover, points: int) -> str:
    shown = mover.series[: max(1, points)]
    return messages.market_line(
        mover.emoji, spark(shown), mover.series[-1], mover.change
    )


def market_frames(
    index: Mover, found: list[Mover], events: list[str], rich: list[str]
) -> list[str]:
    every = [index, *found]
    longest = max(len(m.series) for m in every)
    frames: list[str] = []
    for step in range(1, FRAME_STEPS + 1):
        points = math.ceil(longest * step / FRAME_STEPS)
        lines = [chart_line(m, points - longest + len(m.series)) for m in every]
        frames.append(messages.market_board(lines[0], lines[1:], None))
    lines = [chart_line(m, len(m.series)) for m in every]
    frames[-1] = messages.market_board(lines[0], lines[1:], (events, rich))
    return frames


def parse_count(text: str) -> int | None:
    try:
        count = int(text)
    except ValueError:
        return None
    return count if count > 0 else None


def find_emoji(guild: discord.Guild, text: str) -> discord.Emoji | None:
    partial = discord.PartialEmoji.from_str(text.strip())
    for emoji in guild.emojis:
        if partial.id is not None and emoji.id == partial.id:
            return emoji
        if partial.id is None and emoji.name == partial.name.strip(":"):
            return emoji
    return None


def find_stock(guild: discord.Guild, text: str) -> tuple[int, str] | None:
    if text.strip().lower() == INDEX_WORD:
        return INDEX_ID, messages.INDEX_NAME
    found = find_emoji(guild, text)
    return None if found is None else (found.id, str(found))


def in_ipo(store: Store, guild: int, emoji: int) -> bool:
    return any(i.emoji == emoji for i in store.ipos(guild))


def names_of(guild: discord.Guild) -> dict[int, str]:
    return {INDEX_ID: messages.INDEX_NAME} | {e.id: str(e) for e in guild.emojis}


class Market(commands.Cog):
    def __init__(
        self,
        bot: commands.Bot,
        store: Store,
        rng: random.Random,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        self.bot = bot
        self.store = store
        self.rng = rng
        self.sleep = sleep

    async def cog_load(self) -> None:
        self.market_loop.start()

    async def cog_unload(self) -> None:
        self.market_loop.cancel()

    def sync(self, guild: discord.Guild) -> None:
        ids = [INDEX_ID, *(e.id for e in guild.emojis)]
        self.store.market_add_stocks(guild.id, ids, START_PRICE)

    @tasks.loop(minutes=LOOP_MINUTES)
    async def market_loop(self) -> None:
        number = now() // TICK_SECONDS
        for guild in self.bot.guilds:
            self.sync(guild)
            due = margin_due(self.store.market_last_tick(guild.id), number)
            if tick(self.store, guild.id, number, self.rng) and due:
                self.bot.dispatch("market_tick", guild)

    @market_loop.before_loop
    async def before_market_loop(self) -> None:
        await self.bot.wait_until_ready()

    @commands.Cog.listener()
    async def on_raw_reaction_add(
        self, payload: discord.RawReactionActionEvent
    ) -> None:
        member = payload.member
        if payload.guild_id is None or payload.emoji.id is None:
            return
        if member is not None and member.bot:
            return
        guild = self.bot.get_guild(payload.guild_id)
        if guild is None or payload.emoji.id not in {e.id for e in guild.emojis}:
            return
        self.store.market_add_stocks(guild.id, [payload.emoji.id], START_PRICE)
        self.store.market_use(guild.id, payload.emoji.id)
        record_reaction(self.store, guild.id, payload.user_id, payload.emoji.id, now())

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message) -> None:
        guild = message.guild
        if guild is None or message.author.bot or not EMOJI_TAG.search(message.content):
            return
        uses = message_uses(message.content, {e.id for e in guild.emojis})
        if not uses:
            return
        self.store.market_add_stocks(guild.id, list(uses), START_PRICE)
        for emoji, count in uses.items():
            self.store.market_use(guild.id, emoji, count)

    async def run_trade(
        self, ctx: commands.Context[commands.Bot], emoji: str, count: str, *, sell: bool
    ) -> None:
        none = discord.AllowedMentions.none()
        guild = ctx.guild
        if guild is None:
            return
        found = find_stock(guild, emoji)
        number = parse_count(count)
        if found is None or number is None:
            await ctx.reply(
                view=ui.card(messages.MARKET_USAGE, ui.MARKET), allowed_mentions=none
            )
            return
        if in_ipo(self.store, guild.id, found[0]):
            await ctx.reply(
                view=ui.card(messages.MARKET_IPO, ui.MARKET), allowed_mentions=none
            )
            return
        self.sync(guild)
        stock = self.store.market_stocks(guild.id)[found[0]]
        done = trade(self.store, guild.id, ctx.author.id, stock, number, sell=sell)
        if isinstance(done, str):
            await ctx.reply(view=ui.card(done, ui.MARKET), allowed_mentions=none)
            return
        text = messages.market_trade(
            found[1], number, stock.price, done.cash, sell=sell
        )
        self.store.market_set_channel(guild.id, ctx.channel.id)
        await ctx.reply(view=ui.card(text, ui.MARKET), allowed_mentions=none)

    @commands.command(
        help="Buy shares of a server emoji or the index with play CSD:"
        " ?buy <emoji|index> <count>."
    )
    @commands.guild_only()
    async def buy(
        self, ctx: commands.Context[commands.Bot], emoji: str = "", count: str = ""
    ) -> None:
        await self.run_trade(ctx, emoji, count, sell=False)

    @commands.command(
        help="Sell shares of a server emoji or the index: ?sell <emoji|index> <count>."
    )
    @commands.guild_only()
    async def sell(
        self, ctx: commands.Context[commands.Bot], emoji: str = "", count: str = ""
    ) -> None:
        await self.run_trade(ctx, emoji, count, sell=True)

    @commands.command(
        help="Show the CSD, shares, bets, net worth and profit of a friend."
    )
    @commands.guild_only()
    async def portfolio(
        self, ctx: commands.Context[commands.Bot], friend: discord.Member | None = None
    ) -> None:
        none = discord.AllowedMentions.none()
        guild = ctx.guild
        if guild is None:
            return
        who = friend or ctx.author
        if who.bot:
            await ctx.reply(
                view=ui.card(messages.MARKET_BOT, ui.MARKET), allowed_mentions=none
            )
            return
        self.sync(guild)
        names = names_of(guild)
        stocks = self.store.market_stocks(guild.id)
        items = [
            messages.portfolio_item(
                names.get(e, messages.GONE_EMOJI), n, stocks[e].price
            )
            for e, n in self.store.market_shares(guild.id, who.id).items()
            if e in stocks
        ]
        items += [
            messages.short_item(
                names.get(s.emoji, messages.GONE_EMOJI),
                s.count,
                stocks[s.emoji].price,
                s.collateral,
                s.value(stocks[s.emoji].price),
            )
            for s in self.store.market_shorts(guild.id, who.id)
            if s.emoji in stocks
        ]
        held = worth(self.store, guild.id, who.id)

        def render(chunk: list[str]) -> str:
            return messages.portfolio(
                who.display_name,
                chunk,
                cash=held.cash,
                stocks=held.stocks,
                bets=held.bets,
                shorts=held.shorts,
                bids=held.bids,
                profit=held.profit,
            )

        actions = [menus.BUY, menus.SELL, menus.SHORT, menus.COVER, menus.bets(who.id)]
        await ui.show(ctx, ui.paged(render, items, ui.MARKET, actions=actions))

    @commands.command(help="Show the CSD Forbes 100: the 100 richest friends.")
    @commands.guild_only()
    async def forbes(self, ctx: commands.Context[commands.Bot]) -> None:
        guild = ctx.guild
        if guild is None:
            return
        items = [
            messages.rich_item(rank, f"<@{user}>", total)
            for rank, (user, total) in enumerate(
                richest(self.store, guild.id, FORBES), 1
            )
        ]
        view = ui.paged(messages.forbes_board, items, ui.MARKET)
        await ui.show(ctx, view)

    @commands.command(
        help="Show the emoji index, the top movers, pumps, rug pulls and the richest."
    )
    @commands.guild_only()
    async def market(self, ctx: commands.Context[commands.Bot]) -> None:
        none = discord.AllowedMentions.none()
        guild = ctx.guild
        if guild is None:
            return
        if not guild.emojis:
            await ctx.reply(
                view=ui.card(messages.MARKET_EMPTY, ui.MARKET), allowed_mentions=none
            )
            return
        self.sync(guild)
        names = {e.id: str(e) for e in guild.emojis}
        found = movers(self.store, guild.id, names)
        events = event_lines(self.store, guild.id, names, now())
        rich = [
            messages.rich_item(rank, f"<@{user}>", total)
            for rank, (user, total) in enumerate(
                richest(self.store, guild.id, RICHEST), 1
            )
        ]
        index = index_mover(self.store, guild.id)
        self.store.market_set_channel(guild.id, ctx.channel.id)
        frames = market_frames(index, found, events, rich)
        actions = [menus.BUY, menus.SELL, menus.PORTFOLIO, menus.FORBES]
        views = ui.frames(frames, ui.MARKET, actions)
        later = iter(views[1:])
        holder: list[discord.Message] = []

        async def post(_: str) -> None:
            holder.append(await ctx.reply(view=views[0], allowed_mentions=none))
            views[0].message = holder[0]

        async def edit(_: str) -> None:
            view = next(later)
            view.message = holder[0]
            await holder[0].edit(view=view, allowed_mentions=none)

        try:
            await play_frames(frames, post, edit, self.sleep, FRAME_SECONDS)
        except discord.HTTPException:
            log.exception("Market chart update failed")
