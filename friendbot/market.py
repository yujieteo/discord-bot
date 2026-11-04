import asyncio
import logging
import math
import random
import time
from dataclasses import dataclass

import discord
from discord.ext import commands, tasks

from friendbot import messages
from friendbot.duels import Sleep, play_frames
from friendbot.storage import Stock, Store, Trade

log = logging.getLogger(__name__)

START_PRICE = 100.0
START_COINS = 1000.0
MIN_PRICE = 1.0
DEMAND = 0.3
SIGMA = 0.05
AVERAGE_HOURS = 24
CHART_HOURS = 12
MOVERS = 5
RICHEST = 3
FRAME_STEPS = 4
FRAME_SECONDS = 1.0
LOOP_MINUTES = 5
HOUR = 3600
SPARKS = "▁▂▃▄▅▆▇█"


@dataclass(frozen=True)
class Mover:
    emoji: str
    series: list[float]
    change: float


def next_price(price: float, uses: int, average: float, noise: float) -> float:
    demand = ((uses + 1) / (average + 1)) ** DEMAND
    return max(MIN_PRICE, round(price * demand * noise, 2))


def tick(store: Store, guild: int, hour: int, rng: random.Random) -> bool:
    if store.market_last_hour(guild) == hour:
        return False
    prices: dict[int, float] = {}
    for stock in store.market_stocks(guild).values():
        history = store.market_history(guild, stock.emoji, AVERAGE_HOURS)
        average = sum(t.uses for t in history) / len(history) if history else 0.0
        noise = rng.lognormvariate(0, SIGMA)
        prices[stock.emoji] = next_price(stock.price, stock.uses, average, noise)
    store.market_tick(guild, hour, prices)
    return True


def trade(  # noqa: PLR0913
    store: Store, guild: int, user: int, stock: Stock, count: int, *, sell: bool
) -> Trade | str:
    coins = store.market_coins(guild, user, START_COINS)
    shares = store.market_shares(guild, user).get(stock.emoji, 0)
    total = round(stock.price * count, 2)
    if sell and count > shares:
        return messages.market_no_shares(shares)
    if not sell and total > coins:
        return messages.market_no_coins(total, coins)
    sign = 1 if sell else -1
    done = Trade(stock.emoji, shares - sign * count, round(coins + sign * total, 2))
    store.market_trade(guild, user, done)
    return done


def worth(store: Store, guild: int, user: int) -> float:
    stocks = store.market_stocks(guild)
    held = store.market_shares(guild, user).items()
    value = sum(stocks[e].price * n for e, n in held if e in stocks)
    return round(store.market_coins(guild, user, START_COINS) + value, 2)


def spark(series: list[float]) -> str:
    low, high = min(series), max(series)
    if high == low:
        return SPARKS[3] * len(series)
    top = len(SPARKS) - 1
    return "".join(SPARKS[round((p - low) / (high - low) * top)] for p in series)


def movers(store: Store, guild: int, names: dict[int, str]) -> list[Mover]:
    found: list[Mover] = []
    for stock in store.market_stocks(guild).values():
        if stock.emoji not in names:
            continue
        series = [
            t.price for t in store.market_history(guild, stock.emoji, CHART_HOURS)
        ]
        if not series or series[-1] != stock.price:
            series.append(stock.price)
        change = series[-1] / series[-2] - 1 if len(series) > 1 else 0.0
        found.append(Mover(names[stock.emoji], series, change))
    found.sort(key=lambda m: (-abs(m.change), -m.series[-1]))
    return found[:MOVERS]


def chart_line(mover: Mover, points: int) -> str:
    shown = mover.series[: max(1, points)]
    return messages.market_line(
        mover.emoji, spark(shown), mover.series[-1], mover.change
    )


def market_frames(found: list[Mover], rich: list[str]) -> list[str]:
    longest = max((len(m.series) for m in found), default=1)
    frames: list[str] = []
    for step in range(1, FRAME_STEPS + 1):
        points = math.ceil(longest * step / FRAME_STEPS)
        lines = [chart_line(m, points - longest + len(m.series)) for m in found]
        frames.append(messages.market_board(lines, None))
    frames[-1] = messages.market_board(
        [chart_line(m, len(m.series)) for m in found], rich
    )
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
        ids = [e.id for e in guild.emojis]
        self.store.market_add_stocks(guild.id, ids, START_PRICE)

    @tasks.loop(minutes=LOOP_MINUTES)
    async def market_loop(self) -> None:
        hour = int(time.time()) // HOUR
        for guild in self.bot.guilds:
            self.sync(guild)
            tick(self.store, guild.id, hour, self.rng)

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

    async def run_trade(
        self, ctx: commands.Context[commands.Bot], emoji: str, count: str, *, sell: bool
    ) -> None:
        none = discord.AllowedMentions.none()
        guild = ctx.guild
        if guild is None:
            return
        found = find_emoji(guild, emoji)
        number = parse_count(count)
        if found is None or number is None:
            await ctx.reply(messages.MARKET_USAGE, allowed_mentions=none)
            return
        self.sync(guild)
        stock = self.store.market_stocks(guild.id)[found.id]
        done = trade(self.store, guild.id, ctx.author.id, stock, number, sell=sell)
        if isinstance(done, str):
            await ctx.reply(done, allowed_mentions=none)
            return
        text = messages.market_trade(
            str(found), number, stock.price, done.coins, sell=sell
        )
        await ctx.reply(text, allowed_mentions=none)

    @commands.command(help="Buy fake shares of a server emoji: ?buy <emoji> <count>.")
    @commands.guild_only()
    async def buy(
        self, ctx: commands.Context[commands.Bot], emoji: str = "", count: str = ""
    ) -> None:
        await self.run_trade(ctx, emoji, count, sell=False)

    @commands.command(help="Sell fake shares of a server emoji: ?sell <emoji> <count>.")
    @commands.guild_only()
    async def sell(
        self, ctx: commands.Context[commands.Bot], emoji: str = "", count: str = ""
    ) -> None:
        await self.run_trade(ctx, emoji, count, sell=True)

    @commands.command(help="Show the coins, shares, value and profit of a friend.")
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
            await ctx.reply(messages.MARKET_BOT, allowed_mentions=none)
            return
        self.sync(guild)
        names = {e.id: str(e) for e in guild.emojis}
        stocks = self.store.market_stocks(guild.id)
        items = [
            messages.portfolio_item(
                names.get(e, messages.GONE_EMOJI), n, stocks[e].price
            )
            for e, n in self.store.market_shares(guild.id, who.id).items()
            if e in stocks
        ]
        total = worth(self.store, guild.id, who.id)
        coins = self.store.market_coins(guild.id, who.id, START_COINS)
        text = messages.portfolio(
            who.display_name, items, coins, total, total - START_COINS
        )
        await ctx.reply(text, allowed_mentions=none)

    @commands.command(help="Show the top emoji movers, a price chart and the richest.")
    @commands.guild_only()
    async def market(self, ctx: commands.Context[commands.Bot]) -> None:
        none = discord.AllowedMentions.none()
        guild = ctx.guild
        if guild is None:
            return
        if not guild.emojis:
            await ctx.reply(messages.MARKET_EMPTY, allowed_mentions=none)
            return
        self.sync(guild)
        found = movers(self.store, guild.id, {e.id: str(e) for e in guild.emojis})
        ranked = sorted(
            (worth(self.store, guild.id, u), u)
            for u in self.store.market_traders(guild.id)
        )[::-1][:RICHEST]
        rich = [
            messages.rich_item(rank, f"<@{user}>", coins)
            for rank, (coins, user) in enumerate(ranked, 1)
        ]
        holder: list[discord.Message] = []

        async def post(body: str) -> None:
            holder.append(await ctx.reply(body, allowed_mentions=none))

        async def edit(body: str) -> None:
            await holder[0].edit(content=body, allowed_mentions=none)

        try:
            await play_frames(
                market_frames(found, rich), post, edit, self.sleep, FRAME_SECONDS
            )
        except discord.HTTPException:
            log.exception("Market chart update failed")
