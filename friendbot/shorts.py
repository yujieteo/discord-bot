import logging
from dataclasses import dataclass

import discord
from discord.ext import commands

from friendbot import messages, ui
from friendbot.market import START_PRICE, find_stock, in_ipo, names_of, parse_count
from friendbot.storage import Short, Stock, Store
from friendbot.wallet import wallet

log = logging.getLogger(__name__)

COLLATERAL = 1.5
MAINTENANCE = 1.1


@dataclass(frozen=True)
class Cover:
    short: Short
    payout: float
    cash: float


@dataclass(frozen=True)
class Call:
    short: Short
    price: float
    payout: float


def held_short(store: Store, guild: int, user: int, emoji: int) -> Short | None:
    found = [s for s in store.market_shorts(guild, user) if s.emoji == emoji]
    return found[0] if found else None


def open_short(  # noqa: PLR0913
    store: Store,
    guild: int,
    user: int,
    channel: int,
    stock: Stock,
    *,
    count: int,
    at: int | None = None,
) -> Short | str:
    cash = wallet(store, guild, user, at).cash
    sold = round(stock.price * count, 2)
    lock = round(sold * COLLATERAL, 2)
    if lock > cash:
        return messages.short_no_cash(lock, cash)
    old = held_short(store, guild, user, stock.emoji) or Short(
        user, stock.emoji, 0, 0.0, 0.0, channel
    )
    short = Short(
        user,
        stock.emoji,
        old.count + count,
        round(old.collateral + lock, 2),
        round(old.proceeds + sold, 2),
        channel,
    )
    store.market_set_short(guild, short, round(cash - lock, 2))
    return short


def close(  # noqa: PLR0913
    store: Store,
    guild: int,
    short: Short,
    price: float,
    *,
    count: int,
    at: int | None = None,
) -> Cover:
    part = round(short.collateral * count / short.count, 2)
    sold = round(short.proceeds * count / short.count, 2)
    payout = round(part + sold - price * count, 2)
    cash = round(wallet(store, guild, short.user, at).cash + payout, 2)
    left = Short(
        short.user,
        short.emoji,
        short.count - count,
        round(short.collateral - part, 2),
        round(short.proceeds - sold, 2),
        short.channel,
    )
    store.market_set_short(guild, left, cash)
    return Cover(left, payout, cash)


def cover_short(  # noqa: PLR0913
    store: Store,
    guild: int,
    user: int,
    stock: Stock,
    *,
    count: int,
    at: int | None = None,
) -> Cover | str:
    short = held_short(store, guild, user, stock.emoji)
    if short is None or count > short.count:
        return messages.short_too_many(short.count if short else 0)
    return close(store, guild, short, stock.price, count=count, at=at)


def margin_calls(store: Store, guild: int, at: int | None = None) -> list[Call]:
    prices = {e: s.price for e, s in store.market_stocks(guild).items()}
    calls: list[Call] = []
    for short in store.market_shorts(guild):
        price = prices.get(short.emoji)
        if price is None or short.value(price) >= MAINTENANCE * price * short.count:
            continue
        done = close(store, guild, short, price, count=short.count, at=at)
        calls.append(Call(short, price, done.payout))
    return calls


class Shorts(commands.Cog):
    def __init__(self, bot: commands.Bot, store: Store) -> None:
        self.bot = bot
        self.store = store

    @commands.Cog.listener()
    async def on_market_tick(self, guild: discord.Guild) -> None:
        names = names_of(guild)
        for call in margin_calls(self.store, guild.id):
            short = call.short
            channel = self.bot.get_channel(short.channel)
            if not isinstance(channel, discord.abc.Messageable):
                continue
            text = messages.margin_call(
                f"<@{short.user}>",
                names.get(short.emoji, messages.GONE_EMOJI),
                short.count,
                call.price,
                call.payout,
            )
            try:
                await channel.send(view=ui.card(text, ui.MARKET))
            except discord.HTTPException:
                log.exception("Margin call post failed")
                continue
            self.store.market_set_channel(guild.id, short.channel)

    async def run(
        self,
        ctx: commands.Context[commands.Bot],
        emoji: str,
        count: str,
        *,
        buy_back: bool,
    ) -> None:
        none = discord.AllowedMentions.none()
        guild = ctx.guild
        if guild is None:
            return
        found = find_stock(guild, emoji)
        number = parse_count(count)
        if found is None or number is None:
            await ctx.reply(
                view=ui.card(messages.SHORT_USAGE, ui.MARKET), allowed_mentions=none
            )
            return
        if in_ipo(self.store, guild.id, found[0]):
            await ctx.reply(
                view=ui.card(messages.MARKET_IPO, ui.MARKET), allowed_mentions=none
            )
            return
        self.store.market_add_stocks(guild.id, [found[0]], START_PRICE)
        stock = self.store.market_stocks(guild.id)[found[0]]
        user, channel = ctx.author.id, ctx.channel.id
        if buy_back:
            done = cover_short(self.store, guild.id, user, stock, count=number)
            text = (
                done
                if isinstance(done, str)
                else messages.short_covered(
                    found[1], number, stock.price, done.payout, done.cash
                )
            )
        else:
            made = open_short(self.store, guild.id, user, channel, stock, count=number)
            lock = round(stock.price * number * COLLATERAL, 2)
            cash = wallet(self.store, guild.id, user).cash
            text = (
                made
                if isinstance(made, str)
                else messages.short_opened(found[1], number, stock.price, lock, cash)
            )
        self.store.market_set_channel(guild.id, channel)
        await ctx.reply(view=ui.card(text, ui.MARKET), allowed_mentions=none)

    @commands.command(
        help="Short a server emoji or the index (bet on a fall). It locks 150%"
        " of the value as collateral: ?short <emoji|index> <count>."
    )
    @commands.guild_only()
    async def short(
        self, ctx: commands.Context[commands.Bot], emoji: str = "", count: str = ""
    ) -> None:
        await self.run(ctx, emoji, count, buy_back=False)

    @commands.command(
        help="Buy back shorted shares and get the rest of the collateral:"
        " ?cover <emoji|index> <count>."
    )
    @commands.guild_only()
    async def cover(
        self, ctx: commands.Context[commands.Bot], emoji: str = "", count: str = ""
    ) -> None:
        await self.run(ctx, emoji, count, buy_back=True)
