import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass

import discord
from discord.ext import commands, tasks

from friendbot import menus, messages, ui
from friendbot.limits import can_post
from friendbot.market import MIN_PRICE, START_PRICE, find_emoji, parse_count
from friendbot.storage import Bid, Ipo, Store
from friendbot.wallet import now, wallet

log = logging.getLogger(__name__)

IPO_SHARES = 100
IPO_SECONDS = 3600
LOOP_MINUTES = 1


@dataclass(frozen=True)
class Closed:
    price: float
    sold: int
    winners: int


def auction(bids: list[Bid], shares: int) -> tuple[float | None, dict[int, int]]:
    left, price = shares, None
    fills: dict[int, int] = {}
    for bid in sorted(bids, key=lambda b: (-b.price, b.id)):
        if not left:
            break
        fills[bid.id] = min(bid.count, left)
        left -= fills[bid.id]
        price = bid.price
    return price, fills


def close_ipo(store: Store, ipo: Ipo, at: int | None = None) -> Closed:
    bids = store.ipo_bids(ipo)
    found, fills = auction(bids, IPO_SHARES)
    price = START_PRICE if found is None else found
    cash: dict[int, float] = {}
    shares: dict[int, int] = {}
    for bid in bids:
        filled = fills.get(bid.id, 0)
        if bid.user not in cash:
            cash[bid.user] = wallet(store, ipo.guild, bid.user, at).cash
        refund = bid.price * bid.count - price * filled
        cash[bid.user] = round(cash[bid.user] + refund, 2)
        if filled:
            shares[bid.user] = shares.get(bid.user, 0) + filled
    store.ipo_close(ipo, price, cash, shares)
    return Closed(price, sum(fills.values()), len(shares))


def place_bid(  # noqa: PLR0913
    store: Store,
    ipo: Ipo,
    user: int,
    *,
    price: float,
    count: int,
    at: int | None = None,
) -> float | str:
    cash = wallet(store, ipo.guild, user, at).cash
    cost = round(price * count, 2)
    if cost > cash:
        return messages.bid_no_cash(cost, cash)
    left = round(cash - cost, 2)
    store.ipo_add_bid(ipo, Bid(0, user, price, count), left)
    return left


def parse_price(text: str) -> float | None:
    try:
        price = round(float(text), 2)
    except ValueError:
        return None
    return price if math.isfinite(price) and price >= MIN_PRICE else None


def news_channel(store: Store, guild: discord.Guild) -> discord.abc.Messageable | None:
    known = store.market_channel(guild.id)
    channel = guild.get_channel(known) if known is not None else None
    if not isinstance(channel, discord.abc.Messageable):
        channel = guild.system_channel
    return channel if can_post(channel) else None


class Ipos(commands.Cog):
    def __init__(self, bot: commands.Bot, store: Store) -> None:
        self.bot = bot
        self.store = store

    async def cog_load(self) -> None:
        self.ipo_loop.start()

    async def cog_unload(self) -> None:
        self.ipo_loop.cancel()

    async def post(
        self, guild: discord.Guild, text: str, actions: Sequence[ui.Action] = ()
    ) -> None:
        channel = news_channel(self.store, guild)
        if channel is None:
            return
        view = ui.card(text, ui.MARKET, actions=actions)
        try:
            view.message = await channel.send(view=view)
        except discord.HTTPException:
            log.exception("IPO post failed")

    @commands.Cog.listener()
    async def on_guild_emojis_update(
        self,
        guild: discord.Guild,
        before: list[discord.Emoji],
        after: list[discord.Emoji],
    ) -> None:
        old = {e.id for e in before}
        for emoji in after:
            if emoji.id in old:
                continue
            self.store.ipo_open(Ipo(guild.id, emoji.id, now() + IPO_SECONDS))
            text = messages.ipo_opened(str(emoji), IPO_SHARES, IPO_SECONDS // 60)
            await self.post(guild, text, [menus.bid(str(emoji))])

    @tasks.loop(minutes=LOOP_MINUTES)
    async def ipo_loop(self) -> None:
        for ipo in self.store.ipos():
            if ipo.ends > now():
                continue
            done = close_ipo(self.store, ipo)
            guild = self.bot.get_guild(ipo.guild)
            if guild is None:
                continue
            emoji = guild.get_emoji(ipo.emoji)
            name = messages.GONE_EMOJI if emoji is None else str(emoji)
            await self.post(
                guild, messages.ipo_closed(name, done.price, done.sold, done.winners)
            )

    @ipo_loop.before_loop
    async def before_ipo_loop(self) -> None:
        await self.bot.wait_until_ready()

    @commands.command(
        help="Bid in the one-hour IPO of a new server emoji:"
        " ?bid <emoji> <price> <count>."
    )
    @commands.guild_only()
    async def bid(
        self,
        ctx: commands.Context[commands.Bot],
        emoji: str = "",
        price: str = "",
        count: str = "",
    ) -> None:
        none = discord.AllowedMentions.none()
        guild = ctx.guild
        if guild is None:
            return
        found = find_emoji(guild, emoji)
        value = parse_price(price)
        number = parse_count(count)
        if found is None or value is None or number is None or number > IPO_SHARES:
            await ctx.reply(
                view=ui.card(messages.BID_USAGE, ui.MARKET), allowed_mentions=none
            )
            return
        ipos = self.store.ipos(guild.id)
        ipo = next((i for i in ipos if i.emoji == found.id), None)
        if ipo is None or ipo.ends <= now():
            await ctx.reply(
                view=ui.card(messages.IPO_NONE, ui.MARKET), allowed_mentions=none
            )
            return
        done = place_bid(self.store, ipo, ctx.author.id, price=value, count=number)
        if isinstance(done, str):
            await ctx.reply(view=ui.card(done, ui.MARKET), allowed_mentions=none)
            return
        self.store.market_set_channel(guild.id, ctx.channel.id)
        await ctx.reply(
            view=ui.card(
                messages.bid_placed(str(found), number, value, done), ui.MARKET
            ),
            allowed_mentions=none,
        )
