import time
from dataclasses import dataclass

import discord
from discord.ext import commands

from friendbot import menus, messages, ui
from friendbot.capy_context import CapyContext
from friendbot.capy_types import MAX_GIFT, GiftResult, guild_id
from friendbot.news import gift_news
from friendbot.scenes import Scene


@dataclass(frozen=True)
class GiftRequest:
    text: str
    wish: str
    name: str
    source: Scene | None
    use_super: bool = False


async def valid_gift(ctx: commands.Context[commands.Bot], gift: str) -> bool:
    if not gift:
        view = ui.card(messages.CAPY_GIFT_USAGE, ui.CAPY, actions=[menus.GIVE])
        await ui.show(ctx, view)
        return False
    if len(gift) > MAX_GIFT:
        await ctx.reply(
            view=ui.card(messages.gift_length(MAX_GIFT), ui.CAPY),
            allowed_mentions=discord.AllowedMentions.none(),
        )
        return False
    return True


async def judge_gift(
    capy: CapyContext, ctx: commands.Context[commands.Bot], request: GiftRequest
) -> GiftResult:
    gift, wish, name = request.text, request.wish, request.name
    guild = guild_id(ctx)
    judgement = await capy.judge(gift, wish, use_super=request.use_super)
    new_wish = (
        await capy.voice.next_wish(
            wish,
            messages.WISHES,
            name=name,
            gift=capy.store.capy_last_gift(guild, ctx.author.id) or gift,
        )
        if judgement.wish
        else None
    )
    return capy.apply_gift(guild, ctx.author.id, gift, judgement, new_wish=new_wish)


async def prepare_gift(
    capy: CapyContext, ctx: commands.Context[commands.Bot], request: GiftRequest
) -> tuple[GiftResult, list[str]]:
    gift, name, source = request.text, request.name, request.source
    guild = guild_id(ctx)
    result = await judge_gift(capy, ctx, request)
    result = capy.record_remix(guild, source, result)
    frames = result.frames
    if result.applied and source is not None:
        frames[-1] += f"\nInspired by museum scene #{source.id}."
    if result.applied:
        news = gift_news(name, gift, result.change, fainted=result.fainted)
        capy.store.add_news(guild, int(time.time()), news)
    if result.fainted:
        words = await capy.voice.last_words(gift, name, messages.LAST_WORDS)
        frames[-1] += "\n" + messages.last_words(words)
    return result, frames
