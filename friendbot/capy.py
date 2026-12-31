import asyncio
import logging
import random
from typing import TYPE_CHECKING

import discord
from discord.ext import commands

from friendbot import menus, ui
from friendbot.ask_client import AskClient
from friendbot.ask_errors import LlmError
from friendbot.ask_text import chill
from friendbot.caprules import (
    MUSEUM_SIZE,
    faint_rolled,
    gift_hp,
)
from friendbot.capy_commands import CapyCommands
from friendbot.capy_dreams import CapyDreams
from friendbot.capy_gifts import CapyGifts
from friendbot.capy_judgement import (
    build_gift_messages,
    fallback_reaction,
    neutral_judgement,
    parse_gift,
)
from friendbot.capy_replies import CapyReplies
from friendbot.capy_scenes import CapyScenes
from friendbot.capy_types import (
    GIFT_TOKENS,
    GiftJudgement,
)
from friendbot.frames import Sleep
from friendbot.storage import Store
from friendbot.tts_presets import in_voice_text_channel
from friendbot.voice import Voice

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

log = logging.getLogger(__name__)


class Capy(CapyDreams, CapyReplies, CapyScenes, CapyGifts, CapyCommands, commands.Cog):
    def __init__(
        self,
        bot: commands.Bot,
        store: Store,
        rng: random.Random,
        ask: AskClient,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        super().__init__()
        self.bot = bot
        self.store = store
        self.rng = rng
        self.ask = ask
        self.sleep = sleep
        self.voice = Voice(ask, rng)
        self.players: set[tuple[int, int]] = set()
        self.pictures: (
            Callable[[commands.Context[commands.Bot], str], Awaitable[None]] | None
        ) = None
        self.super_pictures: (
            Callable[[commands.Context[commands.Bot], str], Awaitable[None]] | None
        ) = None
        self.music_play: (
            Callable[[commands.Context[commands.Bot], str], Awaitable[None]] | None
        ) = None
        self.music_menu: (
            Callable[[commands.Context[commands.Bot]], Awaitable[None]] | None
        ) = None

    async def judge(
        self, gift: str, wish: str, *, use_super: bool = False
    ) -> GiftJudgement:
        chat = build_gift_messages(gift, wish)
        if use_super:
            for _ in range(2):
                reply = await self.ask.request_gemini(chat, GIFT_TOKENS)
                if reply is None:
                    break
                parsed = parse_gift(reply)
                if parsed:
                    return GiftJudgement(
                        parsed.score,
                        parsed.food,
                        parsed.wish,
                        chill(parsed.reaction),
                        used_super=True,
                    )
        async with self.ask.lock:
            for _ in range(2):
                try:
                    reply = await self.ask.request(chat, GIFT_TOKENS)
                except LlmError:
                    log.exception("Gift judge request failed")
                    return neutral_judgement(fallback_reaction(gift, self.rng))
                parsed = parse_gift(reply)
                if parsed:
                    return GiftJudgement(
                        parsed.score,
                        parsed.food,
                        parsed.wish,
                        chill(parsed.reaction),
                        used_super=False,
                    )
        return neutral_judgement(fallback_reaction(gift, self.rng))

    def gift_change(self, judgement: GiftJudgement, number: int) -> int:
        return gift_hp(
            judgement.score,
            food=judgement.food,
            wish=judgement.wish,
            number=number,
            rng=self.rng,
        )

    def gift_fainted(self, change: int, guild: int, now: int) -> bool:
        return faint_rolled(change, self.rng.random()) and self.store.capy_may_faint(
            guild, now
        )

    @commands.command(
        brief="Start a fictional three-step Capy project.",
        help=(
            "Start a fictional three-step Capy project: `?capyproject start pip` "
            "(or `status`, `finish`, `stop`, `restart`).\n"
            "Gifts, granted wishes, and museum scenes mark one step each — "
            "no timer or penalty."
        ),
    )
    async def capyproject(
        self,
        ctx: commands.Context[commands.Bot],
        action: str = "status",
        *,
        capy: str = "grandpa",
    ) -> None:
        await self.show_project(ctx, action, capy=capy)

    @commands.command(
        brief="Play a quick Capy minigame or play music in VC.",
        help=(
            "Play a short game with Capy (`?play` or `?play capy`), or play music "
            "in VC (`?play <song or URL>`)."
        ),
    )
    @commands.guild_only()
    async def play(
        self, ctx: commands.Context[commands.Bot], *, query: str = ""
    ) -> None:
        cleaned = query.strip()
        if cleaned.casefold() == "capy":
            await self.play_game(ctx)
            return
        if cleaned and self.music_play is not None:
            await self.music_play(ctx, query)
            return
        if not cleaned and self.music_play is not None:
            author_voice = getattr(ctx.author, "voice", None)
            in_vc = getattr(author_voice, "channel", None) is not None
            bot_vc = (
                getattr(ctx.guild, "voice_client", None)
                if ctx.guild is not None
                else None
            )
            is_conn = getattr(bot_vc, "is_connected", None)
            bot_in_vc = bool(callable(is_conn) and is_conn())
            if in_vc or bot_in_vc or in_voice_text_channel(ctx):
                if self.music_menu is not None:
                    await self.music_menu(ctx)
                    return
                await self.show_play_menu(ctx)
                return
        await self.play_game(ctx)

    @commands.command(help=f"Show the {MUSEUM_SIZE} funniest gifts in the capy museum.")
    @commands.guild_only()
    async def museum(self, ctx: commands.Context[commands.Bot]) -> None:
        await self.show_museum(ctx)

    @commands.command(help="Show what capy wants now.")
    @commands.guild_only()
    async def wants(self, ctx: commands.Context[commands.Bot]) -> None:
        await self.show_wants(ctx)

    @commands.command(
        help="Show the capy HP, level, XP, mood, top feeders and top killers."
    )
    @commands.guild_only()
    async def capy(self, ctx: commands.Context[commands.Bot]) -> None:
        await self.show_capy(ctx)

    @commands.command(
        help=(
            "Give capy a gift for HP and XP. Quick gifts from different friends"
            " build a combo."
        )
    )
    @commands.guild_only()
    async def givecapy(
        self, ctx: commands.Context[commands.Bot], *, gift: str = ""
    ) -> None:
        check = getattr(self.ask, "use_super_default", None)
        use_super = bool(check(ctx)) if callable(check) else False
        await self.give_gift(ctx, gift, use_super=use_super)

    async def super_givecapy(
        self, ctx: commands.Context[commands.Bot], gift: str = ""
    ) -> None:
        await self.give_gift(ctx, gift, use_super=True)

    @commands.command(help="Give a gift inspired by a museum scene.")
    @commands.guild_only()
    async def remix(
        self, ctx: commands.Context[commands.Bot], scene_id: int, *, gift: str = ""
    ) -> None:
        check = getattr(self.ask, "use_super_default", None)
        use_super = bool(check(ctx)) if callable(check) else False
        await self.give_remix(ctx, scene_id, gift=gift, use_super=use_super)

    async def super_remix(
        self, ctx: commands.Context[commands.Bot], raw: str = ""
    ) -> None:
        parts = raw.strip().split(None, 1)
        if not parts or not parts[0].isdigit():
            try:
                await ui.show(
                    ctx,
                    ui.card(
                        "🎨 Remix a museum scene with `?remix <scene number> <gift>`. "
                        "Use `?museum` to see scene numbers.",
                        ui.CAPY,
                        actions=[menus.MUSEUM, menus.REMIX],
                    ),
                )
            except discord.HTTPException:
                log.warning("Could not send super remix usage card", exc_info=True)
            return
        scene_id = int(parts[0])
        gift = parts[1] if len(parts) > 1 else ""
        await self.give_remix(ctx, scene_id, gift=gift, use_super=True)
