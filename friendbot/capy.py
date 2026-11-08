import asyncio
import logging
import random
import time
from datetime import datetime
from typing import TYPE_CHECKING, override

import discord
from discord.ext import commands, tasks

from friendbot import messages, ui
from friendbot.ask import (
    Ask,
    LlmError,
    chill,
    continuation,
)
from friendbot.caprules import (
    MAX_SCORE,
    chat_due,
    faint_rolled,
    gift_hp,
)
from friendbot.capy_commands import CapyCommands
from friendbot.capy_dreams import CapyDreams
from friendbot.capy_gifts import CapyGifts
from friendbot.capy_judgement import (
    FOOD_PATTERN,
    GIFT_PROMPT,
    REACTION_PATTERN,
    REACTION_RETRY,
    SCORE_PATTERN,
    WISH_PATTERN,
    build_gift_messages,
    fallback_reaction,
    neutral_judgement,
    parse_gift,
    pick_wish,
)
from friendbot.capy_replies import CapyReplies
from friendbot.capy_scenes import CapyScenes
from friendbot.capy_text import (
    asleep_text,
    dream_frames,
    dream_parts,
    friend_lines,
    gift_text,
    minutes_left,
    snapshot,
    status_prompt,
    summary,
    xp_text,
)
from friendbot.capy_types import (
    BEG_MINUTES,
    DREAM_FRAME_SECONDS,
    DREAM_MUSEUM,
    GIFT_TOKENS,
    HUNGRY_HP,
    MAX_GAME_ANSWERS,
    MAX_GIFT,
    MUSEUM_SIZE,
    RECENT_EVENTS,
    TOP_FEEDERS,
    TOP_KILLERS,
    GiftJudgement,
    GiftResult,
    Snapshot,
    gift_actions,
    guild_id,
)
from friendbot.engagement import is_closing
from friendbot.frames import Sleep, play_frames
from friendbot.limits import can_post
from friendbot.lint import Report, describe, polish
from friendbot.storage import Store
from friendbot.voice import Voice

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

log = logging.getLogger(__name__)

__all__ = [
    "BEG_MINUTES",
    "DREAM_FRAME_SECONDS",
    "DREAM_MUSEUM",
    "FOOD_PATTERN",
    "GIFT_PROMPT",
    "GIFT_TOKENS",
    "HUNGRY_HP",
    "MAX_GAME_ANSWERS",
    "MAX_GIFT",
    "MUSEUM_SIZE",
    "REACTION_PATTERN",
    "REACTION_RETRY",
    "RECENT_EVENTS",
    "SCORE_PATTERN",
    "TOP_FEEDERS",
    "TOP_KILLERS",
    "WISH_PATTERN",
    "Capy",
    "GiftJudgement",
    "GiftResult",
    "Snapshot",
    "asleep_text",
    "build_gift_messages",
    "dream_frames",
    "dream_parts",
    "fallback_reaction",
    "friend_lines",
    "gift_actions",
    "gift_text",
    "guild_id",
    "minutes_left",
    "neutral_judgement",
    "parse_gift",
    "pick_wish",
    "play_frames",
    "snapshot",
    "status_prompt",
    "summary",
    "xp_text",
]


class Capy(CapyDreams, CapyReplies, CapyScenes, CapyGifts, CapyCommands, commands.Cog):
    def __init__(
        self,
        bot: commands.Bot,
        store: Store,
        rng: random.Random,
        ask: Ask,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        super().__init__()
        self.bot = bot
        assert MAX_GAME_ANSWERS > 0, "a game needs answers"
        assert TOP_FEEDERS > 0, "feeder list must be positive"
        self.store = store
        self.rng = rng
        self.ask = ask
        self.sleep = sleep
        self.voice = Voice(ask, rng)
        self.players: set[tuple[int, int]] = set()
        self.chats: dict[int, int] = {}
        self.pictures: (
            Callable[[commands.Context[commands.Bot], str], Awaitable[None]] | None
        ) = None
        assert not self.players, "no player starts in a game"
        assert not self.chats, "no chat starts recorded"

    @override
    async def cog_load(self) -> None:
        assert BEG_MINUTES > 0, "beg interval must be positive"
        assert DREAM_MUSEUM > 0, "dream picks must be positive"
        _ = self.capy_loop.start()

    @override
    async def cog_unload(self) -> None:
        assert BEG_MINUTES > 0, "beg interval must be positive"
        assert TOP_KILLERS > 0, "killer list must be positive"
        self.capy_loop.cancel()

    @tasks.loop(minutes=BEG_MINUTES)
    async def capy_loop(self) -> None:
        assert BEG_MINUTES > 0, "beg interval must be positive"
        assert MUSEUM_SIZE > 0, "museum size must be positive"
        self.store.cleanup_retirement()
        now = int(time.time())
        await self.send_begs(now)
        await self.send_dreams(now)
        await self.send_diaries(now, datetime.fromtimestamp(now).astimezone())

    @capy_loop.before_loop
    async def before_capy_loop(self) -> None:
        assert BEG_MINUTES > 0, "beg interval must be positive"
        assert RECENT_EVENTS > 0, "recent window must be positive"
        await self.bot.wait_until_ready()

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message) -> None:
        assert MAX_GIFT > 0, "gift limit must be positive"
        assert BEG_MINUTES > 0, "beg interval must be positive"
        guild = message.guild
        text = message.content.strip()
        if guild is None or message.author.bot or not text or text.startswith("?"):
            return
        if is_closing(text):
            return
        if not can_post(message.channel):
            return
        if await continuation(message, self.bot.user):
            return
        now = int(time.time())
        roll = self.rng.random()
        if self.ask.lock.locked() or not chat_due(self.chats.get(guild.id), now, roll):
            return
        self.chats[guild.id] = now
        name = message.author.display_name
        line = await self.voice.chat(name, text, ())
        if not line:
            return
        try:
            _ = await message.reply(
                view=ui.card(messages.chat_reply(line), ui.CAPY),
                allowed_mentions=discord.AllowedMentions.none(),
                mention_author=False,
            )
        except discord.HTTPException:
            log.exception("Capy chat reply failed")

    async def judge(self, gift: str, wish: str) -> GiftJudgement:
        assert GIFT_TOKENS > 0, "gift token budget must be positive"
        assert MAX_SCORE > 0, "max score must be positive"
        chat = build_gift_messages(gift, wish)
        async with self.ask.lock:
            for _ in range(2):
                try:
                    reply = await self.ask.request(chat, GIFT_TOKENS)
                except LlmError:
                    log.exception("Gift judge request failed")
                    return neutral_judgement(fallback_reaction(gift, self.rng))
                parsed = parse_gift(reply)
                if parsed:
                    return await self.polish_reaction(chat, reply, parsed)
        return neutral_judgement(fallback_reaction(gift, self.rng))

    async def polish_reaction(
        self, chat: list[dict[str, str]], reply: str, parsed: GiftJudgement
    ) -> GiftJudgement:
        assert GIFT_TOKENS > 0, "gift token budget must be positive"
        assert MAX_SCORE > 0, "max score must be positive"

        async def retry(report: Report) -> str | None:
            assert GIFT_TOKENS > 0, "gift token budget must be positive"
            assert MAX_SCORE > 0, "max score must be positive"
            again = [
                *chat,
                {"role": "assistant", "content": reply},
                {
                    "role": "user",
                    "content": REACTION_RETRY.format(findings=describe(report)),
                },
            ]
            second = parse_gift(await self.ask.request(again, GIFT_TOKENS))
            return second.reaction if second else None

        reaction = await polish(parsed.reaction, retry)
        return GiftJudgement(parsed.score, parsed.food, parsed.wish, chill(reaction))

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
        help="An optional, fictional three-step capy project: "
        "?capyproject start pip. Use status, finish, stop or restart with a name. "
        "Gifts, granted wishes and saved museum scenes mark one step each. "
        "No timer or penalty. Finish or stop at any time."
    )
    async def capyproject(
        self,
        ctx: commands.Context[commands.Bot],
        action: str = "status",
        *,
        capy: str = "grandpa",
    ) -> None:
        await self.show_project(ctx, action, capy=capy)

    @commands.command(help="Play a short game with capy.")
    @commands.guild_only()
    async def play(self, ctx: commands.Context[commands.Bot]) -> None:
        await self.play_game(ctx)

    @commands.command(help="Show the 10 funniest gifts in the capy museum.")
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
            " build a combo. Capy begs here when hungry."
        )
    )
    @commands.guild_only()
    async def givecapy(
        self, ctx: commands.Context[commands.Bot], *, gift: str = ""
    ) -> None:
        await self.give_gift(ctx, gift)

    @commands.command(help="Give a gift inspired by a museum scene.")
    @commands.guild_only()
    async def remix(
        self, ctx: commands.Context[commands.Bot], scene_id: int, *, gift: str = ""
    ) -> None:
        await self.give_remix(ctx, scene_id, gift=gift)
