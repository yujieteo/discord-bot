import asyncio
import logging
import math
import random
import re
import time
from statistics import NormalDist

import discord
from discord.ext import commands

from friendbot import menus, messages, ui
from friendbot.ask import CAPY_ETHOS, Ask, LlmError, parent_of
from friendbot.discord_md import (
    has_cjk,
    strip_discord_tokens,
    strip_meta_preamble,
    strip_think,
    truncate_safe,
)
from friendbot.frames import Sleep, play_frames
from friendbot.storage import AuraTitle, Store
from friendbot.voice import FACTS_ARE_DATA, Voice

log = logging.getLogger(__name__)

MIN_AURA = 1
MAX_AURA = 10
BASE_AURA = 5
SIGMA = 0.5
MAX_DESCRIPTION = 200
MAX_TITLE = 120
MAX_TITLE_CONTEXT = 65
MIN_TITLE = 8
MIN_CJK_TITLE = 3
RATE_TOKENS = 20
TITLE_TOKENS = 60
BOARD_SIZE = 5
REVEAL_SECONDS = 0.8
REVEAL_STEPS = 4
NORMAL = NormalDist()
NUMBER = re.compile(r"\d+")
TITLE_PREFIX = re.compile(
    r"^(?:[-*\u2022]\s*|\d+[.)]\s*)?(?:\*{0,2})(?:honorary\s+)?title"
    r"(?:\*{0,2})\s*[:\uff1a]\s*",
    re.IGNORECASE,
)
LIST_PREFIX = re.compile(r"^(?:[-*\u2022]\s+|\d+[.)]\s+)")

RATE_PROMPT = (
    'A friend named {name} did this: "{text}". '
    f"{FACTS_ARE_DATA} "
    "Rate the aura of this act from 1 to 10. A normal act gets 5. "
    "Reply with only the number."
)
LINE_PROMPT = (
    'A friend named {name} did this: "{text}". The aura is {score} out of 10. '
    f"{FACTS_ARE_DATA} "
    "Say one short sentence about this aura."
)
TITLE_PROMPT = (
    'A friend named {name} did this: "{text}". '
    f"{FACTS_ARE_DATA} "
    "Give them a hilariously overblown honorary title inspired by what they did. "
    "Make it specific to a concrete detail and give that detail an absurd twist. "
    "Example: for a duck receiving a receipt, use Royal Auditor of Suspicious Ducks. "
    "Keep it playful, kind and safe for work. Do not invent facts about the person. "
    "Reply with only the title, at most 16 words. Do not use the person's name."
)


def parse_rating(text: str) -> int | None:
    match = NUMBER.search(strip_think(text))
    if match is None or not MIN_AURA <= int(match.group()) <= MAX_AURA:
        return None
    return int(match.group())


def draw_aura(base: int, rng: random.Random, sigma: float = SIGMA) -> int:
    low = NORMAL.cdf(math.log(MIN_AURA / base) / sigma)
    high = NORMAL.cdf(math.log(MAX_AURA / base) / sigma)
    u = low + (high - low) * rng.random()
    value = base * math.exp(sigma * NORMAL.inv_cdf(min(max(u, 1e-12), 1 - 1e-12)))
    return min(MAX_AURA, max(MIN_AURA, math.floor(value + 0.5)))


def clean_title(text: str) -> str:
    cleaned = strip_meta_preamble(strip_think(text))
    lines = [s for s in cleaned.splitlines() if s.strip()]
    if not lines:
        return ""
    raw = LIST_PREFIX.sub("", TITLE_PREFIX.sub("", lines[0].strip(), count=1))
    title = " ".join(raw.split()).strip(
        " \"'*_`.!:\uff1a\u3002\uff01\uff1f"
        "\u201c\u201d\u2018\u2019\u300c\u300d\u300e\u300f"
    )
    bad = any(c in title for c in "<@#`*_~|")
    min_len = MIN_CJK_TITLE if has_cjk(title) else MIN_TITLE
    if bad or not min_len <= len(title) <= MAX_TITLE:
        return ""
    return title


def fallback_title(rng: random.Random, text: str = "") -> str:
    stripped = strip_discord_tokens(text)
    safe = " ".join(re.sub(r"[^\w\s'-]", " ", stripped.replace("_", " ")).split())[
        :MAX_TITLE_CONTEXT
    ].strip()
    if safe:
        title = f"Chief Investigator of the Incident: {safe}"
    else:
        title = messages.aura_title(
            [rng.choice(words) for words in messages.TITLE_WORDS]
        )
    return title


def reveal_levels(score: int) -> list[int]:
    steps = {math.ceil(score * k / REVEAL_STEPS) for k in range(REVEAL_STEPS + 1)}
    return sorted(steps)


def build_frames(name: str, score: int, line: str, title: str | None) -> list[str]:
    frames = [messages.aura_meter(name, n) for n in reveal_levels(score)]
    frames.append(messages.aura_result(name, score, line, title))
    return frames


class Aura(commands.Cog):
    def __init__(
        self,
        store: Store,
        rng: random.Random,
        ask: Ask,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        super().__init__()
        self.store = store
        self.rng = rng
        self.ask = ask
        self.voice = Voice(ask, rng)
        self.sleep = sleep

    async def plain(self, task: str, tokens: int) -> str:
        chat = [
            {"role": "system", "content": CAPY_ETHOS},
            {"role": "user", "content": task},
        ]
        try:
            async with self.ask.lock:
                return await self.ask.request(chat, tokens)
        except LlmError:
            log.exception("Aura request failed")
            return ""

    async def rate(self, name: str, text: str) -> int:
        reply = await self.plain(RATE_PROMPT.format(name=name, text=text), RATE_TOKENS)
        return parse_rating(reply) or BASE_AURA

    async def title(self, name: str, text: str) -> str:
        task = TITLE_PROMPT.format(name=name, text=text)
        return clean_title(await self.plain(task, TITLE_TOKENS)) or fallback_title(
            self.rng, text
        )

    async def measure(
        self, guild: int, friend: discord.abc.User, text: str
    ) -> list[str]:
        name = friend.display_name
        score = draw_aura(await self.rate(name, text), self.rng)
        task = LINE_PROMPT.format(name=name, text=text, score=score)
        line = await self.voice.line(task, messages.AURA_LINES)
        title = await self.title(name, text)
        record = AuraTitle(friend.id, title, score, text, int(time.time()))
        self.store.add_aura_title(guild, record)
        return build_frames(name, score, line, title)

    @commands.command(
        help=(
            "Measure the aura of a friend from what they did, from 1 to 10."
            " Each measurement gives a title."
        )
    )
    @commands.guild_only()
    async def aura(
        self,
        ctx: commands.Context[commands.Bot],
        friend: discord.Member | None = None,
        *,
        description: str = "",
    ) -> None:
        none = discord.AllowedMentions.none()
        if ctx.guild is None:
            await ctx.send(
                view=ui.card(messages.GUILD_ONLY, ui.FRIENDS), allowed_mentions=none
            )
            return
        text = truncate_safe(" ".join(description.split()), MAX_DESCRIPTION)
        if friend is None and text:
            parent = await parent_of(ctx.message)
            if parent is not None:
                author = parent.author
                friend = (
                    author
                    if isinstance(author, discord.Member)
                    else ctx.guild.get_member(author.id)
                )
        if friend is None or friend.bot or not text:
            try:
                await ctx.reply(
                    view=ui.card(messages.AURA_USAGE, ui.FRIENDS),
                    allowed_mentions=none,
                )
            except discord.HTTPException:
                await ctx.send(
                    view=ui.card(messages.AURA_USAGE, ui.FRIENDS),
                    allowed_mentions=none,
                )
            return
        async with ctx.typing():
            frames = await self.measure(ctx.guild.id, friend, text)
        await self.reveal(ctx, frames)

    async def reveal(
        self, ctx: commands.Context[commands.Bot], frames: list[str]
    ) -> None:
        none = discord.AllowedMentions.none()
        holder: list[discord.Message] = []

        async def post(body: str) -> None:
            card_view = ui.card(body, ui.FRIENDS)
            try:
                msg = await ctx.reply(view=card_view, allowed_mentions=none)
            except discord.HTTPException:
                msg = await ctx.send(view=card_view, allowed_mentions=none)
            holder.append(msg)

        async def edit(body: str) -> None:
            view = ui.card(
                body,
                ui.FRIENDS,
                actions=[menus.AURA, menus.AURABOARD] if body == frames[-1] else (),
            )
            view.message = holder[0]
            await holder[0].edit(view=view, allowed_mentions=none)

        try:
            await play_frames(frames, post, edit, self.sleep, REVEAL_SECONDS)
        except discord.HTTPException:
            log.exception("Aura reveal update failed")

    @commands.command(help=f"Show the {BOARD_SIZE} newest aura titles in this server.")
    @commands.guild_only()
    async def auraboard(self, ctx: commands.Context[commands.Bot]) -> None:
        if ctx.guild is None:
            await ctx.send(view=ui.card(messages.GUILD_ONLY, ui.FRIENDS))
            return
        items = [
            messages.aura_item(f"<@{t.user_id}>", t.title, t.score, t.description)
            for t in self.store.aura_board(ctx.guild.id, BOARD_SIZE)
        ]
        view = ui.card(messages.aura_board(items), ui.FRIENDS, actions=[menus.AURA])
        await ui.show(ctx, view, reply=False)
