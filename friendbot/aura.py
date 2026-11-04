import asyncio
import logging
import math
import random
import re
import time
from statistics import NormalDist

import discord
from discord.ext import commands

from friendbot import messages, ui
from friendbot.ask import Ask, LlmError
from friendbot.court import THINK_PATTERN
from friendbot.frames import Sleep, play_frames
from friendbot.storage import AuraTitle, Store
from friendbot.voice import FACTS_ARE_DATA, Voice

log = logging.getLogger(__name__)

MIN_AURA = 1
MAX_AURA = 10
BASE_AURA = 5
TITLE_AURA = 9
SIGMA = 0.5
MAX_DESCRIPTION = 200
MAX_TITLE = 120
MIN_TITLE = 8
RATE_TOKENS = 20
TITLE_TOKENS = 60
BOARD_SIZE = 5
REVEAL_SECONDS = 0.8
REVEAL_STEPS = 4
NORMAL = NormalDist()
NUMBER = re.compile(r"\d+")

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
    "Give {name} a grand title from this act. Example: "
    "Oily Sovereign of the Eternal Lubrication, "
    "Champion of the Ever-Lubricated Throne. "
    "Reply with only the title, in at most 16 words. Do not use the name."
)


def parse_rating(text: str) -> int | None:
    match = NUMBER.search(THINK_PATTERN.sub("", text))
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
    lines = [s for s in THINK_PATTERN.sub("", text).splitlines() if s.strip()]
    if not lines:
        return ""
    title = " ".join(lines[0].split()).strip(" \"'*_`.!:")
    if title.lower().startswith("title:"):
        title = title[6:].strip(" \"'*_`")
    bad = any(c in title for c in "<@#`*_~|")
    if bad or not MIN_TITLE <= len(title) <= MAX_TITLE:
        return ""
    return title


def fallback_title(rng: random.Random) -> str:
    return messages.aura_title([rng.choice(words) for words in messages.TITLE_WORDS])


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
        self.store = store
        self.rng = rng
        self.ask = ask
        self.voice = Voice(ask, rng)
        self.sleep = sleep

    async def plain(self, task: str, tokens: int) -> str:
        chat = [{"role": "user", "content": task}]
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
            self.rng
        )

    async def measure(
        self, guild: int, friend: discord.abc.User, text: str
    ) -> list[str]:
        name = friend.display_name
        score = draw_aura(await self.rate(name, text), self.rng)
        task = LINE_PROMPT.format(name=name, text=text, score=score)
        line = await self.voice.line(task, messages.AURA_LINES)
        title = None
        if score >= TITLE_AURA:
            title = await self.title(name, text)
            record = AuraTitle(friend.id, title, score, text, int(time.time()))
            self.store.add_aura_title(guild, record)
        return build_frames(name, score, line, title)

    @commands.command(
        help=(
            "Measure the aura of a friend from what they did, from 1 to 10."
            " A 9 or 10 gives a title."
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
        text = " ".join(description.split())[:MAX_DESCRIPTION]
        if friend is None or friend.bot or not text or ctx.guild is None:
            await ctx.reply(
                view=ui.card(messages.AURA_USAGE, ui.FRIENDS), allowed_mentions=none
            )
            return
        async with ctx.typing():
            frames = await self.measure(ctx.guild.id, friend, text)
        holder: list[discord.Message] = []

        async def post(body: str) -> None:
            holder.append(
                await ctx.reply(view=ui.card(body, ui.FRIENDS), allowed_mentions=none)
            )

        async def edit(body: str) -> None:
            await holder[0].edit(view=ui.card(body, ui.FRIENDS), allowed_mentions=none)

        try:
            await play_frames(frames, post, edit, self.sleep, REVEAL_SECONDS)
        except discord.HTTPException:
            log.exception("Aura reveal update failed")

    @commands.command(help="Show the 5 newest aura titles in this server.")
    @commands.guild_only()
    async def auraboard(self, ctx: commands.Context[commands.Bot]) -> None:
        if ctx.guild is None:
            return
        items = [
            messages.aura_item(f"<@{t.user_id}>", t.title, t.score, t.description)
            for t in self.store.aura_board(ctx.guild.id, BOARD_SIZE)
        ]
        await ctx.send(
            view=ui.card(messages.aura_board(items), ui.FRIENDS),
            allowed_mentions=discord.AllowedMentions.none(),
        )
