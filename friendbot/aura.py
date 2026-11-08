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
from friendbot.ask import CAPY_ETHOS, Ask, LlmError
from friendbot.court import THINK_PATTERN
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
RATE_TOKENS = 20
TITLE_TOKENS = 60
BOARD_SIZE = 5
REVEAL_SECONDS = 0.8
REVEAL_STEPS = 4
MIN_REVEAL_FRAMES = 2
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
    "Give them a hilariously overblown honorary title inspired by what they did. "
    "Make it specific to a concrete detail and give that detail an absurd twist. "
    "Example: for a duck receiving a receipt, use Royal Auditor of Suspicious Ducks. "
    "Keep it playful, kind and safe for work. Do not invent facts about the person. "
    "Reply with only the title, at most 16 words. Do not use the person's name."
)


def parse_rating(text: str) -> int | None:
    assert MIN_AURA < MAX_AURA, "aura range ordered"
    match = NUMBER.search(THINK_PATTERN.sub("", text))
    if match is None or not MIN_AURA <= int(match.group()) <= MAX_AURA:
        return None
    rating = int(match.group())
    assert MIN_AURA <= rating <= MAX_AURA, "rating in range"
    return rating


def draw_aura(base: int, rng: random.Random, sigma: float = SIGMA) -> int:
    assert MIN_AURA <= base <= MAX_AURA, "base in range"
    assert sigma > 0, "sigma positive"
    low = NORMAL.cdf(math.log(MIN_AURA / base) / sigma)
    high = NORMAL.cdf(math.log(MAX_AURA / base) / sigma)
    u = low + (high - low) * rng.random()
    value = base * math.exp(sigma * NORMAL.inv_cdf(min(max(u, 1e-12), 1 - 1e-12)))
    drawn = min(MAX_AURA, max(MIN_AURA, math.floor(value + 0.5)))
    assert 0 <= u <= 1, "uniform draw in unit range"
    assert MIN_AURA <= drawn <= MAX_AURA, "aura in range"
    return drawn


def clean_title(text: str) -> str:
    lines = [s for s in THINK_PATTERN.sub("", text).splitlines() if s.strip()]
    assert MIN_TITLE < MAX_TITLE, "title range ordered"
    if not lines:
        return ""
    title = " ".join(lines[0].split()).strip(" \"'*_`.!:")
    if title.lower().startswith("title:"):
        title = title[6:].strip(" \"'*_`")
    bad = any(c in title for c in "<@#`*_~|")
    if bad or not MIN_TITLE <= len(title) <= MAX_TITLE:
        return ""
    assert MIN_TITLE <= len(title) <= MAX_TITLE, "title length in range"
    return title


def fallback_title(rng: random.Random, text: str = "") -> str:
    assert len(messages.TITLE_WORDS) > 0, "title words present"
    safe = " ".join(re.sub(r"[^\w\s'-]", " ", text.replace("_", " ")).split())[
        :MAX_TITLE_CONTEXT
    ]
    if safe:
        title = f"Chief Investigator of the Incident: {safe}"
    else:
        title = messages.aura_title(
            [rng.choice(words) for words in messages.TITLE_WORDS]
        )
    assert MIN_TITLE <= len(title) <= MAX_TITLE, "title length in range"
    assert "@" not in title, "title cannot ping"
    return title


def reveal_levels(score: int) -> list[int]:
    assert 0 <= score <= MAX_AURA, "score in range"
    steps = {math.ceil(score * k / REVEAL_STEPS) for k in range(REVEAL_STEPS + 1)}
    levels = sorted(steps)
    assert levels[-1] == score, "levels end at the score"
    assert levels[0] == 0, "levels start at zero"
    return levels


def build_frames(name: str, score: int, line: str, title: str | None) -> list[str]:
    assert 0 <= score <= MAX_AURA, "score in range"
    frames = [messages.aura_meter(name, n) for n in reveal_levels(score)]
    frames.append(messages.aura_result(name, score, line, title))
    assert len(frames) >= MIN_REVEAL_FRAMES, "meter frames and result"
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
        assert self.ask is ask, "ask stored"
        assert self.store is store, "store stored"

    async def plain(self, task: str, tokens: int) -> str:
        assert tokens > 0, "tokens positive"
        chat = [
            {"role": "system", "content": CAPY_ETHOS},
            {"role": "user", "content": task},
        ]
        assert chat[0]["role"] == "system", "ethos is in the system role"
        assert chat[-1]["role"] == "user", "task is in the user role"
        try:
            async with self.ask.lock:
                return await self.ask.request(chat, tokens)
        except LlmError:
            log.exception("Aura request failed")
            return ""

    async def rate(self, name: str, text: str) -> int:
        assert RATE_TOKENS > 0, "rate tokens positive"
        reply = await self.plain(RATE_PROMPT.format(name=name, text=text), RATE_TOKENS)
        rating = parse_rating(reply) or BASE_AURA
        assert MIN_AURA <= rating <= MAX_AURA, "rating in range"
        return rating

    async def title(self, name: str, text: str) -> str:
        assert TITLE_TOKENS > 0, "title tokens positive"
        task = TITLE_PROMPT.format(name=name, text=text)
        made = clean_title(await self.plain(task, TITLE_TOKENS)) or fallback_title(
            self.rng, text
        )
        assert made, "title not empty"
        return made

    async def measure(
        self, guild: int, friend: discord.abc.User, text: str
    ) -> list[str]:
        assert MIN_AURA < MAX_AURA, "aura range ordered"
        name = friend.display_name
        score = draw_aura(await self.rate(name, text), self.rng)
        assert MIN_AURA <= score <= MAX_AURA, "score in range"
        task = LINE_PROMPT.format(name=name, text=text, score=score)
        line = await self.voice.line(task, messages.AURA_LINES)
        title = await self.title(name, text)
        record = AuraTitle(friend.id, title, score, text, int(time.time()))
        self.store.add_aura_title(guild, record)
        frames = build_frames(name, score, line, title)
        assert frames, "frames built"
        return frames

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
        text = " ".join(description.split())[:MAX_DESCRIPTION]
        assert len(text) <= MAX_DESCRIPTION, "description within limit"
        if friend is None or friend.bot or not text or ctx.guild is None:
            _ = await ctx.reply(
                view=ui.card(messages.AURA_USAGE, ui.FRIENDS), allowed_mentions=none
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
        assert frames, "frames present"

        async def post(body: str) -> None:
            assert len(holder) == 0, "posted once"
            holder.append(
                await ctx.reply(view=ui.card(body, ui.FRIENDS), allowed_mentions=none)
            )

        async def edit(body: str) -> None:
            assert len(holder) == 1, "post came first"
            assert REVEAL_SECONDS > 0, "reveal delay positive"
            _ = await holder[0].edit(
                view=ui.card(
                    body,
                    ui.FRIENDS,
                    actions=[menus.AURA, menus.AURABOARD] if body == frames[-1] else (),
                ),
                allowed_mentions=none,
            )

        try:
            await play_frames(frames, post, edit, self.sleep, REVEAL_SECONDS)
        except discord.HTTPException:
            log.exception("Aura reveal update failed")

    @commands.command(help="Show the 5 newest aura titles in this server.")
    @commands.guild_only()
    async def auraboard(self, ctx: commands.Context[commands.Bot]) -> None:
        assert BOARD_SIZE > 0, "board size positive"
        if ctx.guild is None:
            return
        items = [
            messages.aura_item(f"<@{t.user_id}>", t.title, t.score, t.description)
            for t in self.store.aura_board(ctx.guild.id, BOARD_SIZE)
        ]
        assert len(items) <= BOARD_SIZE, "board within size"
        _ = await ctx.send(
            view=ui.card(messages.aura_board(items), ui.FRIENDS, actions=[menus.AURA]),
            allowed_mentions=discord.AllowedMentions.none(),
        )
