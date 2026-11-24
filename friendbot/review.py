import json
import logging
import random
import re

import discord
from discord.ext import commands

from friendbot import review_text as text
from friendbot import ui
from friendbot.ask import Ask, LlmError, chill, parent_of
from friendbot.court import THINK_PATTERN
from friendbot.review_text import Verdict
from friendbot.voice import first_sentences

log = logging.getLogger(__name__)

MAX_MESSAGE = 500
MAX_CONTEXT = 6
MAX_CONTEXT_TEXT = 200
MAX_BETTER = 200
REVIEW_TOKENS = 320
REVIEW_TRIES = 2
FIELD = r"^[^\w\n]*{}[^\w\n]*:[*_ \t]*(.+)$"
GRADE_PATTERN = re.compile(FIELD.format("GRADE"), re.IGNORECASE | re.MULTILINE)
WHY_PATTERN = re.compile(FIELD.format("WHY"), re.IGNORECASE | re.MULTILINE)
BETTER_PATTERN = re.compile(FIELD.format("BETTER"), re.IGNORECASE | re.MULTILINE)
BETTER_WHY_PATTERN = re.compile(
    FIELD.format("BETTER[ _]WHY"), re.IGNORECASE | re.MULTILINE
)


def short(raw: str, limit: int) -> str:
    result = " ".join(raw.split())
    if len(result) > limit:
        result = result[: limit - 1].rstrip() + "\N{HORIZONTAL ELLIPSIS}"
    assert len(result) <= limit, "text within limit"
    return result


def parse_grade(raw: str) -> str | None:
    words = re.sub(r"[^a-z\s]", " ", raw.casefold()).split()
    grade = words[0] if words else ""
    return grade if grade in text.GRADES else None


def clean_better(raw: str) -> str:
    better = short(raw.strip().strip("\"'*_`"), MAX_BETTER)
    assert len(better) <= MAX_BETTER, "suggestion stays short"
    return better


def parse_verdict(reply: str) -> Verdict | None:
    reply = THINK_PATTERN.sub("", reply)
    found = [
        p.search(reply)
        for p in (GRADE_PATTERN, WHY_PATTERN, BETTER_PATTERN, BETTER_WHY_PATTERN)
    ]
    if any(match is None for match in found):
        return None
    grade, why, better, better_why = (m.group(1) for m in found if m is not None)
    verdict = Verdict(
        parse_grade(grade) or "",
        first_sentences(why, 2),
        clean_better(better),
        first_sentences(better_why),
    )
    if not all((verdict.grade, verdict.why, verdict.better, verdict.better_why)):
        return None
    assert verdict.grade in text.GRADES, "grade is known"
    return verdict


def build_chat(context: list[str], name: str, message: str) -> list[dict[str, str]]:
    lines = ["EARLIER CONVERSATION (oldest first):", *context] if context else []
    lines += [
        "MESSAGE TO REVIEW:",
        json.dumps({"from": name, "text": message}, ensure_ascii=False),
    ]
    chat = [
        {"role": "system", "content": text.REVIEW_PROMPT},
        {"role": "user", "content": "\n".join(lines)},
    ]
    assert chat[-1]["content"].endswith("}"), "message comes last"
    return chat


async def earlier(target: discord.Message) -> list[str]:
    found: list[str] = []
    try:
        async for item in target.channel.history(limit=MAX_CONTEXT, before=target):
            words = short(ui.text_of(item), MAX_CONTEXT_TEXT)
            if words:
                entry = {"from": item.author.display_name, "text": words}
                found.append(json.dumps(entry, ensure_ascii=False))
    except discord.HTTPException:
        log.exception("Review history request failed")
    found.reverse()
    assert len(found) <= MAX_CONTEXT, "context stays bounded"
    return found


class Review(commands.Cog):
    def __init__(self, rng: random.Random, ask: Ask) -> None:
        super().__init__()
        self.rng = rng
        self.ask = ask
        assert self.ask is ask, "ask stored"

    def fallback(self) -> Verdict:
        grade = self.rng.choice(text.FALLBACK_GRADES)
        return Verdict(
            grade,
            self.rng.choice(text.FALLBACK_WHY),
            self.rng.choice(text.FALLBACK_BETTER),
            self.rng.choice(text.FALLBACK_BETTER_WHY),
        )

    async def judge(self, chat: list[dict[str, str]]) -> Verdict:
        async with self.ask.lock:
            for _ in range(REVIEW_TRIES):
                try:
                    reply = await self.ask.request(chat, REVIEW_TOKENS)
                except LlmError:
                    log.exception("Review request failed")
                    break
                verdict = parse_verdict(reply)
                if verdict:
                    return verdict
        return self.fallback()

    async def verdict_text(self, target: discord.Message, message: str) -> str:
        name = target.author.display_name
        chat = build_chat(await earlier(target), name, message)
        found = await self.judge(chat)
        shown = Verdict(
            found.grade, chill(found.why), found.better, chill(found.better_why)
        )
        body = text.review_text(shown, discord.utils.escape_markdown(name), message)
        return f"{body}\n{self.rng.choice(text.ENGINE_LINES)}"

    @commands.command(
        help=(
            "Reply to a message with ?review. capyslop grades it like a chess move"
            " and suggests a funnier, more useful reply."
        )
    )
    async def review(self, ctx: commands.Context[commands.Bot]) -> None:
        target = await parent_of(ctx.message)
        if target is None:
            await ui.show(ctx, ui.card(text.USAGE, ui.FRIENDS))
            return
        message = short(ui.text_of(target), MAX_MESSAGE)
        if not message:
            await ui.show(ctx, ui.card(text.NOTHING, ui.FRIENDS))
            return
        async with ctx.typing():
            body = await self.verdict_text(target, message)
        assert body, "review has text"
        await ui.show(ctx, ui.card(body, ui.FRIENDS))
