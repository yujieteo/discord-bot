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


def clean_better(raw: str) -> str:
    better = short(raw.strip().strip("\"'*_`"), MAX_BETTER)
    assert len(better) <= MAX_BETTER, "suggestion stays short"
    return better


def parse_verdict(reply: str, grade: str) -> Verdict | None:
    assert grade in text.GRADES, "grade is known"
    reply = THINK_PATTERN.sub("", reply)
    found = [p.search(reply) for p in (WHY_PATTERN, BETTER_PATTERN, BETTER_WHY_PATTERN)]
    if any(match is None for match in found):
        return None
    why, better, better_why = (m.group(1) for m in found if m is not None)
    verdict = Verdict(
        grade,
        first_sentences(why, 2),
        clean_better(better),
        first_sentences(better_why),
    )
    if not all((verdict.why, verdict.better, verdict.better_why)):
        return None
    return verdict


def grade_name(grade: str) -> str:
    name = text.GRADES[grade].split("**")[1]
    assert name, "grade has a name"
    return name


def build_chat(
    context: list[str], name: str, message: str, grade: str, angle: str
) -> list[dict[str, str]]:
    lines = ["EARLIER CONVERSATION (oldest first):", *context] if context else []
    lines += [
        "MESSAGE TO REVIEW:",
        json.dumps({"from": name, "text": message}, ensure_ascii=False),
    ]
    order = text.GRADE_ORDER.format(grade=grade_name(grade), angle=angle)
    chat = [
        {"role": "system", "content": f"{text.REVIEW_PROMPT}\n{order}"},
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

    def pick_grade(self) -> str:
        side = self.rng.choice((text.GOOD_GRADES, text.BAD_GRADES))
        grade = self.rng.choice(side)
        assert grade in text.GRADES, "grade is known"
        return grade

    def fallback(self, grade: str) -> Verdict:
        return Verdict(
            grade,
            self.rng.choice(text.FALLBACK_WHY[grade]),
            self.rng.choice(text.FALLBACK_BETTER),
            self.rng.choice(text.FALLBACK_BETTER_WHY),
        )

    async def judge(self, chat: list[dict[str, str]], grade: str) -> Verdict:
        async with self.ask.lock:
            for _ in range(REVIEW_TRIES):
                try:
                    reply = await self.ask.request(chat, REVIEW_TOKENS)
                except LlmError:
                    log.exception("Review request failed")
                    break
                verdict = parse_verdict(reply, grade)
                if verdict:
                    return verdict
        return self.fallback(grade)

    async def verdict_text(self, target: discord.Message, message: str) -> str:
        name = target.author.display_name
        grade = self.pick_grade()
        angle = self.rng.choice(text.ANGLES)
        chat = build_chat(await earlier(target), name, message, grade, angle)
        found = await self.judge(chat, grade)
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
