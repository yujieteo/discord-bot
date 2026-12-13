import json
import logging
import random
import re
from collections.abc import Sequence

import discord
from discord.ext import commands

from friendbot import review_text as text
from friendbot import ui
from friendbot.ask import Ask, LlmError, chill, parent_of
from friendbot.discord_md import strip_think, truncate_safe
from friendbot.gemini_api import ImageInput, extract_images
from friendbot.review_text import Verdict
from friendbot.voice import first_sentences

log = logging.getLogger(__name__)

MAX_MESSAGE = 500
MAX_CONTEXT = 6
MAX_CONTEXT_TEXT = 200
MAX_BETTER = 200
REVIEW_TOKENS = 320
REVIEW_TRIES = 2
FIELD = r"^[^\w\n]*{}[^\w\n]*[:\uff1a][*_ \t]*(.+)$"
WHY_PATTERN = re.compile(FIELD.format("WHY"), re.IGNORECASE | re.MULTILINE)
BETTER_PATTERN = re.compile(FIELD.format("BETTER"), re.IGNORECASE | re.MULTILINE)
BETTER_WHY_PATTERN = re.compile(
    FIELD.format("BETTER[ _-]WHY"), re.IGNORECASE | re.MULTILINE
)


def short(raw: str, limit: int) -> str:
    result = " ".join(raw.split())
    return truncate_safe(result, limit)


def clean_better(raw: str) -> str:
    return short(
        raw.strip().strip("\"'*_`\u201c\u201d\u2018\u2019\u300c\u300d\u300e\u300f"),
        MAX_BETTER,
    )


def parse_verdict(reply: str, grade: str) -> Verdict | None:
    reply = strip_think(reply)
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
    return text.GRADES[grade].split("**")[1]


def build_chat(
    context: list[str], name: str, message: str, grade: str, angle: str
) -> list[dict[str, str]]:
    lines = ["EARLIER CONVERSATION (oldest first):", *context] if context else []
    lines += [
        "MESSAGE TO REVIEW:",
        json.dumps({"from": name, "text": message}, ensure_ascii=False),
    ]
    order = text.GRADE_ORDER.format(grade=grade_name(grade), angle=angle)
    return [
        {"role": "system", "content": f"{text.REVIEW_PROMPT}\n{order}"},
        {"role": "user", "content": "\n".join(lines)},
    ]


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
    return found


class Review(commands.Cog):
    def __init__(self, rng: random.Random, ask: Ask) -> None:
        super().__init__()
        self.rng = rng
        self.ask = ask

    def pick_grade(self) -> str:
        side = self.rng.choice((text.GOOD_GRADES, text.BAD_GRADES))
        return self.rng.choice(side)

    def fallback(self, grade: str) -> Verdict:
        return Verdict(
            grade,
            self.rng.choice(text.FALLBACK_WHY[grade]),
            self.rng.choice(text.FALLBACK_BETTER),
            self.rng.choice(text.FALLBACK_BETTER_WHY),
        )

    async def judge(
        self,
        chat: list[dict[str, str]],
        grade: str,
        *,
        use_super: bool = False,
        images: Sequence[ImageInput] = (),
    ) -> Verdict:
        verdict, _ = await self._judge_with_mode(
            chat, grade, use_super=use_super, images=images
        )
        return verdict

    async def _judge_with_mode(
        self,
        chat: list[dict[str, str]],
        grade: str,
        *,
        use_super: bool = False,
        images: Sequence[ImageInput] = (),
    ) -> tuple[Verdict, bool]:
        if use_super:
            for _ in range(REVIEW_TRIES):
                reply = await self.ask.request_gemini(
                    chat, REVIEW_TOKENS, images=images
                )
                if reply is None:
                    break
                verdict = parse_verdict(reply, grade)
                if verdict:
                    return verdict, True
        async with self.ask.lock:
            for _ in range(REVIEW_TRIES):
                try:
                    reply = await self.ask.request(chat, REVIEW_TOKENS)
                except LlmError:
                    log.exception("Review request failed")
                    break
                verdict = parse_verdict(reply, grade)
                if verdict:
                    return verdict, False
        return self.fallback(grade), False

    async def verdict_text(
        self,
        target: discord.Message,
        message: str,
        *,
        use_super: bool = False,
        images: Sequence[ImageInput] = (),
    ) -> str:
        name = target.author.display_name
        grade = self.pick_grade()
        angle = self.rng.choice(text.ANGLES)
        prompt_message = message or "[attached image]"
        chat = build_chat(await earlier(target), name, prompt_message, grade, angle)
        found, used_super = await self._judge_with_mode(
            chat, grade, use_super=use_super, images=images
        )
        shown = Verdict(
            found.grade, chill(found.why), found.better, chill(found.better_why)
        )
        shown_quote = message or "[image]"
        body = text.review_text(shown, discord.utils.escape_markdown(name), shown_quote)
        engine = self.rng.choice(text.ENGINE_LINES)
        if used_super:
            engine = (
                engine.replace("-# ", "-# ✨ ", 1)
                if engine.startswith("-# ")
                else f"✨ {engine}"
            )
        return f"{body}\n{engine}"

    @commands.command(
        help=(
            "Reply to a message with `?review`. Capyslop grades it like a chess move"
            " and suggests a funnier, more useful reply."
        )
    )
    async def review(self, ctx: commands.Context[commands.Bot]) -> None:
        check = getattr(self.ask, "use_super_default", None)
        use_super = bool(check(ctx)) if callable(check) else False
        await self.run_review(ctx, use_super=use_super)

    async def super_review(self, ctx: commands.Context[commands.Bot]) -> None:
        await self.run_review(ctx, use_super=True)

    async def run_review(
        self, ctx: commands.Context[commands.Bot], *, use_super: bool = False
    ) -> None:
        target = await parent_of(ctx.message)
        if target is None:
            await ui.show(ctx, ui.card(text.USAGE, ui.FRIENDS))
            return
        images = await extract_images([target]) if use_super else []
        message = short(ui.text_of(target), MAX_MESSAGE)
        if not message and not images:
            await ui.show(ctx, ui.card(text.NOTHING, ui.FRIENDS))
            return
        async with ctx.typing():
            body = await self.verdict_text(
                target, message, use_super=use_super, images=images
            )
        await ui.show(ctx, ui.card(body, ui.FRIENDS))
