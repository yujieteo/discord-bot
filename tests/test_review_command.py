import asyncio
import contextlib
import random
import unittest
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast
from unittest.mock import patch

from discord.ext import commands

from friendbot import review, ui
from friendbot.ask import LlmError
from friendbot.review_text import FALLBACK_GRADES, GRADES, USAGE

if TYPE_CHECKING:
    from friendbot.ask import Ask

type Ctx = commands.Context[commands.Bot]
type Handler = Callable[[review.Review, Ctx], Awaitable[None]]

GOOD_REPLY = (
    "GRADE: Blunder\n"
    "WHY: this move left the orange undefended.\n"
    "BETTER: ok but which bot would win a staring contest with a capybara\n"
    "BETTER_WHY: it keeps the bit alive."
)


@dataclass
class Person:
    display_name: str


@dataclass
class Channel:
    async def history(self, **_kwargs: object) -> AsyncIterator[object]:
        await asyncio.sleep(0)
        for item in [Post("so many bots in here", Person("Mabel"))]:
            yield item


@dataclass
class Post:
    content: str
    author: Person
    channel: Channel = field(default_factory=Channel)
    components: list[object] = field(default_factory=list[object])


@dataclass
class FakeAsk:
    replies: list[str | Exception]
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def request(self, _chat: object, _tokens: int) -> str:
        await asyncio.sleep(0)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@dataclass
class FakeContext:
    message: object = None

    def typing(self) -> contextlib.nullcontext[None]:
        return contextlib.nullcontext()


async def run(replies: list[str | Exception], target: Post | None) -> str:
    shown: list[ui.Card] = []

    async def show(_ctx: object, view: ui.Card, **_kwargs: object) -> None:
        shown.append(view)
        await asyncio.sleep(0)

    async def parent(_message: object) -> Post | None:
        await asyncio.sleep(0)
        return target

    cog = review.Review(random.Random(0), cast("Ask", cast("object", FakeAsk(replies))))
    ctx = cast("Ctx", cast("object", FakeContext()))
    callback = cast("object", review.Review.review.callback)
    handler = cast("Handler", callback)
    with patch.object(ui, "show", show), patch.object(review, "parent_of", parent):
        await handler(cog, ctx)
    assert len(shown) == 1
    return "\n".join(shown[0].pages)


class ReviewCommandTests(unittest.IsolatedAsyncioTestCase):
    async def test_without_a_reply_shows_the_usage(self) -> None:
        assert await run([], None) == USAGE

    async def test_good_reply_shows_the_review(self) -> None:
        body = await run([GOOD_REPLY], Post("enough slop", Person("Pip")))
        assert body.startswith(GRADES["blunder"])
        assert "> enough slop" in body
        assert "staring contest with a capybara" in body

    async def test_bad_reply_twice_shows_a_fallback(self) -> None:
        body = await run(["no format", "still none"], Post("hi", Person("Pip")))
        assert any(body.startswith(GRADES[grade]) for grade in FALLBACK_GRADES)

    async def test_model_error_shows_a_fallback(self) -> None:
        body = await run([LlmError("down")], Post("hi", Person("Pip")))
        assert any(body.startswith(GRADES[grade]) for grade in FALLBACK_GRADES)


if __name__ == "__main__":
    _ = unittest.main()
