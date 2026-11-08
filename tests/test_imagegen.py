import asyncio
import base64
import random
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import discord
import pytest
from aiohttp import web

from friendbot import messages
from friendbot.imagegen import (
    NEGATIVE,
    SKILL,
    STYLE,
    Draw,
    ImageError,
    StableDiffusion,
    blocked,
    request_for,
)
from friendbot.storage import Dream
from tests.said import said
from tests.test_dream import DREAM, FakeAsk, fake_capy, killed_store

if TYPE_CHECKING:
    from discord.ext import commands

PNG = b"\x89PNG\r\n\x1a\nfake"


class FakePainter:
    def __init__(self, *, fail: bool = False) -> None:
        super().__init__()
        self.fail = fail
        self.prompts: list[str] = []
        self.gate: asyncio.Event | None = None

    async def paint(self, prompt: str) -> bytes:
        self.prompts.append(prompt)
        if self.gate is not None:
            _ = await self.gate.wait()
        if self.fail:
            msg = "down"
            raise ImageError(msg)
        return PNG

    async def close(self) -> None:
        return None


class Typing:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *_: object) -> None:
        return None


class FakeMessage:
    def __init__(self) -> None:
        super().__init__()
        self.reactions: list[str] = []

    async def add_reaction(self, emoji: str) -> None:
        self.reactions.append(emoji)

    async def remove_reaction(self, emoji: str, _: object) -> None:
        self.reactions.remove(emoji)


class SentMessage:
    async def edit(self, **_: object) -> None:
        return None


class FakeContext:
    def __init__(self) -> None:
        super().__init__()
        self.guild = SimpleNamespace(id=1)
        self.me = object()
        self.message = FakeMessage()
        self.sent: list[str] = []
        self.files: list[bytes] = []

    def typing(self) -> Typing:
        return Typing()

    async def reply(self, text: str | None = None, **kw: object) -> SentMessage:
        self.sent.append(said(text, kw.get("view")))
        file = kw.get("file")
        if isinstance(file, discord.File):
            self.files.append(file.fp.read())
        return SentMessage()


def as_ctx(ctx: FakeContext) -> "commands.Context[commands.Bot]":
    return cast("commands.Context[commands.Bot]", ctx)


@pytest.mark.parametrize(
    "text",
    [
        "a naked capybara",
        "capy NUDES",
        "sexy hot spring",
        "p0rn",
        "a bloody massacre with guts",
        "gore",
        "n.u.d.e capybara",
        "s e x",
        "the corpse of a melon",
    ],
)
def test_sexual_nudity_and_gore_words_are_blocked(text: str) -> None:
    assert blocked(text)


@pytest.mark.parametrize(
    "text",
    [
        "a capybara on a motorbike",
        "a sextant and a cockpit",
        "a bloodhound in a hot spring",
        "sam eating a class assignment",
        "a tax form with feelings",
    ],
)
def test_ordinary_words_are_not_blocked(text: str) -> None:
    assert not blocked(text)


def test_the_friends_words_get_the_fixed_style_and_a_negative_prompt_exists() -> None:
    assert request_for("  a  melon\nking ") == f"a melon king, {STYLE}"
    assert "nsfw" in NEGATIVE
    assert len(request_for("x" * 5000)) < 300


def test_draw_posts_one_picture_card_with_no_caption() -> None:
    painter = FakePainter()
    ctx = FakeContext()
    _ = asyncio.run(Draw(painter).post(as_ctx(ctx), "a hat", loud=True))
    assert painter.prompts == [f"a hat, {STYLE}"]
    assert ctx.files == [PNG]
    assert ctx.sent == [""]


def test_blocked_words_get_a_fixed_refusal_and_never_reach_the_model() -> None:
    painter = FakePainter()
    cog = Draw(painter, random.Random(1))
    ctx = FakeContext()
    _ = asyncio.run(cog.post(as_ctx(ctx), "naked capy", loud=True))
    assert painter.prompts == []
    assert ctx.sent[0] in messages.DRAW_BLOCKED


def test_a_down_worker_gets_the_down_line_and_quiet_callers_say_nothing() -> None:
    cog = Draw(FakePainter(fail=True))
    loud, quiet = FakeContext(), FakeContext()
    _ = asyncio.run(cog.post(as_ctx(loud), "a hat", loud=True))
    asyncio.run(cog.quiet(as_ctx(quiet), "a hat"))
    assert loud.sent == [messages.DRAW_DOWN]
    assert quiet.sent == []


def test_one_runs_three_wait_and_the_fifth_request_is_busy() -> None:
    async def run() -> list[FakeContext]:
        painter = FakePainter()
        painter.gate = asyncio.Event()
        cog = Draw(painter)
        contexts = [FakeContext() for _ in range(5)]
        tasks = [
            asyncio.create_task(cog.post(as_ctx(ctx), "a hat", loud=True))
            for ctx in contexts[:4]
        ]
        await asyncio.sleep(0.05)
        assert contexts[1].message.reactions == ["\N{HOURGLASS WITH FLOWING SAND}"]
        _ = await cog.post(as_ctx(contexts[4]), "a hat", loud=True)
        painter.gate.set()
        _ = await asyncio.gather(*tasks)
        assert cog.queued == 0
        return contexts

    contexts = asyncio.run(run())
    assert contexts[4].sent == [messages.DRAW_BUSY]
    assert all(ctx.files == [PNG] for ctx in contexts[:4])
    assert all(ctx.message.reactions == [] for ctx in contexts)


def test_ask_draws_only_when_asked_to_draw() -> None:
    match = SKILL.match("Please draw: a melon king")
    assert match is not None
    assert match["text"] == "a melon king"
    assert SKILL.match("sketch a hot spring") is not None
    assert SKILL.match("how do I draw a bath") is None
    assert SKILL.match("drawing is fun") is None
    assert SKILL.match("draw") is None


async def serve_images(
    seen: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> web.AppRunner:
    async def home(_: web.Request) -> web.Response:
        return web.Response(text="Stable Diffusion Server is running")

    async def txt2img(request: web.Request) -> web.Response:
        seen.update(await request.json())
        if seen["prompt"].startswith("boom"):
            return web.Response(status=500)
        return web.json_response({"images": [base64.b64encode(PNG).decode()]})

    app = web.Application()
    _ = app.router.add_get("/", home)
    _ = app.router.add_post("/sdapi/v1/txt2img", txt2img)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = runner.addresses[0][1]
    monkeypatch.setenv("IMAGE_PORT", str(port))
    return runner


def test_the_worker_talks_to_the_sd_server_api(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> tuple[bytes, dict[str, Any], str]:
        seen: dict[str, Any] = {}

        runner = await serve_images(seen, monkeypatch)
        worker = StableDiffusion(["sleep", "30"])
        try:
            data = await worker.paint("a hat, crayon drawing")
            with pytest.raises(ImageError):
                _ = await worker.paint("boom")
        finally:
            await worker.close()
            await runner.cleanup()
        return data, seen, "ok"

    data, seen, _ = asyncio.run(run())
    assert data == PNG
    assert seen["steps"] == 1
    assert seen["negative_prompt"] == NEGATIVE
    assert seen["width"] == seen["height"] == 256


def test_a_dream_reply_and_a_gift_each_post_a_picture() -> None:
    now = int(time.time())
    capy = fake_capy(killed_store(":memory:", now), FakeAsk(None))
    wake = capy.store.capy_state(1, now).wake
    assert wake is not None
    capy.store.capy_set_dream(1, Dream(wake, now, DREAM))
    drawn: list[str] = []

    async def pictures(_: object, text: str) -> None:
        drawn.append(text)

    capy.pictures = pictures
    ctx = FakeContext()
    assert asyncio.run(capy.reply_dream(as_ctx(ctx), draw=True))
    assert drawn == [DREAM]
    assert asyncio.run(capy.reply_dream(as_ctx(ctx)))
    assert drawn == [DREAM]
