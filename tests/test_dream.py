import asyncio
import random
import time
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast, override
from unittest.mock import AsyncMock

import pytest

from friendbot import caprules, messages
from friendbot.ask import Ask, LlmError
from friendbot.capy import Capy, dream_frames
from friendbot.storage import CapyEvent, Dream, Store
from friendbot.voice import DREAM_TEMPERATURE
from tests.said import said

if TYPE_CHECKING:
    from discord.ext import commands

FAINT = 1_000_000
WAKE = FAINT + caprules.FAINT_SECONDS
DREAM = "sam turned into a melon. the melon sang. capy was the song."


class FakeAsk(Ask):
    def __init__(self, reply: str | None) -> None:
        super().__init__("http://127.0.0.1:1")
        self.reply = reply
        self.prompts: list[str] = []
        self.temperatures: list[float | None] = []

    @override
    async def request(
        self,
        chat: list[dict[str, str]],
        max_tokens: int = 120,
        temperature: float | None = None,
    ) -> str:
        del max_tokens
        self.prompts.append(chat[-1]["content"])
        self.temperatures.append(temperature)
        if self.reply is None:
            msg = "down"
            raise LlmError(msg)
        return self.reply


class FakeGuild:
    def get_member(self, user: int) -> SimpleNamespace | None:
        return SimpleNamespace(display_name="Sam") if user == 7 else None


class FakeBot:
    def get_guild(self, _: int) -> FakeGuild:
        return FakeGuild()


class FakeMessage:
    def __init__(self, log: list[str], text: str) -> None:
        super().__init__()
        self.log = log
        log.append(text)

    async def edit(self, *, content: str | None = None, **kw: object) -> None:
        self.log.append(said(content, kw.get("view")))


class FakeContext:
    def __init__(self) -> None:
        super().__init__()
        self.guild = SimpleNamespace(id=1)
        self.sent: list[str] = []

    async def reply(self, text: str | None = None, **kw: object) -> FakeMessage:
        return FakeMessage(self.sent, said(text, kw.get("view")))


def killed_store(path: Path | str, faint: int = FAINT) -> Store:
    store = Store(path)
    _ = store.capy_state(1, faint)
    store.capy_set_channel(1, 10)
    _ = store.capy_event(1, CapyEvent(8, "gift", "a tax form", 0, 10), faint)
    store.add_news(1, faint, 'Alex gave capy "a tax form" (+0 HP).')
    _ = store.capy_event(1, CapyEvent(7, "gift", "a rock", -30, 1), faint, faint=True)
    return store


def fake_capy(store: Store, ask: Ask) -> Capy:
    async def no_sleep(_: float) -> None:
        return None

    bot = cast("commands.Bot", FakeBot())
    return Capy(bot, store, random.Random(1), ask, no_sleep)


def as_ctx(ctx: FakeContext) -> "commands.Context[commands.Bot]":
    return cast("commands.Context[commands.Bot]", ctx)


def test_dream_builds_up_in_2_or_3_edits() -> None:
    frames = dream_frames(42, DREAM)
    assert frames[0] == messages.dream_reply(42, messages.DREAM_START)
    assert frames[-1] == messages.dream_reply(42, DREAM)
    assert frames[1] == messages.dream_reply(
        42, "sam turned into a melon." + messages.DREAM_MORE
    )
    assert len(frames) == 4
    assert len(dream_frames(1, "Capy was a very large spoon.")) == 3


def test_dream_comes_at_the_faint_and_a_restart_makes_no_extra(tmp_path: Path) -> None:
    path = tmp_path / "bot.db"
    ask = FakeAsk(DREAM)
    store = killed_store(path)
    store.add_news(2, FAINT, "A secret event in another server.")
    capy = fake_capy(store, ask)
    asyncio.run(capy.send_dreams(FAINT))
    assert capy.store.capy_dream(1) == Dream(WAKE, FAINT, DREAM)
    assert ask.temperatures == [DREAM_TEMPERATURE]
    assert "Sam gave you the gift that made you faint." in ask.prompts[0]
    assert "a tax form" in ask.prompts[0]
    assert "another server" not in ask.prompts[0]
    assert "Choose one or two group events" in ask.prompts[0]
    assert '"a rock" is a gift in your museum.' in ask.prompts[0]
    restarted = fake_capy(Store(path), ask)
    asyncio.run(restarted.send_dreams(FAINT + 30))
    asyncio.run(restarted.send_dreams(WAKE + 1))
    assert len(ask.prompts) == 1


def test_dream_falls_back_when_the_model_is_down() -> None:
    capy = fake_capy(killed_store(":memory:"), FakeAsk(None))
    asyncio.run(capy.send_dreams(FAINT))
    dream = capy.store.capy_dream(1)
    assert dream is not None
    assert dream.text in messages.DREAM_LINES


def test_sleeping_capy_replies_with_the_latest_dream() -> None:
    now = int(time.time())
    capy = fake_capy(killed_store(":memory:", now), FakeAsk(None))
    wake = capy.store.capy_state(1, now).wake
    assert wake is not None
    capy.store.capy_set_dream(1, Dream(wake, now, DREAM))
    ctx = FakeContext()
    assert asyncio.run(capy.reply_dream(as_ctx(ctx)))
    assert ctx.sent[-1].endswith(f"💭 *{DREAM}*")
    assert len(ctx.sent) == len(dream_frames(1, DREAM))


def test_awake_capy_shows_no_dream() -> None:
    store = Store(":memory:")
    capy = fake_capy(store, FakeAsk(None))
    store.capy_set_dream(1, Dream(WAKE, FAINT, DREAM))
    ctx = FakeContext()
    assert not asyncio.run(capy.reply_dream(as_ctx(ctx)))
    assert not ctx.sent


def test_explicit_dream_request_while_asleep_skips_the_model() -> None:
    capy = fake_capy(killed_store(":memory:", int(time.time())), FakeAsk(None))
    ask = FakeAsk("Hello.")
    ask.dream = capy.reply_dream
    ctx = FakeContext()
    callback = cast("Any", Ask.ask.callback)
    asyncio.run(callback(ask, as_ctx(ctx), text="dream"))
    assert not ask.prompts
    assert ctx.sent[-1].startswith("💤")


def test_approved_ask_speech_uses_final_dream_without_new_model_call() -> None:
    ask = FakeAsk(None)
    capy = fake_capy(killed_store(":memory:", int(time.time())), ask)
    ctx = FakeContext()
    spoken: list[str] = []

    async def speak(
        ctx: object, text: str, message: object, persona: str = "old_man"
    ) -> None:
        del persona
        del ctx
        assert message is not None
        assert context.sent[-1] == text
        spoken.append(text)

    context = ctx
    ask.speak = speak
    ask.dream = capy.reply_ask_dream
    asyncio.run(cast("Any", Ask.ask.callback)(ask, as_ctx(ctx), text="dream"))
    assert not ask.prompts
    assert spoken == [ctx.sent[-1]]
    assert len(ctx.sent) >= 3


def test_serious_question_is_not_replaced_by_a_dream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ask = FakeAsk(None)
    dream = AsyncMock(return_value=True)
    answer = AsyncMock(return_value=("i am sorry to hear that.", None))
    monkeypatch.setattr(ask, "dream", dream)
    monkeypatch.setattr(ask, "answer", answer)
    ctx = FakeContext()
    asyncio.run(cast("Any", Ask.ask.callback)(ask, as_ctx(ctx), text="my dog died"))
    dream.assert_not_awaited()
    answer.assert_awaited_once()
    assert len(ctx.sent) == 1
    assert ctx.sent[0].startswith("-# grandpa")
    assert ctx.sent[0].endswith("i am sorry to hear that.")
