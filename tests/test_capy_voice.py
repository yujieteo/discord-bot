import asyncio
import random
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import discord
import pytest

from friendbot import messages
from friendbot.caprules import CHAT_GAP, chat_due, diary_slot
from friendbot.storage import Store
from tests.said import said
from tests.test_voice import FakeAsk, FakeChannel, fake_capy, local, stamp

DAY = "2026-11-04"


def test_diary_slot_is_from_10_to_22() -> None:
    rng = random.Random(1)
    for _ in range(50):
        slot = diary_slot(local(8), rng)
        assert slot is not None
        assert stamp(10) <= slot <= stamp(22)
        late = diary_slot(local(15), rng)
        assert late is not None
        assert stamp(15) <= late <= stamp(22)
    assert diary_slot(local(22), rng) is None
    assert diary_slot(local(23), rng) is None


def test_chat_due() -> None:
    assert chat_due(None, 0, 0.0)
    assert not chat_due(None, 0, 0.5)
    assert not chat_due(0, CHAT_GAP - 1, 0.0)
    assert chat_due(0, CHAT_GAP, 0.0)


def news_store(path: Path) -> Store:
    store = Store(path)
    store.capy_set_channel(1, 10)
    store.add_news(1, stamp(0) - 1, "Old news.")
    store.add_news(1, stamp(9), 'Sam gave capy "a rock" (-40 HP).')
    return store


def test_diary_posts_once_and_survives_restart(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "bot.db"
    store = news_store(path)
    channel = FakeChannel(monkeypatch)
    ask = FakeAsk(["Sam gave me a rock. I do not know why. I keep it."])
    capy = fake_capy(channel, store, ask)
    asyncio.run(capy.send_diaries(stamp(9, 30), local(9, 30)))
    plan = store.capy_diary(1)
    assert plan is not None
    assert plan[0] == DAY
    assert plan[1] is not None
    assert not channel.sent
    due = plan[1]
    restarted = fake_capy(channel, Store(path), ask)
    when = datetime.fromtimestamp(due, UTC)
    asyncio.run(restarted.send_diaries(due, when))
    asyncio.run(restarted.send_diaries(due + 300, when))
    assert channel.sent == [
        messages.diary_entry(DAY, "sam gave me a rock. i do not know why. i keep it.")
    ]
    assert "Old news" not in ask.prompts[0]
    assert "a rock" in ask.prompts[0]


def test_diary_skips_a_day_with_no_news(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store = Store(tmp_path / "bot.db")
    store.capy_set_channel(1, 10)
    store.capy_set_diary(1, DAY, stamp(12))
    channel = FakeChannel(monkeypatch)
    capy = fake_capy(channel, store, FakeAsk([None]))
    asyncio.run(capy.send_diaries(stamp(12), local(12)))
    assert not channel.sent
    assert store.capy_diary(1) == (DAY, None)


def test_diary_falls_back_when_the_model_is_down(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store = news_store(tmp_path / "bot.db")
    store.capy_set_diary(1, DAY, stamp(12))
    channel = FakeChannel(monkeypatch)
    capy = fake_capy(channel, store, FakeAsk([None]))
    asyncio.run(capy.send_diaries(stamp(12), local(12)))
    assert channel.sent[0] in {
        messages.diary_entry(DAY, t) for t in messages.DIARY_LINES
    }


class FakeMessage:
    def __init__(self, content: str, *, bot: bool = False) -> None:
        super().__init__()
        self.content = content
        self.reference: SimpleNamespace | None = None
        self.guild = SimpleNamespace(id=1)
        self.author = SimpleNamespace(bot=bot, display_name="Sam")
        self.channel = SimpleNamespace(id=10, guild=self.guild)
        self.replies: list[str] = []

    async def reply(self, content: str | None = None, **kw: object) -> None:
        self.replies.append(said(content, kw.get("view")))


def test_chat_answer_is_rare_and_skips_commands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    channel = FakeChannel(monkeypatch)
    ask = FakeAsk(["The soup has a plan."])
    capy = fake_capy(channel, Store(":memory:"), ask)
    monkeypatch.setattr(capy.rng, "random", lambda: 0.0)

    def say(message: FakeMessage) -> list[str]:
        asyncio.run(capy.on_message(cast("discord.Message", message)))
        return message.replies

    assert say(FakeMessage("?ask hi")) == []
    assert say(FakeMessage("hi", bot=True)) == []
    assert say(FakeMessage("what is soup")) == ["🦫 the soup has a plan."]
    assert say(FakeMessage("what is soup")) == []
    assert '"what is soup"' in ask.prompts[0]


def test_chat_answer_skips_when_the_model_is_busy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    channel = FakeChannel(monkeypatch)
    ask = FakeAsk(["Yes."])
    capy = fake_capy(channel, Store(":memory:"), ask)
    monkeypatch.setattr(capy.rng, "random", lambda: 0.0)
    message = FakeMessage("hello")

    async def run() -> None:
        async with ask.lock:
            await capy.on_message(cast("discord.Message", message))

    asyncio.run(run())
    assert message.replies == []
    assert capy.chats == {}


def test_approved_ask_continuation_does_not_also_get_unsolicited_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    channel = FakeChannel(monkeypatch)
    ask = FakeAsk(["The soup has a plan."])
    capy = fake_capy(channel, Store(":memory:"), ask)
    monkeypatch.setattr(capy.rng, "random", lambda: 0.0)
    message = FakeMessage("is the orange warm?")
    message.reference = SimpleNamespace(message_id=11, resolved=None)

    async def fetch(_: int) -> discord.Message:
        return cast(
            "discord.Message",
            SimpleNamespace(author=SimpleNamespace(id=8), content="capy floats."),
        )

    message.channel.fetch_message = fetch
    asyncio.run(capy.on_message(cast("discord.Message", message)))
    assert not ask.prompts
    assert not message.replies
    assert not capy.chats


def test_unsolicited_chat_skips_clear_closings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    channel = FakeChannel(monkeypatch)
    ask = FakeAsk(["The soup has a plan."])
    capy = fake_capy(channel, Store(":memory:"), ask)
    monkeypatch.setattr(capy.rng, "random", lambda: 0.0)
    for text in ("goodnight", "thanks, that's all", "please stop joking about that"):
        message = FakeMessage(text)
        asyncio.run(capy.on_message(cast("discord.Message", message)))
        assert not message.replies
    assert not ask.prompts
    assert not capy.chats


def test_unsolicited_chat_stays_silent_when_model_is_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    channel = FakeChannel(monkeypatch)
    ask = FakeAsk([None])
    capy = fake_capy(channel, Store(":memory:"), ask)
    monkeypatch.setattr(capy.rng, "random", lambda: 0.0)
    message = FakeMessage("this is a sad day")
    asyncio.run(capy.on_message(cast("discord.Message", message)))
    assert ask.prompts
    assert not message.replies
