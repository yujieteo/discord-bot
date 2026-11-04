"""DIB-4: text first, bounded speech, native transport and failure isolation."""

import asyncio
from contextlib import nullcontext
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import discord
import pytest

from friendbot import ask as ask_module
from friendbot import messages
from friendbot.ask import Ask, LlmError
from friendbot.limits import TEXACKERS
from friendbot.speech import Clip, Speech, permitted, speech_text, voice_payload
from tests.said import said

if TYPE_CHECKING:
    from discord.ext import commands


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "*sinks into the hot spring.* **hello** <@7>.",
            "sinks into the hot spring. hello Sam.",
        ),
        ("use `?givecapy` at https://example.com.", "use at"),
        ("```python\nprint('hello')\n```", ""),
        ("`unfinished code", ""),
        ("``use `code` here`` capy floats.", "capy floats."),
        ("[the spring](https://example.com) ~~is~~ warm", "the spring is warm"),
        ("<@!7> <@&8> <#9> <:capy:10>", "Sam friends capyslop-only capy"),
        ("***", ""),
    ],
)
def test_sanitization_preserves_actions_not_markup(text: str, expected: str) -> None:
    assert (
        speech_text(text, {"7": "Sam", "8": "friends", "9": "capyslop-only"})
        == expected
    )


class Context:
    def __init__(self) -> None:
        self.guild: SimpleNamespace | None = None
        self.channel = SimpleNamespace(id=10, guild=None)
        self.message = SimpleNamespace(
            mentions=[],
            content="?ask hello",
            reference=None,
            author=SimpleNamespace(id=7),
        )
        self.me = SimpleNamespace(id=8)
        self.sent: list[str] = []

    def typing(self) -> nullcontext[None]:
        return nullcontext()

    async def reply(self, **kw: object) -> SimpleNamespace:
        self.sent.append(said(None, kw.get("view")))
        return SimpleNamespace(id=len(self.sent))


def context(ctx: Context) -> "commands.Context[commands.Bot]":
    return cast("commands.Context[commands.Bot]", ctx)


class BlockedWorker:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls: list[str] = []

    async def synthesize(self, text: str) -> Clip:
        self.calls.append(text)
        self.started.set()
        await self.release.wait()
        msg = "worker unavailable"
        raise RuntimeError(msg)

    async def close(self) -> None:
        return None


def test_queue_has_one_active_three_waiting_and_keeps_text_on_failure() -> None:
    async def run() -> None:
        worker = BlockedWorker()
        speech = Speech(worker)
        ctx = Context()
        for number in range(5):
            ctx.sent.append(f"text {number}")
            await speech.submit(
                context(ctx),
                "capy is in the spring.",
                cast("discord.Message", SimpleNamespace(id=number)),
            )
        await worker.started.wait()
        assert len(speech.tasks) == 4
        assert len(worker.calls) == 1
        assert ctx.sent[-1] == messages.SPEECH_BUSY
        worker.release.set()
        await asyncio.gather(*speech.tasks)
        assert len(worker.calls) == 4
        assert ctx.sent.count(messages.SPEECH_FAILED) == 4
        assert all(f"text {number}" in ctx.sent for number in range(5))
        await speech.close()
        assert not speech.tasks

    asyncio.run(run())


def test_empty_speech_duplicate_and_shutdown_do_not_start_more_work() -> None:
    async def run() -> None:
        worker = BlockedWorker()
        speech = Speech(worker)
        ctx = context(Context())
        message = cast("discord.Message", SimpleNamespace(id=7))
        await speech.submit(ctx, "`code only`", message)
        assert not speech.tasks
        message = cast("discord.Message", SimpleNamespace(id=8))
        await speech.submit(ctx, "capy sleeps.", message)
        await speech.submit(ctx, "capy sleeps.", message)
        await worker.started.wait()
        assert worker.calls == ["capy sleeps."]
        await speech.close()
        assert not speech.tasks

    asyncio.run(run())


class RecordingSpeech:
    def __init__(self, ctx: Context) -> None:
        self.ctx = ctx
        self.spoken: list[str] = []

    async def submit(self, _: object, text: str, message: object) -> None:
        assert self.ctx.sent[-1] == text
        assert message is not None
        self.spoken.append(text)


class AnswerAsk(Ask):
    async def answer(self, ctx: object) -> str:
        del ctx
        return "*floats.* the orange is warm."


def test_ask_posts_final_text_before_speech_including_empty_reply() -> None:
    async def run() -> None:
        ctx = Context()
        speech = RecordingSpeech(ctx)
        ask = AnswerAsk(speech=cast("Speech", speech))
        callback = cast("Any", Ask.ask.callback)
        await callback(ask, context(ctx), text="hello")
        await callback(ask, context(ctx), text="")
        assert speech.spoken == ["*floats.* the orange is warm.", messages.EMPTY_REPLY]

    asyncio.run(run())


def test_invalid_native_metadata_is_rejected_before_upload() -> None:
    with pytest.raises(ValueError, match="metadata"):
        voice_payload(Clip(b"", 0, b""), 7)


class FailedAsk(Ask):
    async def request(
        self,
        chat: list[dict[str, str]],
        max_tokens: int = 120,
        temperature: float | None = None,
    ) -> str:
        del chat, max_tokens, temperature
        msg = "model unavailable"
        raise LlmError(msg)


def test_model_failure_still_posts_and_speaks_fixed_fallback() -> None:
    async def run() -> None:
        ctx = Context()
        speech = RecordingSpeech(ctx)
        ask = FailedAsk(speech=cast("Speech", speech))
        await cast("Any", Ask.ask.callback)(ask, context(ctx), text="hello")
        assert ctx.sent == [messages.ASLEEP_REPLY]
        assert speech.spoken == ctx.sent

    asyncio.run(run())


def test_speech_uses_checked_reply_not_unchecked_model_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ModelAsk(Ask):
        async def request(
            self,
            chat: list[dict[str, str]],
            max_tokens: int = 120,
            temperature: float | None = None,
        ) -> str:
            del chat, max_tokens, temperature
            return "**warm orange"

    async def checked(text: str, retry: object) -> str:
        del retry
        assert text == "**warm orange"
        return "*floats.* A warm orange."

    monkeypatch.setattr(ask_module, "polish", checked)

    async def run() -> None:
        ctx = Context()
        speech = RecordingSpeech(ctx)
        ask = ModelAsk(speech=cast("Speech", speech))
        await cast("Any", Ask.ask.callback)(ask, context(ctx), text="hello")
        assert speech.spoken == ["*floats.* a warm orange."]
        assert ctx.sent == speech.spoken

    asyncio.run(run())


@pytest.mark.parametrize(
    "missing",
    ["view_channel", "send_messages", "attach_files", "send_voice_messages"],
)
def test_missing_permission_leaves_text_and_never_starts_worker(missing: str) -> None:
    async def run() -> None:
        worker = BlockedWorker()
        speech = Speech(worker)
        ctx = Context()
        permissions = SimpleNamespace(
            view_channel=True,
            send_messages=True,
            attach_files=True,
            send_voice_messages=True,
        )
        setattr(permissions, missing, False)
        guild = SimpleNamespace(id=1, me=object(), members=[], channels=[], roles=[])
        typed = context(ctx)
        ctx.guild = guild
        ctx.channel.guild = guild

        def permissions_for(_: object) -> SimpleNamespace:
            return permissions

        ctx.channel.permissions_for = permissions_for
        ctx.sent.append("capy floats.")
        await speech.submit(
            typed, "capy floats.", cast("discord.Message", SimpleNamespace(id=8))
        )
        assert ctx.sent == ["capy floats.", messages.SPEECH_PERMISSION]
        assert not speech.tasks
        assert not worker.calls

    asyncio.run(run())


def test_speech_stays_silent_in_restricted_channels() -> None:
    async def run() -> None:
        worker = BlockedWorker()
        speech = Speech(worker)
        ctx = Context()
        ctx.channel.guild = SimpleNamespace(id=TEXACKERS)
        await speech.submit(
            context(ctx), "capy floats.", cast("discord.Message", SimpleNamespace(id=8))
        )
        assert not ctx.sent
        assert not speech.tasks

    asyncio.run(run())


def test_threads_require_thread_send_permission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    permissions = discord.Permissions.all()
    permissions.send_messages = False

    def permissions_for(thread: object, member: object) -> discord.Permissions:
        del thread, member
        return permissions

    monkeypatch.setattr(discord.Thread, "permissions_for", permissions_for)
    thread = object.__new__(discord.Thread)
    thread.id = 10
    thread.guild = cast("discord.Guild", SimpleNamespace(id=1))
    ctx = cast(
        "commands.Context[commands.Bot]",
        SimpleNamespace(channel=thread, guild=SimpleNamespace(me=object())),
    )
    assert permitted(ctx)
    permissions.send_messages_in_threads = False
    assert not permitted(ctx)
