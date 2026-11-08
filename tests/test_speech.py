"""DIB-4: text first, bounded speech, native transport and failure isolation."""

import asyncio
import base64
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast, override

import discord
import pytest

from friendbot import ask as ask_module
from friendbot import messages
from friendbot import speech as speech_module
from friendbot.ask import Ask, LlmError, strip_label
from friendbot.kokoro import DEFAULT_VOICE, Kokoro
from friendbot.limits import TEXACKERS
from friendbot.personas import Voice
from friendbot.speech import (
    Clip,
    Part,
    Speech,
    permitted,
    speech_parts,
    speech_text,
    voice_payload,
)
from tests.said import said

if TYPE_CHECKING:
    from collections.abc import Sequence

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
        super().__init__()
        self.guild: SimpleNamespace | None = None
        self.channel = SimpleNamespace(id=10, guild=None)
        self.message = SimpleNamespace(
            id=12,
            created_at=datetime(2026, 1, 1, tzinfo=UTC),
            mentions=[],
            content="?ask hello",
            reference=None,
            author=SimpleNamespace(id=7),
        )
        self.author = self.message.author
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
        super().__init__()
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls: list[str] = []

    async def synthesize(
        self, parts: "Sequence[Part]", voice: Voice | None = None
    ) -> Clip:
        assert voice is None
        self.calls.append(" ".join(part.text for part in parts))
        self.started.set()
        _ = await self.release.wait()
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
        _ = await worker.started.wait()
        assert len(speech.tasks) == 4
        assert len(worker.calls) == 1
        assert ctx.sent[-1] == messages.SPEECH_BUSY
        worker.release.set()
        _ = await asyncio.gather(*speech.tasks)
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
        _ = await worker.started.wait()
        assert worker.calls == ["capy sleeps."]
        await speech.close()
        assert not speech.tasks

    asyncio.run(run())


class RecordingSpeech:
    def __init__(self, ctx: Context) -> None:
        super().__init__()
        self.ctx = ctx
        self.spoken: list[str] = []

    async def submit(
        self, _: object, text: str, message: object, voice: object = None
    ) -> None:
        del voice
        assert strip_label(self.ctx.sent[-1]) == text
        assert message is not None
        self.spoken.append(text)


class AnswerAsk(Ask):
    @override
    async def answer(self, ctx: object) -> tuple[str, None]:
        del ctx
        return "*floats.* the orange is warm.", None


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
        _ = voice_payload(Clip(b"", 0, b""), 7)


class FailedAsk(Ask):
    @override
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
        assert [strip_label(text) for text in ctx.sent] == [messages.ASLEEP_REPLY]
        assert speech.spoken == [strip_label(text) for text in ctx.sent]

    asyncio.run(run())


def test_speech_uses_checked_reply_not_unchecked_model_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ModelAsk(Ask):
        @override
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
        assert [strip_label(text) for text in ctx.sent] == speech.spoken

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
        flags = {
            "view_channel": True,
            "send_messages": True,
            "attach_files": True,
            "send_voice_messages": True,
        }
        permissions = SimpleNamespace(**{**flags, missing: False})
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


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "*stares at the orange.* the orange has hired a lawyer. *looks away.*",
            (
                Part(narrator=True, text="stares at the orange."),
                Part(narrator=False, text="the orange has hired a lawyer."),
                Part(narrator=True, text="looks away."),
            ),
        ),
        (
            "yes, the water is always warm. *sinks deeper into the hot spring*",
            (
                Part(narrator=False, text="yes, the water is always warm."),
                Part(narrator=True, text="sinks deeper into the hot spring"),
            ),
        ),
        (
            "**warm water.** `*not an action*`",
            (Part(narrator=False, text="warm water."),),
        ),
        ("```*not speech*```", ()),
    ],
)
def test_captain_requested_narrator_actions_keep_their_order(
    text: str,
    expected: tuple[Part, ...],
) -> None:
    assert speech_parts(text, {}) == expected


def test_later_role_failure_keeps_text_and_uploads_no_partial_clip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailedPart(Kokoro):
        def __init__(self) -> None:
            super().__init__()
            self.requests: list[tuple[str, str]] = []

        @override
        async def start(self) -> None:
            return None

        @override
        async def request_wav(
            self, text: str, voice: str, speed: float = 1
        ) -> dict[str, Any]:
            del speed
            self.requests.append((text, voice))
            if len(self.requests) > 1:
                msg = "second segment failed"
                raise RuntimeError(msg)
            fixture = Path(__file__).parent / "fixtures/kokoro-warm-water.wav"
            return {"wav_base64": base64.b64encode(fixture.read_bytes()).decode()}

    async def run() -> None:
        uploads: list[int] = []

        async def unexpected_upload(ctx: object, clip: object, nonce: int) -> None:
            del ctx, clip
            uploads.append(nonce)

        monkeypatch.setattr(speech_module, "upload", unexpected_upload)
        worker = FailedPart()
        speech = Speech(worker)
        ctx = Context()
        text = "*stares at the orange.* the orange has hired a lawyer. *looks away.*"
        ctx.sent.append(text)
        await speech.submit(
            context(ctx),
            text,
            cast("discord.Message", SimpleNamespace(id=11)),
        )
        _ = await asyncio.gather(*speech.tasks)
        assert ctx.sent == [text, messages.SPEECH_FAILED]
        assert not uploads
        assert worker.requests == [
            ("stares at the orange.", "af_heart"),
            ("the orange has hired a lawyer.", DEFAULT_VOICE),
        ]
        await speech.close()

    asyncio.run(run())
