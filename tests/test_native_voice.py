import asyncio
import base64
import json
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import discord
import pytest
from aiohttp import BodyPartReader, web
from discord.http import HTTPClient, Route

from friendbot import messages
from friendbot import speech as speech_module
from friendbot.kokoro import encode
from friendbot.personas import Voice
from friendbot.speech import Clip, Part, Speech, upload, voice_payload
from tests.said import said

if TYPE_CHECKING:
    import io
    from collections.abc import Sequence

    from discord.ext import commands

FIXTURE = Path(__file__).parent / "fixtures/kokoro-warm-water.wav"


class NativeCapture:
    def __init__(self) -> None:
        super().__init__()
        self.seen: dict[str, object] = {}

    async def login(self, _: web.Request) -> web.Response:
        return web.json_response({"id": "8", "username": "capyslop", "bot": True})

    async def receive(self, request: web.Request) -> web.Response:
        parts = await request.multipart()
        payload = await parts.next()
        assert isinstance(payload, BodyPartReader)
        assert payload.name == "payload_json"
        self.seen["payload"] = json.loads(await payload.text())
        audio = await parts.next()
        assert isinstance(audio, BodyPartReader)
        assert audio.name == "files[0]"
        assert audio.filename == "voice-message.ogg"
        assert audio.headers["Content-Type"] == "audio/ogg"
        self.seen["audio"] = bytes(await audio.read())
        assert await parts.next() is None
        return web.json_response({"id": "12", "flags": 8192})


def assert_native_payload(seen: dict[str, object], clip: Clip) -> None:
    assert seen["audio"] == clip.data
    assert seen["payload"] == voice_payload(clip, 11)
    payload = cast("dict[str, object]", seen["payload"])
    assert payload["flags"] == 8192
    assert "content" not in payload
    assert payload["nonce"] == "11"
    assert payload["enforce_nonce"] is True
    attachments = cast("list[dict[str, object]]", payload["attachments"])
    assert len(attachments) == 1
    assert attachments[0]["id"] == 0
    assert attachments[0]["duration_secs"] == clip.duration
    assert base64.b64decode(str(attachments[0]["waveform"])) == clip.waveform


def test_real_http_client_sends_one_native_audio_attachment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        capture = NativeCapture()
        clip = await encode(FIXTURE.read_bytes())

        app = web.Application()
        _ = app.router.add_get("/users/@me", capture.login)
        _ = app.router.add_post("/channels/10/messages", capture.receive)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        monkeypatch.setattr(Route, "BASE", f"http://127.0.0.1:{runner.addresses[0][1]}")
        client = HTTPClient(asyncio.get_running_loop())
        try:
            _ = await client.static_login("isolated-test-bot")
            ctx = cast(
                "commands.Context[commands.Bot]",
                SimpleNamespace(
                    bot=SimpleNamespace(http=client), channel=SimpleNamespace(id=10)
                ),
            )
            await upload(ctx, clip, 11)
        finally:
            await client.close()
            await runner.cleanup()
        assert_native_payload(capture.seen, clip)

    asyncio.run(run())


def test_failed_upload_closes_audio_and_does_not_retry() -> None:
    async def run() -> None:
        streams: list[io.BufferedIOBase] = []
        clip = await encode(FIXTURE.read_bytes())

        async def request(
            route: object, *, files: list[discord.File], form: object
        ) -> None:
            del route, form
            streams.append(files[0].fp)
            msg = "connection outcome unknown"
            raise OSError(msg)

        ctx = cast(
            "commands.Context[commands.Bot]",
            SimpleNamespace(
                bot=SimpleNamespace(http=SimpleNamespace(request=request)),
                channel=SimpleNamespace(id=10),
            ),
        )
        with pytest.raises(OSError, match="outcome unknown"):
            await upload(ctx, clip, 11)
        assert len(streams) == 1
        assert streams[0].closed

    asyncio.run(run())


class FixedWorker:
    def __init__(self, clip: Clip) -> None:
        super().__init__()
        self.clip = clip

    async def synthesize(
        self, parts: "Sequence[Part]", voice: Voice | None = None
    ) -> Clip:
        assert voice is None
        assert tuple(parts) == (Part(narrator=False, text="warm water."),)
        return self.clip

    async def close(self) -> None:
        return None


async def exercise_upload_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    clip = await encode(FIXTURE.read_bytes())
    attempts: list[int] = []
    sent = ["warm water."]

    async def fail(ctx: object, audio: Clip, nonce: int) -> None:
        del ctx
        assert audio is clip
        attempts.append(nonce)
        msg = "upload outcome unknown"
        raise OSError(msg)

    async def reply(**kw: object) -> None:
        sent.append(said(None, kw.get("view")))

    monkeypatch.setattr(speech_module, "upload", fail)
    ctx = cast(
        "commands.Context[commands.Bot]",
        SimpleNamespace(
            guild=None,
            channel=SimpleNamespace(id=10, guild=None),
            message=SimpleNamespace(mentions=[]),
            reply=reply,
        ),
    )
    speech = Speech(FixedWorker(clip))
    message = cast("discord.Message", SimpleNamespace(id=11))
    await speech.submit(ctx, "warm water.", message)
    _ = await asyncio.gather(*speech.tasks)
    await speech.submit(ctx, "warm water.", message)
    await speech.close()
    assert sent == ["warm water.", messages.SPEECH_FAILED]
    assert attempts == [11]


def test_upload_failure_keeps_transcript_and_never_replays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asyncio.run(exercise_upload_failure(monkeypatch))
