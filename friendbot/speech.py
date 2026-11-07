import asyncio
import base64
import io
import json
import logging
import math
import re
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import discord
from discord.ext import commands
from discord.http import Route

from friendbot import messages, ui
from friendbot.limits import can_post
from friendbot.personas import Voice

log = logging.getLogger(__name__)
MAX_PENDING = 4
HISTORY = 1024
MAX_WAVEFORM = 256
MAX_USER_ID_DIGITS = 20
VOICE_MESSAGE_FLAG = 8192


@dataclass(frozen=True)
class Clip:
    data: bytes
    duration: float
    waveform: bytes


@dataclass(frozen=True)
class Part:
    narrator: bool
    text: str


class Worker(Protocol):
    async def synthesize(
        self, parts: Sequence[Part], voice: Voice | None = None
    ) -> Clip: ...
    async def close(self) -> None: ...


def speech_source(text: str) -> str:
    text = re.sub(r"(`+)[\s\S]*?(?:\1|$)", " ", text)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    result = re.sub(r"<?https?://[^\s>]+>?", " ", text)
    assert len(result) <= len(text), "source never grows"
    assert result.count("\n") <= text.count("\n"), "no newlines are added"
    return result


def speech_text(text: str, names: dict[str, str]) -> str:
    text = speech_source(text)
    text = re.sub(r"<(@!?|@&|#)(\d+)>", lambda m: names.get(m[2], "someone"), text)
    text = re.sub(r"<a?:(\w+):\d+>", r"\1", text)
    text = re.sub(r"<[^>]*>", " ", text)
    text = re.sub(r"(?m)^\s*(?:#{1,6}|>|-#|[-+])\s*", "", text)
    text = re.sub(r"[*_~|]", "", text)
    text = " ".join(text.split())
    result = text if any(char.isalnum() for char in text) else ""
    assert not result or result == " ".join(result.split()), "spaces are single"
    assert not result or any(char.isalnum() for char in result), "text is spoken"
    return result


def speech_parts(text: str, names: dict[str, str]) -> tuple[Part, ...]:
    pieces = re.split(
        r"(?<![\\*])\*(?!\*)(.+?)(?<![\\*])\*(?!\*)",
        speech_source(text),
        flags=re.DOTALL,
    )
    parts: list[Part] = []
    for index, piece in enumerate(pieces):
        spoken = speech_text(piece, names)
        if not spoken:
            continue
        narrator = bool(index % 2)
        if parts and parts[-1].narrator == narrator:
            previous = parts.pop()
            spoken = f"{previous.text} {spoken}"
        parts.append(Part(narrator, spoken))
    assert len(parts) <= len(pieces), "parts come from pieces"
    assert all(part.text for part in parts), "every part has text"
    return tuple(parts)


def names_in(ctx: commands.Context[commands.Bot]) -> dict[str, str]:
    names = {str(user.id): user.display_name for user in ctx.message.mentions}
    if ctx.guild is not None:
        names.update({str(role.id): role.name for role in ctx.guild.roles})
        names.update({str(channel.id): channel.name for channel in ctx.guild.channels})
        names.update({str(user.id): user.display_name for user in ctx.guild.members})
    assert all(key.isdecimal() for key in names), "keys are ids"
    assert all(len(key) <= MAX_USER_ID_DIGITS for key in names), "ids are short"
    return names


def permitted(ctx: commands.Context[commands.Bot]) -> bool:
    assert MAX_PENDING > 0, "pending limit is positive"
    assert HISTORY > 0, "history size is positive"
    if not can_post(ctx.channel):
        return False
    if ctx.guild is None:
        return True
    member = ctx.guild.me
    permissions = ctx.channel.permissions_for(member)
    send = (
        permissions.send_messages_in_threads
        if isinstance(ctx.channel, discord.Thread)
        else permissions.send_messages
    )
    return bool(
        permissions.view_channel
        and send
        and permissions.attach_files
        and permissions.send_voice_messages
    )


def voice_payload(clip: Clip, nonce: int) -> dict[str, object]:
    if (
        not clip.data
        or not math.isfinite(clip.duration)
        or clip.duration <= 0
        or not 1 <= len(clip.waveform) <= MAX_WAVEFORM
    ):
        msg = "Invalid speech audio metadata"
        raise ValueError(msg)
    payload: dict[str, object] = {
        "flags": VOICE_MESSAGE_FLAG,
        "nonce": str(nonce),
        "enforce_nonce": True,
        "allowed_mentions": {"parse": []},
        "attachments": [
            {
                "id": 0,
                "filename": "voice-message.ogg",
                "duration_secs": clip.duration,
                "waveform": base64.b64encode(clip.waveform).decode("ascii"),
            }
        ],
    }
    assert payload["flags"] == VOICE_MESSAGE_FLAG, "payload is a voice message"
    assert len(clip.waveform) <= MAX_WAVEFORM, "waveform fits"
    return payload


async def upload(ctx: commands.Context[commands.Bot], clip: Clip, nonce: int) -> None:
    payload = voice_payload(clip, nonce)
    assert payload["enforce_nonce"] is True, "nonce is enforced"
    assert clip.data, "clip has audio"
    file = discord.File(io.BytesIO(clip.data), filename="voice-message.ogg")
    try:
        form = [
            {"name": "payload_json", "value": json.dumps(payload)},
            {
                "name": "files[0]",
                "value": file.fp,
                "filename": file.filename,
                "content_type": "audio/ogg",
            },
        ]
        await ctx.bot.http.request(
            Route("POST", "/channels/{channel_id}/messages", channel_id=ctx.channel.id),
            files=[file],
            form=form,
        )
    finally:
        file.close()
        file.fp.close()


class Speech:
    def __init__(self, worker: Worker) -> None:
        super().__init__()
        self.worker = worker
        self.lock = asyncio.Lock()
        self.tasks: set[asyncio.Task[None]] = set()
        self.seen: deque[int] = deque(maxlen=HISTORY)
        assert self.seen.maxlen == HISTORY, "history is bounded"
        assert not self.tasks, "no tasks at start"

    async def submit(
        self,
        ctx: commands.Context[commands.Bot],
        text: str,
        message: discord.Message,
        voice: Voice | None = None,
    ) -> None:
        if message.id in self.seen or not can_post(ctx.channel):
            return
        self.seen.append(message.id)
        assert len(self.tasks) <= MAX_PENDING, "pending tasks are bounded"
        spoken = speech_parts(text, names_in(ctx))
        if not spoken:
            return
        assert all(part.text for part in spoken), "every part has text"
        if len(self.tasks) >= MAX_PENDING:
            await self.notice(ctx, messages.SPEECH_BUSY)
            return
        if not permitted(ctx):
            await self.notice(ctx, messages.SPEECH_PERMISSION)
            return
        assert not self.lock.locked() or self.tasks, "a locked queue has tasks"
        assert self.seen[-1] == message.id, "message is remembered"
        task = asyncio.create_task(
            self.post(ctx, spoken, message.id, time.perf_counter(), voice)
        )
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def notice(self, ctx: commands.Context[commands.Bot], text: str) -> None:
        assert MAX_PENDING >= 1, "pending limit is positive"
        assert HISTORY >= 1, "history size is positive"
        if not can_post(ctx.channel):
            return
        try:
            _ = await ctx.reply(view=ui.card(text, ui.CAPY), allowed_mentions=ui.NONE)
        except discord.HTTPException:
            log.exception("Speech notice failed")

    async def post(
        self,
        ctx: commands.Context[commands.Bot],
        text: Sequence[Part],
        nonce: int,
        queued: float,
        voice: Voice | None = None,
    ) -> None:
        async with self.lock:
            assert self.lock.locked(), "post holds the lock"
            assert len(self.tasks) <= MAX_PENDING, "pending tasks are bounded"
            log.info("Speech queue_secs=%.3f", time.perf_counter() - queued)
            try:
                if not permitted(ctx):
                    await self.notice(ctx, messages.SPEECH_PERMISSION)
                    return
                clip = await self.worker.synthesize(text, voice)
                if permitted(ctx):
                    started = time.perf_counter()
                    await upload(ctx, clip, nonce)
                    log.info("Speech upload_secs=%.3f", time.perf_counter() - started)
            except Exception:
                log.exception("Speech generation or upload failed; not retrying")
                await self.notice(ctx, messages.SPEECH_FAILED)

    async def close(self) -> None:
        tasks = tuple(self.tasks)
        assert len(tasks) <= MAX_PENDING, "pending tasks are bounded"
        for task in tasks:
            _ = task.cancel()
        _ = await asyncio.gather(*tasks, return_exceptions=True)
        assert all(task.done() for task in tasks), "tasks are finished"
        await self.worker.close()
