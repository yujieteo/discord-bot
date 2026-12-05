import asyncio
import base64
import io
import json
import logging
import math
import re
import time
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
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
    return re.sub(r"<?https?://[^\s>]+>?", " ", text)


def speech_text(text: str, names: dict[str, str]) -> str:
    text = speech_source(text)
    text = re.sub(r"<(@!?|@&|#)(\d+)>", lambda m: names.get(m[2], "someone"), text)
    text = re.sub(r"<a?:(\w+):\d+>", r"\1", text)
    text = re.sub(r"<[^>]*>", " ", text)
    text = re.sub(r"(?m)^\s*(?:#{1,6}|>|-#|[-+])\s*", "", text)
    text = re.sub(r"[*_~|]", "", text)
    text = " ".join(text.split())
    return text if any(char.isalnum() for char in text) else ""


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
    return tuple(parts)


def names_in(ctx: commands.Context[commands.Bot], text: str) -> dict[str, str]:
    names = {str(user.id): user.display_name for user in ctx.message.mentions}
    guild = ctx.guild
    for key in set(re.findall(r"<(?:@!?|@&|#)(\d+)>", text)) - set(names):
        found = None
        if guild is not None:
            number = int(key)
            found = (
                guild.get_member(number)
                or guild.get_role(number)
                or guild.get_channel(number)
            )
        if found is not None:
            names[key] = getattr(found, "display_name", found.name)
    return names


def permitted(ctx: commands.Context[commands.Bot]) -> bool:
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
    return payload


async def upload(ctx: commands.Context[commands.Bot], clip: Clip, nonce: int) -> None:
    payload = voice_payload(clip, nonce)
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
        self.worker = worker
        self.lock = asyncio.Lock()
        self.tasks: set[asyncio.Task[None]] = set()
        self.seen: deque[int] = deque(maxlen=HISTORY)

    async def submit(
        self,
        ctx: commands.Context[commands.Bot],
        text: str,
        message: discord.Message,
        voice: Voice | None = None,
        *,
        custom_synth: Callable[[], Awaitable[Clip]] | None = None,
    ) -> None:
        if message.id in self.seen or not can_post(ctx.channel):
            return
        self.seen.append(message.id)
        spoken = speech_parts(text, names_in(ctx, text))
        if not spoken:
            return
        if len(self.tasks) >= MAX_PENDING:
            await self.notice(ctx, messages.SPEECH_BUSY)
            return
        if not permitted(ctx):
            await self.notice(ctx, messages.SPEECH_PERMISSION)
            return
        task = asyncio.create_task(
            self.post(
                ctx,
                spoken,
                message.id,
                time.perf_counter(),
                voice,
                custom_synth=custom_synth,
            )
        )
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def notice(self, ctx: commands.Context[commands.Bot], text: str) -> None:
        if not can_post(ctx.channel):
            return
        try:
            await ctx.reply(view=ui.card(text, ui.CAPY), allowed_mentions=ui.NONE)
        except discord.HTTPException:
            log.exception("Speech notice failed")

    async def post(
        self,
        ctx: commands.Context[commands.Bot],
        text: Sequence[Part],
        nonce: int,
        queued: float,
        voice: Voice | None = None,
        *,
        custom_synth: Callable[[], Awaitable[Clip]] | None = None,
    ) -> None:
        async with self.lock:
            log.info("Speech queue_secs=%.3f", time.perf_counter() - queued)
            try:
                if not permitted(ctx):
                    await self.notice(ctx, messages.SPEECH_PERMISSION)
                    return
                clip: Clip | None = None
                if custom_synth is not None:
                    try:
                        clip = await custom_synth()
                    except Exception:
                        log.warning(
                            "Super voice-note synthesis failed; falling back to Kokoro",
                            exc_info=True,
                        )
                if clip is None:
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
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.worker.close()
