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

from friendbot import messages
from friendbot.limits import can_post
from friendbot.personas import Voice

log = logging.getLogger(__name__)
MAX_PENDING = 4
HISTORY = 1024
MAX_WAVEFORM = 256
VOICE_MESSAGE_FLAG = 8192
CAPY_ACCENT_COLOUR = 0xC68E5A
NO_MENTIONS = discord.AllowedMentions.none()
NOTICE_TEXT_LIMIT = 4000


@dataclass(frozen=True, slots=True)
class Clip:
    data: bytes
    duration: float
    waveform: bytes


@dataclass(frozen=True, slots=True)
class Part:
    narrator: bool
    text: str


class Worker(Protocol):
    async def synthesize(
        self, parts: Sequence[Part], voice: Voice | None = None
    ) -> Clip: ...
    async def close(self) -> None: ...


_CURRENCY_MAP: dict[str, tuple[str, str, str, str]] = {
    "$": ("dollar", "dollars", "cent", "cents"),
    "€": ("euro", "euros", "cent", "cents"),
    "£": ("pound", "pounds", "penny", "pence"),
    "¥": ("yen", "yen", "", ""),
}
_ORDINALS: dict[str, str] = {
    "1st": "first",
    "2nd": "second",
    "3rd": "third",
    "4th": "fourth",
    "5th": "fifth",
    "6th": "sixth",
    "7th": "seventh",
    "8th": "eighth",
    "9th": "ninth",
    "10th": "tenth",
    "11th": "eleventh",
    "12th": "twelfth",
}
_ABBREV_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\be\.g\.(?=\s|$)", re.IGNORECASE), "for example"),
    (re.compile(r"\bi\.e\.(?=\s|$)", re.IGNORECASE), "that is"),
    (re.compile(r"\betc\.(?=\s|$)", re.IGNORECASE), "et cetera"),
    (re.compile(r"\bvs\.?(?=\s|$)", re.IGNORECASE), "versus"),
    (re.compile(r"\bDr\.(?=\s+[A-Z])"), "Doctor"),
    (re.compile(r"\bMr\.(?=\s+[A-Z])"), "Mister"),
    (re.compile(r"\bMrs\.(?=\s+[A-Z])"), "Missus"),
    (re.compile(r"\bMs\.(?=\s+[A-Z])"), "Miz"),
    (re.compile(r"\bProf\.(?=\s+[A-Z])"), "Professor"),
    (re.compile(r"\bSt\.(?=\s+[A-Z])"), "Saint"),
)
_SLANG_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\birl\b", re.IGNORECASE), "in real life"),
    (re.compile(r"\btbh\b", re.IGNORECASE), "to be honest"),
    (re.compile(r"\bngl\b", re.IGNORECASE), "not gonna lie"),
    (re.compile(r"\bidk\b", re.IGNORECASE), "I don't know"),
    (re.compile(r"\bsmh\b", re.IGNORECASE), "shaking my head"),
    (re.compile(r"\bimo\b", re.IGNORECASE), "in my opinion"),
    (re.compile(r"\bfyi\b", re.IGNORECASE), "for your information"),
    (re.compile(r"\bbrb\b", re.IGNORECASE), "be right back"),
)
_UNIT_PATTERN = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(ms|fps|km|kg|mb|gb|tb|khz|hz)\b", re.IGNORECASE
)
_UNIT_NAMES: dict[str, tuple[str, str]] = {
    "ms": ("millisecond", "milliseconds"),
    "fps": ("frame per second", "frames per second"),
    "km": ("kilometer", "kilometers"),
    "kg": ("kilogram", "kilograms"),
    "mb": ("megabyte", "megabytes"),
    "gb": ("gigabyte", "gigabytes"),
    "tb": ("terabyte", "terabytes"),
    "khz": ("kilohertz", "kilohertz"),
    "hz": ("hertz", "hertz"),
}


def _replace_currency(match: re.Match[str]) -> str:
    sym = match.group(1)
    whole_str = match.group(2).replace(",", "")
    frac_str = match.group(3)
    sing, plur, sub_sing, sub_plur = _CURRENCY_MAP[sym]
    whole = int(whole_str)
    unit = sing if whole == 1 else plur
    if frac_str and sub_sing:
        cents = int(frac_str)
        if cents > 0:
            sub = sub_sing if cents == 1 else sub_plur
            return f"{whole} {unit} and {cents} {sub}"
    return f"{whole} {unit}"


def _replace_time(match: re.Match[str]) -> str:
    hour = int(match.group(1))
    minute = int(match.group(2))
    meridiem = "a m" if match.group(3).lower() == "am" else "p m"
    if minute == 0:
        return f"{hour} {meridiem}"
    if minute < 10:
        return f"{hour} oh {minute} {meridiem}"
    return f"{hour} {minute} {meridiem}"


def _replace_unit(match: re.Match[str]) -> str:
    num = match.group(1)
    unit = match.group(2).lower()
    sing, plur = _UNIT_NAMES[unit]
    return f"{num} {sing if num == '1' else plur}"


def normalize_for_speech(text: str) -> str:
    """Normalize currency, times, percentages, units, ordinals, and titles for TTS."""
    text = re.sub(
        r"([$€£¥])(\d{1,3}(?:,\d{3})*|\d+)(?:\.(\d{2}))?\b",
        _replace_currency,
        text,
    )
    text = re.sub(
        r"(-?\d+(?:\.\d+)?)\s*°\s*([CF])\b",
        lambda m: (
            f"{m.group(1)} degrees {'Celsius' if m.group(2) == 'C' else 'Fahrenheit'}"
        ),
        text,
    )
    text = re.sub(r"(\d+(?:\.\d+)?)%", r"\1 percent", text)
    text = re.sub(
        r"\b(1[0-2]|0?[1-9]):([0-5]\d)\s*(am|pm)\b",
        _replace_time,
        text,
        flags=re.IGNORECASE,
    )
    text = _UNIT_PATTERN.sub(_replace_unit, text)
    text = re.sub(
        r"\b(1st|2nd|3rd|[4-9]th|1[0-2]th)\b",
        lambda m: _ORDINALS[m.group(1).lower()],
        text,
        flags=re.IGNORECASE,
    )
    for pattern, repl in _ABBREV_RULES:
        text = pattern.sub(repl, text)
    for pattern, repl in _SLANG_RULES:
        text = pattern.sub(repl, text)
    text = re.sub(r"(?<=\w)\s*&\s*(?=\w)", " and ", text)
    return " ".join(text.split())


_CUSTOM_EMOJI_PATTERN = re.compile(r"<a?:(\w+):\d+>")
_REPEATED_CHAR_PATTERN = re.compile(r"(.)\1{5,}")
_REPEATED_WORD_PATTERN = re.compile(r"\b([A-Za-z]{1,6})(?:\s+\1){3,}\b", re.IGNORECASE)
MAX_CUSTOM_EMOJI_NAMES = 3


def _clean_custom_emojis(text: str) -> str:
    """Turn Discord custom emojis into readable words while blocking emoji-wall spam."""
    seen_count = 0
    last_name = ""

    def repl(match: re.Match[str]) -> str:
        nonlocal seen_count, last_name
        raw_name = match.group(1).strip("_")
        readable = " ".join(raw_name.replace("_", " ").split())
        if not readable:
            return " "
        key = readable.casefold()
        if key == last_name:
            return " "
        if seen_count >= MAX_CUSTOM_EMOJI_NAMES:
            return " "
        seen_count += 1
        last_name = key
        return f" {readable} "

    return _CUSTOM_EMOJI_PATTERN.sub(repl, text)


def collapse_spam_runs(text: str) -> str:
    """Keep exaggerated letters/laughs fun without letting walls lock VC for 30s."""
    text = _REPEATED_CHAR_PATTERN.sub(lambda m: m.group(1) * 4, text)
    return _REPEATED_WORD_PATTERN.sub(
        lambda m: f"{m.group(1)} {m.group(1)} {m.group(1)}", text
    )


def speech_source(text: str) -> str:
    text = re.sub(r"(`+)[\s\S]*?(?:\1|$)", " ", text)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    return re.sub(r"<?https?://[^\s>]+>?", " ", text)


def speech_text(text: str, names: dict[str, str]) -> str:
    text = speech_source(text)
    text = re.sub(r"<(@!?|@&|#)(\d+)>", lambda m: names.get(m[2], "someone"), text)
    text = _clean_custom_emojis(text)
    text = re.sub(r"<[^>]*>", " ", text)
    text = re.sub(r"(?m)^\s*(?:#{1,6}|>|-#|[-+])\s*", "", text)
    text = re.sub(r"[*_~|]", "", text)
    text = normalize_for_speech(text)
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


def names_in_message(message: discord.Message, text: str) -> dict[str, str]:
    mentions = getattr(message, "mentions", None) or ()
    names = {str(user.id): user.display_name for user in mentions}
    guild = getattr(message, "guild", None)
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


def names_in(ctx: commands.Context[commands.Bot], text: str) -> dict[str, str]:
    return names_in_message(ctx.message, text)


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
        body = text or " "
        if len(body) > NOTICE_TEXT_LIMIT:
            body = body[: NOTICE_TEXT_LIMIT - 1].rstrip() + "…"
        view = discord.ui.LayoutView(timeout=None)
        view.add_item(
            discord.ui.Container(
                discord.ui.TextDisplay(body),
                accent_colour=CAPY_ACCENT_COLOUR,
            )
        )
        try:
            await ctx.reply(view=view, allowed_mentions=NO_MENTIONS)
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
