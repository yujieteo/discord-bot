import asyncio
import contextlib
import io
import logging
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, override

import discord
from discord.ext import commands

from friendbot import ui
from friendbot.autotune import (
    DEFAULT_STYLE,
    SING_STYLES,
    STYLES_BY_KEY,
    SingStyle,
    parse_sing_input,
)
from friendbot.gemini_live import (
    GeminiConfigError,
    GeminiQuotaError,
    StreamingPCMSource,
    gemini_voice_for,
)
from friendbot.limits import can_post, can_use_super
from friendbot.personas import Voice
from friendbot.speech import names_in, speech_text

log = logging.getLogger(__name__)

MAX_TTS_CHARS = 500
MAX_SING_CHARS = 240
MAX_CLAUSE_CHARS = 70
MIN_CLAUSE_CHARS = 20
MAX_QUEUE = 8
IDLE_SECONDS = 900.0
FRAME_BYTES = 3840
PCM_BYTES_PER_SEC = 48000 * 4
SPEAK_EMOJI = "🔊"
SING_EMOJI = "🎵"
SUPER_EMOJI = "✨"
SKIP_EMOJI = "⏭️"
SUPER_SPEAK_PREFIX = re.compile(r"^\??(?:tts|say|speak)\b\s*", re.IGNORECASE)
SUPER_SING_PREFIX = re.compile(r"^\??(?:sing|autotune)\b\s*", re.IGNORECASE)
SUPER_COMMAND_PATTERN = re.compile(r"^\??([a-zA-Z]+)(?:\s+(.*))?$", re.DOTALL)
SUPER_SUBCOMMANDS: dict[str, str] = {
    "ask": "ask",
    "review": "review",
    "court": "court",
    "draw": "draw",
    "paint": "draw",
    "sketch": "draw",
    "givecapy": "givecapy",
    "give": "givecapy",
    "remix": "remix",
    "translate": "translate",
    "trans": "translate",
    "tr": "translate",
    "sing": "sing",
    "autotune": "sing",
    "tts": "tts",
    "say": "tts",
    "speak": "tts",
}
DEFAULT_PRESET = "heart"
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
CLAUSE_SPLIT = re.compile(r"(?<=[;:,])\s+")

type VoiceTarget = discord.VoiceChannel | discord.StageChannel


@dataclass(frozen=True)
class Preset:
    key: str
    label: str
    voice: Voice


PRESETS: tuple[Preset, ...] = (
    Preset("heart", "Heart · warm female (default)", Voice("af_heart", 0, 1.0)),
    Preset("bella", "Bella · clear female", Voice("af_bella", 0, 1.0)),
    Preset("nova", "Nova · bright female", Voice("af_nova", 0, 1.0)),
    Preset("sky", "Sky · light female", Voice("af_sky", 0, 1.0)),
    Preset("emma", "Emma · British female", Voice("bf_emma", 0, 1.0)),
    Preset("michael", "Michael · warm male", Voice("am_michael", 0, 1.0)),
    Preset("adam", "Adam · clear male", Voice("am_adam", 0, 1.0)),
    Preset("fenrir", "Fenrir · deep male", Voice("am_fenrir", 0, 1.0)),
    Preset("puck", "Puck · lively male", Voice("am_puck", 0, 1.0)),
    Preset("george", "George · British male", Voice("bm_george", 0, 1.0)),
    Preset("grandpa", "Grandpa · capyslop voice", Voice("am_onyx", -2, 0.8)),
)
PRESETS_BY_KEY: dict[str, Preset] = {preset.key: preset for preset in PRESETS}
KOKORO_VOICES: frozenset[str] = frozenset(
    {
        "af_alloy",
        "af_aoede",
        "af_bella",
        "af_heart",
        "af_jessica",
        "af_kore",
        "af_nicole",
        "af_nova",
        "af_river",
        "af_sarah",
        "af_sky",
        "am_adam",
        "am_echo",
        "am_eric",
        "am_fenrir",
        "am_liam",
        "am_michael",
        "am_onyx",
        "am_puck",
        "am_santa",
        "bf_alice",
        "bf_emma",
        "bf_isabella",
        "bf_lily",
        "bm_daniel",
        "bm_fable",
        "bm_george",
        "bm_lewis",
        "ef_dora",
        "em_alex",
        "em_santa",
        "ff_siwis",
        "hf_alpha",
        "hf_beta",
        "hm_omega",
        "hm_psi",
        "if_sara",
        "im_nicola",
        "jf_alpha",
        "jf_gongitsune",
        "jf_nezumi",
        "jf_tebukuro",
        "jm_kumo",
        "pf_dora",
        "pm_alex",
        "pm_santa",
        "zf_xiaobei",
        "zf_xiaoni",
        "zf_xiaoxiao",
        "zf_xiaoyi",
        "zm_yunjian",
        "zm_yunxi",
        "zm_yunxia",
        "zm_yunyang",
    }
)


class PcmWorker(Protocol):
    async def start(self) -> None: ...
    async def synthesize_pcm(self, text: str, voice: Voice) -> bytes: ...
    async def synthesize_sing_pcm(
        self,
        text: str,
        voice: Voice,
        style: SingStyle,
        notes: Sequence[int] | None = None,
    ) -> bytes: ...


class SuperWorker(Protocol):
    def available(self) -> bool: ...
    async def stream_into(
        self,
        source: StreamingPCMSource,
        text: str,
        voice: Voice,
        *,
        sing: bool = False,
        translate_to: str = "",
    ) -> float: ...
    async def close(self) -> None: ...


@dataclass(frozen=True)
class Utterance:
    text: str
    voice: Voice
    ctx: commands.Context[commands.Bot]
    enqueued_at: float
    sing_style: SingStyle | None = None
    sing_notes: tuple[int, ...] | None = None
    use_super: bool = False
    super_sing: bool = False
    translate_to: str = ""


class GuildQueue:
    def __init__(self) -> None:
        self.items: asyncio.Queue[Utterance] = asyncio.Queue(maxsize=MAX_QUEUE)
        self.worker: asyncio.Task[None] | None = None
        self.skip_requested = False
        self.active_stream: StreamingPCMSource | None = None


def resolve_voice(name: str) -> tuple[str, Voice] | None:
    key = name.strip().casefold()
    if key in PRESETS_BY_KEY:
        preset = PRESETS_BY_KEY[key]
        return preset.label, preset.voice
    if key in KOKORO_VOICES:
        return key, Voice(key, 0, 1.0)
    return None


def pad_pcm(pcm: bytes) -> bytes:
    remainder = len(pcm) % FRAME_BYTES
    if remainder:
        return pcm + b"\x00" * (FRAME_BYTES - remainder)
    return pcm


def split_clauses(text: str, *, max_clause: int = MAX_CLAUSE_CHARS) -> tuple[str, ...]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return ()
    if len(cleaned) <= max_clause:
        return (cleaned,)
    raw_parts: list[str] = []
    for sentence in SENTENCE_SPLIT.split(cleaned):
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) <= max_clause:
            raw_parts.append(sentence)
            continue
        for clause in CLAUSE_SPLIT.split(sentence):
            clause = clause.strip()
            if clause:
                raw_parts.append(clause)
    merged: list[str] = []
    for part in raw_parts:
        if (
            merged
            and (len(merged[-1]) < MIN_CLAUSE_CHARS or len(part) < MIN_CLAUSE_CHARS)
            and len(merged[-1]) + 1 + len(part) <= max_clause
        ):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return tuple(merged) or (cleaned,)


def target_channel(ctx: commands.Context[commands.Bot]) -> VoiceTarget | None:
    if isinstance(ctx.author, discord.Member):
        state = ctx.author.voice
        if state is not None and state.channel is not None:
            return state.channel
    if isinstance(ctx.channel, discord.VoiceChannel | discord.StageChannel):
        return ctx.channel
    return None


def can_speak_in(guild: discord.Guild, channel: VoiceTarget) -> bool:
    permissions = channel.permissions_for(guild.me)
    return bool(permissions.view_channel and permissions.connect and permissions.speak)


def guild_voice_client(guild: discord.Guild) -> discord.VoiceClient | None:
    client = guild.voice_client
    return client if isinstance(client, discord.VoiceClient) else None


def dave_telemetry(vc: discord.VoiceClient) -> tuple[int, bool]:
    conn = getattr(vc, "_connection", None)
    if conn is None:
        return 0, False
    version = int(getattr(conn, "dave_protocol_version", 0) or 0)
    can_encrypt = bool(getattr(conn, "can_encrypt", False))
    return version, can_encrypt


def parse_super_input(raw: str) -> tuple[bool, str]:
    stripped = raw.strip()
    if not stripped:
        return False, ""
    if SUPER_SING_PREFIX.match(stripped):
        return True, SUPER_SING_PREFIX.sub("", stripped, count=1).strip()
    if SUPER_SPEAK_PREFIX.match(stripped):
        return False, SUPER_SPEAK_PREFIX.sub("", stripped, count=1).strip()
    return False, stripped


def parse_super_command(raw: str) -> tuple[str, str]:
    stripped = raw.strip()
    if not stripped:
        return "help", ""
    match = SUPER_COMMAND_PATTERN.match(stripped)
    if match is not None:
        token = match.group(1).casefold()
        mapped = SUPER_SUBCOMMANDS.get(token)
        if mapped is not None:
            return mapped, (match.group(2) or "").strip()
    return "tts", stripped


def parse_translate_input(raw: str) -> tuple[str, str]:
    parts = raw.strip().split(None, 1)
    if not parts:
        return "", ""
    if len(parts) == 1:
        return parts[0], ""
    return parts[0], parts[1].strip()


def super_help_card(current_voice: str, gemini_voice: str, *, ready: bool) -> ui.Card:
    status = (
        f"Ready (Gemini Free tier · voice: **{gemini_voice}**, "
        f"mapped from **{current_voice}**, auto-falls back to local models)."
        if ready
        else "Super mode is not configured on this bot yet."
    )
    body = "\n".join(
        [
            "✨ **Super Mode (Gemini Free tier + local fallback)**",
            "Prefix any of these commands with `?super`:",
            "- `?super ?ask <question>` — smarter reply + image vision + voice note",
            "- `?super ?review` — reply to a message or screenshot/meme to grade it",
            "- `?super ?court @friend <claim>` — Gemini-judged comedy court",
            "- `?super ?draw <prompt>` — Gemini art-directed HQ drawing",
            "- `?super ?givecapy <gift>` — Gemini gift judge + art-directed HQ drawing",
            "- `?super ?translate <lang> <text>` — live translated speech in voice",
            "- `?super ?tts (mood) <line>` / `?super ?sing (style) <lyrics>` — "
            "Gemini 4 Live acting & singing",
            "",
            status,
        ]
    )
    actions = (
        ui.Action(
            "💬 Super Ask",
            "super ?ask",
            (ui.Field("Question", "Pip, explain quantum tunneling", long=True),),
            main=True,
        ),
        ui.Action(
            "🎨 Super Draw",
            "super ?draw",
            (ui.Field("Prompt", "capybara astronaut on Saturn", long=True),),
        ),
        ui.Action(
            "🌐 Translate",
            "super ?translate",
            (ui.Field("Language + text", "japanese hello everyone!", long=True),),
        ),
        ui.Action(
            "🎭 Super Act",
            "super ?tts",
            (ui.Field("Line + mood cue", "(excited) we actually won!", long=True),),
        ),
        ui.Action(
            "🎤 Super Sing",
            "super ?sing",
            (ui.Field("Lyrics + style", "(opera) happy birthday to you", long=True),),
        ),
    )
    return ui.Card([body], ui.CAPY, actions=actions)


def sing_help_card(current_voice: str) -> ui.Card:
    lines = [
        "🎵 **Singing mode (DSP pitch-contour autotune)**",
        "Use `?sing <lyrics>`, `?sing <style> <lyrics>`, or explicit notes "
        "like `?sing C4:hap D4:py E4:birth C4:day`.",
        f"Your current voice: **{current_voice}**.",
        "",
        *(
            f"- `{style.key}` — {style.label.split(' · ', 1)[1]}"
            for style in SING_STYLES
        ),
    ]
    actions = (
        ui.Action(
            "🎤 Sing Pop",
            "sing pop",
            (ui.Field("Lyrics", "capybara in the warm spring", long=True),),
            main=True,
        ),
        ui.Action(
            "🤖 T-Pain",
            "sing tpain",
            (ui.Field("Lyrics", "yeah I am singing in voice chat", long=True),),
        ),
        ui.Action(
            "🎭 Opera",
            "sing opera",
            (ui.Field("Lyrics", "bring me another watermelon", long=True),),
        ),
        ui.Action(
            "🎂 Birthday",
            "sing birthday",
            (ui.Field("Lyrics", "happy birthday to you", long=True),),
        ),
    )
    return ui.Card(["\n".join(lines)], ui.CAPY, actions=actions)


def voice_picker_card(body: str) -> ui.Card:
    picks = [[ui.Action(preset.label, f"voice {preset.key}") for preset in PRESETS]]
    actions = (
        ui.Action(
            "🗣️ Speak",
            "tts",
            (ui.Field("Message", "hello everyone", long=True),),
            main=True,
        ),
        ui.Action("⏭️ Skip", "skip"),
        ui.Action("👋 Leave", "leave"),
    )
    return ui.Card(
        [body],
        ui.CAPY,
        actions=actions,
        picks=picks,
        pick="Choose a TTS voice",
    )


class TTS(commands.Cog):
    def __init__(
        self,
        worker: PcmWorker,
        *,
        gemini: SuperWorker | None = None,
        idle_seconds: float = IDLE_SECONDS,
    ) -> None:
        super().__init__()
        self.worker = worker
        self.gemini = gemini
        self.idle_seconds = idle_seconds
        self.voices: dict[tuple[int, int], tuple[str, Voice]] = {}
        self.queues: dict[int, GuildQueue] = {}
        self.locks: dict[int, asyncio.Lock] = {}
        self._warmup: asyncio.Task[None] | None = None
        self.super_ask: (
            Callable[[commands.Context[commands.Bot], str], Awaitable[None]] | None
        ) = None
        self.super_review: (
            Callable[[commands.Context[commands.Bot]], Awaitable[None]] | None
        ) = None
        self.super_court: (
            Callable[[commands.Context[commands.Bot], str], Awaitable[None]] | None
        ) = None
        self.super_draw: (
            Callable[[commands.Context[commands.Bot], str], Awaitable[None]] | None
        ) = None
        self.super_givecapy: (
            Callable[[commands.Context[commands.Bot], str], Awaitable[None]] | None
        ) = None
        self.super_remix: (
            Callable[[commands.Context[commands.Bot], str], Awaitable[None]] | None
        ) = None

    def _warm_worker(self) -> None:
        if self._warmup is not None and not self._warmup.done():
            return

        async def run() -> None:
            started = time.perf_counter()
            try:
                await self.worker.start()
                log.info(
                    "TTS worker pre-warmed in %.1f ms",
                    (time.perf_counter() - started) * 1000,
                )
            except Exception:
                log.warning("TTS worker pre-warm failed", exc_info=True)

        self._warmup = asyncio.create_task(run())

    def _lock(self, guild_id: int) -> asyncio.Lock:
        lock = self.locks.get(guild_id)
        if lock is None:
            lock = asyncio.Lock()
            self.locks[guild_id] = lock
        return lock

    def _queue(self, guild_id: int) -> GuildQueue:
        queue = self.queues.get(guild_id)
        if queue is None:
            queue = GuildQueue()
            self.queues[guild_id] = queue
        return queue

    def voice_for(self, guild_id: int, user_id: int) -> tuple[str, Voice]:
        chosen = self.voices.get((guild_id, user_id))
        if chosen is not None:
            return chosen
        default = PRESETS_BY_KEY[DEFAULT_PRESET]
        return default.label, default.voice

    async def _ensure_connected(
        self,
        ctx: commands.Context[commands.Bot],
        channel: VoiceTarget,
    ) -> discord.VoiceClient | None:
        guild = ctx.guild
        if guild is None:
            return None
        if not can_post(channel):
            await ui.show(
                ctx,
                ui.card("I am not allowed to join that voice channel.", ui.CAPY),
            )
            return None
        if not can_speak_in(guild, channel):
            await ui.show(
                ctx,
                ui.card("I need View, Connect and Speak permissions there.", ui.CAPY),
            )
            return None
        async with self._lock(guild.id):
            self._warm_worker()
            vc = guild_voice_client(guild)
            try:
                if vc is None or not vc.is_connected():
                    t0 = time.perf_counter()
                    vc = await channel.connect(self_deaf=True)
                    dave_ver, can_encrypt = dave_telemetry(vc)
                    log.info(
                        "TTS connected guild=%s channel=%s connect_ms=%.1f "
                        "dave_ver=%d can_encrypt=%s",
                        guild.id,
                        channel.id,
                        (time.perf_counter() - t0) * 1000,
                        dave_ver,
                        can_encrypt,
                    )
                elif vc.channel != channel:
                    await vc.move_to(channel)
            except Exception:
                log.exception("Failed to connect to voice channel %s", channel.id)
                await ui.show(
                    ctx,
                    ui.card(
                        "I could not join the voice channel right now. Try again.",
                        ui.CAPY,
                    ),
                )
                return None
            return vc

    def _clear_queue(self, guild_id: int) -> None:
        state = self.queues.get(guild_id)
        if state is None:
            return
        while not state.items.empty():
            with contextlib.suppress(asyncio.QueueEmpty):
                state.items.get_nowait()

    async def _shutdown_guild(
        self,
        guild: discord.Guild,
        *,
        disconnect: bool = True,
    ) -> bool:
        self._clear_queue(guild.id)
        state = self.queues.pop(guild.id, None)
        if state is not None:
            state.skip_requested = True
            if state.active_stream is not None:
                state.active_stream.abort()
            if state.worker is not None and not state.worker.done():
                state.worker.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await state.worker
        vc = guild_voice_client(guild)
        if vc is None:
            return False
        if vc.is_playing() or vc.is_paused():
            vc.stop()
        if disconnect and vc.is_connected():
            with contextlib.suppress(Exception):
                await vc.disconnect(force=False)
            return True
        return False

    def _ensure_worker(self, guild: discord.Guild) -> None:
        state = self._queue(guild.id)
        if state.worker is None or state.worker.done():
            state.worker = asyncio.create_task(self._playback_loop(guild, state))

    async def _play_source(
        self, vc: discord.VoiceClient, source: discord.AudioSource
    ) -> None:
        if not vc.is_connected():
            return
        loop = asyncio.get_running_loop()
        done = asyncio.Event()
        errors: list[Exception] = []

        def after(error: Exception | None) -> None:
            if error is not None:
                errors.append(error)
            loop.call_soon_threadsafe(done.set)

        vc.play(source, after=after, signal_type="voice")
        await done.wait()
        if errors:
            raise errors[0]

    async def _play_pcm(self, vc: discord.VoiceClient, pcm: bytes) -> None:
        if not pcm or not vc.is_connected():
            return
        await self._play_source(vc, discord.PCMAudio(io.BytesIO(pad_pcm(pcm))))

    async def _speak_super(
        self,
        guild: discord.Guild,
        state: GuildQueue,
        item: Utterance,
    ) -> None:
        if self.gemini is None:
            return
        state.skip_requested = False
        loop = asyncio.get_running_loop()
        source = StreamingPCMSource(loop)
        state.active_stream = source
        if item.translate_to:
            producer = asyncio.create_task(
                self.gemini.stream_into(
                    source,
                    item.text,
                    item.voice,
                    sing=False,
                    translate_to=item.translate_to,
                )
            )
        else:
            producer = asyncio.create_task(
                self.gemini.stream_into(
                    source, item.text, item.voice, sing=item.super_sing
                )
            )
        try:
            await source.ready.wait()
            if state.skip_requested:
                source.abort()
                producer.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await producer
                return
            if source.total_bytes == 0:
                await producer
                return
            vc = guild_voice_client(guild)
            if vc is None or not vc.is_connected():
                source.abort()
                producer.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await producer
                return
            ttfa_ms = (time.perf_counter() - item.enqueued_at) * 1000
            await self._play_source(vc, source)
            if state.skip_requested and not producer.done():
                producer.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await producer
            else:
                await producer
            dave_ver, can_encrypt = dave_telemetry(vc)
            log.info(
                "TTS super guild=%s voice=%s sing=%s ttfa_ms=%.1f duration_ms=%.1f "
                "underruns=%d dave_ver=%d can_encrypt=%s",
                guild.id,
                gemini_voice_for(item.voice),
                item.super_sing,
                ttfa_ms,
                (source.total_bytes / PCM_BYTES_PER_SEC) * 1000,
                source.underruns,
                dave_ver,
                can_encrypt,
            )
        except GeminiQuotaError:
            log.warning(
                "Gemini Live quota reached in guild %s; falling back to local Kokoro",
                guild.id,
            )
            source.abort()
            if not producer.done():
                producer.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await producer
            state.active_stream = None
            fallback = Utterance(
                item.text,
                item.voice,
                item.ctx,
                item.enqueued_at,
                sing_style=STYLES_BY_KEY[DEFAULT_STYLE] if item.super_sing else None,
            )
            await self._speak_utterance(guild, state, fallback)
        finally:
            source.abort()
            if not producer.done():
                producer.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await producer
            state.active_stream = None
            state.skip_requested = False

    async def _speak_utterance(
        self,
        guild: discord.Guild,
        state: GuildQueue,
        item: Utterance,
    ) -> None:
        if item.use_super:
            await self._speak_super(guild, state, item)
            return
        if item.sing_style is not None:
            state.skip_requested = False
            pcm = await self.worker.synthesize_sing_pcm(
                item.text, item.voice, item.sing_style, item.sing_notes
            )
            if state.skip_requested:
                state.skip_requested = False
                return
            vc = guild_voice_client(guild)
            if vc is None or not vc.is_connected():
                return
            ttfa_ms = (time.perf_counter() - item.enqueued_at) * 1000
            await self._play_pcm(vc, pcm)
            dave_ver, can_encrypt = dave_telemetry(vc)
            log.info(
                "TTS sang guild=%s voice=%s style=%s ttfa_ms=%.1f duration_ms=%.1f "
                "dave_ver=%d can_encrypt=%s",
                guild.id,
                item.voice.name,
                item.sing_style.key,
                ttfa_ms,
                (len(pcm) / PCM_BYTES_PER_SEC) * 1000,
                dave_ver,
                can_encrypt,
            )
            return
        clauses = split_clauses(item.text)
        if not clauses:
            return
        state.skip_requested = False
        next_task: asyncio.Task[bytes] | None = asyncio.create_task(
            self.worker.synthesize_pcm(clauses[0], item.voice)
        )
        total_bytes = 0
        ttfa_ms: float | None = None
        try:
            for index, _ in enumerate(clauses):
                if state.skip_requested:
                    break
                assert next_task is not None
                pcm = await next_task
                next_task = None
                if state.skip_requested:
                    break
                vc = guild_voice_client(guild)
                if vc is None or not vc.is_connected():
                    break
                if index + 1 < len(clauses):
                    next_task = asyncio.create_task(
                        self.worker.synthesize_pcm(clauses[index + 1], item.voice)
                    )
                if ttfa_ms is None:
                    ttfa_ms = (time.perf_counter() - item.enqueued_at) * 1000
                total_bytes += len(pcm)
                await self._play_pcm(vc, pcm)
        finally:
            if next_task is not None and not next_task.done():
                next_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await next_task
            state.skip_requested = False
        vc = guild_voice_client(guild)
        dave_ver, can_encrypt = dave_telemetry(vc) if vc is not None else (0, False)
        log.info(
            "TTS played guild=%s voice=%s clauses=%d ttfa_ms=%.1f duration_ms=%.1f "
            "dave_ver=%d can_encrypt=%s",
            guild.id,
            item.voice.name,
            len(clauses),
            ttfa_ms or 0.0,
            (total_bytes / PCM_BYTES_PER_SEC) * 1000,
            dave_ver,
            can_encrypt,
        )

    async def _notice(self, ctx: commands.Context[commands.Bot], text: str) -> None:
        if not can_post(ctx.channel):
            return
        with contextlib.suppress(discord.HTTPException):
            await ctx.reply(view=ui.card(text, ui.CAPY), allowed_mentions=ui.NONE)

    async def _playback_loop(self, guild: discord.Guild, state: GuildQueue) -> None:
        try:
            while True:
                try:
                    item = await asyncio.wait_for(
                        state.items.get(), timeout=self.idle_seconds
                    )
                except TimeoutError:
                    if not state.items.empty():
                        continue
                    if self.queues.get(guild.id) is state:
                        self.queues.pop(guild.id, None)
                    vc = guild_voice_client(guild)
                    if vc is not None and vc.is_connected():
                        with contextlib.suppress(Exception):
                            await vc.disconnect(force=False)
                    return
                vc = guild_voice_client(guild)
                if vc is None or not vc.is_connected():
                    return
                try:
                    await self._speak_utterance(guild, state, item)
                except asyncio.CancelledError:
                    raise
                except GeminiConfigError:
                    await self._notice(
                        item.ctx,
                        "Super voice is not configured on this bot yet.",
                    )
                except Exception:
                    log.exception("TTS playback failed in guild %s", guild.id)
                    await self._notice(
                        item.ctx,
                        "Speech failed for that message. Try again in a moment.",
                    )
        finally:
            if self.queues.get(guild.id) is state:
                self.queues.pop(guild.id, None)

    @commands.Cog.listener()
    async def on_ready(self) -> None:
        self._warm_worker()

    @commands.Cog.listener()
    async def on_voice_state_update(
        self,
        member: discord.Member,
        before: discord.VoiceState,
        after: discord.VoiceState,
    ) -> None:
        guild = member.guild
        bot_user = getattr(guild.me, "id", None)
        if member.id == bot_user and after.channel is None:
            await self._shutdown_guild(guild, disconnect=False)
            return
        vc = guild_voice_client(guild)
        if vc is None or not vc.is_connected():
            return
        if before.channel == vc.channel and after.channel != vc.channel:
            humans = [m for m in vc.channel.members if not m.bot]
            if not humans:
                await self._shutdown_guild(guild, disconnect=True)

    @override
    async def cog_unload(self) -> None:
        if self._warmup is not None and not self._warmup.done():
            self._warmup.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._warmup
        for state in list(self.queues.values()):
            if state.worker is not None and not state.worker.done():
                state.worker.cancel()
        tasks = [
            state.worker
            for state in self.queues.values()
            if state.worker is not None and not state.worker.done()
        ]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self.queues.clear()
        if self.gemini is not None:
            await self.gemini.close()

    @commands.command(
        aliases=("say", "speak"),
        help=(
            "Speak a message aloud in the voice channel: ?tts hello everyone. "
            "Capyslop joins your voice channel automatically. "
            "Use ?voice to switch voices or ?skip to cut off the current line."
        ),
    )
    @commands.guild_only()
    async def tts(self, ctx: commands.Context[commands.Bot], *, text: str = "") -> None:
        guild = ctx.guild
        if guild is None:
            return
        if not text.strip():
            label, _ = self.voice_for(guild.id, ctx.author.id)
            body = (
                "🗣️ Type `?tts <message>` to speak in voice.\n"
                f"Your current voice: **{label}**."
            )
            await ui.show(ctx, voice_picker_card(body))
            return
        spoken = speech_text(text, names_in(ctx, text))
        if not spoken:
            await ui.show(ctx, ui.card("Give me some words to speak.", ui.CAPY))
            return
        if len(spoken) > MAX_TTS_CHARS:
            await ui.show(
                ctx,
                ui.card(
                    f"Keep TTS messages under {MAX_TTS_CHARS} characters.",
                    ui.CAPY,
                ),
            )
            return
        channel = target_channel(ctx)
        if channel is None:
            await ui.show(
                ctx,
                ui.card(
                    "Join a voice channel first, or use `?tts` in its text chat.",
                    ui.CAPY,
                ),
            )
            return
        existing = self.queues.get(guild.id)
        if existing is not None and existing.items.full():
            await ui.show(
                ctx,
                ui.card("TTS queue is full. Wait a moment and try again.", ui.CAPY),
            )
            return
        vc = await self._ensure_connected(ctx, channel)
        if vc is None:
            return
        state = self._queue(guild.id)
        _, voice = self.voice_for(guild.id, ctx.author.id)
        try:
            state.items.put_nowait(Utterance(spoken, voice, ctx, time.perf_counter()))
        except asyncio.QueueFull:
            await ui.show(
                ctx,
                ui.card("TTS queue is full. Wait a moment and try again.", ui.CAPY),
            )
            return
        self._ensure_worker(guild)
        with contextlib.suppress(discord.HTTPException):
            await ctx.message.add_reaction(SPEAK_EMOJI)

    @commands.command(
        aliases=("autotune",),
        help=(
            "Sing lyrics in voice using DSP pitch-contour autotune: "
            "?sing <lyrics>, ?sing tpain <lyrics>, or ?sing C4:do D4:re E4:mi. "
            "Run ?sing alone to see all styles."
        ),
    )
    @commands.guild_only()
    async def sing(
        self, ctx: commands.Context[commands.Bot], *, text: str = ""
    ) -> None:
        guild = ctx.guild
        if guild is None:
            return
        if not text.strip():
            label, _ = self.voice_for(guild.id, ctx.author.id)
            await ui.show(ctx, sing_help_card(label))
            return
        style, raw_lyrics, explicit_notes = parse_sing_input(text)
        spoken = speech_text(raw_lyrics, names_in(ctx, raw_lyrics))
        if not spoken:
            await ui.show(ctx, ui.card("Give me some lyrics to sing.", ui.CAPY))
            return
        if len(spoken) > MAX_SING_CHARS:
            await ui.show(
                ctx,
                ui.card(
                    f"Keep sung lyrics under {MAX_SING_CHARS} characters.",
                    ui.CAPY,
                ),
            )
            return
        channel = target_channel(ctx)
        if channel is None:
            await ui.show(
                ctx,
                ui.card(
                    "Join a voice channel first, or use `?sing` in its text chat.",
                    ui.CAPY,
                ),
            )
            return
        existing = self.queues.get(guild.id)
        if existing is not None and existing.items.full():
            await ui.show(
                ctx,
                ui.card("TTS queue is full. Wait a moment and try again.", ui.CAPY),
            )
            return
        vc = await self._ensure_connected(ctx, channel)
        if vc is None:
            return
        state = self._queue(guild.id)
        _, voice = self.voice_for(guild.id, ctx.author.id)
        try:
            state.items.put_nowait(
                Utterance(
                    spoken,
                    voice,
                    ctx,
                    time.perf_counter(),
                    sing_style=style,
                    sing_notes=explicit_notes,
                )
            )
        except asyncio.QueueFull:
            await ui.show(
                ctx,
                ui.card("TTS queue is full. Wait a moment and try again.", ui.CAPY),
            )
            return
        self._ensure_worker(guild)
        with contextlib.suppress(discord.HTTPException):
            await ctx.message.add_reaction(SING_EMOJI)

    @commands.command(
        name="super",
        help=(
            "Upgrade capyslop commands with Gemini Free tier (auto-falls back to local "
            "models): ?super ?ask, ?super ?review, ?super ?court, ?super ?draw, "
            "?super ?givecapy, ?super ?translate <lang> <text>, ?super ?tts, "
            "?super ?sing."
        ),
    )
    @commands.guild_only()
    async def super_voice(
        self, ctx: commands.Context[commands.Bot], *, text: str = ""
    ) -> None:
        guild = ctx.guild
        if guild is None:
            return
        if not can_use_super(guild.id):
            is_owner = await ctx.bot.is_owner(ctx.author) if ctx.bot else False
            if not is_owner:
                await ui.show(
                    ctx,
                    ui.card(
                        "`?super` is only enabled on private home servers. "
                        "Use the normal local commands here instead.",
                        ui.CAPY,
                    ),
                )
                return
        mode, body = parse_super_command(text)
        if mode == "ask" and self.super_ask is not None:
            await self.super_ask(ctx, body)
            return
        if mode == "review" and self.super_review is not None:
            await self.super_review(ctx)
            return
        if mode == "court" and self.super_court is not None:
            await self.super_court(ctx, body)
            return
        if mode == "draw" and self.super_draw is not None:
            await self.super_draw(ctx, body)
            return
        if mode == "givecapy" and self.super_givecapy is not None:
            await self.super_givecapy(ctx, body)
            return
        if mode == "remix" and self.super_remix is not None:
            await self.super_remix(ctx, body)
            return
        label, voice = self.voice_for(guild.id, ctx.author.id)
        ready = self.gemini is not None and self.gemini.available()
        translate_to = ""
        is_sing = mode == "sing"
        if mode == "translate":
            translate_to, body = parse_translate_input(body)
            if not translate_to or not body:
                await ui.show(
                    ctx,
                    ui.card(
                        "Use `?super ?translate <language> <text>`, "
                        "for example `?super ?translate japanese hello everyone!`.",
                        ui.CAPY,
                    ),
                )
                return
        if mode == "help" or not body:
            await ui.show(
                ctx,
                super_help_card(label, gemini_voice_for(voice), ready=ready),
            )
            return
        if self.gemini is None or not ready:
            await ui.show(
                ctx,
                super_help_card(label, gemini_voice_for(voice), ready=False),
            )
            return
        spoken = speech_text(body, names_in(ctx, body))
        if not spoken:
            await ui.show(ctx, ui.card("Give me something to perform.", ui.CAPY))
            return
        limit = MAX_SING_CHARS if is_sing else MAX_TTS_CHARS
        if len(spoken) > limit:
            await ui.show(
                ctx,
                ui.card(f"Keep `?super` lines under {limit} characters.", ui.CAPY),
            )
            return
        channel = target_channel(ctx)
        if channel is None:
            await ui.show(
                ctx,
                ui.card(
                    "Join a voice channel first, or use `?super` in its text chat.",
                    ui.CAPY,
                ),
            )
            return
        existing = self.queues.get(guild.id)
        if existing is not None and existing.items.full():
            await ui.show(
                ctx,
                ui.card("TTS queue is full. Wait a moment and try again.", ui.CAPY),
            )
            return
        vc = await self._ensure_connected(ctx, channel)
        if vc is None:
            return
        state = self._queue(guild.id)
        try:
            state.items.put_nowait(
                Utterance(
                    spoken,
                    voice,
                    ctx,
                    time.perf_counter(),
                    use_super=True,
                    super_sing=is_sing,
                    translate_to=translate_to,
                )
            )
        except asyncio.QueueFull:
            await ui.show(
                ctx,
                ui.card("TTS queue is full. Wait a moment and try again.", ui.CAPY),
            )
            return
        self._ensure_worker(guild)
        with contextlib.suppress(discord.HTTPException):
            await ctx.message.add_reaction(SUPER_EMOJI)

    @commands.command(
        aliases=("shush",),
        help=(
            "Cut off the current TTS line immediately. "
            "Use ?skip all to clear queued lines too."
        ),
    )
    @commands.guild_only()
    async def skip(self, ctx: commands.Context[commands.Bot], mode: str = "") -> None:
        guild = ctx.guild
        if guild is None:
            return
        state = self.queues.get(guild.id)
        vc = guild_voice_client(guild)
        clear_all = mode.strip().casefold() == "all"
        if clear_all:
            self._clear_queue(guild.id)
        active = False
        if state is not None:
            state.skip_requested = True
            if state.active_stream is not None:
                state.active_stream.abort()
            active = True
        if vc is not None and (vc.is_playing() or vc.is_paused()):
            vc.stop()
            active = True
        if active:
            with contextlib.suppress(discord.HTTPException):
                await ctx.message.add_reaction(SKIP_EMOJI)
            return
        await ui.show(ctx, ui.card("Nothing is playing right now.", ui.CAPY))

    @commands.command(
        help="Have capyslop join your voice channel for ?tts.",
    )
    @commands.guild_only()
    async def join(self, ctx: commands.Context[commands.Bot]) -> None:
        guild = ctx.guild
        if guild is None:
            return
        channel = target_channel(ctx)
        if channel is None:
            await ui.show(
                ctx,
                ui.card(
                    "Join a voice channel first, or use `?join` in its text chat.",
                    ui.CAPY,
                ),
            )
            return
        vc = await self._ensure_connected(ctx, channel)
        if vc is None:
            return
        self._ensure_worker(guild)
        label, _ = self.voice_for(guild.id, ctx.author.id)
        body = (
            f"🔊 Joined **{channel.name}**. Type `?tts <message>` to talk!\n"
            f"Your current voice: **{label}**."
        )
        await ui.show(ctx, voice_picker_card(body))

    @commands.command(
        aliases=("dc", "disconnect"),
        help="Disconnect capyslop from the voice channel and clear the TTS queue.",
    )
    @commands.guild_only()
    async def leave(self, ctx: commands.Context[commands.Bot]) -> None:
        guild = ctx.guild
        if guild is None:
            return
        left = await self._shutdown_guild(guild, disconnect=True)
        body = (
            "👋 Left the voice channel."
            if left
            else "I am not in a voice channel right now."
        )
        await ui.show(ctx, ui.card(body, ui.CAPY))

    @commands.command(
        aliases=("ttsvoice",),
        help=(
            "Pick your TTS voice: ?voice or ?voice michael. "
            "Accepts preset names or Kokoro voice IDs like af_heart."
        ),
    )
    @commands.guild_only()
    async def voice(
        self, ctx: commands.Context[commands.Bot], *, name: str = ""
    ) -> None:
        guild = ctx.guild
        if guild is None:
            return
        if not name.strip():
            label, _ = self.voice_for(guild.id, ctx.author.id)
            body = (
                f"🎙️ Your current TTS voice is **{label}**.\n"
                "Pick another voice below, or run `?voice <name>`."
            )
            await ui.show(ctx, voice_picker_card(body))
            return
        found = resolve_voice(name)
        if found is None:
            names = ", ".join(f"`{preset.key}`" for preset in PRESETS)
            body = (
                f"Unknown voice `{name.strip()}`.\n"
                f"Try one of {names}, or pick from the menu below."
            )
            await ui.show(ctx, voice_picker_card(body))
            return
        self.voices[(guild.id, ctx.author.id)] = found
        label, _ = found
        await ui.show(
            ctx,
            voice_picker_card(f"🎙️ Set your TTS voice to **{label}**."),
        )
