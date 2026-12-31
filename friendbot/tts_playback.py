from __future__ import annotations

import asyncio
import contextlib
import logging
import random
import time
from collections.abc import Awaitable, Callable, Coroutine, Sequence
from typing import Protocol, cast

import discord
from discord.ext import commands

from friendbot import kokoro, ui, voice_filters
from friendbot.autotune import DEFAULT_STYLE, STYLES_BY_KEY, SingStyle
from friendbot.gemini_live import (
    GeminiConfigError,
    GeminiLiveError,
    GeminiQuotaError,
    StreamingPCMSource,
    gemini_voice_for,
)
from friendbot.personas import Voice
from friendbot.speech import Clip, permitted, upload
from friendbot.storage import Store
from friendbot.tts_presets import (
    PCM_BYTES_PER_SEC,
    AskLike,
    GuildQueue,
    PcmWorker,
    SuperWorker,
    Utterance,
    VoiceTarget,
    dave_telemetry,
    guild_voice_client,
    preset_key_for,
    split_clauses,
)
from friendbot.voice_filters import ParsedVoiceFlags
from friendbot.voice_mixer import GuildAudioHub

log = logging.getLogger(__name__)


class TTSHost(Protocol):
    worker: PcmWorker
    gemini: SuperWorker | None
    store: Store | None
    ask: AskLike | None
    hub: GuildAudioHub
    rng: random.Random
    autotts_users: dict[tuple[int, int], bool]
    _parody_tasks: dict[int, asyncio.Task[None]]
    super_ask: Callable[[commands.Context[commands.Bot], str], Awaitable[None]] | None
    super_review: Callable[[commands.Context[commands.Bot]], Awaitable[None]] | None
    super_court: Callable[[commands.Context[commands.Bot], str], Awaitable[None]] | None
    super_draw: Callable[[commands.Context[commands.Bot], str], Awaitable[None]] | None
    super_givecapy: (
        Callable[[commands.Context[commands.Bot], str], Awaitable[None]] | None
    )
    super_remix: Callable[[commands.Context[commands.Bot], str], Awaitable[None]] | None
    super_gameshow: (
        Callable[[commands.Context[commands.Bot], str], Awaitable[None]] | None
    )

    def voice_for(self, guild_id: int, user_id: int) -> tuple[str, Voice]: ...
    def super_default_for(self, guild_id: int, user_id: int) -> bool: ...
    def set_super_pref(self, guild_id: int, user_id: int, *, enabled: bool) -> None: ...
    def _effective_filter(
        self, guild_id: int, user_id: int, flags: ParsedVoiceFlags
    ) -> str: ...
    def _effective_super(
        self, guild_id: int, user_id: int, *, explicit: bool
    ) -> bool: ...
    async def _check_super_allowed(
        self, ctx: commands.Context[commands.Bot], guild: discord.Guild
    ) -> bool: ...
    async def _ensure_connected(
        self, ctx: commands.Context[commands.Bot], channel: VoiceTarget
    ) -> discord.VoiceClient | None: ...
    def _cancel_parody(self, guild_id: int) -> bool: ...
    def _ensure_worker(self, guild: discord.Guild) -> None: ...
    async def _play_source(
        self, vc: discord.VoiceClient, source: discord.AudioSource
    ) -> None: ...
    async def _play_pcm(self, vc: discord.VoiceClient, pcm: bytes) -> None: ...
    async def _synth_pcm_with_filter(
        self,
        text: str,
        voice: Voice,
        filter_name: str,
        *,
        lang: str | None = None,
    ) -> bytes: ...
    async def _synth_sing_pcm_with_filter(
        self,
        text: str,
        voice: Voice,
        style: SingStyle,
        notes: Sequence[int] | None,
        filter_name: str,
    ) -> bytes: ...
    async def _translate_local(
        self,
        lang: str,
        text: str,
        *,
        source_lang: str = "",
        use_super: bool = False,
    ) -> str: ...
    async def _send_voice_note(
        self,
        ctx: commands.Context[commands.Bot],
        synth: Callable[[], Awaitable[Clip]],
        *,
        fallback: Callable[[], Awaitable[Clip]] | None = None,
    ) -> bool: ...
    def _record_voice_stat(
        self,
        guild_id: int,
        preset_key: str,
        duration_ms: float,
        *,
        skipped: bool = False,
    ) -> None: ...
    async def _enqueue_vc(
        self,
        ctx: commands.Context[commands.Bot],
        channel: VoiceTarget,
        utterances: Sequence[Utterance],
        emoji: str,
    ) -> bool: ...
    async def _resolve_voice_cmd(
        self,
        ctx: commands.Context[commands.Bot],
        guild: discord.Guild,
        raw: str,
        *,
        use_super: bool,
    ) -> tuple[ParsedVoiceFlags, bool, str] | None: ...
    async def _run_tts(
        self,
        ctx: commands.Context[commands.Bot],
        raw: str,
        *,
        use_super: bool = False,
    ) -> None: ...
    async def _run_sing(
        self,
        ctx: commands.Context[commands.Bot],
        raw: str,
        *,
        use_super: bool = False,
        choir: bool = False,
    ) -> None: ...
    async def _run_translate(
        self,
        ctx: commands.Context[commands.Bot],
        raw: str,
        *,
        use_super: bool = False,
    ) -> None: ...
    async def _run_skit(
        self,
        ctx: commands.Context[commands.Bot],
        raw: str,
        *,
        use_super: bool = False,
    ) -> None: ...
    async def _run_intro(
        self,
        ctx: commands.Context[commands.Bot],
        raw: str,
        *,
        use_super: bool = False,
    ) -> None: ...
    async def _run_autotts(
        self,
        ctx: commands.Context[commands.Bot],
        mode: str = "",
        *,
        use_super: bool = False,
    ) -> None: ...
    async def _run_voice(
        self, ctx: commands.Context[commands.Bot], name: str = ""
    ) -> None: ...


async def _synth_note_clip(
    ctx: commands.Context[commands.Bot],
    synth: Callable[[], Awaitable[Clip]],
    fallback: Callable[[], Awaitable[Clip]] | None,
) -> Clip | None:
    try:
        return await synth()
    except (GeminiConfigError, GeminiQuotaError, GeminiLiveError):
        if fallback is None:
            await ui.show(
                ctx,
                ui.card(
                    "Super voice hit quota or failed for that clip. Try again!",
                    ui.CAPY,
                ),
            )
            return None
        log.warning(
            "Super voice note failed; falling back to local Kokoro",
            exc_info=True,
        )
    except Exception:
        if fallback is None:
            log.exception("Voice note synthesis failed")
            await ui.show(
                ctx,
                ui.card("Could not generate that voice message.", ui.CAPY),
            )
            return None
        log.warning("Primary voice note failed; trying fallback", exc_info=True)
    try:
        return await fallback()
    except Exception:
        log.exception("Fallback voice note synthesis failed")
        await ui.show(
            ctx,
            ui.card("Could not generate that voice message.", ui.CAPY),
        )
        return None


async def send_voice_note(
    ctx: commands.Context[commands.Bot],
    synth: Callable[[], Awaitable[Clip]],
    *,
    fallback: Callable[[], Awaitable[Clip]] | None = None,
    permitted_fn: Callable[[commands.Context[commands.Bot]], bool] = permitted,
    upload_fn: Callable[
        [commands.Context[commands.Bot], Clip, int], Awaitable[object]
    ] = upload,
) -> bool:
    if not permitted_fn(ctx):
        await ui.show(
            ctx,
            ui.card(
                "I need Attach Files and Send Voice Messages permissions here.",
                ui.CAPY,
            ),
        )
        return False
    async with ctx.typing():
        clip = await _synth_note_clip(ctx, synth, fallback)
        if clip is None:
            return False
        try:
            await upload_fn(ctx, clip, ctx.message.id)
        except Exception:
            log.exception("Voice note upload failed")
            await ui.show(
                ctx,
                ui.card("Could not upload that voice message.", ui.CAPY),
            )
            return False
    return True


def _start_super_producer(
    gemini: SuperWorker,
    source: StreamingPCMSource,
    item: Utterance,
) -> asyncio.Task[float]:
    stream_fn = cast(
        Callable[..., Coroutine[object, object, float]], gemini.stream_into
    )
    kwargs: dict[str, object] = {"sing": item.super_sing}
    if item.translate_to:
        kwargs["translate_to"] = item.translate_to
    if item.choir:
        kwargs["choir"] = True
    if item.filter_name:
        kwargs["filter_name"] = item.filter_name
    if item.pronunciation_ipa:
        kwargs["pronunciation_ipa"] = item.pronunciation_ipa
        if item.pronunciation_lang:
            kwargs["pronunciation_lang"] = item.pronunciation_lang
    return asyncio.create_task(stream_fn(source, item.text, item.voice, **kwargs))


async def _cancel_producer(producer: asyncio.Task[float]) -> None:
    if not producer.done():
        producer.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await producer


async def _fallback_super_to_local(
    host: TTSHost,
    guild: discord.Guild,
    state: GuildQueue,
    item: Utterance,
) -> None:
    fb_text = item.text
    fb_voice = item.voice
    fb_lang = item.lang
    if item.translate_to:
        fb_text = await host._translate_local(item.translate_to, item.text)
        fb_voice = kokoro.voice_for_language(item.translate_to, item.voice)
        fb_lang = fb_lang or kokoro.lang_for_language(item.translate_to)
    elif fb_lang and fb_lang.startswith("x-"):
        fb_voice = kokoro.voice_for_language(fb_lang, item.voice)
    sing_style = (
        STYLES_BY_KEY["opera"]
        if item.choir
        else (STYLES_BY_KEY[DEFAULT_STYLE] if item.super_sing else None)
    )
    fallback = Utterance(
        fb_text,
        fb_voice,
        item.ctx,
        item.enqueued_at,
        sing_style=sing_style,
        filter_name=item.filter_name or ("choir" if item.choir else ""),
        lang=fb_lang,
    )
    await speak_utterance(host, guild, state, fallback)


async def _stream_super_to_vc(
    host: TTSHost,
    guild: discord.Guild,
    state: GuildQueue,
    item: Utterance,
    source: StreamingPCMSource,
    producer: asyncio.Task[float],
) -> None:
    await source.ready.wait()
    if state.skip_requested:
        source.abort()
        await _cancel_producer(producer)
        return
    if source.total_bytes == 0:
        await producer
        return
    vc = guild_voice_client(guild)
    if vc is None or not vc.is_connected():
        source.abort()
        await _cancel_producer(producer)
        return
    ttfa_ms = (time.perf_counter() - item.enqueued_at) * 1000
    await host._play_source(vc, source)
    skipped = state.skip_requested
    if skipped and not producer.done():
        await _cancel_producer(producer)
    else:
        await producer
    duration_ms = (source.total_bytes / PCM_BYTES_PER_SEC) * 1000
    preset_key = preset_key_for(item.voice)
    host._record_voice_stat(guild.id, preset_key, duration_ms, skipped=skipped)
    dave_ver, can_encrypt = dave_telemetry(vc)
    log.info(
        "TTS super guild=%s preset=%s voice=%s sing=%s choir=%s filter=%s "
        "ttfa_ms=%.1f duration_ms=%.1f skipped=%s underruns=%d dave_ver=%d "
        "can_encrypt=%s",
        guild.id,
        preset_key,
        gemini_voice_for(item.voice),
        item.super_sing,
        item.choir,
        item.filter_name or "-",
        ttfa_ms,
        duration_ms,
        skipped,
        source.underruns,
        dave_ver,
        can_encrypt,
    )


async def speak_super(
    host: TTSHost,
    guild: discord.Guild,
    state: GuildQueue,
    item: Utterance,
) -> None:
    if host.gemini is None:
        return
    state.skip_requested = False
    source = StreamingPCMSource(asyncio.get_running_loop())
    state.active_stream = source
    producer = _start_super_producer(host.gemini, source, item)
    try:
        await _stream_super_to_vc(host, guild, state, item, source, producer)
    except (GeminiQuotaError, GeminiLiveError) as exc:
        should_fallback = (
            isinstance(exc, GeminiQuotaError)
            or item.choir
            or item.super_sing
            or source.total_bytes < PCM_BYTES_PER_SEC // 2
        )
        if not should_fallback:
            log.warning(
                "Gemini Live stream aborted after %.0f ms in guild %s (%s)",
                (source.total_bytes / PCM_BYTES_PER_SEC) * 1000,
                guild.id,
                exc,
            )
            return
        log.warning(
            "Gemini Live unavailable in guild %s (%s); using local Kokoro",
            guild.id,
            exc,
        )
        source.abort()
        await _cancel_producer(producer)
        state.active_stream = None
        await _fallback_super_to_local(host, guild, state, item)
    finally:
        source.abort()
        await _cancel_producer(producer)
        state.active_stream = None
        state.skip_requested = False


async def _speak_sung_utterance(
    host: TTSHost,
    guild: discord.Guild,
    state: GuildQueue,
    item: Utterance,
) -> None:
    assert item.sing_style is not None
    state.skip_requested = False
    pcm = await host._synth_sing_pcm_with_filter(
        item.text,
        item.voice,
        item.sing_style,
        item.sing_notes,
        item.filter_name,
    )
    if state.skip_requested:
        state.skip_requested = False
        return
    vc = guild_voice_client(guild)
    if vc is None or not vc.is_connected():
        return
    ttfa_ms = (time.perf_counter() - item.enqueued_at) * 1000
    await host._play_pcm(vc, pcm)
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


async def _speak_clauses(
    host: TTSHost,
    guild: discord.Guild,
    state: GuildQueue,
    item: Utterance,
    clauses: tuple[str, ...],
) -> tuple[int, float | None, bool]:
    state.skip_requested = False
    next_task: asyncio.Task[bytes] | None = asyncio.create_task(
        host._synth_pcm_with_filter(
            clauses[0], item.voice, item.filter_name, lang=item.lang
        )
    )
    total_bytes = 0
    ttfa_ms: float | None = None
    try:
        for index in range(len(clauses)):
            if state.skip_requested or next_task is None:
                break
            pcm = await next_task
            next_task = None
            vc = guild_voice_client(guild)
            if state.skip_requested or vc is None or not vc.is_connected():
                break
            if index + 1 < len(clauses):
                next_task = asyncio.create_task(
                    host._synth_pcm_with_filter(
                        clauses[index + 1],
                        item.voice,
                        item.filter_name,
                        lang=item.lang,
                    )
                )
            if ttfa_ms is None:
                ttfa_ms = (time.perf_counter() - item.enqueued_at) * 1000
            total_bytes += len(pcm)
            await host._play_pcm(vc, pcm)
    finally:
        skipped = state.skip_requested
        if next_task is not None and not next_task.done():
            next_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await next_task
        state.skip_requested = False
    return total_bytes, ttfa_ms, skipped


async def speak_utterance(
    host: TTSHost,
    guild: discord.Guild,
    state: GuildQueue,
    item: Utterance,
) -> None:
    if item.use_super:
        await speak_super(host, guild, state, item)
        return
    if item.sing_style is not None:
        await _speak_sung_utterance(host, guild, state, item)
        return
    clauses = (
        (item.text.strip(),)
        if item.text.strip() and voice_filters.is_temporal_filter(item.filter_name)
        else split_clauses(item.text)
    )
    if not clauses:
        return
    total_bytes, ttfa_ms, skipped = await _speak_clauses(
        host, guild, state, item, clauses
    )
    duration_ms = (total_bytes / PCM_BYTES_PER_SEC) * 1000
    preset_key = preset_key_for(item.voice)
    if total_bytes > 0:
        host._record_voice_stat(guild.id, preset_key, duration_ms, skipped=skipped)
    vc = guild_voice_client(guild)
    dave_ver, can_encrypt = dave_telemetry(vc) if vc is not None else (0, False)
    log.info(
        "TTS played guild=%s preset=%s voice=%s clauses=%d ttfa_ms=%.1f "
        "duration_ms=%.1f skipped=%s dave_ver=%d can_encrypt=%s",
        guild.id,
        preset_key,
        item.voice.name,
        len(clauses),
        ttfa_ms or 0.0,
        duration_ms,
        skipped,
        dave_ver,
        can_encrypt,
    )
