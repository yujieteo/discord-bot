"""Voice TTS, singing, translation, skit, and `?super` command cog.

Owns guild voice connections, utterance queueing, user voice/filter preferences,
and TTS lifecycle registration on the shared ``VoiceControlBus``.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import random
import secrets
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Sequence
from typing import cast, override

import discord
from discord.ext import commands

from friendbot import conlangs, ui, voice_filters
from friendbot.autotune import SingStyle
from friendbot.gemini_live import (
    GeminiConfigError,
    GeminiLiveError,
    GeminiQuotaError,
    needs_live_delivery,
)
from friendbot.limits import can_post, can_use_super
from friendbot.personas import Voice
from friendbot.speech import (
    Clip,
    collapse_spam_runs,
    names_in_message,
    permitted,
    speech_text,
    upload,
)
from friendbot.storage import Store
from friendbot.tts_cards import (
    filter_picker_card,
    voice_picker_card,
    voice_stats_text,
)
from friendbot.tts_extra import run_autotts, run_intro, run_parody, run_skit
from friendbot.tts_playback import (
    send_voice_note,
    speak_super,
    speak_utterance,
)
from friendbot.tts_presets import (
    BUSY_EMOJI,
    CHARACTER_PRESETS,
    DEFAULT_PRESET,
    GRANDPA_VOICE,
    IDLE_SECONDS,
    INTRO_COOLDOWN_SECONDS,
    MAX_AUTOTTS_PER_USER,
    MAX_QUEUE,
    MAX_TTS_CHARS,
    PRESETS,
    PRESETS_BY_KEY,
    SKIP_EMOJI,
    TRIM_EMOJI,
    VOICE_ALIASES,
    AskLike,
    GuildQueue,
    PcmWorker,
    SuperHandlers,
    SuperWorker,
    Utterance,
    VoiceTarget,
    can_speak_in,
    dave_telemetry,
    guild_voice_client,
    pad_pcm,
    preset_key_for,
    resolve_voice,
    split_clauses,
    target_channel,
    trim_autotts_text,
)
from friendbot.tts_runners import run_sing, run_super_voice, run_tts
from friendbot.tts_translate import (
    llm_conlang_call,
    replied_message_text,
    run_translate,
    translate_conlang,
    translate_local,
)
from friendbot.vc_arbiter import (
    BotDisconnected,
    BotMovedToEmpty,
    ConnectVC,
    GuildVoiceArbiter,
    GuildVoiceEvent,
    TtsIdleTimeout,
    VoiceChannelEmpty,
    VoiceControlBus,
)
from friendbot.vc_stage import VCStageHub
from friendbot.voice_filters import (
    ParsedVoiceFlags,
    parse_voice_flags,
    resolve_filter_name,
)
from friendbot.voice_mixer import GuildAudioHub

log = logging.getLogger(__name__)


class TTS(commands.Cog):
    def __init__(
        self,
        worker: PcmWorker,
        *,
        gemini: SuperWorker | None = None,
        idle_seconds: float = IDLE_SECONDS,
        store: Store | None = None,
        ask: AskLike | None = None,
        hub: GuildAudioHub | None = None,
        rng: random.Random | None = None,
        arbiter: GuildVoiceArbiter | None = None,
        bus: VoiceControlBus | None = None,
        super_handlers: SuperHandlers | None = None,
        stage: VCStageHub | None = None,
    ) -> None:
        super().__init__()
        self.worker = worker
        self.gemini = gemini
        self.idle_seconds = idle_seconds
        self.store = store
        self.ask = ask
        self.hub = hub or GuildAudioHub()
        self.rng = rng or secrets.SystemRandom()
        self.bus = bus or VoiceControlBus(arbiter)
        self.arbiter = self.bus.arbiter
        self.stage = stage
        self.super_handlers = super_handlers or SuperHandlers()
        self._activity_checks: list[Callable[[int], bool]] = []
        self.voices: OrderedDict[tuple[int, int], tuple[str, Voice]] = OrderedDict()
        self.user_filters: OrderedDict[tuple[int, int], str] = OrderedDict()
        self.super_defaults: OrderedDict[tuple[int, int], bool] = OrderedDict()
        self.queues: dict[int, GuildQueue] = {}
        self.locks: dict[int, asyncio.Lock] = {}
        self._parody_tasks: dict[int, asyncio.Task[None]] = {}
        self.autotts_users: dict[tuple[int, int], bool] = {}
        self._intro_cooldown: OrderedDict[tuple[int, int], float] = OrderedDict()
        self._warmup: asyncio.Task[None] | None = None
        self.bus.register_tts(
            stop_tts=self._stop_tts_guild,
            shutdown_mixer=self.hub.shutdown_guild,
            publish_stage_idle=self._publish_stage_idle,
            ensure_audio_playing=self.hub._on_mixer_unpaused,
        )

    def set_super_handlers(self, handlers: SuperHandlers) -> None:
        self.super_handlers = handlers

    def register_activity_check(self, check: Callable[[int], bool]) -> None:
        if check not in self._activity_checks:
            self._activity_checks.append(check)

    def _has_active_vc_activity(self, guild_id: int) -> bool:
        if self.hub.mixer_for(guild_id).has_music:
            return True
        if not self.arbiter.can_idle_disconnect(guild_id):
            return True
        return any(check(guild_id) for check in self._activity_checks)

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

    @staticmethod
    def _set_bounded[K, V](
        cache: OrderedDict[K, V], key: K, value: V, *, max_entries: int = 4096
    ) -> None:
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > max_entries:
            cache.popitem(last=False)

    def _record_intro_cooldown(
        self, key: tuple[int, int], now: float, *, max_entries: int = 4096
    ) -> None:
        cutoff = now - INTRO_COOLDOWN_SECONDS
        stale = [k for k, ts in self._intro_cooldown.items() if ts <= cutoff]
        for k in stale:
            self._intro_cooldown.pop(k, None)
        self._set_bounded(self._intro_cooldown, key, now, max_entries=max_entries)

    def voice_for(self, guild_id: int, user_id: int) -> tuple[str, Voice]:
        key = (guild_id, user_id)
        chosen = self.voices.get(key)
        if chosen is not None:
            self.voices.move_to_end(key)
            return chosen
        if self.store is not None:
            saved_key = self.store.voice_prefs(guild_id, user_id).voice_key
            if saved_key:
                resolved = resolve_voice(saved_key)
                if resolved is not None:
                    self._set_bounded(self.voices, key, resolved)
                    return resolved
        default = PRESETS_BY_KEY[DEFAULT_PRESET]
        return default.label, default.voice

    def filter_for(self, guild_id: int, user_id: int) -> str:
        key = (guild_id, user_id)
        if key in self.user_filters:
            self.user_filters.move_to_end(key)
            return self.user_filters[key]
        if self.store is not None:
            saved = resolve_filter_name(
                self.store.voice_prefs(guild_id, user_id).filter_name
            )
            self._set_bounded(self.user_filters, key, saved)
            return saved
        return ""

    def set_filter_pref(self, guild_id: int, user_id: int, filter_name: str) -> None:
        cleaned = resolve_filter_name(filter_name) if filter_name else ""
        self._set_bounded(self.user_filters, (guild_id, user_id), cleaned)
        if self.store is not None:
            self.store.set_voice_filter(guild_id, user_id, cleaned)

    def super_default_for(self, guild_id: int, user_id: int) -> bool:
        if not can_use_super(guild_id):
            return False
        key = (guild_id, user_id)
        if key in self.super_defaults:
            self.super_defaults.move_to_end(key)
            return self.super_defaults[key]
        if self.store is not None:
            saved = self.store.voice_prefs(guild_id, user_id).super_default
            self._set_bounded(self.super_defaults, key, saved)
            return saved
        return False

    def set_super_pref(self, guild_id: int, user_id: int, *, enabled: bool) -> None:
        key = (guild_id, user_id)
        self._set_bounded(self.super_defaults, key, enabled)
        if key in self.autotts_users:
            self.autotts_users[key] = enabled
        if self.store is not None:
            self.store.set_super_default(guild_id, user_id, enabled=enabled)

    def _effective_filter(
        self, guild_id: int, user_id: int, flags: ParsedVoiceFlags
    ) -> str:
        if flags.filter_name:
            return flags.filter_name
        if flags.clear_filter:
            return ""
        return self.filter_for(guild_id, user_id)

    def _effective_super(
        self,
        guild_id: int,
        user_id: int,
        *,
        explicit: bool,
    ) -> bool:
        if explicit:
            return True
        if self.gemini is None or not self.gemini.available():
            return False
        if self.super_default_for(guild_id, user_id):
            return True
        if can_use_super(guild_id):
            _, voice = self.voice_for(guild_id, user_id)
            if needs_live_delivery(voice):
                return True
        return False

    async def _check_super_allowed(
        self, ctx: commands.Context[commands.Bot], guild: discord.Guild
    ) -> bool:
        if can_use_super(guild.id):
            return True
        is_owner = await ctx.bot.is_owner(ctx.author) if ctx.bot else False
        if is_owner:
            return True
        await ui.show(
            ctx,
            ui.card(
                "`?super` is only enabled on private home servers. "
                "Use the normal local commands here instead.",
                ui.CAPY,
            ),
        )
        return False

    async def ensure_voice(
        self, ctx: commands.Context[commands.Bot]
    ) -> discord.VoiceClient | None:
        channel = target_channel(ctx)
        if channel is None:
            await ui.show(
                ctx,
                ui.card(
                    "Join a voice channel first, or run this in its text chat.",
                    ui.CAPY,
                ),
            )
            return None
        return await self._ensure_connected(ctx, channel)

    async def _connect_channel(
        self, guild: discord.Guild, channel: VoiceTarget
    ) -> discord.VoiceClient | None:
        if not can_post(channel) or not can_speak_in(guild, channel):
            return None
        async with self._lock(guild.id):
            self._warm_worker()
            vc = guild_voice_client(guild)
            try:
                if vc is None or not vc.is_connected():
                    if vc is not None:
                        with contextlib.suppress(Exception):
                            await vc.disconnect(force=True)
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
                return None
            self.bus.apply(guild.id, ConnectVC(channel.id))
            return vc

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
        vc = await self._connect_channel(guild, channel)
        if vc is None:
            await ui.show(
                ctx,
                ui.card(
                    "I could not join the voice channel right now. Try again.",
                    ui.CAPY,
                ),
            )
        return vc

    def _clear_queue(self, guild_id: int) -> None:
        state = self.queues.get(guild_id)
        if state is None:
            return
        while not state.items.empty():
            with contextlib.suppress(asyncio.QueueEmpty):
                state.items.get_nowait()
        state.queued_by_user.clear()

    def _cancel_parody(self, guild_id: int) -> bool:
        task = self._parody_tasks.pop(guild_id, None)
        if task is None or task.done():
            return False
        task.cancel()
        self.hub.mixer_for(guild_id).stop_speech()
        return True

    def _stop_tts_guild(self, guild_id: int) -> None:
        self._cancel_parody(guild_id)
        self._clear_queue(guild_id)
        for key in [k for k in self.autotts_users if k[0] == guild_id]:
            self.autotts_users.pop(key, None)
        state = self.queues.get(guild_id)
        if state is not None:
            state.skip_requested = True
            if state.active_stream is not None:
                state.active_stream.abort()

    def _publish_stage_idle(self, guild_id: int) -> None:
        if self.stage is None:
            return
        self.stage.publish(
            guild_id,
            activity="idle",
            phase="idle",
            title="Capyslop VC Stage",
            subtitle="Idle in VC",
            payload={},
        )

    async def _shutdown_guild(
        self,
        guild: discord.Guild,
        *,
        disconnect: bool = True,
        event: GuildVoiceEvent | None = None,
    ) -> bool:
        ev = (
            event
            if event is not None
            else (VoiceChannelEmpty() if disconnect else BotDisconnected())
        )
        _, effects = self.bus.apply(guild.id, ev)
        if not effects:
            self.bus.dispatch_teardown(guild.id, disconnect=disconnect)
        state = self.queues.pop(guild.id, None)
        current_task = asyncio.current_task()
        if state is not None:
            state.skip_requested = True
            if state.active_stream is not None:
                state.active_stream.abort()
            if (
                state.worker is not None
                and not state.worker.done()
                and state.worker is not current_task
            ):
                state.worker.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await state.worker
        if self.stage is not None:
            self.stage.publish(
                guild.id,
                activity="idle",
                phase="idle",
                title="Capyslop VC Stage",
                subtitle="Disconnected from VC",
                payload={},
            )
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
        guild = getattr(vc, "guild", None)
        guild_id = getattr(guild, "id", 0) or getattr(
            getattr(vc.channel, "guild", None), "id", 0
        )
        if guild_id:
            await self.hub.play_speech(guild_id, vc, source)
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

    async def play_sfx(self, guild: discord.Guild, pcm: bytes) -> None:
        vc = guild_voice_client(guild)
        if vc is None or not vc.is_connected() or not pcm:
            return
        await self._play_pcm(vc, pcm)

    def stop_sfx(self, guild: discord.Guild) -> None:
        self.hub.mixer_for(guild.id).stop_speech()

    def start_background_pcm(
        self, guild: discord.Guild, pcm: bytes
    ) -> Callable[[], object]:
        vc = guild_voice_client(guild)
        if vc is None or not vc.is_connected() or not pcm:
            return lambda: None
        mixer = self.hub.mixer_for(guild.id)
        source = discord.PCMAudio(io.BytesIO(pad_pcm(pcm)))
        if mixer.has_music:
            return lambda: None
        self.hub.play_music(guild.id, vc, source)
        log.info(
            "Background PCM started guild=%s channel=music bytes=%d",
            guild.id,
            len(pcm),
        )
        return lambda: bool(mixer.stop_music_if(source))

    async def prepare_speech(
        self,
        text: str,
        *,
        voice: Voice | None = None,
        use_super: bool = False,
        filter_name: str = "",
    ) -> bytes:
        cleaned = text.strip()[:900]
        if not cleaned:
            return b""
        chosen = voice or GRANDPA_VOICE
        if use_super and self.gemini is not None and self.gemini.available():
            synth_pcm = cast(
                Callable[..., Awaitable[bytes]] | None,
                getattr(self.gemini, "synthesize_pcm", None),
            )
            if synth_pcm is not None:
                try:
                    return await synth_pcm(cleaned, chosen, filter_name=filter_name)
                except (GeminiConfigError, GeminiQuotaError, GeminiLiveError):
                    log.warning(
                        "Speculative Gemini TTS failed; falling back to local Kokoro",
                        exc_info=True,
                    )
        clauses = split_clauses(cleaned)
        if not clauses:
            return b""
        chunks = [
            await self._synth_pcm_with_filter(clause, chosen, filter_name)
            for clause in clauses
        ]
        return b"".join(chunks)

    async def speak_now(
        self,
        guild: discord.Guild,
        text: str,
        *,
        voice: Voice | None = None,
        use_super: bool = False,
        filter_name: str = "",
        prepared_pcm: bytes | None = None,
    ) -> None:
        vc = guild_voice_client(guild)
        if vc is None or not vc.is_connected():
            return
        if prepared_pcm:
            await self._play_pcm(vc, prepared_pcm)
            return
        if not text.strip():
            return
        chosen = voice or GRANDPA_VOICE
        isolated = GuildQueue()
        item = Utterance(
            text.strip()[:900],
            chosen,
            None,
            time.perf_counter(),
            use_super=use_super and self.gemini is not None and self.gemini.available(),
            filter_name=filter_name,
        )
        await self._speak_utterance(guild, isolated, item)

    async def _synth_pcm_with_filter(
        self,
        text: str,
        voice: Voice,
        filter_name: str,
        *,
        lang: str | None = None,
    ) -> bytes:
        synth_fn = cast(Callable[..., Awaitable[bytes]], self.worker.synthesize_pcm)
        kwargs: dict[str, str] = {}
        if filter_name:
            kwargs["filter_name"] = filter_name
        if lang:
            kwargs["lang"] = lang
        if kwargs:
            try:
                return await synth_fn(text, voice, **kwargs)
            except TypeError:
                if filter_name and lang:
                    try:
                        return await synth_fn(text, voice, filter_name=filter_name)
                    except TypeError:
                        pass
                pcm = await self.worker.synthesize_pcm(text, voice)
                if filter_name:
                    return await voice_filters.apply_filter_pcm48_stereo(
                        pcm, filter_name
                    )
                return pcm
        return await self.worker.synthesize_pcm(text, voice)

    async def _synth_sing_pcm_with_filter(
        self,
        text: str,
        voice: Voice,
        style: SingStyle,
        notes: Sequence[int] | None,
        filter_name: str,
    ) -> bytes:
        if filter_name:
            sing_fn = cast(
                Callable[..., Awaitable[bytes]], self.worker.synthesize_sing_pcm
            )
            try:
                return await sing_fn(text, voice, style, notes, filter_name=filter_name)
            except TypeError:
                pcm = await self.worker.synthesize_sing_pcm(text, voice, style, notes)
                return await voice_filters.apply_filter_pcm48_stereo(pcm, filter_name)
        return await self.worker.synthesize_sing_pcm(text, voice, style, notes)

    async def _translate_local(
        self,
        lang: str,
        text: str,
        *,
        source_lang: str = "",
        use_super: bool = False,
    ) -> str:
        return await translate_local(
            self.ask, lang, text, source_lang=source_lang, use_super=use_super
        )

    async def _llm_conlang_call(
        self, chat: list[dict[str, str]], *, use_super: bool, max_tokens: int = 320
    ) -> str | None:
        return await llm_conlang_call(
            self.ask, chat, use_super=use_super, max_tokens=max_tokens
        )

    async def _translate_conlang(
        self,
        lang: str,
        text: str,
        *,
        source_lang: str = "",
        target_spec: conlangs.ConlangSpec | None = None,
        source_spec: conlangs.ConlangSpec | None = None,
        use_super: bool = False,
    ) -> conlangs.ConlangTranslation:
        return await translate_conlang(
            self.ask,
            lang,
            text,
            source_lang=source_lang,
            target_spec=target_spec,
            source_spec=source_spec,
            use_super=use_super,
        )

    async def _replied_message_text(self, ctx: commands.Context[commands.Bot]) -> str:
        return await replied_message_text(ctx)

    async def _send_voice_note(
        self,
        ctx: commands.Context[commands.Bot],
        synth: Callable[[], Awaitable[Clip]],
        *,
        fallback: Callable[[], Awaitable[Clip]] | None = None,
    ) -> bool:
        return await send_voice_note(
            ctx,
            synth,
            fallback=fallback,
            permitted_fn=permitted,
            upload_fn=upload,
        )

    async def _speak_super(
        self,
        guild: discord.Guild,
        state: GuildQueue,
        item: Utterance,
    ) -> None:
        await speak_super(self, guild, state, item)

    async def _speak_utterance(
        self,
        guild: discord.Guild,
        state: GuildQueue,
        item: Utterance,
    ) -> None:
        await speak_utterance(self, guild, state, item)

    def _record_voice_stat(
        self,
        guild_id: int,
        preset_key: str,
        duration_ms: float,
        *,
        skipped: bool = False,
    ) -> None:
        if self.store is None:
            return
        with contextlib.suppress(Exception):
            self.store.record_voice_play(
                guild_id, preset_key, duration_ms, skipped=skipped
            )

    async def _notice(
        self, ctx: commands.Context[commands.Bot] | None, text: str
    ) -> None:
        if ctx is None or not can_post(ctx.channel):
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
                    state.mark_dequeued(item)
                except TimeoutError:
                    if not state.items.empty() or self._has_active_vc_activity(
                        guild.id
                    ):
                        continue
                    await self._shutdown_guild(
                        guild, disconnect=True, event=TtsIdleTimeout()
                    )
                    return
                vc = guild_voice_client(guild)
                if vc is None or not vc.is_connected():
                    return
                state.speaking = True
                try:
                    await self._speak_utterance(guild, state, item)
                except asyncio.CancelledError:
                    raise
                except GeminiConfigError:
                    await self._notice(
                        item.ctx, "Super voice is not configured on this bot yet."
                    )
                except Exception:
                    log.exception("TTS playback failed in guild %s", guild.id)
                    await self._notice(
                        item.ctx,
                        "Speech failed for that message. Try again in a moment.",
                    )
                finally:
                    state.speaking = False
        finally:
            if self.queues.get(guild.id) is state:
                self.queues.pop(guild.id, None)

    async def _enqueue_vc(
        self,
        ctx: commands.Context[commands.Bot],
        channel: VoiceTarget,
        utterances: Sequence[Utterance],
        emoji: str,
    ) -> bool:
        guild = ctx.guild
        if guild is None:
            return False
        existing = self.queues.get(guild.id)
        if (
            existing is not None
            and existing.items.qsize() + len(utterances) > MAX_QUEUE
        ):
            await ui.show(
                ctx,
                ui.card("TTS queue is full. Wait a moment and try again.", ui.CAPY),
            )
            return False
        vc = await self._ensure_connected(ctx, channel)
        if vc is None:
            return False
        state = self._queue(guild.id)
        for item in utterances:
            try:
                state.put_nowait(item)
            except asyncio.QueueFull:
                await ui.show(
                    ctx,
                    ui.card("TTS queue is full. Wait a moment and try again.", ui.CAPY),
                )
                return False
        self._ensure_worker(guild)
        with contextlib.suppress(discord.HTTPException):
            await ctx.message.add_reaction(emoji)
        return True

    async def _resolve_voice_cmd(
        self,
        ctx: commands.Context[commands.Bot],
        guild: discord.Guild,
        raw: str,
        *,
        use_super: bool,
    ) -> tuple[ParsedVoiceFlags, bool, str] | None:
        flags = parse_voice_flags(raw)
        if flags.force_super and not use_super:
            if not await self._check_super_allowed(ctx, guild):
                return None
            use_super = True
        use_super = self._effective_super(guild.id, ctx.author.id, explicit=use_super)
        return flags, use_super, self._effective_filter(guild.id, ctx.author.id, flags)

    async def _run_tts(
        self,
        ctx: commands.Context[commands.Bot],
        raw: str,
        *,
        use_super: bool = False,
    ) -> None:
        await run_tts(self, ctx, raw, use_super=use_super)

    async def _run_sing(
        self,
        ctx: commands.Context[commands.Bot],
        raw: str,
        *,
        use_super: bool = False,
        choir: bool = False,
    ) -> None:
        await run_sing(self, ctx, raw, use_super=use_super, choir=choir)

    async def _run_parody(
        self,
        ctx: commands.Context[commands.Bot],
        raw: str,
        *,
        default_song: str = "",
    ) -> None:
        await run_parody(self, ctx, raw, default_song=default_song)

    async def _run_translate(
        self,
        ctx: commands.Context[commands.Bot],
        raw: str,
        *,
        use_super: bool = False,
    ) -> None:
        await run_translate(self, ctx, raw, use_super=use_super)

    async def _run_skit(
        self,
        ctx: commands.Context[commands.Bot],
        raw: str,
        *,
        use_super: bool = False,
    ) -> None:
        await run_skit(self, ctx, raw, use_super=use_super)

    async def _run_intro(
        self,
        ctx: commands.Context[commands.Bot],
        raw: str,
        *,
        use_super: bool = False,
    ) -> None:
        await run_intro(self, ctx, raw, use_super=use_super)

    async def _run_autotts(
        self,
        ctx: commands.Context[commands.Bot],
        mode: str = "",
        *,
        use_super: bool = False,
    ) -> None:
        await run_autotts(self, ctx, mode, use_super=use_super)

    @commands.Cog.listener()
    async def on_ready(self) -> None:
        self._warm_worker()

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot or message.guild is None:
            return
        key = (message.guild.id, message.author.id)
        raw = message.content.strip()
        if key not in self.autotts_users or not raw or raw.startswith("?"):
            return
        if not isinstance(message.author, discord.Member):
            return
        voice_state = message.author.voice
        if (
            voice_state is None
            or voice_state.channel is None
            or voice_state.channel.id != message.channel.id
            or not can_post(voice_state.channel)
        ):
            return
        _, voice = self.voice_for(message.guild.id, message.author.id)
        use_super = (
            self.autotts_users[key]
            or self.super_default_for(message.guild.id, message.author.id)
            or (needs_live_delivery(voice) and can_use_super(message.guild.id))
        ) and (self.gemini is not None and self.gemini.available())
        flags = parse_voice_flags(raw)
        active_filter = self._effective_filter(
            message.guild.id, message.author.id, flags
        )
        spoken = speech_text(flags.text, names_in_message(message, flags.text))
        if not spoken:
            return
        spoken, trimmed = trim_autotts_text(collapse_spam_runs(spoken), MAX_TTS_CHARS)
        if await self._connect_channel(message.guild, voice_state.channel) is None:
            return
        await self._queue_autotts_message(
            message,
            spoken,
            voice,
            use_super=use_super,
            active_filter=active_filter,
            trimmed=trimmed,
        )

    async def _queue_autotts_message(
        self,
        message: discord.Message,
        spoken: str,
        voice: Voice,
        *,
        use_super: bool,
        active_filter: str,
        trimmed: bool,
    ) -> None:
        assert message.guild is not None
        state = self._queue(message.guild.id)
        if state.pending_for(message.author.id) >= MAX_AUTOTTS_PER_USER:
            with contextlib.suppress(discord.HTTPException):
                await message.add_reaction(BUSY_EMOJI)
            return
        try:
            state.put_nowait(
                Utterance(
                    spoken,
                    voice,
                    None,
                    time.perf_counter(),
                    use_super=use_super,
                    filter_name=active_filter,
                    author_id=message.author.id,
                )
            )
            self._ensure_worker(message.guild)
        except asyncio.QueueFull:
            with contextlib.suppress(discord.HTTPException):
                await message.add_reaction(BUSY_EMOJI)
            return
        if trimmed:
            with contextlib.suppress(discord.HTTPException):
                await message.add_reaction(TRIM_EMOJI)

    async def _maybe_play_vc_intro(
        self,
        guild: discord.Guild,
        member: discord.Member,
        after_channel: VoiceTarget,
        vc: discord.VoiceClient | None,
    ) -> None:
        if self.store is None:
            return
        intro = self.store.vc_intro(guild.id, member.id)
        if intro is None:
            return
        now = time.monotonic()
        cd_key = (guild.id, member.id)
        if now - self._intro_cooldown.get(cd_key, 0.0) < INTRO_COOLDOWN_SECONDS:
            return
        if (
            vc is not None
            and vc.is_connected()
            and vc.channel != after_channel
            and any(not m.bot for m in vc.channel.members)
        ):
            return
        if await self._connect_channel(guild, after_channel) is None:
            return
        self._record_intro_cooldown(cd_key, now)
        state = self._queue(guild.id)
        _, voice = self.voice_for(guild.id, member.id)
        can_gem = (
            intro.use_super
            and can_use_super(guild.id)
            and self.gemini is not None
            and self.gemini.available()
        )
        with contextlib.suppress(asyncio.QueueFull):
            state.items.put_nowait(
                Utterance(
                    intro.text,
                    voice,
                    None,
                    time.perf_counter(),
                    use_super=can_gem,
                    filter_name=intro.filter_name,
                )
            )
            self._ensure_worker(guild)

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
        if (
            member.id == bot_user
            and after.channel is not None
            and before.channel != after.channel
        ):
            if not any(not m.bot for m in after.channel.members):
                await self._shutdown_guild(
                    guild,
                    disconnect=True,
                    event=BotMovedToEmpty(after.channel.id),
                )
                return
            self.bus.apply(guild.id, ConnectVC(after.channel.id))
        if before.channel is not None and after.channel != before.channel:
            self.autotts_users.pop((guild.id, member.id), None)
        vc = guild_voice_client(guild)
        if (
            vc is not None
            and vc.is_connected()
            and before.channel == vc.channel
            and after.channel != vc.channel
            and not any(not m.bot for m in vc.channel.members)
        ):
            await self._shutdown_guild(guild, disconnect=True)
            return
        if (
            not member.bot
            and after.channel is not None
            and before.channel != after.channel
            and can_post(after.channel)
            and can_speak_in(guild, after.channel)
        ):
            await self._maybe_play_vc_intro(guild, member, after.channel, vc)

    @override
    async def cog_unload(self) -> None:
        if self._warmup is not None and not self._warmup.done():
            self._warmup.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._warmup
        tasks: list[asyncio.Task[None]] = []
        for state in list(self.queues.values()):
            if state.worker is not None and not state.worker.done():
                state.worker.cancel()
                tasks.append(state.worker)
        for task in list(self._parody_tasks.values()):
            if not task.done():
                task.cancel()
                tasks.append(task)
        self._parody_tasks.clear()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self.queues.clear()
        self.hub.shutdown_all()
        if self.gemini is not None:
            await self.gemini.close()

    @commands.command(
        aliases=("say", "speak"),
        help=(
            "Speak aloud in VC or send a voice message in text chat: `?tts hello`. "
            "Supports `--note`, `--vc`, `--both`, and voice filters (`?filters`)."
        ),
    )
    @commands.guild_only()
    async def tts(self, ctx: commands.Context[commands.Bot], *, text: str = "") -> None:
        await self._run_tts(ctx, text, use_super=False)

    @commands.command(
        aliases=("autotune",),
        brief="Sing lyrics in VC or send a singing voice message.",
        help=(
            "Sing lyrics in VC or as a voice message: `?sing <lyrics>`, "
            "`?sing tpain <lyrics>`, or `?sing C4:do D4:re`.\n"
            "Supports `--note`, `--vc`, `--both`, and `--filter` flags."
        ),
    )
    @commands.guild_only()
    async def sing(
        self, ctx: commands.Context[commands.Bot], *, text: str = ""
    ) -> None:
        await self._run_sing(ctx, text, use_super=False)

    @commands.command(
        aliases=("parodies", "clubhouse", "spongebob", "babyshark", "pokemon"),
        brief="Play one of 30 on-key Capy children's song parodies.",
        help=(
            "Play one of 30 on-key Capy song parodies in VC or as a voice message.\n"
            "Use `?parody` to browse, `?parody random`, or `?parody spongebob` "
            "(`--vc`, `--note`, `--both`, `--filter`)."
        ),
    )
    @commands.guild_only()
    async def parody(
        self, ctx: commands.Context[commands.Bot], *, text: str = ""
    ) -> None:
        invoked = (ctx.invoked_with or "").casefold()
        default_song = (
            invoked
            if invoked in ("clubhouse", "spongebob", "babyshark", "pokemon")
            else ""
        )
        await self._run_parody(ctx, text, default_song=default_song)

    @commands.command(
        aliases=("tr", "trans"),
        brief="Translate natural or fictional languages with IPA, gloss, and voice.",
        help=(
            "Translate natural or fictional languages (text, IPA, gloss, voice): "
            "`?translate 喉糖`, `?translate klingon hello`, or reply with `?translate`."
        ),
    )
    @commands.guild_only()
    async def translate(
        self, ctx: commands.Context[commands.Bot], *, text: str = ""
    ) -> None:
        await self._run_translate(ctx, text, use_super=False)

    @commands.command(
        help=(
            "Write and voice-act a short multi-capybara skit in VC or text chat: "
            "`?skit Karen inspecting Pip's toaster`. Works with `?super`."
        ),
    )
    @commands.guild_only()
    async def skit(
        self, ctx: commands.Context[commands.Bot], *, topic: str = ""
    ) -> None:
        await self._run_skit(ctx, topic, use_super=False)

    @commands.command(
        help=(
            "Set your VC entrance greeting: `?intro the legend is here`, "
            "`?super ?intro (dramatic) behold!`, or `?intro off`."
        ),
    )
    @commands.guild_only()
    async def intro(
        self, ctx: commands.Context[commands.Bot], *, text: str = ""
    ) -> None:
        await self._run_intro(ctx, text, use_super=False)

    @commands.command(
        help=(
            "Toggle automatic TTS for your plain messages in VC text chat: "
            "`?autotts`, `?autotts super`, or `?autotts off`."
        ),
    )
    @commands.guild_only()
    async def autotts(
        self, ctx: commands.Context[commands.Bot], mode: str = ""
    ) -> None:
        await self._run_autotts(ctx, mode, use_super=False)

    @commands.command(
        aliases=("chorus",),
        help=(
            "Sing lyrics as a choir in VC or a voice message: "
            "`?choir happy birthday`, `?choir (sea shanty) yohoho`."
        ),
    )
    @commands.guild_only()
    async def choir(
        self, ctx: commands.Context[commands.Bot], *, text: str = ""
    ) -> None:
        guild = ctx.guild
        if guild is None:
            return
        can_gem = (
            can_use_super(guild.id)
            and self.gemini is not None
            and self.gemini.available()
        )
        await self._run_sing(ctx, text, use_super=can_gem, choir=True)

    @commands.command(
        aliases=("filter",),
        help=(
            "Pick or clear your default voice filter "
            "(`--megaphone`, `--cavern`, `--underwater`, …)."
        ),
    )
    async def filters(
        self, ctx: commands.Context[commands.Bot], *, choice: str = ""
    ) -> None:
        guild = ctx.guild
        cleaned = choice.strip().casefold()
        if guild is None or not cleaned:
            current = self.filter_for(guild.id, ctx.author.id) if guild else ""
            await ui.show(ctx, filter_picker_card(current))
            return
        if cleaned in {"off", "none", "clear", "clean", "dry", "reset"}:
            self.set_filter_pref(guild.id, ctx.author.id, "")
            await ui.show(
                ctx,
                ui.card(
                    "✨ Cleared your default voice filter (back to clean voice).",
                    ui.CAPY,
                    actions=(ui.Action("🎛️ Filters", "filters"),),
                ),
            )
            return
        found = resolve_filter_name(cleaned)
        if not found:
            await ui.show(
                ctx, filter_picker_card(self.filter_for(guild.id, ctx.author.id))
            )
            return
        self.set_filter_pref(guild.id, ctx.author.id, found)
        await ui.show(
            ctx,
            ui.card(
                f"🎛️ Set your default voice filter to **`--{found}`**.\n"
                "All your `?tts`, `?sing`, and `?translate` lines will use it "
                "(add `--clean` to skip once, or `?filters off` to clear).",
                ui.CAPY,
                actions=(
                    ui.Action(
                        "🗣️ Test Speak",
                        "tts",
                        (ui.Field("Message", "testing my voice filter!", long=True),),
                        main=True,
                    ),
                    ui.Action("🔇 Clear Filter", "filters off"),
                ),
            ),
        )

    @commands.command(
        name="super",
        brief="Upgrade Capyslop commands with Gemini (auto-falls back locally).",
        help=(
            "Upgrade Capyslop commands with Gemini Free tier "
            "(auto-falls back locally).\n"
            "Toggle with `?super`, or prefix a command: "
            "`?super ?ask`, `?super ?tts`, `?super ?draw`, `?super ?gameshow`."
        ),
    )
    @commands.guild_only()
    async def super_voice(
        self, ctx: commands.Context[commands.Bot], *, text: str = ""
    ) -> None:
        await run_super_voice(self, ctx, text)

    def _try_skip_music(
        self,
        ctx: commands.Context[commands.Bot],
        guild: discord.Guild,
        clear_all: bool,
        invoked: str,
    ) -> bool:
        actor_name = str(getattr(ctx.author, "display_name", "") or "")
        actor_id = int(getattr(ctx.author, "id", 0) or 0)
        via_label = f"?{invoked or 'skip'}"
        return self.bus.skip_music(
            guild.id,
            clear_all=clear_all,
            skipped_by=actor_name,
            skipped_by_id=actor_id,
            via=via_label,
        )

    def _stop_active_tts(
        self, guild_id: int, state: GuildQueue | None, clear_all: bool
    ) -> bool:
        had_queued_tts = state is not None and not state.items.empty()
        if clear_all:
            self._clear_queue(guild_id)
        active = self._cancel_parody(guild_id)
        if state is not None and (
            state.speaking
            or state.active_stream is not None
            or (clear_all and had_queued_tts)
        ):
            state.skip_requested = True
            if state.active_stream is not None:
                state.active_stream.abort()
            active = True
        if self.hub.mixer_for(guild_id).stop_speech():
            active = True
        return active

    @commands.command(
        aliases=("shush", "shutup", "stfu", "silence", "clear"),
        help=(
            "Cut off the current TTS line or skip the current song. "
            "Use `?skip all` (or `?shutup` / `?clear`) to clear queued lines too."
        ),
    )
    @commands.guild_only()
    async def skip(self, ctx: commands.Context[commands.Bot], mode: str = "") -> None:
        guild = ctx.guild
        if guild is None:
            return
        state = self.queues.get(guild.id)
        vc = guild_voice_client(guild)
        invoked = (ctx.invoked_with or "").casefold()
        clear_all = mode.strip().casefold() == "all" or invoked in {
            "shutup",
            "stfu",
            "silence",
            "clear",
        }
        active = self._stop_active_tts(guild.id, state, clear_all)
        music_skipped = (clear_all or not active) and self._try_skip_music(
            ctx, guild, clear_all, invoked
        )
        if music_skipped:
            active = True
        if (clear_all or not active) and self.bus.skip_karaoke(
            guild.id, clear_all=clear_all
        ):
            active = True
        mixer = self.hub.mixer_for(guild.id)
        if (
            vc is not None
            and (vc.is_playing() or vc.is_paused())
            and not mixer.has_music
        ):
            vc.stop()
            active = True
        if active:
            if music_skipped:
                with contextlib.suppress(Exception):
                    await self.bus.notify_music_skip(guild.id, ctx.channel)
            with contextlib.suppress(discord.HTTPException):
                await ctx.message.add_reaction(SKIP_EMOJI)
            return
        await ui.show(ctx, ui.card("Nothing is playing right now.", ui.CAPY))

    @commands.command(
        help="Have Capyslop join your voice channel for `?tts` and `?play`.",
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
            f"🔊 Joined **{channel.name}**. Type `?tts <message>` to talk "
            f"or `?play <song>` for music!\n"
            f"Your current voice: **{label}**."
        )
        await ui.show(
            ctx,
            voice_picker_card(
                body,
                show_super=can_use_super(guild.id),
                super_on=self.super_default_for(guild.id, ctx.author.id),
            ),
        )

    @commands.command(
        aliases=("dc", "disconnect"),
        help="Disconnect Capyslop from the voice channel and clear the queue.",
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

    def _pick_voice_choice(
        self, guild_id: int, user_id: int, raw_arg: str, arg_key: str
    ) -> tuple[tuple[str, Voice] | None, str]:
        if arg_key in {"random", "shuffle", "surprise"}:
            _, current_voice = self.voice_for(guild_id, user_id)
            current_key = preset_key_for(current_voice)
            pool = [p for p in CHARACTER_PRESETS if p.key != current_key] or list(
                CHARACTER_PRESETS or PRESETS
            )
            picked = self.rng.choice(pool)
            return (picked.label, picked.voice), picked.key
        return resolve_voice(raw_arg), VOICE_ALIASES.get(arg_key, arg_key)

    async def _run_voice(
        self, ctx: commands.Context[commands.Bot], name: str = ""
    ) -> None:
        guild = ctx.guild
        if guild is None:
            return
        flt = self.filter_for(guild.id, ctx.author.id)
        flt_line = f"\nDefault filter: **`--{flt}`**" if flt else ""
        show_super = can_use_super(guild.id)
        super_on = self.super_default_for(guild.id, ctx.author.id)
        super_line = (
            f"\nSuper Mode: **{'ON ✨' if super_on else 'OFF'}**" if show_super else ""
        )
        raw_arg = name.strip()
        arg_key = raw_arg.casefold()
        if not raw_arg:
            label, _ = self.voice_for(guild.id, ctx.author.id)
            body = (
                f"🎙️ Your current TTS voice is **{label}**.{flt_line}{super_line}\n"
                "Pick another voice below, or run `?voice <name>`, "
                "`?voice random`, or `?voice stats`."
            )
            await ui.show(
                ctx,
                voice_picker_card(body, show_super=show_super, super_on=super_on),
            )
            return
        if arg_key in {"stats", "top", "leaderboard"}:
            await ui.show(
                ctx,
                voice_picker_card(
                    self._voice_stats_text(guild.id),
                    show_super=show_super,
                    super_on=super_on,
                ),
            )
            return
        found, saved_key = self._pick_voice_choice(
            guild.id, ctx.author.id, raw_arg, arg_key
        )
        if found is None:
            names = ", ".join(f"`{preset.key}`" for preset in PRESETS)
            body = (
                f"Unknown voice `{raw_arg}`.\n"
                f"Try one of {names}, `?voice random`, `?voice stats`, "
                "or pick from the menu below."
            )
            await ui.show(
                ctx,
                voice_picker_card(body, show_super=show_super, super_on=super_on),
            )
            return
        self._set_bounded(self.voices, (guild.id, ctx.author.id), found)
        if self.store is not None:
            self.store.set_voice_key(guild.id, ctx.author.id, saved_key)
        label, chosen_voice = found
        if show_super and needs_live_delivery(chosen_voice) and not super_on:
            self.set_super_pref(guild.id, ctx.author.id, enabled=True)
            super_on = True
            super_line = (
                "\nSuper Mode: **ON ✨** (auto-enabled for Gemini 4 Live voice)"
            )
        prefix = (
            "🎲 Rolled" if arg_key in {"random", "shuffle", "surprise"} else "🎙️ Set"
        )
        await ui.show(
            ctx,
            voice_picker_card(
                f"{prefix} your TTS voice to **{label}**.{flt_line}{super_line}",
                show_super=show_super,
                super_on=super_on,
            ),
        )

    @commands.command(
        aliases=("ttsvoice",),
        help=(
            "Pick your TTS voice: `?voice`, `?voice paris`, `?voice random`, "
            "or `?voice stats`. Accepts preset names or Kokoro voice IDs."
        ),
    )
    @commands.guild_only()
    async def voice(
        self, ctx: commands.Context[commands.Bot], *, name: str = ""
    ) -> None:
        await self._run_voice(ctx, name)

    def _voice_stats_text(self, guild_id: int) -> str:
        return voice_stats_text(self.store, guild_id)
