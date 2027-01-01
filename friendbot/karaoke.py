"""Synced karaoke cog for live VC singing, pitch shifting, and text-mode video.

Registers karaoke teardown, skip, pause, and queue controls on the shared
``VoiceControlBus`` and coordinates lyric search, prep, and teleprompter tasks.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import shutil
import time
from collections import deque
from pathlib import Path
from typing import override

import discord
from discord.ext import commands

from friendbot import (
    karaoke_launch_ui,
    karaoke_runner,
    karaoke_session_ui,
    karaoke_vc_ui,
    music_extract,
)
from friendbot.karaoke_dsp import pitch_shift_wav_ffmpeg
from friendbot.karaoke_models import (
    DISCORD_MAX_UPLOAD_BYTES,
    DOWNLOAD_TIMEOUT,
    LRCLIB_SEARCH_URL,
    LYRICS_HTTP_TIMEOUT,
    MAX_KARAOKE_QUEUE,
    MAX_PITCH_SEMITONES,
    MIN_PITCH_SEMITONES,
    PICKER_TIMEOUT_SEC,
    PITCH_NOTICE_DELETE_AFTER,
    SYNC_NUDGE_STEP_SEC,
    TELEPROMPTER_ANTICIPATION_SEC,
    TELEPROMPTER_IDLE_TICK_SEC,
    TELEPROMPTER_MIN_EDIT_INTERVAL,
    GuildKaraokeState,
    KaraokeArgs,
    KaraokeHooks,
    KaraokeTTSProtocol,
    LrcCandidate,
    PCM48AudioSource,
    QueuedKaraokeTrack,
    VoiceChannelTarget,
    format_pitch_change_notice,
    next_teleprompter_delay,
    parse_karaoke_args,
    render_queue_text,
    render_teleprompter_text,
    render_text_mode_card,
    teleprompter_window,
    vtt_to_lrc,
)
from friendbot.karaoke_runner import (
    deduplicate_lrc_candidates,
    encode_pcm48_to_ogg,
    extract_best_matched_track,
    fetch_lyrics_lrclib,
    publish_discord_stage,
    score_youtube_candidate,
    search_lrclib_candidates,
    should_offer_version_picker,
    wav_to_pcm48_stereo,
)
from friendbot.karaoke_runner import (
    download_stream_to_wav as _runner_download_stream_to_wav,
)
from friendbot.karaoke_runner import (
    ffmpeg_download_to_wav as _ffmpeg_download_to_wav,
)
from friendbot.karaoke_search import (
    KaraokeSearchIndex,
    LatencyHidingSearchCoordinator,
)
from friendbot.karaoke_stage import KaraokeBeamServer
from friendbot.karaoke_views import (
    KaraokeControlView,
    KaraokeQueueModal,
    KaraokeQueueRemoveSelect,
    KaraokeTextView,
    KaraokeVersionPickerView,
)
from friendbot.karaoke_worker import analyze_track
from friendbot.music_models import STREAM_URL_TTL, Track
from friendbot.speculate import default_governor
from friendbot.vc_arbiter import (
    GuildVoiceArbiter,
    ReleaseOwner,
    VoiceControlBus,
    resolve_voice_bus,
)
from friendbot.vc_stage import VCStageHub
from friendbot.voice_mixer import GuildAudioHub, VoiceMixer

log = logging.getLogger(__name__)

__all__ = [
    "DISCORD_MAX_UPLOAD_BYTES",
    "DOWNLOAD_TIMEOUT",
    "LRCLIB_SEARCH_URL",
    "LYRICS_HTTP_TIMEOUT",
    "MAX_KARAOKE_QUEUE",
    "MAX_PITCH_SEMITONES",
    "MIN_PITCH_SEMITONES",
    "PICKER_TIMEOUT_SEC",
    "PITCH_NOTICE_DELETE_AFTER",
    "SYNC_NUDGE_STEP_SEC",
    "TELEPROMPTER_ANTICIPATION_SEC",
    "TELEPROMPTER_IDLE_TICK_SEC",
    "TELEPROMPTER_MIN_EDIT_INTERVAL",
    "GuildKaraokeState",
    "Karaoke",
    "KaraokeArgs",
    "KaraokeControlView",
    "KaraokeQueueModal",
    "KaraokeQueueRemoveSelect",
    "KaraokeTextView",
    "KaraokeVersionPickerView",
    "LrcCandidate",
    "PCM48AudioSource",
    "QueuedKaraokeTrack",
    "_ffmpeg_download_to_wav",
    "analyze_track",
    "deduplicate_lrc_candidates",
    "download_stream_to_wav",
    "encode_pcm48_to_ogg",
    "extract_best_matched_track",
    "fetch_lyrics_lrclib",
    "format_pitch_change_notice",
    "next_teleprompter_delay",
    "parse_karaoke_args",
    "pitch_shift_wav_ffmpeg",
    "score_youtube_candidate",
    "search_lrclib_candidates",
    "should_offer_version_picker",
    "teleprompter_window",
    "vtt_to_lrc",
    "wav_to_pcm48_stereo",
]


async def download_stream_to_wav(track: Track, dest_path: Path) -> None:
    """Decode the extracted stream URL into a local 48 kHz stereo WAV."""
    await _runner_download_stream_to_wav(
        track, dest_path, ffmpeg_download=_ffmpeg_download_to_wav
    )


class Karaoke(commands.Cog):
    """Synced karaoke with version-locked search, KTV pitch lane, and clear controls."""

    def __init__(
        self,
        tts: KaraokeTTSProtocol,
        hub: GuildAudioHub,
        *,
        stage: VCStageHub | None = None,
        beam_server: KaraokeBeamServer | None = None,
        search_index: KaraokeSearchIndex | None = None,
    ) -> None:
        super().__init__()
        self.tts = tts
        self.hub = hub
        self.stage = stage
        self.search_index = search_index or KaraokeSearchIndex()
        self.search_coordinator = LatencyHidingSearchCoordinator(self.search_index)
        self._explicit_beam_server = beam_server is not None
        self.beam_server = beam_server
        if self.beam_server is not None and self.beam_server.search_index is None:
            self.beam_server.search_index = self.search_index
        self.sessions: dict[int, GuildKaraokeState] = {}
        self.queues: dict[int, deque[QueuedKaraokeTrack]] = {}
        self._advance_tasks: dict[int, asyncio.Task[None]] = {}
        self._queue_gen: dict[int, int] = {}
        self._locks: dict[int, asyncio.Lock] = {}
        self._cleanup_tasks: set[asyncio.Task[None]] = set()
        self.bus: VoiceControlBus = resolve_voice_bus(tts)
        self.arbiter: GuildVoiceArbiter = self.bus.arbiter
        self.bus.register_karaoke(
            stop=self.stop_guild,
            skip=self.skip_track,
            pause=self.toggle_pause_live,
            queue_text=self.render_queue_text,
        )
        register: object = getattr(tts, "register_activity_check", None)
        if callable(register):
            register(self._has_active_vc_session)

    @property
    def hooks(self) -> KaraokeHooks:
        return KaraokeHooks(
            download_stream_to_wav=download_stream_to_wav,
            analyze_track=analyze_track,
            pitch_shift_wav_ffmpeg=pitch_shift_wav_ffmpeg,
            search_lrclib_candidates=search_lrclib_candidates,
            fetch_lyrics_lrclib=fetch_lyrics_lrclib,
            extract_best_matched_track=extract_best_matched_track,
            extract_track=music_extract.extract_track,
            refresh_track=music_extract.refresh_track,
        )

    def _guild_lock(self, session_key: int) -> asyncio.Lock:
        lock = self._locks.get(session_key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[session_key] = lock
        return lock

    def _queue(self, guild_id: int) -> deque[QueuedKaraokeTrack]:
        q = self.queues.get(guild_id)
        if q is None:
            q = deque()
            self.queues[guild_id] = q
        return q

    def _has_active_vc_session(self, guild_id: int) -> bool:
        state = self.sessions.get(guild_id)
        if state is not None and state.mode == "vc":
            return True
        adv = self._advance_tasks.get(guild_id)
        if adv is not None and not adv.done():
            return True
        return bool(self.queues.get(guild_id))

    def _is_vc_karaoke_busy(self, guild_id: int) -> bool:
        state = self.sessions.get(guild_id)
        if state is not None and state.mode == "vc":
            return True
        adv = self._advance_tasks.get(guild_id)
        return adv is not None and not adv.done()

    def _voice_conflict_message(
        self, guild: discord.Guild, user_channel: object
    ) -> str | None:
        return karaoke_vc_ui.voice_conflict_message(self, guild, user_channel)

    def remove_queued_track(
        self, guild_id: int, index: int
    ) -> QueuedKaraokeTrack | None:
        return karaoke_vc_ui.remove_queued_track(self, guild_id, index)

    def clear_queue(self, guild_id: int) -> int:
        return karaoke_vc_ui.clear_queue(self, guild_id)

    def _queue_prefetch_scope(self, guild_id: int) -> str:
        return f"karaoke:queue:{guild_id}"

    def _queue_prefetch_key(self, guild_id: int, entry: QueuedKaraokeTrack) -> str:
        return f"karaoke:queue:{guild_id}:{entry.track.webpage_url or entry.title}"

    def _cancel_queue_prefetch(self, guild_id: int) -> None:
        default_governor().cancel_scope(self._queue_prefetch_scope(guild_id))

    def _schedule_queue_prefetch(self, guild_id: int) -> None:
        q = self.queues.get(guild_id)
        if not q:
            return
        nxt = q[0]
        if not nxt.track.webpage_url:
            return
        age = time.monotonic() - nxt.track.fetched_at
        if nxt.track.stream_url and age < STREAM_URL_TTL * 0.5:
            return
        default_governor().submit(
            "karaoke.next_queue",
            self._queue_prefetch_key(guild_id, nxt),
            lambda t=nxt.track: music_extract.refresh_track(t),
            scope=self._queue_prefetch_scope(guild_id),
            epoch=self._queue_gen.get(guild_id, 0),
            resource="yt_dlp",
            ttl_s=STREAM_URL_TTL * 0.5,
        )

    def skip_track(self, guild_id: int, clear_all: bool = False) -> bool:
        return karaoke_vc_ui.skip_track(self, guild_id, clear_all=clear_all)

    def render_queue_text(self, session_key: int) -> str:
        return render_queue_text(
            self.sessions.get(session_key), self.queues.get(session_key)
        )

    async def _clear_message_view(self, msg: discord.Message) -> None:
        with contextlib.suppress(discord.HTTPException):
            await msg.edit(view=None)

    def _collect_pending_tasks(self) -> list[asyncio.Task[None]]:
        current = asyncio.current_task()
        pending: list[asyncio.Task[None]] = [
            state.teleprompter_task
            for state in self.sessions.values()
            if state.teleprompter_task is not None
            and not state.teleprompter_task.done()
            and state.teleprompter_task is not current
        ]
        pending.extend(
            task
            for task in self._advance_tasks.values()
            if not task.done() and task is not current
        )
        return pending

    @staticmethod
    async def _cancel_and_gather(tasks: list[asyncio.Task[None]]) -> None:
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def shutdown(self) -> None:
        pending_tasks = self._collect_pending_tasks()
        all_gids = set(self.sessions) | set(self.queues) | set(self._advance_tasks)
        for gid in list(all_gids):
            self.stop_guild(gid)
        await self._cancel_and_gather(pending_tasks)
        cleanup = list(self._cleanup_tasks)
        self._cleanup_tasks.clear()
        await self._cancel_and_gather(cleanup)
        await self.search_coordinator.close()
        if self.beam_server is not None:
            await self.beam_server.stop()
        self.search_index.close()

    @override
    async def cog_unload(self) -> None:
        await self.shutdown()

    def _public_beam_url(self, session_key: int) -> str:
        if self.beam_server is None:
            return ""
        if (
            self._explicit_beam_server
            or os.environ.get("KARAOKE_STAGE_PUBLIC_URL", "").strip()
        ):
            return self.beam_server.url_for(session_key) or ""
        return ""

    async def _ensure_optional_beam_server(self) -> KaraokeBeamServer | None:
        if self.beam_server is None:
            if not os.environ.get("KARAOKE_STAGE_PUBLIC_URL", "").strip():
                return None
            self.beam_server = KaraokeBeamServer(search_index=self.search_index)
        if not self.beam_server.is_running:
            with contextlib.suppress(OSError):
                await self.beam_server.start()
        return self.beam_server if self.beam_server.is_running else None

    def set_lyric_offset(self, session_key: int, offset_sec: float) -> float | None:
        state = self.sessions.get(session_key)
        if state is None:
            return None
        state.lyric_offset_sec = round(max(-15.0, min(15.0, offset_sec)), 2)
        if self.beam_server is not None and state.doc is not None:
            self.beam_server.broadcast_document_patch(
                session_key,
                list(range(len(state.doc.phrases))),
                lyric_offset_sec=state.lyric_offset_sec,
            )
        if isinstance(state.controller_view, KaraokeControlView):
            state.controller_view.sync_items()
        state.teleprompter_wake.set()
        return state.lyric_offset_sec

    def nudge_lyric_offset(self, session_key: int, delta_sec: float) -> float | None:
        state = self.sessions.get(session_key)
        if state is None:
            return None
        return self.set_lyric_offset(session_key, state.lyric_offset_sec + delta_sec)

    async def _render_text_media(self, state: GuildKaraokeState) -> tuple[bytes, str]:
        return await karaoke_runner.render_text_media(state)

    def _render_teleprompter_text(
        self, state: GuildKaraokeState, mixer: VoiceMixer
    ) -> str:
        return render_teleprompter_text(
            state,
            mixer,
            self.queues.get(state.guild_id),
            beam_url=self._public_beam_url(state.guild_id),
        )

    def _render_text_mode_card(
        self, state: GuildKaraokeState, *, media_kind: str
    ) -> str:
        return render_text_mode_card(
            state,
            media_kind=media_kind,
            beam_url=self._public_beam_url(state.guild_id),
        )

    def _publish_discord_stage(
        self, state: GuildKaraokeState, mixer: VoiceMixer
    ) -> None:
        publish_discord_stage(
            self.stage,
            state,
            mixer,
            tuple(self.queues.get(state.guild_id, ())),
            beam_url=self._public_beam_url(state.guild_id),
        )

    def _cleanup_state_resources(
        self, state: GuildKaraokeState, *, clear_msg_view: bool = True
    ) -> None:
        state.done_event.set()
        state.teleprompter_wake.set()
        if (
            state.teleprompter_task is not None
            and not state.teleprompter_task.done()
            and state.teleprompter_task is not asyncio.current_task()
        ):
            state.teleprompter_task.cancel()
        state.teleprompter_task = None
        if state.controller_view is not None:
            state.controller_view.stop()
        state.controller_view = None
        old_msg = state.controller_msg
        state.controller_msg = None
        if clear_msg_view and old_msg is not None:
            with contextlib.suppress(RuntimeError):
                loop = asyncio.get_running_loop()
                task = loop.create_task(self._clear_message_view(old_msg))
                self._cleanup_tasks.add(task)
                task.add_done_callback(self._cleanup_tasks.discard)
        if state.temp_dir is not None:
            shutil.rmtree(state.temp_dir, ignore_errors=True)
            state.temp_dir = None

    def _prune_idle_lock(self, session_key: int) -> None:
        lock = self._locks.get(session_key)
        if (
            lock is not None
            and not lock.locked()
            and session_key not in self.sessions
            and not self.queues.get(session_key)
        ):
            self._locks.pop(session_key, None)

    def _clear_guild_queue_on_stop(self, guild_id: int) -> tuple[bool, bool]:
        self._queue_gen[guild_id] = self._queue_gen.get(guild_id, 0) + 1
        self._cancel_queue_prefetch(guild_id)
        had_queue = bool(self.queues.pop(guild_id, None))
        adv = self._advance_tasks.pop(guild_id, None)
        had_advance = False
        if adv is not None and not adv.done() and adv is not asyncio.current_task():
            had_advance = True
            adv.cancel()
        return had_queue, had_advance

    def stop_guild(self, guild_id: int, *, clear_queue: bool = True) -> bool:
        was_owner = self.arbiter.owner_of(guild_id) == "karaoke"
        state = self.sessions.pop(guild_id, None)
        had_queue, had_advance = (
            self._clear_guild_queue_on_stop(guild_id) if clear_queue else (False, False)
        )
        if state is None and not was_owner and not had_queue and not had_advance:
            self._prune_idle_lock(guild_id)
            return False
        self.bus.apply(guild_id, ReleaseOwner("karaoke"))
        touch_mixer = was_owner or (state is not None and state.mode == "vc")
        stopped = False
        if touch_mixer:
            mixer = self.hub.mixer_for(guild_id)
            mixer.set_clock_callback(None)
            mixer.set_karaoke_mode(False)
            stopped = mixer.stop_music()
        if self.beam_server is not None and (state is not None or was_owner):
            self.beam_server.clear_session(guild_id)
        if state is None:
            self._prune_idle_lock(guild_id)
            return stopped or had_queue or had_advance or was_owner
        state.stop_requested = True
        self._cleanup_state_resources(state, clear_msg_view=True)
        self._prune_idle_lock(guild_id)
        if self.stage is not None and touch_mixer:
            self.stage.publish(
                guild_id,
                activity="idle",
                phase="idle",
                title="Capyslop VC Stage",
                subtitle="Karaoke finished",
                payload={},
            )
        return True

    def _schedule_queue_advance(
        self, guild: discord.Guild, finished_state: GuildKaraokeState
    ) -> None:
        guild_id = guild.id
        if self.sessions.get(guild_id) is finished_state:
            self.sessions.pop(guild_id, None)
        prev_msg = finished_state.controller_msg
        self._cleanup_state_resources(finished_state, clear_msg_view=False)
        old_adv = self._advance_tasks.get(guild_id)
        if old_adv is not None and not old_adv.done():
            old_adv.cancel()
        gen = self._queue_gen.get(guild_id, 0)
        task = asyncio.create_task(
            self._advance_queue_loop(guild, prev_msg=prev_msg, expected_gen=gen)
        )
        self._advance_tasks[guild_id] = task

        def _clear_adv(t: asyncio.Task[None], gid: int = guild_id) -> None:
            if self._advance_tasks.get(gid) is t:
                self._advance_tasks.pop(gid, None)

        task.add_done_callback(_clear_adv)

    async def toggle_pause_live(
        self, guild: discord.Guild | int, paused: bool | None = None
    ) -> str | None:
        return await karaoke_session_ui.toggle_pause_live(self, guild, paused=paused)

    async def replay_current_live(self, guild: discord.Guild) -> str | None:
        return await karaoke_session_ui.replay_current_live(self, guild)

    async def repost_live_controller(
        self, ctx: commands.Context[commands.Bot], guild: discord.Guild
    ) -> bool:
        return await karaoke_session_ui.repost_live_controller(self, ctx, guild)

    async def adjust_pitch_live(
        self,
        guild: discord.Guild,
        *,
        delta: int | None = None,
        target: int | None = None,
        actor: object = None,
        channel: object = None,
    ) -> str | None:
        return await karaoke_session_ui.adjust_pitch_live(
            self, guild, delta=delta, target=target, actor=actor, channel=channel
        )

    async def rerender_text_session(
        self,
        session_key: int,
        *,
        pitch_delta: int | None = None,
        pitch_target: int | None = None,
        offset_delta: float | None = None,
        offset_target: float | None = None,
        channel: object = None,
        actor: object = None,
    ) -> str | None:
        return await karaoke_session_ui.rerender_text_session(
            self,
            session_key,
            pitch_delta=pitch_delta,
            pitch_target=pitch_target,
            offset_delta=offset_delta,
            offset_target=offset_target,
            channel=channel,
            actor=actor,
        )

    async def rerender_text_session_pitch(
        self,
        session_key: int,
        *,
        delta: int | None = None,
        target: int | None = None,
        channel: object = None,
        actor: object = None,
    ) -> str | None:
        return await self.rerender_text_session(
            session_key,
            pitch_delta=delta,
            pitch_target=target,
            channel=channel,
            actor=actor,
        )

    async def refresh_controller_interaction(
        self, interaction: discord.Interaction, guild: discord.Guild
    ) -> None:
        await karaoke_session_ui.refresh_controller_interaction(
            self, interaction, guild
        )

    async def promote_text_session_to_vc(
        self,
        guild: discord.Guild,
        channel: VoiceChannelTarget,
        controller_msg: discord.Message | None,
    ) -> str | None:
        return await karaoke_session_ui.promote_text_session_to_vc(
            self, guild, channel, controller_msg
        )

    async def _advance_queue_loop(
        self,
        guild: discord.Guild,
        *,
        prev_msg: discord.Message | None,
        expected_gen: int,
    ) -> None:
        await karaoke_session_ui.advance_queue_loop(
            self, guild, prev_msg=prev_msg, expected_gen=expected_gen
        )

    async def _teleprompter_loop(
        self, state: GuildKaraokeState, mixer: VoiceMixer
    ) -> None:
        await karaoke_session_ui.teleprompter_loop(self, state, mixer)

    async def _prepare_and_start_vc_session(
        self,
        guild: discord.Guild,
        vc: discord.VoiceClient,
        *,
        title: str,
        requester: str,
        parsed: KaraokeArgs,
        track: Track,
        lyrics_raw: str,
        chosen_lrc: LrcCandidate | None,
        status_msg: discord.Message | None,
        fallback_channel: discord.abc.Messageable | None,
        expected_gen: int | None = None,
    ) -> bool:
        return await karaoke_vc_ui.prepare_and_start_vc_session(
            self,
            guild,
            vc,
            title=title,
            requester=requester,
            parsed=parsed,
            track=track,
            lyrics_raw=lyrics_raw,
            chosen_lrc=chosen_lrc,
            status_msg=status_msg,
            fallback_channel=fallback_channel,
            expected_gen=expected_gen,
        )

    async def enqueue_from_interaction(
        self,
        interaction: discord.Interaction,
        guild: discord.Guild,
        query: str,
        *,
        pitch_semitones: int = 0,
    ) -> str:
        return await karaoke_vc_ui.enqueue_from_interaction(
            self, interaction, guild, query, pitch_semitones=pitch_semitones
        )

    async def start_karaoke(
        self,
        ctx: commands.Context[commands.Bot],
        raw: str,
    ) -> None:
        await karaoke_launch_ui.start_karaoke(self, ctx, raw)

    @commands.command(
        name="karaoke",
        aliases=("kar",),
        usage="[song | queue | skip | replay | pause | clear | stop]",
        brief="Start or queue synced karaoke with live pitch guides and controls.",
        help=(
            "Start or queue synced karaoke with smart version matching, KTV pitch "
            "lane, and live controls: `?karaoke <song>`, `?karaoke queue`, "
            "`?karaoke skip`."
        ),
    )
    async def karaoke_cmd(
        self, ctx: commands.Context[commands.Bot], *, args: str = ""
    ) -> None:
        await self.start_karaoke(ctx, args)
