from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import override

import discord
from discord.ext import commands

from friendbot import ui
from friendbot.limits import can_post
from friendbot.music_audio import (
    OpusCopyAudioSource,
    _BoundedStderr,
    _ffmpeg_before_args,
    build_ffmpeg_source,
)
from friendbot.music_cog_ui import (
    commit_tracks_after_resolve,
    edit_music_controller_interaction,
    enqueue_from_interaction,
    ensure_interaction_vc,
    publish_music_stage,
    refresh_music_controller,
    replace_track_from_interaction,
    resolve_ctx_tracks,
    run_music_pause,
    run_music_stop,
    skip_music_track,
    stop_music_guild,
)
from friendbot.music_commands_ui import (
    apply_chapter_command,
    apply_loop_command,
    apply_seek_command,
    apply_shuffle_command,
    dispatch_play_subcommand,
)
from friendbot.music_extract import (
    _INPROC_YTDLP,
    _flat_search_once,
    _InProcessYtDlp,
    _load_inprocess_ytdlp,
    _pick_playable_candidates_from_dict,
    _run_ytdlp,
    _use_inprocess_ytdlp,
    _yt_dlp,
    extract_playlist_tracks,
    extract_track,
    parse_ytdlp_info,
    parse_ytdlp_json,
    pick_playable_search_candidates,
    pick_playable_search_url,
    pick_playable_search_urls,
    refresh_track,
    reset_inprocess_ytdlp,
    search_disambiguated_candidates,
    search_track_candidates,
)
from friendbot.music_models import (
    BLOCKED_HOSTS,
    CONTROLLER_TIMEOUT,
    DEFAULT_AUDIO_FORMAT,
    DISAMBIGUATE_TIMEOUT,
    EXTRACT_TIMEOUT,
    HLS_AUDIO_FORMAT,
    LONG_TRACK_PROGRESS_RESET_SECONDS,
    LONG_TRACK_TICK_SECONDS,
    MAX_LONG_TRACK_RESUMES,
    MAX_QUEUE,
    MAX_TRACK_RESUME_ATTEMPTS,
    MAX_TRACK_SECONDS,
    MUSIC_AUDIO_FILTER,
    MUSIC_LOUDNORM_FILTER,
    MUSIC_MAX_BOOST_DB,
    MUSIC_MAX_CUT_DB,
    MUSIC_TARGET_LUFS,
    PREFETCH_LEAD_SECONDS,
    PREROLL_FRAMES,
    PREROLL_TIMEOUT_SECONDS,
    PROGRESS_TICK_SECONDS,
    PROGRESS_WIDTH,
    SESSION_RESTORE_MAX_AGE_SECONDS,
    STREAM_EXPIRY_SAFETY_MARGIN,
    STREAM_URL_TTL,
    AmbiguousTrackError,
    ExtractionTiming,
    GuildMusic,
    LoopMode,
    MusicError,
    SkipEvent,
    Track,
    _shuffle_deque,
    compute_track_gain_db,
    extract_embedded_playlist_url,
    extract_loudness_lufs,
    extract_stream_expiry,
    format_duration,
    format_progress_bar,
    is_playlist_url,
    is_stream_url_stale,
    next_loop_mode,
    parse_loop_mode,
    parse_opus_toc,
    parse_timestamp,
    sanitize_query,
)
from friendbot.music_playback_ui import run_play_loop, run_single_attempt
from friendbot.music_playlist_cmds_ui import (
    add_current_to_playlist,
    add_query_track_to_playlist,
    build_tracks_from_saved_playlist,
    play_saved_playlist_interaction,
    run_playlist_command,
    save_queue_as_playlist,
)
from friendbot.music_playlists import (
    PlaylistDetailView,
    PlaylistHubView,
    SaveQueueAsPlaylistModal,
)
from friendbot.music_search import (
    SEARCH_TOKEN_PATTERN,
    STOPWORDS,
    Chapter,
    DisambiguationResult,
    ParsedQuery,
    ScoredCandidate,
    SearchCandidate,
    _search_tokens,
    assess_disambiguation,
    build_fallback_queries,
    find_movement_chapter,
    parse_chapters_from_info,
    parse_music_query,
    rank_scored_candidates,
    rank_search_candidates,
    score_candidate_deep,
    score_search_candidate,
)
from friendbot.music_sessions_ui import restore_music_sessions, save_music_sessions
from friendbot.music_ui import MusicTTSProtocol
from friendbot.music_views import (
    AddSongModal,
    ChapterJumpView,
    ChapterQuickSelect,
    MusicOverflowSelect,
    MusicPlayerView,
    QueueManagerView,
    QueueRemoveSelect,
    QuickFilterSelect,
    QuickSpeakModal,
    QuickVoiceSelect,
    QuickVoiceStudioView,
    SeekModal,
    SkipHistoryView,
    TrackDisambiguateView,
    _edit_controller_message,
    _format_candidate_option_desc,
    music_actions,
    render_controller_text,
)
from friendbot.speculate import default_governor
from friendbot.storage import MusicPlaylist, Store
from friendbot.tts_presets import guild_voice_client
from friendbot.vc_arbiter import ClaimMusic, GuildVoiceArbiter
from friendbot.vc_stage import VCStageHub
from friendbot.voice_mixer import GuildAudioHub

__all__ = [
    "BLOCKED_HOSTS",
    "CONTROLLER_TIMEOUT",
    "DEFAULT_AUDIO_FORMAT",
    "DISAMBIGUATE_TIMEOUT",
    "EXTRACT_TIMEOUT",
    "HLS_AUDIO_FORMAT",
    "LONG_TRACK_PROGRESS_RESET_SECONDS",
    "LONG_TRACK_TICK_SECONDS",
    "MAX_LONG_TRACK_RESUMES",
    "MAX_QUEUE",
    "MAX_TRACK_RESUME_ATTEMPTS",
    "MAX_TRACK_SECONDS",
    "MUSIC_AUDIO_FILTER",
    "MUSIC_LOUDNORM_FILTER",
    "MUSIC_MAX_BOOST_DB",
    "MUSIC_MAX_CUT_DB",
    "MUSIC_TARGET_LUFS",
    "PREFETCH_LEAD_SECONDS",
    "PREROLL_FRAMES",
    "PREROLL_TIMEOUT_SECONDS",
    "PROGRESS_TICK_SECONDS",
    "PROGRESS_WIDTH",
    "SEARCH_TOKEN_PATTERN",
    "SESSION_RESTORE_MAX_AGE_SECONDS",
    "STOPWORDS",
    "STREAM_EXPIRY_SAFETY_MARGIN",
    "STREAM_URL_TTL",
    "_INPROC_YTDLP",
    "AddSongModal",
    "AmbiguousTrackError",
    "Chapter",
    "ChapterJumpView",
    "ChapterQuickSelect",
    "DisambiguationResult",
    "ExtractionTiming",
    "GuildMusic",
    "LoopMode",
    "Music",
    "MusicError",
    "MusicOverflowSelect",
    "MusicPlayerView",
    "OpusCopyAudioSource",
    "ParsedQuery",
    "PlaylistDetailView",
    "PlaylistHubView",
    "QueueManagerView",
    "QueueRemoveSelect",
    "QuickFilterSelect",
    "QuickSpeakModal",
    "QuickVoiceSelect",
    "QuickVoiceStudioView",
    "SaveQueueAsPlaylistModal",
    "ScoredCandidate",
    "SearchCandidate",
    "SeekModal",
    "SkipEvent",
    "SkipHistoryView",
    "Track",
    "TrackDisambiguateView",
    "_BoundedStderr",
    "_InProcessYtDlp",
    "_call_extract_track",
    "_edit_controller_message",
    "_ffmpeg_before_args",
    "_flat_search_once",
    "_format_candidate_option_desc",
    "_load_inprocess_ytdlp",
    "_pick_playable_candidates_from_dict",
    "_run_ytdlp",
    "_search_tokens",
    "_shuffle_deque",
    "_use_inprocess_ytdlp",
    "_yt_dlp",
    "assess_disambiguation",
    "build_fallback_queries",
    "build_ffmpeg_source",
    "compute_track_gain_db",
    "extract_embedded_playlist_url",
    "extract_loudness_lufs",
    "extract_playlist_tracks",
    "extract_stream_expiry",
    "extract_track",
    "find_movement_chapter",
    "format_duration",
    "format_progress_bar",
    "is_playlist_url",
    "is_stream_url_stale",
    "music_actions",
    "next_loop_mode",
    "parse_chapters_from_info",
    "parse_loop_mode",
    "parse_music_query",
    "parse_opus_toc",
    "parse_timestamp",
    "parse_ytdlp_info",
    "parse_ytdlp_json",
    "pick_playable_search_candidates",
    "pick_playable_search_url",
    "pick_playable_search_urls",
    "rank_scored_candidates",
    "rank_search_candidates",
    "refresh_track",
    "render_controller_text",
    "reset_inprocess_ytdlp",
    "sanitize_query",
    "score_candidate_deep",
    "score_search_candidate",
    "search_disambiguated_candidates",
    "search_track_candidates",
]

log = logging.getLogger(__name__)
_REAL_EXTRACT_TRACK = extract_track


async def _call_extract_track(
    query: str,
    requester: str,
    *,
    allow_disambiguate: bool = False,
    force_picker: bool = False,
    requested_movement: int | None = None,
) -> Track:
    if extract_track is _REAL_EXTRACT_TRACK:
        return await extract_track(
            query,
            requester,
            allow_disambiguate=allow_disambiguate,
            force_picker=force_picker,
            requested_movement=requested_movement,
        )
    return await extract_track(query, requester)


class Music(commands.Cog):
    def __init__(
        self,
        tts: MusicTTSProtocol,
        hub: GuildAudioHub,
        *,
        stage: VCStageHub | None = None,
        store: Store | None = None,
    ) -> None:
        super().__init__()
        self.tts = tts
        self.hub = hub
        self.stage = stage
        self.store: Store | None = (
            store if store is not None else getattr(tts, "store", None)
        )
        self.guilds: dict[int, GuildMusic] = {}
        self._cleanup_tasks: set[asyncio.Task[None]] = set()
        self.karaoke_stop: Callable[[int], bool] | None = None
        self.karaoke_pause: (
            Callable[[discord.Guild, bool | None], Awaitable[str | None]] | None
        ) = None
        self.karaoke_queue_text: Callable[[int], str] | None = None
        self.gameshow_stop: Callable[[int], bool] | None = None
        self.arbiter: GuildVoiceArbiter = (
            getattr(tts, "arbiter", None) or GuildVoiceArbiter()
        )
        register = getattr(tts, "register_activity_check", None)
        if callable(register):
            register(self._has_active_session)

    def can_post_in(self, channel: object) -> bool:
        return can_post(channel)

    def _has_active_session(self, guild_id: int) -> bool:
        state = self.guilds.get(guild_id)
        return state is not None and (
            state.current is not None
            or bool(state.queue)
            or (state.worker is not None and not state.worker.done())
        )

    def _publish_stage(self, guild_id: int) -> None:
        publish_music_stage(self, guild_id)

    def _state(self, guild_id: int) -> GuildMusic:
        state = self.guilds.get(guild_id)
        if state is None:
            state = GuildMusic(guild_id=guild_id)
            self.guilds[guild_id] = state
        return state

    def _ensure_worker(self, guild: discord.Guild) -> None:
        state = self._state(guild.id)
        running = (
            state.worker is not None
            and not state.worker.done()
            and self.arbiter.owner_of(guild.id) == "music"
        )
        if not running:
            vc = guild_voice_client(guild)
            ch = getattr(vc, "channel", None) if vc is not None else None
            self.arbiter.apply(guild.id, ClaimMusic(int(getattr(ch, "id", 0) or 0)))
            for stop_cb in (
                self.karaoke_stop or getattr(self.tts, "karaoke_stop", None),
                self.gameshow_stop or getattr(self.tts, "gameshow_stop", None),
            ):
                if callable(stop_cb):
                    with contextlib.suppress(Exception):
                        stop_cb(guild.id)
        if state.worker is None or state.worker.done():
            state.worker_gen += 1
            state.worker = asyncio.create_task(
                self._play_loop(guild, state, state.worker_gen)
            )

    def _next_expected_track(self, state: GuildMusic) -> Track | None:
        if state.loop_mode == "single" and state.current is not None:
            return state.current
        if state.queue:
            return state.queue[0]
        return state.current if state.loop_mode == "all" else None

    def _prefetch_scope(self, state: GuildMusic) -> str:
        return f"music:{state.guild_id or id(state)}"

    def _prefetch_key(self, state: GuildMusic, webpage_url: str) -> str:
        return f"music:{state.guild_id or id(state)}:{webpage_url}"

    def _cancel_prefetch(self, state: GuildMusic) -> None:
        state.prefetch_epoch += 1
        default_governor().cancel_scope(self._prefetch_scope(state))
        if state.prefetch_task is not None and not state.prefetch_task.done():
            state.prefetch_task.cancel()
        state.prefetch_task = None

    def _invalidate_prefetch(self, state: GuildMusic) -> None:
        self._cancel_prefetch(state)
        state.prefetched = None

    def _schedule_prefetch(self, state: GuildMusic, current_duration: int) -> None:
        self._cancel_prefetch(state)
        upcoming = self._next_expected_track(state)
        if upcoming is None or not upcoming.webpage_url:
            return
        delay = max(0.0, current_duration - PREFETCH_LEAD_SECONDS)
        epoch = state.prefetch_epoch

        async def _prefetch() -> Track | None:
            expected = self._next_expected_track(state)
            if (
                state.prefetch_epoch != epoch
                or expected is None
                or expected.webpage_url != upcoming.webpage_url
            ):
                return None
            if (
                time.monotonic() - expected.fetched_at < STREAM_URL_TTL * 0.5
                and expected.stream_url
            ):
                state.prefetched = expected
                return expected
            refreshed = await refresh_track(expected)
            if state.prefetch_epoch != epoch:
                return None
            state.prefetched = refreshed
            log.info("Music prefetched fresh stream for %r", refreshed.title)
            return refreshed

        default_governor().submit(
            "music.next_track",
            self._prefetch_key(state, upcoming.webpage_url),
            _prefetch,
            scope=self._prefetch_scope(state),
            epoch=epoch,
            resource="yt_dlp",
            ttl_s=STREAM_URL_TTL * 0.5,
            delay_s=delay,
        )

    def set_loop_mode(self, guild: discord.Guild, mode: LoopMode) -> LoopMode:
        state = self._state(guild.id)
        state.loop_mode = mode
        if mode == "all" and state.shuffle and state.shuffle_cycle_remaining <= 0:
            state.shuffle_cycle_remaining = len(state.queue)
        expected = self._next_expected_track(state)
        if state.prefetched is not None and (
            expected is None or state.prefetched.webpage_url != expected.webpage_url
        ):
            self._invalidate_prefetch(state)
        notices: dict[LoopMode, str] = {
            "single": "🔂 Loop set to **Single** (repeating current track).",
            "all": "🔁 Loop set to **All** (repeating entire queue).",
            "off": "➡️ Loop turned **OFF**.",
        }
        state.last_notice = notices[mode]
        return mode

    def toggle_shuffle(
        self,
        guild: discord.Guild,
        *,
        enabled: bool | None = None,
        reshuffle: bool = False,
    ) -> tuple[bool, int]:
        state = self._state(guild.id)
        target = (not state.shuffle) if enabled is None else enabled
        state.shuffle = target
        shuffled_count = 0
        if target or reshuffle:
            if len(state.queue) >= 2:
                _shuffle_deque(state.queue)
                shuffled_count = len(state.queue)
                expected = self._next_expected_track(state)
                if state.prefetched is not None and (
                    expected is None
                    or state.prefetched.webpage_url != expected.webpage_url
                ):
                    state.prefetched = None
            state.shuffle_cycle_remaining = len(state.queue)
            state.last_notice = (
                f"🔀 Shuffle **ON** — shuffled **{shuffled_count}** queued tracks."
                if shuffled_count >= 2
                else "🔀 Shuffle **ON**."
            )
        else:
            state.shuffle_cycle_remaining = 0
            state.last_notice = "🔀 Shuffle **OFF**."
        return state.shuffle, shuffled_count

    async def _retire_controller(self, state: GuildMusic) -> None:
        old_view, old_msg = state.controller_view, state.controller_msg
        state.controller_view = None
        state.controller_msg = None
        if old_view is not None:
            old_view.stop()
        if old_msg is not None:
            with contextlib.suppress(discord.HTTPException):
                await _edit_controller_message(old_msg, view=None)

    async def refresh_controller(
        self, guild: discord.Guild, *, force_view: bool = False
    ) -> None:
        await refresh_music_controller(self, guild, force_view=force_view)

    async def edit_controller_interaction(
        self, interaction: discord.Interaction, guild: discord.Guild
    ) -> None:
        await edit_music_controller_interaction(self, interaction, guild)

    async def post_controller(
        self, ctx: commands.Context[commands.Bot], guild: discord.Guild
    ) -> None:
        state = self._state(guild.id)
        state.channel = ctx.channel
        await self._retire_controller(state)
        view = MusicPlayerView(self, guild)
        msg = await ctx.reply(
            render_controller_text(state, self.hub.mixer_for(guild.id)),
            view=view,
            allowed_mentions=ui.NONE,
            suppress_embeds=True,
        )
        view.message = msg
        state.controller_msg = msg
        state.controller_view = view
        self._publish_stage(guild.id)

    def remove_queued_track(self, guild: discord.Guild, index: int) -> Track | None:
        state = self.guilds.get(guild.id)
        if state is None or index < 0 or index >= len(state.queue):
            return None
        items = list(state.queue)
        removed = items.pop(index)
        state.queue = deque(items)
        if (
            state.prefetched is not None
            and state.prefetched.webpage_url == removed.webpage_url
        ):
            self._invalidate_prefetch(state)
        return removed

    def bump_queued_track(self, guild: discord.Guild, index: int) -> Track | None:
        state = self.guilds.get(guild.id)
        if state is None or index < 0 or index >= len(state.queue):
            return None
        items = list(state.queue)
        moved = items.pop(index)
        items.insert(0, moved)
        state.queue = deque(items)
        self._invalidate_prefetch(state)
        return moved

    def _voice_conflict_message(
        self, guild: discord.Guild, user_channel: object
    ) -> str | None:
        vc = guild_voice_client(guild)
        if vc is None or not vc.is_connected() or user_channel is None:
            return None
        cur_ch = getattr(vc, "channel", None)
        if (
            cur_ch is None
            or cur_ch == user_channel
            or self.arbiter.owner_of(guild.id) is None
        ):
            return None
        members = getattr(cur_ch, "members", None) or ()
        if not any(not getattr(m, "bot", False) for m in members):
            return None
        label = getattr(cur_ch, "mention", None) or f"#{getattr(cur_ch, 'name', 'VC')}"
        return f"I'm currently active in {label} — join there or stop playback first!"

    def seek_track(self, guild: discord.Guild, target_seconds: float) -> float | None:
        state = self.guilds.get(guild.id)
        if state is None or state.current is None:
            return None
        target = max(0.0, target_seconds)
        if state.current.duration > 2:
            target = min(target, float(state.current.duration - 2))
        state.seek_requested = target
        self.hub.mixer_for(guild.id).stop_music()
        if state.track_done is not None:
            state.track_done.set()
        return target

    def clear_queue_only(self, guild: discord.Guild) -> int:
        state = self.guilds.get(guild.id)
        if state is None:
            return 0
        count = len(state.queue)
        state.queue.clear()
        self._invalidate_prefetch(state)
        state.shuffle_cycle_remaining = 0
        return count

    def _record_search_context(
        self,
        state: GuildMusic,
        query: str,
        track: Track,
        alternatives: tuple[object, ...] = (),
    ) -> None:
        typed_alts = tuple(a for a in alternatives if isinstance(a, SearchCandidate))
        alts = typed_alts or track.alternatives
        if alts:
            state.last_search_query = query
            state.last_search_candidates = tuple(alts[:8])
            state.last_search_target_url = track.webpage_url
        embedded = extract_embedded_playlist_url(query)
        if embedded and not is_playlist_url(query):
            state.last_embedded_playlist_url = embedded

    async def enqueue_from_interaction(
        self,
        interaction: discord.Interaction,
        guild: discord.Guild,
        query: str,
        *,
        play_next: bool = False,
        allow_disambiguate: bool = False,
        force_picker: bool = False,
    ) -> str | None:
        return await enqueue_from_interaction(
            self,
            interaction,
            guild,
            query,
            extract_fn=_call_extract_track,
            extract_playlist_fn=extract_playlist_tracks,
            play_next=play_next,
            allow_disambiguate=allow_disambiguate,
            force_picker=force_picker,
        )

    async def enqueue_candidate_from_interaction(
        self,
        interaction: discord.Interaction,
        guild: discord.Guild,
        candidate: SearchCandidate,
        *,
        alternatives: tuple[SearchCandidate, ...] = (),
        query: str = "",
        play_next: bool = False,
        requested_movement: int | None = None,
    ) -> str | None:
        vc_or_err = await ensure_interaction_vc(self, interaction, guild)
        if isinstance(vc_or_err, str):
            return vc_or_err
        try:
            track = await _call_extract_track(
                candidate.url,
                interaction.user.display_name,
                requested_movement=requested_movement,
            )
        except MusicError as exc:
            return f"🎵 {exc}"
        if alternatives:
            track = replace(track, alternatives=alternatives)
        if not vc_or_err.is_connected():
            return "Voice channel disconnected while loading track."
        return await commit_tracks_after_resolve(
            self,
            guild,
            [track],
            query=query or candidate.title,
            actor_name=interaction.user.display_name,
            play_next=play_next,
        )

    async def replace_track_from_interaction(
        self,
        interaction: discord.Interaction,
        guild: discord.Guild,
        target_url: str,
        candidate: SearchCandidate,
        *,
        alternatives: tuple[SearchCandidate, ...] = (),
        query: str = "",
        requested_movement: int | None = None,
    ) -> str | None:
        vc = guild_voice_client(guild)
        if vc is None or not vc.is_connected():
            return await self.enqueue_candidate_from_interaction(
                interaction,
                guild,
                candidate,
                alternatives=alternatives,
                query=query,
                requested_movement=requested_movement,
            )
        return await replace_track_from_interaction(
            self,
            interaction,
            guild,
            target_url,
            candidate.url,
            candidate.title,
            extract_fn=_call_extract_track,
            alternatives=alternatives,
            query=query,
            requested_movement=requested_movement,
        )

    async def _play_single_attempt(
        self,
        guild: discord.Guild,
        vc: discord.VoiceClient,
        state: GuildMusic,
        track: Track,
        *,
        seek_seconds: float = 0.0,
    ) -> tuple[float, int | None]:
        return await run_single_attempt(
            self,
            guild,
            vc,
            state,
            track,
            build_source_fn=build_ffmpeg_source,
            seek_seconds=seek_seconds,
        )

    async def _play_loop(
        self, guild: discord.Guild, state: GuildMusic, gen: int | None = None
    ) -> None:
        await run_play_loop(self, guild, state, gen=gen, refresh_track_fn=refresh_track)

    def format_skip_notice(self, ev: SkipEvent) -> str:
        actor = f"**{ev.skipped_by}**" if ev.skipped_by else "Someone"
        el_s = format_duration(int(ev.elapsed_s))
        dur_s = format_duration(ev.track.duration)
        pos = f" (`{el_s}/{dur_s}`)" if ev.track.duration > 0 else ""
        req = (
            f" · requested by **{ev.track.requester}**"
            if ev.track.requester and ev.track.requester != ev.skipped_by
            else ""
        )
        extra = (
            f" & cleared **{ev.cleared_count}** queued" if ev.cleared_count > 0 else ""
        )
        return f"⏭️ {actor} skipped **{ev.track.title[:85]}**{pos}{req}{extra}."

    def last_skip_event(self, guild_id: int) -> SkipEvent | None:
        state = self.guilds.get(guild_id)
        if state is None or not state.skip_history:
            return None
        return state.skip_history[-1]

    async def _announce_skip(
        self, channel: discord.abc.Messageable | None, ev: SkipEvent
    ) -> None:
        if channel is None or not can_post(channel):
            return
        with contextlib.suppress(discord.HTTPException, AttributeError):
            await channel.send(
                self.format_skip_notice(ev),
                allowed_mentions=ui.NONE,
                suppress_embeds=True,
            )

    async def notify_external_skip(
        self, guild: discord.Guild, channel: discord.abc.Messageable | None = None
    ) -> None:
        await self.refresh_controller(guild)
        ev = self.last_skip_event(guild.id)
        if ev is not None:
            await self._announce_skip(channel or self._state(guild.id).channel, ev)

    def skip_track(
        self,
        guild: discord.Guild,
        clear_all: bool = False,
        *,
        skipped_by: str = "",
        skipped_by_id: int = 0,
        via: str = "",
    ) -> bool:
        return skip_music_track(
            self,
            guild,
            clear_all=clear_all,
            skipped_by=skipped_by,
            skipped_by_id=skipped_by_id,
            via=via,
        )

    def stop_guild(
        self, guild: discord.Guild, *, retire_controller: bool = True
    ) -> None:
        stop_music_guild(self, guild, retire_controller=retire_controller)

    async def _clear_message_view(self, msg: discord.Message) -> None:
        with contextlib.suppress(discord.HTTPException):
            await _edit_controller_message(msg, view=None)

    async def open_controller(self, ctx: commands.Context[commands.Bot]) -> None:
        if ctx.guild is not None:
            await self.post_controller(ctx, ctx.guild)

    def save_sessions(self, bot: commands.Bot, store: Store) -> int:
        return save_music_sessions(self, bot, store)

    async def restore_sessions(self, bot: commands.Bot, store: Store) -> int:
        return await restore_music_sessions(self, bot, store)

    async def _apply_loop_command(
        self, ctx: commands.Context[commands.Bot], mode: str
    ) -> None:
        await apply_loop_command(self, ctx, mode)

    async def _apply_shuffle_command(
        self, ctx: commands.Context[commands.Bot], mode: str
    ) -> None:
        await apply_shuffle_command(self, ctx, mode)

    async def _apply_seek_command(
        self, ctx: commands.Context[commands.Bot], raw_ts: str
    ) -> None:
        await apply_seek_command(self, ctx, raw_ts)

    async def _apply_chapter_command(
        self, ctx: commands.Context[commands.Bot], chapter_num: int
    ) -> None:
        await apply_chapter_command(self, ctx, chapter_num)

    def save_current_queue_as_playlist(
        self, guild: discord.Guild, name: str, *, owner_id: int, owner_name: str
    ) -> str:
        return save_queue_as_playlist(
            self, guild, name, owner_id=owner_id, owner_name=owner_name
        )

    def add_current_track_to_playlist(
        self, guild: discord.Guild, name: str, *, actor_id: int, actor_name: str
    ) -> str:
        return add_current_to_playlist(
            self, guild, name, actor_id=actor_id, actor_name=actor_name
        )

    async def add_query_to_playlist(
        self,
        guild: discord.Guild,
        name: str,
        query: str,
        *,
        actor_id: int,
        actor_name: str,
    ) -> str:
        return await add_query_track_to_playlist(
            self,
            guild,
            name,
            query,
            actor_id=actor_id,
            actor_name=actor_name,
            extract_fn=_call_extract_track,
        )

    def _build_tracks_from_saved_playlist(
        self,
        guild_id: int,
        name: str,
        requester: str,
        *,
        shuffle: bool = False,
        limit: int = MAX_QUEUE,
    ) -> tuple[MusicPlaylist, list[Track]] | str:
        return build_tracks_from_saved_playlist(
            self.store, guild_id, name, requester, shuffle=shuffle, limit=limit
        )

    async def play_saved_playlist_from_interaction(
        self,
        interaction: discord.Interaction,
        guild: discord.Guild,
        name: str,
        *,
        shuffle: bool = False,
    ) -> str | None:
        return await play_saved_playlist_interaction(
            self, interaction, guild, name, shuffle=shuffle
        )

    async def _run_playlist(
        self, ctx: commands.Context[commands.Bot], raw: str
    ) -> None:
        await run_playlist_command(self, ctx, raw)

    async def play_track(
        self,
        ctx: commands.Context[commands.Bot],
        query: str,
        *,
        play_next: bool = False,
        force_picker: bool = False,
    ) -> None:
        guild = ctx.guild
        if guild is None:
            return
        cleaned = " ".join(query.split()).strip()
        if not play_next and await dispatch_play_subcommand(self, ctx, guild, cleaned):
            return
        user_ch = getattr(getattr(ctx.author, "voice", None), "channel", None)
        conflict = self._voice_conflict_message(guild, user_ch)
        if conflict is not None:
            await ui.show(ctx, ui.card(conflict, ui.CAPY))
            return
        vc = await self.tts.ensure_voice(ctx)
        if vc is None:
            return
        slots = MAX_QUEUE - len(self._state(guild.id).queue)
        if slots <= 0:
            await ui.show(
                ctx, ui.card(f"Music queue is full (max {MAX_QUEUE} tracks).", ui.CAPY)
            )
            return
        tracks = await resolve_ctx_tracks(
            self,
            ctx,
            guild,
            cleaned,
            extract_fn=_call_extract_track,
            extract_playlist_fn=extract_playlist_tracks,
            slots=slots,
            play_next=play_next,
            force_picker=force_picker,
        )
        if tracks is None:
            return
        err = (
            "Disconnected from voice while loading that track."
            if not vc.is_connected()
            else await commit_tracks_after_resolve(
                self,
                guild,
                tracks,
                query=cleaned,
                actor_name=ctx.author.display_name,
                play_next=play_next,
                post_ctx=ctx,
            )
        )
        if err:
            await ui.show(ctx, ui.card(err, ui.CAPY))

    @commands.command(
        aliases=("pl", "playlists"),
        brief="Save, browse, and play server playlists.",
        help=(
            "Save, browse, and play server playlists: `?pl`, `?pl save <name>`, "
            "`?pl play <name>`, `?pl add <name> [song]`."
        ),
    )
    @commands.guild_only()
    async def playlist(
        self, ctx: commands.Context[commands.Bot], *, action: str = ""
    ) -> None:
        await self._run_playlist(ctx, action)

    @commands.command(
        aliases=("repeat",),
        help=(
            "Loop the current song or entire queue: "
            "`?loop single`, `?loop all`, or `?loop off`."
        ),
    )
    @commands.guild_only()
    async def loop(self, ctx: commands.Context[commands.Bot], mode: str = "") -> None:
        await self._apply_loop_command(ctx, mode)

    @commands.command(
        brief="Shuffle the upcoming music queue or toggle shuffle mode.",
        help=(
            "Shuffle the upcoming music queue or toggle shuffle mode: "
            "`?shuffle`, `?shuffle on`, or `?shuffle off`."
        ),
    )
    @commands.guild_only()
    async def shuffle(
        self, ctx: commands.Context[commands.Bot], mode: str = ""
    ) -> None:
        await self._apply_shuffle_command(ctx, mode)

    async def _run_queue(self, ctx: commands.Context[commands.Bot]) -> None:
        guild = ctx.guild
        if guild is None:
            return
        if (
            self.arbiter.owner_of(guild.id) == "karaoke"
            and self.karaoke_queue_text is not None
        ):
            await ctx.reply(self.karaoke_queue_text(guild.id), allowed_mentions=ui.NONE)
            return
        await self.post_controller(ctx, guild)

    @commands.command(
        aliases=("q", "np", "nowplaying"),
        help="Show the live music player, progress bar, and upcoming queue.",
    )
    @commands.guild_only()
    async def queue(self, ctx: commands.Context[commands.Bot]) -> None:
        await self._run_queue(ctx)

    async def _run_pause(self, ctx: commands.Context[commands.Bot]) -> None:
        await run_music_pause(self, ctx)

    @commands.command(
        aliases=("resume", "unpause"),
        help="Pause or resume the currently playing song.",
    )
    @commands.guild_only()
    async def pause(self, ctx: commands.Context[commands.Bot]) -> None:
        await self._run_pause(ctx)

    async def _run_stop(self, ctx: commands.Context[commands.Bot]) -> None:
        await run_music_stop(self, ctx)

    @commands.command(help="Stop music playback and clear the music queue.")
    @commands.guild_only()
    async def stop(self, ctx: commands.Context[commands.Bot]) -> None:
        await self._run_stop(ctx)

    @override
    async def cog_unload(self) -> None:
        for state in list(self.guilds.values()):
            self._cancel_prefetch(state)
            state.queue.clear()
            if state.controller_view is not None:
                state.controller_view.stop()
            if state.track_done is not None:
                state.track_done.set()
            if state.worker is not None and not state.worker.done():
                state.worker.cancel()
        tasks = [
            s.worker
            for s in self.guilds.values()
            if s.worker is not None and not s.worker.done()
        ]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if self._cleanup_tasks:
            cleanup = list(self._cleanup_tasks)
            for t in cleanup:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*cleanup, return_exceptions=True)
            self._cleanup_tasks.clear()
        self.guilds.clear()
