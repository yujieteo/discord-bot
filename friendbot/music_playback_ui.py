from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Awaitable
from dataclasses import replace
from typing import Protocol
from urllib.parse import parse_qsl, urlparse

import discord

from friendbot.music_models import (
    HLS_AUDIO_FORMAT,
    LONG_TRACK_PROGRESS_RESET_SECONDS,
    LONG_TRACK_TICK_SECONDS,
    MAX_LONG_TRACK_RESUMES,
    MAX_TRACK_RESUME_ATTEMPTS,
    PREROLL_FRAMES,
    PREROLL_TIMEOUT_SECONDS,
    PROGRESS_TICK_SECONDS,
    GuildMusic,
    MusicError,
    Track,
    _shuffle_deque,
    compute_track_gain_db,
    is_stream_url_stale,
)
from friendbot.music_ui import MusicTTSProtocol
from friendbot.music_ytdlp import _INPROC_YTDLP
from friendbot.speculate import default_governor
from friendbot.tts_presets import guild_voice_client
from friendbot.vc_arbiter import GuildVoiceArbiter, ReleaseOwner, VoiceControlBus
from friendbot.voice_mixer import (
    GuildAudioHub,
    NonBlockingAudioSource,
    _channel_target_bitrate_kbps,
    passthrough_tolerance_db_for_bitrate,
)

log = logging.getLogger(__name__)


class RefreshTrackFn(Protocol):
    def __call__(
        self,
        track: Track,
        *,
        ytdlp: str | None = None,
        force_cli: bool = False,
        format_selector: str | None = None,
    ) -> Awaitable[Track]: ...


class BuildSourceFn(Protocol):
    def __call__(
        self,
        track: Track,
        *,
        ffmpeg: str | None = None,
        normalize: bool = True,
        seek_seconds: float = 0.0,
        allow_opus_copy: bool = True,
    ) -> discord.FFmpegAudio: ...


class MusicPlaybackHost(Protocol):
    @property
    def tts(self) -> MusicTTSProtocol: ...

    @property
    def hub(self) -> GuildAudioHub: ...

    @property
    def arbiter(self) -> GuildVoiceArbiter: ...

    @property
    def bus(self) -> VoiceControlBus: ...

    @property
    def guilds(self) -> dict[int, GuildMusic]: ...

    def can_post_in(self, channel: object) -> bool: ...

    def _state(self, guild_id: int) -> GuildMusic: ...

    def _ensure_worker(self, guild: discord.Guild) -> None: ...

    def _prefetch_scope(self, state: GuildMusic) -> str: ...

    def _prefetch_key(self, state: GuildMusic, webpage_url: str) -> str: ...

    def _cancel_prefetch(self, state: GuildMusic) -> None: ...

    def _schedule_prefetch(self, state: GuildMusic, current_duration: int) -> None: ...

    async def refresh_controller(
        self, guild: discord.Guild, *, force_view: bool = False
    ) -> None: ...

    async def _play_single_attempt(
        self,
        guild: discord.Guild,
        vc: discord.VoiceClient,
        state: GuildMusic,
        track: Track,
        *,
        seek_seconds: float = 0.0,
    ) -> tuple[float, int | None]: ...


async def _prepare_play_source(
    source: discord.FFmpegAudio,
) -> tuple[discord.AudioSource, float]:
    if not isinstance(source, discord.FFmpegAudio):
        return source, 0.0
    t_pre = time.perf_counter()
    nb = NonBlockingAudioSource(source)
    await asyncio.to_thread(nb.wait_preroll, PREROLL_FRAMES, PREROLL_TIMEOUT_SECONDS)
    return nb, (time.perf_counter() - t_pre) * 1000.0


def _start_mixer_playback(
    host: MusicPlaybackHost,
    guild: discord.Guild,
    vc: discord.VoiceClient,
    state: GuildMusic,
    track: Track,
    play_source: discord.AudioSource,
    done: asyncio.Event,
    *,
    seek_seconds: float,
    preroll_ms: float,
) -> None:
    loop = asyncio.get_running_loop()
    vc_kbps = _channel_target_bitrate_kbps(vc)
    tol_db = passthrough_tolerance_db_for_bitrate(vc_kbps)
    gain_db: float | None = (
        compute_track_gain_db(track.loudness_lufs, passthrough_tolerance_db=tol_db)
        if track.loudness_lufs is not None or play_source.is_opus()
        else None
    )
    handoff_ms = (
        (time.perf_counter() - state.last_track_ended_at) * 1000
        if state.last_track_ended_at > 0
        else 0.0
    )

    def on_done_cb(ev: asyncio.Event = done) -> None:
        loop.call_soon_threadsafe(ev.set)

    if gain_db is not None:
        host.hub.play_music(
            guild.id,
            vc,
            play_source,
            on_done=on_done_cb,
            gain_db=gain_db,
            passthrough_tolerance_db=tol_db,
        )
    else:
        host.hub.play_music(guild.id, vc, play_source, on_done=on_done_cb)
    if state.resume_paused:
        state.resume_paused = False
        host.hub.mixer_for(guild.id).set_music_paused(paused=True)
        state.last_notice = "⏸️ Restored paused playback after restart."
    mode = (
        "opus-passthrough"
        if play_source.is_opus() and (gain_db is None or gain_db == 0.0)
        else ("opus-calibrated" if play_source.is_opus() else "pcm")
    )
    boost_tier = int(getattr(guild, "premium_tier", 0) or 0)
    log.info(
        "Music playing guild=%s vc_kbps=%d boost=%d title=%r fmt=%s "
        "mode=%s lufs=%s gain_db=%s duration=%ds seek=%.1fs "
        "preroll_ms=%.1f handoff_ms=%.1f",
        guild.id,
        vc_kbps,
        boost_tier,
        track.title,
        track.format_desc or "-",
        mode,
        f"{track.loudness_lufs:.2f}" if track.loudness_lufs is not None else "-",
        f"{gain_db:+.2f}" if gain_db is not None else "default",
        track.duration,
        seek_seconds,
        preroll_ms,
        handoff_ms,
    )


def _inspect_attempt_result(
    host: MusicPlaybackHost,
    guild: discord.Guild,
    source: discord.FFmpegAudio,
    track: Track,
) -> tuple[float, int | None]:
    elapsed = host.hub.mixer_for(guild.id).music_elapsed_seconds
    proc = getattr(source, "_process", None)
    returncode = getattr(proc, "returncode", None)
    if not isinstance(returncode, int):
        saved_rc = getattr(source, "last_returncode", None)
        returncode = saved_rc if isinstance(saved_rc, int) else None
    err_tail = getattr(source, "stderr_tail", "")
    if err_tail and (returncode not in (None, 0) or elapsed < 2.0):
        qs = dict(parse_qsl(urlparse(track.stream_url).query))
        log.warning(
            "Music FFmpeg stderr for %r (rc=%s elapsed=%.1fs c=%s): %s",
            track.title,
            returncode,
            elapsed,
            qs.get("c", "-"),
            err_tail,
        )
    return elapsed, returncode if isinstance(returncode, int) else None


async def run_single_attempt(
    host: MusicPlaybackHost,
    guild: discord.Guild,
    vc: discord.VoiceClient,
    state: GuildMusic,
    track: Track,
    *,
    build_source_fn: BuildSourceFn,
    seek_seconds: float = 0.0,
) -> tuple[float, int | None]:
    done = asyncio.Event()
    state.track_done = done
    state.skip_requested = False
    state.current_seek_offset = seek_seconds
    source = build_source_fn(track, seek_seconds=seek_seconds)
    play_source, preroll_ms = await _prepare_play_source(source)
    _start_mixer_playback(
        host,
        guild,
        vc,
        state,
        track,
        play_source,
        done,
        seek_seconds=seek_seconds,
        preroll_ms=preroll_ms,
    )
    await host.refresh_controller(guild)
    host._schedule_prefetch(state, max(0, int(track.duration - seek_seconds)))
    tick_interval = (
        LONG_TRACK_TICK_SECONDS if track.duration > 1800 else PROGRESS_TICK_SECONDS
    )

    async def _progress_ticker() -> None:
        while not done.is_set():
            await asyncio.sleep(tick_interval)
            if done.is_set() or state.current is not track:
                break
            if (
                state.controller_msg is not None
                and not host.hub.mixer_for(guild.id).music_paused
            ):
                await host.refresh_controller(guild)

    ticker = asyncio.create_task(_progress_ticker())
    try:
        await done.wait()
    finally:
        if not ticker.done():
            ticker.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await ticker
        host._cancel_prefetch(state)
    return _inspect_attempt_result(host, guild, source, track)


async def _resolve_next_track(
    host: MusicPlaybackHost,
    guild: discord.Guild,
    state: GuildMusic,
    track: Track,
    my_gen: int,
    refresh_track_fn: RefreshTrackFn,
) -> tuple[Track | None, bool]:
    prefetched_hit: Track | None = None
    if track.webpage_url:
        got = await default_governor().consume(
            host._prefetch_key(state, track.webpage_url),
            scope=host._prefetch_scope(state),
            expected_epoch=state.prefetch_epoch,
            wait_if_inflight=True,
        )
        if isinstance(got, Track) and got.webpage_url == track.webpage_url:
            prefetched_hit = got
    if (
        prefetched_hit is None
        and state.prefetched is not None
        and state.prefetched.webpage_url == track.webpage_url
    ):
        prefetched_hit = state.prefetched
    if prefetched_hit is not None:
        resolved = replace(prefetched_hit, start_at=track.start_at)
        state.prefetched = None
        state.current = resolved
        return resolved, False
    if not (track.webpage_url and is_stream_url_stale(track)):
        return track, False
    try:
        refreshed = await refresh_track_fn(track)
    except MusicError as exc:
        if state.worker_gen != my_gen:
            return None, True
        state.current = None
        state.current_seek_offset = 0.0
        state.last_notice = f"⚠️ Could not load **{track.title}**: {exc}"
        await host.refresh_controller(guild)
        return None, False
    if state.worker_gen != my_gen:
        return None, True
    resolved = replace(refreshed, start_at=track.start_at)
    state.current = resolved
    return resolved, False


def _is_premature_drop(
    vc: discord.VoiceClient,
    state: GuildMusic,
    track: Track,
    total_elapsed: float,
    rc: int | None,
) -> bool:
    if state.skip_requested or state.stop_requested or not vc.is_connected():
        return False
    truncated_mid_song = track.duration >= 20 and total_elapsed < track.duration - 8.0
    short_abort = track.duration >= 15 and total_elapsed < min(track.duration - 5, 5.0)
    return (rc not in (None, 0)) or truncated_mid_song or short_abort


async def _refresh_after_drop(
    track: Track,
    elapsed: float,
    total_elapsed: float,
    rc: int | None,
    total_resumes: int,
    refresh_track_fn: RefreshTrackFn,
) -> tuple[Track | None, float]:
    resume_at = max(0.0, total_elapsed - 1.0) if total_elapsed >= 4.0 else 0.0
    log.warning(
        "Music track %r dropped at %.1f/%ds (rc=%s, resume=%d/%d); "
        "refreshing URL and resuming at %.1fs",
        track.title,
        total_elapsed,
        track.duration,
        rc,
        total_resumes + 1,
        MAX_LONG_TRACK_RESUMES,
        resume_at,
    )
    use_hls = elapsed < 1.5 and (
        "googlevideo.com/videoplayback" in track.stream_url
        or "c=VISIONOS" in track.stream_url
    )
    use_cli = use_hls or (
        elapsed < 1.5 and bool(track.timing and track.timing.in_process)
    )
    try:
        if use_cli:
            _INPROC_YTDLP.reset()
            log.info(
                "Music retrying %r with fresh CLI yt-dlp after early drop%s",
                track.title,
                " (HLS fallback)" if use_hls else "",
            )
        if use_hls:
            refreshed = await refresh_track_fn(
                track, force_cli=True, format_selector=HLS_AUDIO_FORMAT
            )
        elif use_cli:
            refreshed = await refresh_track_fn(track, force_cli=True)
        else:
            refreshed = await refresh_track_fn(track)
    except MusicError:
        return None, resume_at
    return refreshed, resume_at


async def _play_track_with_resumes(
    host: MusicPlaybackHost,
    guild: discord.Guild,
    vc: discord.VoiceClient,
    state: GuildMusic,
    track: Track,
    my_gen: int,
    refresh_track_fn: RefreshTrackFn,
) -> tuple[Track, bool, bool]:
    seek_offset = track.start_at
    stalled_attempts = 0
    consecutive_drops = 0
    total_resumes = 0
    while True:
        if state.worker_gen != my_gen:
            return track, False, True
        elapsed, rc = await host._play_single_attempt(
            guild, vc, state, track, seek_seconds=seek_offset
        )
        if state.worker_gen != my_gen:
            return track, False, True
        if state.seek_requested is not None:
            seek_offset = state.seek_requested
            state.seek_requested = None
            stalled_attempts = 0
            consecutive_drops = 0
            continue
        total_elapsed = seek_offset + elapsed
        if not _is_premature_drop(vc, state, track, total_elapsed, rc):
            return track, False, False
        stalled_attempts, consecutive_drops = _update_drop_counters(
            elapsed, stalled_attempts, consecutive_drops
        )
        can_retry = (
            consecutive_drops < MAX_TRACK_RESUME_ATTEMPTS
            and total_resumes < MAX_LONG_TRACK_RESUMES
            and stalled_attempts < 2
            and bool(track.webpage_url)
        )
        if can_retry:
            refreshed, resume_at = await _refresh_after_drop(
                track, elapsed, total_elapsed, rc, total_resumes, refresh_track_fn
            )
            if state.worker_gen != my_gen:
                return track, False, True
            if refreshed is not None:
                track = refreshed
                state.current = track
                seek_offset = resume_at
                total_resumes += 1
                continue
        log.warning(
            "Music track %r failed playback (elapsed=%.1f/%ds rc=%s)",
            track.title,
            total_elapsed,
            track.duration,
            rc,
        )
        state.last_notice = (
            f"⚠️ Playback interrupted for **{track.title}** — moved on."
            if total_elapsed >= 5.0
            else f"⚠️ Playback failed for **{track.title}** — skipped."
        )
        return track, True, False


def _update_drop_counters(
    elapsed: float, stalled_attempts: int, consecutive_drops: int
) -> tuple[int, int]:
    if elapsed < 1.5:
        return stalled_attempts + 1, consecutive_drops + 1
    if elapsed >= LONG_TRACK_PROGRESS_RESET_SECONDS:
        return 0, 0
    return 0, consecutive_drops + 1


def _finalize_track_iteration(
    vc: discord.VoiceClient,
    state: GuildMusic,
    track: Track,
    *,
    track_failed: bool,
) -> None:
    was_skipped = state.skip_requested
    was_stopped = state.stop_requested
    was_clear_all = state.clear_all_requested
    if not was_stopped and not was_clear_all and not track_failed and vc.is_connected():
        looped = replace(track, start_at=0.0)
        if state.loop_mode == "single" and not was_skipped:
            state.queue.appendleft(looped)
        elif state.loop_mode == "all" and (not was_skipped or state.queue):
            state.queue.append(looped)
            if state.shuffle:
                state.shuffle_cycle_remaining -= 1
                if state.shuffle_cycle_remaining <= 0 and len(state.queue) >= 2:
                    _shuffle_deque(state.queue, avoid_first_url=track.webpage_url)
                    state.shuffle_cycle_remaining = len(state.queue)
    state.last_track_ended_at = time.perf_counter()
    state.current = None
    state.current_seek_offset = 0.0
    state.track_done = None
    state.skip_requested = False
    state.clear_all_requested = False


async def _run_one_queued_track(
    host: MusicPlaybackHost,
    guild: discord.Guild,
    vc: discord.VoiceClient,
    state: GuildMusic,
    my_gen: int,
    refresh_track_fn: RefreshTrackFn,
) -> bool:
    track = state.queue.popleft()
    state.stop_requested = False
    state.clear_all_requested = False
    state.current = track
    state.current_seek_offset = track.start_at
    if state.preserve_notice_once:
        state.preserve_notice_once = False
    else:
        state.last_notice = ""
    resolved, stale_gen = await _resolve_next_track(
        host, guild, state, track, my_gen, refresh_track_fn
    )
    if stale_gen:
        return True
    if resolved is None:
        return False
    track = resolved
    track_failed = False
    try:
        track, track_failed, aborted = await _play_track_with_resumes(
            host, guild, vc, state, track, my_gen, refresh_track_fn
        )
        return aborted
    except asyncio.CancelledError:
        raise
    except Exception:
        track_failed = True
        log.exception("Music playback error for %r", track.title)
        if state.worker_gen == my_gen:
            state.last_notice = f"⚠️ Playback error for **{track.title}** — skipped."
        return False
    finally:
        if state.worker_gen == my_gen:
            _finalize_track_iteration(vc, state, track, track_failed=track_failed)


async def run_play_loop(
    host: MusicPlaybackHost,
    guild: discord.Guild,
    state: GuildMusic,
    *,
    gen: int | None = None,
    refresh_track_fn: RefreshTrackFn,
) -> None:
    my_gen = state.worker_gen if gen is None else gen
    try:
        while state.queue and state.worker_gen == my_gen:
            vc = guild_voice_client(guild)
            if vc is None or not vc.is_connected():
                state.queue.clear()
                break
            aborted = await _run_one_queued_track(
                host, guild, vc, state, my_gen, refresh_track_fn
            )
            if aborted:
                return
    finally:
        if state.worker_gen == my_gen:
            host._cancel_prefetch(state)
            state.current = None
            state.current_seek_offset = 0.0
            state.track_done = None
            state.last_track_ended_at = 0.0
            if state.worker is asyncio.current_task():
                state.worker = None
            host.bus.apply(guild.id, ReleaseOwner("music"))
            await host.refresh_controller(guild)
