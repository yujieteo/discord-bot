from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import deque
from collections.abc import Awaitable
from dataclasses import replace
from typing import Protocol, cast

import discord
from discord.ext import commands

from friendbot import ui
from friendbot.music_extract import extract_playlist_tracks
from friendbot.music_modals_ui import TrackDisambiguateView
from friendbot.music_models import (
    MAX_QUEUE,
    AmbiguousTrackError,
    GuildMusic,
    MusicError,
    SkipEvent,
    Track,
    format_duration,
    is_playlist_url,
)
from friendbot.music_ui import (
    MusicCogProtocol,
    _edit_controller_message,
    render_controller_text,
)
from friendbot.music_views import MusicPlayerView
from friendbot.tts_presets import VoiceTarget, guild_voice_client
from friendbot.vc_arbiter import ReleaseOwner, SetOwnerPaused
from friendbot.vc_stage import VCStageHub

log = logging.getLogger(__name__)


class ExtractPlaylistFn(Protocol):
    def __call__(
        self,
        url: str,
        requester: str,
        *,
        limit: int = MAX_QUEUE,
        ytdlp: str | None = None,
    ) -> Awaitable[list[Track]]: ...


class CallExtractFn(Protocol):
    def __call__(
        self,
        query: str,
        requester: str,
        *,
        allow_disambiguate: bool = False,
        force_picker: bool = False,
        requested_movement: int | None = None,
    ) -> Awaitable[Track]: ...


class MusicLifecycleHost(MusicCogProtocol, Protocol):
    @property
    def stage(self) -> VCStageHub | None: ...

    @property
    def guilds(self) -> dict[int, GuildMusic]: ...

    @property
    def _cleanup_tasks(self) -> set[asyncio.Task[None]]: ...

    def _ensure_worker(self, guild: discord.Guild) -> None: ...

    def _cancel_prefetch(self, state: GuildMusic) -> None: ...

    def _invalidate_prefetch(self, state: GuildMusic) -> None: ...

    def _voice_conflict_message(
        self, guild: discord.Guild, user_channel: object
    ) -> str | None: ...

    def _record_search_context(
        self,
        state: GuildMusic,
        query: str,
        track: Track,
        alternatives: tuple[object, ...] = (),
    ) -> None: ...

    def format_skip_notice(self, ev: SkipEvent) -> str: ...

    def _publish_stage(self, guild_id: int) -> None: ...

    async def _retire_controller(self, state: GuildMusic) -> None: ...

    async def post_controller(
        self, ctx: commands.Context[commands.Bot], guild: discord.Guild
    ) -> None: ...

    async def _clear_message_view(self, msg: discord.Message) -> None: ...


def publish_music_stage(host: MusicLifecycleHost, guild_id: int) -> None:
    if host.stage is None:
        return
    state = host.guilds.get(guild_id)
    if state is None or state.current is None:
        host.stage.publish(
            guild_id,
            activity="music",
            phase="idle",
            title="Music Player",
            subtitle="Queue empty — use `?play <song>` to start listening!",
            payload={
                "track": "",
                "requester": "",
                "elapsed": 0.0,
                "duration": 0,
                "paused": False,
                "queue": [],
            },
        )
        return
    mixer = host.hub.mixer_for(guild_id)
    paused = mixer.music_paused
    last_skip = state.skip_history[-1] if state.skip_history else None
    host.stage.publish(
        guild_id,
        activity="music",
        phase="paused" if paused else "playing",
        title="Music Player",
        subtitle=state.last_notice or ("Paused" if paused else "Live in VC"),
        payload={
            "track": state.current.title,
            "requester": state.current.requester,
            "elapsed": round(
                state.current_seek_offset + mixer.music_elapsed_seconds, 2
            ),
            "duration": state.current.duration,
            "paused": paused,
            "loop_mode": state.loop_mode,
            "shuffle": state.shuffle,
            "queue": [t.title for t in list(state.queue)[:8]],
            "last_skip": (
                {
                    "title": last_skip.track.title,
                    "skipped_by": last_skip.skipped_by,
                    "elapsed": round(last_skip.elapsed_s, 1),
                }
                if last_skip is not None
                else None
            ),
        },
    )


async def refresh_music_controller(
    host: MusicLifecycleHost, guild: discord.Guild, *, force_view: bool = False
) -> None:
    host._publish_stage(guild.id)
    state = host.guilds.get(guild.id)
    if state is None or state.controller_msg is None:
        return
    mixer = host.hub.mixer_for(guild.id)
    view_changed = force_view
    if state.controller_view is None:
        state.controller_view = MusicPlayerView(host, guild)
        view_changed = True
    else:
        view_changed = (
            state.controller_view.sync_items(force=force_view) or view_changed
        )
    content = render_controller_text(state, mixer)
    try:
        if view_changed and isinstance(state.controller_view, discord.ui.View):
            await _edit_controller_message(
                state.controller_msg,
                content=content,
                view=state.controller_view,
                allowed_mentions=ui.NONE,
            )
        else:
            await _edit_controller_message(
                state.controller_msg,
                content=content,
                allowed_mentions=ui.NONE,
            )
    except discord.NotFound:
        if state.controller_view is not None:
            state.controller_view.stop()
        state.controller_msg = None
        state.controller_view = None
    except discord.HTTPException:
        log.debug("Controller message edit failed in guild %s", guild.id)


async def edit_music_controller_interaction(
    host: MusicLifecycleHost,
    interaction: discord.Interaction,
    guild: discord.Guild,
) -> None:
    host._publish_stage(guild.id)
    state = host._state(guild.id)
    mixer = host.hub.mixer_for(guild.id)
    view = (
        state.controller_view
        if isinstance(state.controller_view, MusicPlayerView)
        else MusicPlayerView(host, guild)
    )
    view.sync_items()
    state.controller_view = view
    content = render_controller_text(state, mixer)
    if not interaction.response.is_done():
        try:
            await interaction.response.edit_message(
                content=content,
                view=view,
                allowed_mentions=ui.NONE,
                suppress_embeds=True,
            )
            return
        except (discord.NotFound, discord.HTTPException):
            log.debug(
                "Controller interaction edit failed in guild %s; falling back",
                guild.id,
            )
    if state.controller_msg is not None:
        with contextlib.suppress(discord.HTTPException):
            await _edit_controller_message(
                state.controller_msg,
                content=content,
                view=view,
                allowed_mentions=ui.NONE,
            )


async def ensure_interaction_vc(
    host: MusicLifecycleHost,
    interaction: discord.Interaction,
    guild: discord.Guild,
) -> discord.VoiceClient | str:
    user_ch = getattr(getattr(interaction.user, "voice", None), "channel", None)
    conflict = host._voice_conflict_message(guild, user_ch)
    if conflict is not None:
        return conflict
    vc = guild_voice_client(guild)
    if vc is not None and vc.is_connected():
        return vc
    if user_ch is None:
        return "Join a voice channel first!"
    vc = await host.tts._connect_channel(guild, cast(VoiceTarget, user_ch))
    return vc if vc is not None else "Could not join your voice channel."


async def commit_tracks_after_resolve(
    host: MusicLifecycleHost,
    guild: discord.Guild,
    tracks: list[Track],
    *,
    query: str,
    actor_name: str,
    play_next: bool = False,
    post_ctx: commands.Context[commands.Bot] | None = None,
) -> str | None:
    state = host._state(guild.id)
    slots_now = MAX_QUEUE - len(state.queue)
    if slots_now <= 0:
        return f"Music queue is full (max {MAX_QUEUE} tracks)."
    tracks = tracks[:slots_now]
    if len(tracks) == 1:
        host._record_search_context(state, query, tracks[0])
    chap_suffix = (
        f" · ⏩ {tracks[0].chapter_jump_label}"
        if len(tracks) == 1 and tracks[0].chapter_jump_label
        else ""
    )
    if play_next and len(tracks) == 1:
        state.queue.appendleft(tracks[0])
        host._invalidate_prefetch(state)
        state.last_notice = (
            f"⏭️ Playing next: **{tracks[0].title}** ({actor_name}){chap_suffix}."
        )
    elif len(tracks) > 1:
        state.queue.extend(tracks)
        state.last_notice = (
            f"🎵 Queued **{len(tracks)}** tracks from playlist "
            f"(starting with **{tracks[0].title}**)."
        )
    else:
        pos = len(state.queue) + (1 if state.current is not None else 0)
        state.queue.append(tracks[0])
        if pos > 0:
            state.last_notice = (
                f"🎵 Queued **#{pos}**: **{tracks[0].title}** "
                f"(`{format_duration(tracks[0].duration)}`){chap_suffix}."
            )
        elif chap_suffix:
            state.last_notice = f"⏩ Jumped to **{tracks[0].chapter_jump_label}**."
            state.preserve_notice_once = True
        else:
            state.last_notice = (
                f"🎵 Now loading **{tracks[0].title}**!" if post_ctx is None else ""
            )
    if state.shuffle:
        state.shuffle_cycle_remaining += len(tracks)
    host._ensure_worker(guild)
    if post_ctx is not None:
        await host.post_controller(post_ctx, guild)
    else:
        await host.refresh_controller(guild)
    return None


async def enqueue_from_interaction(
    host: MusicLifecycleHost,
    interaction: discord.Interaction,
    guild: discord.Guild,
    query: str,
    *,
    extract_fn: CallExtractFn,
    extract_playlist_fn: ExtractPlaylistFn = extract_playlist_tracks,
    play_next: bool = False,
    allow_disambiguate: bool = False,
    force_picker: bool = False,
) -> str | None:
    vc_or_err = await ensure_interaction_vc(host, interaction, guild)
    if isinstance(vc_or_err, str):
        return vc_or_err
    slots = MAX_QUEUE - len(host._state(guild.id).queue)
    if slots <= 0:
        return f"Music queue is full (max {MAX_QUEUE} tracks)."
    try:
        if is_playlist_url(query):
            tracks = await extract_playlist_fn(
                query, interaction.user.display_name, limit=slots
            )
        else:
            tracks = [
                await extract_fn(
                    query,
                    interaction.user.display_name,
                    allow_disambiguate=allow_disambiguate,
                    force_picker=force_picker,
                )
            ]
    except AmbiguousTrackError as amb:
        picker = TrackDisambiguateView(
            host,
            guild,
            amb.query,
            list(amb.result.scored),
            requester_id=interaction.user.id,
            reason=amb.result.reason,
            play_next=play_next,
            requested_movement=amb.result.parsed.movement,
            ephemeral=True,
        )
        with contextlib.suppress(discord.HTTPException):
            await interaction.followup.send(
                picker.render_text(), view=picker, ephemeral=True
            )
        return "__DISAMBIGUATE_SHOWN__"
    except MusicError as exc:
        return f"🎵 {exc}"
    if not vc_or_err.is_connected():
        return "Voice channel disconnected while loading track."
    return await commit_tracks_after_resolve(
        host,
        guild,
        tracks,
        query=query,
        actor_name=interaction.user.display_name,
        play_next=play_next,
    )


async def replace_track_from_interaction(
    host: MusicLifecycleHost,
    interaction: discord.Interaction,
    guild: discord.Guild,
    target_url: str,
    candidate_url: str,
    candidate_title: str,
    *,
    extract_fn: CallExtractFn,
    alternatives: tuple[object, ...] = (),
    query: str = "",
    requested_movement: int | None = None,
) -> str | None:
    member = interaction.user
    try:
        track = await extract_fn(
            candidate_url,
            member.display_name,
            requested_movement=requested_movement,
        )
    except MusicError as exc:
        return f"🎵 {exc}"
    state = host._state(guild.id)
    host._record_search_context(
        state, query or state.last_search_query, track, alternatives
    )
    items = list(state.queue)
    for idx, queued in enumerate(items):
        if queued.webpage_url == target_url:
            items[idx] = track
            state.queue = deque(items)
            host._invalidate_prefetch(state)
            state.last_notice = (
                f"🔁 **{member.display_name}** switched queued #{idx + 1} "
                f"to **{track.title}**."
            )
            await host.refresh_controller(guild)
            return None
    if state.current is not None and (
        target_url == "__CURRENT__" or state.current.webpage_url == target_url
    ):
        state.queue.appendleft(track)
        host._invalidate_prefetch(state)
        state.last_notice = (
            f"🔁 **{member.display_name}** switched to **{track.title}**."
        )
        state.preserve_notice_once = True
        state.skip_requested = True
        host.hub.mixer_for(guild.id).stop_music()
        if state.track_done is not None:
            state.track_done.set()
        await host.refresh_controller(guild)
        return None
    return await commit_tracks_after_resolve(
        host,
        guild,
        [track],
        query=query or candidate_title,
        actor_name=member.display_name,
        play_next=True,
    )


def skip_music_track(
    host: MusicLifecycleHost,
    guild: discord.Guild | int,
    clear_all: bool = False,
    *,
    skipped_by: str = "",
    skipped_by_id: int = 0,
    via: str = "",
) -> bool:
    guild_id = guild if isinstance(guild, int) else guild.id
    state = host.guilds.get(guild_id)
    if state is None:
        return False
    had_work = state.current is not None or bool(state.queue)
    current_track = state.current
    mixer = host.hub.mixer_for(guild_id)
    elapsed_s = (
        state.current_seek_offset + mixer.music_elapsed_seconds
        if current_track is not None
        else 0.0
    )
    cleared_count = len(state.queue) if clear_all else 0
    state.skip_requested = True
    if clear_all:
        state.clear_all_requested = True
        state.queue.clear()
        state.prefetched = None
    if current_track is not None:
        ev = SkipEvent(
            track=current_track,
            skipped_by=skipped_by.strip()[:60],
            skipped_by_id=int(skipped_by_id or 0),
            elapsed_s=max(0.0, elapsed_s),
            via=via,
            cleared_count=cleared_count,
        )
        state.skip_history.append(ev)
        state.last_notice = host.format_skip_notice(ev)
        state.preserve_notice_once = True
        log.info(
            "Music skipped guild=%s by=%r(%s) title=%r elapsed=%.1f/%ds "
            "via=%s cleared=%d",
            guild_id,
            ev.skipped_by or "-",
            ev.skipped_by_id,
            current_track.title,
            ev.elapsed_s,
            current_track.duration,
            via or "-",
            cleared_count,
        )
    elif clear_all and cleared_count > 0:
        actor = f"**{skipped_by}**" if skipped_by else "Someone"
        state.last_notice = f"⏭️ {actor} cleared **{cleared_count}** queued track(s)."
        state.preserve_notice_once = True
    stopped = mixer.stop_music()
    if state.track_done is not None:
        state.track_done.set()
    return had_work or stopped


def stop_music_guild(
    host: MusicLifecycleHost,
    guild: discord.Guild | int,
    *,
    retire_controller: bool = True,
) -> None:
    guild_id = guild if isinstance(guild, int) else guild.id
    owner_before = host.arbiter.owner_of(guild_id)
    state = host.guilds.get(guild_id)
    had_music_state = state is not None and (
        state.current is not None or state.worker is not None
    )
    if state is not None:
        state.worker_gen += 1
        state.stop_requested = True
        state.clear_all_requested = True
        state.resume_paused = False
        state.loop_mode = "off"
        state.shuffle = False
        state.shuffle_cycle_remaining = 0
        state.queue.clear()
        state.current = None
        state.current_seek_offset = 0.0
        state.prefetched = None
        host._cancel_prefetch(state)
        if state.track_done is not None:
            state.track_done.set()
            state.track_done = None
        old_worker = state.worker
        state.worker = None
        if old_worker is not None and not old_worker.done():
            old_worker.cancel()
        if retire_controller:
            old_msg = state.controller_msg
            if state.controller_view is not None:
                state.controller_view.stop()
            state.controller_view = None
            state.controller_msg = None
            host.guilds.pop(guild_id, None)
            if old_msg is not None:
                with contextlib.suppress(RuntimeError):
                    task = asyncio.get_running_loop().create_task(
                        host._clear_message_view(old_msg)
                    )
                    host._cleanup_tasks.add(task)
                    task.add_done_callback(host._cleanup_tasks.discard)
    host.bus.apply(guild_id, ReleaseOwner("music"))
    if owner_before != "karaoke" or had_music_state:
        host.hub.mixer_for(guild_id).stop_music()


async def run_music_pause(
    host: MusicLifecycleHost, ctx: commands.Context[commands.Bot]
) -> None:
    guild = ctx.guild
    if guild is None:
        return
    invoked = (ctx.invoked_with or "pause").casefold()
    if host.arbiter.owner_of(guild.id) == "karaoke":
        target_paused: bool | None = False if invoked in {"resume", "unpause"} else None
        notice = await host.bus.pause_karaoke(guild.id, paused=target_paused)
        if notice:
            with contextlib.suppress(discord.HTTPException):
                await ctx.message.add_reaction("⏸️" if "Paused" in notice else "▶️")
            return
    mixer = host.hub.mixer_for(guild.id)
    if invoked in {"resume", "unpause"}:
        if not mixer.set_music_paused(paused=False):
            await ui.show(ctx, ui.card("No song is playing right now.", ui.CAPY))
            return
        paused = False
    else:
        paused = mixer.toggle_music_pause()
        if paused is None:
            await ui.show(ctx, ui.card("No song is playing right now.", ui.CAPY))
            return
    state = host._state(guild.id)
    host.bus.apply(guild.id, SetOwnerPaused("music", paused))
    title = state.current.title if state.current else "current track"
    state.last_notice = (
        f"⏸️ Paused **{title}**." if paused else f"▶️ Resumed **{title}**."
    )
    if state.controller_msg is not None:
        await host.refresh_controller(guild)
        with contextlib.suppress(discord.HTTPException):
            await ctx.message.add_reaction("⏸️" if paused else "▶️")
    else:
        await host.post_controller(ctx, guild)


async def run_music_stop(
    host: MusicLifecycleHost, ctx: commands.Context[commands.Bot]
) -> None:
    guild = ctx.guild
    if guild is None:
        return
    if host.arbiter.owner_of(guild.id) == "karaoke" and host.bus.stop_karaoke(guild.id):
        await ui.show(
            ctx,
            ui.card("⏹️ Stopped karaoke and cleared the karaoke queue.", ui.CAPY),
        )
        return
    had_music = host.hub.mixer_for(guild.id).has_music or bool(
        host.guilds.get(guild.id) and host.guilds[guild.id].queue
    )
    state = host.guilds.get(guild.id)
    host.stop_guild(guild, retire_controller=False)
    actor = ctx.author.display_name
    stop_msg = (
        f"⏹️ **{actor}** stopped music and cleared the queue."
        if had_music
        else "No music is playing right now."
    )
    if state is not None and state.controller_msg is not None:
        state.last_notice = stop_msg
        await host.refresh_controller(guild)
        with contextlib.suppress(discord.HTTPException):
            await ctx.message.add_reaction("⏹️")
        return
    await ui.show(ctx, ui.card(stop_msg, ui.CAPY))


async def resolve_ctx_tracks(
    host: MusicLifecycleHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    cleaned: str,
    *,
    extract_fn: CallExtractFn,
    extract_playlist_fn: ExtractPlaylistFn = extract_playlist_tracks,
    slots: int,
    play_next: bool,
    force_picker: bool,
) -> list[Track] | None:
    async with ctx.typing():
        try:
            if is_playlist_url(cleaned):
                return await extract_playlist_fn(
                    cleaned, ctx.author.display_name, limit=slots
                )
            return [
                await extract_fn(
                    cleaned,
                    ctx.author.display_name,
                    allow_disambiguate=True,
                    force_picker=force_picker,
                )
            ]
        except AmbiguousTrackError as amb:
            picker = TrackDisambiguateView(
                host,
                guild,
                amb.query,
                list(amb.result.scored),
                requester_id=ctx.author.id,
                reason=amb.result.reason,
                play_next=play_next,
                requested_movement=amb.result.parsed.movement,
            )
            picker.message = await ctx.reply(
                picker.render_text(),
                view=picker,
                allowed_mentions=ui.NONE,
                suppress_embeds=True,
            )
            return None
        except MusicError as exc:
            await ui.show(ctx, ui.card(f"🎵 {exc}", ui.CAPY))
            return None


def apply_track_alternatives(track: Track, alternatives: tuple[object, ...]) -> Track:
    if not alternatives:
        return track
    return replace(track, alternatives=track.alternatives)


async def notify_music_external_skip(
    host: MusicLifecycleHost, guild: discord.Guild | int, channel: object = None
) -> None:
    guild_id = guild if isinstance(guild, int) else guild.id
    state = host.guilds.get(guild_id)
    view = state.controller_view if state is not None else None
    view_guild = (
        guild
        if not isinstance(guild, int)
        else (view.guild if isinstance(view, MusicPlayerView) else None)
    )
    if view_guild is not None:
        await host.refresh_controller(view_guild)
    else:
        host._publish_stage(guild_id)
    ev = host.last_skip_event(guild_id)
    if ev is not None:
        target = channel or (state.channel if state is not None else None)
        await host._announce_skip(cast(discord.abc.Messageable | None, target), ev)
