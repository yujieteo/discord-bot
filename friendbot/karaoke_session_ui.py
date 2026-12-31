from __future__ import annotations

import asyncio
import contextlib
import inspect
import io
import logging
import re
import time

import discord
from discord.ext import commands

from friendbot import ui
from friendbot.karaoke_dsp import format_pitch_shift, format_sync_offset
from friendbot.karaoke_models import (
    DISCORD_MAX_UPLOAD_BYTES,
    PITCH_NOTICE_DELETE_AFTER,
    TELEPROMPTER_IDLE_TICK_SEC,
    TELEPROMPTER_MIN_EDIT_INTERVAL,
    GuildKaraokeState,
    PCM48AudioSource,
    QueuedKaraokeTrack,
    VoiceChannelTarget,
    clamp_semitones,
    format_pitch_change_notice,
    next_teleprompter_delay,
)
from friendbot.karaoke_protocols_ui import KaraokeHostProtocol
from friendbot.karaoke_runner import publish_beam_session
from friendbot.karaoke_stage import KaraokeBeamServer
from friendbot.karaoke_views import KaraokeControlView
from friendbot.limits import can_post
from friendbot.music_models import Track
from friendbot.speculate import default_governor
from friendbot.tts_presets import guild_voice_client
from friendbot.vc_arbiter import ClaimKaraoke, SetOwnerPaused
from friendbot.voice_mixer import MixerClockSnapshot, VoiceMixer

log = logging.getLogger(__name__)


async def _send_to_channel(
    channel: object,
    content: str | None = None,
    *,
    file: discord.File | None = None,
    delete_after: float | None = None,
) -> None:
    send_fn: object = getattr(channel, "send", None)
    if not callable(send_fn):
        return
    with contextlib.suppress(discord.HTTPException):
        if file is not None:
            res = send_fn(file=file, allowed_mentions=ui.NONE)
        elif delete_after is not None and content is not None:
            res = send_fn(content, allowed_mentions=ui.NONE, delete_after=delete_after)
        elif content is not None:
            res = send_fn(content, allowed_mentions=ui.NONE)
        else:
            return
        if inspect.isawaitable(res):
            await res


async def announce_pitch_change(
    channel: object,
    *,
    actor: object,
    old_semi: int,
    new_semi: int,
) -> None:
    if actor is None or channel is None or not can_post(channel):
        return
    notice = format_pitch_change_notice(actor, old_semi, new_semi)
    await _send_to_channel(channel, notice, delete_after=PITCH_NOTICE_DELETE_AFTER)


async def toggle_pause_live(
    cog: KaraokeHostProtocol,
    guild: discord.Guild,
    paused: bool | None = None,
) -> str | None:
    state = cog.sessions.get(guild.id)
    if state is None or state.mode != "vc":
        return None
    mixer = cog.hub.mixer_for(guild.id)
    if paused is None:
        result = mixer.toggle_music_pause()
        if result is None:
            return None
        new_paused = result
    else:
        if not mixer.set_music_paused(paused=paused):
            return None
        new_paused = paused
    cog.arbiter.apply(guild.id, SetOwnerPaused("karaoke", new_paused))
    if isinstance(state.controller_view, KaraokeControlView):
        state.controller_view.sync_items()
    state.teleprompter_wake.set()
    return (
        f"⏸️ Paused **{state.title}**."
        if new_paused
        else f"▶️ Resumed **{state.title}**."
    )


async def replay_current_live(
    cog: KaraokeHostProtocol, guild: discord.Guild
) -> str | None:
    """Restart the active VC karaoke track from 0:00 instantaneously."""
    async with cog._guild_lock(guild.id):
        state = cog.sessions.get(guild.id)
        if state is None or state.mode != "vc" or not state.active_wav:
            return None
        vc = guild_voice_client(guild)
        if vc is None or not vc.is_connected():
            return None
        mixer = cog.hub.mixer_for(guild.id)
        loop = asyncio.get_running_loop()
        done_event = asyncio.Event()
        state.done_event = done_event
        state.seek_base_sec = 0.0
        source = PCM48AudioSource(state.active_wav, start_frame=0)
        cog.hub.play_music(
            guild.id,
            vc,
            source,
            on_done=lambda: loop.call_soon_threadsafe(done_event.set),
        )
        mixer.set_music_paused(paused=False)
        cog.arbiter.apply(guild.id, SetOwnerPaused("karaoke", False))
        if isinstance(state.controller_view, KaraokeControlView):
            state.controller_view.sync_items()
        state.teleprompter_wake.set()
        return state.title


async def repost_live_controller(
    cog: KaraokeHostProtocol,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
) -> bool:
    state = cog.sessions.get(guild.id)
    if state is None or state.mode != "vc":
        return False
    old_msg = state.controller_msg
    old_view = state.controller_view
    if old_view is not None:
        old_view.stop()
    if old_msg is not None:
        with contextlib.suppress(discord.HTTPException):
            await old_msg.edit(view=None)
    mixer = cog.hub.mixer_for(guild.id)
    view = KaraokeControlView(cog, guild)
    msg = await ctx.reply(
        cog._render_teleprompter_text(state, mixer),
        view=view,
        allowed_mentions=ui.NONE,
    )
    state.controller_view = view
    state.controller_msg = msg
    state.teleprompter_wake.set()
    return True


def _apply_shifted_vc_source(
    cog: KaraokeHostProtocol,
    guild: discord.Guild,
    state: GuildKaraokeState,
    mixer: VoiceMixer,
    shifted_wav: bytes,
    *,
    start_frame: int,
    was_paused: bool,
) -> None:
    vc = guild_voice_client(guild)
    if vc is None or not vc.is_connected() or state.mode != "vc":
        return
    loop = asyncio.get_running_loop()
    done_event = asyncio.Event()
    state.done_event = done_event
    source = PCM48AudioSource(shifted_wav, start_frame=start_frame)
    cog.hub.play_music(
        guild.id,
        vc,
        source,
        on_done=lambda: loop.call_soon_threadsafe(done_event.set),
    )
    if was_paused:
        mixer.set_music_paused(paused=True)


async def adjust_pitch_live(
    cog: KaraokeHostProtocol,
    guild: discord.Guild,
    *,
    delta: int | None = None,
    target: int | None = None,
    actor: object = None,
    channel: object = None,
) -> str | None:
    """Transpose the active VC karaoke track without losing playback position."""
    async with cog._guild_lock(guild.id):
        state = cog.sessions.get(guild.id)
        if state is None:
            return "No active karaoke session."
        old_semi = state.pitch_semitones
        new_semi = clamp_semitones(
            target if target is not None else old_semi + (delta or 0)
        )
        if new_semi == old_semi:
            return None

        mixer = cog.hub.mixer_for(guild.id)
        was_paused = mixer.music_paused
        cur_elapsed = state.elapsed_seconds(mixer)
        start_frame = max(0, round(cur_elapsed / 0.02))
        shift_fn = cog.hooks.pitch_shift_wav_ffmpeg
        shifted_wav = await asyncio.to_thread(
            shift_fn, state.analysis.instrumental_wav, new_semi
        )
        if cog.sessions.get(guild.id) is not state:
            return None

        state.pitch_semitones = new_semi
        state.active_wav = shifted_wav
        state.seek_base_sec = start_frame * 0.02
        _apply_shifted_vc_source(
            cog,
            guild,
            state,
            mixer,
            shifted_wav,
            start_frame=start_frame,
            was_paused=was_paused,
        )
        if isinstance(state.controller_view, KaraokeControlView):
            state.controller_view.sync_items()
        state.teleprompter_wake.set()
        if state.controller_msg is not None:
            with contextlib.suppress(discord.HTTPException):
                await state.controller_msg.edit(
                    content=cog._render_teleprompter_text(state, mixer),
                    view=state.controller_view,
                    allowed_mentions=ui.NONE,
                )
        notice_channel = channel or getattr(state.controller_msg, "channel", None)
        await announce_pitch_change(
            notice_channel, actor=actor, old_semi=old_semi, new_semi=new_semi
        )
        return None


def _compute_rerender_targets(
    state: GuildKaraokeState,
    *,
    pitch_delta: int | None,
    pitch_target: int | None,
    offset_delta: float | None,
    offset_target: float | None,
) -> tuple[int, float]:
    new_semi = state.pitch_semitones
    if pitch_target is not None:
        new_semi = clamp_semitones(pitch_target)
    elif pitch_delta is not None:
        new_semi = clamp_semitones(new_semi + pitch_delta)

    new_off = state.lyric_offset_sec
    if offset_target is not None:
        new_off = round(max(-15.0, min(15.0, offset_target)), 2)
    elif offset_delta is not None:
        new_off = round(max(-15.0, min(15.0, new_off + offset_delta)), 2)
    return new_semi, new_off


async def rerender_text_session(
    cog: KaraokeHostProtocol,
    session_key: int,
    *,
    pitch_delta: int | None = None,
    pitch_target: int | None = None,
    offset_delta: float | None = None,
    offset_target: float | None = None,
    channel: object = None,
    actor: object = None,
) -> str | None:
    """Re-render a text-channel karaoke video after a pitch or sync change."""
    state = cog.sessions.get(session_key)
    if state is None:
        return "That karaoke session is no longer active."

    old_semi = state.pitch_semitones
    new_semi, new_off = _compute_rerender_targets(
        state,
        pitch_delta=pitch_delta,
        pitch_target=pitch_target,
        offset_delta=offset_delta,
        offset_target=offset_target,
    )
    if new_semi == old_semi and abs(new_off - state.lyric_offset_sec) < 0.005:
        return None

    if state.controller_msg is not None:
        with contextlib.suppress(discord.HTTPException):
            await state.controller_msg.edit(
                content=(
                    f"🎬 Updating **{state.title}** "
                    f"({format_pitch_shift(new_semi)} · "
                    f"Lyrics: {format_sync_offset(new_off)})…"
                ),
                view=state.controller_view,
                allowed_mentions=ui.NONE,
            )

    if new_semi != old_semi:
        shift_fn = cog.hooks.pitch_shift_wav_ffmpeg
        state.active_wav = await asyncio.to_thread(
            shift_fn, state.analysis.instrumental_wav, new_semi
        )
        state.pitch_semitones = new_semi
    state.lyric_offset_sec = new_off

    media_bytes, media_ext = await cog._render_text_media(state)
    if state.controller_msg is not None:
        with contextlib.suppress(discord.HTTPException):
            await state.controller_msg.edit(
                content=cog._render_text_mode_card(state, media_kind=media_ext),
                view=state.controller_view,
                allowed_mentions=ui.NONE,
            )
    if channel is not None and len(media_bytes) <= DISCORD_MAX_UPLOAD_BYTES:
        safe_name = (
            re.sub(r"[^a-zA-Z0-9_-]+", "_", state.title).strip("_")[:40] or "karaoke"
        )
        tag = f"_p{new_semi:+d}" if new_semi != 0 else ""
        await _send_to_channel(
            channel,
            file=discord.File(
                io.BytesIO(media_bytes),
                filename=f"{safe_name}{tag}_karaoke.{media_ext}",
            ),
        )
    if new_semi != old_semi:
        notice_channel = channel or getattr(state.controller_msg, "channel", None)
        await announce_pitch_change(
            notice_channel, actor=actor, old_semi=old_semi, new_semi=new_semi
        )
    return None


async def refresh_controller_interaction(
    cog: KaraokeHostProtocol,
    interaction: discord.Interaction,
    guild: discord.Guild,
) -> None:
    state = cog.sessions.get(guild.id)
    if state is None:
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.edit_message(
                content="🎤 No active karaoke session.", view=None
            )
        return
    mixer = cog.hub.mixer_for(guild.id)
    state.teleprompter_wake.set()
    cog._publish_discord_stage(state, mixer)
    text = cog._render_teleprompter_text(state, mixer)
    if not interaction.response.is_done():
        try:
            await interaction.response.edit_message(
                content=text, view=state.controller_view, allowed_mentions=ui.NONE
            )
            return
        except (discord.NotFound, discord.HTTPException):
            log.debug(
                "Karaoke interaction edit failed in guild %s; falling back", guild.id
            )
    if state.controller_msg is None:
        return
    try:
        await state.controller_msg.edit(
            content=text, view=state.controller_view, allowed_mentions=ui.NONE
        )
    except discord.NotFound:
        if state.controller_view is not None:
            state.controller_view.stop()
        state.controller_msg = None
        state.controller_view = None
    except discord.HTTPException:
        pass


def claim_vc_for_karaoke(
    cog: KaraokeHostProtocol, guild: discord.Guild, channel_id: int
) -> VoiceMixer:
    cog.arbiter.apply(guild.id, ClaimKaraoke(channel_id))
    music_stop: object = getattr(cog.tts, "music_stop", None)
    if callable(music_stop):
        with contextlib.suppress(Exception):
            music_stop(guild)
    gameshow_stop: object = getattr(cog.tts, "gameshow_stop", None)
    if callable(gameshow_stop):
        with contextlib.suppress(Exception):
            gameshow_stop(guild.id)
    mixer = cog.hub.mixer_for(guild.id)
    mixer.set_karaoke_mode(True, backing_gain=1.0)
    mixer.set_karaoke_muted(True)
    return mixer


def _start_promoted_playback(
    cog: KaraokeHostProtocol,
    guild: discord.Guild,
    vc: discord.VoiceClient,
    state: GuildKaraokeState,
    mixer: VoiceMixer,
    beam: KaraokeBeamServer | None,
) -> None:
    loop = asyncio.get_running_loop()

    def _on_clock(snap: MixerClockSnapshot) -> None:
        if beam is not None:
            beam.update_clock(guild.id, snap)
        if snap.paused != mixer.music_paused or not snap.has_music:
            loop.call_soon_threadsafe(state.teleprompter_wake.set)

    mixer.set_clock_callback(_on_clock)
    done_event = asyncio.Event()
    state.done_event = done_event
    state.guild = guild
    state.mode = "vc"
    state.seek_base_sec = 0.0
    source = PCM48AudioSource(state.active_wav)
    cog.hub.play_music(
        guild.id,
        vc,
        source,
        on_done=lambda: loop.call_soon_threadsafe(done_event.set),
    )


async def _attach_promoted_controller(
    cog: KaraokeHostProtocol,
    guild: discord.Guild,
    state: GuildKaraokeState,
    mixer: VoiceMixer,
    controller_msg: discord.Message | None,
) -> None:
    if state.teleprompter_task is not None and not state.teleprompter_task.done():
        state.teleprompter_task.cancel()
    if state.controller_view is not None:
        state.controller_view.stop()
    view = KaraokeControlView(cog, guild)
    state.controller_view = view
    if controller_msg is not None:
        state.controller_msg = controller_msg
        view.message = controller_msg
    state.teleprompter_task = asyncio.create_task(cog._teleprompter_loop(state, mixer))
    cog._publish_discord_stage(state, mixer)
    if controller_msg is not None:
        with contextlib.suppress(discord.HTTPException):
            await controller_msg.edit(
                content=cog._render_teleprompter_text(state, mixer),
                view=view,
                allowed_mentions=ui.NONE,
            )


async def promote_text_session_to_vc(
    cog: KaraokeHostProtocol,
    guild: discord.Guild,
    channel: VoiceChannelTarget,
    controller_msg: discord.Message | None,
) -> str | None:
    """Promote a ready text-channel karaoke session into live VC playback."""
    async with cog._guild_lock(guild.id):
        state = cog.sessions.get(guild.id)
        if state is None:
            return "That karaoke session is no longer active."
        if state.mode == "vc":
            return "Karaoke is already live in voice chat."
        vc = guild_voice_client(guild)
        if vc is None or not vc.is_connected():
            vc = await cog.tts._connect_channel(guild, channel)
            if vc is None:
                return "Could not join your voice channel."
        if cog.sessions.get(guild.id) is not state or state.mode == "vc":
            return None

        mixer = claim_vc_for_karaoke(cog, guild, channel.id)
        beam = await cog._ensure_optional_beam_server()
        if beam is not None:
            publish_beam_session(
                beam, session_key=guild.id, state=state, mode="vc", audio_ogg=None
            )
        _start_promoted_playback(cog, guild, vc, state, mixer, beam)
        await _attach_promoted_controller(cog, guild, state, mixer, controller_msg)
        return None


async def _notify_loading_next_song(
    entry: QueuedKaraokeTrack,
    prev_msg: discord.Message | None,
) -> discord.Message | None:
    pitch_hint = format_pitch_shift(entry.parsed.pitch_semitones)
    load_text = (
        f"🎤 Loading next karaoke song: **{entry.title}** "
        f"(requested by **{entry.requester}** · {pitch_hint})…"
    )
    if prev_msg is not None:
        with contextlib.suppress(discord.HTTPException):
            await prev_msg.edit(content=load_text, view=None, allowed_mentions=ui.NONE)
        return prev_msg
    if entry.channel is not None:
        with contextlib.suppress(discord.HTTPException):
            return await entry.channel.send(load_text, allowed_mentions=ui.NONE)
    return None


async def _finish_empty_queue(
    cog: KaraokeHostProtocol,
    guild_id: int,
    prev_msg: discord.Message | None,
    expected_gen: int,
) -> None:
    if cog._queue_gen.get(guild_id, 0) != expected_gen or guild_id in cog.sessions:
        return
    if prev_msg is not None:
        with contextlib.suppress(discord.HTTPException):
            await prev_msg.edit(
                content="🎤 Karaoke queue finished.",
                view=None,
                allowed_mentions=ui.NONE,
            )
    cog.stop_guild(guild_id)


async def advance_queue_loop(
    cog: KaraokeHostProtocol,
    guild: discord.Guild,
    *,
    prev_msg: discord.Message | None,
    expected_gen: int,
) -> None:
    guild_id = guild.id
    try:
        while cog._queue_gen.get(guild_id, 0) == expected_gen:
            q = cog.queues.get(guild_id)
            if not q:
                break
            vc = guild_voice_client(guild)
            if vc is None or not vc.is_connected():
                cog.stop_guild(guild_id)
                return
            entry = q.popleft()
            if not q:
                cog.queues.pop(guild_id, None)
            prefetched_track = await default_governor().consume(
                cog._queue_prefetch_key(guild_id, entry),
                scope=cog._queue_prefetch_scope(guild_id),
                expected_epoch=expected_gen,
            )
            active_track = (
                prefetched_track if isinstance(prefetched_track, Track) else entry.track
            )
            cog._schedule_queue_prefetch(guild_id)
            status_msg = await _notify_loading_next_song(entry, prev_msg)
            prev_msg = None
            started = await cog._prepare_and_start_vc_session(
                guild,
                vc,
                title=entry.title,
                requester=entry.requester,
                parsed=entry.parsed,
                track=active_track,
                lyrics_raw=entry.lyrics_raw,
                chosen_lrc=entry.chosen_lrc,
                status_msg=status_msg,
                fallback_channel=entry.channel,
                expected_gen=expected_gen,
            )
            if started:
                return
        await _finish_empty_queue(cog, guild_id, prev_msg, expected_gen)
    finally:
        if cog._advance_tasks.get(guild_id) is asyncio.current_task():
            cog._advance_tasks.pop(guild_id, None)


async def _edit_teleprompter_once(
    cog: KaraokeHostProtocol,
    state: GuildKaraokeState,
    mixer: VoiceMixer,
    *,
    last_edit_mono: float,
    last_rendered: str,
) -> tuple[float, str, bool]:
    text = cog._render_teleprompter_text(state, mixer)
    msg = state.controller_msg
    if msg is None or text == last_rendered:
        return last_edit_mono, last_rendered, True
    since = time.monotonic() - last_edit_mono
    if since < TELEPROMPTER_MIN_EDIT_INTERVAL:
        await asyncio.sleep(TELEPROMPTER_MIN_EDIT_INTERVAL - since)
        if state.done_event.is_set() or not mixer.has_music:
            return last_edit_mono, last_rendered, False
        text = cog._render_teleprompter_text(state, mixer)
    try:
        await msg.edit(
            content=text, view=state.controller_view, allowed_mentions=ui.NONE
        )
    except discord.NotFound:
        if state.controller_view is not None:
            state.controller_view.stop()
        state.controller_msg = None
        state.controller_view = None
    except discord.HTTPException:
        pass
    return time.monotonic(), text, True


async def _finalize_teleprompter(
    cog: KaraokeHostProtocol, state: GuildKaraokeState
) -> None:
    if cog.sessions.get(state.guild_id) is not state:
        return
    has_next = (
        not state.stop_requested
        and state.mode == "vc"
        and state.guild is not None
        and bool(cog.queues.get(state.guild_id))
    )
    vc_now = (
        guild_voice_client(state.guild)
        if has_next and state.guild is not None
        else None
    )
    if (
        has_next
        and state.guild is not None
        and vc_now is not None
        and vc_now.is_connected()
    ):
        cog._schedule_queue_advance(state.guild, state)
        return
    msg = state.controller_msg
    if msg is not None:
        done_text = (
            f"⏭️ Skipped karaoke: **{state.title}**."
            if state.skip_requested
            else f"🎤 Karaoke finished: **{state.title}**."
        )
        with contextlib.suppress(discord.HTTPException):
            await msg.edit(content=done_text, view=None, allowed_mentions=ui.NONE)
    cog.stop_guild(state.guild_id)


async def teleprompter_loop(
    cog: KaraokeHostProtocol,
    state: GuildKaraokeState,
    mixer: VoiceMixer,
) -> None:
    """Event-driven in-Discord teleprompter synced to VoiceMixer's frame clock."""
    last_edit_mono = 0.0
    last_rendered = ""
    try:
        while not state.done_event.is_set() and mixer.has_music:
            state.teleprompter_wake.clear()
            cog._publish_discord_stage(state, mixer)
            last_edit_mono, last_rendered, keep_going = await _edit_teleprompter_once(
                cog,
                state,
                mixer,
                last_edit_mono=last_edit_mono,
                last_rendered=last_rendered,
            )
            if not keep_going:
                break
            wait_sec = (
                TELEPROMPTER_IDLE_TICK_SEC
                if mixer.music_paused
                else next_teleprompter_delay(
                    state.effective_lines(), state.elapsed_seconds(mixer)
                )
            )
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(
                    state.teleprompter_wake.wait(),
                    timeout=max(0.08, wait_sec),
                )
    finally:
        await _finalize_teleprompter(cog, state)
