from __future__ import annotations

import asyncio
import contextlib
import logging
import shutil
import tempfile
import time
import uuid
from collections import deque
from pathlib import Path

import discord

from friendbot import ui
from friendbot.karaoke_dsp import KaraokeTrackAnalysis, format_pitch_shift
from friendbot.karaoke_models import (
    MAX_KARAOKE_QUEUE,
    GuildKaraokeState,
    KaraokeArgs,
    LrcCandidate,
    PCM48AudioSource,
    QueuedKaraokeTrack,
)
from friendbot.karaoke_protocols_ui import KaraokeHostProtocol
from friendbot.karaoke_runner import build_karaoke_document, publish_beam_session
from friendbot.karaoke_session_ui import claim_vc_for_karaoke
from friendbot.karaoke_views import KaraokeControlView
from friendbot.music_models import STREAM_URL_TTL, MusicError, Track
from friendbot.tts_presets import guild_voice_client
from friendbot.voice_mixer import MixerClockSnapshot

log = logging.getLogger(__name__)


def voice_conflict_message(
    cog: KaraokeHostProtocol, guild: discord.Guild, user_channel: object
) -> str | None:
    vc = guild_voice_client(guild)
    if vc is None or not vc.is_connected() or user_channel is None:
        return None
    cur_ch = getattr(vc, "channel", None)
    if cur_ch is None or cur_ch == user_channel:
        return None
    if cog.arbiter.owner_of(guild.id) is None:
        return None
    members = getattr(cur_ch, "members", None) or ()
    if not any(not getattr(m, "bot", False) for m in members):
        return None
    label = getattr(cur_ch, "mention", None) or f"#{getattr(cur_ch, 'name', 'VC')}"
    return f"I'm currently active in {label} — join there or stop playback first!"


def remove_queued_track(
    cog: KaraokeHostProtocol, guild_id: int, index: int
) -> QueuedKaraokeTrack | None:
    q = cog.queues.get(guild_id)
    if not q or index < 0 or index >= len(q):
        return None
    items = list(q)
    removed = items.pop(index)
    if items:
        cog.queues[guild_id] = deque(items)
    else:
        cog.queues.pop(guild_id, None)
    cog._cancel_queue_prefetch(guild_id)
    cog._schedule_queue_prefetch(guild_id)
    state = cog.sessions.get(guild_id)
    if state is not None:
        if isinstance(state.controller_view, KaraokeControlView):
            state.controller_view.sync_items()
        state.teleprompter_wake.set()
    return removed


def clear_queue(cog: KaraokeHostProtocol, guild_id: int) -> int:
    q = cog.queues.pop(guild_id, None)
    count = len(q) if q else 0
    cog._cancel_queue_prefetch(guild_id)
    state = cog.sessions.get(guild_id)
    if state is not None:
        if isinstance(state.controller_view, KaraokeControlView):
            state.controller_view.sync_items()
        state.teleprompter_wake.set()
    return count


def skip_track(
    cog: KaraokeHostProtocol, guild_id: int, clear_all: bool = False
) -> bool:
    cleared = clear_queue(cog, guild_id) if clear_all else 0
    state = cog.sessions.get(guild_id)
    if state is not None and state.mode == "vc":
        state.skip_requested = True
        cog.hub.mixer_for(guild_id).stop_music()
        state.done_event.set()
        state.teleprompter_wake.set()
        return True
    adv = cog._advance_tasks.pop(guild_id, None)
    if adv is not None and not adv.done():
        adv.cancel()
        return True
    return cleared > 0


async def edit_status(msg: discord.Message | None, content: str) -> None:
    if msg is None:
        return
    with contextlib.suppress(discord.HTTPException):
        await msg.edit(content=content, view=None, allowed_mentions=ui.NONE)


def _is_stale_gen(
    cog: KaraokeHostProtocol, guild_id: int, expected_gen: int | None
) -> bool:
    return expected_gen is not None and cog._queue_gen.get(guild_id, 0) != expected_gen


async def _refresh_track_if_stale(
    cog: KaraokeHostProtocol,
    track: Track,
    *,
    title: str,
    status_msg: discord.Message | None,
) -> Track | None:
    if not track.webpage_url:
        return track
    is_fresh = (
        bool(track.stream_url) and time.monotonic() - track.fetched_at <= STREAM_URL_TTL
    )
    if is_fresh:
        return track
    try:
        return await cog.hooks.refresh_track(track)
    except MusicError as exc:
        await edit_status(status_msg, f"⚠️ Could not refresh **{title}**: {exc}")
        return None


async def _prepare_track_assets(
    cog: KaraokeHostProtocol,
    guild_id: int,
    *,
    title: str,
    parsed: KaraokeArgs,
    track: Track,
    lyrics_raw: str,
    status_msg: discord.Message | None,
    expected_gen: int | None,
) -> tuple[Path, KaraokeTrackAnalysis, bytes] | None:
    temp_dir = Path(tempfile.mkdtemp(prefix="capyslop-karaoke-"))
    audio_path = temp_dir / "source.wav"
    hooks = cog.hooks
    try:
        await edit_status(status_msg, f"⬇️ Downloading audio for **{title}**…")
        await hooks.download_stream_to_wav(track, audio_path)
        if _is_stale_gen(cog, guild_id, expected_gen):
            shutil.rmtree(temp_dir, ignore_errors=True)
            return None
        await edit_status(
            status_msg, f"🎚️ Separating vocals & syncing lyrics for **{title}**…"
        )
        analysis = await hooks.analyze_track(audio_path, lyrics_raw)
        if _is_stale_gen(cog, guild_id, expected_gen):
            shutil.rmtree(temp_dir, ignore_errors=True)
            return None
        if parsed.pitch_semitones != 0:
            await edit_status(
                status_msg,
                f"🎹 Transposing **{title}** "
                f"({format_pitch_shift(parsed.pitch_semitones)})…",
            )
            active_wav = await asyncio.to_thread(
                hooks.pitch_shift_wav_ffmpeg,
                analysis.instrumental_wav,
                parsed.pitch_semitones,
            )
        else:
            active_wav = analysis.instrumental_wav
        return temp_dir, analysis, active_wav
    except asyncio.CancelledError:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    except Exception as exc:
        log.warning("Karaoke preparation failed for %r", title, exc_info=True)
        await edit_status(
            status_msg, f"⚠️ Karaoke preparation failed for **{title}**: `{exc}`"
        )
        shutil.rmtree(temp_dir, ignore_errors=True)
        return None


async def enqueue_vc_entry(
    cog: KaraokeHostProtocol,
    guild_id: int,
    entry: QueuedKaraokeTrack,
    status_msg: discord.Message | None,
) -> bool:
    q = cog._queue(guild_id)
    if len(q) >= MAX_KARAOKE_QUEUE:
        await edit_status(
            status_msg, f"🎤 Karaoke queue is full (max {MAX_KARAOKE_QUEUE} songs)."
        )
        return False
    q.append(entry)
    cur = cog.sessions.get(guild_id)
    if cur is not None:
        if isinstance(cur.controller_view, KaraokeControlView):
            cur.controller_view.sync_items()
        cur.teleprompter_wake.set()
    await edit_status(
        status_msg,
        f"🎤 Queued **#{len(q)}** for Karaoke: **{entry.title}** "
        f"({format_pitch_shift(entry.parsed.pitch_semitones)} · "
        f"requested by **{entry.requester}**).",
    )
    return True


async def _activate_vc_session(
    cog: KaraokeHostProtocol,
    guild: discord.Guild,
    vc: discord.VoiceClient,
    *,
    state: GuildKaraokeState,
    status_msg: discord.Message | None,
    fallback_channel: discord.abc.Messageable | None,
) -> None:
    guild_id = guild.id
    cog.stop_guild(guild_id, clear_queue=False)
    vch_id = int(getattr(getattr(vc, "channel", None), "id", 0) or 0)
    mixer = claim_vc_for_karaoke(cog, guild, vch_id)
    beam = await cog._ensure_optional_beam_server()
    if beam is not None:
        publish_beam_session(beam, session_key=guild_id, state=state, mode="vc")

    loop = asyncio.get_running_loop()

    def _on_clock(snap: MixerClockSnapshot) -> None:
        if beam is not None:
            beam.update_clock(guild_id, snap)
        if not snap.has_music:
            loop.call_soon_threadsafe(state.teleprompter_wake.set)

    mixer.set_clock_callback(_on_clock)
    done_event = state.done_event
    source = PCM48AudioSource(state.active_wav)
    cog.hub.play_music(
        guild_id,
        vc,
        source,
        on_done=lambda: loop.call_soon_threadsafe(done_event.set),
    )

    cog.sessions[guild_id] = state
    view = KaraokeControlView(cog, guild)
    state.controller_view = view
    if status_msg is None and fallback_channel is not None:
        with contextlib.suppress(discord.HTTPException):
            status_msg = await fallback_channel.send(
                cog._render_teleprompter_text(state, mixer),
                view=view,
                allowed_mentions=ui.NONE,
            )
    state.controller_msg = status_msg
    view.message = status_msg
    cog._publish_discord_stage(state, mixer)
    if status_msg is not None:
        with contextlib.suppress(discord.HTTPException):
            await status_msg.edit(
                content=cog._render_teleprompter_text(state, mixer),
                view=view,
                allowed_mentions=ui.NONE,
            )
    state.teleprompter_task = asyncio.create_task(cog._teleprompter_loop(state, mixer))


async def _commit_prepared_vc_session(
    cog: KaraokeHostProtocol,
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
    expected_gen: int | None,
    temp_dir: Path,
    analysis: KaraokeTrackAnalysis,
    active_wav: bytes,
) -> bool:
    guild_id = guild.id
    track_id = uuid.uuid4().hex[:12]
    artist_name = chosen_lrc.artist_name if chosen_lrc is not None else ""
    doc = build_karaoke_document(
        cog.search_index,
        track_id=track_id,
        title=title,
        artist_name=artist_name,
        analysis=analysis,
    )
    async with cog._guild_lock(guild_id):
        if _is_stale_gen(cog, guild_id, expected_gen) or not vc.is_connected():
            shutil.rmtree(temp_dir, ignore_errors=True)
            return False
        if expected_gen is None and cog._is_vc_karaoke_busy(guild_id):
            shutil.rmtree(temp_dir, ignore_errors=True)
            entry = QueuedKaraokeTrack(
                title=title,
                requester=requester,
                parsed=parsed,
                track=track,
                lyrics_raw=lyrics_raw,
                chosen_lrc=chosen_lrc,
                channel=fallback_channel,
            )
            return await enqueue_vc_entry(cog, guild_id, entry, status_msg)
        state = GuildKaraokeState(
            guild_id=guild_id,
            track_id=track_id,
            title=title,
            analysis=analysis,
            done_event=asyncio.Event(),
            pitch_semitones=parsed.pitch_semitones,
            lyric_offset_sec=parsed.lyric_offset_sec,
            active_wav=active_wav,
            mode="vc",
            temp_dir=temp_dir,
            doc=doc,
            guild=guild,
            requester=requester,
        )
        await _activate_vc_session(
            cog,
            guild,
            vc,
            state=state,
            status_msg=status_msg,
            fallback_channel=fallback_channel,
        )
        return True


async def prepare_and_start_vc_session(
    cog: KaraokeHostProtocol,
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
    guild_id = guild.id
    if _is_stale_gen(cog, guild_id, expected_gen):
        return False
    refreshed = await _refresh_track_if_stale(
        cog, track, title=title, status_msg=status_msg
    )
    if refreshed is None or _is_stale_gen(cog, guild_id, expected_gen):
        return False
    assets = await _prepare_track_assets(
        cog,
        guild_id,
        title=title,
        parsed=parsed,
        track=refreshed,
        lyrics_raw=lyrics_raw,
        status_msg=status_msg,
        expected_gen=expected_gen,
    )
    if assets is None:
        return False
    temp_dir, analysis, active_wav = assets
    if _is_stale_gen(cog, guild_id, expected_gen) or not vc.is_connected():
        shutil.rmtree(temp_dir, ignore_errors=True)
        if not vc.is_connected():
            await edit_status(
                status_msg, "⚠️ Disconnected from voice while loading karaoke."
            )
        return False
    return await _commit_prepared_vc_session(
        cog,
        guild,
        vc,
        title=title,
        requester=requester,
        parsed=parsed,
        track=refreshed,
        lyrics_raw=lyrics_raw,
        chosen_lrc=chosen_lrc,
        status_msg=status_msg,
        fallback_channel=fallback_channel,
        expected_gen=expected_gen,
        temp_dir=temp_dir,
        analysis=analysis,
        active_wav=active_wav,
    )


async def _ensure_interaction_vc(
    cog: KaraokeHostProtocol,
    interaction: discord.Interaction,
    guild: discord.Guild,
) -> tuple[discord.VoiceClient | None, str | None]:
    vc = guild_voice_client(guild)
    if vc is not None and vc.is_connected():
        return vc, None
    vstate = getattr(interaction.user, "voice", None)
    ch = getattr(vstate, "channel", None)
    if not isinstance(ch, (discord.VoiceChannel, discord.StageChannel)):
        return None, "Join a voice channel first!"
    vc = await cog.tts._connect_channel(guild, ch)
    if vc is None:
        return None, "Could not join your voice channel."
    return vc, None


async def _resolve_interaction_track(
    cog: KaraokeHostProtocol, query: str, requester: str
) -> tuple[Track | None, str, str, LrcCandidate | None, str | None]:
    hooks = cog.hooks
    chosen_lrc: LrcCandidate | None = None
    if "://" not in query:
        lrc_candidates = await hooks.search_lrclib_candidates(
            query, limit=6, search_index=cog.search_index
        )
        if lrc_candidates:
            chosen_lrc = lrc_candidates[0]
    if chosen_lrc is not None:
        try:
            track = await hooks.extract_best_matched_track(chosen_lrc, requester)
        except MusicError as exc:
            return None, "", "", None, f"⚠️ {exc}"
        return track, chosen_lrc.display_title, chosen_lrc.lyrics_text, chosen_lrc, None
    try:
        track = await hooks.extract_track(query, requester)
    except MusicError as exc:
        return None, "", "", None, f"⚠️ {exc}"
    fetched = await hooks.fetch_lyrics_lrclib(track.title, track.duration)
    if not fetched:
        return (
            None,
            track.title,
            "",
            None,
            f"⚠️ Could not find lyrics for **{track.title}**. "
            "Try including the artist name!",
        )
    return track, track.title, fetched, None, None


async def enqueue_from_interaction(
    cog: KaraokeHostProtocol,
    interaction: discord.Interaction,
    guild: discord.Guild,
    query: str,
    *,
    pitch_semitones: int = 0,
) -> str:
    vc, vc_err = await _ensure_interaction_vc(cog, interaction, guild)
    if vc_err is not None or vc is None:
        return vc_err or "Could not join your voice channel."
    if len(cog._queue(guild.id)) >= MAX_KARAOKE_QUEUE:
        return f"🎤 Karaoke queue is full (max {MAX_KARAOKE_QUEUE} songs)."

    parsed = KaraokeArgs(query=query, pitch_semitones=pitch_semitones)
    requester = interaction.user.display_name
    (
        track,
        display_title,
        lyrics_raw,
        chosen_lrc,
        err,
    ) = await _resolve_interaction_track(cog, query, requester)
    if err is not None or track is None:
        return err or "⚠️ Could not load that karaoke track."

    msg_ch = (
        interaction.channel
        if isinstance(interaction.channel, discord.abc.Messageable)
        else None
    )
    if cog._is_vc_karaoke_busy(guild.id):
        async with cog._guild_lock(guild.id):
            if cog._is_vc_karaoke_busy(guild.id):
                q_now = cog._queue(guild.id)
                if len(q_now) >= MAX_KARAOKE_QUEUE:
                    return f"🎤 Karaoke queue is full (max {MAX_KARAOKE_QUEUE} songs)."
                q_now.append(
                    QueuedKaraokeTrack(
                        title=display_title,
                        requester=requester,
                        parsed=parsed,
                        track=track,
                        lyrics_raw=lyrics_raw,
                        chosen_lrc=chosen_lrc,
                        channel=msg_ch,
                    )
                )
                cur = cog.sessions.get(guild.id)
                if cur is not None:
                    if isinstance(cur.controller_view, KaraokeControlView):
                        cur.controller_view.sync_items()
                    cur.teleprompter_wake.set()
                return (
                    f"🎤 Queued **#{len(q_now)}** for Karaoke: **{display_title}** "
                    f"({format_pitch_shift(pitch_semitones)})!"
                )

    started = await cog._prepare_and_start_vc_session(
        guild,
        vc,
        title=display_title,
        requester=requester,
        parsed=parsed,
        track=track,
        lyrics_raw=lyrics_raw,
        chosen_lrc=chosen_lrc,
        status_msg=None,
        fallback_channel=msg_ch,
    )
    return (
        f"🎤 Started karaoke: **{display_title}**!"
        if started
        else f"⚠️ Could not start karaoke for **{display_title}**."
    )
