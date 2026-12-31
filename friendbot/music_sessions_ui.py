from __future__ import annotations

import contextlib
import json
import logging
import time
from typing import cast

import discord
from discord.ext import commands

from friendbot.music_models import SESSION_RESTORE_MAX_AGE_SECONDS, Track
from friendbot.music_playback_ui import MusicPlaybackHost
from friendbot.storage import SavedMusicSession, Store
from friendbot.tts_presets import guild_voice_client

log = logging.getLogger(__name__)


def save_music_sessions(
    host: MusicPlaybackHost, bot: commands.Bot, store: Store
) -> int:
    """Persist active VC/music/Auto-TTS sessions so restarts resume cleanly."""
    store.clear_music_sessions()
    saved = 0
    now = time.time()
    for guild in bot.guilds:
        vc = guild_voice_client(guild)
        if vc is None or not vc.is_connected():
            continue
        voice_ch = getattr(vc, "channel", None)
        voice_ch_id = getattr(voice_ch, "id", 0)
        if not voice_ch_id:
            continue
        state = host.guilds.get(guild.id)
        mixer = host.hub.mixer_for(guild.id)
        current = state.current if state is not None else None
        queue_items = list(state.queue) if state is not None else []
        autotts_entries = [
            {"user_id": uid, "use_super": bool(use_sup)}
            for (gid, uid), use_sup in host.tts.autotts_users.items()
            if gid == guild.id
        ]
        if current is None and not queue_items and not autotts_entries:
            continue
        elapsed = (
            (state.current_seek_offset + mixer.music_elapsed_seconds)
            if state is not None and current is not None
            else 0.0
        )
        text_ch = state.channel if state is not None else None
        text_ch_id = int(getattr(text_ch, "id", 0) or voice_ch_id)
        store.save_music_session(
            SavedMusicSession(
                guild_id=guild.id,
                voice_channel_id=int(voice_ch_id),
                text_channel_id=text_ch_id,
                current_json=(
                    json.dumps(current.to_dict()) if current is not None else ""
                ),
                queue_json=json.dumps([t.to_dict() for t in queue_items]),
                elapsed_s=round(elapsed, 2),
                paused=mixer.music_paused
                or (state.resume_paused if state is not None else False),
                autotts_json=json.dumps(autotts_entries),
                saved_at=now,
            )
        )
        saved += 1
        log.info(
            "Checkpointed VC session guild=%s vc=%s track=%r elapsed=%.1fs queued=%d",
            guild.id,
            voice_ch_id,
            current.title if current else "-",
            elapsed,
            len(queue_items),
        )
    return saved


def _decode_restored_tracks(sess: SavedMusicSession) -> list[Track]:
    tracks: list[Track] = []
    if sess.current_json:
        with contextlib.suppress(ValueError, TypeError):
            raw_cur: object = json.loads(sess.current_json)
            if isinstance(raw_cur, dict):
                cur_dict = cast(dict[str, object], raw_cur)
                cur_dict["start_at"] = max(0.0, sess.elapsed_s - 1.5)
                cur_track = Track.from_dict(cur_dict)
                if cur_track is not None:
                    tracks.append(cur_track)
    with contextlib.suppress(ValueError, TypeError):
        raw_list: object = json.loads(sess.queue_json or "[]")
        if isinstance(raw_list, list):
            for raw_q in cast(list[object], raw_list):
                if isinstance(raw_q, dict):
                    q_track = Track.from_dict(cast(dict[str, object], raw_q))
                    if q_track is not None:
                        tracks.append(q_track)
    return tracks


def _restore_autotts_users(
    host: MusicPlaybackHost,
    guild: discord.Guild,
    humans: list[discord.Member],
    autotts_json: str,
) -> None:
    human_ids = {m.id for m in humans}
    with contextlib.suppress(ValueError, TypeError):
        raw_auto: object = json.loads(autotts_json or "[]")
        if not isinstance(raw_auto, list):
            return
        for entry in cast(list[object], raw_auto):
            if not isinstance(entry, dict):
                continue
            entry_map = cast(dict[str, object], entry)
            uid_raw = entry_map.get("user_id")
            uid = int(uid_raw) if isinstance(uid_raw, (int, str)) else 0
            if uid in human_ids:
                host.tts.autotts_users[(guild.id, uid)] = bool(
                    entry_map.get("use_super")
                )


async def _restore_single_session(
    host: MusicPlaybackHost,
    bot: commands.Bot,
    sess: SavedMusicSession,
    now: float,
) -> bool:
    if now - sess.saved_at > SESSION_RESTORE_MAX_AGE_SECONDS:
        return False
    guild = bot.get_guild(sess.guild_id)
    if guild is None:
        return False
    vch = guild.get_channel(sess.voice_channel_id)
    if not isinstance(vch, (discord.VoiceChannel, discord.StageChannel)):
        return False
    humans = [m for m in vch.members if not m.bot]
    if not humans or await host.tts._connect_channel(guild, vch) is None:
        return False
    _restore_autotts_users(host, guild, humans, sess.autotts_json)
    state = host._state(guild.id)
    tch = guild.get_channel(sess.text_channel_id)
    if isinstance(tch, discord.abc.Messageable) and host.can_post_in(tch):
        state.channel = tch
    tracks = _decode_restored_tracks(sess)
    if tracks:
        state.queue.extend(tracks)
        state.resume_paused = bool(sess.paused)
        state.last_notice = (
            "⏸️ Restored paused playback after restart."
            if sess.paused
            else "🔄 Resumed playback cleanly after restart."
        )
        host._ensure_worker(guild)
    log.info(
        "Restored VC session guild=%s vc=%s tracks=%d",
        guild.id,
        sess.voice_channel_id,
        len(tracks),
    )
    return True


async def restore_music_sessions(
    host: MusicPlaybackHost, bot: commands.Bot, store: Store
) -> int:
    """Rejoin VC and seamlessly resume music/Auto-TTS after a bot restart."""
    sessions = store.load_music_sessions()
    if not sessions:
        return 0
    store.clear_music_sessions()
    now = time.time()
    restored = 0
    for sess in sessions:
        if await _restore_single_session(host, bot, sess, now):
            restored += 1
    return restored
