from __future__ import annotations

import asyncio
import io
import logging
import re
import shutil
import tempfile
import uuid
from pathlib import Path

import discord
from discord.ext import commands

from friendbot import ui
from friendbot.karaoke_commands_ui import dispatch_subcommand
from friendbot.karaoke_dsp import KaraokeTrackAnalysis, format_pitch_shift
from friendbot.karaoke_models import (
    DISCORD_MAX_UPLOAD_BYTES,
    GuildKaraokeState,
    KaraokeArgs,
    LrcCandidate,
    QueuedKaraokeTrack,
    parse_karaoke_args,
)
from friendbot.karaoke_protocols_ui import KaraokeHostProtocol
from friendbot.karaoke_runner import (
    build_karaoke_document,
    encode_pcm48_to_ogg,
    publish_beam_session,
    should_offer_version_picker,
    wav_to_pcm48_stereo,
)
from friendbot.karaoke_vc_ui import edit_status, enqueue_vc_entry
from friendbot.karaoke_views import KaraokeTextView, KaraokeVersionPickerView
from friendbot.music_models import MusicError, Track
from friendbot.tts_presets import guild_voice_client, target_channel

log = logging.getLogger(__name__)

type BotContext = commands.Context[commands.Bot]


async def _handle_empty_query(
    cog: KaraokeHostProtocol, ctx: BotContext, session_key: int
) -> None:
    if ctx.guild is not None and await cog.repost_live_controller(ctx, ctx.guild):
        return
    if session_key in cog.sessions or cog.queues.get(session_key):
        await ctx.reply(cog.render_queue_text(session_key), allowed_mentions=ui.NONE)
        return
    await ctx.reply(
        "## 🎤 Synced Karaoke\n"
        "- **Start or queue a song:** `?karaoke <song or URL>` "
        "*(optional: `--pitch -2`, `--offset +0.5`, `--text`)*\n"
        "- **Queue controls:** `?karaoke queue`, `?karaoke skip`, "
        "`?karaoke replay`, `?karaoke remove <#>`, `?karaoke clear`, "
        "`?karaoke stop`",
        allowed_mentions=ui.NONE,
    )


async def _resolve_vc_for_launch(
    cog: KaraokeHostProtocol, ctx: BotContext, parsed: KaraokeArgs
) -> tuple[discord.VoiceClient | None, bool]:
    guild = ctx.guild
    if guild is None or parsed.text_only:
        return None, True
    target_vc_ch = target_channel(ctx)
    conflict = cog._voice_conflict_message(guild, target_vc_ch)
    if conflict is not None:
        await ctx.reply(conflict, allowed_mentions=ui.NONE)
        return None, False
    vc = guild_voice_client(guild)
    if vc is None or not vc.is_connected():
        if target_vc_ch is not None:
            vc = await cog.tts._connect_channel(guild, target_vc_ch)
    elif (
        target_vc_ch is not None
        and getattr(vc, "channel", None) != target_vc_ch
        and cog.arbiter.owner_of(guild.id) is None
    ):
        vc = await cog.tts._connect_channel(guild, target_vc_ch)
    return vc, True


async def _read_attached_lyrics(ctx: BotContext, parsed: KaraokeArgs) -> str:
    if parsed.inline_lyrics or not ctx.message.attachments:
        return parsed.inline_lyrics
    for att in ctx.message.attachments:
        if att.filename.lower().endswith((".lrc", ".txt")) and att.size <= 256_000:
            data = await att.read()
            return data.decode("utf-8", errors="replace").strip()
    return ""


async def _run_version_picker(
    cog: KaraokeHostProtocol,
    ctx: BotContext,
    session_key: int,
    query: str,
    lrc_candidates: list[LrcCandidate],
    status_msg: discord.Message,
) -> tuple[LrcCandidate | None, Track | None, bool]:
    top_cand = lrc_candidates[0]
    picker_scope = f"karaoke:picker:{session_key}"
    prefetch_key = f"yt:{session_key}:{top_cand.display_title}"
    extract_best = cog.hooks.extract_best_matched_track
    requester = ctx.author.display_name
    cog.search_coordinator.prefetcher.prefetch(
        prefetch_key,
        lambda c=top_cand: extract_best(c, requester),
        scope=picker_scope,
    )
    picker = KaraokeVersionPickerView(lrc_candidates, requester_id=ctx.author.id)
    picker.message = status_msg
    await status_msg.edit(
        content=(
            f"🎤 Multiple versions of **{query}** found — "
            "pick the exact artist/version so the audio & lyrics match:"
        ),
        view=picker,
        allowed_mentions=ui.NONE,
    )
    await picker.done_event.wait()
    if picker.cancelled:
        cog.search_coordinator.prefetcher.cancel_scope(picker_scope)
        return None, None, True
    chosen = picker.selected or top_cand
    prefetched: Track | None = None
    if chosen is top_cand:
        got = await cog.search_coordinator.prefetcher.consume(
            prefetch_key, scope=picker_scope
        )
        if isinstance(got, Track):
            prefetched = got
    else:
        cog.search_coordinator.prefetcher.cancel_scope(picker_scope)
    return chosen, prefetched, False


async def _pick_lrc_candidate(
    cog: KaraokeHostProtocol,
    ctx: BotContext,
    session_key: int,
    parsed: KaraokeArgs,
    lyrics_raw: str,
    status_msg: discord.Message,
) -> tuple[LrcCandidate | None, Track | None, bool]:
    if "://" in parsed.query or lyrics_raw:
        return None, None, False
    lrc_candidates = await cog.hooks.search_lrclib_candidates(
        parsed.query, limit=8, search_index=cog.search_index
    )
    if should_offer_version_picker(parsed.query, lrc_candidates):
        return await _run_version_picker(
            cog, ctx, session_key, parsed.query, lrc_candidates, status_msg
        )
    if lrc_candidates:
        return lrc_candidates[0], None, False
    return None, None, False


async def _resolve_launch_track(
    cog: KaraokeHostProtocol,
    ctx: BotContext,
    session_key: int,
    parsed: KaraokeArgs,
    lyrics_raw: str,
    status_msg: discord.Message,
    *,
    mode_hint: str,
    pitch_hint: str,
) -> tuple[Track, str, str, LrcCandidate | None] | None:
    chosen_lrc, prefetched_track, cancelled = await _pick_lrc_candidate(
        cog, ctx, session_key, parsed, lyrics_raw, status_msg
    )
    if cancelled:
        return None
    hooks = cog.hooks
    requester = ctx.author.display_name
    if chosen_lrc is not None:
        lyrics_raw = chosen_lrc.lyrics_text
        await edit_status(
            status_msg,
            f"🎤 Loading **{chosen_lrc.display_title}** ({mode_hint} · {pitch_hint})…",
        )
        try:
            track = prefetched_track or await hooks.extract_best_matched_track(
                chosen_lrc, requester
            )
        except MusicError as exc:
            await edit_status(status_msg, f"⚠️ {exc}")
            return None
        display_title = chosen_lrc.display_title
    else:
        try:
            track = await hooks.extract_track(parsed.query, requester)
        except MusicError as exc:
            await edit_status(status_msg, f"⚠️ {exc}")
            return None
        display_title = track.title
        if not lyrics_raw:
            fetched = await hooks.fetch_lyrics_lrclib(track.title, track.duration)
            if fetched:
                lyrics_raw = fetched

    if not lyrics_raw:
        await edit_status(
            status_msg,
            f"⚠️ Could not find lyrics for **{display_title}**. "
            "Retry with an artist name, `--lyrics <lines>`, or attach a "
            "`.lrc`/`.txt` file.",
        )
        return None
    return track, display_title, lyrics_raw, chosen_lrc


async def _launch_vc_or_queue(
    cog: KaraokeHostProtocol,
    ctx: BotContext,
    guild: discord.Guild,
    vc: discord.VoiceClient,
    *,
    display_title: str,
    parsed: KaraokeArgs,
    track: Track,
    lyrics_raw: str,
    chosen_lrc: LrcCandidate | None,
    status_msg: discord.Message,
) -> None:
    if cog._is_vc_karaoke_busy(guild.id):
        async with cog._guild_lock(guild.id):
            if cog._is_vc_karaoke_busy(guild.id):
                entry = QueuedKaraokeTrack(
                    title=display_title,
                    requester=ctx.author.display_name,
                    parsed=parsed,
                    track=track,
                    lyrics_raw=lyrics_raw,
                    chosen_lrc=chosen_lrc,
                    channel=ctx.channel,
                )
                await enqueue_vc_entry(cog, guild.id, entry, status_msg)
                return
    await cog._prepare_and_start_vc_session(
        guild,
        vc,
        title=display_title,
        requester=ctx.author.display_name,
        parsed=parsed,
        track=track,
        lyrics_raw=lyrics_raw,
        chosen_lrc=chosen_lrc,
        status_msg=status_msg,
        fallback_channel=ctx.channel,
    )


async def _prepare_text_assets(
    cog: KaraokeHostProtocol,
    *,
    display_title: str,
    parsed: KaraokeArgs,
    track: Track,
    lyrics_raw: str,
    status_msg: discord.Message,
) -> tuple[Path, KaraokeTrackAnalysis, bytes] | None:
    hooks = cog.hooks
    temp_dir = Path(tempfile.mkdtemp(prefix="capyslop-karaoke-"))
    audio_path = temp_dir / "source.wav"
    try:
        await hooks.download_stream_to_wav(track, audio_path)
        analysis = await hooks.analyze_track(audio_path, lyrics_raw)
        active_wav = (
            await asyncio.to_thread(
                hooks.pitch_shift_wav_ffmpeg,
                analysis.instrumental_wav,
                parsed.pitch_semitones,
            )
            if parsed.pitch_semitones != 0
            else analysis.instrumental_wav
        )
        return temp_dir, analysis, active_wav
    except Exception as exc:
        log.warning("Karaoke preparation failed for %r", display_title, exc_info=True)
        await edit_status(status_msg, f"⚠️ Karaoke preparation failed: `{exc}`")
        shutil.rmtree(temp_dir, ignore_errors=True)
        return None


async def _publish_and_upload_text_session(
    cog: KaraokeHostProtocol,
    ctx: BotContext,
    session_key: int,
    state: GuildKaraokeState,
    *,
    status_msg: discord.Message,
    media_bytes: bytes,
    media_ext: str,
    pitch_hint: str,
) -> None:
    text_view = KaraokeTextView(cog, session_key) if ctx.guild is not None else None
    if text_view is not None:
        text_view.message = status_msg
    state.controller_view = text_view
    state.controller_msg = status_msg

    if cog.stage is not None and ctx.guild is not None:
        eff_lines = state.effective_lines()
        cog.stage.publish(
            ctx.guild.id,
            activity="karaoke",
            phase="ready",
            title="Capyslop Synced Karaoke",
            subtitle=f"{state.title} ({pitch_hint})",
            payload={
                "track": state.title,
                "elapsed": 0.0,
                "duration": round(state.analysis.duration_sec, 1),
                "paused": True,
                "pitch_semitones": state.pitch_semitones,
                "lyric_offset_sec": state.lyric_offset_sec,
                "current_line": eff_lines[0].text if eff_lines else "",
                "next_line": eff_lines[1].text if len(eff_lines) > 1 else "",
                "beam_url": cog._public_beam_url(session_key),
            },
        )

    await status_msg.edit(
        content=cog._render_text_mode_card(state, media_kind=media_ext),
        view=text_view,
        allowed_mentions=ui.NONE,
    )
    if len(media_bytes) <= DISCORD_MAX_UPLOAD_BYTES:
        safe_name = (
            re.sub(r"[^a-zA-Z0-9_-]+", "_", state.title).strip("_")[:48] or "karaoke"
        )
        await ctx.send(
            file=discord.File(
                io.BytesIO(media_bytes),
                filename=f"{safe_name}_karaoke.{media_ext}",
            ),
            allowed_mentions=ui.NONE,
        )


async def _publish_text_beam(
    cog: KaraokeHostProtocol,
    session_key: int,
    state: GuildKaraokeState,
    *,
    media_bytes: bytes,
    media_ext: str,
) -> None:
    beam = await cog._ensure_optional_beam_server()
    if beam is None:
        return
    ogg_for_web = (
        media_bytes
        if media_ext == "ogg"
        else await encode_pcm48_to_ogg(
            await asyncio.to_thread(wav_to_pcm48_stereo, state.active_wav)
        )
    )
    publish_beam_session(
        beam,
        session_key=session_key,
        state=state,
        mode="text",
        audio_ogg=ogg_for_web,
    )


async def _start_text_karaoke_session(
    cog: KaraokeHostProtocol,
    ctx: BotContext,
    session_key: int,
    *,
    display_title: str,
    parsed: KaraokeArgs,
    track: Track,
    lyrics_raw: str,
    chosen_lrc: LrcCandidate | None,
    status_msg: discord.Message,
    pitch_hint: str,
) -> None:
    assets = await _prepare_text_assets(
        cog,
        display_title=display_title,
        parsed=parsed,
        track=track,
        lyrics_raw=lyrics_raw,
        status_msg=status_msg,
    )
    if assets is None:
        return
    temp_dir, analysis, active_wav = assets

    cog.stop_guild(session_key)
    track_id = uuid.uuid4().hex[:12]
    artist_name = chosen_lrc.artist_name if chosen_lrc is not None else ""
    doc = build_karaoke_document(
        cog.search_index,
        track_id=track_id,
        title=display_title,
        artist_name=artist_name,
        analysis=analysis,
    )
    state = GuildKaraokeState(
        guild_id=session_key,
        track_id=track_id,
        title=display_title,
        analysis=analysis,
        done_event=asyncio.Event(),
        pitch_semitones=parsed.pitch_semitones,
        lyric_offset_sec=parsed.lyric_offset_sec,
        active_wav=active_wav,
        mode="text",
        temp_dir=temp_dir,
        doc=doc,
        guild=ctx.guild,
        requester=ctx.author.display_name,
    )
    await edit_status(
        status_msg, f"🎬 Encoding inline karaoke video for **{display_title}**…"
    )
    media_bytes, media_ext = await cog._render_text_media(state)
    await _publish_text_beam(
        cog, session_key, state, media_bytes=media_bytes, media_ext=media_ext
    )
    cog.sessions[session_key] = state
    await _publish_and_upload_text_session(
        cog,
        ctx,
        session_key,
        state,
        status_msg=status_msg,
        media_bytes=media_bytes,
        media_ext=media_ext,
        pitch_hint=pitch_hint,
    )


async def start_karaoke(
    cog: KaraokeHostProtocol,
    ctx: BotContext,
    raw: str,
) -> None:
    guild = ctx.guild
    session_key = guild.id if guild is not None else ctx.channel.id
    stripped = raw.strip()
    if await dispatch_subcommand(cog, ctx, session_key, stripped):
        return

    parts = stripped.split()
    if len(parts) >= 2 and parts[0].casefold() in ("add", "enqueue", "qadd", "play"):
        stripped = " ".join(parts[1:]).strip()
    parsed = parse_karaoke_args(stripped)
    if not parsed.query:
        await _handle_empty_query(cog, ctx, session_key)
        return

    vc, vc_ok = await _resolve_vc_for_launch(cog, ctx, parsed)
    if not vc_ok:
        return
    lyrics_raw = await _read_attached_lyrics(ctx, parsed)
    mode_hint = (
        "live VC teleprompter"
        if (vc is not None and vc.is_connected())
        else "inline karaoke video"
    )
    pitch_hint = format_pitch_shift(parsed.pitch_semitones)
    status_msg = await ctx.reply(
        f"🔎 Searching **{parsed.query}** ({mode_hint} · {pitch_hint})…",
        allowed_mentions=ui.NONE,
    )

    resolved = await _resolve_launch_track(
        cog,
        ctx,
        session_key,
        parsed,
        lyrics_raw,
        status_msg,
        mode_hint=mode_hint,
        pitch_hint=pitch_hint,
    )
    if resolved is None:
        return
    track, display_title, lyrics_raw, chosen_lrc = resolved

    if guild is not None and vc is not None and vc.is_connected():
        await _launch_vc_or_queue(
            cog,
            ctx,
            guild,
            vc,
            display_title=display_title,
            parsed=parsed,
            track=track,
            lyrics_raw=lyrics_raw,
            chosen_lrc=chosen_lrc,
            status_msg=status_msg,
        )
        return

    await _start_text_karaoke_session(
        cog,
        ctx,
        session_key,
        display_title=display_title,
        parsed=parsed,
        track=track,
        lyrics_raw=lyrics_raw,
        chosen_lrc=chosen_lrc,
        status_msg=status_msg,
        pitch_hint=pitch_hint,
    )
