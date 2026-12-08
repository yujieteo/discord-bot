from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import re
import tempfile
import time
import uuid
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast, override

import aiohttp
import discord
from discord.ext import commands

from friendbot import music, ui
from friendbot.karaoke_dsp import (
    BACKING_RATE,
    FFMPEG_BIN,
    KaraokeTrackAnalysis,
    LyricLine,
)
from friendbot.karaoke_stage import KaraokeBeamServer, KaraokeBeamSession
from friendbot.karaoke_synth import (
    RenderedKaraokeLine,
    WavSynthesizer,
    synthesize_karaoke_line,
)
from friendbot.karaoke_worker import analyze_track
from friendbot.limits import can_post
from friendbot.personas import Voice
from friendbot.tts import PRESETS, TTS, guild_voice_client
from friendbot.vc_stage import VCStageHub
from friendbot.voice_mixer import (
    FRAME_BYTES,
    GuildAudioHub,
    MixerClockSnapshot,
    VoiceMixer,
)

log = logging.getLogger(__name__)

LRCLIB_SEARCH_URL = "https://lrclib.net/api/search"
LYRICS_HTTP_TIMEOUT = 10.0
DOWNLOAD_TIMEOUT = 45.0
LOOKAHEAD_SECONDS = 8.0
PREBUFFER_LINES = 2
DISCORD_STAGE_TICK_SECONDS = 2.0

_VTT_TIME_RE = re.compile(
    r"^(?:(\d{2}):)?(\d{2}):(\d{2})\.(\d{3})\s+-->\s+(?:(\d{2}):)?(\d{2}):(\d{2})\.(\d{3})"
)
_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_TITLE_NOISE_RE = re.compile(
    r"\s*[\(\[](?:official\s*(?:music\s*)?video|official\s*audio|lyrics?|"
    r"hd|4k|mv|remastered|audio|visualizer|karaoke)[^\)\]]*[\)\]]",
    re.IGNORECASE,
)


class PCM48AudioSource(discord.AudioSource):
    """Zero-jitter in-memory 48 kHz stereo PCM16 AudioSource (exact frame 0 start)."""

    def __init__(self, wav_bytes: bytes) -> None:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            if wf.getnchannels() != 2 or wf.getframerate() != BACKING_RATE:
                msg = (
                    f"Expected 48 kHz stereo WAV, got "
                    f"{wf.getframerate()} Hz {wf.getnchannels()} ch"
                )
                raise ValueError(msg)
            self._pcm = wf.readframes(wf.getnframes())
        self._offset = 0

    @override
    def read(self) -> bytes:
        if self._offset >= len(self._pcm):
            return b""
        chunk = self._pcm[self._offset : self._offset + FRAME_BYTES]
        self._offset += FRAME_BYTES
        if len(chunk) < FRAME_BYTES:
            return chunk + b"\x00" * (FRAME_BYTES - len(chunk))
        return chunk

    @override
    def is_opus(self) -> bool:
        return False

    @override
    def cleanup(self) -> None:
        self._offset = len(self._pcm)


@dataclass
class KaraokeArgs:
    query: str
    backing_only: bool = False
    text_only: bool = False
    voice_key: str = ""
    inline_lyrics: str = ""


def parse_karaoke_args(raw: str) -> KaraokeArgs:
    """Parse `?karaoke <query> [--backing-only] [--text] [--voice V] [--lyrics T]`."""
    text = raw.strip()
    inline_lyrics = ""
    lyrics_split = re.split(r"\s+--lyrics\s+", text, maxsplit=1)
    if len(lyrics_split) == 2:
        text, inline_lyrics = lyrics_split[0].strip(), lyrics_split[1].strip()

    tokens = text.split()
    backing_only = False
    text_only = False
    voice_key = ""
    query_tokens: list[str] = []
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        low = tok.casefold()
        if low in ("--backing-only", "--instrumental", "--no-sing"):
            backing_only = True
            idx += 1
        elif low in ("--text", "--note", "--web"):
            text_only = True
            idx += 1
        elif low == "--voice" and idx + 1 < len(tokens):
            voice_key = tokens[idx + 1].strip()
            idx += 2
        else:
            query_tokens.append(tok)
            idx += 1

    return KaraokeArgs(
        query=" ".join(query_tokens).strip(),
        backing_only=backing_only,
        text_only=text_only,
        voice_key=voice_key,
        inline_lyrics=inline_lyrics,
    )


def _clean_title_for_search(title: str) -> str:
    cleaned = _TITLE_NOISE_RE.sub("", title)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -|")
    return cleaned or title


def vtt_to_lrc(vtt_text: str) -> str:
    """Convert WebVTT captions into LRC prior lines (to be acoustically re-aligned)."""
    out: list[str] = []
    cur_ts: str | None = None
    buf: list[str] = []

    def _flush() -> None:
        nonlocal cur_ts, buf
        if cur_ts and buf:
            text = _TAG_STRIP_RE.sub("", " ".join(buf)).strip()
            text = re.sub(r"\s+", " ", text)
            if text and (not out or not out[-1].endswith(f"] {text}")):
                out.append(f"[{cur_ts}] {text}")
        cur_ts = None
        buf = []

    for raw_line in vtt_text.splitlines():
        line = raw_line.strip()
        if not line:
            _flush()
            continue
        m = _VTT_TIME_RE.match(line)
        if m:
            _flush()
            hrs = int(m.group(1) or 0)
            mins = hrs * 60 + int(m.group(2))
            secs = int(m.group(3))
            cs = int(m.group(4)) // 10
            cur_ts = f"{mins:02d}:{secs:02d}.{cs:02d}"
            continue
        if cur_ts is not None and not line.isdigit():
            buf.append(line)
    _flush()
    return "\n".join(out)


async def fetch_lyrics_lrclib(title: str, duration_sec: int = 0) -> str | None:
    """Search LRCLIB for synced or plain lyrics matching ``title``."""
    query = _clean_title_for_search(title)
    if not query:
        return None
    timeout = aiohttp.ClientTimeout(total=LYRICS_HTTP_TIMEOUT)
    headers = {"User-Agent": "CapyslopKaraoke/1.0 (Discord Bot)"}
    try:
        async with (
            aiohttp.ClientSession(timeout=timeout, headers=headers) as session,
            session.get(LRCLIB_SEARCH_URL, params={"q": query}) as resp,
        ):
            if resp.status != 200:
                return None
            items = await resp.json()
    except Exception:
        log.debug("LRCLIB lookup failed for %r", query, exc_info=True)
        return None

    if not isinstance(items, list) or not items:
        return None

    def _rank(item: dict[str, Any]) -> tuple[int, float]:
        has_synced = 0 if item.get("syncedLyrics") else 1
        item_dur = float(item.get("duration") or 0.0)
        dur_diff = (
            abs(item_dur - duration_sec)
            if (duration_sec > 0 and item_dur > 0)
            else 30.0
        )
        return (has_synced, dur_diff)

    candidates = [
        it
        for it in items
        if isinstance(it, dict) and (it.get("syncedLyrics") or it.get("plainLyrics"))
    ]
    if not candidates:
        return None
    candidates.sort(key=_rank)
    best = candidates[0]
    synced = str(best.get("syncedLyrics") or "").strip()
    if synced:
        return synced
    plain = str(best.get("plainLyrics") or "").strip()
    return plain or None


async def download_stream_to_wav(track: music.Track, dest_path: Path) -> None:
    """Decode the extracted stream URL directly into a local 48 kHz stereo WAV."""
    args = [
        FFMPEG_BIN,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-reconnect",
        "1",
        "-reconnect_streamed",
        "1",
        "-reconnect_delay_max",
        "5",
    ]
    if track.http_headers:
        header_str = "".join(f"{k}: {v}\r\n" for k, v in track.http_headers.items())
        args.extend(["-headers", header_str])
    args.extend(
        [
            "-i",
            track.stream_url,
            "-vn",
            "-ac",
            "2",
            "-ar",
            str(BACKING_RATE),
            str(dest_path),
        ]
    )
    proc = await asyncio.create_subprocess_exec(
        *args,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        _, stderr = await asyncio.wait_for(proc.communicate(), timeout=DOWNLOAD_TIMEOUT)
    except TimeoutError as exc:
        proc.kill()
        await proc.communicate()
        msg = "Downloading audio timed out."
        raise RuntimeError(msg) from exc
    if proc.returncode != 0 or not dest_path.exists():
        detail = stderr.decode("utf-8", errors="replace").strip().splitlines()
        msg = f"Audio download failed: {detail[-1] if detail else proc.returncode}"
        raise RuntimeError(msg)


async def render_offline_karaoke_ogg(
    instrumental_wav: bytes,
    rendered_clips: list[RenderedKaraokeLine],
    *,
    muted: bool = False,
) -> bytes:
    """Mix instrumental + frame-locked karaoke vocals offline and encode to Ogg/Opus."""

    def _mix_sync() -> bytes:
        mixer = VoiceMixer()
        mixer.set_karaoke_mode(True)
        mixer.set_karaoke_muted(muted)
        for clip in rendered_clips:
            mixer.schedule_karaoke_clip(clip.start_frame, clip.pcm48_stereo)
        mixer.set_music(PCM48AudioSource(instrumental_wav))
        chunks: list[bytes] = []
        while frame := mixer.read():
            chunks.append(frame)
            if not mixer.has_music:
                break
        return b"".join(chunks)

    pcm48 = await asyncio.to_thread(_mix_sync)
    proc = await asyncio.create_subprocess_exec(
        FFMPEG_BIN,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "s16le",
        "-ar",
        str(BACKING_RATE),
        "-ac",
        "2",
        "-i",
        "pipe:0",
        "-c:a",
        "libopus",
        "-b:a",
        "96k",
        "-f",
        "ogg",
        "pipe:1",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await asyncio.wait_for(
        proc.communicate(pcm48), timeout=DOWNLOAD_TIMEOUT
    )
    if proc.returncode != 0 or not stdout:
        detail = stderr.decode("utf-8", errors="replace").strip().splitlines()
        msg = f"Ogg/Opus encode failed: {detail[-1] if detail else proc.returncode}"
        raise RuntimeError(msg)
    return stdout


DEFAULT_KARAOKE_VOICE = PRESETS[0].voice


@dataclass
class GuildKaraokeState:
    guild_id: int
    track_id: str
    title: str
    analysis: KaraokeTrackAnalysis
    backing_only: bool
    done_event: asyncio.Event
    voice: Voice = field(default_factory=lambda: DEFAULT_KARAOKE_VOICE)
    mode: str = "vc"
    rendered_clips: list[RenderedKaraokeLine] = field(default_factory=list)
    synth_task: asyncio.Task[None] | None = None
    stage_task: asyncio.Task[None] | None = None
    controller_msg: discord.Message | None = None
    controller_view: discord.ui.View | None = None
    temp_dir: Path | None = None
    started_at: float = field(default_factory=time.monotonic)


def _active_and_next_line(
    lines: tuple[LyricLine, ...], elapsed_sec: float
) -> tuple[str, str]:
    if not lines:
        return "", ""
    for idx, ln in enumerate(lines):
        if ln.start_sec - 0.3 <= elapsed_sec <= ln.end_sec + 0.25:
            nxt = lines[idx + 1].text if idx + 1 < len(lines) else ""
            return ln.text, nxt
        if elapsed_sec < ln.start_sec - 0.3:
            nxt = lines[idx + 1].text if idx + 1 < len(lines) else ""
            return f"… {ln.text}", nxt
    return lines[-1].text, ""


class KaraokeControlView(discord.ui.View):
    def __init__(self, cog: Karaoke, guild: discord.Guild) -> None:
        super().__init__(timeout=3600.0)
        self.cog = cog
        self.guild = guild
        self.sync_items()

    def sync_items(self) -> None:
        self.clear_items()
        mixer = self.cog.hub.mixer_for(self.guild.id)
        paused = mixer.music_paused
        muted = mixer.karaoke_muted

        pause_btn: discord.ui.Button[KaraokeControlView] = discord.ui.Button(
            label="▶️ Resume" if paused else "⏸️ Pause",
            style=discord.ButtonStyle.primary
            if paused
            else discord.ButtonStyle.secondary,
        )

        async def on_pause(interaction: discord.Interaction) -> None:
            mixer.toggle_music_pause()
            self.sync_items()
            await self.cog.refresh_controller_interaction(interaction, self.guild)

        pause_btn.callback = on_pause
        self.add_item(pause_btn)

        sing_btn: discord.ui.Button[KaraokeControlView] = discord.ui.Button(
            label="🔇 Capyslop: OFF" if muted else "🎤 Capyslop: ON",
            style=discord.ButtonStyle.secondary
            if muted
            else discord.ButtonStyle.success,
        )

        async def on_sing(interaction: discord.Interaction) -> None:
            mixer.set_karaoke_muted(not mixer.karaoke_muted)
            self.sync_items()
            await self.cog.refresh_controller_interaction(interaction, self.guild)

        sing_btn.callback = on_sing
        self.add_item(sing_btn)

        stop_btn: discord.ui.Button[KaraokeControlView] = discord.ui.Button(
            label="⏹️ Stop",
            style=discord.ButtonStyle.danger,
        )

        async def on_stop(interaction: discord.Interaction) -> None:
            self.cog.stop_guild(self.guild.id)
            with contextlib.suppress(discord.HTTPException):
                await interaction.response.edit_message(
                    content="🎤 Karaoke session stopped.", view=None
                )

        stop_btn.callback = on_stop
        self.add_item(stop_btn)

    @override
    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        return can_post(interaction.channel)


class KaraokeTextView(discord.ui.View):
    """Controls for a karaoke session set up in a regular text channel (no VC yet)."""

    def __init__(self, cog: Karaoke, session_key: int) -> None:
        super().__init__(timeout=3600.0)
        self.cog = cog
        self.session_key = session_key

        join_btn: discord.ui.Button[KaraokeTextView] = discord.ui.Button(
            label="🎙️ Play Live in VC",
            style=discord.ButtonStyle.success,
        )

        async def on_join_vc(interaction: discord.Interaction) -> None:
            guild = interaction.guild
            if guild is None:
                await interaction.response.send_message(
                    "Join a server voice channel to play live in VC!", ephemeral=True
                )
                return
            voice_state = getattr(interaction.user, "voice", None)
            channel = getattr(voice_state, "channel", None)
            if channel is None:
                await interaction.response.send_message(
                    "Join a voice channel first, then click **Play Live in VC**!",
                    ephemeral=True,
                )
                return
            await interaction.response.defer()
            err = await self.cog.promote_text_session_to_vc(
                guild, channel, interaction.message
            )
            if err:
                await interaction.followup.send(err, ephemeral=True)

        join_btn.callback = on_join_vc
        self.add_item(join_btn)

        stop_btn: discord.ui.Button[KaraokeTextView] = discord.ui.Button(
            label="⏹️ Clear Stage",
            style=discord.ButtonStyle.danger,
        )

        async def on_clear(interaction: discord.Interaction) -> None:
            self.cog.stop_guild(self.session_key)
            with contextlib.suppress(discord.HTTPException):
                await interaction.response.edit_message(
                    content="🎤 Karaoke stage cleared.", view=None
                )

        stop_btn.callback = on_clear
        self.add_item(stop_btn)

    @override
    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        return can_post(interaction.channel)


class Karaoke(commands.Cog):
    """Sample-accurate synchronized karaoke with vocal alignment and lyric beaming."""

    def __init__(
        self,
        tts: TTS,
        hub: GuildAudioHub,
        *,
        stage: VCStageHub | None = None,
        beam_server: KaraokeBeamServer | None = None,
    ) -> None:
        super().__init__()
        self.tts = tts
        self.hub = hub
        self.stage = stage
        self.beam_server = beam_server or KaraokeBeamServer()
        self.sessions: dict[int, GuildKaraokeState] = {}

    async def shutdown(self) -> None:
        for gid in list(self.sessions):
            self.stop_guild(gid)
        await self.beam_server.stop()

    def _resolve_voice(self, guild_id: int, user_id: int, voice_key: str) -> Voice:
        if voice_key:
            low = voice_key.casefold()
            for preset in PRESETS:
                if preset.key.casefold() == low:
                    return preset.voice
            return Voice(voice_key, 0.0, 1.0)
        getter = getattr(self.tts, "voice_for", None)
        if callable(getter):
            resolved = getter(guild_id, user_id)
            if isinstance(resolved, Voice):
                return resolved
        return DEFAULT_KARAOKE_VOICE

    def _wav_worker(self) -> WavSynthesizer:
        return cast(WavSynthesizer, self.tts.worker)

    def _render_card_text(self, state: GuildKaraokeState, mixer: VoiceMixer) -> str:
        elapsed = mixer.music_elapsed_seconds
        cur, nxt = _active_and_next_line(state.analysis.lines, elapsed)
        status = "⏸️ Paused" if mixer.music_paused else "🎤 Live"
        vocal = "🔇 Backing only" if mixer.karaoke_muted else "🦫 Capyslop singing"
        beam_url = self.beam_server.url_for(state.guild_id) or ""
        offset_ms = round(state.analysis.alignment_offset_sec * 1000.0)
        lines_out = [
            f"## 🎤 Karaoke · **{state.title}**",
            f"{status} · {vocal} · `{state.analysis.backend}` "
            f"(align `{offset_ms:+d} ms`)",
        ]
        if cur:
            lines_out.append(f"> **{cur}**")
        if nxt:
            lines_out.append(f"-# Next: {nxt}")
        if beam_url:
            lines_out.append(f"📺 60 fps synced lyrics: {beam_url}")
        return "\n".join(lines_out)

    def _publish_discord_stage(
        self, state: GuildKaraokeState, mixer: VoiceMixer
    ) -> None:
        if self.stage is None:
            return
        elapsed = mixer.music_elapsed_seconds
        cur, nxt = _active_and_next_line(state.analysis.lines, elapsed)
        self.stage.publish(
            state.guild_id,
            activity="karaoke",
            phase="paused" if mixer.music_paused else "playing",
            title="Capyslop Synced Karaoke",
            subtitle=state.title,
            payload={
                "track": state.title,
                "elapsed": round(elapsed, 2),
                "duration": round(state.analysis.duration_sec, 1),
                "paused": mixer.music_paused,
                "singing": not mixer.karaoke_muted,
                "current_line": cur,
                "next_line": nxt,
                "beam_url": self.beam_server.url_for(state.guild_id) or "",
            },
        )

    async def refresh_controller_interaction(
        self, interaction: discord.Interaction, guild: discord.Guild
    ) -> None:
        state = self.sessions.get(guild.id)
        if state is None:
            with contextlib.suppress(discord.HTTPException):
                await interaction.response.edit_message(
                    content="🎤 No active karaoke session.", view=None
                )
            return
        mixer = self.hub.mixer_for(guild.id)
        self._publish_discord_stage(state, mixer)
        text = self._render_card_text(state, mixer)
        with contextlib.suppress(discord.HTTPException):
            await interaction.response.edit_message(
                content=text,
                view=state.controller_view,
                allowed_mentions=ui.NONE,
            )

    def stop_guild(self, guild_id: int) -> bool:
        state = self.sessions.pop(guild_id, None)
        mixer = self.hub.mixer_for(guild_id)
        mixer.set_clock_callback(None)
        mixer.set_karaoke_mode(False)
        stopped = mixer.stop_music()
        self.beam_server.clear_session(guild_id)
        if state is None:
            return stopped
        state.done_event.set()
        if state.synth_task is not None and not state.synth_task.done():
            state.synth_task.cancel()
        if state.stage_task is not None and not state.stage_task.done():
            state.stage_task.cancel()
        if state.controller_view is not None:
            state.controller_view.stop()
        if state.temp_dir is not None:
            with contextlib.suppress(OSError):
                for child in state.temp_dir.iterdir():
                    child.unlink(missing_ok=True)
                state.temp_dir.rmdir()
        if self.stage is not None:
            self.stage.publish(
                guild_id,
                activity="idle",
                phase="idle",
                title="Capyslop VC Stage",
                subtitle="Karaoke finished",
                payload={},
            )
        return True

    async def _lookahead_synth_loop(
        self,
        state: GuildKaraokeState,
        mixer: VoiceMixer,
        voice: Voice,
        start_index: int,
    ) -> None:
        lines = state.analysis.lines
        for idx in range(start_index, len(lines)):
            ln = lines[idx]
            while (
                not state.done_event.is_set()
                and mixer.has_music
                and (ln.start_sec - mixer.music_elapsed_seconds) > LOOKAHEAD_SECONDS
            ):
                await asyncio.sleep(0.25)
            if state.done_event.is_set() or not mixer.has_music:
                return
            if mixer.music_elapsed_seconds > ln.end_sec:
                continue
            try:
                rendered = await synthesize_karaoke_line(
                    self._wav_worker(),
                    ln,
                    state.analysis.f0,
                    voice,
                    line_index=idx,
                )
                mixer.schedule_karaoke_clip(rendered.start_frame, rendered.pcm48_stereo)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.warning(
                    "Karaoke line %d synthesis failed (%r)",
                    idx,
                    ln.text,
                    exc_info=True,
                )

    async def _stage_fallback_loop(
        self, state: GuildKaraokeState, mixer: VoiceMixer
    ) -> None:
        try:
            while not state.done_event.is_set() and mixer.has_music:
                self._publish_discord_stage(state, mixer)
                await asyncio.sleep(DISCORD_STAGE_TICK_SECONDS)
        except asyncio.CancelledError:
            raise
        finally:
            if self.sessions.get(state.guild_id) is state:
                self.stop_guild(state.guild_id)

    def _render_text_mode_card(self, state: GuildKaraokeState) -> str:
        vocal = "🔇 Backing only" if state.backing_only else "🦫 Capyslop singing"
        beam_url = self.beam_server.url_for(state.guild_id) or ""
        offset_ms = round(state.analysis.alignment_offset_sec * 1000.0)
        preview_lines = [ln.text for ln in state.analysis.lines[:3]]
        lines_out = [
            f"## 🎤 Karaoke Ready (Text Channel) · **{state.title}**",
            f"📻 Browser & `.ogg` mix ready · {vocal} · `{state.analysis.backend}` "
            f"(align `{offset_ms:+d} ms`)",
        ]
        if preview_lines:
            lines_out.append(
                "> "
                + "\n> ".join(preview_lines)
                + (
                    f"\n-# … +{len(state.analysis.lines) - 3} more aligned lines"
                    if len(state.analysis.lines) > 3
                    else ""
                )
            )
        if beam_url:
            lines_out.append(
                f"📺 Open 60 fps synced lyrics + built-in player: {beam_url}"
            )
        lines_out.append(
            "-# Play the `.ogg` here, open the synced stage link, "
            "or join a VC and press **Play Live in VC**."
        )
        return "\n".join(lines_out)

    async def promote_text_session_to_vc(
        self,
        guild: discord.Guild,
        channel: discord.VoiceChannel | discord.StageChannel,
        controller_msg: discord.Message | None,
    ) -> str | None:
        """Promote a ready text-channel karaoke session into live VC playback."""
        state = self.sessions.get(guild.id)
        if state is None:
            return "That karaoke session is no longer active."
        vc = guild_voice_client(guild)
        if vc is None or not vc.is_connected():
            vc = await self.tts._connect_channel(guild, channel)
            if vc is None:
                return "Could not join your voice channel."

        mixer = self.hub.mixer_for(guild.id)
        mixer.set_karaoke_mode(True)
        mixer.set_karaoke_muted(state.backing_only)
        for clip in state.rendered_clips:
            mixer.schedule_karaoke_clip(clip.start_frame, clip.pcm48_stereo)

        beam_session = KaraokeBeamSession.from_lines(
            guild_id=guild.id,
            track_id=state.track_id,
            title=state.title,
            duration_sec=state.analysis.duration_sec,
            lines=state.analysis.lines,
            karaoke_muted=state.backing_only,
            backend=state.analysis.backend,
            alignment_offset_sec=state.analysis.alignment_offset_sec,
            mode="vc",
            audio_ogg=None,
        )
        self.beam_server.set_session(beam_session)
        mixer.set_clock_callback(
            lambda snap: self.beam_server.update_clock(guild.id, snap)
        )

        loop = asyncio.get_running_loop()
        done_event = asyncio.Event()
        state.done_event = done_event
        state.mode = "vc"
        source = PCM48AudioSource(state.analysis.instrumental_wav)
        self.hub.play_music(
            guild.id,
            vc,
            source,
            on_done=lambda: loop.call_soon_threadsafe(done_event.set),
        )
        start_idx = len(state.rendered_clips)
        if start_idx < len(state.analysis.lines):
            state.synth_task = asyncio.create_task(
                self._lookahead_synth_loop(state, mixer, state.voice, start_idx)
            )
        state.stage_task = asyncio.create_task(self._stage_fallback_loop(state, mixer))

        if state.controller_view is not None:
            state.controller_view.stop()
        view = KaraokeControlView(self, guild)
        state.controller_view = view
        self._publish_discord_stage(state, mixer)
        if controller_msg is not None:
            state.controller_msg = controller_msg
            with contextlib.suppress(discord.HTTPException):
                await controller_msg.edit(
                    content=self._render_card_text(state, mixer),
                    view=view,
                    allowed_mentions=ui.NONE,
                )
        return None

    async def start_karaoke(
        self,
        ctx: commands.Context[commands.Bot],
        raw: str,
    ) -> None:
        guild = ctx.guild
        session_key = guild.id if guild is not None else ctx.channel.id

        stripped = raw.strip()
        low = stripped.casefold()
        if low in ("stop", "end", "off"):
            if self.stop_guild(session_key):
                await ctx.reply("⏹️ Karaoke stopped.", allowed_mentions=ui.NONE)
            else:
                await ctx.reply(
                    "No karaoke session is running.", allowed_mentions=ui.NONE
                )
            return
        if low in ("pause", "resume"):
            if guild is None or session_key not in self.sessions:
                await ctx.reply(
                    "No live VC karaoke session is running.", allowed_mentions=ui.NONE
                )
                return
            mixer = self.hub.mixer_for(guild.id)
            mixer.set_music_paused(paused=(low == "pause"))
            await ctx.reply(
                "⏸️ Karaoke paused." if low == "pause" else "▶️ Karaoke resumed.",
                allowed_mentions=ui.NONE,
            )
            return
        if low in ("mute", "unmute", "toggle"):
            if guild is None or session_key not in self.sessions:
                await ctx.reply(
                    "No live VC karaoke session is running.", allowed_mentions=ui.NONE
                )
                return
            mixer = self.hub.mixer_for(guild.id)
            new_muted = (
                True
                if low == "mute"
                else (False if low == "unmute" else not mixer.karaoke_muted)
            )
            mixer.set_karaoke_muted(new_muted)
            await ctx.reply(
                "🔇 Capyslop singing muted (backing + lyrics continue)."
                if new_muted
                else "🎤 Capyslop singing unmuted!",
                allowed_mentions=ui.NONE,
            )
            return

        parsed = parse_karaoke_args(stripped)
        if not parsed.query:
            await ctx.reply(
                "Usage: `?karaoke <song or URL> [--backing-only] [--text] "
                "[--voice <name>] [--lyrics <text>]` (works in VC or any "
                "regular text channel; attach `.lrc`/`.txt` if desired). "
                "Control with `?karaoke pause|resume|mute|stop`.",
                allowed_mentions=ui.NONE,
            )
            return

        # Determine whether to launch live in VC or set up in regular text-channel mode
        vc: discord.VoiceClient | None = None
        if guild is not None and not parsed.text_only:
            vc = guild_voice_client(guild)
            if vc is None or not vc.is_connected():
                voice_state = getattr(ctx.author, "voice", None)
                vc_channel = getattr(voice_state, "channel", None)
                if vc_channel is not None:
                    vc = await self.tts._connect_channel(guild, vc_channel)

        # Optional attached lyrics file (.lrc / .txt)
        lyrics_raw = parsed.inline_lyrics
        if not lyrics_raw and ctx.message.attachments:
            for att in ctx.message.attachments:
                if (
                    att.filename.lower().endswith((".lrc", ".txt"))
                    and att.size <= 256_000
                ):
                    data = await att.read()
                    lyrics_raw = data.decode("utf-8", errors="replace").strip()
                    break

        mode_hint = (
            "live VC"
            if (vc is not None and vc.is_connected())
            else "text-channel & browser stage"
        )
        status_msg = await ctx.reply(
            f"🎤 Preparing synced karaoke ({mode_hint}) for **{parsed.query}** "
            "(extracting audio, separating stems, forced-aligning lyrics & melody)…",
            allowed_mentions=ui.NONE,
        )

        try:
            track = await music.extract_track(parsed.query, ctx.author.display_name)
        except music.MusicError as exc:
            await status_msg.edit(content=f"⚠️ {exc}", allowed_mentions=ui.NONE)
            return

        if not lyrics_raw:
            fetched = await fetch_lyrics_lrclib(track.title, track.duration)
            if fetched:
                lyrics_raw = fetched
        if not lyrics_raw:
            await status_msg.edit(
                content=(
                    f"⚠️ Could not find lyrics for **{track.title}**. "
                    "Retry with `--lyrics <lines>` or attach a `.lrc`/`.txt` file."
                ),
                allowed_mentions=ui.NONE,
            )
            return

        temp_dir = Path(tempfile.mkdtemp(prefix="capyslop-karaoke-"))
        audio_path = temp_dir / "source.wav"
        try:
            await download_stream_to_wav(track, audio_path)
            analysis = await analyze_track(audio_path, lyrics_raw)
        except Exception as exc:
            log.warning("Karaoke preparation failed for %r", track.title, exc_info=True)
            await status_msg.edit(
                content=f"⚠️ Karaoke preparation failed: `{exc}`",
                allowed_mentions=ui.NONE,
            )
            with contextlib.suppress(OSError):
                audio_path.unlink(missing_ok=True)
                temp_dir.rmdir()
            return

        if not self.beam_server.is_running:
            with contextlib.suppress(OSError):
                await self.beam_server.start()

        self.stop_guild(session_key)
        voice = self._resolve_voice(session_key, ctx.author.id, parsed.voice_key)
        track_id = uuid.uuid4().hex[:12]

        # Text-channel mode (no VC or --text): render full Ogg mix + browser player
        if guild is None or vc is None or not vc.is_connected():
            rendered_all: list[RenderedKaraokeLine] = []
            if not parsed.backing_only:
                for idx, ln in enumerate(analysis.lines):
                    try:
                        rendered = await synthesize_karaoke_line(
                            self._wav_worker(),
                            ln,
                            analysis.f0,
                            voice,
                            line_index=idx,
                        )
                        rendered_all.append(rendered)
                    except Exception:
                        log.warning(
                            "Text-channel karaoke line %d synth failed",
                            idx,
                            exc_info=True,
                        )
            try:
                ogg_bytes = await render_offline_karaoke_ogg(
                    analysis.instrumental_wav,
                    rendered_all,
                    muted=parsed.backing_only,
                )
            except Exception as exc:
                await status_msg.edit(
                    content=f"⚠️ Karaoke mix encoding failed: `{exc}`",
                    allowed_mentions=ui.NONE,
                )
                return

            beam_session = KaraokeBeamSession.from_lines(
                guild_id=session_key,
                track_id=track_id,
                title=track.title,
                duration_sec=analysis.duration_sec,
                lines=analysis.lines,
                karaoke_muted=parsed.backing_only,
                backend=analysis.backend,
                alignment_offset_sec=analysis.alignment_offset_sec,
                mode="text",
                audio_ogg=ogg_bytes,
            )
            self.beam_server.set_session(beam_session)

            state = GuildKaraokeState(
                guild_id=session_key,
                track_id=track_id,
                title=track.title,
                analysis=analysis,
                backing_only=parsed.backing_only,
                done_event=asyncio.Event(),
                voice=voice,
                mode="text",
                rendered_clips=rendered_all,
                temp_dir=temp_dir,
            )
            self.sessions[session_key] = state
            text_view = (
                KaraokeTextView(self, session_key) if guild is not None else None
            )
            state.controller_view = text_view
            state.controller_msg = status_msg

            if self.stage is not None and guild is not None:
                self.stage.publish(
                    guild.id,
                    activity="karaoke",
                    phase="ready",
                    title="Capyslop Synced Karaoke",
                    subtitle=f"{track.title} (Text-Channel Stage)",
                    payload={
                        "track": track.title,
                        "elapsed": 0.0,
                        "duration": round(analysis.duration_sec, 1),
                        "paused": True,
                        "singing": not parsed.backing_only,
                        "current_line": analysis.lines[0].text
                        if analysis.lines
                        else "",
                        "next_line": analysis.lines[1].text
                        if len(analysis.lines) > 1
                        else "",
                        "beam_url": self.beam_server.url_for(session_key) or "",
                    },
                )

            await status_msg.edit(
                content=self._render_text_mode_card(state),
                view=text_view,
                allowed_mentions=ui.NONE,
            )
            # Attach the rendered karaoke Ogg/Opus mix directly in the text channel
            if len(ogg_bytes) <= 24 * 1024 * 1024:
                safe_name = (
                    re.sub(r"[^a-zA-Z0-9_-]+", "_", track.title).strip("_")[:48]
                    or "karaoke"
                )
                await ctx.send(
                    file=discord.File(
                        io.BytesIO(ogg_bytes), filename=f"{safe_name}_karaoke.ogg"
                    ),
                    allowed_mentions=ui.NONE,
                )
            return

        # Live VC karaoke mode
        mixer = self.hub.mixer_for(guild.id)
        mixer.set_karaoke_mode(True)
        mixer.set_karaoke_muted(parsed.backing_only)

        # Pre-render initial lines so frame-0 starts with zero vocal startup lag
        pre_count = min(PREBUFFER_LINES, len(analysis.lines))
        pre_clips: list[RenderedKaraokeLine] = []
        for idx in range(pre_count):
            try:
                rendered = await synthesize_karaoke_line(
                    self._wav_worker(),
                    analysis.lines[idx],
                    analysis.f0,
                    voice,
                    line_index=idx,
                )
                pre_clips.append(rendered)
                mixer.schedule_karaoke_clip(rendered.start_frame, rendered.pcm48_stereo)
            except Exception:
                log.warning("Initial karaoke line %d synth failed", idx, exc_info=True)

        beam_session = KaraokeBeamSession.from_lines(
            guild_id=guild.id,
            track_id=track_id,
            title=track.title,
            duration_sec=analysis.duration_sec,
            lines=analysis.lines,
            karaoke_muted=parsed.backing_only,
            backend=analysis.backend,
            alignment_offset_sec=analysis.alignment_offset_sec,
            mode="vc",
        )
        self.beam_server.set_session(beam_session)

        def _on_clock(snap: MixerClockSnapshot) -> None:
            self.beam_server.update_clock(guild.id, snap)

        mixer.set_clock_callback(_on_clock)

        loop = asyncio.get_running_loop()
        done_event = asyncio.Event()
        source = PCM48AudioSource(analysis.instrumental_wav)
        self.hub.play_music(
            guild.id,
            vc,
            source,
            on_done=lambda: loop.call_soon_threadsafe(done_event.set),
        )

        state = GuildKaraokeState(
            guild_id=guild.id,
            track_id=track_id,
            title=track.title,
            analysis=analysis,
            backing_only=parsed.backing_only,
            done_event=done_event,
            voice=voice,
            mode="vc",
            rendered_clips=pre_clips,
            temp_dir=temp_dir,
        )
        self.sessions[guild.id] = state
        state.synth_task = asyncio.create_task(
            self._lookahead_synth_loop(state, mixer, voice, pre_count)
        )
        state.stage_task = asyncio.create_task(self._stage_fallback_loop(state, mixer))

        view = KaraokeControlView(self, guild)
        state.controller_view = view
        state.controller_msg = status_msg
        self._publish_discord_stage(state, mixer)
        await status_msg.edit(
            content=self._render_card_text(state, mixer),
            view=view,
            allowed_mentions=ui.NONE,
        )

    @commands.command(
        name="karaoke",
        aliases=("kar",),
        help=(
            "Start synced karaoke with stem-separated backing, forced-aligned lyrics, "
            "and melody-locked Capyslop singing."
        ),
    )
    async def karaoke_cmd(
        self, ctx: commands.Context[commands.Bot], *, args: str = ""
    ) -> None:
        await self.start_karaoke(ctx, args)
