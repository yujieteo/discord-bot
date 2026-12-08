from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import os
import re
import shutil
import tempfile
import time
import uuid
import wave
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, override

import aiohttp
import discord
from discord.ext import commands

from friendbot import karaoke_video, music, ui
from friendbot.karaoke_dsp import (
    BACKING_RATE,
    FFMPEG_BIN,
    KaraokeTrackAnalysis,
    LyricLine,
    format_pitch_shift,
    line_pitch_guide,
    pitch_shift_wav_ffmpeg,
    shift_lyric_lines,
)
from friendbot.karaoke_stage import KaraokeBeamServer, KaraokeBeamSession
from friendbot.karaoke_worker import analyze_track
from friendbot.limits import can_post
from friendbot.tts import TTS, guild_voice_client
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
TELEPROMPTER_ANTICIPATION_SEC = 0.22
TELEPROMPTER_MIN_EDIT_INTERVAL = 0.85
TELEPROMPTER_IDLE_TICK_SEC = 4.0
DISCORD_MAX_UPLOAD_BYTES = 24 * 1024 * 1024
MIN_PITCH_SEMITONES = -12
MAX_PITCH_SEMITONES = 12
SYNC_NUDGE_STEP_SEC = 0.25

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
    """Zero-jitter in-memory 48 kHz stereo PCM16 AudioSource with exact frame seek."""

    def __init__(self, wav_bytes: bytes, *, start_frame: int = 0) -> None:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            if wf.getnchannels() != 2 or wf.getframerate() != BACKING_RATE:
                msg = (
                    f"Expected 48 kHz stereo WAV, got "
                    f"{wf.getframerate()} Hz {wf.getnchannels()} ch"
                )
                raise ValueError(msg)
            self._pcm = wf.readframes(wf.getnframes())
        self._offset = max(0, min(len(self._pcm), start_frame * FRAME_BYTES))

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
    text_only: bool = False
    pitch_semitones: int = 0
    lyric_offset_sec: float = 0.0
    inline_lyrics: str = ""


def _clamp_semitones(value: int) -> int:
    return max(MIN_PITCH_SEMITONES, min(MAX_PITCH_SEMITONES, value))


def parse_karaoke_args(raw: str) -> KaraokeArgs:
    """Parse `?karaoke <query> [--pitch N] [--offset S] [--text] [--lyrics ...]`."""
    text = raw.strip()
    inline_lyrics = ""
    lyrics_split = re.split(r"\s+--lyrics\s+", text, maxsplit=1)
    if len(lyrics_split) == 2:
        text, inline_lyrics = lyrics_split[0].strip(), lyrics_split[1].strip()

    tokens = text.split()
    text_only = False
    pitch_semitones = 0
    lyric_offset_sec = 0.0
    query_tokens: list[str] = []
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        low = tok.casefold()
        if low in ("--text", "--note", "--video", "--mp4"):
            text_only = True
            idx += 1
        elif low in ("--backing-only", "--instrumental", "--no-sing"):
            # Accepted as no-op for backwards compatibility (karaoke is backing-first)
            idx += 1
        elif low in ("--pitch", "--key", "--transpose") and idx + 1 < len(tokens):
            with contextlib.suppress(ValueError):
                pitch_semitones = _clamp_semitones(round(float(tokens[idx + 1])))
            idx += 2
        elif low in ("--offset", "--sync") and idx + 1 < len(tokens):
            with contextlib.suppress(ValueError):
                lyric_offset_sec = max(-15.0, min(15.0, float(tokens[idx + 1])))
            idx += 2
        else:
            query_tokens.append(tok)
            idx += 1

    return KaraokeArgs(
        query=" ".join(query_tokens).strip(),
        text_only=text_only,
        pitch_semitones=pitch_semitones,
        lyric_offset_sec=lyric_offset_sec,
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
    headers = {"User-Agent": "CapyslopKaraoke/2.0 (Discord Bot)"}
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


def wav_to_pcm48_stereo(wav_bytes: bytes) -> bytes:
    """Extract raw 48 kHz stereo PCM16 frames from an in-memory WAV."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        if wf.getnchannels() != 2 or wf.getframerate() != BACKING_RATE:
            msg = (
                f"Expected 48 kHz stereo WAV, got "
                f"{wf.getframerate()} Hz {wf.getnchannels()} ch"
            )
            raise ValueError(msg)
        return wf.readframes(wf.getnframes())


async def encode_pcm48_to_ogg(pcm48: bytes) -> bytes:
    """Encode 48 kHz stereo PCM16 bytes to Ogg/Opus for fallback audio uploads."""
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
        "-application",
        "audio",
        "-f",
        "ogg",
        "pipe:1",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await asyncio.wait_for(proc.communicate(pcm48), timeout=60.0)
    if proc.returncode != 0 or not stdout:
        detail = stderr.decode("utf-8", errors="replace").strip().splitlines()
        msg = f"Ogg/Opus encode failed: {detail[-1] if detail else proc.returncode}"
        raise RuntimeError(msg)
    return stdout


@dataclass
class GuildKaraokeState:
    guild_id: int
    track_id: str
    title: str
    analysis: KaraokeTrackAnalysis
    done_event: asyncio.Event
    pitch_semitones: int = 0
    lyric_offset_sec: float = 0.0
    seek_base_sec: float = 0.0
    active_wav: bytes = b""
    mode: str = "vc"
    teleprompter_wake: asyncio.Event = field(default_factory=asyncio.Event)
    teleprompter_task: asyncio.Task[None] | None = None
    controller_msg: discord.Message | None = None
    controller_view: discord.ui.View | None = None
    temp_dir: Path | None = None
    started_at: float = field(default_factory=time.monotonic)

    def effective_lines(self) -> tuple[LyricLine, ...]:
        return shift_lyric_lines(
            self.analysis.lines,
            self.lyric_offset_sec,
            duration_sec=self.analysis.duration_sec,
        )

    def elapsed_seconds(self, mixer: VoiceMixer) -> float:
        return min(
            self.analysis.duration_sec,
            self.seek_base_sec + mixer.music_elapsed_seconds,
        )


def teleprompter_window(
    lines: Sequence[LyricLine],
    elapsed_sec: float,
    *,
    anticipation_sec: float = TELEPROMPTER_ANTICIPATION_SEC,
) -> tuple[int, str, str, tuple[str, ...]]:
    """Return ``(active_idx, prev_line, current_line, next_lines)``."""
    if not lines:
        return -1, "", "", ()
    t = elapsed_sec + anticipation_sec
    for idx, ln in enumerate(lines):
        if ln.start_sec <= t <= ln.end_sec + 0.25:
            prev_t = lines[idx - 1].text if idx > 0 else ""
            nxt = tuple(x.text for x in lines[idx + 1 : idx + 3])
            return idx, prev_t, ln.text, nxt
        if t < ln.start_sec:
            prev_t = lines[idx - 1].text if idx > 0 else ""
            wait = ln.start_sec - elapsed_sec
            cur = f"⏳ ({wait:.0f}s) {ln.text}" if wait >= 1.5 else f"… {ln.text}"
            nxt = tuple(x.text for x in lines[idx + 1 : idx + 3])
            return idx - 1 if idx > 0 else -1, prev_t, cur, nxt
    prev_t = lines[-2].text if len(lines) >= 2 else ""
    return len(lines) - 1, prev_t, lines[-1].text, ()


def next_teleprompter_delay(
    lines: Sequence[LyricLine],
    elapsed_sec: float,
    *,
    anticipation_sec: float = TELEPROMPTER_ANTICIPATION_SEC,
) -> float:
    """Compute seconds until the next lyric line transition for event-driven edits."""
    for ln in lines:
        trigger = max(0.0, ln.start_sec - anticipation_sec)
        if trigger > elapsed_sec + 0.04:
            return min(TELEPROMPTER_IDLE_TICK_SEC, trigger - elapsed_sec)
    return TELEPROMPTER_IDLE_TICK_SEC


def _fmt_mmss(seconds: float) -> str:
    total = max(0, int(seconds))
    mins, secs = divmod(total, 60)
    return f"{mins}:{secs:02d}"


def _progress_bar(elapsed: float, duration: float, width: int = 14) -> str:
    if duration <= 0.0:
        return "░" * width
    frac = max(0.0, min(1.0, elapsed / duration))
    filled = round(width * frac)
    return "█" * filled + "░" * (width - filled)


class KaraokeControlView(discord.ui.View):
    """Live VC karaoke controller: pause, pitch/key shift, lyric sync nudge, stop."""

    def __init__(self, cog: Karaoke, guild: discord.Guild) -> None:
        super().__init__(timeout=3600.0)
        self.cog = cog
        self.guild = guild
        self.sync_items()

    def sync_items(self) -> None:
        self.clear_items()
        mixer = self.cog.hub.mixer_for(self.guild.id)
        paused = mixer.music_paused
        state = self.cog.sessions.get(self.guild.id)
        semi = state.pitch_semitones if state is not None else 0

        pause_btn: discord.ui.Button[KaraokeControlView] = discord.ui.Button(
            label="▶️ Resume" if paused else "⏸️ Pause",
            style=(
                discord.ButtonStyle.primary if paused else discord.ButtonStyle.secondary
            ),
            row=0,
        )

        async def on_pause(interaction: discord.Interaction) -> None:
            mixer.toggle_music_pause()
            self.sync_items()
            await self.cog.refresh_controller_interaction(interaction, self.guild)

        pause_btn.callback = on_pause
        self.add_item(pause_btn)

        key_down_btn: discord.ui.Button[KaraokeControlView] = discord.ui.Button(
            label="♭ Key -1",
            style=discord.ButtonStyle.secondary,
            disabled=(semi <= MIN_PITCH_SEMITONES),
            row=0,
        )

        async def on_key_down(interaction: discord.Interaction) -> None:
            await interaction.response.defer()
            await self.cog.adjust_pitch_live(self.guild, delta=-1)

        key_down_btn.callback = on_key_down
        self.add_item(key_down_btn)

        key_up_btn: discord.ui.Button[KaraokeControlView] = discord.ui.Button(
            label="♯ Key +1",
            style=discord.ButtonStyle.secondary,
            disabled=(semi >= MAX_PITCH_SEMITONES),
            row=0,
        )

        async def on_key_up(interaction: discord.Interaction) -> None:
            await interaction.response.defer()
            await self.cog.adjust_pitch_live(self.guild, delta=+1)

        key_up_btn.callback = on_key_up
        self.add_item(key_up_btn)

        stop_btn: discord.ui.Button[KaraokeControlView] = discord.ui.Button(
            label="⏹️ Stop",
            style=discord.ButtonStyle.danger,
            row=0,
        )

        async def on_stop(interaction: discord.Interaction) -> None:
            self.cog.stop_guild(self.guild.id)
            with contextlib.suppress(discord.HTTPException):
                await interaction.response.edit_message(
                    content="🎤 Karaoke session stopped.", view=None
                )

        stop_btn.callback = on_stop
        self.add_item(stop_btn)

        sync_back_btn: discord.ui.Button[KaraokeControlView] = discord.ui.Button(
            label="⏪ Sync -0.25s",
            style=discord.ButtonStyle.secondary,
            row=1,
        )

        async def on_sync_back(interaction: discord.Interaction) -> None:
            self.cog.nudge_lyric_offset(self.guild.id, -SYNC_NUDGE_STEP_SEC)
            await self.cog.refresh_controller_interaction(interaction, self.guild)

        sync_back_btn.callback = on_sync_back
        self.add_item(sync_back_btn)

        sync_fwd_btn: discord.ui.Button[KaraokeControlView] = discord.ui.Button(
            label="⏩ Sync +0.25s",
            style=discord.ButtonStyle.secondary,
            row=1,
        )

        async def on_sync_fwd(interaction: discord.Interaction) -> None:
            self.cog.nudge_lyric_offset(self.guild.id, +SYNC_NUDGE_STEP_SEC)
            await self.cog.refresh_controller_interaction(interaction, self.guild)

        sync_fwd_btn.callback = on_sync_fwd
        self.add_item(sync_fwd_btn)

    @override
    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        return can_post(interaction.channel)


class KaraokeTextView(discord.ui.View):
    """Controls for a karaoke session in a regular text channel."""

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

        key_down_btn: discord.ui.Button[KaraokeTextView] = discord.ui.Button(
            label="♭ Key -1",
            style=discord.ButtonStyle.secondary,
        )

        async def on_key_down(interaction: discord.Interaction) -> None:
            await interaction.response.defer()
            err = await self.cog.rerender_text_session_pitch(
                self.session_key, delta=-1, channel=interaction.channel
            )
            if err:
                await interaction.followup.send(err, ephemeral=True)

        key_down_btn.callback = on_key_down
        self.add_item(key_down_btn)

        key_up_btn: discord.ui.Button[KaraokeTextView] = discord.ui.Button(
            label="♯ Key +1",
            style=discord.ButtonStyle.secondary,
        )

        async def on_key_up(interaction: discord.Interaction) -> None:
            await interaction.response.defer()
            err = await self.cog.rerender_text_session_pitch(
                self.session_key, delta=+1, channel=interaction.channel
            )
            if err:
                await interaction.followup.send(err, ephemeral=True)

        key_up_btn.callback = on_key_up
        self.add_item(key_up_btn)

        stop_btn: discord.ui.Button[KaraokeTextView] = discord.ui.Button(
            label="⏹️ Clear",
            style=discord.ButtonStyle.danger,
        )

        async def on_clear(interaction: discord.Interaction) -> None:
            self.cog.stop_guild(self.session_key)
            with contextlib.suppress(discord.HTTPException):
                await interaction.response.edit_message(
                    content="🎤 Karaoke session cleared.", view=None
                )

        stop_btn.callback = on_clear
        self.add_item(stop_btn)

    @override
    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        return can_post(interaction.channel)


class Karaoke(commands.Cog):
    """Synced karaoke with key/pitch control, lyric pitch guides, and inline MP4."""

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
        self._explicit_beam_server = beam_server is not None
        self.beam_server = beam_server
        self.sessions: dict[int, GuildKaraokeState] = {}

    async def shutdown(self) -> None:
        for gid in list(self.sessions):
            self.stop_guild(gid)
        if self.beam_server is not None:
            await self.beam_server.stop()

    def _public_beam_url(self, session_key: int) -> str:
        """Return a browser stage URL ONLY if explicitly configured publicly."""
        if self.beam_server is None:
            return ""
        if (
            self._explicit_beam_server
            or os.environ.get("KARAOKE_STAGE_PUBLIC_URL", "").strip()
        ):
            return self.beam_server.url_for(session_key) or ""
        return ""

    async def _ensure_optional_beam_server(self) -> KaraokeBeamServer | None:
        """Start the optional web stage ONLY when a public URL or server is given."""
        if self.beam_server is None:
            if not os.environ.get("KARAOKE_STAGE_PUBLIC_URL", "").strip():
                return None
            self.beam_server = KaraokeBeamServer()
        if not self.beam_server.is_running:
            with contextlib.suppress(OSError):
                await self.beam_server.start()
        return self.beam_server if self.beam_server.is_running else None

    def nudge_lyric_offset(self, session_key: int, delta_sec: float) -> float | None:
        state = self.sessions.get(session_key)
        if state is None:
            return None
        state.lyric_offset_sec = round(
            max(-15.0, min(15.0, state.lyric_offset_sec + delta_sec)), 2
        )
        state.teleprompter_wake.set()
        return state.lyric_offset_sec

    async def adjust_pitch_live(
        self,
        guild: discord.Guild,
        *,
        delta: int | None = None,
        target: int | None = None,
    ) -> str | None:
        """Transpose the active VC karaoke track without losing playback position."""
        state = self.sessions.get(guild.id)
        if state is None:
            return "No active karaoke session."
        new_semi = _clamp_semitones(
            target if target is not None else state.pitch_semitones + (delta or 0)
        )
        if new_semi == state.pitch_semitones:
            return None

        mixer = self.hub.mixer_for(guild.id)
        was_paused = mixer.music_paused
        cur_elapsed = state.elapsed_seconds(mixer)
        start_frame = max(0, round(cur_elapsed / 0.02))

        shifted_wav = await asyncio.to_thread(
            pitch_shift_wav_ffmpeg, state.analysis.instrumental_wav, new_semi
        )
        if self.sessions.get(guild.id) is not state:
            return None

        state.pitch_semitones = new_semi
        state.active_wav = shifted_wav
        state.seek_base_sec = start_frame * 0.02

        vc = guild_voice_client(guild)
        if vc is not None and vc.is_connected() and state.mode == "vc":
            loop = asyncio.get_running_loop()
            done_event = asyncio.Event()
            state.done_event = done_event
            source = PCM48AudioSource(shifted_wav, start_frame=start_frame)
            self.hub.play_music(
                guild.id,
                vc,
                source,
                on_done=lambda: loop.call_soon_threadsafe(done_event.set),
            )
            if was_paused:
                mixer.set_music_paused(paused=True)

        if isinstance(state.controller_view, KaraokeControlView):
            state.controller_view.sync_items()
        state.teleprompter_wake.set()
        if state.controller_msg is not None:
            with contextlib.suppress(discord.HTTPException):
                await state.controller_msg.edit(
                    content=self._render_teleprompter_text(state, mixer),
                    view=state.controller_view,
                    allowed_mentions=ui.NONE,
                )
        return None

    async def rerender_text_session_pitch(
        self,
        session_key: int,
        *,
        delta: int | None = None,
        target: int | None = None,
        channel: Any = None,
    ) -> str | None:
        """Re-pitch a text-channel karaoke session and upload a fresh inline MP4."""
        state = self.sessions.get(session_key)
        if state is None:
            return "That karaoke session is no longer active."
        new_semi = _clamp_semitones(
            target if target is not None else state.pitch_semitones + (delta or 0)
        )
        if new_semi == state.pitch_semitones:
            return None

        if state.controller_msg is not None:
            with contextlib.suppress(discord.HTTPException):
                await state.controller_msg.edit(
                    content=(
                        f"🎹 Transposing **{state.title}** to "
                        f"**{format_pitch_shift(new_semi)}**…"
                    ),
                    view=state.controller_view,
                    allowed_mentions=ui.NONE,
                )

        shifted_wav = await asyncio.to_thread(
            pitch_shift_wav_ffmpeg, state.analysis.instrumental_wav, new_semi
        )
        state.pitch_semitones = new_semi
        state.active_wav = shifted_wav
        media_bytes, media_ext = await self._render_text_media(state)

        if state.controller_msg is not None:
            with contextlib.suppress(discord.HTTPException):
                await state.controller_msg.edit(
                    content=self._render_text_mode_card(state, media_kind=media_ext),
                    view=state.controller_view,
                    allowed_mentions=ui.NONE,
                )
        if channel is not None and len(media_bytes) <= DISCORD_MAX_UPLOAD_BYTES:
            safe_name = (
                re.sub(r"[^a-zA-Z0-9_-]+", "_", state.title).strip("_")[:40]
                or "karaoke"
            )
            key_tag = f"_key{new_semi:+d}" if new_semi != 0 else ""
            with contextlib.suppress(discord.HTTPException):
                await channel.send(
                    file=discord.File(
                        io.BytesIO(media_bytes),
                        filename=f"{safe_name}{key_tag}_karaoke.{media_ext}",
                    ),
                    allowed_mentions=ui.NONE,
                )
        return None

    async def _render_text_media(self, state: GuildKaraokeState) -> tuple[bytes, str]:
        pcm48 = await asyncio.to_thread(wav_to_pcm48_stereo, state.active_wav)
        lines = state.effective_lines()
        key_label = format_pitch_shift(state.pitch_semitones)
        label = f"Synced Karaoke · {key_label}"
        try:
            mp4_bytes = await karaoke_video.render_karaoke_mp4(
                pcm48,
                state.title,
                lines,
                singing_label=label,
                f0=state.analysis.f0,
                pitch_shift=state.pitch_semitones,
            )
            if len(mp4_bytes) <= DISCORD_MAX_UPLOAD_BYTES:
                return mp4_bytes, "mp4"
        except Exception:
            log.warning(
                "Karaoke MP4 render failed; falling back to Ogg/Opus",
                exc_info=True,
            )
        return await encode_pcm48_to_ogg(pcm48), "ogg"

    def _render_teleprompter_text(
        self, state: GuildKaraokeState, mixer: VoiceMixer
    ) -> str:
        elapsed = state.elapsed_seconds(mixer)
        dur = state.analysis.duration_sec
        eff_lines = state.effective_lines()
        active_idx, prev_ln, cur_ln, next_lns = teleprompter_window(eff_lines, elapsed)
        status = "⏸️ Paused" if mixer.music_paused else "🎤 Live in VC"
        key_str = f"🎹 {format_pitch_shift(state.pitch_semitones)}"
        sync_str = (
            f" · ⏱️ Sync `{state.lyric_offset_sec:+.2f}s`"
            if abs(state.lyric_offset_sec) >= 0.01
            else ""
        )
        bar = _progress_bar(elapsed, dur)
        lines_out = [
            f"## 🎤 Karaoke · **{state.title}**",
            f"{status} · {key_str}{sync_str}",
            f"`{bar}` `{_fmt_mmss(elapsed)} / {_fmt_mmss(dur)}`",
        ]
        if 0 <= active_idx < len(eff_lines):
            ln = eff_lines[active_idx]
            guide = line_pitch_guide(
                state.analysis.f0,
                max(0.0, ln.start_sec - state.lyric_offset_sec),
                max(0.0, ln.end_sec - state.lyric_offset_sec),
                pitch_shift=state.pitch_semitones,
            )
            if guide:
                lines_out.append(f"`{guide}`")
        if prev_ln:
            lines_out.append(f"-# {prev_ln}")
        if cur_ln:
            lines_out.append(f"> ### ▶ **{cur_ln}**")
        for nxt in next_lns:
            lines_out.append(f"-# Next: {nxt}")
        beam_url = self._public_beam_url(state.guild_id)
        if beam_url:
            lines_out.append(f"📺 Synced web stage: {beam_url}")
        return "\n".join(lines_out)

    def _publish_discord_stage(
        self, state: GuildKaraokeState, mixer: VoiceMixer
    ) -> None:
        if self.stage is None:
            return
        elapsed = state.elapsed_seconds(mixer)
        eff_lines = state.effective_lines()
        _idx, _prev_ln, cur_ln, next_lns = teleprompter_window(eff_lines, elapsed)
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
                "pitch_semitones": state.pitch_semitones,
                "lyric_offset_sec": state.lyric_offset_sec,
                "current_line": cur_ln,
                "next_line": next_lns[0] if next_lns else "",
                "beam_url": self._public_beam_url(state.guild_id),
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
        state.teleprompter_wake.set()
        self._publish_discord_stage(state, mixer)
        text = self._render_teleprompter_text(state, mixer)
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
        if self.beam_server is not None:
            self.beam_server.clear_session(guild_id)
        if state is None:
            return stopped
        state.done_event.set()
        state.teleprompter_wake.set()
        if state.teleprompter_task is not None and not state.teleprompter_task.done():
            state.teleprompter_task.cancel()
        if state.controller_view is not None:
            state.controller_view.stop()
        if state.temp_dir is not None:
            shutil.rmtree(state.temp_dir, ignore_errors=True)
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

    async def _teleprompter_loop(
        self, state: GuildKaraokeState, mixer: VoiceMixer
    ) -> None:
        """Event-driven in-Discord teleprompter synced to VoiceMixer's frame clock."""
        last_edit_mono = 0.0
        last_rendered = ""
        try:
            while not state.done_event.is_set() and mixer.has_music:
                state.teleprompter_wake.clear()
                self._publish_discord_stage(state, mixer)
                text = self._render_teleprompter_text(state, mixer)
                msg = state.controller_msg
                if msg is not None and text != last_rendered:
                    since = time.monotonic() - last_edit_mono
                    if since < TELEPROMPTER_MIN_EDIT_INTERVAL:
                        await asyncio.sleep(TELEPROMPTER_MIN_EDIT_INTERVAL - since)
                        if state.done_event.is_set() or not mixer.has_music:
                            break
                        text = self._render_teleprompter_text(state, mixer)
                    with contextlib.suppress(discord.HTTPException):
                        await msg.edit(
                            content=text,
                            view=state.controller_view,
                            allowed_mentions=ui.NONE,
                        )
                    last_edit_mono = time.monotonic()
                    last_rendered = text

                if mixer.music_paused:
                    wait_sec = TELEPROMPTER_IDLE_TICK_SEC
                else:
                    wait_sec = next_teleprompter_delay(
                        state.effective_lines(), state.elapsed_seconds(mixer)
                    )
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(
                        state.teleprompter_wake.wait(),
                        timeout=max(0.08, wait_sec),
                    )
        except asyncio.CancelledError:
            raise
        finally:
            msg = state.controller_msg
            if msg is not None and self.sessions.get(state.guild_id) is state:
                with contextlib.suppress(discord.HTTPException):
                    await msg.edit(
                        content=f"🎤 Karaoke finished: **{state.title}**.",
                        view=None,
                        allowed_mentions=ui.NONE,
                    )
            if self.sessions.get(state.guild_id) is state:
                self.stop_guild(state.guild_id)

    def _render_text_mode_card(
        self, state: GuildKaraokeState, *, media_kind: str
    ) -> str:
        badge = (
            "🎬 Inline karaoke video ready"
            if media_kind == "mp4"
            else "📻 Karaoke `.ogg` ready"
        )
        eff_lines = state.effective_lines()
        key_str = f"🎹 {format_pitch_shift(state.pitch_semitones)}"
        total_offset_ms = round(
            (state.analysis.alignment_offset_sec + state.lyric_offset_sec) * 1000.0
        )
        preview = [ln.text for ln in eff_lines[:3]]
        lines_out = [
            f"## 🎤 Karaoke · **{state.title}**",
            f"{badge} · {key_str} · `{len(eff_lines)}` synced lines "
            f"(align `{total_offset_ms:+d} ms`)",
        ]
        if preview:
            more = (
                f"\n-# … +{len(eff_lines) - 3} more synced lines"
                if len(eff_lines) > 3
                else ""
            )
            lines_out.append("> " + "\n> ".join(preview) + more)
        beam_url = self._public_beam_url(state.guild_id)
        if beam_url:
            lines_out.append(f"📺 Synced web stage: {beam_url}")
        lines_out.append(
            "-# Sing along inline below, transpose with **♭ Key -1 / ♯ Key +1**, "
            "or join a VC and click **Play Live in VC**."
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
        mixer.set_karaoke_mode(True, backing_gain=1.0)
        mixer.set_karaoke_muted(True)

        eff_lines = state.effective_lines()
        beam = await self._ensure_optional_beam_server()
        if beam is not None:
            beam.set_session(
                KaraokeBeamSession.from_lines(
                    guild_id=guild.id,
                    track_id=state.track_id,
                    title=state.title,
                    duration_sec=state.analysis.duration_sec,
                    lines=eff_lines,
                    karaoke_muted=True,
                    backend=state.analysis.backend,
                    alignment_offset_sec=(
                        state.analysis.alignment_offset_sec + state.lyric_offset_sec
                    ),
                    mode="vc",
                    audio_ogg=None,
                )
            )

        loop = asyncio.get_running_loop()

        def _on_clock(snap: MixerClockSnapshot) -> None:
            if beam is not None:
                beam.update_clock(guild.id, snap)
            if snap.paused != mixer.music_paused or not snap.has_music:
                loop.call_soon_threadsafe(state.teleprompter_wake.set)

        mixer.set_clock_callback(_on_clock)

        done_event = asyncio.Event()
        state.done_event = done_event
        state.mode = "vc"
        state.seek_base_sec = 0.0
        source = PCM48AudioSource(state.active_wav)
        self.hub.play_music(
            guild.id,
            vc,
            source,
            on_done=lambda: loop.call_soon_threadsafe(done_event.set),
        )

        if state.controller_view is not None:
            state.controller_view.stop()
        view = KaraokeControlView(self, guild)
        state.controller_view = view
        if controller_msg is not None:
            state.controller_msg = controller_msg
        state.teleprompter_task = asyncio.create_task(
            self._teleprompter_loop(state, mixer)
        )
        self._publish_discord_stage(state, mixer)
        if controller_msg is not None:
            with contextlib.suppress(discord.HTTPException):
                await controller_msg.edit(
                    content=self._render_teleprompter_text(state, mixer),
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
        parts = stripped.split()
        if low in ("stop", "end", "off"):
            if self.stop_guild(session_key):
                await ctx.reply("⏹️ Karaoke stopped.", allowed_mentions=ui.NONE)
            else:
                await ctx.reply(
                    "No karaoke session is running.", allowed_mentions=ui.NONE
                )
            return
        if low in ("pause", "resume"):
            state = self.sessions.get(session_key)
            if guild is None or state is None:
                await ctx.reply(
                    "No live VC karaoke session is running.", allowed_mentions=ui.NONE
                )
                return
            mixer = self.hub.mixer_for(guild.id)
            mixer.set_music_paused(paused=(low == "pause"))
            state.teleprompter_wake.set()
            await ctx.reply(
                "⏸️ Karaoke paused." if low == "pause" else "▶️ Karaoke resumed.",
                allowed_mentions=ui.NONE,
            )
            return
        if len(parts) == 2 and parts[0].casefold() in ("pitch", "key", "transpose"):
            state = self.sessions.get(session_key)
            if state is None:
                await ctx.reply("No active karaoke session.", allowed_mentions=ui.NONE)
                return
            try:
                target_semi = _clamp_semitones(round(float(parts[1])))
            except ValueError:
                await ctx.reply(
                    "Usage: `?karaoke key <semitones>` "
                    "(e.g. `?karaoke key -2` or `+3`).",
                    allowed_mentions=ui.NONE,
                )
                return
            if state.mode == "vc" and guild is not None:
                await self.adjust_pitch_live(guild, target=target_semi)
                await ctx.reply(
                    f"🎹 Transposed to **{format_pitch_shift(target_semi)}**.",
                    allowed_mentions=ui.NONE,
                )
            else:
                await self.rerender_text_session_pitch(
                    session_key, target=target_semi, channel=ctx.channel
                )
            return
        if len(parts) == 2 and parts[0].casefold() in ("offset", "sync"):
            state = self.sessions.get(session_key)
            if state is None:
                await ctx.reply("No active karaoke session.", allowed_mentions=ui.NONE)
                return
            try:
                new_off = max(-15.0, min(15.0, float(parts[1])))
            except ValueError:
                await ctx.reply(
                    "Usage: `?karaoke sync <seconds>` (e.g. `?karaoke sync -0.5`).",
                    allowed_mentions=ui.NONE,
                )
                return
            state.lyric_offset_sec = round(new_off, 2)
            state.teleprompter_wake.set()
            await ctx.reply(
                f"⏱️ Lyric sync offset set to `{state.lyric_offset_sec:+.2f}s`.",
                allowed_mentions=ui.NONE,
            )
            return

        parsed = parse_karaoke_args(stripped)
        if not parsed.query:
            await ctx.reply(
                "Usage: `?karaoke <song or URL> [--pitch -12..+12] [--offset <sec>] "
                "[--text] [--lyrics <text>]` (works in VC with a live teleprompter, "
                "or in any text channel as an inline karaoke `.mp4` video with "
                "melody pitch guides). Live controls: `?karaoke key <-6..+6>`, "
                "`?karaoke sync <sec>`, `?karaoke pause|resume|stop`.",
                allowed_mentions=ui.NONE,
            )
            return

        # Determine VC live mode vs regular text-channel inline video mode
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
            "live VC teleprompter"
            if (vc is not None and vc.is_connected())
            else "inline karaoke video"
        )
        key_hint = format_pitch_shift(parsed.pitch_semitones)
        status_msg = await ctx.reply(
            f"🎤 Preparing **{parsed.query}** ({mode_hint} · {key_hint})…",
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
            active_wav = (
                await asyncio.to_thread(
                    pitch_shift_wav_ffmpeg,
                    analysis.instrumental_wav,
                    parsed.pitch_semitones,
                )
                if parsed.pitch_semitones != 0
                else analysis.instrumental_wav
            )
        except Exception as exc:
            log.warning("Karaoke preparation failed for %r", track.title, exc_info=True)
            await status_msg.edit(
                content=f"⚠️ Karaoke preparation failed: `{exc}`",
                allowed_mentions=ui.NONE,
            )
            shutil.rmtree(temp_dir, ignore_errors=True)
            return

        self.stop_guild(session_key)
        track_id = uuid.uuid4().hex[:12]
        beam = await self._ensure_optional_beam_server()

        # Regular text-channel mode: render inline-playable ASS karaoke .mp4 video!
        if guild is None or vc is None or not vc.is_connected():
            state = GuildKaraokeState(
                guild_id=session_key,
                track_id=track_id,
                title=track.title,
                analysis=analysis,
                done_event=asyncio.Event(),
                pitch_semitones=parsed.pitch_semitones,
                lyric_offset_sec=parsed.lyric_offset_sec,
                active_wav=active_wav,
                mode="text",
                temp_dir=temp_dir,
            )
            with contextlib.suppress(discord.HTTPException):
                await status_msg.edit(
                    content=(
                        f"🎬 Encoding inline karaoke video for **{track.title}**…"
                    ),
                    allowed_mentions=ui.NONE,
                )
            media_bytes, media_ext = await self._render_text_media(state)

            eff_lines = state.effective_lines()
            if beam is not None:
                ogg_for_web = (
                    media_bytes
                    if media_ext == "ogg"
                    else await encode_pcm48_to_ogg(
                        await asyncio.to_thread(wav_to_pcm48_stereo, active_wav)
                    )
                )
                beam.set_session(
                    KaraokeBeamSession.from_lines(
                        guild_id=session_key,
                        track_id=track_id,
                        title=track.title,
                        duration_sec=analysis.duration_sec,
                        lines=eff_lines,
                        karaoke_muted=True,
                        backend=analysis.backend,
                        alignment_offset_sec=(
                            analysis.alignment_offset_sec + parsed.lyric_offset_sec
                        ),
                        mode="text",
                        audio_ogg=ogg_for_web,
                    )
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
                    subtitle=f"{track.title} ({key_hint})",
                    payload={
                        "track": track.title,
                        "elapsed": 0.0,
                        "duration": round(analysis.duration_sec, 1),
                        "paused": True,
                        "pitch_semitones": parsed.pitch_semitones,
                        "lyric_offset_sec": parsed.lyric_offset_sec,
                        "current_line": eff_lines[0].text if eff_lines else "",
                        "next_line": eff_lines[1].text if len(eff_lines) > 1 else "",
                        "beam_url": self._public_beam_url(session_key),
                    },
                )

            await status_msg.edit(
                content=self._render_text_mode_card(state, media_kind=media_ext),
                view=text_view,
                allowed_mentions=ui.NONE,
            )
            if len(media_bytes) <= DISCORD_MAX_UPLOAD_BYTES:
                safe_name = (
                    re.sub(r"[^a-zA-Z0-9_-]+", "_", track.title).strip("_")[:48]
                    or "karaoke"
                )
                await ctx.send(
                    file=discord.File(
                        io.BytesIO(media_bytes),
                        filename=f"{safe_name}_karaoke.{media_ext}",
                    ),
                    allowed_mentions=ui.NONE,
                )
            return

        # Live VC karaoke mode with event-driven in-Discord teleprompter
        mixer = self.hub.mixer_for(guild.id)
        mixer.set_karaoke_mode(True, backing_gain=1.0)
        mixer.set_karaoke_muted(True)

        loop = asyncio.get_running_loop()
        done_event = asyncio.Event()
        state = GuildKaraokeState(
            guild_id=guild.id,
            track_id=track_id,
            title=track.title,
            analysis=analysis,
            done_event=done_event,
            pitch_semitones=parsed.pitch_semitones,
            lyric_offset_sec=parsed.lyric_offset_sec,
            active_wav=active_wav,
            mode="vc",
            temp_dir=temp_dir,
        )

        eff_lines = state.effective_lines()
        if beam is not None:
            beam.set_session(
                KaraokeBeamSession.from_lines(
                    guild_id=guild.id,
                    track_id=track_id,
                    title=track.title,
                    duration_sec=analysis.duration_sec,
                    lines=eff_lines,
                    karaoke_muted=True,
                    backend=analysis.backend,
                    alignment_offset_sec=(
                        analysis.alignment_offset_sec + parsed.lyric_offset_sec
                    ),
                    mode="vc",
                )
            )

        def _on_clock(snap: MixerClockSnapshot) -> None:
            if beam is not None:
                beam.update_clock(guild.id, snap)
            if not snap.has_music:
                loop.call_soon_threadsafe(state.teleprompter_wake.set)

        mixer.set_clock_callback(_on_clock)

        source = PCM48AudioSource(active_wav)
        self.hub.play_music(
            guild.id,
            vc,
            source,
            on_done=lambda: loop.call_soon_threadsafe(done_event.set),
        )

        self.sessions[guild.id] = state
        view = KaraokeControlView(self, guild)
        state.controller_view = view
        state.controller_msg = status_msg
        self._publish_discord_stage(state, mixer)
        await status_msg.edit(
            content=self._render_teleprompter_text(state, mixer),
            view=view,
            allowed_mentions=ui.NONE,
        )
        state.teleprompter_task = asyncio.create_task(
            self._teleprompter_loop(state, mixer)
        )

    @commands.command(
        name="karaoke",
        aliases=("kar",),
        help=(
            "Start synced karaoke with key/pitch control, melody pitch guides, "
            "inline MP4 lyric video (text channel), or live teleprompter (VC)."
        ),
    )
    async def karaoke_cmd(
        self, ctx: commands.Context[commands.Bot], *, args: str = ""
    ) -> None:
        await self.start_karaoke(ctx, args)
