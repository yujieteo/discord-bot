from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import math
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
from typing import Any, cast, override

import aiohttp
import discord
from discord.ext import commands

from friendbot import karaoke_video, midi_score, music, ui
from friendbot.karaoke_dsp import (
    BACKING_RATE,
    FFMPEG_BIN,
    F0Contour,
    KaraokeTrackAnalysis,
    LyricLine,
    build_analysis_from_stems,
)
from friendbot.karaoke_stage import KaraokeBeamServer, KaraokeBeamSession
from friendbot.karaoke_synth import (
    GeminiKaraokeSynthesizer,
    KaraokePhrase,
    RenderedKaraokeLine,
    SoulXKaraokeSynthesizer,
    WavSynthesizer,
    group_lyric_phrases,
    synthesize_karaoke_line,
    synthesize_karaoke_phrase_gemini,
    synthesize_karaoke_phrase_soulx,
)
from friendbot.karaoke_worker import analyze_track
from friendbot.limits import can_post
from friendbot.personas import Voice
from friendbot.singer_worker import SoulXSingerClient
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
LOOKAHEAD_SECONDS = 12.0
SOULX_LOOKAHEAD_SECONDS = 40.0
PREBUFFER_PHRASES = 2
TELEPROMPTER_ANTICIPATION_SEC = 0.22
TELEPROMPTER_MIN_EDIT_INTERVAL = 1.25
TELEPROMPTER_IDLE_TICK_SEC = 4.0
DISCORD_MAX_UPLOAD_BYTES = 24 * 1024 * 1024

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
    use_local_kokoro: bool = False
    use_gemini_flag: bool = False
    voice_key: str = ""
    inline_lyrics: str = ""


def parse_karaoke_args(raw: str) -> KaraokeArgs:
    """Parse `?karaoke <query>` flags (`--backing-only`, `--text`, `--local`, etc.)."""
    text = raw.strip()
    inline_lyrics = ""
    lyrics_split = re.split(r"\s+--lyrics\s+", text, maxsplit=1)
    if len(lyrics_split) == 2:
        text, inline_lyrics = lyrics_split[0].strip(), lyrics_split[1].strip()

    tokens = text.split()
    backing_only = False
    text_only = False
    use_local_kokoro = False
    use_gemini_flag = False
    voice_key = ""
    query_tokens: list[str] = []
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        low = tok.casefold()
        if low in ("--backing-only", "--instrumental", "--no-sing"):
            backing_only = True
            idx += 1
        elif low in ("--text", "--note", "--video", "--mp4"):
            text_only = True
            idx += 1
        elif low in ("--local", "--kokoro"):
            use_local_kokoro = True
            idx += 1
        elif low == "--gemini":
            use_gemini_flag = True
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
        use_local_kokoro=use_local_kokoro,
        use_gemini_flag=use_gemini_flag,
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


def mix_offline_karaoke_pcm48(
    instrumental_wav: bytes,
    rendered_clips: list[RenderedKaraokeLine],
    *,
    muted: bool = False,
) -> bytes:
    """Mix instrumental backing + frame-locked karaoke vocals offline to 48 kHz PCM."""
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


async def encode_pcm48_to_ogg(pcm48: bytes) -> bytes:
    """Encode 48 kHz stereo PCM16 to broadcast Ogg/Opus."""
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


async def render_offline_karaoke_ogg(
    instrumental_wav: bytes,
    rendered_clips: list[RenderedKaraokeLine],
    *,
    muted: bool = False,
) -> bytes:
    """Mix instrumental + frame-locked karaoke vocals offline and encode to Ogg/Opus."""
    pcm48 = await asyncio.to_thread(
        mix_offline_karaoke_pcm48, instrumental_wav, rendered_clips, muted=muted
    )
    return await encode_pcm48_to_ogg(pcm48)


DEFAULT_KARAOKE_VOICE = PRESETS[0].voice


@dataclass
class GuildKaraokeState:
    guild_id: int
    track_id: str
    title: str
    analysis: KaraokeTrackAnalysis
    phrases: tuple[KaraokePhrase, ...]
    backing_only: bool
    done_event: asyncio.Event
    voice: Voice = field(default_factory=lambda: DEFAULT_KARAOKE_VOICE)
    vocal_engine: str = "soulx"
    soulx_pitch_shift: int = 0
    mode: str = "vc"
    rendered_clips: list[RenderedKaraokeLine] = field(default_factory=list)
    teleprompter_wake: asyncio.Event = field(default_factory=asyncio.Event)
    synth_task: asyncio.Task[None] | None = None
    teleprompter_task: asyncio.Task[None] | None = None
    controller_msg: discord.Message | None = None
    controller_view: discord.ui.View | None = None
    temp_dir: Path | None = None
    started_at: float = field(default_factory=time.monotonic)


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
    lines: tuple[LyricLine, ...],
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
            style=(
                discord.ButtonStyle.primary if paused else discord.ButtonStyle.secondary
            ),
        )

        async def on_pause(interaction: discord.Interaction) -> None:
            mixer.toggle_music_pause()
            self.sync_items()
            await self.cog.refresh_controller_interaction(interaction, self.guild)

        pause_btn.callback = on_pause
        self.add_item(pause_btn)

        sing_btn: discord.ui.Button[KaraokeControlView] = discord.ui.Button(
            label="🔇 Capyslop: OFF" if muted else "🎤 Capyslop: ON",
            style=(
                discord.ButtonStyle.secondary if muted else discord.ButtonStyle.success
            ),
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


_ADLIB_WORDS = frozenset(
    {
        "yeah",
        "yea",
        "yes",
        "oh",
        "ooh",
        "oooh",
        "ah",
        "aah",
        "uh",
        "hey",
        "mm",
        "mmm",
        "hmm",
        "woah",
        "whoa",
        "la",
        "na",
        "da",
        "ayy",
        "aye",
    }
)


def _is_short_adlib(text: str) -> bool:
    words = [re.sub(r"[^a-zA-Z']", "", w).casefold() for w in text.split()]
    words = [w for w in words if w]
    return len(words) <= 1 and (not words or words[0] in _ADLIB_WORDS)


class Karaoke(commands.Cog):
    """Synced karaoke: Gemini singing, inline MP4 video, and Discord teleprompter."""

    def __init__(
        self,
        tts: TTS,
        hub: GuildAudioHub,
        *,
        stage: VCStageHub | None = None,
        beam_server: KaraokeBeamServer | None = None,
        singer: SoulXSingerClient | None = None,
    ) -> None:
        super().__init__()
        self.tts = tts
        self.hub = hub
        self.stage = stage
        self._explicit_beam_server = beam_server is not None
        self.beam_server = beam_server
        self.singer = singer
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

    def _gemini_singer(self) -> GeminiKaraokeSynthesizer | None:
        gem = getattr(self.tts, "gemini", None)
        if gem is None:
            return None
        avail = getattr(gem, "available", None)
        if callable(avail) and avail():
            return cast(GeminiKaraokeSynthesizer, gem)
        return None

    def _soulx_singer(self) -> SoulXSingerClient | None:
        cand = (
            self.singer
            if self.singer is not None
            else getattr(self.tts, "singer", None)
        )
        if cand is None:
            return None
        avail = getattr(cand, "available", None)
        if callable(avail) and avail():
            return cast(SoulXSingerClient, cand)
        return None

    async def _synthesize_phrase(
        self,
        phrase: KaraokePhrase,
        analysis: KaraokeTrackAnalysis,
        voice: Voice,
        *,
        vocal_engine: str,
        soulx_pitch_shift: int = 0,
    ) -> list[RenderedKaraokeLine]:
        """Render one musical phrase via SoulX-Singer MIDI, Gemini Live, or Kokoro."""
        if vocal_engine == "soulx":
            singer = self._soulx_singer()
            if singer is not None:
                try:
                    clip = await synthesize_karaoke_phrase_soulx(
                        cast(SoulXKaraokeSynthesizer, singer),
                        phrase,
                        analysis.f0,
                        analysis.rosvot_notes,
                        voice_key="zh" if voice.name.startswith("z") else "en",
                        pitch_shift=soulx_pitch_shift,
                        octave_lock=True,
                    )
                    return [clip] if clip is not None else []
                except Exception:
                    log.warning(
                        "SoulX-Singer karaoke phrase %d failed",
                        phrase.phrase_index,
                        exc_info=True,
                    )
                    return []
        if vocal_engine == "gemini":
            if _is_short_adlib(phrase.spoken_text):
                return []
            gem = self._gemini_singer()
            if gem is not None:
                try:
                    clip = await synthesize_karaoke_phrase_gemini(
                        gem,
                        phrase,
                        analysis.vocal_stem_wav,
                        voice,
                    )
                    return [clip]
                except Exception:
                    log.warning(
                        "Gemini karaoke phrase %d skipped after error",
                        phrase.phrase_index,
                        exc_info=True,
                    )
                    return []
        rendered: list[RenderedKaraokeLine] = []
        for idx, ln in enumerate(phrase.lines):
            clip = await synthesize_karaoke_line(
                self._wav_worker(),
                ln,
                analysis.f0,
                voice,
                line_index=phrase.phrase_index * 10 + idx,
            )
            rendered.append(clip)
        return rendered

    def _render_teleprompter_text(
        self, state: GuildKaraokeState, mixer: VoiceMixer
    ) -> str:
        elapsed = mixer.music_elapsed_seconds
        dur = state.analysis.duration_sec
        _idx, prev_ln, cur_ln, next_lns = teleprompter_window(
            state.analysis.lines, elapsed
        )
        status = "⏸️ Paused" if mixer.music_paused else "🎤 Live in VC"
        if mixer.karaoke_muted:
            vocal = "🔇 Backing only"
        elif state.vocal_engine == "soulx":
            vocal = "🎹 Capyslop singing (SoulX-Singer MIDI)"
        elif state.vocal_engine == "gemini":
            vocal = "✨ Capyslop singing (Gemini Live)"
        else:
            vocal = "🦫 Capyslop singing (local)"
        bar = _progress_bar(elapsed, dur)
        lines_out = [
            f"## 🎤 Karaoke · **{state.title}**",
            f"{status} · {vocal}",
            f"`{bar}` `{_fmt_mmss(elapsed)} / {_fmt_mmss(dur)}`",
        ]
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
        elapsed = mixer.music_elapsed_seconds
        _idx, _prev_ln, cur_ln, next_lns = teleprompter_window(
            state.analysis.lines, elapsed
        )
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
        if state.synth_task is not None and not state.synth_task.done():
            state.synth_task.cancel()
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

    async def _lookahead_synth_loop(
        self,
        state: GuildKaraokeState,
        mixer: VoiceMixer,
        voice: Voice,
        start_phrase_index: int,
    ) -> None:
        phrases = state.phrases
        lookahead = (
            SOULX_LOOKAHEAD_SECONDS
            if state.vocal_engine == "soulx"
            else LOOKAHEAD_SECONDS
        )
        for idx in range(start_phrase_index, len(phrases)):
            phrase = phrases[idx]
            while (
                not state.done_event.is_set()
                and mixer.has_music
                and (phrase.start_sec - mixer.music_elapsed_seconds) > lookahead
            ):
                await asyncio.sleep(0.25)
            if state.done_event.is_set() or not mixer.has_music:
                return
            if mixer.music_elapsed_seconds > phrase.end_sec:
                continue
            try:
                clips = await self._synthesize_phrase(
                    phrase,
                    state.analysis,
                    voice,
                    vocal_engine=state.vocal_engine,
                    soulx_pitch_shift=state.soulx_pitch_shift,
                )
                for clip in clips:
                    state.rendered_clips.append(clip)
                    mixer.schedule_karaoke_clip(clip.start_frame, clip.pcm48_stereo)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.warning(
                    "Karaoke phrase %d synthesis failed (%r)",
                    idx,
                    phrase.text,
                    exc_info=True,
                )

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
                        state.analysis.lines, mixer.music_elapsed_seconds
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
        if state.backing_only:
            vocal = "🔇 Backing only"
        elif state.vocal_engine == "soulx":
            vocal = "🎹 Capyslop singing (SoulX-Singer MIDI)"
        elif state.vocal_engine == "gemini":
            vocal = "✨ Capyslop singing (Gemini Live)"
        else:
            vocal = "🦫 Capyslop singing (local)"
        badge = (
            "🎬 Inline karaoke video ready"
            if media_kind == "mp4"
            else "📻 Karaoke `.ogg` mix ready"
        )
        offset_ms = round(state.analysis.alignment_offset_sec * 1000.0)
        preview = [ln.text for ln in state.analysis.lines[:3]]
        lines_out = [
            f"## 🎤 Karaoke · **{state.title}**",
            f"{badge} · {vocal} · align `{offset_ms:+d} ms`",
        ]
        if preview:
            more = (
                f"\n-# … +{len(state.analysis.lines) - 3} more aligned lines"
                if len(state.analysis.lines) > 3
                else ""
            )
            lines_out.append("> " + "\n> ".join(preview) + more)
        beam_url = self._public_beam_url(state.guild_id)
        if beam_url:
            lines_out.append(f"📺 Synced web stage: {beam_url}")
        lines_out.append(
            "-# Watch and sing right inline below, or join a VC and click "
            "**Play Live in VC**."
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

        beam = await self._ensure_optional_beam_server()
        if beam is not None:
            beam.set_session(
                KaraokeBeamSession.from_lines(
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
        source = PCM48AudioSource(state.analysis.instrumental_wav)
        self.hub.play_music(
            guild.id,
            vc,
            source,
            on_done=lambda: loop.call_soon_threadsafe(done_event.set),
        )
        if not state.rendered_clips and not state.backing_only:
            state.synth_task = asyncio.create_task(
                self._lookahead_synth_loop(
                    state,
                    mixer,
                    state.voice,
                    0,
                )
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
        if low in ("mute", "unmute", "toggle"):
            state = self.sessions.get(session_key)
            if guild is None or state is None:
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
            state.teleprompter_wake.set()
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
                "Usage: `?karaoke <song or URL> [--backing-only] [--text] [--local] "
                "[--voice <name>] [--lyrics <text>]` (works in VC with a live Discord "
                "teleprompter, or in any text channel as an inline karaoke `.mp4` "
                "video). Control with `?karaoke pause|resume|mute|stop`.",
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

        soulx_singer = self._soulx_singer()
        use_soulx = (
            not parsed.use_local_kokoro
            and not parsed.use_gemini_flag
            and soulx_singer is not None
        )
        use_gemini = (
            not use_soulx
            and not parsed.use_local_kokoro
            and self._gemini_singer() is not None
        )
        vocal_engine = "soulx" if use_soulx else ("gemini" if use_gemini else "kokoro")
        mode_hint = (
            "live VC teleprompter"
            if (vc is not None and vc.is_connected())
            else "inline karaoke video"
        )
        singer_hint = (
            "backing-only"
            if parsed.backing_only
            else (
                "SoulX-Singer MIDI singing"
                if use_soulx
                else ("Gemini Live singing" if use_gemini else "local singing")
            )
        )
        status_msg = await ctx.reply(
            f"🎤 Preparing **{parsed.query}** ({mode_hint} · {singer_hint})…",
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
            analysis: KaraokeTrackAnalysis | None = None
            if soulx_singer is not None and not parsed.use_local_kokoro:
                with contextlib.suppress(discord.HTTPException):
                    await status_msg.edit(
                        content=(
                            f"🎤 Transcribing melody & MIDI for **{track.title}**…"
                        ),
                        allowed_mentions=ui.NONE,
                    )
                try:
                    lang = midi_score.detect_score_language(lyrics_raw)
                    prep = await soulx_singer.preprocess_karaoke(
                        audio_path,
                        temp_dir / "soulx_prep",
                        language=lang,
                        transcribe_notes=True,
                    )
                    vocal_wav = await asyncio.to_thread(prep.vocal_path.read_bytes)
                    inst_wav = await asyncio.to_thread(
                        prep.instrumental_path.read_bytes
                    )
                    contour = F0Contour(
                        hop_sec=prep.f0_hop_sec, hz=prep.f0_hz, rate=24000
                    )
                    analysis = await asyncio.to_thread(
                        build_analysis_from_stems,
                        vocal_wav,
                        inst_wav,
                        prep.duration_sec,
                        lyrics_raw,
                        f0=contour,
                        rosvot_notes=prep.rosvot_notes,
                        backend=prep.backend,
                    )
                except Exception:
                    log.warning(
                        "SoulX preprocessing failed for %r; falling back to DSP",
                        track.title,
                        exc_info=True,
                    )
            if analysis is None:
                analysis = await analyze_track(audio_path, lyrics_raw)
        except Exception as exc:
            log.warning("Karaoke preparation failed for %r", track.title, exc_info=True)
            await status_msg.edit(
                content=f"⚠️ Karaoke preparation failed: `{exc}`",
                allowed_mentions=ui.NONE,
            )
            shutil.rmtree(temp_dir, ignore_errors=True)
            return

        self.stop_guild(session_key)
        voice = self._resolve_voice(session_key, ctx.author.id, parsed.voice_key)
        if use_soulx:
            # Batch 15-18 s musical sections for SoulX-Singer (3x fewer calls on CPU)
            phrases = group_lyric_phrases(
                analysis.lines,
                max_gap_sec=2.0,
                max_phrase_sec=18.0,
                max_lines=6,
            )
        else:
            phrases = group_lyric_phrases(analysis.lines)
        # Song-level integer-octave harmonic key lock (no mid-song octave jumps)
        song_pitches = sorted(p for _, _, p in analysis.rosvot_notes if p > 0)
        if not song_pitches and analysis.f0.hz:
            med_hz = analysis.f0.median_voiced_hz()
            if med_hz >= 70.0:
                song_pitches = [round(69.0 + 12.0 * math.log2(med_hz / 440.0))]
        song_pitch_shift = (
            midi_score.compute_octave_shift(song_pitches, 65.0) if song_pitches else 0
        )
        track_id = uuid.uuid4().hex[:12]
        beam = await self._ensure_optional_beam_server()

        # Regular text-channel mode: render inline-playable ASS karaoke .mp4 video!
        if guild is None or vc is None or not vc.is_connected():
            rendered_all: list[RenderedKaraokeLine] = []
            if not parsed.backing_only:
                total_p = len(phrases)
                last_progress_edit = 0.0
                for idx, phrase in enumerate(phrases):
                    now_m = time.monotonic()
                    if total_p > 1 and (idx == 0 or now_m - last_progress_edit >= 2.0):
                        last_progress_edit = now_m
                        with contextlib.suppress(discord.HTTPException):
                            await status_msg.edit(
                                content=(
                                    f"🎹 Rendering vocals **{idx + 1}/{total_p}** "
                                    f"for **{track.title}** ({singer_hint})…"
                                ),
                                allowed_mentions=ui.NONE,
                            )
                    try:
                        clips = await self._synthesize_phrase(
                            phrase,
                            analysis,
                            voice,
                            vocal_engine=vocal_engine,
                            soulx_pitch_shift=song_pitch_shift,
                        )
                        rendered_all.extend(clips)
                    except Exception:
                        log.warning(
                            "Text-channel karaoke phrase %d synth failed",
                            phrase.phrase_index,
                            exc_info=True,
                        )
            with contextlib.suppress(discord.HTTPException):
                await status_msg.edit(
                    content=(
                        f"🎬 Mixing & encoding karaoke video for **{track.title}**…"
                    ),
                    allowed_mentions=ui.NONE,
                )
            try:
                mixed_pcm = await asyncio.to_thread(
                    mix_offline_karaoke_pcm48,
                    analysis.instrumental_wav,
                    rendered_all,
                    muted=parsed.backing_only,
                )
            except Exception as exc:
                await status_msg.edit(
                    content=f"⚠️ Karaoke mix failed: `{exc}`",
                    allowed_mentions=ui.NONE,
                )
                return

            singing_label = (
                "Backing only · sing along!"
                if parsed.backing_only
                else (
                    "Capyslop singing (SoulX-Singer MIDI)"
                    if use_soulx
                    else (
                        "Capyslop singing (Gemini Live)"
                        if use_gemini
                        else "Capyslop singing"
                    )
                )
            )
            media_bytes: bytes
            media_ext: str
            try:
                mp4_bytes = await karaoke_video.render_karaoke_mp4(
                    mixed_pcm,
                    track.title,
                    analysis.lines,
                    singing_label=singing_label,
                )
                if len(mp4_bytes) <= DISCORD_MAX_UPLOAD_BYTES:
                    media_bytes = mp4_bytes
                    media_ext = "mp4"
                else:
                    media_bytes = await encode_pcm48_to_ogg(mixed_pcm)
                    media_ext = "ogg"
            except Exception:
                log.warning(
                    "Karaoke MP4 render failed; falling back to Ogg/Opus",
                    exc_info=True,
                )
                media_bytes = await encode_pcm48_to_ogg(mixed_pcm)
                media_ext = "ogg"

            if beam is not None:
                ogg_for_web = (
                    media_bytes
                    if media_ext == "ogg"
                    else await encode_pcm48_to_ogg(mixed_pcm)
                )
                beam.set_session(
                    KaraokeBeamSession.from_lines(
                        guild_id=session_key,
                        track_id=track_id,
                        title=track.title,
                        duration_sec=analysis.duration_sec,
                        lines=analysis.lines,
                        karaoke_muted=parsed.backing_only,
                        backend=analysis.backend,
                        alignment_offset_sec=analysis.alignment_offset_sec,
                        mode="text",
                        audio_ogg=ogg_for_web,
                    )
                )

            state = GuildKaraokeState(
                guild_id=session_key,
                track_id=track_id,
                title=track.title,
                analysis=analysis,
                phrases=phrases,
                backing_only=parsed.backing_only,
                done_event=asyncio.Event(),
                voice=voice,
                vocal_engine=vocal_engine,
                soulx_pitch_shift=song_pitch_shift,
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
                    subtitle=f"{track.title} (Inline Karaoke Video)",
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
        mixer.set_karaoke_mode(True)
        mixer.set_karaoke_muted(parsed.backing_only)

        pre_target = 1 if use_soulx else PREBUFFER_PHRASES
        pre_count = min(pre_target, len(phrases))
        pre_clips: list[RenderedKaraokeLine] = []
        if not parsed.backing_only:
            for idx in range(pre_count):
                with contextlib.suppress(discord.HTTPException):
                    await status_msg.edit(
                        content=(f"🎹 Rendering opening vocals for **{track.title}**…"),
                        allowed_mentions=ui.NONE,
                    )
                try:
                    clips = await self._synthesize_phrase(
                        phrases[idx],
                        analysis,
                        voice,
                        vocal_engine=vocal_engine,
                        soulx_pitch_shift=song_pitch_shift,
                    )
                    for clip in clips:
                        pre_clips.append(clip)
                        mixer.schedule_karaoke_clip(clip.start_frame, clip.pcm48_stereo)
                except Exception:
                    log.warning(
                        "Initial karaoke phrase %d synth failed", idx, exc_info=True
                    )

        if beam is not None:
            beam.set_session(
                KaraokeBeamSession.from_lines(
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
            )

        loop = asyncio.get_running_loop()
        done_event = asyncio.Event()
        state = GuildKaraokeState(
            guild_id=guild.id,
            track_id=track_id,
            title=track.title,
            analysis=analysis,
            phrases=phrases,
            backing_only=parsed.backing_only,
            done_event=done_event,
            voice=voice,
            vocal_engine=vocal_engine,
            soulx_pitch_shift=song_pitch_shift,
            mode="vc",
            rendered_clips=pre_clips,
            temp_dir=temp_dir,
        )

        def _on_clock(snap: MixerClockSnapshot) -> None:
            if beam is not None:
                beam.update_clock(guild.id, snap)
            if not snap.has_music:
                loop.call_soon_threadsafe(state.teleprompter_wake.set)

        mixer.set_clock_callback(_on_clock)

        source = PCM48AudioSource(analysis.instrumental_wav)
        self.hub.play_music(
            guild.id,
            vc,
            source,
            on_done=lambda: loop.call_soon_threadsafe(done_event.set),
        )

        self.sessions[guild.id] = state
        if not parsed.backing_only and pre_count < len(phrases):
            state.synth_task = asyncio.create_task(
                self._lookahead_synth_loop(state, mixer, voice, pre_count)
            )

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
            "Start synced karaoke with Gemini Live singing, inline MP4 lyric video "
            "(text channel), or live in-Discord teleprompter (VC)."
        ),
    )
    async def karaoke_cmd(
        self, ctx: commands.Context[commands.Bot], *, args: str = ""
    ) -> None:
        await self.start_karaoke(ctx, args)
