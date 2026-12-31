from __future__ import annotations

import asyncio
import contextlib
import io
import re
import time
import wave
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, override

import discord

from friendbot.karaoke_dsp import (
    BACKING_RATE,
    KaraokeTrackAnalysis,
    LyricLine,
    format_pitch_shift,
    format_sync_offset,
    human_melody_cue,
    shift_lyric_lines,
)
from friendbot.karaoke_ir import KaraokeDocument
from friendbot.karaoke_search import KaraokeSearchIndex
from friendbot.music_models import Track
from friendbot.voice_mixer import FRAME_BYTES, VoiceMixer

LRCLIB_SEARCH_URL = "https://lrclib.net/api/search"
LYRICS_HTTP_TIMEOUT = 10.0
DOWNLOAD_TIMEOUT = 45.0
TELEPROMPTER_ANTICIPATION_SEC = 0.22
TELEPROMPTER_MIN_EDIT_INTERVAL = 0.85
TELEPROMPTER_IDLE_TICK_SEC = 4.0
DISCORD_MAX_UPLOAD_BYTES = 24 * 1024 * 1024
MIN_PITCH_SEMITONES = -12
MAX_PITCH_SEMITONES = 12
PITCH_NOTICE_DELETE_AFTER = 10.0
SYNC_NUDGE_STEP_SEC = 0.25
PICKER_TIMEOUT_SEC = 90.0
MAX_KARAOKE_QUEUE = 20

_VTT_TIME_RE = re.compile(
    r"^(?:(\d{2}):)?(\d{2}):(\d{2})\.(\d{3})\s+-->\s+(?:(\d{2}):)?(\d{2}):(\d{2})\.(\d{3})"
)
_TAG_STRIP_RE = re.compile(r"<[^>]+>")

type VoiceChannelTarget = discord.VoiceChannel | discord.StageChannel


class KaraokeTTSProtocol(Protocol):
    async def _connect_channel(
        self, guild: discord.Guild, channel: VoiceChannelTarget
    ) -> discord.VoiceClient | None: ...


class SearchLrclibFn(Protocol):
    def __call__(
        self,
        query: str,
        *,
        duration_sec: int = 0,
        limit: int = 8,
        search_index: KaraokeSearchIndex | None = None,
    ) -> Awaitable[list[LrcCandidate]]: ...


@dataclass(frozen=True, slots=True)
class KaraokeHooks:
    download_stream_to_wav: Callable[[Track, Path], Awaitable[None]]
    analyze_track: Callable[[Path, str], Awaitable[KaraokeTrackAnalysis]]
    pitch_shift_wav_ffmpeg: Callable[[bytes, int], bytes]
    search_lrclib_candidates: SearchLrclibFn
    fetch_lyrics_lrclib: Callable[[str, int], Awaitable[str | None]]
    extract_best_matched_track: Callable[[LrcCandidate, str], Awaitable[Track]]
    extract_track: Callable[[str, str], Awaitable[Track]]
    refresh_track: Callable[[Track], Awaitable[Track]]


@dataclass(frozen=True, slots=True)
class LrcCandidate:
    """A specific studio recording returned by LRCLIB with optional synced lyrics."""

    track_name: str
    artist_name: str
    album_name: str
    duration_sec: int
    synced_lyrics: str
    plain_lyrics: str

    @property
    def has_synced(self) -> bool:
        return bool(self.synced_lyrics)

    @property
    def lyrics_text(self) -> str:
        return self.synced_lyrics or self.plain_lyrics

    @property
    def display_title(self) -> str:
        if self.artist_name:
            return f"{self.artist_name} - {self.track_name}"
        return self.track_name


class PCM48AudioSource(discord.AudioSource):
    """Zero-jitter in-memory 48 kHz stereo PCM16 AudioSource with exact frame seek."""

    def __init__(self, wav_bytes: bytes, *, start_frame: int = 0) -> None:
        self._pcm = b""
        self._offset = 0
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


@dataclass(slots=True)
class KaraokeArgs:
    query: str
    text_only: bool = False
    pitch_semitones: int = 0
    lyric_offset_sec: float = 0.0
    inline_lyrics: str = ""


@dataclass(slots=True)
class QueuedKaraokeTrack:
    title: str
    requester: str
    parsed: KaraokeArgs
    track: Track
    lyrics_raw: str
    chosen_lrc: LrcCandidate | None = None
    channel: discord.abc.Messageable | None = None


@dataclass(slots=True)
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
    doc: KaraokeDocument | None = None
    guild: discord.Guild | None = None
    requester: str = ""
    skip_requested: bool = False
    stop_requested: bool = False
    started_at: float = field(default_factory=time.monotonic)

    def effective_lines(self) -> tuple[LyricLine, ...]:
        if self.doc is not None:
            return self.doc.to_lyric_lines(offset_sec=self.lyric_offset_sec)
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


def clamp_semitones(value: int) -> int:
    return max(MIN_PITCH_SEMITONES, min(MAX_PITCH_SEMITONES, value))


def format_pitch_actor(actor: object) -> str:
    mention = getattr(actor, "mention", None)
    if isinstance(mention, str) and mention:
        return mention
    name = getattr(actor, "display_name", None) or getattr(actor, "name", None)
    if isinstance(name, str) and name:
        return f"**{name}**"
    if isinstance(actor, str) and actor.strip():
        return f"**{actor.strip()}**"
    return ""


def format_pitch_change_notice(actor: object, old_semi: int, new_semi: int) -> str:
    who = format_pitch_actor(actor)
    label = format_pitch_shift(new_semi)
    if new_semi == 0:
        if who:
            return f"🎹 {who} reset pitch to **{label}**."
        return f"🎹 Pitch reset to **{label}**."
    emoji = "🔼" if new_semi > old_semi else "🔽"
    verb = "raised" if new_semi > old_semi else "lowered"
    if who:
        return f"{emoji} {who} {verb} pitch to **{label}** (`{new_semi:+d}`)."
    return f"{emoji} Pitch {verb} to **{label}** (`{new_semi:+d}`)."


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
            idx += 1
        elif low in ("--pitch", "--key", "--transpose") and idx + 1 < len(tokens):
            with contextlib.suppress(ValueError):
                pitch_semitones = clamp_semitones(round(float(tokens[idx + 1])))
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


def _format_vtt_match(match: re.Match[str]) -> str:
    hrs = int(match.group(1) or 0)
    mins = hrs * 60 + int(match.group(2))
    secs = int(match.group(3))
    cs = int(match.group(4)) // 10
    return f"{mins:02d}:{secs:02d}.{cs:02d}"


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
        match = _VTT_TIME_RE.match(line)
        if match:
            _flush()
            cur_ts = _format_vtt_match(match)
            continue
        if cur_ts is not None and not line.isdigit():
            buf.append(line)
    _flush()
    return "\n".join(out)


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


def fmt_mmss(seconds: float) -> str:
    total = max(0, int(seconds))
    mins, secs = divmod(total, 60)
    return f"{mins}:{secs:02d}"


def progress_bar(elapsed: float, duration: float, width: int = 14) -> str:
    if duration <= 0.0:
        return "░" * width
    frac = max(0.0, min(1.0, elapsed / duration))
    filled = round(width * frac)
    return "█" * filled + "░" * (width - filled)


def render_queue_text(
    state: GuildKaraokeState | None,
    queued: deque[QueuedKaraokeTrack] | None,
) -> str:
    lines: list[str] = ["## 🎤 Karaoke Queue"]
    if state is not None:
        who = f" — {state.requester}" if state.requester else ""
        pitch_txt = format_pitch_shift(state.pitch_semitones)
        mode_badge = "Live in VC" if state.mode == "vc" else "Text mode"
        lines.append(
            f"▶️ **Now Singing ({mode_badge}):** **{state.title}** ({pitch_txt}){who}"
        )
    else:
        lines.append("Nothing is currently singing.")
    if queued:
        lines.append("")
        lines.append(f"**Up next ({len(queued)}):**")
        for idx, entry in enumerate(list(queued)[:12], start=1):
            pitch_note = (
                f" · {format_pitch_shift(entry.parsed.pitch_semitones)}"
                if entry.parsed.pitch_semitones != 0
                else ""
            )
            lines.append(f"`{idx}.` **{entry.title}**{pitch_note} — {entry.requester}")
        extra = len(queued) - 12
        if extra > 0:
            lines.append(f"-# …and {extra} more in karaoke queue")
    else:
        lines.append(
            "-# Karaoke queue is empty — use `?karaoke <song>` or click "
            "**🎤 Queue** to line up the next track!"
        )
    return "\n".join(lines)


def _append_teleprompter_lyrics(
    lines_out: list[str],
    state: GuildKaraokeState,
    eff_lines: tuple[LyricLine, ...],
    active_idx: int,
    prev_ln: str,
    cur_ln: str,
    next_lns: tuple[str, ...],
) -> None:
    if 0 <= active_idx < len(eff_lines):
        ln = eff_lines[active_idx]
        cue = human_melody_cue(
            state.analysis.f0,
            max(0.0, ln.start_sec - state.lyric_offset_sec),
            max(0.0, ln.end_sec - state.lyric_offset_sec),
            pitch_shift=state.pitch_semitones,
        )
        if cue:
            lines_out.append(f"-# {cue}")
    if prev_ln:
        lines_out.append(f"-# {prev_ln}")
    if cur_ln:
        lines_out.append(f"> ### ▶ **{cur_ln}**")
        if 0 <= active_idx < len(eff_lines):
            rom = eff_lines[active_idx].romaji
            if rom and rom.casefold() != eff_lines[active_idx].text.casefold():
                lines_out.append(f"> *{rom}*")
    for nxt in next_lns:
        lines_out.append(f"-# Next: {nxt}")


def _append_teleprompter_queue(
    lines_out: list[str],
    queued: deque[QueuedKaraokeTrack] | None,
) -> None:
    if not queued:
        lines_out.append(
            "-# Line up the next song with `?karaoke <song>` or **🎤 Queue**"
        )
        return
    lines_out.append("")
    lines_out.append(f"**🎤 Up next ({len(queued)}):**")
    for idx, entry in enumerate(list(queued)[:4], start=1):
        pitch_note = (
            f" ({format_pitch_shift(entry.parsed.pitch_semitones)})"
            if entry.parsed.pitch_semitones != 0
            else ""
        )
        lines_out.append(f"`{idx}.` {entry.title}{pitch_note} — {entry.requester}")
    extra = len(queued) - 4
    if extra > 0:
        lines_out.append(f"-# …and {extra} more in karaoke queue")


def render_teleprompter_text(
    state: GuildKaraokeState,
    mixer: VoiceMixer,
    queued: deque[QueuedKaraokeTrack] | None,
    *,
    beam_url: str = "",
) -> str:
    elapsed = state.elapsed_seconds(mixer)
    dur = state.analysis.duration_sec
    eff_lines = state.effective_lines()
    active_idx, prev_ln, cur_ln, next_lns = teleprompter_window(eff_lines, elapsed)
    status = "⏸️ Paused" if mixer.music_paused else "🎤 Live in VC"
    pitch_str = f"🎹 {format_pitch_shift(state.pitch_semitones)}"
    sync_str = (
        f" · ⏱️ Lyrics: {format_sync_offset(state.lyric_offset_sec)}"
        if abs(state.lyric_offset_sec) >= 0.01
        else ""
    )
    bar = progress_bar(elapsed, dur)
    req_str = f" · by **{state.requester}**" if state.requester else ""
    lines_out = [
        f"## 🎤 Karaoke · **{state.title}**",
        f"{status} · {pitch_str}{sync_str}{req_str}",
        f"`{bar}` `{fmt_mmss(elapsed)} / {fmt_mmss(dur)}`",
    ]
    _append_teleprompter_lyrics(
        lines_out, state, eff_lines, active_idx, prev_ln, cur_ln, next_lns
    )
    _append_teleprompter_queue(lines_out, queued)
    if beam_url:
        lines_out.append(f"📺 Synced web stage: {beam_url}")
    return "\n".join(lines_out)


def render_text_mode_card(
    state: GuildKaraokeState,
    *,
    media_kind: str,
    beam_url: str = "",
) -> str:
    badge = (
        "🎬 Inline karaoke video ready"
        if media_kind == "mp4"
        else "📻 Karaoke `.ogg` ready"
    )
    eff_lines = state.effective_lines()
    pitch_str = f"🎹 {format_pitch_shift(state.pitch_semitones)}"
    sync_str = f" · ⏱️ Lyrics: {format_sync_offset(state.lyric_offset_sec)}"
    preview: list[str] = []
    for ln in eff_lines[:3]:
        if ln.romaji and ln.romaji.casefold() != ln.text.casefold():
            preview.append(f"{ln.text}  *({ln.romaji})*")
        else:
            preview.append(ln.text)
    lines_out = [
        f"## 🎤 Karaoke · **{state.title}**",
        f"{badge} · {pitch_str}{sync_str} · `{len(eff_lines)}` lines",
    ]
    if preview:
        more = (
            f"\n-# … +{len(eff_lines) - 3} more synced lines"
            if len(eff_lines) > 3
            else ""
        )
        lines_out.append("> " + "\n> ".join(preview) + more)
    if beam_url:
        lines_out.append(f"📺 Synced web stage: {beam_url}")
    lines_out.append(
        "-# Follow the glowing pitch lane & lyrics below · use **Lower / Higher "
        "Pitch** if the song feels too high/low, or **Lyrics Earlier / Later** "
        "to nudge timing."
    )
    return "\n".join(lines_out)
