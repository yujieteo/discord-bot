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
from collections import deque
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
    format_sync_offset,
    human_melody_cue,
    pitch_shift_wav_ffmpeg,
    shift_lyric_lines,
)
from friendbot.karaoke_ir import KaraokeDocument
from friendbot.karaoke_phonetics import fold_for_search
from friendbot.karaoke_search import (
    IndexedTrack,
    KaraokeSearchIndex,
    LatencyHidingSearchCoordinator,
)
from friendbot.karaoke_stage import KaraokeBeamServer, KaraokeBeamSession
from friendbot.karaoke_worker import analyze_track
from friendbot.limits import can_post
from friendbot.speculate import communicate_cancel_safe, default_governor
from friendbot.tts import TTS, guild_voice_client, target_channel
from friendbot.vc_arbiter import (
    ClaimKaraoke,
    GuildVoiceArbiter,
    ReleaseOwner,
    SetOwnerPaused,
)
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
PITCH_NOTICE_DELETE_AFTER = 10.0
SYNC_NUDGE_STEP_SEC = 0.25
PICKER_TIMEOUT_SEC = 90.0
MAX_KARAOKE_QUEUE = 20

_VTT_TIME_RE = re.compile(
    r"^(?:(\d{2}):)?(\d{2}):(\d{2})\.(\d{3})\s+-->\s+(?:(\d{2}):)?(\d{2}):(\d{2})\.(\d{3})"
)
_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_TITLE_NOISE_RE = re.compile(
    r"\s*[\(\[](?:official\s*(?:music\s*)?video|official\s*audio|lyrics?|"
    r"hd|4k|mv|remastered|audio|visualizer|karaoke)[^\)\]]*[\)\]]",
    re.IGNORECASE,
)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_BAD_YT_TERMS = (
    "1 hour",
    "10 hours",
    "compilation",
    "medley",
    "megamix",
    "sped up",
    "speed up",
    "slowed",
    "reverb",
    "nightcore",
    "8d audio",
    "bass boosted",
    "reaction",
    "tutorial",
    "piano cover",
    "guitar cover",
    "drum cover",
    "instrumental cover",
    "live at",
    "live from",
    "concert",
    "karaoke",
)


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


def _clamp_semitones(value: int) -> int:
    return max(MIN_PITCH_SEMITONES, min(MAX_PITCH_SEMITONES, value))


def _format_pitch_actor(actor: Any) -> str:
    mention = getattr(actor, "mention", None)
    if isinstance(mention, str) and mention:
        return mention
    name = getattr(actor, "display_name", None) or getattr(actor, "name", None)
    if isinstance(name, str) and name:
        return f"**{name}**"
    if isinstance(actor, str) and actor.strip():
        return f"**{actor.strip()}**"
    return ""


def format_pitch_change_notice(actor: Any, old_semi: int, new_semi: int) -> str:
    who = _format_pitch_actor(actor)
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


def _norm_tokens(text: str) -> set[str]:
    """Phonetic- and script-folded tokens (Latin, Japanese, Korean, accents)."""
    folded = fold_for_search(text)
    toks = {t for t in folded.tokens if len(t) >= 2}
    toks |= {t for t in folded.phonetic_tokens if len(t) >= 2}
    if not toks:
        cleaned = _NON_ALNUM_RE.sub(" ", text.casefold())
        toks = {tok for tok in cleaned.split() if len(tok) >= 2}
    return toks


def _norm_compact_key(text: str) -> str:
    folded = fold_for_search(text)
    return folded.phonetic_compact or _NON_ALNUM_RE.sub("", text.casefold())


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


def deduplicate_lrc_candidates(
    items: Sequence[dict[str, Any]],
    *,
    duration_sec: int = 0,
    limit: int = 8,
) -> list[LrcCandidate]:
    """Rank and deduplicate LRCLIB items into distinct (artist, track) versions."""
    parsed: list[LrcCandidate] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        synced = str(it.get("syncedLyrics") or "").strip()
        plain = str(it.get("plainLyrics") or "").strip()
        if not synced and not plain:
            continue
        track_name = str(it.get("trackName") or it.get("name") or "").strip()
        artist_name = str(it.get("artistName") or "").strip()
        album_name = str(it.get("albumName") or "").strip()
        dur = round(float(it.get("duration") or 0.0))
        if not track_name:
            continue
        parsed.append(
            LrcCandidate(
                track_name=track_name,
                artist_name=artist_name,
                album_name=album_name,
                duration_sec=dur,
                synced_lyrics=synced,
                plain_lyrics=plain,
            )
        )

    def _rank(cand: LrcCandidate) -> tuple[int, int, float]:
        has_synced = 0 if cand.has_synced else 1
        # Prefer standard full song lengths (60s..540s) over 15s snippets/compilations
        bad_len = 0 if (60 <= cand.duration_sec <= 540) else 1
        dur_diff = (
            abs(cand.duration_sec - duration_sec)
            if (duration_sec > 0 and cand.duration_sec > 0)
            else 0.0
        )
        return (has_synced, bad_len, dur_diff)

    parsed.sort(key=_rank)
    seen: set[tuple[str, str]] = set()
    unique: list[LrcCandidate] = []
    for cand in parsed:
        key = (
            _norm_compact_key(cand.artist_name),
            _norm_compact_key(cand.track_name),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(cand)
        if len(unique) >= limit:
            break
    return unique


def should_offer_version_picker(query: str, candidates: Sequence[LrcCandidate]) -> bool:
    """Return True when multiple distinct artists match and query didn't specify one."""
    if len(candidates) < 2:
        return False
    distinct_artists = {
        _norm_compact_key(c.artist_name) for c in candidates[:6] if c.artist_name
    }
    if len(distinct_artists) < 2:
        return False
    query_toks = _norm_tokens(query)
    if not query_toks:
        return False
    # If the user already named the top candidate's artist, skip the picker!
    top_artist_toks = _norm_tokens(candidates[0].artist_name)
    if top_artist_toks and (top_artist_toks & query_toks):
        return False
    # If top 3 results share one dominant artist (e.g. "Blinding Lights" -> The Weeknd),
    # don't bother the user with a picker for random covers at rank #4.
    top3_artists = [
        _norm_compact_key(c.artist_name) for c in candidates[:3] if c.artist_name
    ]
    return len(set(top3_artists)) >= 2


def score_youtube_candidate(
    cand: music.SearchCandidate,
    *,
    track_name: str,
    artist_name: str,
    target_duration: int = 0,
) -> float:
    """Score how closely a YouTube candidate matches a target studio recording."""
    score = 0.0
    title_low = cand.title.casefold()
    chan_low = cand.channel.casefold()
    combined = f"{title_low} {chan_low}"

    # 1. Duration match is the strongest signal for identical studio arrangement!
    if target_duration > 0 and cand.duration > 0:
        diff = abs(cand.duration - target_duration)
        if diff <= 5:
            score += 55.0
        elif diff <= 12:
            score += 35.0
        elif diff <= 25:
            score += 12.0
        elif diff >= 60:
            score -= 45.0
        else:
            score -= 15.0
    elif cand.duration > 600:
        score -= 40.0

    # 2. Artist + track token overlap
    artist_toks = _norm_tokens(artist_name)
    track_toks = _norm_tokens(track_name)
    cand_toks = _norm_tokens(combined)
    if artist_toks:
        artist_ratio = len(artist_toks & cand_toks) / len(artist_toks)
        score += 35.0 * artist_ratio
        if artist_ratio == 0.0:
            score -= 25.0
    if track_toks:
        track_ratio = len(track_toks & cand_toks) / len(track_toks)
        score += 25.0 * track_ratio

    # 3. Prefer official studio uploads; penalize covers/compilations/remixes
    if "topic" in chan_low or "vevo" in chan_low:
        score += 18.0
    if "official audio" in title_low or "audio" in title_low:
        score += 10.0
    if "official" in title_low and "video" in title_low:
        score += 4.0
    for bad in _BAD_YT_TERMS:
        if bad in title_low:
            score -= 45.0
    return score


def _lrc_to_indexed_track(cand: LrcCandidate) -> IndexedTrack:
    a_key = _norm_compact_key(cand.artist_name)
    t_key = _norm_compact_key(cand.track_name)
    tid = f"lrc:{a_key}:{t_key}:{cand.duration_sec}"
    return IndexedTrack(
        track_id=tid,
        title=cand.track_name,
        artist=cand.artist_name,
        album=cand.album_name,
        duration_sec=cand.duration_sec,
        synced_lyrics=cand.synced_lyrics,
        plain_lyrics=cand.plain_lyrics,
        source="lrclib",
    )


def _indexed_to_lrc_candidate(tr: IndexedTrack) -> LrcCandidate:
    return LrcCandidate(
        track_name=tr.title,
        artist_name=tr.artist,
        album_name=tr.album,
        duration_sec=tr.duration_sec,
        synced_lyrics=tr.synced_lyrics,
        plain_lyrics=tr.plain_lyrics,
    )


async def search_lrclib_candidates(
    query: str,
    *,
    duration_sec: int = 0,
    limit: int = 8,
    search_index: KaraokeSearchIndex | None = None,
) -> list[LrcCandidate]:
    """Search LRCLIB, warm the local FTS5 index, and fall back locally on misses."""
    cleaned = _clean_title_for_search(query)
    if not cleaned:
        return []
    timeout = aiohttp.ClientTimeout(total=LYRICS_HTTP_TIMEOUT)
    headers = {"User-Agent": "CapyslopKaraoke/2.0 (Discord Bot)"}
    items: Any = None
    try:
        async with (
            aiohttp.ClientSession(timeout=timeout, headers=headers) as session,
            session.get(LRCLIB_SEARCH_URL, params={"q": cleaned}) as resp,
        ):
            if resp.status == 200:
                items = await resp.json()
    except Exception:
        log.debug("LRCLIB lookup failed for %r", cleaned, exc_info=True)

    cands: list[LrcCandidate] = []
    if isinstance(items, list) and items:
        cands = deduplicate_lrc_candidates(
            items, duration_sec=duration_sec, limit=limit
        )
        if search_index is not None:
            for c in cands:
                search_index.upsert_track(_lrc_to_indexed_track(c))
    elif search_index is not None:
        # Phonetic-folded local fallback for sloppy romanization / typos / offline hits
        local_hits = search_index.search(cleaned, limit=limit)
        cands = [
            _indexed_to_lrc_candidate(h.track)
            for h in local_hits
            if h.track.lyrics_text
        ]
    return cands


async def fetch_lyrics_lrclib(title: str, duration_sec: int = 0) -> str | None:
    """Search LRCLIB for the single best matching lyrics text."""
    cands = await search_lrclib_candidates(title, duration_sec=duration_sec, limit=1)
    return cands[0].lyrics_text if cands else None


async def extract_best_matched_track(lrc: LrcCandidate, requester: str) -> music.Track:
    """Find and extract the YouTube audio matching a specific LRCLIB recording."""
    search_q = (
        f"{lrc.artist_name} - {lrc.track_name} official audio"
        if lrc.artist_name
        else f"{lrc.track_name} official audio"
    )
    yt_cands = await music.search_track_candidates(search_q, limit=8)
    if yt_cands:
        yt_cands.sort(
            key=lambda c: score_youtube_candidate(
                c,
                track_name=lrc.track_name,
                artist_name=lrc.artist_name,
                target_duration=lrc.duration_sec,
            ),
            reverse=True,
        )
        for cand in yt_cands[:3]:
            try:
                return await music.extract_track(cand.url, requester)
            except music.MusicError:
                continue
    return await music.extract_track(search_q, requester)


async def _ffmpeg_download_to_wav(track: music.Track, dest_path: Path) -> None:
    """Run one FFmpeg pass decoding ``track.stream_url`` to 48 kHz stereo WAV."""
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
        start_new_session=True,
    )
    try:
        _, stderr = await communicate_cancel_safe(proc, timeout_s=DOWNLOAD_TIMEOUT)
    except TimeoutError as exc:
        msg = "Downloading audio timed out."
        raise RuntimeError(msg) from exc
    if proc.returncode != 0 or not dest_path.exists() or dest_path.stat().st_size <= 44:
        detail = stderr.decode("utf-8", errors="replace").strip().splitlines()
        msg = f"Audio download failed: {detail[-1] if detail else proc.returncode}"
        raise RuntimeError(msg)


async def download_stream_to_wav(track: music.Track, dest_path: Path) -> None:
    """Decode the extracted stream URL into a local 48 kHz stereo WAV.

    Automatically recovers from transient/403 direct-stream failures (such as
    YouTube VISIONOS HTTPS 403s) by resetting the in-process yt-dlp pool and
    retrying with fresh CLI yt-dlp extraction (preferring HLS manifests, then
    the default audio format).
    """
    try:
        await _ffmpeg_download_to_wav(track, dest_path)
        return
    except RuntimeError as first_err:
        if not track.webpage_url:
            raise
        log.warning(
            "Karaoke audio download failed for %r (%s); retrying via fresh CLI yt-dlp",
            track.title,
            first_err,
        )
        last_err: RuntimeError = first_err

    music.reset_inprocess_ytdlp()
    fallback_selectors: tuple[str | None, ...] = (music.HLS_AUDIO_FORMAT, None)
    for fmt_selector in fallback_selectors:
        dest_path.unlink(missing_ok=True)
        try:
            refreshed = await music.refresh_track(
                track, force_cli=True, format_selector=fmt_selector
            )
        except music.MusicError as exc:
            log.warning(
                "Karaoke yt-dlp refresh failed for %r (fmt=%s): %s",
                track.title,
                fmt_selector or "default",
                exc,
            )
            continue
        if not refreshed.stream_url:
            continue
        try:
            await _ffmpeg_download_to_wav(refreshed, dest_path)
            log.info(
                "Karaoke audio download recovered for %r (fmt=%s)",
                track.title,
                refreshed.format_desc or fmt_selector or "default",
            )
            return
        except RuntimeError as exc:
            log.warning(
                "Karaoke fallback download failed for %r (fmt=%s): %s",
                track.title,
                refreshed.format_desc or fmt_selector or "default",
                exc,
            )
            last_err = exc
    dest_path.unlink(missing_ok=True)
    raise last_err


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
        start_new_session=True,
    )
    stdout, stderr = await communicate_cancel_safe(
        proc, input_bytes=pcm48, timeout_s=60.0
    )
    if proc.returncode != 0 or not stdout:
        detail = stderr.decode("utf-8", errors="replace").strip().splitlines()
        msg = f"Ogg/Opus encode failed: {detail[-1] if detail else proc.returncode}"
        raise RuntimeError(msg)
    return stdout


@dataclass(slots=True)
class QueuedKaraokeTrack:
    title: str
    requester: str
    parsed: KaraokeArgs
    track: music.Track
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


class KaraokeVersionPickerView(discord.ui.View):
    """Disambiguation dropdown when a song has multiple artists/versions."""

    def __init__(
        self,
        candidates: Sequence[LrcCandidate],
        *,
        requester_id: int,
    ) -> None:
        super().__init__(timeout=PICKER_TIMEOUT_SEC)
        self.candidates = list(candidates[:8])
        self.requester_id = requester_id
        self.selected: LrcCandidate | None = None
        self.cancelled = False
        self.done_event = asyncio.Event()
        self.message: discord.Message | None = None

        options: list[discord.SelectOption] = []
        for idx, cand in enumerate(self.candidates):
            dur_txt = _fmt_mmss(cand.duration_sec) if cand.duration_sec > 0 else "?:??"
            sync_tag = "synced" if cand.has_synced else "plain lyrics"
            label = f"{cand.artist_name or 'Unknown'} - {cand.track_name}"[:100]
            desc_parts = [dur_txt, sync_tag]
            if cand.album_name:
                desc_parts.append(cand.album_name)
            desc = " · ".join(desc_parts)[:100]
            options.append(
                discord.SelectOption(label=label, value=str(idx), description=desc)
            )

        select: discord.ui.Select[KaraokeVersionPickerView] = discord.ui.Select(
            placeholder="Pick the exact artist / version to sing…",
            options=options,
            row=0,
        )

        async def on_pick(interaction: discord.Interaction) -> None:
            choice = int(select.values[0])
            self.selected = self.candidates[choice]
            self.done_event.set()
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.defer()
            self.stop()

        select.callback = on_pick
        self.add_item(select)

        auto_btn: discord.ui.Button[KaraokeVersionPickerView] = discord.ui.Button(
            label="⚡ Pick Top Match",
            style=discord.ButtonStyle.primary,
            row=1,
        )

        async def on_auto(interaction: discord.Interaction) -> None:
            self.selected = self.candidates[0]
            self.done_event.set()
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.defer()
            self.stop()

        auto_btn.callback = on_auto
        self.add_item(auto_btn)

        cancel_btn: discord.ui.Button[KaraokeVersionPickerView] = discord.ui.Button(
            label="Cancel",
            style=discord.ButtonStyle.secondary,
            row=1,
        )

        async def on_cancel(interaction: discord.Interaction) -> None:
            self.cancelled = True
            self.done_event.set()
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.edit_message(
                    content="🎤 Karaoke cancelled.", view=None
                )
            self.stop()

        cancel_btn.callback = on_cancel
        self.add_item(cancel_btn)

    @override
    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if not can_post(interaction.channel):
            return await ui.deny_interaction(
                interaction, "Capyslop isn't enabled in this channel."
            )
        if self.requester_id and interaction.user.id != self.requester_id:
            return await ui.deny_interaction(
                interaction,
                "Only the person who started this karaoke search can pick a version.",
            )
        return True

    @override
    async def on_error(
        self,
        interaction: discord.Interaction,
        error: Exception,
        item: discord.ui.Item[KaraokeVersionPickerView],
        /,
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            item,
            message="⚠️ That karaoke version picker hit a snag — try again.",
        )

    @override
    async def on_timeout(self) -> None:
        self.cancelled = True
        self.done_event.set()
        if self.message is not None:
            with contextlib.suppress(discord.HTTPException):
                await self.message.edit(
                    content="🎤 Version picker timed out — run `?karaoke` again.",
                    view=None,
                )


class KaraokeQueueModal(discord.ui.Modal, title="Add Song to Karaoke Queue"):
    query: discord.ui.TextInput[KaraokeQueueModal] = discord.ui.TextInput(
        label="Song name or YouTube URL",
        placeholder="Blinding Lights or https://youtu.be/…",
        max_length=200,
    )
    pitch: discord.ui.TextInput[KaraokeQueueModal] = discord.ui.TextInput(
        label="Optional pitch shift (-12 to +12)",
        placeholder="0 (leave blank for original key)",
        required=False,
        max_length=8,
    )

    def __init__(self, cog: Karaoke, guild: discord.Guild) -> None:
        super().__init__(timeout=180.0)
        self.cog = cog
        self.guild = guild

    @override
    async def on_submit(self, interaction: discord.Interaction) -> None:
        raw = self.query.value.strip()
        if not raw:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Give me a song name or URL.", ephemeral=True
                )
            return
        pitch_val = 0
        raw_pitch = self.pitch.value.strip()
        if raw_pitch:
            try:
                pitch_val = _clamp_semitones(round(float(raw_pitch)))
            except ValueError:
                with contextlib.suppress(discord.NotFound, discord.HTTPException):
                    await interaction.response.send_message(
                        "Pitch must be a number between -12 and +12.", ephemeral=True
                    )
                return
        try:
            await interaction.response.defer(ephemeral=True)
        except (discord.NotFound, discord.HTTPException):
            return
        reply_text = await self.cog.enqueue_from_interaction(
            interaction, self.guild, raw, pitch_semitones=pitch_val
        )
        with contextlib.suppress(discord.HTTPException):
            await interaction.followup.send(reply_text, ephemeral=True)

    @override
    async def on_error(
        self, interaction: discord.Interaction, error: Exception, /
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            message="⚠️ Could not queue that karaoke song — try again.",
        )


class KaraokeQueueRemoveSelect(discord.ui.Select["KaraokeControlView"]):
    def __init__(
        self,
        cog: Karaoke,
        guild: discord.Guild,
        entries: Sequence[QueuedKaraokeTrack],
        *,
        custom_id: str | None = None,
    ) -> None:
        options: list[discord.SelectOption] = []
        for idx, entry in enumerate(entries[:25], start=1):
            pitch_txt = format_pitch_shift(entry.parsed.pitch_semitones)
            options.append(
                discord.SelectOption(
                    label=f"{idx}. {entry.title[:80]}",
                    description=f"{entry.requester} · {pitch_txt}"[:100],
                    value=str(idx - 1),
                )
            )
        kwargs: dict[str, Any] = {
            "placeholder": "🗑️ Remove a queued karaoke song…",
            "options": options,
            "row": 2,
        }
        if custom_id is not None:
            kwargs["custom_id"] = custom_id
        super().__init__(**kwargs)
        self.cog = cog
        self.guild = guild

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        idx = int(self.values[0])
        self.cog.remove_queued_track(self.guild.id, idx)
        view = self.view
        if view is not None:
            view.sync_items()
        await self.cog.refresh_controller_interaction(interaction, self.guild)


class KaraokeControlView(discord.ui.View):
    """Live VC karaoke controller with clear pitch & lyrics-timing buttons."""

    def __init__(self, cog: Karaoke, guild: discord.Guild) -> None:
        super().__init__(timeout=3600.0)
        self.cog = cog
        self.guild = guild
        self._cid = uuid.uuid4().hex[:12]
        self.message: discord.Message | None = None
        self.sync_items()

    def sync_items(self) -> None:
        self.clear_items()
        mixer = self.cog.hub.mixer_for(self.guild.id)
        paused = mixer.music_paused
        state = self.cog.sessions.get(self.guild.id)
        semi = state.pitch_semitones if state is not None else 0
        off = state.lyric_offset_sec if state is not None else 0.0

        # Row 0: Playback + Pitch controls
        pause_btn: discord.ui.Button[KaraokeControlView] = discord.ui.Button(
            label="▶️ Resume" if paused else "⏸️ Pause",
            style=(
                discord.ButtonStyle.primary if paused else discord.ButtonStyle.secondary
            ),
            custom_id=f"kc:{self._cid}:pause",
            row=0,
        )

        async def on_pause(interaction: discord.Interaction) -> None:
            paused_now = mixer.toggle_music_pause()
            if paused_now is not None:
                self.cog.arbiter.apply(
                    self.guild.id, SetOwnerPaused("karaoke", paused_now)
                )
            self.sync_items()
            await self.cog.refresh_controller_interaction(interaction, self.guild)

        pause_btn.callback = on_pause
        self.add_item(pause_btn)

        pitch_down_btn: discord.ui.Button[KaraokeControlView] = discord.ui.Button(
            label="🔽 Pitch -1",
            style=discord.ButtonStyle.secondary,
            disabled=(semi <= MIN_PITCH_SEMITONES),
            custom_id=f"kc:{self._cid}:pdown",
            row=0,
        )

        async def on_pitch_down(interaction: discord.Interaction) -> None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.defer()
            await self.cog.adjust_pitch_live(
                self.guild,
                delta=-1,
                actor=interaction.user,
                channel=interaction.channel,
            )

        pitch_down_btn.callback = on_pitch_down
        self.add_item(pitch_down_btn)

        reset_pitch_btn: discord.ui.Button[KaraokeControlView] = discord.ui.Button(
            label=("🎹 Key: 0" if semi == 0 else f"🎹 Reset ({semi:+d})"),
            style=discord.ButtonStyle.secondary,
            disabled=(semi == 0),
            custom_id=f"kc:{self._cid}:preset",
            row=0,
        )

        async def on_reset_pitch(interaction: discord.Interaction) -> None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.defer()
            await self.cog.adjust_pitch_live(
                self.guild,
                target=0,
                actor=interaction.user,
                channel=interaction.channel,
            )

        reset_pitch_btn.callback = on_reset_pitch
        self.add_item(reset_pitch_btn)

        pitch_up_btn: discord.ui.Button[KaraokeControlView] = discord.ui.Button(
            label="🔼 Pitch +1",
            style=discord.ButtonStyle.secondary,
            disabled=(semi >= MAX_PITCH_SEMITONES),
            custom_id=f"kc:{self._cid}:pup",
            row=0,
        )

        async def on_pitch_up(interaction: discord.Interaction) -> None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.defer()
            await self.cog.adjust_pitch_live(
                self.guild,
                delta=+1,
                actor=interaction.user,
                channel=interaction.channel,
            )

        pitch_up_btn.callback = on_pitch_up
        self.add_item(pitch_up_btn)

        stop_btn: discord.ui.Button[KaraokeControlView] = discord.ui.Button(
            label="⏹️ Stop",
            style=discord.ButtonStyle.danger,
            custom_id=f"kc:{self._cid}:stop",
            row=0,
        )

        async def on_stop(interaction: discord.Interaction) -> None:
            st = self.cog.sessions.get(self.guild.id)
            if st is not None:
                st.controller_msg = None
            self.cog.stop_guild(self.guild.id)
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.edit_message(
                    content="🎤 Karaoke session stopped.", view=None
                )

        stop_btn.callback = on_stop
        self.add_item(stop_btn)

        # Row 1: Lyrics Timing + Queue controls
        earlier_btn: discord.ui.Button[KaraokeControlView] = discord.ui.Button(
            label="⏪ Sync -0.25s",
            style=discord.ButtonStyle.secondary,
            custom_id=f"kc:{self._cid}:earlier",
            row=1,
        )

        async def on_earlier(interaction: discord.Interaction) -> None:
            self.cog.nudge_lyric_offset(self.guild.id, -SYNC_NUDGE_STEP_SEC)
            self.sync_items()
            await self.cog.refresh_controller_interaction(interaction, self.guild)

        earlier_btn.callback = on_earlier
        self.add_item(earlier_btn)

        reset_sync_btn: discord.ui.Button[KaraokeControlView] = discord.ui.Button(
            label=(
                "🎯 Sync: 0s"
                if abs(off) < 0.01
                else f"🎯 Reset ({format_sync_offset(off)})"
            ),
            style=discord.ButtonStyle.secondary,
            disabled=(abs(off) < 0.01),
            custom_id=f"kc:{self._cid}:sreset",
            row=1,
        )

        async def on_reset_sync(interaction: discord.Interaction) -> None:
            self.cog.set_lyric_offset(self.guild.id, 0.0)
            self.sync_items()
            await self.cog.refresh_controller_interaction(interaction, self.guild)

        reset_sync_btn.callback = on_reset_sync
        self.add_item(reset_sync_btn)

        later_btn: discord.ui.Button[KaraokeControlView] = discord.ui.Button(
            label="⏩ Sync +0.25s",
            style=discord.ButtonStyle.secondary,
            custom_id=f"kc:{self._cid}:later",
            row=1,
        )

        async def on_later(interaction: discord.Interaction) -> None:
            self.cog.nudge_lyric_offset(self.guild.id, +SYNC_NUDGE_STEP_SEC)
            self.sync_items()
            await self.cog.refresh_controller_interaction(interaction, self.guild)

        later_btn.callback = on_later
        self.add_item(later_btn)

        skip_btn: discord.ui.Button[KaraokeControlView] = discord.ui.Button(
            label="⏭️ Skip",
            style=discord.ButtonStyle.secondary,
            custom_id=f"kc:{self._cid}:skip",
            row=1,
        )

        async def on_skip(interaction: discord.Interaction) -> None:
            has_more = bool(self.cog.queues.get(self.guild.id))
            if not has_more:
                st = self.cog.sessions.get(self.guild.id)
                if st is not None:
                    st.controller_msg = None
            self.cog.skip_track(self.guild.id)
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                if has_more:
                    await interaction.response.defer()
                else:
                    await interaction.response.edit_message(
                        content="⏭️ Skipped karaoke song.", view=None
                    )

        skip_btn.callback = on_skip
        self.add_item(skip_btn)

        add_btn: discord.ui.Button[KaraokeControlView] = discord.ui.Button(
            label="🎤 Queue",
            style=discord.ButtonStyle.primary,
            custom_id=f"kc:{self._cid}:add",
            row=1,
        )

        async def on_add(interaction: discord.Interaction) -> None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_modal(
                    KaraokeQueueModal(self.cog, self.guild)
                )

        add_btn.callback = on_add
        self.add_item(add_btn)

        queued = self.cog.queues.get(self.guild.id)
        if queued:
            self.add_item(
                KaraokeQueueRemoveSelect(
                    self.cog,
                    self.guild,
                    list(queued),
                    custom_id=f"kc:{self._cid}:rm",
                )
            )

    @override
    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if not can_post(interaction.channel):
            return await ui.deny_interaction(
                interaction, "Capyslop isn't enabled in this channel."
            )
        return True

    @override
    async def on_error(
        self,
        interaction: discord.Interaction,
        error: Exception,
        item: discord.ui.Item[KaraokeControlView],
        /,
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            item,
            message="⚠️ That karaoke control hit a snag — try again.",
        )

    @override
    async def on_timeout(self) -> None:
        state = self.cog.sessions.get(self.guild.id)
        if state is None or state.controller_view is not self:
            return
        msg = state.controller_msg
        state.controller_view = None
        if msg is not None:
            with contextlib.suppress(discord.HTTPException):
                await msg.edit(view=None)


class KaraokeTextView(discord.ui.View):
    """Controls for a karaoke video session in a regular text channel."""

    def __init__(self, cog: Karaoke, session_key: int) -> None:
        super().__init__(timeout=3600.0)
        self.cog = cog
        self.session_key = session_key
        self.message: discord.Message | None = None

        join_btn: discord.ui.Button[KaraokeTextView] = discord.ui.Button(
            label="🎙️ Sing Live in VC",
            style=discord.ButtonStyle.success,
            row=0,
        )

        async def on_join_vc(interaction: discord.Interaction) -> None:
            guild = interaction.guild
            if guild is None:
                with contextlib.suppress(discord.NotFound, discord.HTTPException):
                    await interaction.response.send_message(
                        "Join a server voice channel to sing live in VC!",
                        ephemeral=True,
                    )
                return
            voice_state = getattr(interaction.user, "voice", None)
            channel = getattr(voice_state, "channel", None)
            if channel is None:
                with contextlib.suppress(discord.NotFound, discord.HTTPException):
                    await interaction.response.send_message(
                        "Join a voice channel first, then click **Sing Live in VC**!",
                        ephemeral=True,
                    )
                return
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.defer()
            err = await self.cog.promote_text_session_to_vc(
                guild, channel, interaction.message
            )
            if err:
                with contextlib.suppress(discord.NotFound, discord.HTTPException):
                    await interaction.followup.send(err, ephemeral=True)

        join_btn.callback = on_join_vc
        self.add_item(join_btn)

        pitch_down_btn: discord.ui.Button[KaraokeTextView] = discord.ui.Button(
            label="🔽 Pitch -1",
            style=discord.ButtonStyle.secondary,
            row=0,
        )

        async def on_pitch_down(interaction: discord.Interaction) -> None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.defer()
            err = await self.cog.rerender_text_session(
                self.session_key,
                pitch_delta=-1,
                channel=interaction.channel,
                actor=interaction.user,
            )
            if err:
                with contextlib.suppress(discord.NotFound, discord.HTTPException):
                    await interaction.followup.send(err, ephemeral=True)

        pitch_down_btn.callback = on_pitch_down
        self.add_item(pitch_down_btn)

        pitch_up_btn: discord.ui.Button[KaraokeTextView] = discord.ui.Button(
            label="🔼 Pitch +1",
            style=discord.ButtonStyle.secondary,
            row=0,
        )

        async def on_pitch_up(interaction: discord.Interaction) -> None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.defer()
            err = await self.cog.rerender_text_session(
                self.session_key,
                pitch_delta=+1,
                channel=interaction.channel,
                actor=interaction.user,
            )
            if err:
                with contextlib.suppress(discord.NotFound, discord.HTTPException):
                    await interaction.followup.send(err, ephemeral=True)

        pitch_up_btn.callback = on_pitch_up
        self.add_item(pitch_up_btn)

        stop_btn: discord.ui.Button[KaraokeTextView] = discord.ui.Button(
            label="⏹️ Clear",
            style=discord.ButtonStyle.danger,
            row=0,
        )

        async def on_clear(interaction: discord.Interaction) -> None:
            self.cog.stop_guild(self.session_key)
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.edit_message(
                    content="🎤 Karaoke session cleared.", view=None
                )

        stop_btn.callback = on_clear
        self.add_item(stop_btn)

        earlier_btn: discord.ui.Button[KaraokeTextView] = discord.ui.Button(
            label="⏪ Lyrics Earlier (-0.25s)",
            style=discord.ButtonStyle.secondary,
            row=1,
        )

        async def on_earlier(interaction: discord.Interaction) -> None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.defer()
            err = await self.cog.rerender_text_session(
                self.session_key,
                offset_delta=-SYNC_NUDGE_STEP_SEC,
                channel=interaction.channel,
            )
            if err:
                with contextlib.suppress(discord.NotFound, discord.HTTPException):
                    await interaction.followup.send(err, ephemeral=True)

        earlier_btn.callback = on_earlier
        self.add_item(earlier_btn)

        later_btn: discord.ui.Button[KaraokeTextView] = discord.ui.Button(
            label="⏩ Lyrics Later (+0.25s)",
            style=discord.ButtonStyle.secondary,
            row=1,
        )

        async def on_later(interaction: discord.Interaction) -> None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.defer()
            err = await self.cog.rerender_text_session(
                self.session_key,
                offset_delta=+SYNC_NUDGE_STEP_SEC,
                channel=interaction.channel,
            )
            if err:
                with contextlib.suppress(discord.NotFound, discord.HTTPException):
                    await interaction.followup.send(err, ephemeral=True)

        later_btn.callback = on_later
        self.add_item(later_btn)

    @override
    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if not can_post(interaction.channel):
            return await ui.deny_interaction(
                interaction, "Capyslop isn't enabled in this channel."
            )
        return True

    @override
    async def on_error(
        self,
        interaction: discord.Interaction,
        error: Exception,
        item: discord.ui.Item[KaraokeTextView],
        /,
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            item,
            message="⚠️ That karaoke control hit a snag — try again.",
        )

    @override
    async def on_timeout(self) -> None:
        state = self.cog.sessions.get(self.session_key)
        msg = self.message
        if state is not None and state.controller_view is self and state.mode == "text":
            if msg is None:
                msg = state.controller_msg
            state.controller_msg = None
            state.controller_view = None
            self.cog.stop_guild(self.session_key)
        await ui.expire_view(self, msg)


class Karaoke(commands.Cog):
    """Synced karaoke with version-locked search, KTV pitch lane, and clear controls."""

    def __init__(
        self,
        tts: TTS,
        hub: GuildAudioHub,
        *,
        stage: VCStageHub | None = None,
        beam_server: KaraokeBeamServer | None = None,
        search_index: KaraokeSearchIndex | None = None,
    ) -> None:
        super().__init__()
        self.tts = tts
        self.hub = hub
        self.stage = stage
        self.search_index = search_index or KaraokeSearchIndex()
        self.search_coordinator = LatencyHidingSearchCoordinator(self.search_index)
        self._explicit_beam_server = beam_server is not None
        self.beam_server = beam_server
        if self.beam_server is not None and self.beam_server.search_index is None:
            self.beam_server.search_index = self.search_index
        self.sessions: dict[int, GuildKaraokeState] = {}
        self.queues: dict[int, deque[QueuedKaraokeTrack]] = {}
        self._advance_tasks: dict[int, asyncio.Task[None]] = {}
        self._queue_gen: dict[int, int] = {}
        self._locks: dict[int, asyncio.Lock] = {}
        self._cleanup_tasks: set[asyncio.Task[None]] = set()
        self.arbiter: GuildVoiceArbiter = (
            getattr(tts, "arbiter", None) or GuildVoiceArbiter()
        )
        register = getattr(tts, "register_activity_check", None)
        if callable(register):
            register(self._has_active_vc_session)

    def _guild_lock(self, session_key: int) -> asyncio.Lock:
        lock = self._locks.get(session_key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[session_key] = lock
        return lock

    def _queue(self, guild_id: int) -> deque[QueuedKaraokeTrack]:
        q = self.queues.get(guild_id)
        if q is None:
            q = deque()
            self.queues[guild_id] = q
        return q

    def _has_active_vc_session(self, guild_id: int) -> bool:
        state = self.sessions.get(guild_id)
        if state is not None and state.mode == "vc":
            return True
        adv = self._advance_tasks.get(guild_id)
        if adv is not None and not adv.done():
            return True
        return bool(self.queues.get(guild_id))

    def remove_queued_track(
        self, guild_id: int, index: int
    ) -> QueuedKaraokeTrack | None:
        q = self.queues.get(guild_id)
        if not q or index < 0 or index >= len(q):
            return None
        items = list(q)
        removed = items.pop(index)
        if items:
            self.queues[guild_id] = deque(items)
        else:
            self.queues.pop(guild_id, None)
        self._cancel_queue_prefetch(guild_id)
        self._schedule_queue_prefetch(guild_id)
        state = self.sessions.get(guild_id)
        if state is not None:
            if isinstance(state.controller_view, KaraokeControlView):
                state.controller_view.sync_items()
            state.teleprompter_wake.set()
        return removed

    def clear_queue(self, guild_id: int) -> int:
        q = self.queues.pop(guild_id, None)
        count = len(q) if q else 0
        self._cancel_queue_prefetch(guild_id)
        state = self.sessions.get(guild_id)
        if state is not None:
            if isinstance(state.controller_view, KaraokeControlView):
                state.controller_view.sync_items()
            state.teleprompter_wake.set()
        return count

    def _queue_prefetch_scope(self, guild_id: int) -> str:
        return f"karaoke:queue:{guild_id}"

    def _queue_prefetch_key(self, guild_id: int, entry: QueuedKaraokeTrack) -> str:
        return f"karaoke:queue:{guild_id}:{entry.track.webpage_url or entry.title}"

    def _cancel_queue_prefetch(self, guild_id: int) -> None:
        default_governor().cancel_scope(self._queue_prefetch_scope(guild_id))

    def _schedule_queue_prefetch(self, guild_id: int) -> None:
        q = self.queues.get(guild_id)
        if not q:
            return
        nxt = q[0]
        if not nxt.track.webpage_url:
            return
        age = time.monotonic() - nxt.track.fetched_at
        if nxt.track.stream_url and age < music.STREAM_URL_TTL * 0.5:
            return
        scope = self._queue_prefetch_scope(guild_id)
        key = self._queue_prefetch_key(guild_id, nxt)
        epoch = self._queue_gen.get(guild_id, 0)
        default_governor().submit(
            "karaoke.next_queue",
            key,
            lambda t=nxt.track: music.refresh_track(t),
            scope=scope,
            epoch=epoch,
            resource="yt_dlp",
            ttl_s=music.STREAM_URL_TTL * 0.5,
        )

    def skip_track(self, guild_id: int, clear_all: bool = False) -> bool:
        cleared = self.clear_queue(guild_id) if clear_all else 0
        state = self.sessions.get(guild_id)
        if state is not None and state.mode == "vc":
            state.skip_requested = True
            self.hub.mixer_for(guild_id).stop_music()
            state.done_event.set()
            state.teleprompter_wake.set()
            return True
        adv = self._advance_tasks.pop(guild_id, None)
        if adv is not None and not adv.done():
            adv.cancel()
            return True
        return cleared > 0

    def render_queue_text(self, session_key: int) -> str:
        state = self.sessions.get(session_key)
        q = self.queues.get(session_key)
        lines: list[str] = ["## 🎤 Karaoke Queue"]
        if state is not None:
            who = f" — {state.requester}" if state.requester else ""
            pitch_txt = format_pitch_shift(state.pitch_semitones)
            mode_badge = "Live in VC" if state.mode == "vc" else "Text mode"
            lines.append(
                f"▶️ **Now Singing ({mode_badge}):** **{state.title}** "
                f"({pitch_txt}){who}"
            )
        else:
            lines.append("Nothing is currently singing.")
        if q:
            lines.append("")
            lines.append(f"**Up next ({len(q)}):**")
            for idx, entry in enumerate(list(q)[:12], start=1):
                pitch_note = (
                    f" · {format_pitch_shift(entry.parsed.pitch_semitones)}"
                    if entry.parsed.pitch_semitones != 0
                    else ""
                )
                lines.append(
                    f"`{idx}.` **{entry.title}**{pitch_note} — {entry.requester}"
                )
            extra = len(q) - 12
            if extra > 0:
                lines.append(f"-# …and {extra} more in karaoke queue")
        else:
            lines.append(
                "-# Karaoke queue is empty — use `?karaoke <song>` or click "
                "**🎤 Queue** to line up the next track!"
            )
        return "\n".join(lines)

    async def _clear_message_view(self, msg: discord.Message) -> None:
        with contextlib.suppress(discord.HTTPException):
            await msg.edit(view=None)

    async def shutdown(self) -> None:
        pending_tasks: list[asyncio.Task[Any]] = []
        current = asyncio.current_task()
        for state in self.sessions.values():
            task = state.teleprompter_task
            if task is not None and not task.done() and task is not current:
                pending_tasks.append(task)
        for task in self._advance_tasks.values():
            if not task.done() and task is not current:
                pending_tasks.append(task)
        all_gids = set(self.sessions) | set(self.queues) | set(self._advance_tasks)
        for gid in list(all_gids):
            self.stop_guild(gid)
        if pending_tasks:
            for task in pending_tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*pending_tasks, return_exceptions=True)
        if self._cleanup_tasks:
            cleanup = list(self._cleanup_tasks)
            for task in cleanup:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*cleanup, return_exceptions=True)
            self._cleanup_tasks.clear()
        await self.search_coordinator.close()
        if self.beam_server is not None:
            await self.beam_server.stop()
        self.search_index.close()

    @override
    async def cog_unload(self) -> None:
        await self.shutdown()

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
            self.beam_server = KaraokeBeamServer(search_index=self.search_index)
        if not self.beam_server.is_running:
            with contextlib.suppress(OSError):
                await self.beam_server.start()
        return self.beam_server if self.beam_server.is_running else None

    def set_lyric_offset(self, session_key: int, offset_sec: float) -> float | None:
        state = self.sessions.get(session_key)
        if state is None:
            return None
        state.lyric_offset_sec = round(max(-15.0, min(15.0, offset_sec)), 2)
        if self.beam_server is not None and state.doc is not None:
            self.beam_server.broadcast_document_patch(
                session_key,
                list(range(len(state.doc.phrases))),
                lyric_offset_sec=state.lyric_offset_sec,
            )
        if isinstance(state.controller_view, KaraokeControlView):
            state.controller_view.sync_items()
        state.teleprompter_wake.set()
        return state.lyric_offset_sec

    async def toggle_pause_live(
        self, guild: discord.Guild, paused: bool | None = None
    ) -> str | None:
        state = self.sessions.get(guild.id)
        if state is None or state.mode != "vc":
            return None
        mixer = self.hub.mixer_for(guild.id)
        if paused is None:
            result = mixer.toggle_music_pause()
            if result is None:
                return None
            new_paused = result
        else:
            if not mixer.set_music_paused(paused=paused):
                return None
            new_paused = paused
        self.arbiter.apply(guild.id, SetOwnerPaused("karaoke", new_paused))
        if isinstance(state.controller_view, KaraokeControlView):
            state.controller_view.sync_items()
        state.teleprompter_wake.set()
        return (
            f"⏸️ Paused **{state.title}**."
            if new_paused
            else f"▶️ Resumed **{state.title}**."
        )

    async def replay_current_live(self, guild: discord.Guild) -> str | None:
        """Restart the active VC karaoke track from 0:00 instantaneously."""
        async with self._guild_lock(guild.id):
            state = self.sessions.get(guild.id)
            if state is None or state.mode != "vc" or not state.active_wav:
                return None
            vc = guild_voice_client(guild)
            if vc is None or not vc.is_connected():
                return None
            mixer = self.hub.mixer_for(guild.id)
            loop = asyncio.get_running_loop()
            done_event = asyncio.Event()
            state.done_event = done_event
            state.seek_base_sec = 0.0
            source = PCM48AudioSource(state.active_wav, start_frame=0)
            self.hub.play_music(
                guild.id,
                vc,
                source,
                on_done=lambda: loop.call_soon_threadsafe(done_event.set),
            )
            mixer.set_music_paused(paused=False)
            self.arbiter.apply(guild.id, SetOwnerPaused("karaoke", False))
            if isinstance(state.controller_view, KaraokeControlView):
                state.controller_view.sync_items()
            state.teleprompter_wake.set()
            return state.title

    async def repost_live_controller(
        self, ctx: commands.Context[commands.Bot], guild: discord.Guild
    ) -> bool:
        state = self.sessions.get(guild.id)
        if state is None or state.mode != "vc":
            return False
        old_msg = state.controller_msg
        old_view = state.controller_view
        if old_view is not None:
            old_view.stop()
        if old_msg is not None:
            with contextlib.suppress(discord.HTTPException):
                await old_msg.edit(view=None)
        mixer = self.hub.mixer_for(guild.id)
        view = KaraokeControlView(self, guild)
        msg = await ctx.reply(
            self._render_teleprompter_text(state, mixer),
            view=view,
            allowed_mentions=ui.NONE,
        )
        state.controller_view = view
        state.controller_msg = msg
        state.teleprompter_wake.set()
        return True

    def nudge_lyric_offset(self, session_key: int, delta_sec: float) -> float | None:
        state = self.sessions.get(session_key)
        if state is None:
            return None
        return self.set_lyric_offset(session_key, state.lyric_offset_sec + delta_sec)

    async def _announce_pitch_change(
        self,
        channel: Any,
        *,
        actor: Any,
        old_semi: int,
        new_semi: int,
    ) -> None:
        if actor is None or channel is None or not can_post(channel):
            return
        if not callable(getattr(channel, "send", None)):
            return
        notice = format_pitch_change_notice(actor, old_semi, new_semi)
        with contextlib.suppress(discord.HTTPException):
            await channel.send(
                notice,
                allowed_mentions=ui.NONE,
                delete_after=PITCH_NOTICE_DELETE_AFTER,
            )

    async def adjust_pitch_live(
        self,
        guild: discord.Guild,
        *,
        delta: int | None = None,
        target: int | None = None,
        actor: Any = None,
        channel: Any = None,
    ) -> str | None:
        """Transpose the active VC karaoke track without losing playback position."""
        async with self._guild_lock(guild.id):
            state = self.sessions.get(guild.id)
            if state is None:
                return "No active karaoke session."
            old_semi = state.pitch_semitones
            new_semi = _clamp_semitones(
                target if target is not None else old_semi + (delta or 0)
            )
            if new_semi == old_semi:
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
            notice_channel = channel or getattr(state.controller_msg, "channel", None)
            await self._announce_pitch_change(
                notice_channel,
                actor=actor,
                old_semi=old_semi,
                new_semi=new_semi,
            )
            return None

    async def rerender_text_session(
        self,
        session_key: int,
        *,
        pitch_delta: int | None = None,
        pitch_target: int | None = None,
        offset_delta: float | None = None,
        offset_target: float | None = None,
        channel: Any = None,
        actor: Any = None,
    ) -> str | None:
        """Re-render a text-channel karaoke video after a pitch or sync change."""
        state = self.sessions.get(session_key)
        if state is None:
            return "That karaoke session is no longer active."

        old_semi = state.pitch_semitones
        new_semi = old_semi
        if pitch_target is not None:
            new_semi = _clamp_semitones(pitch_target)
        elif pitch_delta is not None:
            new_semi = _clamp_semitones(old_semi + pitch_delta)

        new_off = state.lyric_offset_sec
        if offset_target is not None:
            new_off = round(max(-15.0, min(15.0, offset_target)), 2)
        elif offset_delta is not None:
            new_off = round(
                max(-15.0, min(15.0, state.lyric_offset_sec + offset_delta)), 2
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
            state.active_wav = await asyncio.to_thread(
                pitch_shift_wav_ffmpeg, state.analysis.instrumental_wav, new_semi
            )
            state.pitch_semitones = new_semi
        state.lyric_offset_sec = new_off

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
            tag = f"_p{new_semi:+d}" if new_semi != 0 else ""
            with contextlib.suppress(discord.HTTPException):
                await channel.send(
                    file=discord.File(
                        io.BytesIO(media_bytes),
                        filename=f"{safe_name}{tag}_karaoke.{media_ext}",
                    ),
                    allowed_mentions=ui.NONE,
                )
        if new_semi != old_semi:
            notice_channel = channel or getattr(state.controller_msg, "channel", None)
            await self._announce_pitch_change(
                notice_channel,
                actor=actor,
                old_semi=old_semi,
                new_semi=new_semi,
            )
        return None

    async def rerender_text_session_pitch(
        self,
        session_key: int,
        *,
        delta: int | None = None,
        target: int | None = None,
        channel: Any = None,
        actor: Any = None,
    ) -> str | None:
        return await self.rerender_text_session(
            session_key,
            pitch_delta=delta,
            pitch_target=target,
            channel=channel,
            actor=actor,
        )

    async def _render_text_media(self, state: GuildKaraokeState) -> tuple[bytes, str]:
        pcm48 = await asyncio.to_thread(wav_to_pcm48_stereo, state.active_wav)
        lines = state.effective_lines()
        pitch_label = format_pitch_shift(state.pitch_semitones)
        sync_label = (
            f" · Lyrics {format_sync_offset(state.lyric_offset_sec)}"
            if abs(state.lyric_offset_sec) >= 0.01
            else ""
        )
        label = f"Synced Karaoke · {pitch_label}{sync_label}"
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
        pitch_str = f"🎹 {format_pitch_shift(state.pitch_semitones)}"
        sync_str = (
            f" · ⏱️ Lyrics: {format_sync_offset(state.lyric_offset_sec)}"
            if abs(state.lyric_offset_sec) >= 0.01
            else ""
        )
        bar = _progress_bar(elapsed, dur)
        req_str = f" · by **{state.requester}**" if state.requester else ""
        lines_out = [
            f"## 🎤 Karaoke · **{state.title}**",
            f"{status} · {pitch_str}{sync_str}{req_str}",
            f"`{bar}` `{_fmt_mmss(elapsed)} / {_fmt_mmss(dur)}`",
        ]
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
        q = self.queues.get(state.guild_id)
        if q:
            lines_out.append("")
            lines_out.append(f"**🎤 Up next ({len(q)}):**")
            for idx, entry in enumerate(list(q)[:4], start=1):
                pitch_note = (
                    f" ({format_pitch_shift(entry.parsed.pitch_semitones)})"
                    if entry.parsed.pitch_semitones != 0
                    else ""
                )
                lines_out.append(
                    f"`{idx}.` {entry.title}{pitch_note} — {entry.requester}"
                )
            extra = len(q) - 4
            if extra > 0:
                lines_out.append(f"-# …and {extra} more in karaoke queue")
        else:
            lines_out.append(
                "-# Line up the next song with `?karaoke <song>` or **🎤 Queue**"
            )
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
                "queue": [
                    e.title for e in list(self.queues.get(state.guild_id, ()))[:8]
                ],
                "beam_url": self._public_beam_url(state.guild_id),
            },
        )

    async def refresh_controller_interaction(
        self, interaction: discord.Interaction, guild: discord.Guild
    ) -> None:
        state = self.sessions.get(guild.id)
        if state is None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.edit_message(
                    content="🎤 No active karaoke session.", view=None
                )
            return
        mixer = self.hub.mixer_for(guild.id)
        state.teleprompter_wake.set()
        self._publish_discord_stage(state, mixer)
        text = self._render_teleprompter_text(state, mixer)
        if not interaction.response.is_done():
            try:
                await interaction.response.edit_message(
                    content=text,
                    view=state.controller_view,
                    allowed_mentions=ui.NONE,
                )
                return
            except (discord.NotFound, discord.HTTPException):
                log.debug(
                    "Karaoke interaction edit failed in guild %s; falling back",
                    guild.id,
                )
        if state.controller_msg is not None:
            try:
                await state.controller_msg.edit(
                    content=text,
                    view=state.controller_view,
                    allowed_mentions=ui.NONE,
                )
            except discord.NotFound:
                if state.controller_view is not None:
                    state.controller_view.stop()
                state.controller_msg = None
                state.controller_view = None
            except discord.HTTPException:
                pass

    def _cleanup_state_resources(
        self, state: GuildKaraokeState, *, clear_msg_view: bool = True
    ) -> None:
        state.done_event.set()
        state.teleprompter_wake.set()
        if (
            state.teleprompter_task is not None
            and not state.teleprompter_task.done()
            and state.teleprompter_task is not asyncio.current_task()
        ):
            state.teleprompter_task.cancel()
        state.teleprompter_task = None
        if state.controller_view is not None:
            state.controller_view.stop()
        state.controller_view = None
        old_msg = state.controller_msg
        state.controller_msg = None
        if clear_msg_view and old_msg is not None:
            with contextlib.suppress(RuntimeError):
                loop = asyncio.get_running_loop()
                task = loop.create_task(self._clear_message_view(old_msg))
                self._cleanup_tasks.add(task)
                task.add_done_callback(self._cleanup_tasks.discard)
        if state.temp_dir is not None:
            shutil.rmtree(state.temp_dir, ignore_errors=True)
            state.temp_dir = None

    def _prune_idle_lock(self, session_key: int) -> None:
        lock = self._locks.get(session_key)
        if (
            lock is not None
            and not lock.locked()
            and session_key not in self.sessions
            and not self.queues.get(session_key)
        ):
            self._locks.pop(session_key, None)

    def stop_guild(self, guild_id: int, *, clear_queue: bool = True) -> bool:
        was_owner = self.arbiter.owner_of(guild_id) == "karaoke"
        state = self.sessions.pop(guild_id, None)
        had_queue = False
        had_advance = False
        if clear_queue:
            self._queue_gen[guild_id] = self._queue_gen.get(guild_id, 0) + 1
            self._cancel_queue_prefetch(guild_id)
            q = self.queues.pop(guild_id, None)
            had_queue = bool(q)
            adv = self._advance_tasks.pop(guild_id, None)
            if adv is not None and not adv.done() and adv is not asyncio.current_task():
                had_advance = True
                adv.cancel()
        if state is None and not was_owner and not had_queue and not had_advance:
            self._prune_idle_lock(guild_id)
            return False
        self.arbiter.apply(guild_id, ReleaseOwner("karaoke"))
        touch_mixer = was_owner or (state is not None and state.mode == "vc")
        stopped = False
        if touch_mixer:
            mixer = self.hub.mixer_for(guild_id)
            mixer.set_clock_callback(None)
            mixer.set_karaoke_mode(False)
            stopped = mixer.stop_music()
        if self.beam_server is not None and (state is not None or was_owner):
            self.beam_server.clear_session(guild_id)
        if state is None:
            self._prune_idle_lock(guild_id)
            return stopped or had_queue or had_advance or was_owner
        state.stop_requested = True
        self._cleanup_state_resources(state, clear_msg_view=True)
        self._prune_idle_lock(guild_id)
        if self.stage is not None and touch_mixer:
            self.stage.publish(
                guild_id,
                activity="idle",
                phase="idle",
                title="Capyslop VC Stage",
                subtitle="Karaoke finished",
                payload={},
            )
        return True

    def _schedule_queue_advance(
        self, guild: discord.Guild, finished_state: GuildKaraokeState
    ) -> None:
        guild_id = guild.id
        if self.sessions.get(guild_id) is finished_state:
            self.sessions.pop(guild_id, None)
        prev_msg = finished_state.controller_msg
        self._cleanup_state_resources(finished_state, clear_msg_view=False)
        old_adv = self._advance_tasks.get(guild_id)
        if old_adv is not None and not old_adv.done():
            old_adv.cancel()
        gen = self._queue_gen.get(guild_id, 0)
        task = asyncio.create_task(
            self._advance_queue_loop(guild, prev_msg=prev_msg, expected_gen=gen)
        )
        self._advance_tasks[guild_id] = task

        def _clear_adv(t: asyncio.Task[None], gid: int = guild_id) -> None:
            if self._advance_tasks.get(gid) is t:
                self._advance_tasks.pop(gid, None)

        task.add_done_callback(_clear_adv)

    async def _advance_queue_loop(
        self,
        guild: discord.Guild,
        *,
        prev_msg: discord.Message | None,
        expected_gen: int,
    ) -> None:
        guild_id = guild.id
        try:
            while self._queue_gen.get(guild_id, 0) == expected_gen:
                q = self.queues.get(guild_id)
                if not q:
                    break
                vc = guild_voice_client(guild)
                if vc is None or not vc.is_connected():
                    self.stop_guild(guild_id)
                    return
                entry = q.popleft()
                if not q:
                    self.queues.pop(guild_id, None)
                prefetched_track = await default_governor().consume(
                    self._queue_prefetch_key(guild_id, entry),
                    scope=self._queue_prefetch_scope(guild_id),
                    expected_epoch=expected_gen,
                )
                active_track = (
                    prefetched_track
                    if isinstance(prefetched_track, music.Track)
                    else entry.track
                )
                self._schedule_queue_prefetch(guild_id)
                status_msg = prev_msg
                prev_msg = None
                pitch_hint = format_pitch_shift(entry.parsed.pitch_semitones)
                load_text = (
                    f"🎤 Loading next karaoke song: **{entry.title}** "
                    f"(requested by **{entry.requester}** · {pitch_hint})…"
                )
                if status_msg is not None:
                    with contextlib.suppress(discord.HTTPException):
                        await status_msg.edit(
                            content=load_text,
                            view=None,
                            allowed_mentions=ui.NONE,
                        )
                elif entry.channel is not None:
                    with contextlib.suppress(discord.HTTPException):
                        status_msg = await entry.channel.send(
                            load_text, allowed_mentions=ui.NONE
                        )
                started = await self._prepare_and_start_vc_session(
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
                # Preparation failed; reuse the message for the next queued song if any
                prev_msg = None
            if (
                self._queue_gen.get(guild_id, 0) == expected_gen
                and guild_id not in self.sessions
            ):
                if prev_msg is not None:
                    with contextlib.suppress(discord.HTTPException):
                        await prev_msg.edit(
                            content="🎤 Karaoke queue finished.",
                            view=None,
                            allowed_mentions=ui.NONE,
                        )
                self.stop_guild(guild_id)
        except asyncio.CancelledError:
            raise
        finally:
            if self._advance_tasks.get(guild_id) is asyncio.current_task():
                self._advance_tasks.pop(guild_id, None)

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
                    try:
                        await msg.edit(
                            content=text,
                            view=state.controller_view,
                            allowed_mentions=ui.NONE,
                        )
                    except discord.NotFound:
                        if state.controller_view is not None:
                            state.controller_view.stop()
                        state.controller_msg = None
                        state.controller_view = None
                    except discord.HTTPException:
                        pass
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
            if self.sessions.get(state.guild_id) is state:
                has_next = (
                    not state.stop_requested
                    and state.mode == "vc"
                    and state.guild is not None
                    and bool(self.queues.get(state.guild_id))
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
                    self._schedule_queue_advance(state.guild, state)
                else:
                    msg = state.controller_msg
                    if msg is not None:
                        done_text = (
                            f"⏭️ Skipped karaoke: **{state.title}**."
                            if state.skip_requested
                            else f"🎤 Karaoke finished: **{state.title}**."
                        )
                        with contextlib.suppress(discord.HTTPException):
                            await msg.edit(
                                content=done_text,
                                view=None,
                                allowed_mentions=ui.NONE,
                            )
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
        beam_url = self._public_beam_url(state.guild_id)
        if beam_url:
            lines_out.append(f"📺 Synced web stage: {beam_url}")
        lines_out.append(
            "-# Follow the glowing pitch lane & lyrics below · use **Lower / Higher "
            "Pitch** if the song feels too high/low, or **Lyrics Earlier / Later** "
            "to nudge timing."
        )
        return "\n".join(lines_out)

    async def promote_text_session_to_vc(
        self,
        guild: discord.Guild,
        channel: discord.VoiceChannel | discord.StageChannel,
        controller_msg: discord.Message | None,
    ) -> str | None:
        """Promote a ready text-channel karaoke session into live VC playback."""
        async with self._guild_lock(guild.id):
            state = self.sessions.get(guild.id)
            if state is None:
                return "That karaoke session is no longer active."
            if state.mode == "vc":
                return "Karaoke is already live in voice chat."
            vc = guild_voice_client(guild)
            if vc is None or not vc.is_connected():
                vc = await self.tts._connect_channel(guild, channel)
                if vc is None:
                    return "Could not join your voice channel."
            if self.sessions.get(guild.id) is not state or state.mode == "vc":
                return None

            self.arbiter.apply(guild.id, ClaimKaraoke(channel.id))
            music_stop = getattr(self.tts, "music_stop", None)
            if music_stop is not None:
                with contextlib.suppress(Exception):
                    music_stop(guild)
            gameshow_stop = getattr(self.tts, "gameshow_stop", None)
            if gameshow_stop is not None:
                with contextlib.suppress(Exception):
                    gameshow_stop(guild.id)
            mixer = self.hub.mixer_for(guild.id)
            mixer.set_karaoke_mode(True, backing_gain=1.0)
            mixer.set_karaoke_muted(True)

            eff_lines = state.effective_lines()
            beam = await self._ensure_optional_beam_server()
            if beam is not None:
                if state.doc is not None:
                    beam.set_session(
                        KaraokeBeamSession.from_document(
                            guild_id=guild.id,
                            doc=state.doc,
                            karaoke_muted=True,
                            backend=state.analysis.backend,
                            alignment_offset_sec=(
                                state.analysis.alignment_offset_sec
                                + state.lyric_offset_sec
                            ),
                            lyric_offset_sec=state.lyric_offset_sec,
                            mode="vc",
                            audio_ogg=None,
                        )
                    )
                else:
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
                                state.analysis.alignment_offset_sec
                                + state.lyric_offset_sec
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
            state.guild = guild
            state.mode = "vc"
            state.seek_base_sec = 0.0
            source = PCM48AudioSource(state.active_wav)
            self.hub.play_music(
                guild.id,
                vc,
                source,
                on_done=lambda: loop.call_soon_threadsafe(done_event.set),
            )

            if (
                state.teleprompter_task is not None
                and not state.teleprompter_task.done()
            ):
                state.teleprompter_task.cancel()
            if state.controller_view is not None:
                state.controller_view.stop()
            view = KaraokeControlView(self, guild)
            state.controller_view = view
            if controller_msg is not None:
                state.controller_msg = controller_msg
                view.message = controller_msg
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

    def _is_vc_karaoke_busy(self, guild_id: int) -> bool:
        state = self.sessions.get(guild_id)
        if state is not None and state.mode == "vc":
            return True
        adv = self._advance_tasks.get(guild_id)
        return adv is not None and not adv.done()

    def _voice_conflict_message(
        self, guild: discord.Guild, user_channel: Any
    ) -> str | None:
        vc = guild_voice_client(guild)
        if vc is None or not vc.is_connected() or user_channel is None:
            return None
        cur_ch = getattr(vc, "channel", None)
        if cur_ch is None or cur_ch == user_channel:
            return None
        owner = self.arbiter.owner_of(guild.id)
        if owner is None:
            return None
        members = getattr(cur_ch, "members", None) or ()
        if not any(not getattr(m, "bot", False) for m in members):
            return None
        label = getattr(cur_ch, "mention", None) or f"#{getattr(cur_ch, 'name', 'VC')}"
        return f"I'm currently active in {label} — join there or stop playback first!"

    async def _prepare_and_start_vc_session(
        self,
        guild: discord.Guild,
        vc: discord.VoiceClient,
        *,
        title: str,
        requester: str,
        parsed: KaraokeArgs,
        track: music.Track,
        lyrics_raw: str,
        chosen_lrc: LrcCandidate | None,
        status_msg: discord.Message | None,
        fallback_channel: discord.abc.Messageable | None,
        expected_gen: int | None = None,
    ) -> bool:
        guild_id = guild.id
        if (
            expected_gen is not None
            and self._queue_gen.get(guild_id, 0) != expected_gen
        ):
            return False
        if track.webpage_url and (
            not track.stream_url
            or time.monotonic() - track.fetched_at > music.STREAM_URL_TTL
        ):
            try:
                track = await music.refresh_track(track)
            except music.MusicError as exc:
                if status_msg is not None:
                    with contextlib.suppress(discord.HTTPException):
                        await status_msg.edit(
                            content=f"⚠️ Could not refresh **{title}**: {exc}",
                            view=None,
                            allowed_mentions=ui.NONE,
                        )
                return False
        if (
            expected_gen is not None
            and self._queue_gen.get(guild_id, 0) != expected_gen
        ):
            return False
        temp_dir = Path(tempfile.mkdtemp(prefix="capyslop-karaoke-"))
        audio_path = temp_dir / "source.wav"
        try:
            if status_msg is not None:
                with contextlib.suppress(discord.HTTPException):
                    await status_msg.edit(
                        content=f"⬇️ Downloading audio for **{title}**…",
                        view=None,
                        allowed_mentions=ui.NONE,
                    )
            await download_stream_to_wav(track, audio_path)
            if (
                expected_gen is not None
                and self._queue_gen.get(guild_id, 0) != expected_gen
            ):
                shutil.rmtree(temp_dir, ignore_errors=True)
                return False
            if status_msg is not None:
                with contextlib.suppress(discord.HTTPException):
                    await status_msg.edit(
                        content=(
                            f"🎚️ Separating vocals & syncing lyrics for **{title}**…"
                        ),
                        view=None,
                        allowed_mentions=ui.NONE,
                    )
            analysis = await analyze_track(audio_path, lyrics_raw)
            if (
                expected_gen is not None
                and self._queue_gen.get(guild_id, 0) != expected_gen
            ):
                shutil.rmtree(temp_dir, ignore_errors=True)
                return False
            if parsed.pitch_semitones != 0 and status_msg is not None:
                with contextlib.suppress(discord.HTTPException):
                    await status_msg.edit(
                        content=(
                            f"🎹 Transposing **{title}** "
                            f"({format_pitch_shift(parsed.pitch_semitones)})…"
                        ),
                        view=None,
                        allowed_mentions=ui.NONE,
                    )
            active_wav = (
                await asyncio.to_thread(
                    pitch_shift_wav_ffmpeg,
                    analysis.instrumental_wav,
                    parsed.pitch_semitones,
                )
                if parsed.pitch_semitones != 0
                else analysis.instrumental_wav
            )
        except asyncio.CancelledError:
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise
        except Exception as exc:
            log.warning("Karaoke preparation failed for %r", title, exc_info=True)
            if status_msg is not None:
                with contextlib.suppress(discord.HTTPException):
                    await status_msg.edit(
                        content=(
                            f"⚠️ Karaoke preparation failed for **{title}**: `{exc}`"
                        ),
                        view=None,
                        allowed_mentions=ui.NONE,
                    )
            shutil.rmtree(temp_dir, ignore_errors=True)
            return False

        if (
            expected_gen is not None
            and self._queue_gen.get(guild_id, 0) != expected_gen
        ):
            shutil.rmtree(temp_dir, ignore_errors=True)
            return False
        if not vc.is_connected():
            shutil.rmtree(temp_dir, ignore_errors=True)
            if status_msg is not None:
                with contextlib.suppress(discord.HTTPException):
                    await status_msg.edit(
                        content="⚠️ Disconnected from voice while loading karaoke.",
                        view=None,
                        allowed_mentions=ui.NONE,
                    )
            return False

        track_id = uuid.uuid4().hex[:12]
        beam = await self._ensure_optional_beam_server()
        artist_name = chosen_lrc.artist_name if chosen_lrc is not None else ""
        doc = KaraokeDocument.from_lyric_lines(
            track_id=track_id,
            title=title,
            artist=artist_name,
            lines=analysis.lines,
            duration_sec=analysis.duration_sec,
        )
        doc.disambiguate_with_vocal_timings()
        self.search_index.upsert_document(doc)

        async with self._guild_lock(guild_id):
            if (
                expected_gen is not None
                and self._queue_gen.get(guild_id, 0) != expected_gen
            ):
                shutil.rmtree(temp_dir, ignore_errors=True)
                return False
            if not vc.is_connected():
                shutil.rmtree(temp_dir, ignore_errors=True)
                return False
            # If another VC karaoke started while we were preparing, queue instead!
            if expected_gen is None and self._is_vc_karaoke_busy(guild_id):
                shutil.rmtree(temp_dir, ignore_errors=True)
                q = self._queue(guild_id)
                if len(q) >= MAX_KARAOKE_QUEUE:
                    if status_msg is not None:
                        with contextlib.suppress(discord.HTTPException):
                            await status_msg.edit(
                                content=(
                                    "🎤 Karaoke queue is full "
                                    f"(max {MAX_KARAOKE_QUEUE} songs)."
                                ),
                                view=None,
                                allowed_mentions=ui.NONE,
                            )
                    return False
                q.append(
                    QueuedKaraokeTrack(
                        title=title,
                        requester=requester,
                        parsed=parsed,
                        track=track,
                        lyrics_raw=lyrics_raw,
                        chosen_lrc=chosen_lrc,
                        channel=fallback_channel,
                    )
                )
                cur = self.sessions.get(guild_id)
                if cur is not None:
                    if isinstance(cur.controller_view, KaraokeControlView):
                        cur.controller_view.sync_items()
                    cur.teleprompter_wake.set()
                if status_msg is not None:
                    with contextlib.suppress(discord.HTTPException):
                        await status_msg.edit(
                            content=(
                                f"🎤 Queued **#{len(q)}** for Karaoke: **{title}** "
                                f"({format_pitch_shift(parsed.pitch_semitones)} · "
                                f"requested by **{requester}**)."
                            ),
                            view=None,
                            allowed_mentions=ui.NONE,
                        )
                return True

            self.stop_guild(guild_id, clear_queue=False)
            vch_id = int(getattr(getattr(vc, "channel", None), "id", 0) or 0)
            self.arbiter.apply(guild_id, ClaimKaraoke(vch_id))
            music_stop = getattr(self.tts, "music_stop", None)
            if music_stop is not None:
                with contextlib.suppress(Exception):
                    music_stop(guild)
            gameshow_stop = getattr(self.tts, "gameshow_stop", None)
            if gameshow_stop is not None:
                with contextlib.suppress(Exception):
                    gameshow_stop(guild_id)
            mixer = self.hub.mixer_for(guild_id)
            mixer.set_karaoke_mode(True, backing_gain=1.0)
            mixer.set_karaoke_muted(True)

            loop = asyncio.get_running_loop()
            done_event = asyncio.Event()
            state = GuildKaraokeState(
                guild_id=guild_id,
                track_id=track_id,
                title=title,
                analysis=analysis,
                done_event=done_event,
                pitch_semitones=parsed.pitch_semitones,
                lyric_offset_sec=parsed.lyric_offset_sec,
                active_wav=active_wav,
                mode="vc",
                temp_dir=temp_dir,
                doc=doc,
                guild=guild,
                requester=requester,
            )

            if beam is not None:
                beam.set_session(
                    KaraokeBeamSession.from_document(
                        guild_id=guild_id,
                        doc=doc,
                        karaoke_muted=True,
                        backend=analysis.backend,
                        alignment_offset_sec=(
                            analysis.alignment_offset_sec + parsed.lyric_offset_sec
                        ),
                        lyric_offset_sec=parsed.lyric_offset_sec,
                        mode="vc",
                    )
                )

            def _on_clock(snap: MixerClockSnapshot) -> None:
                if beam is not None:
                    beam.update_clock(guild_id, snap)
                if not snap.has_music:
                    loop.call_soon_threadsafe(state.teleprompter_wake.set)

            mixer.set_clock_callback(_on_clock)

            source = PCM48AudioSource(active_wav)
            self.hub.play_music(
                guild_id,
                vc,
                source,
                on_done=lambda: loop.call_soon_threadsafe(done_event.set),
            )

            self.sessions[guild_id] = state
            view = KaraokeControlView(self, guild)
            state.controller_view = view
            if status_msg is None and fallback_channel is not None:
                with contextlib.suppress(discord.HTTPException):
                    status_msg = await fallback_channel.send(
                        self._render_teleprompter_text(state, mixer),
                        view=view,
                        allowed_mentions=ui.NONE,
                    )
            state.controller_msg = status_msg
            view.message = status_msg
            self._publish_discord_stage(state, mixer)
            if status_msg is not None:
                with contextlib.suppress(discord.HTTPException):
                    await status_msg.edit(
                        content=self._render_teleprompter_text(state, mixer),
                        view=view,
                        allowed_mentions=ui.NONE,
                    )
            state.teleprompter_task = asyncio.create_task(
                self._teleprompter_loop(state, mixer)
            )
            return True

    async def enqueue_from_interaction(
        self,
        interaction: discord.Interaction,
        guild: discord.Guild,
        query: str,
        *,
        pitch_semitones: int = 0,
    ) -> str:
        vc = guild_voice_client(guild)
        if vc is None or not vc.is_connected():
            vstate = getattr(interaction.user, "voice", None)
            ch = getattr(vstate, "channel", None)
            if ch is None:
                return "Join a voice channel first!"
            vc = await self.tts._connect_channel(guild, ch)
            if vc is None:
                return "Could not join your voice channel."
        q = self._queue(guild.id)
        if len(q) >= MAX_KARAOKE_QUEUE:
            return f"🎤 Karaoke queue is full (max {MAX_KARAOKE_QUEUE} songs)."

        parsed = KaraokeArgs(query=query, pitch_semitones=pitch_semitones)
        requester = interaction.user.display_name
        chosen_lrc: LrcCandidate | None = None
        lyrics_raw = ""
        is_direct_url = "://" in query
        if not is_direct_url:
            lrc_candidates = await search_lrclib_candidates(
                query, limit=6, search_index=self.search_index
            )
            if lrc_candidates:
                chosen_lrc = lrc_candidates[0]
        if chosen_lrc is not None:
            lyrics_raw = chosen_lrc.lyrics_text
            try:
                track = await extract_best_matched_track(chosen_lrc, requester)
            except music.MusicError as exc:
                return f"⚠️ {exc}"
            display_title = chosen_lrc.display_title
        else:
            try:
                track = await music.extract_track(query, requester)
            except music.MusicError as exc:
                return f"⚠️ {exc}"
            display_title = track.title
            fetched = await fetch_lyrics_lrclib(track.title, track.duration)
            if fetched:
                lyrics_raw = fetched
        if not lyrics_raw:
            return (
                f"⚠️ Could not find lyrics for **{display_title}**. "
                "Try including the artist name!"
            )

        msg_ch = (
            interaction.channel
            if isinstance(interaction.channel, discord.abc.Messageable)
            else None
        )
        if self._is_vc_karaoke_busy(guild.id):
            async with self._guild_lock(guild.id):
                if self._is_vc_karaoke_busy(guild.id):
                    q_now = self._queue(guild.id)
                    if len(q_now) >= MAX_KARAOKE_QUEUE:
                        return (
                            f"🎤 Karaoke queue is full (max {MAX_KARAOKE_QUEUE} songs)."
                        )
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
                    pos = len(q_now)
                    cur = self.sessions.get(guild.id)
                    if cur is not None:
                        if isinstance(cur.controller_view, KaraokeControlView):
                            cur.controller_view.sync_items()
                        cur.teleprompter_wake.set()
                    return (
                        f"🎤 Queued **#{pos}** for Karaoke: **{display_title}** "
                        f"({format_pitch_shift(pitch_semitones)})!"
                    )

        started = await self._prepare_and_start_vc_session(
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
        if low in ("queue", "q", "list"):
            await ctx.reply(
                self.render_queue_text(session_key), allowed_mentions=ui.NONE
            )
            return
        if low in ("skip", "next"):
            has_more = bool(self.queues.get(session_key))
            if self.skip_track(session_key):
                msg = (
                    "⏭️ Skipping to the next karaoke song…"
                    if has_more
                    else "⏭️ Skipped karaoke song."
                )
                await ctx.reply(msg, allowed_mentions=ui.NONE)
            else:
                await ctx.reply(
                    "No active VC karaoke session to skip.", allowed_mentions=ui.NONE
                )
            return
        if low == "clear":
            cleared = self.clear_queue(session_key)
            if cleared:
                await ctx.reply(
                    f"🗑️ Cleared **{cleared}** song(s) from the karaoke queue.",
                    allowed_mentions=ui.NONE,
                )
            else:
                await ctx.reply(
                    "The karaoke queue is already empty.", allowed_mentions=ui.NONE
                )
            return
        if len(parts) == 2 and parts[0].casefold() in ("remove", "rm", "del"):
            if not parts[1].isdigit():
                await ctx.reply(
                    "Usage: `?karaoke remove <number>` (see `?karaoke queue`).",
                    allowed_mentions=ui.NONE,
                )
                return
            removed = self.remove_queued_track(session_key, int(parts[1]) - 1)
            if removed is None:
                await ctx.reply(
                    "That position is not in the karaoke queue.",
                    allowed_mentions=ui.NONE,
                )
            else:
                await ctx.reply(
                    f"🗑️ Removed **{removed.title}** from the karaoke queue.",
                    allowed_mentions=ui.NONE,
                )
            return
        if low in ("np", "nowplaying", "status"):
            if guild is not None and await self.repost_live_controller(ctx, guild):
                return
            await ctx.reply(
                self.render_queue_text(session_key), allowed_mentions=ui.NONE
            )
            return
        if low in ("replay", "restart"):
            if guild is None:
                await ctx.reply(
                    "No live VC karaoke session is running.", allowed_mentions=ui.NONE
                )
                return
            replayed = await self.replay_current_live(guild)
            if replayed is None:
                await ctx.reply(
                    "No live VC karaoke session is running.", allowed_mentions=ui.NONE
                )
                return
            await ctx.reply(
                f"🔁 Restarted **{replayed}** from `0:00`!", allowed_mentions=ui.NONE
            )
            return
        if low in ("stop", "end", "off"):
            if self.stop_guild(session_key):
                await ctx.reply("⏹️ Karaoke stopped.", allowed_mentions=ui.NONE)
            else:
                await ctx.reply(
                    "No karaoke session is running.", allowed_mentions=ui.NONE
                )
            return
        if low in ("pause", "resume"):
            if guild is None:
                await ctx.reply(
                    "No live VC karaoke session is running.", allowed_mentions=ui.NONE
                )
                return
            notice = await self.toggle_pause_live(guild, paused=(low == "pause"))
            if notice is None:
                await ctx.reply(
                    "No live VC karaoke session is running.", allowed_mentions=ui.NONE
                )
                return
            await ctx.reply(notice, allowed_mentions=ui.NONE)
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
                    "Usage: `?karaoke pitch <steps>` "
                    "(e.g. `?karaoke pitch -2` for lower or `+2` for higher).",
                    allowed_mentions=ui.NONE,
                )
                return
            if state.mode == "vc" and guild is not None:
                old_semi = state.pitch_semitones
                await self.adjust_pitch_live(guild, target=target_semi)
                notice = (
                    format_pitch_change_notice(ctx.author, old_semi, target_semi)
                    if target_semi != old_semi
                    else f"🎹 Pitch is already **{format_pitch_shift(target_semi)}**."
                )
                await ctx.reply(
                    notice,
                    allowed_mentions=ui.NONE,
                    delete_after=PITCH_NOTICE_DELETE_AFTER,
                )
            else:
                await self.rerender_text_session(
                    session_key,
                    pitch_target=target_semi,
                    channel=ctx.channel,
                    actor=ctx.author,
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
                    "Usage: `?karaoke sync <seconds>` "
                    "(negative = lyrics earlier, positive = lyrics later).",
                    allowed_mentions=ui.NONE,
                )
                return
            self.set_lyric_offset(session_key, new_off)
            if state.mode == "text":
                await self.rerender_text_session(
                    session_key, offset_target=new_off, channel=ctx.channel
                )
            else:
                await ctx.reply(
                    f"⏱️ Lyrics timing set to **{format_sync_offset(new_off)}**.",
                    allowed_mentions=ui.NONE,
                )
            return

        # Live non-destructive lyric edits, reading pins, chorus folding, & undo/redo
        if parts and parts[0].casefold() == "edit":
            state = self.sessions.get(session_key)
            if state is None or state.doc is None:
                await ctx.reply("No active karaoke session.", allowed_mentions=ui.NONE)
                return
            if len(parts) < 3 or not parts[1].isdigit():
                await ctx.reply(
                    "Usage: `?karaoke edit <line#> [--all] <new lyric text>`",
                    allowed_mentions=ui.NONE,
                )
                return
            line_idx = int(parts[1]) - 1
            rest_tokens = parts[2:]
            propagate_fold = False
            if rest_tokens and rest_tokens[0].casefold() in ("--all", "--fold"):
                propagate_fold = True
                rest_tokens = rest_tokens[1:]
            new_text = " ".join(rest_tokens).strip()
            if not new_text:
                await ctx.reply(
                    "Provide replacement lyric text.", allowed_mentions=ui.NONE
                )
                return
            try:
                patch = state.doc.edit_line(
                    line_idx, new_text, propagate_fold=propagate_fold
                )
            except IndexError as exc:
                await ctx.reply(f"⚠️ {exc}", allowed_mentions=ui.NONE)
                return
            self.search_index.upsert_document(state.doc)
            if self.beam_server is not None:
                self.beam_server.broadcast_document_patch(
                    session_key,
                    patch.touched_lines,
                    lyric_offset_sec=state.lyric_offset_sec,
                )
            state.teleprompter_wake.set()
            ph = state.doc.phrases[line_idx]
            rom_note = f" → *{ph.romaji}*" if ph.romaji else ""
            await ctx.reply(
                f"✏️ {patch.summary}: **{ph.surface}**{rom_note} "
                f"(`{patch.preserved_overrides}` pinned override(s) preserved).",
                allowed_mentions=ui.NONE,
            )
            return

        if parts and parts[0].casefold() in ("reading", "romaji", "pin"):
            state = self.sessions.get(session_key)
            if state is None or state.doc is None:
                await ctx.reply("No active karaoke session.", allowed_mentions=ui.NONE)
                return
            if len(parts) < 4 or not parts[1].isdigit():
                await ctx.reply(
                    "Usage: `?karaoke reading <line#> <word> <reading> [--only]` "
                    "(e.g. `?karaoke reading 1 明日 asu`).",
                    allowed_mentions=ui.NONE,
                )
                return
            line_idx = int(parts[1]) - 1
            token_ref: int | str = int(parts[2]) - 1 if parts[2].isdigit() else parts[2]
            propagate_fold = "--only" not in {p.casefold() for p in parts[4:]}
            reading = parts[3]
            try:
                patch = state.doc.override_token_reading(
                    line_idx,
                    token_ref,
                    reading,
                    propagate_fold=propagate_fold,
                )
            except (IndexError, KeyError) as exc:
                await ctx.reply(f"⚠️ {exc}", allowed_mentions=ui.NONE)
                return
            self.search_index.upsert_document(state.doc)
            if self.beam_server is not None:
                self.beam_server.broadcast_document_patch(
                    session_key,
                    patch.touched_lines,
                    lyric_offset_sec=state.lyric_offset_sec,
                )
            state.teleprompter_wake.set()
            await ctx.reply(f"📌 {patch.summary}.", allowed_mentions=ui.NONE)
            return

        if parts and parts[0].casefold() == "fold":
            state = self.sessions.get(session_key)
            if state is None or state.doc is None:
                await ctx.reply("No active karaoke session.", allowed_mentions=ui.NONE)
                return
            if len(parts) >= 2:
                try:
                    patch = state.doc.toggle_fold_group(parts[1])
                except KeyError as exc:
                    await ctx.reply(f"⚠️ {exc}", allowed_mentions=ui.NONE)
                    return
                if self.beam_server is not None:
                    self.beam_server.broadcast_document_patch(
                        session_key, patch.touched_lines
                    )
                await ctx.reply(f"🗂️ {patch.summary}.", allowed_mentions=ui.NONE)
                return
            if not state.doc.fold_groups:
                await ctx.reply(
                    "No repeated chorus/refrain fold groups detected in this song.",
                    allowed_mentions=ui.NONE,
                )
                return
            summary_lines = ["🗂️ **Detected repeat fold groups:**"]
            for gid, idxs in state.doc.fold_groups.items():
                first = state.doc.phrases[idxs[0]].surface
                nums = ", ".join(f"#{i + 1}" for i in idxs)
                marker = " (folded)" if gid in state.doc.folded_groups else ""
                summary_lines.append(
                    f"- `{gid}`{marker}: lines {nums} — *{first[:50]}*"
                )
            await ctx.reply("\n".join(summary_lines), allowed_mentions=ui.NONE)
            return

        if low in ("undo", "redo"):
            state = self.sessions.get(session_key)
            if state is None or state.doc is None:
                await ctx.reply("No active karaoke session.", allowed_mentions=ui.NONE)
                return
            ok = state.doc.undo() if low == "undo" else state.doc.redo()
            if not ok:
                await ctx.reply(f"Nothing to {low}.", allowed_mentions=ui.NONE)
                return
            self.search_index.upsert_document(state.doc)
            if self.beam_server is not None:
                self.beam_server.broadcast_document_patch(
                    session_key,
                    list(range(len(state.doc.phrases))),
                    lyric_offset_sec=state.lyric_offset_sec,
                )
            state.teleprompter_wake.set()
            await ctx.reply(
                f"↩️ Applied `{low}` (doc v{state.doc.version}).",
                allowed_mentions=ui.NONE,
            )
            return

        if len(parts) >= 2 and parts[0].casefold() == "search":
            q = " ".join(parts[1:]).strip()
            snap = self.search_coordinator.search_local_immediate(
                f"guild:{session_key}", q, limit=6
            )
            if not snap.hits:
                remote = await search_lrclib_candidates(
                    q, limit=6, search_index=self.search_index
                )
                if not remote:
                    await ctx.reply(
                        f"No phonetic or catalog matches for **{q}**.",
                        allowed_mentions=ui.NONE,
                    )
                    return
                lines_s = [f"🔎 Matches for **{q}**:"]
                for idx, c in enumerate(remote[:5], start=1):
                    lines_s.append(
                        f"{idx}. **{c.display_title}** ({_fmt_mmss(c.duration_sec)})"
                    )
                await ctx.reply("\n".join(lines_s), allowed_mentions=ui.NONE)
                return
            lines_s = [
                f"⚡ Instant phonetic matches for **{q}** ({snap.elapsed_ms:.1f} ms):"
            ]
            for idx, h in enumerate(snap.hits[:5], start=1):
                who = f"{h.track.artist} - " if h.track.artist else ""
                lines_s.append(f"{idx}. **{who}{h.track.title}** (`{h.match_kind}`)")
            await ctx.reply("\n".join(lines_s), allowed_mentions=ui.NONE)
            return

        if len(parts) >= 2 and parts[0].casefold() in (
            "add",
            "enqueue",
            "qadd",
            "play",
        ):
            stripped = " ".join(parts[1:]).strip()
        parsed = parse_karaoke_args(stripped)
        if not parsed.query:
            if guild is not None and await self.repost_live_controller(ctx, guild):
                return
            if session_key in self.sessions or self.queues.get(session_key):
                await ctx.reply(
                    self.render_queue_text(session_key), allowed_mentions=ui.NONE
                )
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
            return

        # Determine VC live mode vs regular text-channel inline video mode
        vc: discord.VoiceClient | None = None
        if guild is not None and not parsed.text_only:
            target_vc_ch = target_channel(ctx)
            conflict = self._voice_conflict_message(guild, target_vc_ch)
            if conflict is not None:
                await ctx.reply(conflict, allowed_mentions=ui.NONE)
                return
            vc = guild_voice_client(guild)
            if vc is None or not vc.is_connected():
                if target_vc_ch is not None:
                    vc = await self.tts._connect_channel(guild, target_vc_ch)
            elif (
                target_vc_ch is not None
                and getattr(vc, "channel", None) != target_vc_ch
                and self.arbiter.owner_of(guild.id) is None
            ):
                vc = await self.tts._connect_channel(guild, target_vc_ch)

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
        pitch_hint = format_pitch_shift(parsed.pitch_semitones)
        status_msg = await ctx.reply(
            f"🔎 Searching **{parsed.query}** ({mode_hint} · {pitch_hint})…",
            allowed_mentions=ui.NONE,
        )

        # Version-locked search with phonetic index warming & speculative YT prefetch!
        chosen_lrc: LrcCandidate | None = None
        prefetched_track: music.Track | None = None
        is_direct_url = "://" in parsed.query
        if not is_direct_url and not lyrics_raw:
            lrc_candidates = await search_lrclib_candidates(
                parsed.query, limit=8, search_index=self.search_index
            )
            if should_offer_version_picker(parsed.query, lrc_candidates):
                # Speculatively prefetch top-1 candidate while user picks a version
                top_cand = lrc_candidates[0]
                picker_scope = f"karaoke:picker:{session_key}"
                prefetch_key = f"yt:{session_key}:{top_cand.display_title}"
                self.search_coordinator.prefetcher.prefetch(
                    prefetch_key,
                    lambda c=top_cand: extract_best_matched_track(
                        c, ctx.author.display_name
                    ),
                    scope=picker_scope,
                )
                picker = KaraokeVersionPickerView(
                    lrc_candidates, requester_id=ctx.author.id
                )
                picker.message = status_msg
                await status_msg.edit(
                    content=(
                        f"🎤 Multiple versions of **{parsed.query}** found — "
                        "pick the exact artist/version so the audio & lyrics match:"
                    ),
                    view=picker,
                    allowed_mentions=ui.NONE,
                )
                await picker.done_event.wait()
                if picker.cancelled:
                    self.search_coordinator.prefetcher.cancel_scope(picker_scope)
                    return
                chosen_lrc = picker.selected or lrc_candidates[0]
                if chosen_lrc is top_cand:
                    got = await self.search_coordinator.prefetcher.consume(
                        prefetch_key, scope=picker_scope
                    )
                    if isinstance(got, music.Track):
                        prefetched_track = got
                else:
                    self.search_coordinator.prefetcher.cancel_scope(picker_scope)
            elif lrc_candidates:
                chosen_lrc = lrc_candidates[0]

        if chosen_lrc is not None:
            lyrics_raw = chosen_lrc.lyrics_text
            with contextlib.suppress(discord.HTTPException):
                await status_msg.edit(
                    content=(
                        f"🎤 Loading **{chosen_lrc.display_title}** "
                        f"({mode_hint} · {pitch_hint})…"
                    ),
                    view=None,
                    allowed_mentions=ui.NONE,
                )
            try:
                track = prefetched_track or await extract_best_matched_track(
                    chosen_lrc, ctx.author.display_name
                )
            except music.MusicError as exc:
                await status_msg.edit(
                    content=f"⚠️ {exc}", view=None, allowed_mentions=ui.NONE
                )
                return
            display_title = chosen_lrc.display_title
        else:
            try:
                track = await music.extract_track(parsed.query, ctx.author.display_name)
            except music.MusicError as exc:
                await status_msg.edit(
                    content=f"⚠️ {exc}", view=None, allowed_mentions=ui.NONE
                )
                return
            display_title = track.title
            if not lyrics_raw:
                fetched = await fetch_lyrics_lrclib(track.title, track.duration)
                if fetched:
                    lyrics_raw = fetched

        if not lyrics_raw:
            await status_msg.edit(
                content=(
                    f"⚠️ Could not find lyrics for **{display_title}**. "
                    "Retry with an artist name, `--lyrics <lines>`, or attach a "
                    "`.lrc`/`.txt` file."
                ),
                view=None,
                allowed_mentions=ui.NONE,
            )
            return

        # Live VC karaoke: queue if a VC karaoke song is already active, else start!
        if guild is not None and vc is not None and vc.is_connected():
            if self._is_vc_karaoke_busy(guild.id):
                async with self._guild_lock(guild.id):
                    if self._is_vc_karaoke_busy(guild.id):
                        q = self._queue(guild.id)
                        if len(q) >= MAX_KARAOKE_QUEUE:
                            await status_msg.edit(
                                content=(
                                    f"🎤 Karaoke queue is full "
                                    f"(max {MAX_KARAOKE_QUEUE} songs)."
                                ),
                                view=None,
                                allowed_mentions=ui.NONE,
                            )
                            return
                        q.append(
                            QueuedKaraokeTrack(
                                title=display_title,
                                requester=ctx.author.display_name,
                                parsed=parsed,
                                track=track,
                                lyrics_raw=lyrics_raw,
                                chosen_lrc=chosen_lrc,
                                channel=ctx.channel,
                            )
                        )
                        pos = len(q)
                        cur = self.sessions.get(guild.id)
                        if cur is not None:
                            if isinstance(cur.controller_view, KaraokeControlView):
                                cur.controller_view.sync_items()
                            cur.teleprompter_wake.set()
                        await status_msg.edit(
                            content=(
                                f"🎤 Queued **#{pos}** for Karaoke: "
                                f"**{display_title}** "
                                f"({pitch_hint} · requested by "
                                f"**{ctx.author.display_name}**)."
                            ),
                            view=None,
                            allowed_mentions=ui.NONE,
                        )
                        return
            await self._prepare_and_start_vc_session(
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
            log.warning(
                "Karaoke preparation failed for %r", display_title, exc_info=True
            )
            await status_msg.edit(
                content=f"⚠️ Karaoke preparation failed: `{exc}`",
                view=None,
                allowed_mentions=ui.NONE,
            )
            shutil.rmtree(temp_dir, ignore_errors=True)
            return

        self.stop_guild(session_key)
        track_id = uuid.uuid4().hex[:12]
        beam = await self._ensure_optional_beam_server()

        # Build canonical span-aligned phonetic IR and warm local FTS5 search index
        artist_name = chosen_lrc.artist_name if chosen_lrc is not None else ""
        doc = KaraokeDocument.from_lyric_lines(
            track_id=track_id,
            title=display_title,
            artist=artist_name,
            lines=analysis.lines,
            duration_sec=analysis.duration_sec,
        )
        doc.disambiguate_with_vocal_timings()
        self.search_index.upsert_document(doc)

        # Regular text-channel mode: render inline-playable ASS karaoke .mp4 video!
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
            guild=guild,
            requester=ctx.author.display_name,
        )
        with contextlib.suppress(discord.HTTPException):
            await status_msg.edit(
                content=(f"🎬 Encoding inline karaoke video for **{display_title}**…"),
                view=None,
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
                KaraokeBeamSession.from_document(
                    guild_id=session_key,
                    doc=doc,
                    karaoke_muted=True,
                    backend=analysis.backend,
                    alignment_offset_sec=(
                        analysis.alignment_offset_sec + parsed.lyric_offset_sec
                    ),
                    lyric_offset_sec=parsed.lyric_offset_sec,
                    mode="text",
                    audio_ogg=ogg_for_web,
                )
            )

        self.sessions[session_key] = state
        text_view = KaraokeTextView(self, session_key) if guild is not None else None
        if text_view is not None:
            text_view.message = status_msg
        state.controller_view = text_view
        state.controller_msg = status_msg

        if self.stage is not None and guild is not None:
            self.stage.publish(
                guild.id,
                activity="karaoke",
                phase="ready",
                title="Capyslop Synced Karaoke",
                subtitle=f"{display_title} ({pitch_hint})",
                payload={
                    "track": display_title,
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
                re.sub(r"[^a-zA-Z0-9_-]+", "_", display_title).strip("_")[:48]
                or "karaoke"
            )
            await ctx.send(
                file=discord.File(
                    io.BytesIO(media_bytes),
                    filename=f"{safe_name}_karaoke.{media_ext}",
                ),
                allowed_mentions=ui.NONE,
            )

    @commands.command(
        name="karaoke",
        aliases=("kar",),
        usage="[song | queue | skip | replay | pause | clear | stop]",
        brief="Start or queue synced karaoke with live pitch guides and controls.",
        help=(
            "Start or queue synced karaoke with smart version matching, KTV pitch "
            "lane, and live controls: `?karaoke <song>`, `?karaoke queue`, "
            "`?karaoke skip`."
        ),
    )
    async def karaoke_cmd(
        self, ctx: commands.Context[commands.Bot], *, args: str = ""
    ) -> None:
        await self.start_karaoke(ctx, args)
