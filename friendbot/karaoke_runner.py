from __future__ import annotations

import asyncio
import io
import logging
import math
import re
import wave
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path

import aiohttp

from friendbot import karaoke_video, music_extract
from friendbot.karaoke_dsp import (
    BACKING_RATE,
    FFMPEG_BIN,
    KaraokeTrackAnalysis,
    format_pitch_shift,
    format_sync_offset,
)
from friendbot.karaoke_ir import KaraokeDocument
from friendbot.karaoke_models import (
    DISCORD_MAX_UPLOAD_BYTES,
    DOWNLOAD_TIMEOUT,
    LRCLIB_SEARCH_URL,
    LYRICS_HTTP_TIMEOUT,
    GuildKaraokeState,
    LrcCandidate,
    QueuedKaraokeTrack,
    teleprompter_window,
)
from friendbot.karaoke_phonetics import fold_for_search
from friendbot.karaoke_search import IndexedTrack, KaraokeSearchIndex
from friendbot.karaoke_stage import KaraokeBeamServer, KaraokeBeamSession
from friendbot.music_models import HLS_AUDIO_FORMAT, MusicError, Track
from friendbot.music_search import SearchCandidate
from friendbot.speculate import communicate_cancel_safe
from friendbot.vc_stage import VCStageHub
from friendbot.voice_mixer import VoiceMixer

log = logging.getLogger(__name__)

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

type FfmpegDownloadFn = Callable[[Track, Path], Awaitable[None]]


def norm_tokens(text: str) -> set[str]:
    """Phonetic- and script-folded tokens (Latin, Japanese, Korean, accents)."""
    folded = fold_for_search(text)
    toks = {t for t in folded.tokens if len(t) >= 2}
    toks |= {t for t in folded.phonetic_tokens if len(t) >= 2}
    if not toks:
        cleaned = _NON_ALNUM_RE.sub(" ", text.casefold())
        toks = {tok for tok in cleaned.split() if len(tok) >= 2}
    return toks


def norm_compact_key(text: str) -> str:
    folded = fold_for_search(text)
    return folded.phonetic_compact or _NON_ALNUM_RE.sub("", text.casefold())


def clean_title_for_search(title: str) -> str:
    cleaned = _TITLE_NOISE_RE.sub("", title)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -|")
    return cleaned or title


def _coerce_duration(raw: object) -> int:
    if isinstance(raw, bool):
        return 0
    if isinstance(raw, (int, float)) and math.isfinite(raw):
        return round(float(raw))
    if isinstance(raw, str):
        try:
            val = float(raw)
        except ValueError:
            return 0
        return round(val) if math.isfinite(val) else 0
    return 0


def _parse_lrc_item(item: object) -> LrcCandidate | None:
    if not isinstance(item, Mapping):
        return None
    synced = str(item.get("syncedLyrics") or "").strip()
    plain = str(item.get("plainLyrics") or "").strip()
    if not synced and not plain:
        return None
    track_name = str(item.get("trackName") or item.get("name") or "").strip()
    if not track_name:
        return None
    return LrcCandidate(
        track_name=track_name,
        artist_name=str(item.get("artistName") or "").strip(),
        album_name=str(item.get("albumName") or "").strip(),
        duration_sec=_coerce_duration(item.get("duration")),
        synced_lyrics=synced,
        plain_lyrics=plain,
    )


def deduplicate_lrc_candidates(
    items: Sequence[Mapping[str, object]],
    *,
    duration_sec: int = 0,
    limit: int = 8,
) -> list[LrcCandidate]:
    """Rank and deduplicate LRCLIB items into distinct (artist, track) versions."""
    parsed = [cand for it in items if (cand := _parse_lrc_item(it)) is not None]

    def _rank(cand: LrcCandidate) -> tuple[int, int, float]:
        has_synced = 0 if cand.has_synced else 1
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
            norm_compact_key(cand.artist_name),
            norm_compact_key(cand.track_name),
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
        norm_compact_key(c.artist_name) for c in candidates[:6] if c.artist_name
    }
    if len(distinct_artists) < 2:
        return False
    query_toks = norm_tokens(query)
    if not query_toks:
        return False
    top_artist_toks = norm_tokens(candidates[0].artist_name)
    if top_artist_toks and (top_artist_toks & query_toks):
        return False
    top3_artists = [
        norm_compact_key(c.artist_name) for c in candidates[:3] if c.artist_name
    ]
    return len(set(top3_artists)) >= 2


def _duration_match_score(cand_duration: int, target_duration: int) -> float:
    if target_duration <= 0 or cand_duration <= 0:
        return -40.0 if cand_duration > 600 else 0.0
    diff = abs(cand_duration - target_duration)
    if diff <= 5:
        return 55.0
    if diff <= 12:
        return 35.0
    if diff <= 25:
        return 12.0
    return -45.0 if diff >= 60 else -15.0


def _token_overlap_score(combined: str, artist_name: str, track_name: str) -> float:
    score = 0.0
    artist_toks = norm_tokens(artist_name)
    track_toks = norm_tokens(track_name)
    cand_toks = norm_tokens(combined)
    if artist_toks:
        artist_ratio = len(artist_toks & cand_toks) / len(artist_toks)
        score += 35.0 * artist_ratio
        if artist_ratio == 0.0:
            score -= 25.0
    if track_toks:
        track_ratio = len(track_toks & cand_toks) / len(track_toks)
        score += 25.0 * track_ratio
    return score


def _title_quality_score(title_low: str, chan_low: str) -> float:
    score = 0.0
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


def score_youtube_candidate(
    cand: SearchCandidate,
    *,
    track_name: str,
    artist_name: str,
    target_duration: int = 0,
) -> float:
    """Score how closely a YouTube candidate matches a target studio recording."""
    title_low = cand.title.casefold()
    chan_low = cand.channel.casefold()
    combined = f"{title_low} {chan_low}"
    return (
        _duration_match_score(cand.duration, target_duration)
        + _token_overlap_score(combined, artist_name, track_name)
        + _title_quality_score(title_low, chan_low)
    )


def _lrc_to_indexed_track(cand: LrcCandidate) -> IndexedTrack:
    a_key = norm_compact_key(cand.artist_name)
    t_key = norm_compact_key(cand.track_name)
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
    cleaned = clean_title_for_search(query)
    if not cleaned:
        return []
    timeout = aiohttp.ClientTimeout(total=LYRICS_HTTP_TIMEOUT)
    headers = {"User-Agent": "CapyslopKaraoke/2.0 (Discord Bot)"}
    items: object = None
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
        raw_maps = [it for it in items if isinstance(it, Mapping)]
        cands = deduplicate_lrc_candidates(
            raw_maps, duration_sec=duration_sec, limit=limit
        )
        if search_index is not None:
            for cand in cands:
                search_index.upsert_track(_lrc_to_indexed_track(cand))
    elif search_index is not None:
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


async def extract_best_matched_track(lrc: LrcCandidate, requester: str) -> Track:
    """Find and extract the YouTube audio matching a specific LRCLIB recording."""
    search_q = (
        f"{lrc.artist_name} - {lrc.track_name} official audio"
        if lrc.artist_name
        else f"{lrc.track_name} official audio"
    )
    yt_cands = await music_extract.search_track_candidates(search_q, limit=8)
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
                return await music_extract.extract_track(cand.url, requester)
            except MusicError:
                continue
    return await music_extract.extract_track(search_q, requester)


async def ffmpeg_download_to_wav(track: Track, dest_path: Path) -> None:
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


async def _try_cli_fallback_download(
    track: Track,
    dest_path: Path,
    fmt_selector: str | None,
    ffmpeg_download: FfmpegDownloadFn,
) -> tuple[bool, RuntimeError | None]:
    dest_path.unlink(missing_ok=True)
    try:
        refreshed = await music_extract.refresh_track(
            track, force_cli=True, format_selector=fmt_selector
        )
    except MusicError as exc:
        log.warning(
            "Karaoke yt-dlp refresh failed for %r (fmt=%s): %s",
            track.title,
            fmt_selector or "default",
            exc,
        )
        return False, None
    if not refreshed.stream_url:
        return False, None
    try:
        await ffmpeg_download(refreshed, dest_path)
    except RuntimeError as exc:
        log.warning(
            "Karaoke fallback download failed for %r (fmt=%s): %s",
            track.title,
            refreshed.format_desc or fmt_selector or "default",
            exc,
        )
        return False, exc
    log.info(
        "Karaoke audio download recovered for %r (fmt=%s)",
        track.title,
        refreshed.format_desc or fmt_selector or "default",
    )
    return True, None


async def download_stream_to_wav(
    track: Track,
    dest_path: Path,
    *,
    ffmpeg_download: FfmpegDownloadFn = ffmpeg_download_to_wav,
) -> None:
    """Decode the extracted stream URL into a local 48 kHz stereo WAV."""
    try:
        await ffmpeg_download(track, dest_path)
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

    music_extract.reset_inprocess_ytdlp()
    fallback_selectors: tuple[str | None, ...] = (HLS_AUDIO_FORMAT, None)
    for fmt_selector in fallback_selectors:
        ok, err = await _try_cli_fallback_download(
            track, dest_path, fmt_selector, ffmpeg_download
        )
        if ok:
            return
        if err is not None:
            last_err = err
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


async def render_text_media(state: GuildKaraokeState) -> tuple[bytes, str]:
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


def build_karaoke_document(
    search_index: KaraokeSearchIndex,
    *,
    track_id: str,
    title: str,
    artist_name: str,
    analysis: KaraokeTrackAnalysis,
) -> KaraokeDocument:
    doc = KaraokeDocument.from_lyric_lines(
        track_id=track_id,
        title=title,
        artist=artist_name,
        lines=analysis.lines,
        duration_sec=analysis.duration_sec,
    )
    doc.disambiguate_with_vocal_timings()
    search_index.upsert_document(doc)
    return doc


def publish_beam_session(
    beam: KaraokeBeamServer,
    *,
    session_key: int,
    state: GuildKaraokeState,
    mode: str,
    audio_ogg: bytes | None = None,
) -> None:
    alignment = state.analysis.alignment_offset_sec + state.lyric_offset_sec
    if state.doc is not None:
        beam.set_session(
            KaraokeBeamSession.from_document(
                guild_id=session_key,
                doc=state.doc,
                karaoke_muted=True,
                backend=state.analysis.backend,
                alignment_offset_sec=alignment,
                lyric_offset_sec=state.lyric_offset_sec,
                mode=mode,
                audio_ogg=audio_ogg,
            )
        )
        return
    beam.set_session(
        KaraokeBeamSession.from_lines(
            guild_id=session_key,
            track_id=state.track_id,
            title=state.title,
            duration_sec=state.analysis.duration_sec,
            lines=state.effective_lines(),
            karaoke_muted=True,
            backend=state.analysis.backend,
            alignment_offset_sec=alignment,
            mode=mode,
            audio_ogg=audio_ogg,
        )
    )


def publish_discord_stage(
    stage: VCStageHub | None,
    state: GuildKaraokeState,
    mixer: VoiceMixer,
    queued: Sequence[QueuedKaraokeTrack],
    *,
    beam_url: str,
) -> None:
    if stage is None:
        return
    elapsed = state.elapsed_seconds(mixer)
    eff_lines = state.effective_lines()
    _idx, _prev_ln, cur_ln, next_lns = teleprompter_window(eff_lines, elapsed)
    stage.publish(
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
            "queue": [entry.title for entry in list(queued)[:8]],
            "beam_url": beam_url,
        },
    )
