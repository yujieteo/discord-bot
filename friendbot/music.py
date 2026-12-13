import asyncio
import contextlib
import importlib
import json
import logging
import math
import os
import random
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, override
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import discord
from discord.ext import commands
from discord.oggparse import OggStream

from friendbot import ui
from friendbot.gemini_live import needs_live_delivery
from friendbot.limits import can_post, can_use_super
from friendbot.speculate import (
    communicate_cancel_safe,
    current_priority,
    default_governor,
)
from friendbot.storage import SavedMusicSession, Store
from friendbot.tts import PRESETS, TTS, guild_voice_client, resolve_voice
from friendbot.vc_arbiter import (
    ClaimMusic,
    GuildVoiceArbiter,
    ReleaseOwner,
    SetOwnerPaused,
)
from friendbot.vc_stage import VCStageHub
from friendbot.voice_filters import VOICE_FILTERS
from friendbot.voice_mixer import (
    OPUS_PASSTHROUGH_GAIN_TOLERANCE_DB,
    GuildAudioHub,
    NonBlockingAudioSource,
    VoiceMixer,
    _channel_target_bitrate_kbps,
    passthrough_tolerance_db_for_bitrate,
)


def _load_inprocess_ytdlp() -> Any:
    """Import yt_dlp directly, auto-discovering Nix wrapper site-packages if needed."""
    try:
        return importlib.import_module("yt_dlp")
    except ImportError:
        pass
    bin_path = os.environ.get("YTDLP_BIN") or shutil.which("yt-dlp")
    if not bin_path:
        return None
    py_tag = f"python{sys.version_info.major}.{sys.version_info.minor}"
    resolved = Path(bin_path).resolve()
    candidate_dirs: list[str] = []
    # Nix Python wrappers list their exact site-packages closure in .yt-dlp-wrapped
    wrapped = resolved.parent / f".{resolved.name}-wrapped"
    if wrapped.is_file():
        with contextlib.suppress(OSError):
            head = wrapped.read_text("utf-8", "ignore")[:8192]
            pattern = r"(/[^'\"]+?/lib/python\d+\.\d+/site-packages)"
            for match in re.findall(pattern, head):
                if f"/{py_tag}/" in match and Path(match).is_dir():
                    candidate_dirs.append(match)
    sibling_sp = resolved.parent.parent / "lib" / py_tag / "site-packages"
    if sibling_sp.is_dir():
        candidate_dirs.append(str(sibling_sp))
    added = False
    for path_str in candidate_dirs:
        if path_str not in sys.path:
            sys.path.append(path_str)
            added = True
    if not added:
        return None
    try:
        return importlib.import_module("yt_dlp")
    except Exception:
        return None


_yt_dlp: Any = _load_inprocess_ytdlp()

log = logging.getLogger(__name__)

MAX_QUEUE = 20
MAX_TRACK_SECONDS = 20 * 60
EXTRACT_TIMEOUT = 25.0
STREAM_URL_TTL = 20 * 60.0
PREFETCH_LEAD_SECONDS = 25.0
PROGRESS_TICK_SECONDS = 15.0
CONTROLLER_TIMEOUT = 3600.0
VOICE_STUDIO_TIMEOUT = 600.0
MAX_TRACK_RESUME_ATTEMPTS = 3
SESSION_RESTORE_MAX_AGE_SECONDS = 180.0
PROGRESS_WIDTH = 12
# Match Spotify / YouTube Music consumer reference loudness (-14.0 LUFS) with
# true-peak headroom <= -1.0 dBTP so music sounds full, crisp, and present.
MUSIC_TARGET_LUFS = -14.0
MUSIC_MAX_BOOST_DB = 9.0
MUSIC_MAX_CUT_DB = -18.0
PREROLL_FRAMES = 3  # 60 ms startup buffer before handing to VoiceMixer
PREROLL_TIMEOUT_SECONDS = 0.60
# High-precision SoXR resample used ONLY when input is not already 48 kHz;
# limiting lives solely in VoiceMixer's master 4x true-peak ceiling.
MUSIC_AUDIO_FILTER = (
    "aresample=48000:resampler=soxr:precision=28:dither_method=triangular"
)
MUSIC_LOUDNORM_FILTER = MUSIC_AUDIO_FILTER
BLOCKED_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})
SEARCH_TOKEN_PATTERN = re.compile(
    r"[a-z0-9]+|[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]+"
)
_STOPWORD_TEXT = """
    the and for with from official video audio lyrics lyric song music hd hq mv feat ft
"""
STOPWORDS = frozenset(_STOPWORD_TEXT.split())


class MusicError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class SearchCandidate:
    title: str
    url: str
    duration: int
    channel: str = ""


@dataclass(frozen=True, slots=True)
class ExtractionTiming:
    search_ms: float = 0.0
    extract_ms: float = 0.0
    total_ms: float = 0.0
    in_process: bool = False


@dataclass(frozen=True, slots=True)
class Track:
    title: str
    webpage_url: str
    stream_url: str
    duration: int
    requester: str
    http_headers: dict[str, str] = field(default_factory=dict)
    fetched_at: float = field(default_factory=time.monotonic)
    start_at: float = 0.0
    format_desc: str = ""
    acodec: str = ""
    sample_rate: int = 0
    channels: int = 0
    bitrate_kbps: float = 0.0
    loudness_lufs: float | None = None
    timing: ExtractionTiming | None = None

    @property
    def can_opus_passthrough(self) -> bool:
        """True when source is 48 kHz stereo Opus (Discord's native wire codec)."""
        return (
            self.acodec.casefold() == "opus"
            and self.sample_rate in (0, 48000)
            and self.channels in (0, 2)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "webpage_url": self.webpage_url,
            "duration": self.duration,
            "requester": self.requester,
            "start_at": self.start_at,
            "format_desc": self.format_desc,
            "acodec": self.acodec,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "bitrate_kbps": self.bitrate_kbps,
            "loudness_lufs": self.loudness_lufs,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Track | None":
        webpage_url = str(data.get("webpage_url") or "").strip()
        title = str(data.get("title") or "").strip()
        if not webpage_url or not title:
            return None
        loud_raw = data.get("loudness_lufs")
        loud_val = (
            float(loud_raw)
            if isinstance(loud_raw, (int, float)) and math.isfinite(loud_raw)
            else None
        )
        return cls(
            title=title[:120],
            webpage_url=webpage_url,
            stream_url="",
            duration=max(0, int(data.get("duration") or 0)),
            requester=str(data.get("requester") or "Friend")[:60],
            fetched_at=0.0,
            start_at=max(0.0, float(data.get("start_at") or 0.0)),
            format_desc=str(data.get("format_desc") or ""),
            acodec=str(data.get("acodec") or ""),
            sample_rate=max(0, int(data.get("sample_rate") or 0)),
            channels=max(0, int(data.get("channels") or 0)),
            bitrate_kbps=max(0.0, float(data.get("bitrate_kbps") or 0.0)),
            loudness_lufs=loud_val,
        )


def extract_loudness_lufs(audio_config: dict[str, Any] | None) -> float | None:
    """Extract YouTube's precomputed ITU-R BS.1770 integrated loudness (LUFS)."""
    if not isinstance(audio_config, dict):
        return None
    for key in ("trackAbsoluteLoudnessLkfs", "perceptualLoudnessDb"):
        val = audio_config.get(key)
        if isinstance(val, (int, float)) and math.isfinite(val) and -60.0 <= val <= 0.0:
            return float(val)
    loud_db = audio_config.get("loudnessDb")
    if isinstance(loud_db, (int, float)) and math.isfinite(loud_db):
        target_raw = audio_config.get("loudnessTargetLkfs")
        target = (
            float(target_raw)
            if isinstance(target_raw, (int, float)) and math.isfinite(target_raw)
            else -14.0
        )
        est = target + float(loud_db)
        if -60.0 <= est <= 0.0:
            return est
    return None


def compute_track_gain_db(
    loudness_lufs: float | None,
    *,
    target_lufs: float = MUSIC_TARGET_LUFS,
    passthrough_tolerance_db: float = OPUS_PASSTHROUGH_GAIN_TOLERANCE_DB,
) -> float:
    """Compute static, zero-pumping gain in dB to align a track to target_lufs.

    Returns 0.0 dB when loudness is unknown or already within the channel's
    Opus passthrough tolerance band so native Opus streams stay bit-identical.
    """
    if loudness_lufs is None or not math.isfinite(loudness_lufs):
        return 0.0
    delta = target_lufs - loudness_lufs
    if abs(delta) <= passthrough_tolerance_db:
        return 0.0
    clamped = max(MUSIC_MAX_CUT_DB, min(MUSIC_MAX_BOOST_DB, delta))
    return round(clamped, 2)


def parse_opus_toc(packet: bytes) -> dict[str, object]:
    """Parse RFC 6716 section 3.1 Opus TOC byte for wire telemetry and oracles."""
    if not packet:
        return {}
    toc = packet[0]
    config = (toc >> 3) & 0x1F
    stereo = bool((toc >> 2) & 0x01)
    frame_code = toc & 0x03
    if config <= 11:
        mode = "SILK"
        bw = ("NB", "MB", "WB")[config // 4]
        ms: float = (10, 20, 40, 60)[config % 4]
    elif config <= 15:
        mode = "Hybrid"
        bw = ("SWB", "FB")[(config - 12) // 2]
        ms = (10, 20)[(config - 12) % 2]
    else:
        mode = "CELT"
        bw = ("NB", "WB", "SWB", "FB")[(config - 16) // 4]
        ms = (2.5, 5, 10, 20)[(config - 16) % 4]
    return {
        "config": config,
        "mode": mode,
        "bandwidth": bw,
        "frame_ms": ms,
        "stereo": stereo,
        "frame_code": frame_code,
        "bytes": len(packet),
    }


LoopMode = Literal["off", "single", "all"]

_LOOP_OFF_ALIASES = frozenset({"off", "none", "disable", "disabled", "0", "stop"})
_LOOP_SINGLE_ALIASES = frozenset({"single", "one", "1", "track", "song", "current"})
_LOOP_ALL_ALIASES = frozenset({"all", "queue", "playlist", "list"})


def parse_loop_mode(raw: str) -> LoopMode | None:
    low = raw.strip().casefold()
    if low in _LOOP_OFF_ALIASES:
        return "off"
    if low in _LOOP_SINGLE_ALIASES:
        return "single"
    if low in _LOOP_ALL_ALIASES:
        return "all"
    return None


def next_loop_mode(current: LoopMode) -> LoopMode:
    if current == "off":
        return "single"
    if current == "single":
        return "all"
    return "off"


def _shuffle_deque(queue: deque[Track], *, avoid_first_url: str = "") -> bool:
    """Shuffle ``queue`` in place; returns True when order actually changed."""
    if len(queue) < 2:
        return False
    orig = list(queue)
    items = list(orig)
    distinct = len({(t.webpage_url, t.title) for t in items})
    for _ in range(4):
        random.shuffle(items)
        if items != orig or distinct < 2:
            break
    if items == orig and distinct >= 2:
        items = items[1:] + items[:1]
    if avoid_first_url and items[0].webpage_url == avoid_first_url:
        for idx in range(1, len(items)):
            if items[idx].webpage_url != avoid_first_url:
                items[0], items[idx] = items[idx], items[0]
                break
    queue.clear()
    queue.extend(items)
    return items != orig


def parse_timestamp(raw: str, *, current_elapsed: float = 0.0) -> float | None:
    """Parse ``mm:ss``, ``hh:mm:ss``, ``90s``, or relative ``+15``/``-15`` offsets."""
    cleaned = raw.strip().casefold()
    if not cleaned:
        return None
    if cleaned[0] in {"+", "-"}:
        body = cleaned[1:].rstrip("s")
        if not body:
            return None
        try:
            delta = float(body)
        except ValueError:
            return None
        if not math.isfinite(delta):
            return None
        sign = 1.0 if cleaned[0] == "+" else -1.0
        return max(0.0, current_elapsed + sign * delta)
    if ":" in cleaned:
        parts = cleaned.split(":")
        if len(parts) not in {2, 3} or not all(p.isdigit() for p in parts):
            return None
        nums = [int(p) for p in parts]
        if len(nums) == 2:
            mins, secs = nums
            if secs >= 60:
                return None
            return float(mins * 60 + secs)
        hrs, mins, secs = nums
        if mins >= 60 or secs >= 60:
            return None
        return float(hrs * 3600 + mins * 60 + secs)
    body = cleaned.rstrip("s")
    try:
        secs_f = float(body)
    except ValueError:
        return None
    if not math.isfinite(secs_f) or secs_f < 0.0:
        return None
    return secs_f


def is_playlist_url(raw: str) -> bool:
    """Return True for explicit non-mix YouTube playlist URLs (without single v=)."""
    if "://" not in raw:
        return False
    parsed = urlparse(raw.strip())
    host = (parsed.hostname or "").casefold()
    if not host.endswith(("youtube.com", "youtu.be")):
        return False
    pairs = dict(parse_qsl(parsed.query, keep_blank_values=True))
    list_id = pairs.get("list", "").strip()
    if not list_id or list_id.upper().startswith("RD"):
        return False
    has_video = host.endswith("youtu.be") or bool(pairs.get("v"))
    return parsed.path.rstrip("/") == "/playlist" or not has_video


@dataclass(slots=True)
class GuildMusic:
    queue: deque[Track] = field(default_factory=deque)
    current: Track | None = None
    current_seek_offset: float = 0.0
    worker: asyncio.Task[None] | None = None
    track_done: asyncio.Event | None = None
    skip_requested: bool = False
    clear_all_requested: bool = False
    stop_requested: bool = False
    seek_requested: float | None = None
    resume_paused: bool = False
    loop_mode: LoopMode = "off"
    shuffle: bool = False
    shuffle_cycle_remaining: int = 0
    prefetched: Track | None = None
    prefetch_task: asyncio.Task[None] | None = None
    prefetch_epoch: int = 0
    guild_id: int = 0
    controller_msg: discord.Message | None = None
    controller_view: "MusicPlayerView | None" = None
    channel: discord.abc.Messageable | None = None
    last_notice: str = ""
    last_track_ended_at: float = 0.0
    worker_gen: int = 0


def format_duration(seconds: int) -> str:
    if seconds <= 0:
        return "?:??"
    mins, secs = divmod(seconds, 60)
    hours, mins = divmod(mins, 60)
    if hours:
        return f"{hours}:{mins:02d}:{secs:02d}"
    return f"{mins}:{secs:02d}"


def format_progress_bar(elapsed: float, duration: int) -> str:
    elapsed_i = max(0, int(elapsed))
    if duration <= 0:
        return f"`{format_duration(elapsed_i)}`"
    clamped = min(elapsed_i, duration)
    ratio = clamped / duration
    pos = min(PROGRESS_WIDTH - 1, int(ratio * PROGRESS_WIDTH))
    bar = "━" * pos + "●" + "─" * (PROGRESS_WIDTH - 1 - pos)
    return f"`{format_duration(clamped)}` {bar} `{format_duration(duration)}`"


def sanitize_query(raw: str) -> str:
    cleaned = " ".join(raw.split()).strip()
    if not cleaned:
        msg = "Give me a song name or YouTube URL to play."
        raise MusicError(msg)
    if "://" in cleaned:
        parsed = urlparse(cleaned)
        if parsed.scheme not in {"http", "https"}:
            msg = "Only http:// and https:// links are allowed."
            raise MusicError(msg)
        host = (parsed.hostname or "").casefold()
        if not host or host in BLOCKED_HOSTS or host.endswith(".local"):
            msg = "That URL host is not allowed."
            raise MusicError(msg)
        # Strip YouTube auto-generated radio/mix list parameters (list=RD...) so a
        # pasted single-song link never pulls a random mix item.
        if host.endswith(("youtube.com", "youtu.be")) and parsed.query:
            pairs = parse_qsl(parsed.query, keep_blank_values=True)
            has_video = host.endswith("youtu.be") or any(k == "v" for k, _ in pairs)
            if has_video:
                filtered = [
                    (k, v)
                    for k, v in pairs
                    if not (
                        (k == "list" and v.upper().startswith("RD"))
                        or k in {"start_radio", "index"}
                    )
                ]
                if len(filtered) != len(pairs):
                    cleaned = urlunparse(parsed._replace(query=urlencode(filtered)))
        return cleaned
    return f"ytsearch1:{cleaned}"


def _search_tokens(text: str) -> set[str]:
    raw = SEARCH_TOKEN_PATTERN.findall(text.casefold())
    filtered = {tok for tok in raw if len(tok) >= 2 and tok not in STOPWORDS}
    return filtered or {tok for tok in raw if tok}


def score_search_candidate(query: str, candidate: SearchCandidate) -> float:
    """Score how closely a YouTube search candidate matches the user's query."""
    q_tokens = _search_tokens(query)
    if not q_tokens:
        return 1.0
    haystack = f"{candidate.title} {candidate.channel}"
    c_tokens = _search_tokens(haystack)
    overlap = len(q_tokens & c_tokens)
    if overlap == 0:
        return 0.0
    score = overlap / len(q_tokens)
    lower_title = candidate.title.casefold()
    lower_ch = candidate.channel.casefold()
    lower_q = query.casefold()
    is_topic = lower_ch.endswith(" - topic")
    # YouTube Music Art Tracks put the artist only in "<Artist> - Topic",
    # so treat artist+title together as the canonical title for token matching.
    title_text = (
        f"{candidate.channel[:-8]} {candidate.title}" if is_topic else candidate.title
    )
    title_tokens = _search_tokens(title_text)
    score += 0.35 * (len(q_tokens & title_tokens) / len(q_tokens))
    if "#shorts" in lower_title or "/shorts/" in candidate.url.casefold():
        score -= 0.45
    # Prefer studio masters (YouTube Music "- Topic" Art Tracks / Official Audio)
    # over live rips, lyric re-uploads, and karaoke unless the user asked for them.
    if is_topic or "official audio" in lower_title:
        score += 0.18
    elif "official video" in lower_title or "official music video" in lower_title:
        score += 0.04
    for kind, penalty in (
        ("karaoke", 0.35),
        ("instrumental", 0.25),
        ("nightcore", 0.30),
        ("slowed", 0.25),
        ("8d audio", 0.30),
        ("lyrics", 0.08),
        ("lyric video", 0.06),
        ("live", 0.14),
        ("cover", 0.18),
    ):
        if kind in lower_title and kind not in lower_q:
            score -= penalty
    # Penalize unrelated non-ASCII titles when user typed an ASCII query
    if query.isascii():
        non_ascii = sum(1 for ch in candidate.title if ord(ch) > 127)
        if non_ascii >= max(4, len(candidate.title) // 3):
            score -= 0.35
    if 60 <= candidate.duration <= 600:
        score += 0.05
    return max(0.01, score)


def rank_search_candidates(
    query: str, candidates: list[SearchCandidate]
) -> list[SearchCandidate]:
    """Rank search candidates by relevance and filter zero-overlap random hits."""
    if not candidates:
        return []
    scored = [
        (score_search_candidate(query, cand), -idx, cand)
        for idx, cand in enumerate(candidates)
    ]
    matched = [row for row in scored if row[0] > 0.0]
    if not matched:
        return []
    matched.sort(key=lambda row: (row[0], row[1]), reverse=True)
    return [row[2] for row in matched]


def _pick_playable_candidates_from_dict(data: Any) -> list[SearchCandidate]:
    if not isinstance(data, dict):
        return []
    entries = data.get("entries")
    if not isinstance(entries, list):
        return []
    found: list[SearchCandidate] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        if entry.get("is_live") is True or entry.get("live_status") == "is_live":
            continue
        dur_raw = entry.get("duration")
        dur = int(dur_raw) if isinstance(dur_raw, int | float) and dur_raw > 0 else 0
        if dur > MAX_TRACK_SECONDS:
            continue
        url = str(entry.get("webpage_url") or entry.get("url") or "").strip()
        if not url:
            continue
        if "://" not in url and entry.get("id"):
            url = f"https://www.youtube.com/watch?v={entry['id']}"
        title = str(entry.get("title") or "").strip()
        channel = str(entry.get("channel") or entry.get("uploader") or "").strip()
        found.append(
            SearchCandidate(title=title, url=url, duration=dur, channel=channel)
        )
    return found


def pick_playable_search_candidates(raw_json: str) -> list[SearchCandidate]:
    return _pick_playable_candidates_from_dict(json.loads(raw_json))


def pick_playable_search_urls(raw_json: str) -> list[str]:
    return [c.url for c in pick_playable_search_candidates(raw_json)]


class _InProcessYtDlp:
    """Warm in-process yt-dlp pool: avoids cold startups and captures loudnessDb."""

    def __init__(self) -> None:
        self._search_lock = threading.Lock()
        self._extract_lock = threading.Lock()
        self._search_ydl: Any = None
        self._extract_ydl: Any = None
        self._captured_loudness: float | None = None

    def _get_search_ydl(self) -> Any:
        if self._search_ydl is None:
            yt_dlp_mod: Any = _yt_dlp
            self._search_ydl = yt_dlp_mod.YoutubeDL(
                {
                    "quiet": True,
                    "no_warnings": True,
                    "ignoreconfig": True,
                    "extract_flat": True,
                    "skip_download": True,
                }
            )
        return self._search_ydl

    def _get_extract_ydl(self) -> Any:
        if self._extract_ydl is None:
            yt_dlp_mod: Any = _yt_dlp
            ydl: Any = yt_dlp_mod.YoutubeDL(
                {
                    "quiet": True,
                    "no_warnings": True,
                    "ignoreconfig": True,
                    "noplaylist": True,
                    "format": "bestaudio[acodec=opus]/bestaudio/best",
                    "skip_download": True,
                }
            )
            with contextlib.suppress(Exception):
                ie: Any = ydl.get_info_extractor("Youtube")
                orig_call = getattr(ie, "_call_api", None)
                if callable(orig_call):

                    def _wrapped_call(*args: Any, **kwargs: Any) -> Any:
                        res = orig_call(*args, **kwargs)
                        if isinstance(res, dict):
                            pc = res.get("playerConfig")
                            ac = pc.get("audioConfig") if isinstance(pc, dict) else None
                            loud = extract_loudness_lufs(ac)
                            if loud is not None:
                                self._captured_loudness = loud
                        return res

                    ie._call_api = _wrapped_call
            self._extract_ydl = ydl
        return self._extract_ydl

    def search_flat(self, query: str, limit: int) -> list[SearchCandidate]:
        with self._search_lock:
            ydl = self._get_search_ydl()
            info = ydl.extract_info(f"ytsearch{limit}:{query}", download=False)
        return _pick_playable_candidates_from_dict(info)

    def extract_flat_url(self, url: str) -> list[SearchCandidate]:
        with self._search_lock:
            ydl = self._get_search_ydl()
            info = ydl.extract_info(url, download=False)
        return _pick_playable_candidates_from_dict(info)

    def reset(self) -> None:
        with self._extract_lock:
            self._extract_ydl = None
        with self._search_lock:
            self._search_ydl = None

    def extract_info(self, target: str) -> tuple[dict[str, Any], float | None]:
        with self._extract_lock:
            self._captured_loudness = None
            ydl = self._get_extract_ydl()
            info = ydl.extract_info(target, download=False)
            loudness = self._captured_loudness
        if not isinstance(info, dict):
            msg = "Could not find a playable track."
            raise MusicError(msg)
        return info, loudness


_INPROC_YTDLP = _InProcessYtDlp()


def _use_inprocess_ytdlp(ytdlp: str | None) -> bool:
    return _yt_dlp is not None and ytdlp is None


async def search_track_candidates(
    query: str, *, limit: int = 8, ytdlp: str | None = None
) -> list[SearchCandidate]:
    """Return lightweight YouTube search candidates with titles, channels, durations."""
    cleaned = " ".join(query.split()).strip()
    if not cleaned or "://" in cleaned:
        return []
    n = max(1, min(12, limit))
    if _use_inprocess_ytdlp(ytdlp):
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(_INPROC_YTDLP.search_flat, cleaned, n),
                EXTRACT_TIMEOUT,
            )
        except Exception:
            log.debug(
                "In-process yt_dlp search failed; falling back to subprocess",
                exc_info=True,
            )
    try:
        flat = await _run_ytdlp(
            [
                "--flat-playlist",
                "--no-warnings",
                "--ignore-config",
                "--dump-single-json",
                "--",
                f"ytsearch{n}:{cleaned}",
            ],
            ytdlp=ytdlp,
        )
        return pick_playable_search_candidates(flat.decode("utf-8", "replace"))
    except (MusicError, ValueError, KeyError, TypeError):
        return []


def pick_playable_search_url(raw_json: str) -> str | None:
    urls = pick_playable_search_urls(raw_json)
    return urls[0] if urls else None


def parse_ytdlp_info(
    data: Any,
    requester: str,
    *,
    loudness_lufs: float | None = None,
    timing: ExtractionTiming | None = None,
) -> Track:
    if not isinstance(data, dict):
        msg = "Could not find a playable track."
        raise MusicError(msg)
    if "entries" in data and isinstance(data["entries"], list):
        entries = [e for e in data["entries"] if isinstance(e, dict)]
        if not entries:
            msg = "No matching tracks found."
            raise MusicError(msg)
        data = entries[0]
    if data.get("is_live") is True:
        msg = "Livestreams are not supported — try a regular video or song."
        raise MusicError(msg)
    duration = int(data.get("duration") or 0)
    if duration > MAX_TRACK_SECONDS:
        msg = f"Keep tracks under {MAX_TRACK_SECONDS // 60} minutes."
        raise MusicError(msg)
    selected_fmt: dict[str, Any] = data
    stream_url = str(data.get("url") or "")
    if not stream_url:
        formats = data.get("formats") or []
        audio_only = [
            f
            for f in formats
            if isinstance(f, dict)
            and f.get("url")
            and f.get("acodec") not in (None, "none")
        ]
        if audio_only:
            selected_fmt = audio_only[-1]
            stream_url = str(selected_fmt["url"])
    if not stream_url:
        msg = "Could not extract an audio stream for that track."
        raise MusicError(msg)
    title = str(data.get("title") or "Untitled track")[:120]
    webpage_url = str(data.get("webpage_url") or data.get("original_url") or "")
    raw_headers = selected_fmt.get("http_headers") or data.get("http_headers")
    headers: dict[str, str] = {}
    if isinstance(raw_headers, dict):
        for key in ("User-Agent", "Referer", "Accept", "Accept-Language"):
            val = raw_headers.get(key)
            if isinstance(val, str) and "\r" not in val and "\n" not in val:
                headers[key] = val
    acodec_raw = selected_fmt.get("acodec") or data.get("acodec")
    acodec = str(acodec_raw) if acodec_raw and str(acodec_raw) != "none" else ""
    asr_raw = selected_fmt.get("asr") or data.get("asr")
    sample_rate = (
        int(asr_raw) if isinstance(asr_raw, (int, float)) and asr_raw > 0 else 0
    )
    ch_raw = selected_fmt.get("audio_channels") or data.get("audio_channels")
    channels = int(ch_raw) if isinstance(ch_raw, (int, float)) and ch_raw > 0 else 0
    abr_raw = selected_fmt.get("abr") or data.get("abr")
    bitrate_kbps = (
        float(abr_raw) if isinstance(abr_raw, (int, float)) and abr_raw > 0 else 0.0
    )
    if loudness_lufs is None:
        raw_loud = data.get("loudness_lufs")
        if isinstance(raw_loud, (int, float)) and math.isfinite(raw_loud):
            loudness_lufs = float(raw_loud)
        else:
            pc = data.get("playerConfig")
            ac = (
                pc.get("audioConfig")
                if isinstance(pc, dict)
                else data.get("audioConfig")
            )
            loudness_lufs = extract_loudness_lufs(ac if isinstance(ac, dict) else None)
    fmt_parts = [
        str(x)
        for x in (
            selected_fmt.get("format_id") or data.get("format_id"),
            acodec or None,
            f"{round(bitrate_kbps)}k" if bitrate_kbps else None,
            f"{sample_rate}Hz" if sample_rate else None,
        )
        if x and str(x) != "none"
    ]
    return Track(
        title=title,
        webpage_url=webpage_url,
        stream_url=stream_url,
        duration=duration,
        requester=requester,
        http_headers=headers,
        fetched_at=time.monotonic(),
        format_desc="/".join(fmt_parts),
        acodec=acodec,
        sample_rate=sample_rate,
        channels=channels,
        bitrate_kbps=bitrate_kbps,
        loudness_lufs=loudness_lufs,
        timing=timing,
    )


def parse_ytdlp_json(raw_json: str, requester: str) -> Track:
    return parse_ytdlp_info(json.loads(raw_json), requester)


async def _run_ytdlp(args: list[str], *, ytdlp: str | None = None) -> bytes:
    binary = ytdlp or os.environ.get("YTDLP_BIN", "yt-dlp")
    gov = default_governor()
    async with gov.gate_current("yt_dlp", feature="music.yt_dlp"):
        with gov.spans.span("music.yt_dlp", "backend_io", priority=current_priority()):
            try:
                proc = await asyncio.create_subprocess_exec(
                    binary,
                    *args,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    start_new_session=True,
                )
            except FileNotFoundError as exc:
                msg = "yt-dlp is not installed on this bot host."
                raise MusicError(msg) from exc
            try:
                stdout, stderr = await communicate_cancel_safe(
                    proc, timeout_s=EXTRACT_TIMEOUT
                )
            except TimeoutError as exc:
                msg = "Searching for that track timed out. Try again."
                raise MusicError(msg) from exc
    if proc.returncode != 0 or not stdout:
        detail = stderr.decode("utf-8", "replace").strip().splitlines()
        log.warning(
            "yt-dlp failed (%s): %s", proc.returncode, detail[-1] if detail else ""
        )
        msg = "Could not load audio for that track."
        raise MusicError(msg)
    return stdout


async def extract_track(
    query: str,
    requester: str,
    *,
    ytdlp: str | None = None,
    force_cli: bool = False,
) -> Track:
    t_total_0 = time.perf_counter()
    target = sanitize_query(query)
    candidates: list[str] = [target]
    use_inproc = False if force_cli else _use_inprocess_ytdlp(ytdlp)
    search_ms = 0.0
    if target.startswith("ytsearch1:"):
        search_terms = target.removeprefix("ytsearch1:")
        t_s0 = time.perf_counter()
        with contextlib.suppress(MusicError, ValueError, KeyError, TypeError):
            found: list[SearchCandidate] = []
            if use_inproc:
                try:
                    found = await asyncio.wait_for(
                        asyncio.to_thread(_INPROC_YTDLP.search_flat, search_terms, 8),
                        EXTRACT_TIMEOUT,
                    )
                except Exception:
                    log.debug(
                        "In-process yt_dlp search failed; falling back to CLI",
                        exc_info=True,
                    )
                    use_inproc = False
            if not use_inproc:
                flat = await _run_ytdlp(
                    [
                        "--flat-playlist",
                        "--no-warnings",
                        "--ignore-config",
                        "--dump-single-json",
                        "--",
                        f"ytsearch8:{search_terms}",
                    ],
                    ytdlp=ytdlp,
                )
                found = pick_playable_search_candidates(flat.decode("utf-8", "replace"))
            ranked = rank_search_candidates(search_terms, found)
            if ranked:
                candidates = [c.url for c in ranked[:3]]
            elif found:
                # All search results had zero token overlap — avoid playing an unrelated
                # random video; let ytsearch1 try or surface a clear miss.
                log.warning(
                    "yt-dlp search for %r returned only unrelated hits (top=%r)",
                    search_terms,
                    found[0].title,
                )
                candidates = [found[0].url]
        search_ms = (time.perf_counter() - t_s0) * 1000.0
    last_err: MusicError | None = None
    for candidate in candidates:
        t_e0 = time.perf_counter()
        try:
            if use_inproc:
                try:
                    info, loud = await asyncio.wait_for(
                        asyncio.to_thread(_INPROC_YTDLP.extract_info, candidate),
                        EXTRACT_TIMEOUT,
                    )
                except TimeoutError as exc:
                    msg = "Searching for that track timed out. Try again."
                    raise MusicError(msg) from exc
                except MusicError:
                    raise
                except Exception as exc:
                    log.warning("In-process yt_dlp failed for %s: %s", candidate, exc)
                    msg = "Could not load audio for that track."
                    raise MusicError(msg) from exc
                extract_ms = (time.perf_counter() - t_e0) * 1000.0
                timing = ExtractionTiming(
                    search_ms=round(search_ms, 1),
                    extract_ms=round(extract_ms, 1),
                    total_ms=round((time.perf_counter() - t_total_0) * 1000.0, 1),
                    in_process=True,
                )
                track = parse_ytdlp_info(
                    info, requester, loudness_lufs=loud, timing=timing
                )
            else:
                stdout = await _run_ytdlp(
                    [
                        "--no-playlist",
                        "--no-warnings",
                        "--ignore-config",
                        "-f",
                        "bestaudio[acodec=opus]/bestaudio/best",
                        "--dump-single-json",
                        "--",
                        candidate,
                    ],
                    ytdlp=ytdlp,
                )
                extract_ms = (time.perf_counter() - t_e0) * 1000.0
                timing = ExtractionTiming(
                    search_ms=round(search_ms, 1),
                    extract_ms=round(extract_ms, 1),
                    total_ms=round((time.perf_counter() - t_total_0) * 1000.0, 1),
                    in_process=False,
                )
                track = parse_ytdlp_info(
                    json.loads(stdout.decode("utf-8", "replace")),
                    requester,
                    timing=timing,
                )
            gain_db = compute_track_gain_db(track.loudness_lufs)
            log.info(
                "Music resolved query=%r -> title=%r fmt=%s dur=%ds "
                "lufs=%s gain_db=%+.2f inproc=%s search_ms=%.1f extract_ms=%.1f",
                query[:80],
                track.title,
                track.format_desc or "-",
                track.duration,
                f"{track.loudness_lufs:.2f}"
                if track.loudness_lufs is not None
                else "-",
                gain_db,
                timing.in_process,
                timing.search_ms,
                timing.extract_ms,
            )
            return track
        except MusicError as exc:
            last_err = exc
        except (ValueError, KeyError, TypeError) as exc:
            last_err = MusicError("Could not parse track details from yt-dlp.")
            log.debug("yt-dlp JSON parse error for %s: %s", candidate, exc)
    if last_err is not None:
        raise last_err
    msg = "Could not load audio for that track."
    raise MusicError(msg)


async def refresh_track(
    track: Track, *, ytdlp: str | None = None, force_cli: bool = False
) -> Track:
    if not track.webpage_url:
        return track
    return await extract_track(
        track.webpage_url, track.requester, ytdlp=ytdlp, force_cli=force_cli
    )


async def extract_playlist_tracks(
    url: str,
    requester: str,
    *,
    limit: int = MAX_QUEUE,
    ytdlp: str | None = None,
) -> list[Track]:
    """Extract up to ``limit`` tracks from a YouTube playlist URL.

    The first playable entry is resolved immediately for fast startup; remaining
    entries are queued lazily and refreshed on prefetch/playback.
    """
    target = sanitize_query(url)
    cap = max(1, min(MAX_QUEUE, limit))
    found: list[SearchCandidate] = []
    if _use_inprocess_ytdlp(ytdlp):
        try:
            found = await asyncio.wait_for(
                asyncio.to_thread(_INPROC_YTDLP.extract_flat_url, target),
                EXTRACT_TIMEOUT,
            )
        except Exception:
            log.debug(
                "In-process yt_dlp playlist flat extract failed; falling back to CLI",
                exc_info=True,
            )
    if not found:
        flat = await _run_ytdlp(
            [
                "--flat-playlist",
                "--no-warnings",
                "--ignore-config",
                "--playlist-end",
                str(cap),
                "--dump-single-json",
                "--",
                target,
            ],
            ytdlp=ytdlp,
        )
        found = pick_playable_search_candidates(flat.decode("utf-8", "replace"))
    found = found[:cap]
    if not found:
        msg = "No playable tracks found in that playlist."
        raise MusicError(msg)
    first_track: Track | None = None
    first_idx = 0
    for idx, cand in enumerate(found[:3]):
        try:
            first_track = await extract_track(cand.url, requester, ytdlp=ytdlp)
            first_idx = idx
            break
        except MusicError:
            continue
    if first_track is None:
        msg = "Could not load audio from that playlist."
        raise MusicError(msg)
    tracks: list[Track] = [first_track]
    for cand in found[first_idx + 1 :]:
        if not cand.url:
            continue
        tracks.append(
            Track(
                title=(cand.title or "Untitled track")[:120],
                webpage_url=cand.url,
                stream_url="",
                duration=cand.duration,
                requester=requester,
                fetched_at=0.0,
            )
        )
    return tracks


def _ffmpeg_before_args(track: Track, *, seek_seconds: float = 0.0) -> list[str]:
    before: list[str] = []
    if track.stream_url.startswith(("http://", "https://")):
        before.extend(
            [
                "-reconnect",
                "1",
                "-reconnect_streamed",
                "1",
                "-reconnect_on_network_error",
                "1",
                "-reconnect_on_http_error",
                "4xx,5xx",
                "-reconnect_delay_max",
                "5",
                "-rw_timeout",
                "15000000",
            ]
        )
    before.extend(
        [
            "-probesize",
            "32768",
            "-analyzeduration",
            "0",
        ]
    )
    if seek_seconds >= 1.0:
        before.extend(["-ss", f"{seek_seconds:.2f}"])
    if track.http_headers:
        header_blob = "".join(f"{k}: {v}\r\n" for k, v in track.http_headers.items())
        before.extend(["-headers", header_blob])
    return before


class _BoundedStderr:
    """Thread-safe bounded stderr sink for discord.py FFmpegAudio._pipe_reader."""

    def __init__(self, max_bytes: int = 2048) -> None:
        self._max = max_bytes
        self._buf = bytearray()
        self._lock = threading.Lock()

    def write(self, data: bytes) -> int:
        if not data:
            return 0
        with self._lock:
            self._buf.extend(data)
            if len(self._buf) > self._max:
                del self._buf[: len(self._buf) - self._max]
        return len(data)

    def tail(self) -> str:
        with self._lock:
            text = self._buf.decode("utf-8", "replace").strip()
        if not text:
            return ""
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        return " | ".join(lines[-3:])[:300]


class OpusCopyAudioSource(discord.FFmpegAudio):
    """Zero-transcode FFmpeg demuxer copying raw 20 ms Opus packets via Ogg."""

    def __init__(
        self,
        stream_url: str,
        *,
        executable: str = "ffmpeg",
        before_args: list[str] | None = None,
    ) -> None:
        self._stderr_sink = _BoundedStderr()
        self.last_returncode: int | None = None
        args: list[str] = list(before_args or [])
        args.extend(
            [
                "-i",
                stream_url,
                "-vn",
                "-map_metadata",
                "-1",
                "-c:a",
                "copy",
                "-f",
                "ogg",
                "-loglevel",
                "warning",
                "pipe:1",
            ]
        )
        super().__init__(
            stream_url,
            executable=executable,
            args=args,
            stdin=subprocess.DEVNULL,
            stderr=self._stderr_sink,  # type: ignore[arg-type]
        )
        self._packet_iter = OggStream(self._stdout).iter_packets()

    @property
    def stderr_tail(self) -> str:
        return self._stderr_sink.tail()

    @override
    def read(self) -> bytes:
        while True:
            try:
                pkt = next(self._packet_iter, b"")
            except Exception:
                self._check_process_returncode()
                return b""
            if not pkt:
                self._check_process_returncode()
                return b""
            # Skip Ogg Opus identification & comment header packets (RFC 7845)
            if pkt.startswith((b"OpusHead", b"OpusTags")):
                continue
            return pkt

    @override
    def is_opus(self) -> bool:
        return True

    @override
    def cleanup(self) -> None:
        proc = getattr(self, "_process", None)
        rc = getattr(proc, "returncode", None)
        if isinstance(rc, int):
            self.last_returncode = rc
        stdout = getattr(self, "_stdout", None)
        stderr = getattr(self, "_stderr", None)
        super().cleanup()
        for pipe in (stdout, stderr):
            if pipe is not None and not isinstance(pipe, int):
                with contextlib.suppress(Exception):
                    pipe.close()


def build_ffmpeg_source(
    track: Track,
    *,
    ffmpeg: str | None = None,
    normalize: bool = True,
    seek_seconds: float = 0.0,
    allow_opus_copy: bool = True,
) -> discord.FFmpegAudio:
    before = _ffmpeg_before_args(track, seek_seconds=seek_seconds)
    exe = ffmpeg or os.environ.get("KOKORO_FFMPEG", "ffmpeg")
    # Bit-exact Opus demuxing whenever the YouTube source is already 48 kHz stereo Opus
    if normalize and allow_opus_copy and track.can_opus_passthrough:
        return OpusCopyAudioSource(
            track.stream_url,
            executable=exe,
            before_args=before,
        )
    before_str = " ".join(
        f'"{part}"' if (" " in part or "\r" in part) else part for part in before
    )
    # Skip redundant 48 kHz -> 48 kHz resampling when source is already 48 kHz PCM/AAC
    if normalize and track.sample_rate != 48000:
        opts = f"-vn -af {MUSIC_AUDIO_FILTER}"
    else:
        opts = "-vn"
    return discord.FFmpegPCMAudio(
        track.stream_url,
        executable=exe,
        before_options=before_str,
        options=opts,
    )


async def _edit_controller_message(
    msg: discord.Message,
    *,
    content: Any = discord.utils.MISSING,
    view: discord.ui.View | None = None,
    allowed_mentions: discord.AllowedMentions | None = None,
) -> None:
    """Edit the live music controller while keeping link embeds suppressed."""
    if isinstance(msg, (discord.WebhookMessage, discord.InteractionMessage)):
        if content is discord.utils.MISSING:
            await msg.edit(view=view)
        elif allowed_mentions is not None:
            await msg.edit(
                content=content, view=view, allowed_mentions=allowed_mentions
            )
        else:
            await msg.edit(content=content, view=view)
        return
    if content is discord.utils.MISSING:
        await msg.edit(view=view, suppress=True)
    elif allowed_mentions is not None:
        await msg.edit(
            content=content,
            view=view,
            allowed_mentions=allowed_mentions,
            suppress=True,
        )
    else:
        await msg.edit(content=content, view=view, suppress=True)


def render_controller_text(state: GuildMusic, mixer: VoiceMixer) -> str:
    lines: list[str] = []
    mode_badges: list[str] = []
    if state.loop_mode == "single":
        mode_badges.append("🔂 **Loop: Single**")
    elif state.loop_mode == "all":
        mode_badges.append("🔁 **Loop: All**")
    if state.shuffle:
        mode_badges.append("🔀 **Shuffle: ON**")
    if state.current is not None:
        status = "⏸️ **Paused**" if mixer.music_paused else "▶️ **Now Playing**"
        link = (
            f"[{state.current.title}](<{state.current.webpage_url.strip('<>')}>)"
            if state.current.webpage_url
            else state.current.title
        )
        progress = format_progress_bar(
            state.current_seek_offset + mixer.music_elapsed_seconds,
            state.current.duration,
        )
        lines.append(f"{status}: {link}")
        meta = f"{progress} · requested by **{state.current.requester}**"
        if mode_badges:
            meta += " · " + " · ".join(mode_badges)
        lines.append(meta)
    elif state.queue:
        header = "🎵 **Loading next track…**"
        if mode_badges:
            header += " · " + " · ".join(mode_badges)
        lines.append(header)
    else:
        lines.append(
            "🎵 **Music & Voice Studio** — click **🎵 Add Song** or "
            "**🎙️ Voice & Super** below."
        )
        if mode_badges:
            lines.append(" · ".join(mode_badges))
    if state.queue:
        lines.append("")
        total_dur = sum(t.duration for t in state.queue if t.duration > 0)
        dur_suffix = f" · {format_duration(total_dur)}" if total_dur > 0 else ""
        lines.append(f"**Up next ({len(state.queue)}{dur_suffix}):**")
        for idx, item in enumerate(list(state.queue)[:10], start=1):
            lines.append(
                f"`{idx}.` {item.title} (`{format_duration(item.duration)}`) — "
                f"{item.requester}"
            )
        extra = len(state.queue) - 10
        if extra > 0:
            lines.append(f"-# …and {extra} more in queue")
    if state.last_notice:
        lines.append("")
        lines.append(f"-# {state.last_notice}")
    return "\n".join(lines)


def music_actions(*, paused: bool = False) -> tuple[ui.Action, ...]:
    return (
        ui.Action("▶️ Resume" if paused else "⏸️ Pause", "pause", main=True),
        ui.Action("⏭️ Skip", "skip"),
        ui.Action("📜 Queue", "queue"),
        ui.Action("⏹️ Stop", "stop"),
    )


class AddSongModal(discord.ui.Modal, title="Add Song to Queue"):
    query: discord.ui.TextInput["AddSongModal"] = discord.ui.TextInput(
        label="Song name or YouTube URL",
        placeholder="lofi hip hop or https://youtu.be/…",
        max_length=200,
    )

    def __init__(self, music: "Music", guild: discord.Guild) -> None:
        super().__init__(timeout=180.0)
        self.music = music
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
        try:
            await interaction.response.defer(ephemeral=True)
        except (discord.NotFound, discord.HTTPException):
            return
        err = await self.music.enqueue_from_interaction(interaction, self.guild, raw)
        with contextlib.suppress(discord.HTTPException):
            if err:
                await interaction.followup.send(err, ephemeral=True)
            else:
                st = self.music._state(self.guild.id)
                confirm = st.last_notice or f"🎵 Added **{raw[:80]}**!"
                await interaction.followup.send(confirm, ephemeral=True)


class QueueRemoveSelect(discord.ui.Select["MusicPlayerView"]):
    def __init__(
        self,
        music: "Music",
        guild: discord.Guild,
        tracks: list[Track],
        *,
        custom_id: str | None = None,
    ):
        options = [
            discord.SelectOption(
                label=f"{idx}. {track.title[:80]}",
                description=f"{format_duration(track.duration)} · {track.requester}"[
                    :100
                ],
                value=str(idx - 1),
            )
            for idx, track in enumerate(tracks[:25], start=1)
        ]
        kwargs: dict[str, Any] = {
            "placeholder": "🗑️ Remove a queued track…",
            "options": options,
            "row": 2,
        }
        if custom_id is not None:
            kwargs["custom_id"] = custom_id
        super().__init__(**kwargs)
        self.music = music
        self.guild = guild

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        idx = int(self.values[0])
        removed = self.music.remove_queued_track(self.guild, idx)
        state = self.music._state(self.guild.id)
        if removed is not None:
            state.last_notice = f"🗑️ Removed **{removed.title}** from queue."
        await self.music.edit_controller_interaction(interaction, self.guild)


class QuickSpeakModal(discord.ui.Modal, title="Speak in Voice"):
    line: discord.ui.TextInput["QuickSpeakModal"] = discord.ui.TextInput(
        label="What should Capyslop say?",
        placeholder="Wait mate—no way!",
        style=discord.TextStyle.paragraph,
        max_length=400,
    )

    def __init__(self, tts: TTS, guild: discord.Guild) -> None:
        super().__init__(timeout=180.0)
        self.tts = tts
        self.guild = guild

    @override
    async def on_submit(self, interaction: discord.Interaction) -> None:
        raw = self.line.value.strip()
        if not raw:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Type something to say!", ephemeral=True
                )
            return
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.defer(ephemeral=True)
        member = interaction.user
        vc = guild_voice_client(self.guild)
        if vc is None or not vc.is_connected():
            vstate = getattr(member, "voice", None)
            ch = getattr(vstate, "channel", None)
            if ch is None:
                with contextlib.suppress(discord.HTTPException):
                    await interaction.followup.send(
                        "Join a voice channel first!", ephemeral=True
                    )
                return
            vc = await self.tts._connect_channel(self.guild, ch)
            if vc is None:
                with contextlib.suppress(discord.HTTPException):
                    await interaction.followup.send(
                        "Could not join your voice channel.", ephemeral=True
                    )
                return
        _, voice = self.tts.voice_for(self.guild.id, member.id)
        use_super = self.tts._effective_super(self.guild.id, member.id, explicit=False)
        active_filter = self.tts.filter_for(self.guild.id, member.id)
        await self.tts.speak_now(
            self.guild,
            raw,
            voice=voice,
            use_super=use_super,
            filter_name=active_filter,
        )
        badge = " ✨ (Gemini 4 Live)" if use_super else ""
        with contextlib.suppress(discord.HTTPException):
            await interaction.followup.send(
                f"🗣️ Spoke{badge}: *{raw[:80]}*", ephemeral=True
            )


class QuickVoiceSelect(discord.ui.Select["QuickVoiceStudioView"]):
    def __init__(
        self,
        tts: TTS,
        guild: discord.Guild,
        user_id: int,
        *,
        custom_id: str | None = None,
    ) -> None:
        current_label, _ = tts.voice_for(guild.id, user_id)
        options = [
            discord.SelectOption(
                label=preset.label[:100],
                value=preset.key,
                description=(
                    (
                        f"Gemini 4 Live ({preset.voice.language_code})"
                        if preset.voice.language_code
                        else "Gemini 4 Live · caricature"
                    )
                    if needs_live_delivery(preset.voice)
                    else "Local Kokoro / Gemini Live"
                )[:100],
                default=preset.label == current_label,
            )
            for preset in PRESETS[:25]
        ]
        kwargs: dict[str, Any] = {
            "placeholder": "🎙️ Choose your voice…",
            "options": options,
            "row": 0,
        }
        if custom_id is not None:
            kwargs["custom_id"] = custom_id
        super().__init__(**kwargs)
        self.tts = tts
        self.guild = guild
        self.user_id = user_id

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        key = self.values[0]
        found = resolve_voice(key)
        if found is not None:
            self.tts.voices[(self.guild.id, interaction.user.id)] = found
            if self.tts.store is not None:
                self.tts.store.set_voice_key(self.guild.id, interaction.user.id, key)
            _, chosen_voice = found
            if (
                can_use_super(self.guild.id)
                and needs_live_delivery(chosen_voice)
                and not self.tts.super_default_for(self.guild.id, interaction.user.id)
            ):
                self.tts.set_super_pref(
                    self.guild.id, interaction.user.id, enabled=True
                )
        view = self.view
        if view is not None:
            await view.refresh_interaction(interaction)


class QuickFilterSelect(discord.ui.Select["QuickVoiceStudioView"]):
    def __init__(
        self,
        tts: TTS,
        guild: discord.Guild,
        user_id: int,
        *,
        custom_id: str | None = None,
    ) -> None:
        current_filter = tts.filter_for(guild.id, user_id)
        options = [
            discord.SelectOption(
                label="Clean (no filter)",
                value="clean",
                default=not current_filter,
            )
        ] + [
            discord.SelectOption(
                label=f"--{spec.key}",
                description=spec.label[:100],
                value=spec.key,
                default=spec.key == current_filter,
            )
            for spec in VOICE_FILTERS[:24]
        ]
        kwargs: dict[str, Any] = {
            "placeholder": "🎛️ Choose voice filter…",
            "options": options,
            "row": 1,
        }
        if custom_id is not None:
            kwargs["custom_id"] = custom_id
        super().__init__(**kwargs)
        self.tts = tts
        self.guild = guild
        self.user_id = user_id

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        val = "" if self.values[0] == "clean" else self.values[0]
        self.tts.set_filter_pref(self.guild.id, interaction.user.id, val)
        view = self.view
        if view is not None:
            await view.refresh_interaction(interaction)


class QuickVoiceStudioView(discord.ui.View):
    """Per-user ephemeral Voice + Filter + Gemini 4 Live studio launched from ?play."""

    def __init__(self, tts: TTS, guild: discord.Guild, user_id: int) -> None:
        super().__init__(timeout=VOICE_STUDIO_TIMEOUT)
        self.tts = tts
        self.guild = guild
        self.user_id = user_id
        self._cid = secrets.token_hex(6)
        self.sync_items()

    def render_text(self) -> str:
        label, voice = self.tts.voice_for(self.guild.id, self.user_id)
        flt = self.tts.filter_for(self.guild.id, self.user_id)
        super_allowed = can_use_super(self.guild.id)
        saved_super = self.tts.super_default_for(self.guild.id, self.user_id)
        calibrated = needs_live_delivery(voice)
        autotts_on = (self.guild.id, self.user_id) in self.tts.autotts_users
        lines = [
            "## 🎙️ Your Voice & Gemini 4 Live Studio",
            f"- **Voice:** **{label}**"
            + (" *(Gemini 4 Live calibrated)*" if calibrated else ""),
            f"- **Filter:** `{f'--{flt}' if flt else 'clean'}`",
        ]
        if super_allowed:
            if saved_super:
                super_status = "**ON ✨**"
            elif calibrated:
                super_status = "**OFF** *(voice uses Gemini 4 Live calibrated)*"
            else:
                super_status = "**OFF**"
            lines.append(f"- **Gemini 4 Live (Super):** {super_status}")
        lines.append(f"- **Auto-TTS (VC chat):** **{'ON 🎙️' if autotts_on else 'OFF'}**")
        return "\n".join(lines)

    def sync_items(self) -> None:
        self.clear_items()
        self.add_item(
            QuickVoiceSelect(
                self.tts,
                self.guild,
                self.user_id,
                custom_id=f"vs:{self._cid}:voice",
            )
        )
        self.add_item(
            QuickFilterSelect(
                self.tts,
                self.guild,
                self.user_id,
                custom_id=f"vs:{self._cid}:filter",
            )
        )

        if can_use_super(self.guild.id):
            super_on = self.tts.super_default_for(self.guild.id, self.user_id)
            super_btn: discord.ui.Button[QuickVoiceStudioView] = discord.ui.Button(
                label="✨ Super: ON" if super_on else "✨ Super: OFF",
                style=(
                    discord.ButtonStyle.success
                    if super_on
                    else discord.ButtonStyle.secondary
                ),
                custom_id=f"vs:{self._cid}:super",
                row=2,
            )

            async def on_super(interaction: discord.Interaction) -> None:
                cur = self.tts.super_default_for(self.guild.id, interaction.user.id)
                self.tts.set_super_pref(
                    self.guild.id, interaction.user.id, enabled=not cur
                )
                await self.refresh_interaction(interaction)

            super_btn.callback = on_super
            self.add_item(super_btn)

        autotts_on = (self.guild.id, self.user_id) in self.tts.autotts_users
        auto_btn: discord.ui.Button[QuickVoiceStudioView] = discord.ui.Button(
            label="🎙️ Auto-TTS: ON" if autotts_on else "🎙️ Auto-TTS: OFF",
            style=(
                discord.ButtonStyle.primary
                if autotts_on
                else discord.ButtonStyle.secondary
            ),
            custom_id=f"vs:{self._cid}:autotts",
            row=2,
        )

        async def on_autotts(interaction: discord.Interaction) -> None:
            key = (self.guild.id, interaction.user.id)
            if key in self.tts.autotts_users:
                self.tts.autotts_users.pop(key, None)
            else:
                vstate = getattr(interaction.user, "voice", None)
                ch = getattr(vstate, "channel", None)
                if ch is None:
                    with contextlib.suppress(discord.NotFound, discord.HTTPException):
                        await interaction.response.send_message(
                            "Join a voice channel first to enable Auto-TTS!",
                            ephemeral=True,
                        )
                    return
                vc = await self.tts._connect_channel(self.guild, ch)
                if vc is None:
                    with contextlib.suppress(discord.NotFound, discord.HTTPException):
                        await interaction.response.send_message(
                            "Could not join your voice channel right now.",
                            ephemeral=True,
                        )
                    return
                self.tts._ensure_worker(self.guild)
                use_super = self.tts._effective_super(
                    self.guild.id, interaction.user.id, explicit=False
                )
                self.tts.autotts_users[key] = use_super
            await self.refresh_interaction(interaction)

        auto_btn.callback = on_autotts
        self.add_item(auto_btn)

        speak_btn: discord.ui.Button[QuickVoiceStudioView] = discord.ui.Button(
            label="🗣️ Speak",
            style=discord.ButtonStyle.primary,
            custom_id=f"vs:{self._cid}:speak",
            row=2,
        )

        async def on_speak(interaction: discord.Interaction) -> None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_modal(
                    QuickSpeakModal(self.tts, self.guild)
                )

        speak_btn.callback = on_speak
        self.add_item(speak_btn)

    async def refresh_interaction(self, interaction: discord.Interaction) -> None:
        self.user_id = interaction.user.id
        self.sync_items()
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.edit_message(
                content=self.render_text(), view=self
            )


class MusicPlayerView(discord.ui.View):
    """Single live per-guild controller using direct in-place interaction edits."""

    def __init__(self, music: "Music", guild: discord.Guild) -> None:
        super().__init__(timeout=CONTROLLER_TIMEOUT)
        self.music = music
        self.guild = guild
        self._cid = secrets.token_hex(6)
        self.sync_items()

    def sync_items(self) -> None:
        self.clear_items()
        state = self.music._state(self.guild.id)
        mixer = self.music.hub.mixer_for(self.guild.id)
        active = state.current is not None or bool(state.queue)

        pause_btn: discord.ui.Button[MusicPlayerView] = discord.ui.Button(
            label="▶️ Resume" if mixer.music_paused else "⏸️ Pause",
            style=discord.ButtonStyle.primary,
            disabled=state.current is None,
            custom_id=f"mp:{self._cid}:pause",
            row=0,
        )

        async def on_pause(interaction: discord.Interaction) -> None:
            mixer_now = self.music.hub.mixer_for(self.guild.id)
            paused = mixer_now.toggle_music_pause()
            st = self.music._state(self.guild.id)
            if paused is not None:
                self.music.arbiter.apply(self.guild.id, SetOwnerPaused("music", paused))
                st.last_notice = "⏸️ Paused." if paused else "▶️ Resumed."
            await self.music.edit_controller_interaction(interaction, self.guild)

        pause_btn.callback = on_pause
        self.add_item(pause_btn)

        skip_btn: discord.ui.Button[MusicPlayerView] = discord.ui.Button(
            label="⏭️ Skip",
            style=discord.ButtonStyle.secondary,
            disabled=not active,
            custom_id=f"mp:{self._cid}:skip",
            row=0,
        )

        async def on_skip(interaction: discord.Interaction) -> None:
            self.music.skip_track(self.guild, clear_all=False)
            st = self.music._state(self.guild.id)
            st.last_notice = "⏭️ Skipped track."
            await self.music.edit_controller_interaction(interaction, self.guild)

        skip_btn.callback = on_skip
        self.add_item(skip_btn)

        stop_btn: discord.ui.Button[MusicPlayerView] = discord.ui.Button(
            label="⏹️ Stop",
            style=discord.ButtonStyle.danger,
            disabled=not active,
            custom_id=f"mp:{self._cid}:stop",
            row=0,
        )

        async def on_stop(interaction: discord.Interaction) -> None:
            self.music.stop_guild(self.guild, retire_controller=False)
            st = self.music._state(self.guild.id)
            st.last_notice = "⏹️ Stopped playback and cleared the queue."
            await self.music.edit_controller_interaction(interaction, self.guild)

        stop_btn.callback = on_stop
        self.add_item(stop_btn)

        add_btn: discord.ui.Button[MusicPlayerView] = discord.ui.Button(
            label="🎵 Add Song",
            style=discord.ButtonStyle.secondary,
            custom_id=f"mp:{self._cid}:add",
            row=0,
        )

        async def on_add(interaction: discord.Interaction) -> None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_modal(
                    AddSongModal(self.music, self.guild)
                )

        add_btn.callback = on_add
        self.add_item(add_btn)

        refresh_btn: discord.ui.Button[MusicPlayerView] = discord.ui.Button(
            label="🔄",
            style=discord.ButtonStyle.secondary,
            custom_id=f"mp:{self._cid}:refresh",
            row=0,
        )

        async def on_refresh(interaction: discord.Interaction) -> None:
            await self.music.edit_controller_interaction(interaction, self.guild)

        refresh_btn.callback = on_refresh
        self.add_item(refresh_btn)

        loop_single_on = state.loop_mode == "single"
        loop_single_btn: discord.ui.Button[MusicPlayerView] = discord.ui.Button(
            label="🔂 Loop 1: ON" if loop_single_on else "🔂 Loop 1",
            style=(
                discord.ButtonStyle.success
                if loop_single_on
                else discord.ButtonStyle.secondary
            ),
            custom_id=f"mp:{self._cid}:loop_single",
            row=1,
        )

        async def on_loop_single(interaction: discord.Interaction) -> None:
            st = self.music._state(self.guild.id)
            target: LoopMode = "off" if st.loop_mode == "single" else "single"
            self.music.set_loop_mode(self.guild, target)
            await self.music.edit_controller_interaction(interaction, self.guild)

        loop_single_btn.callback = on_loop_single
        self.add_item(loop_single_btn)

        loop_all_on = state.loop_mode == "all"
        loop_all_btn: discord.ui.Button[MusicPlayerView] = discord.ui.Button(
            label="🔁 Loop All: ON" if loop_all_on else "🔁 Loop All",
            style=(
                discord.ButtonStyle.success
                if loop_all_on
                else discord.ButtonStyle.secondary
            ),
            custom_id=f"mp:{self._cid}:loop_all",
            row=1,
        )

        async def on_loop_all(interaction: discord.Interaction) -> None:
            st = self.music._state(self.guild.id)
            target: LoopMode = "off" if st.loop_mode == "all" else "all"
            self.music.set_loop_mode(self.guild, target)
            await self.music.edit_controller_interaction(interaction, self.guild)

        loop_all_btn.callback = on_loop_all
        self.add_item(loop_all_btn)

        shuffle_btn: discord.ui.Button[MusicPlayerView] = discord.ui.Button(
            label="🔀 Shuffle: ON" if state.shuffle else "🔀 Shuffle",
            style=(
                discord.ButtonStyle.success
                if state.shuffle
                else discord.ButtonStyle.secondary
            ),
            custom_id=f"mp:{self._cid}:shuffle",
            row=1,
        )

        async def on_shuffle(interaction: discord.Interaction) -> None:
            self.music.toggle_shuffle(self.guild)
            await self.music.edit_controller_interaction(interaction, self.guild)

        shuffle_btn.callback = on_shuffle
        self.add_item(shuffle_btn)

        voice_btn: discord.ui.Button[MusicPlayerView] = discord.ui.Button(
            label="🎙️ Voice & Super",
            style=discord.ButtonStyle.primary,
            custom_id=f"mp:{self._cid}:voice",
            row=1,
        )

        async def on_voice_studio(interaction: discord.Interaction) -> None:
            studio = QuickVoiceStudioView(
                self.music.tts, self.guild, interaction.user.id
            )
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    studio.render_text(), view=studio, ephemeral=True
                )

        voice_btn.callback = on_voice_studio
        self.add_item(voice_btn)

        if can_use_super(self.guild.id):
            super_toggle_btn: discord.ui.Button[MusicPlayerView] = discord.ui.Button(
                label="✨ Toggle Super",
                style=discord.ButtonStyle.secondary,
                custom_id=f"mp:{self._cid}:super",
                row=1,
            )

            async def on_toggle_super(interaction: discord.Interaction) -> None:
                cur = self.music.tts.super_default_for(
                    self.guild.id, interaction.user.id
                )
                enabled = not cur
                self.music.tts.set_super_pref(
                    self.guild.id, interaction.user.id, enabled=enabled
                )
                label, _ = self.music.tts.voice_for(self.guild.id, interaction.user.id)
                status = "**ON ✨ (Gemini 4 Live)**" if enabled else "**OFF (local)**"
                with contextlib.suppress(discord.NotFound, discord.HTTPException):
                    await interaction.response.send_message(
                        f"Your Super Mode is now {status} · Voice: **{label}**.",
                        ephemeral=True,
                    )

            super_toggle_btn.callback = on_toggle_super
            self.add_item(super_toggle_btn)

        if state.queue:
            self.add_item(
                QueueRemoveSelect(
                    self.music,
                    self.guild,
                    list(state.queue),
                    custom_id=f"mp:{self._cid}:rm",
                )
            )

    @override
    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        return can_post(interaction.channel)

    @override
    async def on_timeout(self) -> None:
        state = self.music.guilds.get(self.guild.id)
        if state is None or state.controller_view is not self:
            return
        msg = state.controller_msg
        state.controller_view = None
        if msg is not None:
            with contextlib.suppress(discord.HTTPException):
                await _edit_controller_message(msg, view=None)


class Music(commands.Cog):
    def __init__(
        self,
        tts: TTS,
        hub: GuildAudioHub,
        *,
        stage: VCStageHub | None = None,
    ) -> None:
        super().__init__()
        self.tts = tts
        self.hub = hub
        self.stage = stage
        self.guilds: dict[int, GuildMusic] = {}
        self._cleanup_tasks: set[asyncio.Task[None]] = set()
        self.karaoke_stop: Callable[[int], bool] | None = None
        self.karaoke_pause: (
            Callable[[discord.Guild, bool | None], Awaitable[str | None]] | None
        ) = None
        self.karaoke_queue_text: Callable[[int], str] | None = None
        self.gameshow_stop: Callable[[int], bool] | None = None
        self.arbiter: GuildVoiceArbiter = (
            getattr(tts, "arbiter", None) or GuildVoiceArbiter()
        )
        register = getattr(tts, "register_activity_check", None)
        if callable(register):
            register(self._has_active_session)

    def _has_active_session(self, guild_id: int) -> bool:
        state = self.guilds.get(guild_id)
        if state is None:
            return False
        return (
            state.current is not None
            or bool(state.queue)
            or (state.worker is not None and not state.worker.done())
        )

    def _publish_stage(self, guild_id: int) -> None:
        if self.stage is None:
            return
        state = self.guilds.get(guild_id)
        if state is None or state.current is None:
            self.stage.publish(
                guild_id,
                activity="music",
                phase="idle",
                title="Music Player",
                subtitle="Queue empty — use `?play <song>` to start listening!",
                payload={
                    "track": "",
                    "requester": "",
                    "elapsed": 0.0,
                    "duration": 0,
                    "paused": False,
                    "queue": [],
                },
            )
            return
        mixer = self.hub.mixer_for(guild_id)
        paused = mixer.music_paused
        self.stage.publish(
            guild_id,
            activity="music",
            phase="paused" if paused else "playing",
            title="Music Player",
            subtitle=state.last_notice or ("Paused" if paused else "Live in VC"),
            payload={
                "track": state.current.title,
                "requester": state.current.requester,
                "elapsed": round(
                    state.current_seek_offset + mixer.music_elapsed_seconds, 2
                ),
                "duration": state.current.duration,
                "paused": paused,
                "loop_mode": state.loop_mode,
                "shuffle": state.shuffle,
                "queue": [t.title for t in list(state.queue)[:8]],
            },
        )

    def _state(self, guild_id: int) -> GuildMusic:
        state = self.guilds.get(guild_id)
        if state is None:
            state = GuildMusic(guild_id=guild_id)
            self.guilds[guild_id] = state
        return state

    def _ensure_worker(self, guild: discord.Guild) -> None:
        state = self._state(guild.id)
        already_running = (
            state.worker is not None
            and not state.worker.done()
            and self.arbiter.owner_of(guild.id) == "music"
        )
        if not already_running:
            vc = guild_voice_client(guild)
            ch = getattr(vc, "channel", None) if vc is not None else None
            channel_id = int(getattr(ch, "id", 0) or 0)
            self.arbiter.apply(guild.id, ClaimMusic(channel_id))
            karaoke_stop = self.karaoke_stop or getattr(self.tts, "karaoke_stop", None)
            if karaoke_stop is not None:
                with contextlib.suppress(Exception):
                    karaoke_stop(guild.id)
            gameshow_stop = self.gameshow_stop or getattr(
                self.tts, "gameshow_stop", None
            )
            if gameshow_stop is not None:
                with contextlib.suppress(Exception):
                    gameshow_stop(guild.id)
        if state.worker is None or state.worker.done():
            state.worker_gen += 1
            gen = state.worker_gen
            state.worker = asyncio.create_task(self._play_loop(guild, state, gen))

    def _next_expected_track(self, state: GuildMusic) -> Track | None:
        if state.loop_mode == "single" and state.current is not None:
            return state.current
        if state.queue:
            return state.queue[0]
        if state.loop_mode == "all" and state.current is not None:
            return state.current
        return None

    def _prefetch_scope(self, state: GuildMusic) -> str:
        return f"music:{state.guild_id or id(state)}"

    def _prefetch_key(self, state: GuildMusic, webpage_url: str) -> str:
        return f"music:{state.guild_id or id(state)}:{webpage_url}"

    def _cancel_prefetch(self, state: GuildMusic) -> None:
        state.prefetch_epoch += 1
        default_governor().cancel_scope(self._prefetch_scope(state))
        if state.prefetch_task is not None and not state.prefetch_task.done():
            state.prefetch_task.cancel()
        state.prefetch_task = None

    def _invalidate_prefetch(self, state: GuildMusic) -> None:
        self._cancel_prefetch(state)
        state.prefetched = None

    def _schedule_prefetch(self, state: GuildMusic, current_duration: int) -> None:
        self._cancel_prefetch(state)
        upcoming = self._next_expected_track(state)
        if upcoming is None or not upcoming.webpage_url:
            return
        delay = max(0.0, current_duration - PREFETCH_LEAD_SECONDS)
        scope = self._prefetch_scope(state)
        key = self._prefetch_key(state, upcoming.webpage_url)
        epoch = state.prefetch_epoch

        async def _prefetch() -> Track | None:
            expected = self._next_expected_track(state)
            if (
                state.prefetch_epoch != epoch
                or expected is None
                or expected.webpage_url != upcoming.webpage_url
            ):
                return None
            age = time.monotonic() - expected.fetched_at
            if age < STREAM_URL_TTL * 0.5 and expected.stream_url:
                if state.prefetch_epoch == epoch:
                    state.prefetched = expected
                return expected
            refreshed = await refresh_track(expected)
            if state.prefetch_epoch != epoch:
                return None
            state.prefetched = refreshed
            log.info("Music prefetched fresh stream for %r", refreshed.title)
            return refreshed

        default_governor().submit(
            "music.next_track",
            key,
            _prefetch,
            scope=scope,
            epoch=epoch,
            resource="yt_dlp",
            ttl_s=STREAM_URL_TTL * 0.5,
            delay_s=delay,
        )

    def set_loop_mode(self, guild: discord.Guild, mode: LoopMode) -> LoopMode:
        state = self._state(guild.id)
        state.loop_mode = mode
        if mode == "all" and state.shuffle and state.shuffle_cycle_remaining <= 0:
            state.shuffle_cycle_remaining = len(state.queue)
        expected = self._next_expected_track(state)
        if state.prefetched is not None and (
            expected is None or state.prefetched.webpage_url != expected.webpage_url
        ):
            self._invalidate_prefetch(state)
        if mode == "single":
            state.last_notice = "🔂 Loop set to **Single** (repeating current track)."
        elif mode == "all":
            state.last_notice = "🔁 Loop set to **All** (repeating entire queue)."
        else:
            state.last_notice = "➡️ Loop turned **OFF**."
        return mode

    def toggle_shuffle(
        self,
        guild: discord.Guild,
        *,
        enabled: bool | None = None,
        reshuffle: bool = False,
    ) -> tuple[bool, int]:
        state = self._state(guild.id)
        target = (not state.shuffle) if enabled is None else enabled
        state.shuffle = target
        shuffled_count = 0
        if target or reshuffle:
            if len(state.queue) >= 2:
                _shuffle_deque(state.queue)
                shuffled_count = len(state.queue)
                expected = self._next_expected_track(state)
                if state.prefetched is not None and (
                    expected is None
                    or state.prefetched.webpage_url != expected.webpage_url
                ):
                    state.prefetched = None
            state.shuffle_cycle_remaining = len(state.queue)
            if shuffled_count >= 2:
                state.last_notice = (
                    f"🔀 Shuffle **ON** — shuffled **{shuffled_count}** queued tracks."
                )
            else:
                state.last_notice = "🔀 Shuffle **ON**."
        else:
            state.shuffle_cycle_remaining = 0
            state.last_notice = "🔀 Shuffle **OFF**."
        return state.shuffle, shuffled_count

    async def _retire_controller(self, state: GuildMusic) -> None:
        old_view = state.controller_view
        old_msg = state.controller_msg
        state.controller_view = None
        state.controller_msg = None
        if old_view is not None:
            old_view.stop()
        if old_msg is not None:
            with contextlib.suppress(discord.HTTPException):
                await _edit_controller_message(old_msg, view=None)

    async def refresh_controller(self, guild: discord.Guild) -> None:
        self._publish_stage(guild.id)
        state = self.guilds.get(guild.id)
        if state is None or state.controller_msg is None:
            return
        mixer = self.hub.mixer_for(guild.id)
        if state.controller_view is None:
            state.controller_view = MusicPlayerView(self, guild)
        else:
            state.controller_view.sync_items()
        content = render_controller_text(state, mixer)
        try:
            await _edit_controller_message(
                state.controller_msg,
                content=content,
                view=state.controller_view,
                allowed_mentions=ui.NONE,
            )
        except discord.NotFound:
            if state.controller_view is not None:
                state.controller_view.stop()
            state.controller_msg = None
            state.controller_view = None
        except discord.HTTPException:
            log.debug("Controller message edit failed in guild %s", guild.id)

    async def edit_controller_interaction(
        self, interaction: discord.Interaction, guild: discord.Guild
    ) -> None:
        self._publish_stage(guild.id)
        state = self._state(guild.id)
        mixer = self.hub.mixer_for(guild.id)
        view = state.controller_view or MusicPlayerView(self, guild)
        view.sync_items()
        state.controller_view = view
        content = render_controller_text(state, mixer)
        if not interaction.response.is_done():
            try:
                await interaction.response.edit_message(
                    content=content,
                    view=view,
                    allowed_mentions=ui.NONE,
                    suppress_embeds=True,
                )
                return
            except (discord.NotFound, discord.HTTPException):
                log.debug(
                    "Controller interaction edit failed in guild %s; falling back",
                    guild.id,
                )
        if state.controller_msg is not None:
            with contextlib.suppress(discord.HTTPException):
                await _edit_controller_message(
                    state.controller_msg,
                    content=content,
                    view=view,
                    allowed_mentions=ui.NONE,
                )

    async def post_controller(
        self,
        ctx: commands.Context[commands.Bot],
        guild: discord.Guild,
    ) -> None:
        state = self._state(guild.id)
        state.channel = ctx.channel
        await self._retire_controller(state)
        mixer = self.hub.mixer_for(guild.id)
        view = MusicPlayerView(self, guild)
        content = render_controller_text(state, mixer)
        msg = await ctx.reply(
            content,
            view=view,
            allowed_mentions=ui.NONE,
            suppress_embeds=True,
        )
        state.controller_msg = msg
        state.controller_view = view
        self._publish_stage(guild.id)

    def remove_queued_track(self, guild: discord.Guild, index: int) -> Track | None:
        state = self.guilds.get(guild.id)
        if state is None or index < 0 or index >= len(state.queue):
            return None
        items = list(state.queue)
        removed = items.pop(index)
        state.queue = deque(items)
        if (
            state.prefetched is not None
            and state.prefetched.webpage_url == removed.webpage_url
        ):
            self._invalidate_prefetch(state)
        return removed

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

    def seek_track(self, guild: discord.Guild, target_seconds: float) -> float | None:
        state = self.guilds.get(guild.id)
        if state is None or state.current is None:
            return None
        target = max(0.0, target_seconds)
        if state.current.duration > 2:
            target = min(target, float(state.current.duration - 2))
        state.seek_requested = target
        self.hub.mixer_for(guild.id).stop_music()
        if state.track_done is not None:
            state.track_done.set()
        return target

    def clear_queue_only(self, guild: discord.Guild) -> int:
        state = self.guilds.get(guild.id)
        if state is None:
            return 0
        count = len(state.queue)
        state.queue.clear()
        self._invalidate_prefetch(state)
        state.shuffle_cycle_remaining = 0
        return count

    async def enqueue_from_interaction(
        self,
        interaction: discord.Interaction,
        guild: discord.Guild,
        query: str,
        *,
        play_next: bool = False,
    ) -> str | None:
        member = interaction.user
        voice_state = getattr(member, "voice", None)
        user_ch = getattr(voice_state, "channel", None)
        conflict = self._voice_conflict_message(guild, user_ch)
        if conflict is not None:
            return conflict
        vc = guild_voice_client(guild)
        if vc is None or not vc.is_connected():
            if user_ch is None:
                return "Join a voice channel first!"
            vc = await self.tts._connect_channel(guild, user_ch)
            if vc is None:
                return "Could not join your voice channel."
        state = self._state(guild.id)
        slots = MAX_QUEUE - len(state.queue)
        if slots <= 0:
            return f"Music queue is full (max {MAX_QUEUE} tracks)."
        try:
            if is_playlist_url(query):
                tracks = await extract_playlist_tracks(
                    query, member.display_name, limit=slots
                )
            else:
                tracks = [await extract_track(query, member.display_name)]
        except MusicError as exc:
            return f"🎵 {exc}"
        if not vc.is_connected():
            return "Voice channel disconnected while loading track."
        state = self._state(guild.id)
        slots_now = MAX_QUEUE - len(state.queue)
        if slots_now <= 0:
            return f"Music queue is full (max {MAX_QUEUE} tracks)."
        tracks = tracks[:slots_now]
        if play_next and len(tracks) == 1:
            state.queue.appendleft(tracks[0])
            self._invalidate_prefetch(state)
            state.last_notice = (
                f"⏭️ Playing next: **{tracks[0].title}** ({member.display_name})."
            )
        elif len(tracks) > 1:
            state.queue.extend(tracks)
            state.last_notice = (
                f"🎵 Queued **{len(tracks)}** tracks from playlist "
                f"(starting with **{tracks[0].title}**)."
            )
        else:
            pos = len(state.queue) + (1 if state.current is not None else 0)
            state.queue.append(tracks[0])
            if pos > 0:
                state.last_notice = (
                    f"🎵 Queued **#{pos}**: **{tracks[0].title}** "
                    f"(`{format_duration(tracks[0].duration)}`)."
                )
            else:
                state.last_notice = f"🎵 Now loading **{tracks[0].title}**!"
        if state.shuffle:
            state.shuffle_cycle_remaining += len(tracks)
        self._ensure_worker(guild)
        await self.refresh_controller(guild)
        return None

    async def _play_single_attempt(
        self,
        guild: discord.Guild,
        vc: discord.VoiceClient,
        state: GuildMusic,
        track: Track,
        *,
        seek_seconds: float = 0.0,
    ) -> tuple[float, int | None]:
        loop = asyncio.get_running_loop()
        done = asyncio.Event()
        state.track_done = done
        state.skip_requested = False
        state.current_seek_offset = seek_seconds
        source = build_ffmpeg_source(track, seek_seconds=seek_seconds)
        preroll_ms = 0.0
        play_source: discord.AudioSource = source
        if isinstance(source, discord.FFmpegAudio):
            t_pre = time.perf_counter()
            nb = NonBlockingAudioSource(source)
            await asyncio.to_thread(
                nb.wait_preroll, PREROLL_FRAMES, PREROLL_TIMEOUT_SECONDS
            )
            preroll_ms = (time.perf_counter() - t_pre) * 1000.0
            play_source = nb
        vc_kbps = _channel_target_bitrate_kbps(vc)
        tol_db = passthrough_tolerance_db_for_bitrate(vc_kbps)
        gain_db: float | None = (
            compute_track_gain_db(track.loudness_lufs, passthrough_tolerance_db=tol_db)
            if track.loudness_lufs is not None or play_source.is_opus()
            else None
        )
        handoff_ms = (
            (time.perf_counter() - state.last_track_ended_at) * 1000
            if state.last_track_ended_at > 0
            else 0.0
        )

        def on_done_cb(ev: asyncio.Event = done) -> None:
            loop.call_soon_threadsafe(ev.set)

        if gain_db is not None:
            self.hub.play_music(
                guild.id,
                vc,
                play_source,
                on_done=on_done_cb,
                gain_db=gain_db,
                passthrough_tolerance_db=tol_db,
            )
        else:
            self.hub.play_music(
                guild.id,
                vc,
                play_source,
                on_done=on_done_cb,
            )
        if state.resume_paused:
            state.resume_paused = False
            self.hub.mixer_for(guild.id).set_music_paused(paused=True)
            state.last_notice = "⏸️ Restored paused playback after restart."
        mode = (
            "opus-passthrough"
            if play_source.is_opus() and (gain_db is None or gain_db == 0.0)
            else ("opus-calibrated" if play_source.is_opus() else "pcm")
        )
        boost_tier = int(getattr(guild, "premium_tier", 0) or 0)
        log.info(
            "Music playing guild=%s vc_kbps=%d boost=%d title=%r fmt=%s "
            "mode=%s lufs=%s gain_db=%s duration=%ds seek=%.1fs "
            "preroll_ms=%.1f handoff_ms=%.1f",
            guild.id,
            vc_kbps,
            boost_tier,
            track.title,
            track.format_desc or "-",
            mode,
            f"{track.loudness_lufs:.2f}" if track.loudness_lufs is not None else "-",
            f"{gain_db:+.2f}" if gain_db is not None else "default",
            track.duration,
            seek_seconds,
            preroll_ms,
            handoff_ms,
        )
        await self.refresh_controller(guild)
        remaining = max(0, int(track.duration - seek_seconds))
        self._schedule_prefetch(state, remaining)

        async def _progress_ticker() -> None:
            try:
                while not done.is_set():
                    await asyncio.sleep(PROGRESS_TICK_SECONDS)
                    if done.is_set() or state.current is not track:
                        break
                    if (
                        state.controller_msg is not None
                        and not self.hub.mixer_for(guild.id).music_paused
                    ):
                        await self.refresh_controller(guild)
            except asyncio.CancelledError:
                raise

        ticker = asyncio.create_task(_progress_ticker())
        try:
            await done.wait()
        finally:
            if not ticker.done():
                ticker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await ticker
            self._cancel_prefetch(state)
        mixer = self.hub.mixer_for(guild.id)
        elapsed = mixer.music_elapsed_seconds
        proc = getattr(source, "_process", None)
        returncode = getattr(proc, "returncode", None)
        if not isinstance(returncode, int):
            saved_rc = getattr(source, "last_returncode", None)
            returncode = saved_rc if isinstance(saved_rc, int) else None
        err_tail = getattr(source, "stderr_tail", "")
        if err_tail and (returncode not in (None, 0) or elapsed < 2.0):
            qs = dict(parse_qsl(urlparse(track.stream_url).query))
            log.warning(
                "Music FFmpeg stderr for %r (rc=%s elapsed=%.1fs c=%s): %s",
                track.title,
                returncode,
                elapsed,
                qs.get("c", "-"),
                err_tail,
            )
        return elapsed, returncode if isinstance(returncode, int) else None

    async def _play_loop(
        self,
        guild: discord.Guild,
        state: GuildMusic,
        gen: int | None = None,
    ) -> None:
        my_gen = state.worker_gen if gen is None else gen
        try:
            while state.queue and state.worker_gen == my_gen:
                vc = guild_voice_client(guild)
                if vc is None or not vc.is_connected():
                    state.queue.clear()
                    break
                track = state.queue.popleft()
                state.stop_requested = False
                state.clear_all_requested = False
                state.current = track
                state.current_seek_offset = track.start_at
                state.last_notice = ""
                track_failed = False
                prefetched_hit: Track | None = None
                if track.webpage_url:
                    got = await default_governor().consume(
                        self._prefetch_key(state, track.webpage_url),
                        scope=self._prefetch_scope(state),
                        expected_epoch=state.prefetch_epoch,
                        wait_if_inflight=True,
                    )
                    if isinstance(got, Track) and got.webpage_url == track.webpage_url:
                        prefetched_hit = got
                if (
                    prefetched_hit is None
                    and state.prefetched is not None
                    and state.prefetched.webpage_url == track.webpage_url
                ):
                    prefetched_hit = state.prefetched
                if prefetched_hit is not None:
                    track = replace(prefetched_hit, start_at=track.start_at)
                    state.prefetched = None
                    state.current = track
                elif track.webpage_url and (
                    not track.stream_url
                    or time.monotonic() - track.fetched_at > STREAM_URL_TTL
                ):
                    try:
                        refreshed = await refresh_track(track)
                        if state.worker_gen != my_gen:
                            return
                        track = replace(refreshed, start_at=track.start_at)
                        state.current = track
                    except MusicError as exc:
                        if state.worker_gen != my_gen:
                            return
                        state.current = None
                        state.current_seek_offset = 0.0
                        state.last_notice = f"⚠️ Could not load **{track.title}**: {exc}"
                        await self.refresh_controller(guild)
                        continue
                seek_offset = track.start_at
                stalled_attempts = 0
                try:
                    attempt = 0
                    while attempt <= MAX_TRACK_RESUME_ATTEMPTS:
                        if state.worker_gen != my_gen:
                            return
                        elapsed, rc = await self._play_single_attempt(
                            guild, vc, state, track, seek_seconds=seek_offset
                        )
                        if state.worker_gen != my_gen:
                            return
                        if state.seek_requested is not None:
                            seek_offset = state.seek_requested
                            state.seek_requested = None
                            stalled_attempts = 0
                            continue
                        total_elapsed = seek_offset + elapsed
                        truncated_mid_song = (
                            track.duration >= 20
                            and total_elapsed < track.duration - 8.0
                        )
                        premature = (
                            not state.skip_requested
                            and not state.stop_requested
                            and vc.is_connected()
                            and (
                                (rc not in (None, 0))
                                or truncated_mid_song
                                or (
                                    track.duration >= 15
                                    and total_elapsed < min(track.duration - 5, 5.0)
                                )
                            )
                        )
                        if not premature:
                            break
                        if elapsed < 1.5:
                            stalled_attempts += 1
                        else:
                            stalled_attempts = 0
                        if (
                            attempt < MAX_TRACK_RESUME_ATTEMPTS
                            and stalled_attempts < 2
                            and track.webpage_url
                        ):
                            resume_at = (
                                max(0.0, total_elapsed - 1.0)
                                if total_elapsed >= 4.0
                                else 0.0
                            )
                            log.warning(
                                "Music track %r dropped at %.1f/%ds (rc=%s, "
                                "attempt=%d); refreshing URL and resuming at %.1fs",
                                track.title,
                                total_elapsed,
                                track.duration,
                                rc,
                                attempt + 1,
                                resume_at,
                            )
                            try:
                                use_cli_fallback = elapsed < 1.5 and bool(
                                    track.timing and track.timing.in_process
                                )
                                if use_cli_fallback:
                                    _INPROC_YTDLP.reset()
                                    log.info(
                                        "Music retrying %r with fresh CLI yt-dlp "
                                        "after early drop",
                                        track.title,
                                    )
                                track = (
                                    await refresh_track(track, force_cli=True)
                                    if use_cli_fallback
                                    else await refresh_track(track)
                                )
                                if state.worker_gen != my_gen:
                                    return
                                state.current = track
                                seek_offset = resume_at
                                attempt += 1
                                continue
                            except MusicError:
                                pass
                        log.warning(
                            "Music track %r failed playback (elapsed=%.1f/%ds rc=%s)",
                            track.title,
                            total_elapsed,
                            track.duration,
                            rc,
                        )
                        track_failed = True
                        state.last_notice = (
                            f"⚠️ Playback interrupted for **{track.title}** — moved on."
                            if total_elapsed >= 5.0
                            else f"⚠️ Playback failed for **{track.title}** — skipped."
                        )
                        break
                except asyncio.CancelledError:
                    raise
                except Exception:
                    track_failed = True
                    log.exception("Music playback error for %r", track.title)
                    if state.worker_gen == my_gen:
                        state.last_notice = (
                            f"⚠️ Playback error for **{track.title}** — skipped."
                        )
                finally:
                    if state.worker_gen == my_gen:
                        was_skipped = state.skip_requested
                        was_stopped = state.stop_requested
                        was_clear_all = state.clear_all_requested
                        if (
                            not was_stopped
                            and not was_clear_all
                            and not track_failed
                            and vc.is_connected()
                        ):
                            looped = replace(track, start_at=0.0)
                            if state.loop_mode == "single" and not was_skipped:
                                state.queue.appendleft(looped)
                            elif state.loop_mode == "all" and (
                                not was_skipped or state.queue
                            ):
                                state.queue.append(looped)
                                if state.shuffle:
                                    state.shuffle_cycle_remaining -= 1
                                    if (
                                        state.shuffle_cycle_remaining <= 0
                                        and len(state.queue) >= 2
                                    ):
                                        _shuffle_deque(
                                            state.queue,
                                            avoid_first_url=track.webpage_url,
                                        )
                                        state.shuffle_cycle_remaining = len(state.queue)
                        state.last_track_ended_at = time.perf_counter()
                        state.current = None
                        state.current_seek_offset = 0.0
                        state.track_done = None
                        state.skip_requested = False
                        state.clear_all_requested = False
        finally:
            if state.worker_gen == my_gen:
                self._cancel_prefetch(state)
                state.current = None
                state.current_seek_offset = 0.0
                state.track_done = None
                state.last_track_ended_at = 0.0
                if state.worker is asyncio.current_task():
                    state.worker = None
                self.arbiter.apply(guild.id, ReleaseOwner("music"))
                await self.refresh_controller(guild)

    def skip_track(self, guild: discord.Guild, clear_all: bool = False) -> bool:
        state = self.guilds.get(guild.id)
        if state is None:
            return False
        had_work = state.current is not None or bool(state.queue)
        state.skip_requested = True
        if clear_all:
            state.clear_all_requested = True
            state.queue.clear()
            state.prefetched = None
        mixer = self.hub.mixer_for(guild.id)
        stopped = mixer.stop_music()
        if state.track_done is not None:
            state.track_done.set()
        return had_work or stopped

    def stop_guild(
        self, guild: discord.Guild, *, retire_controller: bool = True
    ) -> None:
        owner_before = self.arbiter.owner_of(guild.id)
        state = self.guilds.get(guild.id)
        if state is not None:
            state.worker_gen += 1
            state.stop_requested = True
            state.clear_all_requested = True
            state.resume_paused = False
            state.loop_mode = "off"
            state.shuffle = False
            state.shuffle_cycle_remaining = 0
            state.queue.clear()
            state.current = None
            state.current_seek_offset = 0.0
            state.prefetched = None
            self._cancel_prefetch(state)
            if state.track_done is not None:
                state.track_done.set()
                state.track_done = None
            old_worker = state.worker
            state.worker = None
            if old_worker is not None and not old_worker.done():
                old_worker.cancel()
            if retire_controller:
                old_msg = state.controller_msg
                if state.controller_view is not None:
                    state.controller_view.stop()
                state.controller_view = None
                state.controller_msg = None
                self.guilds.pop(guild.id, None)
                if old_msg is not None:
                    with contextlib.suppress(RuntimeError):
                        loop = asyncio.get_running_loop()
                        task = loop.create_task(self._clear_message_view(old_msg))
                        self._cleanup_tasks.add(task)
                        task.add_done_callback(self._cleanup_tasks.discard)
        self.arbiter.apply(guild.id, ReleaseOwner("music"))
        if owner_before != "karaoke":
            self.hub.mixer_for(guild.id).stop_music()

    async def _clear_message_view(self, msg: discord.Message) -> None:
        with contextlib.suppress(discord.HTTPException):
            await _edit_controller_message(msg, view=None)

    async def open_controller(self, ctx: commands.Context[commands.Bot]) -> None:
        guild = ctx.guild
        if guild is None:
            return
        await self.post_controller(ctx, guild)

    def save_sessions(self, bot: commands.Bot, store: Store) -> int:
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
            state = self.guilds.get(guild.id)
            mixer = self.hub.mixer_for(guild.id)
            current = state.current if state is not None else None
            queue_items = list(state.queue) if state is not None else []
            autotts_entries = [
                {"user_id": uid, "use_super": bool(use_sup)}
                for (gid, uid), use_sup in self.tts.autotts_users.items()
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
                "Checkpointed VC session guild=%s vc=%s track=%r "
                "elapsed=%.1fs queued=%d",
                guild.id,
                voice_ch_id,
                current.title if current else "-",
                elapsed,
                len(queue_items),
            )
        return saved

    async def restore_sessions(self, bot: commands.Bot, store: Store) -> int:
        """Rejoin VC and seamlessly resume music/Auto-TTS after a bot restart."""
        sessions = store.load_music_sessions()
        if not sessions:
            return 0
        store.clear_music_sessions()
        now = time.time()
        restored = 0
        for sess in sessions:
            if now - sess.saved_at > SESSION_RESTORE_MAX_AGE_SECONDS:
                continue
            guild = bot.get_guild(sess.guild_id)
            if guild is None:
                continue
            vch = guild.get_channel(sess.voice_channel_id)
            if not isinstance(vch, (discord.VoiceChannel, discord.StageChannel)):
                continue
            # Only rejoin if at least one human is still in the voice channel
            humans = [m for m in vch.members if not m.bot]
            if not humans:
                continue
            vc = await self.tts._connect_channel(guild, vch)
            if vc is None:
                continue
            # Restore Auto-TTS users who are still in VC
            with contextlib.suppress(ValueError, TypeError):
                human_ids = {m.id for m in humans}
                for entry in json.loads(sess.autotts_json or "[]"):
                    uid = int(entry.get("user_id") or 0)
                    if uid in human_ids:
                        self.tts.autotts_users[(guild.id, uid)] = bool(
                            entry.get("use_super")
                        )
            state = self._state(guild.id)
            tch = guild.get_channel(sess.text_channel_id)
            if isinstance(tch, discord.abc.Messageable) and can_post(tch):
                state.channel = tch
            tracks: list[Track] = []
            if sess.current_json:
                with contextlib.suppress(ValueError, TypeError):
                    raw_cur = json.loads(sess.current_json)
                    if isinstance(raw_cur, dict):
                        raw_cur["start_at"] = max(0.0, sess.elapsed_s - 1.5)
                        cur_track = Track.from_dict(raw_cur)
                        if cur_track is not None:
                            tracks.append(cur_track)
            with contextlib.suppress(ValueError, TypeError):
                for raw_q in json.loads(sess.queue_json or "[]"):
                    if isinstance(raw_q, dict):
                        q_track = Track.from_dict(raw_q)
                        if q_track is not None:
                            tracks.append(q_track)
            if tracks:
                state.queue.extend(tracks)
                state.resume_paused = bool(sess.paused)
                state.last_notice = (
                    "⏸️ Restored paused playback after restart."
                    if sess.paused
                    else "🔄 Resumed playback cleanly after restart."
                )
                self._ensure_worker(guild)
            restored += 1
            log.info(
                "Restored VC session guild=%s vc=%s tracks=%d",
                guild.id,
                sess.voice_channel_id,
                len(tracks),
            )
        return restored

    async def _apply_loop_command(
        self, ctx: commands.Context[commands.Bot], mode: str
    ) -> None:
        guild = ctx.guild
        if guild is None:
            return
        state = self._state(guild.id)
        raw = mode.strip()
        if not raw:
            target = next_loop_mode(state.loop_mode)
        else:
            parsed = parse_loop_mode(raw)
            if parsed is None:
                await ui.show(
                    ctx,
                    ui.card(
                        "Usage: `?loop single`, `?loop all`, or `?loop off` "
                        "(also works via `?play loop single|all|off`).",
                        ui.CAPY,
                    ),
                )
                return
            target = parsed
        self.set_loop_mode(guild, target)
        emoji = {"single": "🔂", "all": "🔁", "off": "➡️"}[target]
        if state.controller_msg is not None:
            await self.refresh_controller(guild)
            with contextlib.suppress(discord.HTTPException):
                await ctx.message.add_reaction(emoji)
        else:
            await self.post_controller(ctx, guild)

    async def _apply_shuffle_command(
        self, ctx: commands.Context[commands.Bot], mode: str
    ) -> None:
        guild = ctx.guild
        if guild is None:
            return
        state = self._state(guild.id)
        low = mode.strip().casefold()
        if low in {"on", "enable", "enabled", "true", "1"}:
            self.toggle_shuffle(guild, enabled=True, reshuffle=True)
        elif low in {"off", "disable", "disabled", "false", "0"}:
            self.toggle_shuffle(guild, enabled=False)
        elif not low:
            if state.shuffle and len(state.queue) >= 2:
                self.toggle_shuffle(guild, enabled=True, reshuffle=True)
            else:
                self.toggle_shuffle(guild)
        else:
            await ui.show(
                ctx,
                ui.card(
                    "Usage: `?shuffle`, `?shuffle on`, or `?shuffle off` "
                    "(also works via `?play shuffle`).",
                    ui.CAPY,
                ),
            )
            return
        if state.controller_msg is not None:
            await self.refresh_controller(guild)
            with contextlib.suppress(discord.HTTPException):
                await ctx.message.add_reaction("🔀")
        else:
            await self.post_controller(ctx, guild)

    async def _apply_seek_command(
        self, ctx: commands.Context[commands.Bot], raw_ts: str
    ) -> None:
        guild = ctx.guild
        if guild is None:
            return
        state = self.guilds.get(guild.id)
        if state is None or state.current is None:
            await ui.show(ctx, ui.card("No song is playing right now.", ui.CAPY))
            return
        mixer = self.hub.mixer_for(guild.id)
        cur_elapsed = state.current_seek_offset + mixer.music_elapsed_seconds
        target = parse_timestamp(raw_ts, current_elapsed=cur_elapsed)
        if target is None:
            await ui.show(
                ctx,
                ui.card(
                    "Usage: `?play seek <mm:ss>` (e.g. `1:30`, `45`, `+15`, `-15`).",
                    ui.CAPY,
                ),
            )
            return
        applied = self.seek_track(guild, target)
        if applied is None:
            await ui.show(ctx, ui.card("No song is playing right now.", ui.CAPY))
            return
        state.last_notice = f"⏩ Seeked to `{format_duration(int(applied))}`."
        if state.controller_msg is not None:
            await self.refresh_controller(guild)
            with contextlib.suppress(discord.HTTPException):
                await ctx.message.add_reaction("⏩")
        else:
            await self.post_controller(ctx, guild)

    async def play_track(
        self,
        ctx: commands.Context[commands.Bot],
        query: str,
        *,
        play_next: bool = False,
    ) -> None:
        guild = ctx.guild
        if guild is None:
            return
        cleaned = " ".join(query.split()).strip()
        raw_parts = cleaned.split()
        low_parts = [p.casefold() for p in raw_parts]
        cur_state = self.guilds.get(guild.id)
        music_active = cur_state is not None and (
            cur_state.current is not None or bool(cur_state.queue)
        )
        if low_parts and not play_next:
            if low_parts[0] in {"loop", "repeat"} and (
                len(low_parts) == 1
                or (len(low_parts) == 2 and parse_loop_mode(low_parts[1]) is not None)
            ):
                await self._apply_loop_command(
                    ctx, low_parts[1] if len(low_parts) == 2 else ""
                )
                return
            if low_parts[0] == "shuffle" and (
                len(low_parts) == 1
                or (
                    len(low_parts) == 2
                    and low_parts[1] in {"on", "off", "enable", "disable"}
                )
            ):
                await self._apply_shuffle_command(
                    ctx, low_parts[1] if len(low_parts) == 2 else ""
                )
                return
            if low_parts[0] == "next" and len(raw_parts) >= 2:
                await self.play_track(ctx, " ".join(raw_parts[1:]), play_next=True)
                return
            if low_parts[0] == "seek" and len(raw_parts) == 2:
                await self._apply_seek_command(ctx, raw_parts[1])
                return
            if (
                low_parts[0] in {"remove", "rm", "del"}
                and len(raw_parts) == 2
                and raw_parts[1].isdigit()
            ):
                removed = self.remove_queued_track(guild, int(raw_parts[1]) - 1)
                if removed is None:
                    await ui.show(
                        ctx,
                        ui.card("That track number is not in the queue.", ui.CAPY),
                    )
                    return
                st = self._state(guild.id)
                st.last_notice = f"🗑️ Removed **{removed.title}** from queue."
                if st.controller_msg is not None:
                    await self.refresh_controller(guild)
                    with contextlib.suppress(discord.HTTPException):
                        await ctx.message.add_reaction("🗑️")
                else:
                    await self.post_controller(ctx, guild)
                return
            if len(low_parts) == 1:
                verb = low_parts[0]
                if verb in {"queue", "q", "np", "nowplaying"}:
                    await self._run_queue(ctx)
                    return
                if music_active:
                    if verb in {"pause", "resume", "unpause"}:
                        ctx.invoked_with = verb
                        await self._run_pause(ctx)
                        return
                    if verb == "stop":
                        await self._run_stop(ctx)
                        return
                    if verb == "skip":
                        self.skip_track(guild, clear_all=False)
                        st = self._state(guild.id)
                        st.last_notice = "⏭️ Skipped track."
                        if st.controller_msg is not None:
                            await self.refresh_controller(guild)
                            with contextlib.suppress(discord.HTTPException):
                                await ctx.message.add_reaction("⏭️")
                        else:
                            await self.post_controller(ctx, guild)
                        return
                    if verb in {"replay", "restart"}:
                        await self._apply_seek_command(ctx, "0")
                        return
                    if verb == "clear" and cur_state is not None and cur_state.queue:
                        cleared = self.clear_queue_only(guild)
                        cur_state.last_notice = (
                            f"🗑️ Cleared **{cleared}** upcoming track(s)."
                        )
                        if cur_state.controller_msg is not None:
                            await self.refresh_controller(guild)
                            with contextlib.suppress(discord.HTTPException):
                                await ctx.message.add_reaction("🗑️")
                        else:
                            await self.post_controller(ctx, guild)
                        return
        author_voice = getattr(ctx.author, "voice", None)
        user_ch = getattr(author_voice, "channel", None)
        conflict = self._voice_conflict_message(guild, user_ch)
        if conflict is not None:
            await ui.show(ctx, ui.card(conflict, ui.CAPY))
            return
        vc = await self.tts.ensure_voice(ctx)
        if vc is None:
            return
        state = self._state(guild.id)
        slots = MAX_QUEUE - len(state.queue)
        if slots <= 0:
            await ui.show(
                ctx,
                ui.card(f"Music queue is full (max {MAX_QUEUE} tracks).", ui.CAPY),
            )
            return
        async with ctx.typing():
            try:
                if is_playlist_url(cleaned):
                    tracks = await extract_playlist_tracks(
                        cleaned, ctx.author.display_name, limit=slots
                    )
                else:
                    tracks = [await extract_track(cleaned, ctx.author.display_name)]
            except MusicError as exc:
                await ui.show(ctx, ui.card(f"🎵 {exc}", ui.CAPY))
                return
        if not vc.is_connected():
            await ui.show(
                ctx,
                ui.card("Disconnected from voice while loading that track.", ui.CAPY),
            )
            return
        state = self._state(guild.id)
        slots_now = MAX_QUEUE - len(state.queue)
        if slots_now <= 0:
            await ui.show(
                ctx,
                ui.card(f"Music queue is full (max {MAX_QUEUE} tracks).", ui.CAPY),
            )
            return
        tracks = tracks[:slots_now]
        if play_next and len(tracks) == 1:
            state.queue.appendleft(tracks[0])
            self._invalidate_prefetch(state)
            state.last_notice = f"⏭️ Playing next: **{tracks[0].title}**"
        elif len(tracks) > 1:
            state.queue.extend(tracks)
            state.last_notice = (
                f"🎵 Queued **{len(tracks)}** tracks from playlist "
                f"(starting with **{tracks[0].title}**)."
            )
        else:
            position = len(state.queue) + (1 if state.current is not None else 0)
            state.queue.append(tracks[0])
            if position > 0:
                state.last_notice = f"🎵 Queued #{position}: **{tracks[0].title}**"
            else:
                state.last_notice = ""
        if state.shuffle:
            state.shuffle_cycle_remaining += len(tracks)
        self._ensure_worker(guild)
        await self.post_controller(ctx, guild)

    @commands.command(
        aliases=("repeat",),
        help=(
            "Loop the current song or entire queue: "
            "`?loop single`, `?loop all`, or `?loop off`."
        ),
    )
    @commands.guild_only()
    async def loop(self, ctx: commands.Context[commands.Bot], mode: str = "") -> None:
        await self._apply_loop_command(ctx, mode)

    @commands.command(
        brief="Shuffle the upcoming music queue or toggle shuffle mode.",
        help=(
            "Shuffle the upcoming music queue or toggle shuffle mode: "
            "`?shuffle`, `?shuffle on`, or `?shuffle off`."
        ),
    )
    @commands.guild_only()
    async def shuffle(
        self, ctx: commands.Context[commands.Bot], mode: str = ""
    ) -> None:
        await self._apply_shuffle_command(ctx, mode)

    async def _run_queue(self, ctx: commands.Context[commands.Bot]) -> None:
        guild = ctx.guild
        if guild is None:
            return
        if (
            self.arbiter.owner_of(guild.id) == "karaoke"
            and self.karaoke_queue_text is not None
        ):
            await ctx.reply(self.karaoke_queue_text(guild.id), allowed_mentions=ui.NONE)
            return
        await self.post_controller(ctx, guild)

    @commands.command(
        aliases=("q", "np", "nowplaying"),
        help="Show the live music player, progress bar, and upcoming queue.",
    )
    @commands.guild_only()
    async def queue(self, ctx: commands.Context[commands.Bot]) -> None:
        await self._run_queue(ctx)

    async def _run_pause(self, ctx: commands.Context[commands.Bot]) -> None:
        guild = ctx.guild
        if guild is None:
            return
        invoked = (ctx.invoked_with or "pause").casefold()
        if (
            self.arbiter.owner_of(guild.id) == "karaoke"
            and self.karaoke_pause is not None
        ):
            target_paused: bool | None = (
                False if invoked in {"resume", "unpause"} else None
            )
            notice = await self.karaoke_pause(guild, target_paused)
            if notice:
                with contextlib.suppress(discord.HTTPException):
                    await ctx.message.add_reaction("⏸️" if "Paused" in notice else "▶️")
                return
        mixer = self.hub.mixer_for(guild.id)
        if invoked in {"resume", "unpause"}:
            if not mixer.set_music_paused(paused=False):
                await ui.show(ctx, ui.card("No song is playing right now.", ui.CAPY))
                return
            paused = False
        else:
            paused = mixer.toggle_music_pause()
            if paused is None:
                await ui.show(ctx, ui.card("No song is playing right now.", ui.CAPY))
                return
        state = self._state(guild.id)
        self.arbiter.apply(guild.id, SetOwnerPaused("music", paused))
        title = state.current.title if state.current else "current track"
        state.last_notice = (
            f"⏸️ Paused **{title}**." if paused else f"▶️ Resumed **{title}**."
        )
        if state.controller_msg is not None:
            await self.refresh_controller(guild)
            with contextlib.suppress(discord.HTTPException):
                await ctx.message.add_reaction("⏸️" if paused else "▶️")
        else:
            await self.post_controller(ctx, guild)

    @commands.command(
        aliases=("resume", "unpause"),
        help="Pause or resume the currently playing song.",
    )
    @commands.guild_only()
    async def pause(self, ctx: commands.Context[commands.Bot]) -> None:
        await self._run_pause(ctx)

    async def _run_stop(self, ctx: commands.Context[commands.Bot]) -> None:
        guild = ctx.guild
        if guild is None:
            return
        if self.arbiter.owner_of(guild.id) == "karaoke":
            karaoke_stop = self.karaoke_stop or getattr(self.tts, "karaoke_stop", None)
            if karaoke_stop is not None and karaoke_stop(guild.id):
                await ui.show(
                    ctx,
                    ui.card(
                        "⏹️ Stopped karaoke and cleared the karaoke queue.", ui.CAPY
                    ),
                )
                return
        had_music = self.hub.mixer_for(guild.id).has_music or bool(
            self.guilds.get(guild.id) and self.guilds[guild.id].queue
        )
        state = self.guilds.get(guild.id)
        self.stop_guild(guild, retire_controller=False)
        if state is not None and state.controller_msg is not None:
            state.last_notice = (
                "⏹️ Stopped music and cleared the queue."
                if had_music
                else "No music is playing right now."
            )
            await self.refresh_controller(guild)
            with contextlib.suppress(discord.HTTPException):
                await ctx.message.add_reaction("⏹️")
            return
        body = (
            "⏹️ Stopped music and cleared the queue."
            if had_music
            else "No music is playing right now."
        )
        await ui.show(ctx, ui.card(body, ui.CAPY))

    @commands.command(
        help="Stop music playback and clear the music queue.",
    )
    @commands.guild_only()
    async def stop(self, ctx: commands.Context[commands.Bot]) -> None:
        await self._run_stop(ctx)

    @override
    async def cog_unload(self) -> None:
        for state in list(self.guilds.values()):
            self._cancel_prefetch(state)
            state.queue.clear()
            if state.controller_view is not None:
                state.controller_view.stop()
            if state.track_done is not None:
                state.track_done.set()
            if state.worker is not None and not state.worker.done():
                state.worker.cancel()
        tasks = [
            s.worker
            for s in self.guilds.values()
            if s.worker is not None and not s.worker.done()
        ]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if self._cleanup_tasks:
            cleanup = list(self._cleanup_tasks)
            for t in cleanup:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*cleanup, return_exceptions=True)
            self._cleanup_tasks.clear()
        self.guilds.clear()
