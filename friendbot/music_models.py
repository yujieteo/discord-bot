from __future__ import annotations

import asyncio
import math
import random
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, Protocol
from urllib.parse import ParseResult, parse_qsl, urlencode, urlparse, urlunparse

import discord

from friendbot.music_search import (
    Chapter,
    DisambiguationResult,
    SearchCandidate,
    parse_chapters_from_info,
)
from friendbot.voice_mixer import OPUS_PASSTHROUGH_GAIN_TOLERANCE_DB

MAX_QUEUE = 50
MAX_TRACK_SECONDS = 6 * 3600
EXTRACT_TIMEOUT = 25.0
STREAM_URL_TTL = 20 * 60.0
STREAM_EXPIRY_SAFETY_MARGIN = 120.0
PREFETCH_LEAD_SECONDS = 25.0
PROGRESS_TICK_SECONDS = 15.0
LONG_TRACK_TICK_SECONDS = 30.0
CONTROLLER_TIMEOUT = 6 * 3600.0
VOICE_STUDIO_TIMEOUT = 600.0
DISAMBIGUATE_TIMEOUT = 120.0
MAX_TRACK_RESUME_ATTEMPTS = 3
MAX_LONG_TRACK_RESUMES = 20
LONG_TRACK_PROGRESS_RESET_SECONDS = 30.0
SESSION_RESTORE_MAX_AGE_SECONDS = 180.0
PROGRESS_WIDTH = 12
MUSIC_TARGET_LUFS = -14.0
MUSIC_MAX_BOOST_DB = 9.0
MUSIC_MAX_CUT_DB = -18.0
PREROLL_FRAMES = 3
PREROLL_TIMEOUT_SECONDS = 0.60
MUSIC_AUDIO_FILTER = (
    "aresample=48000:resampler=soxr:precision=28:dither_method=triangular"
)
MUSIC_LOUDNORM_FILTER = MUSIC_AUDIO_FILTER
BLOCKED_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})
DEFAULT_AUDIO_FORMAT = "bestaudio[acodec=opus]/bestaudio/best"
HLS_AUDIO_FORMAT = "bestaudio[protocol^=m3u8]/bestaudio/best"

LoopMode = Literal["off", "single", "all"]

_LOOP_OFF_ALIASES = frozenset({"off", "none", "disable", "disabled", "0", "stop"})
_LOOP_SINGLE_ALIASES = frozenset({"single", "one", "1", "track", "song", "current"})
_LOOP_ALL_ALIASES = frozenset({"all", "queue", "playlist", "list"})


class MusicControllerViewProtocol(Protocol):
    message: discord.Message | None

    def sync_items(self, *, force: bool = False) -> bool: ...

    def stop(self) -> None: ...


class MusicError(RuntimeError):
    pass


class AmbiguousTrackError(MusicError):
    """Raised when a search query needs user disambiguation before queuing."""

    def __init__(self, query: str, result: DisambiguationResult) -> None:
        super().__init__(result.reason or f"Multiple matches found for {query!r}.")
        self.query = query
        self.result = result


@dataclass(frozen=True, slots=True)
class SkipEvent:
    track: Track
    skipped_by: str
    skipped_by_id: int
    elapsed_s: float
    via: str = ""
    cleared_count: int = 0
    at: float = field(default_factory=time.time)


@dataclass(frozen=True, slots=True)
class ExtractionTiming:
    search_ms: float = 0.0
    extract_ms: float = 0.0
    total_ms: float = 0.0
    in_process: bool = False


def _coerce_nonneg_int(raw: object) -> int:
    if isinstance(raw, bool):
        return 0
    if isinstance(raw, int):
        return max(0, raw)
    if isinstance(raw, float) and math.isfinite(raw):
        return max(0, int(raw))
    if isinstance(raw, str):
        try:
            return max(0, int(raw))
        except ValueError:
            return 0
    return 0


def _coerce_nonneg_float(raw: object) -> float:
    if isinstance(raw, bool):
        return 0.0
    if isinstance(raw, (int, float)) and math.isfinite(raw):
        return max(0.0, float(raw))
    if isinstance(raw, str):
        try:
            val = float(raw)
        except ValueError:
            return 0.0
        return max(0.0, val) if math.isfinite(val) else 0.0
    return 0.0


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
    chapters: tuple[Chapter, ...] = ()
    alternatives: tuple[SearchCandidate, ...] = ()
    chapter_jump_label: str = ""

    @property
    def can_opus_passthrough(self) -> bool:
        """True when source is 48 kHz stereo Opus (Discord's native wire codec)."""
        return (
            self.acodec.casefold() == "opus"
            and self.sample_rate in (0, 48000)
            and self.channels in (0, 2)
        )

    def to_dict(self) -> dict[str, object]:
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
            "chapters": [
                {
                    "title": c.title,
                    "start_time": c.start_time,
                    "end_time": c.end_time,
                }
                for c in self.chapters
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Track | None:
        webpage_url = str(data.get("webpage_url") or "").strip()
        title = str(data.get("title") or "").strip()
        if not webpage_url or not title:
            return None
        loud_raw = data.get("loudness_lufs")
        loud_val = (
            float(loud_raw)
            if isinstance(loud_raw, (int, float))
            and not isinstance(loud_raw, bool)
            and math.isfinite(loud_raw)
            else None
        )
        raw_chaps = data.get("chapters")
        chapters = (
            parse_chapters_from_info({"chapters": raw_chaps})
            if isinstance(raw_chaps, list)
            else ()
        )
        return cls(
            title=title[:120],
            webpage_url=webpage_url,
            stream_url="",
            duration=_coerce_nonneg_int(data.get("duration")),
            requester=str(data.get("requester") or "Friend")[:60],
            fetched_at=0.0,
            start_at=_coerce_nonneg_float(data.get("start_at")),
            format_desc=str(data.get("format_desc") or ""),
            acodec=str(data.get("acodec") or ""),
            sample_rate=_coerce_nonneg_int(data.get("sample_rate")),
            channels=_coerce_nonneg_int(data.get("channels")),
            bitrate_kbps=_coerce_nonneg_float(data.get("bitrate_kbps")),
            loudness_lufs=loud_val,
            chapters=chapters,
        )


def extract_stream_expiry(stream_url: str) -> float | None:
    """Parse YouTube's signed `expire=<unix_ts>` query parameter if present."""
    if not stream_url or "expire=" not in stream_url:
        return None
    pairs = dict(parse_qsl(urlparse(stream_url).query))
    raw = pairs.get("expire", "").strip()
    if not raw or not raw.isdigit():
        return None
    val = float(int(raw))
    return val if val > 1_000_000_000.0 else None


def is_stream_url_stale(track: Track, *, now_mono: float | None = None) -> bool:
    """True when a track needs a fresh stream URL from yt-dlp before playing."""
    if not track.stream_url:
        return True
    mono = time.monotonic() if now_mono is None else now_mono
    if track.fetched_at <= 0.0 or (mono - track.fetched_at) > STREAM_URL_TTL:
        return True
    exp = extract_stream_expiry(track.stream_url)
    return exp is not None and time.time() >= (exp - STREAM_EXPIRY_SAFETY_MARGIN)


def _finite_number(val: object) -> float | None:
    if (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(val)
    ):
        return float(val)
    return None


def extract_loudness_lufs(audio_config: Mapping[str, object] | None) -> float | None:
    """Extract YouTube's precomputed ITU-R BS.1770 integrated loudness (LUFS)."""
    if not isinstance(audio_config, Mapping):
        return None
    for key in ("trackAbsoluteLoudnessLkfs", "perceptualLoudnessDb"):
        num = _finite_number(audio_config.get(key))
        if num is not None and -60.0 <= num <= 0.0:
            return num
    loud_db = _finite_number(audio_config.get("loudnessDb"))
    if loud_db is None:
        return None
    target_val = _finite_number(audio_config.get("loudnessTargetLkfs"))
    target = target_val if target_val is not None else -14.0
    est = target + loud_db
    return est if -60.0 <= est <= 0.0 else None


def compute_track_gain_db(
    loudness_lufs: float | None,
    *,
    target_lufs: float = MUSIC_TARGET_LUFS,
    passthrough_tolerance_db: float = OPUS_PASSTHROUGH_GAIN_TOLERANCE_DB,
) -> float:
    """Compute static, zero-pumping gain in dB to align a track to target_lufs."""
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


def _parse_relative_timestamp(cleaned: str, current_elapsed: float) -> float | None:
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


def _parse_colon_timestamp(cleaned: str) -> float | None:
    parts = cleaned.split(":")
    if len(parts) not in {2, 3} or not all(p.isdigit() for p in parts):
        return None
    nums = [int(p) for p in parts]
    if len(nums) == 2:
        mins, secs = nums
        return float(mins * 60 + secs) if secs < 60 else None
    hrs, mins, secs = nums
    return float(hrs * 3600 + mins * 60 + secs) if (mins < 60 and secs < 60) else None


def parse_timestamp(raw: str, *, current_elapsed: float = 0.0) -> float | None:
    """Parse ``mm:ss``, ``hh:mm:ss``, ``90s``, or relative ``+15``/``-15`` offsets."""
    cleaned = raw.strip().casefold()
    if not cleaned:
        return None
    if cleaned[0] in {"+", "-"}:
        return _parse_relative_timestamp(cleaned, current_elapsed)
    if ":" in cleaned:
        return _parse_colon_timestamp(cleaned)
    try:
        secs_f = float(cleaned.rstrip("s"))
    except ValueError:
        return None
    return secs_f if (math.isfinite(secs_f) and secs_f >= 0.0) else None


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


def extract_embedded_playlist_url(raw: str) -> str | None:
    """Return YouTube playlist URL when a watch URL carries a real `&list=`."""
    if "://" not in raw:
        return None
    parsed = urlparse(raw.strip())
    host = (parsed.hostname or "").casefold()
    if not host.endswith(("youtube.com", "youtu.be")):
        return None
    pairs = dict(parse_qsl(parsed.query, keep_blank_values=True))
    list_id = pairs.get("list", "").strip()
    if not list_id or list_id.upper().startswith(("RD", "WL", "LL")):
        return None
    return f"https://www.youtube.com/playlist?list={list_id}"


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
    controller_view: MusicControllerViewProtocol | None = None
    channel: discord.abc.Messageable | None = None
    last_notice: str = ""
    preserve_notice_once: bool = False
    last_track_ended_at: float = 0.0
    worker_gen: int = 0
    skip_history: deque[SkipEvent] = field(default_factory=lambda: deque(maxlen=20))
    last_search_query: str = ""
    last_search_candidates: tuple[SearchCandidate, ...] = ()
    last_search_target_url: str = ""
    last_embedded_playlist_url: str = ""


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


def _strip_youtube_mix_params(parsed: ParseResult, host: str, cleaned: str) -> str:
    if not (host.endswith(("youtube.com", "youtu.be")) and parsed.query):
        return cleaned
    pairs = parse_qsl(parsed.query, keep_blank_values=True)
    has_video = host.endswith("youtu.be") or any(k == "v" for k, _ in pairs)
    if not has_video:
        return cleaned
    filtered = [
        (k, v)
        for k, v in pairs
        if not (
            (k == "list" and v.upper().startswith("RD"))
            or k in {"start_radio", "index"}
        )
    ]
    if len(filtered) == len(pairs):
        return cleaned
    return urlunparse(parsed._replace(query=urlencode(filtered)))


def sanitize_query(raw: str) -> str:
    cleaned = " ".join(raw.split()).strip()
    if not cleaned:
        msg = "Give me a song name or YouTube URL to play."
        raise MusicError(msg)
    if "://" not in cleaned:
        return f"ytsearch1:{cleaned}"
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"}:
        msg = "Only http:// and https:// links are allowed."
        raise MusicError(msg)
    host = (parsed.hostname or "").casefold()
    if not host or host in BLOCKED_HOSTS or host.endswith(".local"):
        msg = "That URL host is not allowed."
        raise MusicError(msg)
    return _strip_youtube_mix_params(parsed, host, cleaned)
