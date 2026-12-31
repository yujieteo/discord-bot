from __future__ import annotations

import asyncio
import contextlib
import importlib
import json
import logging
import math
import os
import re
import shutil
import sys
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Protocol, cast

from friendbot.music_models import (
    DEFAULT_AUDIO_FORMAT,
    EXTRACT_TIMEOUT,
    MAX_TRACK_SECONDS,
    ExtractionTiming,
    MusicError,
    Track,
    extract_loudness_lufs,
)
from friendbot.music_search import SearchCandidate, parse_chapters_from_info
from friendbot.speculate import (
    communicate_cancel_safe,
    current_priority,
    default_governor,
)

log = logging.getLogger(__name__)


class _YoutubeExtractor(Protocol):
    _call_api: Callable[..., object]


class _YoutubeDL(Protocol):
    def extract_info(self, url: str, *, download: bool = ...) -> object: ...

    def get_info_extractor(self, ie_key: str) -> _YoutubeExtractor: ...


class _YtDlpModule(Protocol):
    def YoutubeDL(self, params: dict[str, object]) -> _YoutubeDL: ...


def _discover_nix_ytdlp_site_packages(bin_path: str) -> list[str]:
    py_tag = f"python{sys.version_info.major}.{sys.version_info.minor}"
    resolved = Path(bin_path).resolve()
    candidate_dirs: list[str] = []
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
    return candidate_dirs


def _load_inprocess_ytdlp() -> _YtDlpModule | None:
    """Import yt_dlp directly, auto-discovering Nix wrapper site-packages if needed."""
    try:
        mod: object = importlib.import_module("yt_dlp")
        return cast(_YtDlpModule, mod)
    except ImportError:
        pass
    bin_path = os.environ.get("YTDLP_BIN") or shutil.which("yt-dlp")
    if not bin_path:
        return None
    added = False
    for path_str in _discover_nix_ytdlp_site_packages(bin_path):
        if path_str not in sys.path:
            sys.path.append(path_str)
            added = True
    if not added:
        return None
    try:
        mod = importlib.import_module("yt_dlp")
        return cast(_YtDlpModule, mod)
    except (ImportError, OSError, RuntimeError):
        return None


_yt_dlp: _YtDlpModule | None = _load_inprocess_ytdlp()


def _candidate_from_entry(entry: object) -> SearchCandidate | None:
    if not isinstance(entry, dict):
        return None
    entry_map = cast(dict[str, object], entry)
    if entry_map.get("is_live") is True or entry_map.get("live_status") == "is_live":
        return None
    dur_raw = entry_map.get("duration")
    dur = (
        int(dur_raw)
        if isinstance(dur_raw, (int, float))
        and not isinstance(dur_raw, bool)
        and dur_raw > 0
        else 0
    )
    if dur > MAX_TRACK_SECONDS:
        return None
    url = str(entry_map.get("webpage_url") or entry_map.get("url") or "").strip()
    if not url:
        return None
    if "://" not in url and entry_map.get("id"):
        url = f"https://www.youtube.com/watch?v={entry_map['id']}"
    title = str(entry_map.get("title") or "").strip()
    channel = str(entry_map.get("channel") or entry_map.get("uploader") or "").strip()
    return SearchCandidate(title=title, url=url, duration=dur, channel=channel)


def _pick_playable_candidates_from_dict(data: object) -> list[SearchCandidate]:
    if not isinstance(data, dict):
        return []
    entries = cast(dict[str, object], data).get("entries")
    if not isinstance(entries, list):
        return []
    found: list[SearchCandidate] = []
    for entry in cast(list[object], entries):
        cand = _candidate_from_entry(entry)
        if cand is not None:
            found.append(cand)
    return found


def pick_playable_search_candidates(raw_json: str) -> list[SearchCandidate]:
    return _pick_playable_candidates_from_dict(json.loads(raw_json))


def pick_playable_search_urls(raw_json: str) -> list[str]:
    return [c.url for c in pick_playable_search_candidates(raw_json)]


def pick_playable_search_url(raw_json: str) -> str | None:
    urls = pick_playable_search_urls(raw_json)
    return urls[0] if urls else None


class _InProcessYtDlp:
    """Warm in-process yt-dlp pool: avoids cold startups and captures loudnessDb."""

    def __init__(self) -> None:
        self._search_lock = threading.Lock()
        self._extract_lock = threading.Lock()
        self._search_ydl: _YoutubeDL | None = None
        self._extract_ydl: _YoutubeDL | None = None
        self._captured_loudness: float | None = None

    def _require_module(self) -> _YtDlpModule:
        if _yt_dlp is None:
            msg = "yt-dlp in-process module is unavailable."
            raise MusicError(msg)
        return _yt_dlp

    def _get_search_ydl(self) -> _YoutubeDL:
        if self._search_ydl is None:
            self._search_ydl = self._require_module().YoutubeDL(
                {
                    "quiet": True,
                    "no_warnings": True,
                    "ignoreconfig": True,
                    "extract_flat": True,
                    "skip_download": True,
                }
            )
        return self._search_ydl

    def _install_loudness_hook(self, ydl: _YoutubeDL) -> None:
        with contextlib.suppress(Exception):
            ie = ydl.get_info_extractor("Youtube")
            orig_call = getattr(ie, "_call_api", None)
            if not callable(orig_call):
                return

            def _wrapped_call(*args: object, **kwargs: object) -> object:
                res = orig_call(*args, **kwargs)
                if isinstance(res, Mapping):
                    res_map = cast(Mapping[str, object], res)
                    pc = res_map.get("playerConfig")
                    ac = (
                        cast(Mapping[str, object], pc).get("audioConfig")
                        if isinstance(pc, Mapping)
                        else None
                    )
                    loud = extract_loudness_lufs(
                        cast(Mapping[str, object], ac)
                        if isinstance(ac, Mapping)
                        else None
                    )
                    if loud is not None:
                        self._captured_loudness = loud
                return res

            ie._call_api = _wrapped_call

    def _get_extract_ydl(self) -> _YoutubeDL:
        if self._extract_ydl is None:
            ydl = self._require_module().YoutubeDL(
                {
                    "quiet": True,
                    "no_warnings": True,
                    "ignoreconfig": True,
                    "noplaylist": True,
                    "format": DEFAULT_AUDIO_FORMAT,
                    "skip_download": True,
                }
            )
            self._install_loudness_hook(ydl)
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

    def extract_info(self, target: str) -> tuple[dict[str, object], float | None]:
        with self._extract_lock:
            self._captured_loudness = None
            ydl = self._get_extract_ydl()
            info = ydl.extract_info(target, download=False)
            loudness = self._captured_loudness
        if not isinstance(info, dict):
            msg = "Could not find a playable track."
            raise MusicError(msg)
        return cast(dict[str, object], info), loudness


_INPROC_YTDLP = _InProcessYtDlp()


def reset_inprocess_ytdlp() -> None:
    """Clear the warm in-process yt-dlp pool so the next call starts fresh."""
    _INPROC_YTDLP.reset()


def _use_inprocess_ytdlp(ytdlp: str | None) -> bool:
    return _yt_dlp is not None and ytdlp is None


def _unwrap_ytdlp_entry(data: object) -> dict[str, object]:
    if not isinstance(data, dict):
        msg = "Could not find a playable track."
        raise MusicError(msg)
    entry = cast(dict[str, object], data)
    raw_entries = entry.get("entries")
    if isinstance(raw_entries, list):
        dict_entries = [
            cast(dict[str, object], e)
            for e in cast(list[object], raw_entries)
            if isinstance(e, dict)
        ]
        if not dict_entries:
            msg = "No matching tracks found."
            raise MusicError(msg)
        entry = dict_entries[0]
    if entry.get("is_live") is True:
        msg = "Livestreams are not supported — try a regular video or song."
        raise MusicError(msg)
    return entry


def _select_audio_stream(
    entry: dict[str, object],
) -> tuple[dict[str, object], str]:
    stream_url = str(entry.get("url") or "")
    if stream_url:
        return entry, stream_url
    raw_formats = entry.get("formats")
    if isinstance(raw_formats, list):
        audio_only = [
            cast(dict[str, object], fmt)
            for fmt in cast(list[object], raw_formats)
            if isinstance(fmt, dict)
            and cast(dict[str, object], fmt).get("url")
            and cast(dict[str, object], fmt).get("acodec") not in (None, "none")
        ]
        if audio_only:
            chosen = audio_only[-1]
            return chosen, str(chosen["url"])
    msg = "Could not extract an audio stream for that track."
    raise MusicError(msg)


def _extract_http_headers(
    selected_fmt: dict[str, object], entry: dict[str, object]
) -> dict[str, str]:
    raw_headers = selected_fmt.get("http_headers") or entry.get("http_headers")
    headers: dict[str, str] = {}
    if not isinstance(raw_headers, dict):
        return headers
    header_map = cast(dict[str, object], raw_headers)
    for key in ("User-Agent", "Referer", "Accept", "Accept-Language"):
        val = header_map.get(key)
        if isinstance(val, str) and "\r" not in val and "\n" not in val:
            headers[key] = val
    return headers


def _positive_int(raw: object) -> int:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 0:
        return int(raw)
    return 0


def _positive_float(raw: object) -> float:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 0:
        return float(raw)
    return 0.0


def _resolve_info_loudness(
    entry: dict[str, object], provided: float | None
) -> float | None:
    if provided is not None:
        return provided
    raw_loud = entry.get("loudness_lufs")
    if (
        isinstance(raw_loud, (int, float))
        and not isinstance(raw_loud, bool)
        and math.isfinite(raw_loud)
    ):
        return float(raw_loud)
    pc = entry.get("playerConfig")
    ac = (
        cast(dict[str, object], pc).get("audioConfig")
        if isinstance(pc, dict)
        else entry.get("audioConfig")
    )
    return extract_loudness_lufs(
        cast(dict[str, object], ac) if isinstance(ac, dict) else None
    )


def parse_ytdlp_info(
    data: object,
    requester: str,
    *,
    loudness_lufs: float | None = None,
    timing: ExtractionTiming | None = None,
) -> Track:
    entry = _unwrap_ytdlp_entry(data)
    duration = _positive_int(entry.get("duration"))
    if duration > MAX_TRACK_SECONDS:
        hours = MAX_TRACK_SECONDS // 3600
        msg = f"Keep tracks under {hours} hours."
        raise MusicError(msg)
    selected_fmt, stream_url = _select_audio_stream(entry)
    title = str(entry.get("title") or "Untitled track")[:120]
    webpage_url = str(entry.get("webpage_url") or entry.get("original_url") or "")
    headers = _extract_http_headers(selected_fmt, entry)
    acodec_raw = selected_fmt.get("acodec") or entry.get("acodec")
    acodec = str(acodec_raw) if acodec_raw and str(acodec_raw) != "none" else ""
    sample_rate = _positive_int(selected_fmt.get("asr") or entry.get("asr"))
    channels = _positive_int(
        selected_fmt.get("audio_channels") or entry.get("audio_channels")
    )
    bitrate_kbps = _positive_float(selected_fmt.get("abr") or entry.get("abr"))
    resolved_loudness = _resolve_info_loudness(entry, loudness_lufs)
    fmt_parts = [
        str(x)
        for x in (
            selected_fmt.get("format_id") or entry.get("format_id"),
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
        loudness_lufs=resolved_loudness,
        timing=timing,
        chapters=parse_chapters_from_info(entry),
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
