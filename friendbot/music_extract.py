from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from dataclasses import replace

from friendbot.music_models import (
    DEFAULT_AUDIO_FORMAT,
    EXTRACT_TIMEOUT,
    MAX_QUEUE,
    AmbiguousTrackError,
    ExtractionTiming,
    MusicError,
    Track,
    compute_track_gain_db,
    extract_embedded_playlist_url,
    format_duration,
    sanitize_query,
)
from friendbot.music_search import (
    DisambiguationResult,
    SearchCandidate,
    assess_disambiguation,
    build_fallback_queries,
    find_movement_chapter,
    parse_music_query,
)
from friendbot.music_ytdlp import (
    _INPROC_YTDLP,
    _InProcessYtDlp,
    _load_inprocess_ytdlp,
    _pick_playable_candidates_from_dict,
    _run_ytdlp,
    _use_inprocess_ytdlp,
    _yt_dlp,
    parse_ytdlp_info,
    parse_ytdlp_json,
    pick_playable_search_candidates,
    pick_playable_search_url,
    pick_playable_search_urls,
    reset_inprocess_ytdlp,
)

__all__ = [
    "_INPROC_YTDLP",
    "_InProcessYtDlp",
    "_flat_search_once",
    "_load_inprocess_ytdlp",
    "_pick_playable_candidates_from_dict",
    "_run_ytdlp",
    "_use_inprocess_ytdlp",
    "_yt_dlp",
    "extract_playlist_tracks",
    "extract_track",
    "parse_ytdlp_info",
    "parse_ytdlp_json",
    "pick_playable_search_candidates",
    "pick_playable_search_url",
    "pick_playable_search_urls",
    "refresh_track",
    "reset_inprocess_ytdlp",
    "search_disambiguated_candidates",
    "search_track_candidates",
]

log = logging.getLogger(__name__)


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


async def _flat_search_once(
    terms: str,
    limit: int,
    *,
    use_inproc: bool,
    ytdlp: str | None = None,
) -> tuple[list[SearchCandidate], bool]:
    """Run one flat YouTube search pass, returning (candidates, still_use_inproc)."""
    if use_inproc:
        try:
            found = await asyncio.wait_for(
                asyncio.to_thread(_INPROC_YTDLP.search_flat, terms, limit),
                EXTRACT_TIMEOUT,
            )
            return found, True
        except Exception:
            log.debug(
                "In-process yt_dlp search failed; falling back to CLI",
                exc_info=True,
            )
    flat = await _run_ytdlp(
        [
            "--flat-playlist",
            "--no-warnings",
            "--ignore-config",
            "--dump-single-json",
            "--",
            f"ytsearch{limit}:{terms}",
        ],
        ytdlp=ytdlp,
    )
    return pick_playable_search_candidates(flat.decode("utf-8", "replace")), False


async def search_disambiguated_candidates(
    query: str,
    *,
    ytdlp: str | None = None,
    force_cli: bool = False,
    force_picker: bool = False,
) -> tuple[DisambiguationResult, bool]:
    """Run multi-pass search + deep disambiguation; returns (result, use_inproc)."""
    cleaned = " ".join(query.split()).strip()
    parsed = parse_music_query(cleaned)
    use_inproc = False if force_cli else _use_inprocess_ytdlp(ytdlp)
    found, use_inproc = await _flat_search_once(
        cleaned, 12, use_inproc=use_inproc, ytdlp=ytdlp
    )
    pass_count = 1
    used_recovery = False
    for fb in build_fallback_queries(cleaned, found, parsed=parsed):
        with contextlib.suppress(MusicError, ValueError, KeyError, TypeError):
            extra, use_inproc = await _flat_search_once(
                fb, 8, use_inproc=use_inproc, ytdlp=ytdlp
            )
            if extra:
                found.extend(extra)
            pass_count += 1
            if fb.casefold() != parsed.base_query.casefold():
                used_recovery = True
    result = assess_disambiguation(
        cleaned,
        found,
        parsed=parsed,
        used_recovery=used_recovery,
        pass_count=pass_count,
        force_picker=force_picker,
    )
    return result, use_inproc


async def _resolve_search_plan(
    search_terms: str,
    *,
    ytdlp: str | None,
    force_cli: bool,
    allow_disambiguate: bool,
    force_picker: bool,
    requested_movement: int | None,
    use_inproc: bool,
) -> tuple[list[str], tuple[SearchCandidate, ...], int | None, bool, bool, float]:
    t_s0 = time.perf_counter()
    disambig: DisambiguationResult | None = None
    with contextlib.suppress(MusicError, ValueError, KeyError, TypeError):
        disambig, use_inproc = await search_disambiguated_candidates(
            search_terms,
            ytdlp=ytdlp,
            force_cli=force_cli,
            force_picker=force_picker,
        )
    search_ms = (time.perf_counter() - t_s0) * 1000.0
    if disambig is None:
        return (
            [f"ytsearch1:{search_terms}"],
            (),
            requested_movement,
            False,
            use_inproc,
            search_ms,
        )
    mvt_req = (
        requested_movement
        if requested_movement is not None
        else disambig.parsed.movement
    )
    top = disambig.top
    runner_up = disambig.scored[1] if len(disambig.scored) > 1 else None
    log.info(
        "Music disambiguate query=%r passes=%d hits=%d top=%r "
        "score=%.3f conf=%.2f runner_up=%.3f decision=%s reason=%r",
        search_terms[:80],
        disambig.pass_count,
        len(disambig.scored),
        top.candidate.title[:70] if top else "-",
        top.score if top else 0.0,
        top.confidence if top else 0.0,
        runner_up.score if runner_up else 0.0,
        "picker" if (allow_disambiguate and disambig.needs_picker) else "auto",
        disambig.reason,
    )
    if not disambig.scored:
        log.warning(
            "yt-dlp search for %r returned only unrelated hits (%d pass(es))",
            search_terms,
            disambig.pass_count,
        )
        msg = (
            f"No matching tracks found for **{search_terms[:80]}**. "
            "Try a more specific title/artist or paste a YouTube link."
        )
        raise MusicError(msg)
    if (allow_disambiguate or force_picker) and disambig.needs_picker:
        raise AmbiguousTrackError(search_terms, disambig)
    candidates = [sc.candidate.url for sc in disambig.scored[:3]]
    alternatives = tuple(sc.candidate for sc in disambig.scored[:8])
    return (
        candidates,
        alternatives,
        mvt_req,
        bool(top and top.is_single_movement),
        use_inproc,
        search_ms,
    )


async def _extract_candidate_inproc(
    candidate: str,
    requester: str,
    *,
    search_ms: float,
    t_total_0: float,
) -> Track:
    t_e0 = time.perf_counter()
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
    return parse_ytdlp_info(info, requester, loudness_lufs=loud, timing=timing)


async def _extract_candidate_cli(
    candidate: str,
    requester: str,
    *,
    effective_format: str,
    ytdlp: str | None,
    search_ms: float,
    t_total_0: float,
) -> Track:
    t_e0 = time.perf_counter()
    stdout = await _run_ytdlp(
        [
            "--no-playlist",
            "--no-warnings",
            "--ignore-config",
            "-f",
            effective_format,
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
    return parse_ytdlp_info(
        json.loads(stdout.decode("utf-8", "replace")),
        requester,
        timing=timing,
    )


def _finalize_extracted_track(
    track: Track,
    *,
    query: str,
    mvt_req: int | None,
    top_is_single_mvt: bool,
    alternatives: tuple[SearchCandidate, ...],
) -> Track:
    if (
        mvt_req is not None
        and not top_is_single_mvt
        and track.chapters
        and track.start_at <= 0.0
    ):
        chap = find_movement_chapter(track.chapters, mvt_req)
        if chap is not None:
            ts_lbl = format_duration(int(chap.start_time))
            label = f"Mvt {mvt_req}: {chap.title} ({ts_lbl})"
            track = replace(track, start_at=chap.start_time, chapter_jump_label=label)
    if alternatives:
        track = replace(track, alternatives=alternatives)
    gain_db = compute_track_gain_db(track.loudness_lufs)
    timing = track.timing or ExtractionTiming()
    log.info(
        "Music resolved query=%r -> title=%r fmt=%s dur=%ds start=%.1fs "
        "chapters=%d lufs=%s gain_db=%+.2f inproc=%s "
        "search_ms=%.1f extract_ms=%.1f",
        query[:80],
        track.title,
        track.format_desc or "-",
        track.duration,
        track.start_at,
        len(track.chapters),
        f"{track.loudness_lufs:.2f}" if track.loudness_lufs is not None else "-",
        gain_db,
        timing.in_process,
        timing.search_ms,
        timing.extract_ms,
    )
    return track


async def extract_track(
    query: str,
    requester: str,
    *,
    ytdlp: str | None = None,
    force_cli: bool = False,
    format_selector: str | None = None,
    allow_disambiguate: bool = False,
    force_picker: bool = False,
    requested_movement: int | None = None,
) -> Track:
    t_total_0 = time.perf_counter()
    target = sanitize_query(query)
    candidates = [target]
    alternatives: tuple[SearchCandidate, ...] = ()
    effective_format = format_selector or DEFAULT_AUDIO_FORMAT
    use_inproc = (
        False
        if (force_cli or format_selector is not None)
        else _use_inprocess_ytdlp(ytdlp)
    )
    search_ms = 0.0
    mvt_req = requested_movement
    top_is_single_mvt = False
    if target.startswith("ytsearch1:"):
        (
            candidates,
            alternatives,
            mvt_req,
            top_is_single_mvt,
            use_inproc,
            search_ms,
        ) = await _resolve_search_plan(
            target.removeprefix("ytsearch1:"),
            ytdlp=ytdlp,
            force_cli=force_cli,
            allow_disambiguate=allow_disambiguate,
            force_picker=force_picker,
            requested_movement=requested_movement,
            use_inproc=use_inproc,
        )
    last_err: MusicError | None = None
    for candidate in candidates:
        try:
            track = (
                await _extract_candidate_inproc(
                    candidate, requester, search_ms=search_ms, t_total_0=t_total_0
                )
                if use_inproc
                else await _extract_candidate_cli(
                    candidate,
                    requester,
                    effective_format=effective_format,
                    ytdlp=ytdlp,
                    search_ms=search_ms,
                    t_total_0=t_total_0,
                )
            )
            return _finalize_extracted_track(
                track,
                query=query,
                mvt_req=mvt_req,
                top_is_single_mvt=top_is_single_mvt,
                alternatives=alternatives,
            )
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
    track: Track,
    *,
    ytdlp: str | None = None,
    force_cli: bool = False,
    format_selector: str | None = None,
) -> Track:
    if not track.webpage_url:
        return track
    return await extract_track(
        track.webpage_url,
        track.requester,
        ytdlp=ytdlp,
        force_cli=force_cli,
        format_selector=format_selector,
    )


async def _fetch_flat_playlist(
    target: str, cap: int, *, ytdlp: str | None
) -> list[SearchCandidate]:
    if _use_inprocess_ytdlp(ytdlp):
        try:
            found = await asyncio.wait_for(
                asyncio.to_thread(_INPROC_YTDLP.extract_flat_url, target),
                EXTRACT_TIMEOUT,
            )
            if found:
                return found[:cap]
        except Exception:
            log.debug(
                "In-process yt_dlp playlist flat extract failed; falling back to CLI",
                exc_info=True,
            )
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
    return pick_playable_search_candidates(flat.decode("utf-8", "replace"))[:cap]


async def extract_playlist_tracks(
    url: str,
    requester: str,
    *,
    limit: int = MAX_QUEUE,
    ytdlp: str | None = None,
) -> list[Track]:
    """Extract up to ``limit`` tracks from a YouTube playlist URL."""
    embedded = extract_embedded_playlist_url(url)
    target = sanitize_query(embedded or url)
    cap = max(1, min(MAX_QUEUE, limit))
    found = await _fetch_flat_playlist(target, cap, ytdlp=ytdlp)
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
        if cand.url:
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
