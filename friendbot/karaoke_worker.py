from __future__ import annotations

import asyncio
import json
import logging
import os
import shlex
from pathlib import Path
from typing import Any

from friendbot.karaoke_dsp import (
    VOCAL_ANALYSIS_RATE,
    F0Contour,
    KaraokeTrackAnalysis,
    LyricLine,
    WordTiming,
    analyze_track_dsp_async,
)
from friendbot.speculate import communicate_cancel_safe

log = logging.getLogger(__name__)

WORKER_TIMEOUT = 180.0


def configured_worker_command() -> list[str] | None:
    raw = os.environ.get("KARAOKE_WORKER_CMD", "").strip()
    if not raw:
        return None
    return shlex.split(raw)


def _parse_worker_analysis(payload: dict[str, Any]) -> KaraokeTrackAnalysis:
    inst_path = Path(str(payload["instrumental_path"]))
    vocal_path = Path(str(payload["vocal_path"]))
    inst_wav = inst_path.read_bytes()
    vocal_wav = vocal_path.read_bytes()

    raw_lines = payload.get("lines") or []
    lines: list[LyricLine] = []
    for item in raw_lines:
        if not isinstance(item, dict):
            continue
        raw_words = item.get("words") or []
        words: list[WordTiming] = []
        for w in raw_words:
            if not isinstance(w, dict):
                continue
            words.append(
                WordTiming(
                    text=str(w["text"]),
                    start_sec=float(w["start_sec"]),
                    end_sec=float(w["end_sec"]),
                    confidence=float(w.get("confidence", 1.0)),
                )
            )
        lines.append(
            LyricLine(
                text=str(item["text"]),
                start_sec=float(item["start_sec"]),
                end_sec=float(item["end_sec"]),
                words=tuple(words),
            )
        )

    f0_raw = payload.get("f0") or {}
    f0 = F0Contour(
        hop_sec=float(f0_raw.get("hop_sec", 0.012)),
        hz=tuple(float(v) for v in (f0_raw.get("hz") or ())),
        rate=int(f0_raw.get("rate", VOCAL_ANALYSIS_RATE)),
    )
    return KaraokeTrackAnalysis(
        duration_sec=float(payload.get("duration_sec", 0.0)),
        vocal_stem_wav=vocal_wav,
        instrumental_wav=inst_wav,
        lines=tuple(lines),
        f0=f0,
        alignment_offset_sec=float(payload.get("alignment_offset_sec", 0.0)),
        alignment_stretch=float(payload.get("alignment_stretch", 1.0)),
        backend=str(payload.get("backend", "ml-worker")),
    )


async def analyze_track_with_worker(
    source_path: str | Path,
    lyrics_raw: str,
    *,
    worker_cmd: list[str] | None = None,
    timeout: float = WORKER_TIMEOUT,
) -> KaraokeTrackAnalysis:
    """Delegate stem separation + CTC forced alignment + F0 extraction to ML worker."""
    cmd = worker_cmd or configured_worker_command()
    if not cmd:
        msg = "KARAOKE_WORKER_CMD is not configured"
        raise RuntimeError(msg)

    request = json.dumps(
        {
            "action": "analyze",
            "source_path": str(Path(source_path).resolve()),
            "lyrics": lyrics_raw,
        },
        ensure_ascii=False,
    )
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    try:
        stdout, stderr = await communicate_cancel_safe(
            proc,
            input_bytes=(request + "\n").encode("utf-8"),
            timeout_s=timeout,
        )
    except TimeoutError as exc:
        msg = f"Karaoke ML worker timed out after {timeout:.0f}s"
        raise RuntimeError(msg) from exc

    if proc.returncode != 0 or not stdout:
        err = stderr.decode("utf-8", errors="replace").strip().splitlines()
        detail = err[-1] if err else f"exit={proc.returncode}"
        msg = f"Karaoke ML worker failed: {detail}"
        raise RuntimeError(msg)

    response = json.loads(stdout.decode("utf-8", errors="replace").splitlines()[-1])
    if not isinstance(response, dict) or not response.get("ok"):
        msg = f"Karaoke ML worker error: {response}"
        raise RuntimeError(msg)
    return _parse_worker_analysis(response)


async def analyze_track(
    source_path: str | Path,
    lyrics_raw: str,
    *,
    ffmpeg: str | None = None,
    worker_cmd: list[str] | None = None,
) -> KaraokeTrackAnalysis:
    """Run ML karaoke worker when configured, falling back cleanly to pure DSP."""
    cmd = worker_cmd if worker_cmd is not None else configured_worker_command()
    if cmd:
        try:
            return await analyze_track_with_worker(
                source_path, lyrics_raw, worker_cmd=cmd
            )
        except Exception:
            log.warning(
                "Karaoke ML worker unavailable; falling back to pure-DSP analyzer",
                exc_info=True,
            )
    return await analyze_track_dsp_async(source_path, lyrics_raw, ffmpeg=ffmpeg)
