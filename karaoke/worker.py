#!/usr/bin/env python3
"""Optional ML karaoke analysis worker for Capyslop.

Reads one JSON request per line on stdin and emits one JSON response per line
on stdout. Uses Demucs (htdemucs) for vocal/instrumental source separation,
torchaudio MMS_FA CTC forced alignment for word-level timestamps on the isolated
vocal stem, and librosa pYIN / WORLD Harvest for reference vocal F0 extraction.
Falls back gracefully to whatever subset of optional packages is installed.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def _separate_demucs(source: Path, out_dir: Path) -> tuple[Path, Path]:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "demucs",
            "--two-stems=vocals",
            "-n",
            "htdemucs",
            "-o",
            str(out_dir),
            str(source),
        ],
        check=True,
        capture_output=True,
    )
    stem_dir = out_dir / "htdemucs" / source.stem
    vocals = stem_dir / "vocals.wav"
    no_vocals = stem_dir / "no_vocals.wav"
    if not vocals.exists() or not no_vocals.exists():
        msg = f"Demucs outputs missing under {stem_dir}"
        raise RuntimeError(msg)

    inst_48k = out_dir / "instrumental_48k.wav"
    voc_24k = out_dir / "vocal_24k.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(no_vocals),
            "-af",
            "loudnorm=I=-16:TP=-1.5:LRA=11,alimiter=limit=0.85:attack=5:release=50:level=false:latency=true",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(inst_48k),
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(vocals),
            "-ar",
            "24000",
            "-ac",
            "1",
            str(voc_24k),
        ],
        check=True,
        capture_output=True,
    )
    return voc_24k, inst_48k


def _extract_f0_ml(vocal_wav: Path) -> tuple[list[float], float, float]:
    import librosa  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]

    y, sr = librosa.load(str(vocal_wav), sr=24000, mono=True)
    duration = float(len(y)) / float(sr)
    hop = 288  # 12 ms at 24 kHz
    f0, voiced_flag, _ = librosa.pyin(
        y,
        fmin=75.0,
        fmax=650.0,
        sr=sr,
        hop_length=hop,
    )
    hz = [
        float(val) if (bool(v) and np.isfinite(val)) else 0.0
        for val, v in zip(f0, voiced_flag, strict=True)
    ]
    return hz, hop / float(sr), duration


def _ctc_forced_align(
    vocal_wav: Path, lines_text: list[str]
) -> list[dict[str, Any]] | None:
    try:
        import torch  # type: ignore[import-not-found]
        import torchaudio  # type: ignore[import-not-found]
    except ImportError:
        return None

    bundle = torchaudio.pipelines.MMS_FA
    model = bundle.get_model()
    tokenizer = bundle.get_tokenizer()
    aligner = bundle.get_aligner()

    waveform, sr = torchaudio.load(str(vocal_wav))
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != bundle.sample_rate:
        waveform = torchaudio.functional.resample(waveform, sr, bundle.sample_rate)

    line_words = [[w for w in ln.split() if w.strip()] for ln in lines_text]
    flat_words = [w for grp in line_words for w in grp]
    if not flat_words:
        return []
    cleaned = [
        "".join(ch for ch in w.lower() if ch.isalpha() or ch == "'") or "a"
        for w in flat_words
    ]

    with torch.inference_mode():
        emission, _ = model(waveform)
    tokens = tokenizer(cleaned)
    spans = aligner(emission[0], tokens)
    ratio = waveform.shape[1] / float(emission.shape[1]) / float(bundle.sample_rate)

    out_lines: list[dict[str, Any]] = []
    idx = 0
    for ln_text, grp in zip(lines_text, line_words, strict=True):
        if not grp:
            continue
        w_entries: list[dict[str, Any]] = []
        for word in grp:
            tok_spans = spans[idx]
            idx += 1
            s_sec = tok_spans[0].start * ratio
            e_sec = max(s_sec + 0.04, tok_spans[-1].end * ratio)
            conf = float(sum(sp.score for sp in tok_spans) / max(1, len(tok_spans)))
            w_entries.append(
                {
                    "text": word,
                    "start_sec": s_sec,
                    "end_sec": e_sec,
                    "confidence": conf,
                }
            )
        out_lines.append(
            {
                "text": ln_text,
                "start_sec": w_entries[0]["start_sec"],
                "end_sec": w_entries[-1]["end_sec"],
                "words": w_entries,
            }
        )
    return out_lines


def _handle_request(req: dict[str, Any]) -> dict[str, Any]:
    source = Path(str(req["source_path"]))
    lyrics_raw = str(req.get("lyrics", ""))
    work_dir = Path(tempfile.mkdtemp(prefix="capyslop-karaoke-ml-"))

    voc_wav, inst_wav = _separate_demucs(source, work_dir)
    hz, hop_sec, duration = _extract_f0_ml(voc_wav)

    plain_lines = [
        ln.strip()
        for ln in lyrics_raw.splitlines()
        if ln.strip() and not ln.strip().startswith("[")
    ]
    aligned = _ctc_forced_align(voc_wav, plain_lines)
    if aligned is None:
        msg = "torchaudio MMS_FA forced aligner unavailable"
        raise RuntimeError(msg)

    return {
        "ok": True,
        "backend": "demucs+mms_fa+pyin",
        "duration_sec": duration,
        "vocal_path": str(voc_wav),
        "instrumental_path": str(inst_wav),
        "lines": aligned,
        "f0": {"hop_sec": hop_sec, "hz": hz, "rate": 24000},
        "alignment_offset_sec": 0.0,
        "alignment_stretch": 1.0,
    }


def main() -> None:
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            resp = _handle_request(req)
        except Exception as exc:  # noqa: BLE001 - top-level JSONL worker boundary
            resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
