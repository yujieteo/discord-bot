from __future__ import annotations

import asyncio
import io
import logging
import math
import re
import subprocess
import sys
import tempfile
import wave
from array import array
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from friendbot import autotune, config, fast
from friendbot.karaoke_phonetics import (
    analyze_phrase,
    estimate_singing_units,
    has_non_latin_script,
)
from friendbot.kokoro_audio import PCM_BYTES, pcm

log = logging.getLogger(__name__)
ffmpeg_bin = config.ffmpeg_bin
FFMPEG_BIN = ffmpeg_bin()
FFMPEG_SYNC_TIMEOUT = 120.0


_LRC_TIME_RE = re.compile(r"\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]")
_ENHANCED_WORD_RE = re.compile(r"<(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?>")
_LRC_META_RE = re.compile(r"^\[[a-zA-Z]+:.*\]$")

VOCAL_ANALYSIS_RATE = 24000
BACKING_RATE = 48000


@dataclass(frozen=True, slots=True)
class WordTiming:
    text: str
    start_sec: float
    end_sec: float
    confidence: float = 1.0
    romaji: str = ""
    reading: str = ""
    span_id: str = ""
    override_pinned: bool = False

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "text": self.text,
            "start_ms": round(self.start_sec * 1000.0, 1),
            "end_ms": round(self.end_sec * 1000.0, 1),
            "confidence": round(self.confidence, 3),
        }
        if self.romaji:
            out["romaji"] = self.romaji
        if self.reading:
            out["reading"] = self.reading
        if self.span_id:
            out["span_id"] = self.span_id
        if self.override_pinned:
            out["override_pinned"] = True
        return out


@dataclass(frozen=True, slots=True)
class LyricLine:
    text: str
    start_sec: float
    end_sec: float
    words: tuple[WordTiming, ...]
    romaji: str = ""
    language: str = ""
    phrase_id: str = ""
    fold_group: str | None = None

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "text": self.text,
            "start_ms": round(self.start_sec * 1000.0, 1),
            "end_ms": round(self.end_sec * 1000.0, 1),
            "words": [w.to_dict() for w in self.words],
        }
        if self.romaji:
            out["romaji"] = self.romaji
        if self.language:
            out["language"] = self.language
        if self.phrase_id:
            out["phrase_id"] = self.phrase_id
        if self.fold_group:
            out["fold_group"] = self.fold_group
        return out


@dataclass(frozen=True, slots=True)
class F0Contour:
    hop_sec: float
    hz: tuple[float, ...]
    rate: int = VOCAL_ANALYSIS_RATE

    def hz_at(self, t_sec: float) -> float:
        if not self.hz or self.hop_sec <= 0.0:
            return 0.0
        pos = t_sec / self.hop_sec
        if pos < 0.0 or pos >= len(self.hz):
            return 0.0
        lo = int(pos)
        hi = min(len(self.hz) - 1, lo + 1)
        a = self.hz[lo]
        b = self.hz[hi]
        if a <= 0.0:
            return b
        if b <= 0.0:
            return a
        return a + (pos - lo) * (b - a)

    def slice_window(self, start_sec: float, end_sec: float) -> F0Contour:
        if not self.hz or self.hop_sec <= 0.0 or end_sec <= start_sec:
            return F0Contour(hop_sec=self.hop_sec or 0.012, hz=(), rate=self.rate)
        i0 = max(0, math.floor(start_sec / self.hop_sec))
        i1 = min(len(self.hz), math.ceil(end_sec / self.hop_sec) + 1)
        return F0Contour(hop_sec=self.hop_sec, hz=self.hz[i0:i1], rate=self.rate)

    def median_voiced_hz(self) -> float:
        voiced = sorted(v for v in self.hz if v > 0.0)
        if not voiced:
            return 0.0
        return voiced[len(voiced) // 2]


@dataclass(frozen=True, slots=True)
class ParsedLyrics:
    lines: tuple[LyricLine, ...]
    has_timestamps: bool


@dataclass(frozen=True, slots=True)
class VocalFeatures:
    rate: int
    duration_sec: float
    hop_sec: float
    rms: tuple[float, ...]
    onset: tuple[float, ...]
    activity: tuple[float, ...]
    f0: F0Contour


@dataclass(frozen=True, slots=True)
class KaraokeTrackAnalysis:
    duration_sec: float
    vocal_stem_wav: bytes
    instrumental_wav: bytes
    lines: tuple[LyricLine, ...]
    f0: F0Contour
    alignment_offset_sec: float
    alignment_stretch: float
    backend: str = "dsp"


def _parse_ts(mins_s: str, secs_s: str, frac_s: str | None) -> float:
    mins = int(mins_s)
    secs = int(secs_s)
    if not frac_s:
        frac = 0.0
    elif len(frac_s) == 1:
        frac = int(frac_s) / 10.0
    elif len(frac_s) == 2:
        frac = int(frac_s) / 100.0
    else:
        frac = int(frac_s[:3]) / 1000.0
    return mins * 60.0 + secs + frac


def _line_syllable_weight(text: str) -> float:
    if has_non_latin_script(text):
        return float(estimate_singing_units(text))
    return float(max(1, sum(autotune.estimate_syllables(w) for w in text.split())))


def _alignment_word_tokens(text: str) -> list[str]:
    if has_non_latin_script(text):
        phrase = analyze_phrase(text)
        if phrase.tokens:
            return [tok.surface for tok in phrase.tokens]
    return [tok for tok in text.split() if tok.strip()]


def _distribute_words_linearly(
    text: str, start_sec: float, end_sec: float, *, confidence: float = 0.5
) -> tuple[WordTiming, ...]:
    if has_non_latin_script(text):
        phrase = analyze_phrase(text)
        if phrase.tokens:
            span = max(0.08, end_sec - start_sec)
            weights = [float(max(1, tok.mora_count)) for tok in phrase.tokens]
            total_w = sum(weights) or float(len(phrase.tokens))
            out_cjk: list[WordTiming] = []
            cursor = start_sec
            for idx, (tok, w) in enumerate(zip(phrase.tokens, weights, strict=True)):
                dur = span * (w / total_w)
                nxt = end_sec if idx == len(phrase.tokens) - 1 else cursor + dur
                out_cjk.append(
                    WordTiming(
                        text=tok.surface,
                        start_sec=cursor,
                        end_sec=max(cursor + 0.03, nxt),
                        confidence=confidence,
                        romaji=tok.romaji if tok.language in ("ja", "ko") else "",
                        reading=tok.reading if tok.language in ("ja", "ko") else "",
                    )
                )
                cursor = nxt
            return tuple(out_cjk)

    tokens = [tok for tok in text.split() if tok.strip()]
    if not tokens:
        return ()
    span = max(0.08, end_sec - start_sec)
    weights = [float(autotune.estimate_syllables(tok)) for tok in tokens]
    total_w = sum(weights) or float(len(tokens))
    out: list[WordTiming] = []
    cursor = start_sec
    for idx, (tok, w) in enumerate(zip(tokens, weights, strict=True)):
        dur = span * (w / total_w)
        nxt = end_sec if idx == len(tokens) - 1 else cursor + dur
        out.append(
            WordTiming(
                text=tok,
                start_sec=cursor,
                end_sec=max(cursor + 0.03, nxt),
                confidence=confidence,
            )
        )
        cursor = nxt
    return tuple(out)


def parse_lyrics_input(raw: str, *, default_duration_sec: float = 0.0) -> ParsedLyrics:
    """Parse standard LRC, enhanced word-timed LRC, or plain lyric lines."""
    timed_entries: list[tuple[float, str, tuple[WordTiming, ...] | None]] = []
    plain_lines: list[str] = []

    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        tags = list(_LRC_TIME_RE.finditer(line))
        if tags:
            remainder = _LRC_TIME_RE.sub("", line).strip()
            if not remainder:
                continue
            enhanced_tags = list(_ENHANCED_WORD_RE.finditer(remainder))
            for tag in tags:
                t_sec = _parse_ts(tag.group(1), tag.group(2), tag.group(3))
                if enhanced_tags:
                    words: list[WordTiming] = []
                    for i, em in enumerate(enhanced_tags):
                        w_start = _parse_ts(em.group(1), em.group(2), em.group(3))
                        seg_start = em.end()
                        seg_end = (
                            enhanced_tags[i + 1].start()
                            if i + 1 < len(enhanced_tags)
                            else len(remainder)
                        )
                        w_text = remainder[seg_start:seg_end].strip()
                        if not w_text:
                            continue
                        w_end = (
                            _parse_ts(
                                enhanced_tags[i + 1].group(1),
                                enhanced_tags[i + 1].group(2),
                                enhanced_tags[i + 1].group(3),
                            )
                            if i + 1 < len(enhanced_tags)
                            else w_start + 0.35
                        )
                        words.append(
                            WordTiming(
                                text=w_text,
                                start_sec=w_start,
                                end_sec=max(w_start + 0.04, w_end),
                                confidence=0.85,
                            )
                        )
                    clean_text = " ".join(w.text for w in words)
                    if clean_text:
                        timed_entries.append((t_sec, clean_text, tuple(words)))
                else:
                    timed_entries.append((t_sec, remainder, None))
        elif _LRC_META_RE.match(line):
            continue
        else:
            plain_lines.append(line)

    if timed_entries:
        timed_entries.sort(key=lambda item: item[0])
        lines: list[LyricLine] = []
        for idx, (start_sec, text, explicit_words) in enumerate(timed_entries):
            if explicit_words:
                end_sec = max(w.end_sec for w in explicit_words)
                words_t = explicit_words
            else:
                if idx + 1 < len(timed_entries):
                    next_start = timed_entries[idx + 1][0]
                    est_dur = min(
                        max(0.6, next_start - start_sec - 0.05),
                        max(1.2, 0.36 * _line_syllable_weight(text)),
                    )
                    end_sec = start_sec + est_dur
                else:
                    est_dur = max(1.4, 0.36 * _line_syllable_weight(text))
                    end_sec = (
                        min(default_duration_sec, start_sec + est_dur)
                        if default_duration_sec > start_sec + 0.5
                        else start_sec + est_dur
                    )
                words_t = _distribute_words_linearly(
                    text, start_sec, end_sec, confidence=0.5
                )
            lines.append(
                LyricLine(
                    text=text,
                    start_sec=start_sec,
                    end_sec=max(start_sec + 0.12, end_sec),
                    words=words_t,
                )
            )
        return ParsedLyrics(lines=tuple(lines), has_timestamps=True)

    # Plain unaligned lyrics
    if not plain_lines:
        return ParsedLyrics(lines=(), has_timestamps=False)
    total_dur = (
        default_duration_sec if default_duration_sec > 0.0 else len(plain_lines) * 3.0
    )
    weights = [_line_syllable_weight(ln) for ln in plain_lines]
    total_w = sum(weights) or float(len(plain_lines))
    cursor = 0.0
    out_lines: list[LyricLine] = []
    for ln, w in zip(plain_lines, weights, strict=True):
        dur = max(0.4, total_dur * (w / total_w))
        end = cursor + dur
        out_lines.append(
            LyricLine(
                text=ln,
                start_sec=cursor,
                end_sec=end,
                words=_distribute_words_linearly(ln, cursor, end, confidence=0.2),
            )
        )
        cursor = end
    return ParsedLyrics(lines=tuple(out_lines), has_timestamps=False)


def _wav_bytes_from_pcm16(raw: bytes, rate: int, channels: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(PCM_BYTES)
        wf.setframerate(rate)
        wf.writeframes(raw)
    return buf.getvalue()


def _run_ffmpeg_sync(
    args: Sequence[str],
    *,
    input_bytes: bytes | None = None,
    ffmpeg: str | None = None,
    timeout: float = FFMPEG_SYNC_TIMEOUT,
) -> bytes:
    binary = ffmpeg or ffmpeg_bin()
    try:
        proc = subprocess.run(
            [binary, *args],
            input=input_bytes,
            capture_output=True,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        msg = f"ffmpeg timed out after {timeout:.0f}s"
        raise RuntimeError(msg) from exc
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace").strip().splitlines()
        msg = (
            f"ffmpeg failed ({proc.returncode}): {detail[-1] if detail else 'unknown'}"
        )
        raise RuntimeError(msg)
    return proc.stdout


def _measure_lufs_and_peak(
    source_path: str | Path,
    *,
    ffmpeg: str | None = None,
    timeout: float = FFMPEG_SYNC_TIMEOUT,
) -> tuple[float, float]:
    """Measure integrated LUFS and sample peak (dBFS) via ffmpeg ebur128."""
    binary = ffmpeg or ffmpeg_bin()
    try:
        proc = subprocess.run(
            [
                binary,
                "-hide_banner",
                "-i",
                str(source_path),
                "-af",
                "ebur128=peak=true",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        log.warning("ffmpeg ebur128 timed out after %.0fs for %s", timeout, source_path)
        return -14.0, -1.0
    err = proc.stderr.decode("utf-8", errors="replace")
    lufs_hits = re.findall(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", err)
    peak_hits = re.findall(r"Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS", err)
    lufs = float(lufs_hits[-1]) if lufs_hits else -14.0
    peak = float(peak_hits[-1]) if peak_hits else -1.0
    return lufs, peak


_NOTE_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
_PITCH_BARS = "▁▂▃▄▅▆▇█"


def midi_to_note_name(midi: int) -> str:
    """Format an integer MIDI pitch (e.g. 60 -> 'C4', 58 -> 'Bb3')."""
    clamped = max(12, min(108, int(midi)))
    octave = (clamped // 12) - 1
    return f"{_NOTE_NAMES[clamped % 12]}{octave}"


def format_pitch_shift(semitones: int) -> str:
    """Human-readable pitch shift label (no music-theory jargon)."""
    if semitones == 0:
        return "Original pitch"
    steps = abs(semitones)
    unit = "step" if steps == 1 else "steps"
    direction = "higher" if semitones > 0 else "lower"
    return f"{steps} {unit} {direction}"


def format_sync_offset(offset_sec: float) -> str:
    """Human-readable lyrics timing offset label."""
    if abs(offset_sec) < 0.01:
        return "On time"
    direction = "earlier" if offset_sec < 0 else "later"
    return f"{abs(offset_sec):.2f}s {direction}"


def _song_midi_bounds(f0: F0Contour) -> tuple[float, float]:
    voiced = sorted(69.0 + 12.0 * math.log2(hz / 440.0) for hz in f0.hz if hz >= 70.0)
    if len(voiced) < 4:
        return 52.0, 72.0
    lo = voiced[max(0, int(0.08 * (len(voiced) - 1)))]
    hi = voiced[min(len(voiced) - 1, int(0.92 * (len(voiced) - 1)))]
    if hi - lo < 8.0:
        mid = 0.5 * (lo + hi)
        return mid - 4.0, mid + 4.0
    return lo, hi


def _register_name(norm_height: float) -> str:
    if norm_height < 0.34:
        return "Low"
    if norm_height > 0.67:
        return "High"
    return "Mid"


def human_melody_cue(
    f0: F0Contour,
    start_sec: float,
    end_sec: float,
    *,
    pitch_shift: int = 0,
) -> str:
    """Plain-English melody height & direction cue for live VC karaoke."""
    if not f0.hz or f0.hop_sec <= 0.0 or end_sec <= start_sec:
        return ""
    i0 = max(0, math.floor(start_sec / f0.hop_sec))
    i1 = min(len(f0.hz), math.ceil(end_sec / f0.hop_sec))
    if i1 <= i0:
        return ""
    midis = [
        69.0 + 12.0 * math.log2(hz / 440.0) + pitch_shift
        for hz in f0.hz[i0:i1]
        if hz >= 70.0
    ]
    if len(midis) < 3:
        return ""
    song_lo, song_hi = _song_midi_bounds(f0)
    span = max(8.0, song_hi - song_lo)
    third = max(1, len(midis) // 3)
    start_m = sorted(midis[:third])[third // 2]
    end_m = sorted(midis[-third:])[third // 2]
    med_m = sorted(midis)[len(midis) // 2]
    start_reg = _register_name((start_m - song_lo) / span)
    end_reg = _register_name((end_m - song_lo) / span)
    mid_reg = _register_name((med_m - song_lo) / span)
    delta = end_m - start_m
    if delta >= 2.2:
        shape = "rising ↗"
    elif delta <= -2.2:
        shape = "falling ↘"
    elif max(midis) - min(midis) >= 4.5:
        shape = "wave 〜"
    else:
        shape = "steady →"
    reg = f"{start_reg} → {end_reg}" if start_reg != end_reg else mid_reg
    return f"Melody: {reg} ({shape})"


def extract_line_pitch_segments(
    f0: F0Contour,
    start_sec: float,
    end_sec: float,
    *,
    pitch_shift: int = 0,
    buckets: int = 16,
) -> list[tuple[float, float, float]]:
    """Return ``(rel_start, rel_end, norm_height_0_1)`` bars for KTV pitch lanes."""
    if not f0.hz or f0.hop_sec <= 0.0 or end_sec <= start_sec:
        return []
    i0 = max(0, math.floor(start_sec / f0.hop_sec))
    i1 = min(len(f0.hz), math.ceil(end_sec / f0.hop_sec))
    if i1 <= i0:
        return []
    song_lo, song_hi = _song_midi_bounds(f0)
    # Expand lane range slightly so ±pitch shifts stay visibly inside the lane
    lane_lo = song_lo - 4.0
    lane_hi = song_hi + 4.0
    lane_span = max(12.0, lane_hi - lane_lo)

    n_b = max(6, buckets)
    span_len = max(1, i1 - i0)
    raw_heights: list[float | None] = []
    for b in range(n_b):
        b0 = i0 + (b * span_len) // n_b
        b1 = max(b0 + 1, i0 + ((b + 1) * span_len) // n_b)
        vals = [
            69.0 + 12.0 * math.log2(hz / 440.0) + pitch_shift
            for hz in f0.hz[b0:b1]
            if hz >= 70.0
        ]
        if not vals:
            raw_heights.append(None)
        else:
            med = sorted(vals)[len(vals) // 2]
            raw_heights.append(max(0.05, min(0.95, (med - lane_lo) / lane_span)))

    # Merge adjacent buckets at similar pitch height into smooth KTV phrase bars
    segments: list[tuple[float, float, float]] = []
    idx = 0
    while idx < n_b:
        h = raw_heights[idx]
        if h is None:
            idx += 1
            continue
        start_b = idx
        acc = [h]
        idx += 1
        while idx < n_b:
            nxt = raw_heights[idx]
            if nxt is None or abs(nxt - (sum(acc) / len(acc))) > 0.14:
                break
            acc.append(nxt)
            idx += 1
        avg_h = sum(acc) / len(acc)
        segments.append((start_b / n_b, idx / n_b, avg_h))
    return segments


def line_pitch_guide(
    f0: F0Contour,
    start_sec: float,
    end_sec: float,
    *,
    pitch_shift: int = 0,
    slots: int = 8,
) -> str:
    """Build a transposed melody pitch guide (notes + contour bar) for a lyric line."""
    if not f0.hz or f0.hop_sec <= 0.0 or end_sec <= start_sec:
        return ""
    i0 = max(0, math.floor(start_sec / f0.hop_sec))
    i1 = min(len(f0.hz), math.ceil(end_sec / f0.hop_sec))
    if i1 <= i0:
        return ""
    midis = [
        69.0 + 12.0 * math.log2(hz / 440.0) + pitch_shift
        for hz in f0.hz[i0:i1]
        if hz >= 70.0
    ]
    if len(midis) < 2:
        return ""
    sorted_m = sorted(midis)
    lo_m = sorted_m[max(0, int(0.10 * (len(sorted_m) - 1)))]
    hi_m = sorted_m[min(len(sorted_m) - 1, int(0.90 * (len(sorted_m) - 1)))]
    med_m = sorted_m[len(sorted_m) // 2]
    lo_name = midi_to_note_name(round(lo_m))
    hi_name = midi_to_note_name(round(hi_m))
    note_label = (
        f"♪ {midi_to_note_name(round(med_m))}"
        if round(hi_m) - round(lo_m) <= 1
        else f"♪ {lo_name}-{hi_name}"
    )

    # Sample compact contour bar across the line's span
    span_len = max(1, i1 - i0)
    bar_chars: list[str] = []
    span_range = max(4.0, hi_m - lo_m)
    for s in range(max(4, slots)):
        b0 = i0 + (s * span_len) // slots
        b1 = max(b0 + 1, i0 + ((s + 1) * span_len) // slots)
        bucket = [
            69.0 + 12.0 * math.log2(hz / 440.0) + pitch_shift
            for hz in f0.hz[b0:b1]
            if hz >= 70.0
        ]
        if not bucket:
            bar_chars.append("·")
        else:
            val = sorted(bucket)[len(bucket) // 2]
            frac = max(0.0, min(1.0, (val - lo_m) / span_range))
            bar_chars.append(_PITCH_BARS[round(frac * (len(_PITCH_BARS) - 1))])
    return f"{note_label}  {''.join(bar_chars)}"


def shift_lyric_lines(
    lines: Sequence[LyricLine],
    offset_sec: float,
    *,
    duration_sec: float = 0.0,
) -> tuple[LyricLine, ...]:
    """Shift every lyric line and word by ``offset_sec`` without dropping lines."""
    if not lines or abs(offset_sec) < 1e-6:
        return tuple(lines)
    hi_cap = duration_sec if duration_sec > 0.0 else float("inf")
    shifted: list[LyricLine] = []
    for ln in lines:
        ns = max(0.0, min(hi_cap, ln.start_sec + offset_sec))
        ne = max(ns + 0.08, min(hi_cap, ln.end_sec + offset_sec))
        words_out = tuple(
            WordTiming(
                text=w.text,
                start_sec=max(0.0, min(hi_cap, w.start_sec + offset_sec)),
                end_sec=max(
                    max(0.0, min(hi_cap, w.start_sec + offset_sec)) + 0.03,
                    min(hi_cap, w.end_sec + offset_sec),
                ),
                confidence=w.confidence,
                romaji=w.romaji,
                reading=w.reading,
                span_id=w.span_id,
                override_pinned=w.override_pinned,
            )
            for w in ln.words
        )
        shifted.append(
            LyricLine(
                text=ln.text,
                start_sec=ns,
                end_sec=ne,
                words=words_out,
                romaji=ln.romaji,
                language=ln.language,
                phrase_id=ln.phrase_id,
                fold_group=ln.fold_group,
            )
        )
    return tuple(shifted)


def pitch_shift_wav_ffmpeg(
    wav_bytes: bytes,
    semitones: int,
    *,
    ffmpeg: str | None = None,
) -> bytes:
    """Tempo-preserving key/pitch shift (-12..+12 semitones) with exact 0 ms drift."""
    semi = max(-12, min(12, int(semitones)))
    if semi == 0 or not wav_bytes:
        return wav_bytes
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        rate = wf.getframerate()
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        n_frames = wf.getnframes()
    if rate <= 0 or n_frames == 0:
        return wav_bytes
    expected_bytes = n_frames * channels * width
    ratio = 2.0 ** (semi / 12.0)
    tempo = 1.0 / ratio
    # Cascade atempo filters if ever outside [0.5, 2.0]
    atempo_parts: list[str] = []
    rem = tempo
    while rem < 0.5:
        atempo_parts.append("atempo=0.5")
        rem /= 0.5
    while rem > 2.0:
        atempo_parts.append("atempo=2.0")
        rem /= 2.0
    atempo_parts.append(f"atempo={rem:.8f}")
    af = (
        f"asetrate={rate * ratio:.6f},"
        f"aresample={rate},"
        f"{','.join(atempo_parts)},"
        "alimiter=limit=0.88:attack=5:release=50:level=false:latency=true"
    )
    shifted_pcm = _run_ffmpeg_sync(
        [
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "wav",
            "-i",
            "pipe:0",
            "-af",
            af,
            "-ac",
            str(channels),
            "-ar",
            str(rate),
            "-f",
            "s16le",
            "pipe:1",
        ],
        input_bytes=wav_bytes,
        ffmpeg=ffmpeg,
    )
    # Lock exact byte length so lyrics timing has 0.0 ms drift across any key shift
    if len(shifted_pcm) > expected_bytes:
        shifted_pcm = shifted_pcm[:expected_bytes]
    elif len(shifted_pcm) < expected_bytes:
        shifted_pcm = shifted_pcm + b"\x00" * (expected_bytes - len(shifted_pcm))
    return _wav_bytes_from_pcm16(shifted_pcm, rate, channels)


def separate_stems_ffmpeg(
    source_path: str | Path,
    *,
    ffmpeg: str | None = None,
) -> tuple[bytes, bytes, float]:
    """Produce a distortion-free karaoke backing (48 kHz stereo) and vocal analysis WAV.

    Avoids destructive multi-band IIR mid/side phase combing on mastered stereo
    tracks: computes a single constant linear gain to target -16.5 LUFS (with
    headroom for Capyslop's singing bus and zero dynamic loudnorm pumping) plus
    a gentle -3.0 dB vocal-presence EQ pocket. For full neural vocal removal,
    configure ``KARAOKE_WORKER_CMD`` (Demucs ``htdemucs``).
    """
    src = str(source_path)
    lufs, peak_dbfs = _measure_lufs_and_peak(src, ffmpeg=ffmpeg)
    # Constant linear gain targeting -16.5 LUFS while preserving >= 1.5 dB headroom
    target_gain_db = -16.5 - lufs
    max_safe_gain_db = -1.5 - peak_dbfs
    gain_db = max(-24.0, min(12.0, min(target_gain_db, max_safe_gain_db)))
    inst_filter = (
        f"aresample={BACKING_RATE},"
        f"volume={gain_db:.2f}dB,"
        "equalizer=f=2000:t=q:w=1.2:g=-3.0,"
        "alimiter=limit=0.85:attack=5:release=50:level=false:latency=true"
    )
    inst_raw = _run_ffmpeg_sync(
        [
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            src,
            "-af",
            inst_filter,
            "-ac",
            "2",
            "-ar",
            str(BACKING_RATE),
            "-f",
            "s16le",
            "pipe:1",
        ],
        ffmpeg=ffmpeg,
    )
    vocal_raw = _run_ffmpeg_sync(
        [
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            src,
            "-af",
            (
                f"aresample={VOCAL_ANALYSIS_RATE},"
                "pan=mono|c0=0.5*c0+0.5*c1,"
                "highpass=f=140:poles=2,"
                "lowpass=f=3800:poles=2"
            ),
            "-ac",
            "1",
            "-ar",
            str(VOCAL_ANALYSIS_RATE),
            "-f",
            "s16le",
            "pipe:1",
        ],
        ffmpeg=ffmpeg,
    )
    inst_wav = _wav_bytes_from_pcm16(inst_raw, BACKING_RATE, 2)
    vocal_wav = _wav_bytes_from_pcm16(vocal_raw, VOCAL_ANALYSIS_RATE, 1)
    duration_sec = len(inst_raw) / float(BACKING_RATE * 2 * PCM_BYTES)
    return vocal_wav, inst_wav, duration_sec


async def separate_stems_ffmpeg_async(
    source_path: str | Path,
    *,
    ffmpeg: str | None = None,
) -> tuple[bytes, bytes, float]:
    return await asyncio.to_thread(separate_stems_ffmpeg, source_path, ffmpeg=ffmpeg)


def separate_stems_from_wav_bytes(
    wav_bytes: bytes, *, ffmpeg: str | None = None
) -> tuple[bytes, bytes, float]:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(wav_bytes)
        tmp_path = Path(tmp.name)
    try:
        return separate_stems_ffmpeg(tmp_path, ffmpeg=ffmpeg)
    finally:
        tmp_path.unlink(missing_ok=True)


def _decode_mono_floats(wav_bytes: bytes) -> tuple[list[float], int]:
    rate, raw = pcm(wav_bytes)
    if not raw:
        return [], rate
    samples = array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    scale = 1.0 / 32768.0
    return [v * scale for v in samples], rate


def _smooth_reference_f0(f0s: Sequence[float]) -> list[float]:
    """Median-filter voiced F0 frames and bridge 1-2 frame micro-dropouts."""
    n = len(f0s)
    if n < 3:
        return list(f0s)
    bridged = list(f0s)
    for i in range(1, n - 1):
        if bridged[i] <= 0.0 and bridged[i - 1] > 0.0 and bridged[i + 1] > 0.0:
            ratio = bridged[i + 1] / bridged[i - 1]
            if 0.75 <= ratio <= 1.33:
                bridged[i] = 0.5 * (bridged[i - 1] + bridged[i + 1])
    out = list(bridged)
    for i in range(n):
        if bridged[i] <= 0.0:
            continue
        lo = max(0, i - 2)
        hi = min(n, i + 3)
        window = sorted(v for v in bridged[lo:hi] if v > 0.0)
        if len(window) >= 2:
            out[i] = window[len(window) // 2]
        elif len(window) == 1:
            out[i] = 0.0
    return out


def _biquad_highpass(
    samples: Sequence[float], rate: int, cutoff_hz: float
) -> list[float]:
    """2nd-order Butterworth high-pass IIR filter to isolate vocal formant band."""
    n = len(samples)
    if n == 0 or cutoff_hz <= 0.0 or cutoff_hz >= rate * 0.45:
        return list(samples)
    native = fast.biquad_highpass(samples, rate, cutoff_hz)
    if native is not None:
        return native
    k = math.tan(math.pi * cutoff_hz / rate)
    norm = 1.0 / (1.0 + math.sqrt(2.0) * k + k * k)
    b0 = norm
    b1 = -2.0 * norm
    b2 = norm
    a1 = 2.0 * (k * k - 1.0) * norm
    a2 = (1.0 - math.sqrt(2.0) * k + k * k) * norm
    z1 = 0.0
    z2 = 0.0
    out = [0.0] * n
    for i, x in enumerate(samples):
        y = b0 * x + z1
        z1 = b1 * x - a1 * y + z2
        z2 = b2 * x - a2 * y
        out[i] = y
    return out


def extract_vocal_features(vocal_wav: bytes) -> VocalFeatures:
    """Extract frame-level formant RMS, onset flux, vocal activity, and Viterbi F0."""
    rate, raw_pcm = pcm(vocal_wav)
    if not raw_pcm or rate <= 0:
        return VocalFeatures(
            rate=rate or VOCAL_ANALYSIS_RATE,
            duration_sec=0.0,
            hop_sec=0.012,
            rms=(),
            onset=(),
            activity=(),
            f0=F0Contour(hop_sec=0.012, hz=(), rate=rate or VOCAL_ANALYSIS_RATE),
        )
    n_samples = len(raw_pcm) // PCM_BYTES
    duration_sec = n_samples / float(rate)

    fused_full = fast.extract_vocal_features_pcm16_full(raw_pcm, rate)
    if fused_full is not None:
        rms_vals, onset_vals, activity, gated_f0s, hop_samples = fused_full
        hop_sec = hop_samples / float(rate)
        return VocalFeatures(
            rate=rate,
            duration_sec=duration_sec,
            hop_sec=hop_sec,
            rms=tuple(rms_vals),
            onset=tuple(onset_vals),
            activity=tuple(activity),
            f0=F0Contour(hop_sec=hop_sec, hz=tuple(gated_f0s), rate=rate),
        )

    fused = fast.extract_vocal_features_pcm16(raw_pcm, rate)
    if fused is not None:
        rms_vals, raw_f0s, hop_samples = fused
        smooth_f0s = _smooth_reference_f0(raw_f0s)
        hop_sec = hop_samples / float(rate)
        n_frames = len(rms_vals)
        if len(smooth_f0s) < n_frames:
            smooth_f0s.extend([0.0] * (n_frames - len(smooth_f0s)))
    else:
        samples, rate = _decode_mono_floats(vocal_wav)
        cleaned = autotune._dc_block(samples, rate)
        # Vocal formant band (>= 260 Hz) rejects center-panned bass/kick from VAD
        formant_band = _biquad_highpass(
            _biquad_highpass(cleaned, rate, 260.0), rate, 260.0
        )
        raw_f0s, hop_samples = autotune.estimate_f0_track(cleaned, rate)
        smooth_f0s = _smooth_reference_f0(raw_f0s)
        hop_sec = hop_samples / float(rate)
        win = max(64, round(rate * 0.025))

        n_frames = max(
            len(smooth_f0s), max(1, (len(cleaned) - win) // max(1, hop_samples) + 1)
        )
        if len(smooth_f0s) < n_frames:
            smooth_f0s.extend([0.0] * (n_frames - len(smooth_f0s)))

        native_rms = fast.frame_rms(formant_band, hop_samples, win, n_frames)
        if native_rms is not None:
            rms_vals = native_rms
        else:
            rms_vals = []
            for i in range(n_frames):
                s0 = i * hop_samples
                s1 = min(len(formant_band), s0 + win)
                if s1 <= s0:
                    rms_vals.append(0.0)
                    continue
                seg = formant_band[s0:s1]
                rms_vals.append(math.sqrt(sum(v * v for v in seg) / len(seg)))

    # Adaptive noise floor & peak normalization on vocal formant energy
    sorted_rms = sorted(rms_vals)
    floor_rms = sorted_rms[int(0.25 * (len(sorted_rms) - 1))] if sorted_rms else 0.0
    p95_rms = sorted_rms[int(0.95 * (len(sorted_rms) - 1))] if sorted_rms else 1.0
    span_rms = max(1e-4, p95_rms - floor_rms)

    onset_vals: list[float] = [0.0] * n_frames
    eps = 1e-5
    for i in range(1, n_frames):
        delta = math.log(rms_vals[i] + eps) - math.log(rms_vals[i - 1] + eps)
        onset_vals[i] = max(0.0, delta)
    max_onset = max(onset_vals) if onset_vals else 1.0
    if max_onset > 1e-6:
        onset_vals = [v / max_onset for v in onset_vals]

    activity: list[float] = []
    gated_f0s: list[float] = []
    for i in range(n_frames):
        e_norm = max(0.0, min(1.0, (rms_vals[i] - floor_rms) / span_rms))
        if rms_vals[i] < max(0.005, floor_rms * 1.45) or e_norm < 0.08:
            activity.append(0.0)
            gated_f0s.append(0.0)
            continue
        voiced = 1.0 if smooth_f0s[i] > 0.0 else 0.0
        act = min(1.0, e_norm * (0.65 + 0.35 * voiced))
        activity.append(act)
        gated_f0s.append(smooth_f0s[i])

    return VocalFeatures(
        rate=rate,
        duration_sec=duration_sec,
        hop_sec=hop_sec,
        rms=tuple(rms_vals),
        onset=tuple(onset_vals),
        activity=tuple(activity),
        f0=F0Contour(hop_sec=hop_sec, hz=tuple(gated_f0s), rate=rate),
    )


def _find_active_islands(
    activity: Sequence[float],
    hop_sec: float,
    *,
    lo_sec: float = 0.0,
    hi_sec: float | None = None,
    threshold: float = 0.25,
    min_gap_sec: float = 0.045,
    min_dur_sec: float = 0.05,
) -> list[tuple[float, float]]:
    n = len(activity)
    if n == 0 or hop_sec <= 0.0:
        return []
    i0 = max(0, math.floor(lo_sec / hop_sec))
    i1 = n if hi_sec is None else min(n, math.ceil(hi_sec / hop_sec))
    raw: list[tuple[int, int]] = []
    start: int | None = None
    for i in range(i0, i1):
        if activity[i] >= threshold:
            if start is None:
                start = i
        elif start is not None:
            raw.append((start, i))
            start = None
    if start is not None:
        raw.append((start, i1))

    if not raw:
        return []
    min_gap_frames = max(1, round(min_gap_sec / hop_sec))
    merged: list[list[int]] = [[raw[0][0], raw[0][1]]]
    for s, e in raw[1:]:
        if s - merged[-1][1] <= min_gap_frames:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    min_dur_frames = max(1, round(min_dur_sec / hop_sec))
    return [(s * hop_sec, e * hop_sec) for s, e in merged if (e - s) >= min_dur_frames]


def _score_alignment(
    lines: Sequence[LyricLine],
    features: VocalFeatures,
    offset_sec: float,
    stretch: float,
) -> tuple[float, float]:
    """Return ``(correlation_score, mean_line_activity)`` across in-range lines."""
    act = features.activity
    onset = features.onset
    n = len(act)
    hop = features.hop_sec
    if n == 0 or hop <= 0.0 or not lines:
        return -1e9, 0.0

    mean_act = sum(act) / n
    score = 0.0
    act_sum = 0.0
    active_bins = 0
    in_range_lines = 0
    for ln in lines:
        s_sec = ln.start_sec * stretch + offset_sec
        e_sec = ln.end_sec * stretch + offset_sec
        i0 = round(s_sec / hop)
        i1 = round(e_sec / hop)
        if i1 <= 0 or i0 >= n:
            continue
        clamped_0 = max(0, i0)
        clamped_1 = min(n, i1)
        if clamped_1 <= clamped_0:
            continue
        in_range_lines += 1
        for i in range(clamped_0, clamped_1):
            score += act[i] - mean_act
            act_sum += act[i]
            active_bins += 1
        if 0 <= i0 < n:
            lo = max(0, i0 - 2)
            hi = min(n, i0 + 3)
            onset_peak = max(onset[lo:hi]) if hi > lo else 0.0
            prev_quiet = (
                sum(act[max(0, i0 - 4) : i0]) / max(1, i0 - max(0, i0 - 4))
                if i0 > 0
                else 0.0
            )
            score += 3.5 * onset_peak + 1.8 * max(0.0, act[i0] - prev_quiet)
    if in_range_lines == 0 or active_bins == 0:
        return -1e9, 0.0
    return score / math.sqrt(active_bins), act_sum / active_bins


def _align_words_in_span(
    words: Sequence[str],
    line_start: float,
    line_end: float,
    features: VocalFeatures,
) -> tuple[WordTiming, ...]:
    """Snap word boundaries inside a line to actual acoustic vocal bursts/valleys."""
    if not words:
        return ()
    if len(words) == 1:
        return (
            WordTiming(
                text=words[0],
                start_sec=line_start,
                end_sec=max(line_start + 0.05, line_end),
                confidence=0.95,
            ),
        )

    hop = features.hop_sec
    act = features.activity
    n_words = len(words)

    # First try exact acoustic island detection inside [line_start, line_end]
    islands = _find_active_islands(
        act,
        hop,
        lo_sec=line_start,
        hi_sec=line_end,
        threshold=0.22,
        min_gap_sec=0.036,
        min_dur_sec=0.04,
    )
    if len(islands) == n_words:
        return tuple(
            WordTiming(
                text=w,
                start_sec=s,
                end_sec=max(s + 0.04, e),
                confidence=0.95,
            )
            for w, (s, e) in zip(words, islands, strict=True)
        )

    # Syllable-weighted cutpoints snapped to acoustic energy valleys
    span = max(0.08, line_end - line_start)
    weights = [_line_syllable_weight(w) for w in words]
    total_w = sum(weights) or float(n_words)

    i_start = max(0, round(line_start / hop))
    i_end = min(len(act), round(line_end / hop))
    cuts_sec: list[float] = [line_start]
    cum = 0.0
    for idx in range(n_words - 1):
        cum += weights[idx]
        ideal_sec = line_start + span * (cum / total_w)
        # Search +/- 35% of an average word slot for the deepest acoustic valley
        radius_sec = min(0.22, 0.35 * span / n_words)
        lo_i = max(i_start + 1, round((ideal_sec - radius_sec) / hop))
        hi_i = min(i_end - 1, round((ideal_sec + radius_sec) / hop))
        chosen_sec = ideal_sec
        if hi_i > lo_i:
            # Prefer deep activity dip just before an onset rise
            best_i = min(
                range(lo_i, hi_i + 1),
                key=lambda k: (
                    act[k]
                    - 0.35
                    * (features.onset[k + 1] if k + 1 < len(features.onset) else 0.0)
                    + 0.12 * abs(k * hop - ideal_sec) / max(radius_sec, 0.02)
                ),
            )
            if act[best_i] < 0.72:
                chosen_sec = best_i * hop
        chosen_sec = max(
            cuts_sec[-1] + 0.04, min(line_end - 0.04 * (n_words - 1 - idx), chosen_sec)
        )
        cuts_sec.append(chosen_sec)
    cuts_sec.append(line_end)

    # Trim leading/trailing silence inside each word's slice when islands exist
    result: list[WordTiming] = []
    for idx, w in enumerate(words):
        ws = cuts_sec[idx]
        we = cuts_sec[idx + 1]
        sub_islands = _find_active_islands(
            act,
            hop,
            lo_sec=ws,
            hi_sec=we,
            threshold=0.22,
            min_gap_sec=0.024,
            min_dur_sec=0.03,
        )
        if sub_islands:
            ws = sub_islands[0][0]
            we = sub_islands[-1][1]
        result.append(
            WordTiming(
                text=w,
                start_sec=ws,
                end_sec=max(ws + 0.04, we),
                confidence=0.85 if sub_islands else 0.6,
            )
        )
    return tuple(result)


def _refine_line_bounds(
    rough_start: float,
    rough_end: float,
    min_bound: float,
    max_bound: float,
    features: VocalFeatures,
) -> tuple[float, float]:
    """Snap rough line start/end onto the nearest acoustic vocal onset and offset."""
    hop = features.hop_sec
    act = features.activity
    n = len(act)
    if n == 0 or hop <= 0.0:
        return rough_start, rough_end

    # Look inside [rough_start - 0.30, rough_end + 0.30] bounded by neighbors
    lo_sec = max(min_bound, rough_start - 0.30)
    hi_sec = min(max_bound, rough_end + 0.30)
    islands = _find_active_islands(
        act,
        hop,
        lo_sec=lo_sec,
        hi_sec=hi_sec,
        threshold=0.24,
        min_gap_sec=0.14,
        min_dur_sec=0.05,
    )
    if not islands:
        return max(min_bound, rough_start), min(
            max_bound, max(rough_start + 0.1, rough_end)
        )

    # Pick islands that overlap the core [rough_start - 0.12, rough_end + 0.12]
    core_lo = rough_start - 0.15
    core_hi = rough_end + 0.15
    overlapping = [isl for isl in islands if isl[1] >= core_lo and isl[0] <= core_hi]
    picked = overlapping or [min(islands, key=lambda isl: abs(isl[0] - rough_start))]
    refined_start = max(min_bound, picked[0][0])
    refined_end = min(max_bound, max(refined_start + 0.08, picked[-1][1]))
    return refined_start, refined_end


def align_lyrics_to_vocal_stem(
    parsed: ParsedLyrics,
    features: VocalFeatures,
    *,
    max_offset_sec: float = 20.0,
) -> tuple[tuple[LyricLine, ...], float, float]:
    """Forced-align parsed lyrics directly onto the extracted vocal stem features.

    Returns ``(aligned_lines, offset_sec, stretch)``.
    For LRC priors, searches global offset and fine tempo stretch against vocal
    activity/onsets (automatically recovering arbitrary intros such as +5.0 s).
    For plain text, aligns lines directly onto detected vocal phrase islands.
    """
    if not parsed.lines or features.duration_sec <= 0.0 or not features.activity:
        return parsed.lines, 0.0, 1.0

    dur = features.duration_sec
    if not parsed.has_timestamps:
        # Plain unaligned lyrics: match directly to detected vocal phrase islands
        phrases = _find_active_islands(
            features.activity,
            features.hop_sec,
            lo_sec=0.0,
            hi_sec=dur,
            threshold=0.25,
            min_gap_sec=0.35,
            min_dur_sec=0.15,
        )
        n_lines = len(parsed.lines)
        aligned_plain: list[LyricLine] = []
        if len(phrases) == n_lines:
            spans = phrases
        elif phrases:
            # Map total active phrase span proportionally by line syllable weight
            line_weights = [
                float(
                    max(1, sum(autotune.estimate_syllables(w) for w in ln.text.split()))
                )
                for ln in parsed.lines
            ]
            total_w = sum(line_weights) or float(n_lines)
            first_s = phrases[0][0]
            last_e = phrases[-1][1]
            total_span = max(0.2, last_e - first_s)
            spans = []
            cur = first_s
            for idx, w in enumerate(line_weights):
                nxt = last_e if idx == n_lines - 1 else cur + total_span * (w / total_w)
                spans.append((cur, max(cur + 0.1, nxt)))
                cur = nxt
        else:
            spans = [(ln.start_sec, ln.end_sec) for ln in parsed.lines]

        for idx, (ln, (s, e)) in enumerate(zip(parsed.lines, spans, strict=True)):
            min_b = aligned_plain[-1].end_sec if aligned_plain else 0.0
            max_b = spans[idx + 1][0] if idx + 1 < len(spans) else dur
            rs, re_ = _refine_line_bounds(s, e, min_b, max_b, features)
            words_t = _align_words_in_span(
                _alignment_word_tokens(ln.text), rs, re_, features
            )
            aligned_plain.append(
                LyricLine(text=ln.text, start_sec=rs, end_sec=re_, words=words_t)
            )
        return tuple(aligned_plain), 0.0, 1.0

    # LRC prior: zero-offset baseline + coarse/fine 2D grid (O(N+G*L) C11 fast path)
    search_bound = min(max_offset_sec, max(6.0, dur * 0.6))
    step_coarse = 0.04
    native_align = fast.karaoke_align_grid(
        features.activity,
        features.onset,
        features.hop_sec,
        [ln.start_sec for ln in parsed.lines],
        [ln.end_sec for ln in parsed.lines],
        search_bound,
        step_coarse,
    )
    if native_align is not None:
        (
            best_offset,
            best_stretch,
            best_score,
            best_act,
            zero_score,
            zero_act,
        ) = native_align
    else:
        zero_score, zero_act = _score_alignment(parsed.lines, features, 0.0, 1.0)
        best_offset, best_stretch = 0.0, 1.0
        best_score, best_act = zero_score, zero_act

        n_steps = round((2.0 * search_bound) / step_coarse)
        for k in range(n_steps + 1):
            off = -search_bound + k * step_coarse
            sc, mean_a = _score_alignment(parsed.lines, features, off, 1.0)
            if sc > best_score:
                best_score, best_offset, best_act = sc, off, mean_a

        base_off = best_offset
        for stretch_idx in range(-8, 9):
            stretch = 1.0 + stretch_idx * 0.005
            for delta_idx in range(-8, 9):
                off = base_off + delta_idx * features.hop_sec
                sc, mean_a = _score_alignment(parsed.lines, features, off, stretch)
                sc -= 0.08 * abs(stretch - 1.0)
                if sc > best_score:
                    best_score, best_offset, best_stretch, best_act = (
                        sc,
                        off,
                        stretch,
                        mean_a,
                    )

    # Keep synced LRC anchored at 0 unless a shifted offset shows decisive evidence
    # of real misalignment (e.g., a quiet/silent video intro where offset=0 misses).
    if abs(best_offset) > 0.35:
        decisive_gain = (best_score > zero_score + 1.8) and (
            best_act > max(0.25, zero_act * 1.45)
        )
        if not decisive_gain:
            best_offset = 0.0
            best_stretch = 1.0

    # Refine each in-range line & word against the vocal stem waveform
    aligned: list[LyricLine] = []
    in_range = [
        ln
        for ln in parsed.lines
        if (ln.start_sec * best_stretch + best_offset) < (dur - 0.15)
    ]
    n_lines = len(in_range)
    dense_mix = zero_act > 0.35 and abs(best_offset) <= 0.35
    for idx, ln in enumerate(in_range):
        rough_s = max(0.0, ln.start_sec * best_stretch + best_offset)
        rough_e = min(dur, ln.end_sec * best_stretch + best_offset)
        if rough_e <= rough_s + 0.05:
            rough_e = min(dur, rough_s + 0.25)
        min_b = aligned[-1].end_sec if aligned else 0.0
        if idx + 1 < n_lines:
            next_rough_s = max(
                rough_e,
                in_range[idx + 1].start_sec * best_stretch + best_offset,
            )
            max_b = min(dur, next_rough_s)
        else:
            max_b = dur
        if dense_mix:
            # On dense mastered tracks without Demucs, keep synced LRC bounds faithful
            rs = max(min_b, rough_s)
            re_ = min(max_b, max(rs + 0.10, rough_e))
            has_enhanced_words = bool(ln.words) and all(
                w.confidence >= 0.80 for w in ln.words
            )
            if has_enhanced_words:
                words_t = tuple(
                    WordTiming(
                        text=w.text,
                        start_sec=max(
                            rs, min(re_, w.start_sec * best_stretch + best_offset)
                        ),
                        end_sec=max(
                            max(rs, min(re_, w.start_sec * best_stretch + best_offset))
                            + 0.03,
                            min(re_, w.end_sec * best_stretch + best_offset),
                        ),
                        confidence=w.confidence,
                    )
                    for w in ln.words
                )
            else:
                words_t = _distribute_words_linearly(ln.text, rs, re_, confidence=0.8)
        else:
            rs, re_ = _refine_line_bounds(rough_s, rough_e, min_b, max_b, features)
            words_t = _align_words_in_span(
                _alignment_word_tokens(ln.text), rs, re_, features
            )
        aligned.append(
            LyricLine(text=ln.text, start_sec=rs, end_sec=re_, words=words_t)
        )

    return tuple(aligned), best_offset, best_stretch


def analyze_track_dsp(
    source_path: str | Path,
    lyrics_raw: str,
    *,
    ffmpeg: str | None = None,
) -> KaraokeTrackAnalysis:
    """Full pure-Python + FFmpeg acoustic karaoke analysis pipeline."""
    vocal_wav, inst_wav, duration_sec = separate_stems_ffmpeg(
        source_path, ffmpeg=ffmpeg
    )
    features = extract_vocal_features(vocal_wav)
    parsed = parse_lyrics_input(lyrics_raw, default_duration_sec=duration_sec)
    aligned_lines, offset_sec, stretch = align_lyrics_to_vocal_stem(parsed, features)
    return KaraokeTrackAnalysis(
        duration_sec=duration_sec,
        vocal_stem_wav=vocal_wav,
        instrumental_wav=inst_wav,
        lines=aligned_lines,
        f0=features.f0,
        alignment_offset_sec=offset_sec,
        alignment_stretch=stretch,
        backend="dsp",
    )


async def analyze_track_dsp_async(
    source_path: str | Path,
    lyrics_raw: str,
    *,
    ffmpeg: str | None = None,
) -> KaraokeTrackAnalysis:
    return await asyncio.to_thread(
        analyze_track_dsp, source_path, lyrics_raw, ffmpeg=ffmpeg
    )
