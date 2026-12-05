import io
import math
import re
import sys
import wave
from array import array
from collections.abc import Sequence
from dataclasses import dataclass

from friendbot.kokoro_audio import PCM_BYTES, pcm

MIN_F0 = 75.0
MAX_F0 = 480.0
YIN_THRESHOLD = 0.18
YIN_VOICED_LIMIT = 0.28
ENERGY_GATE = 0.012
DOWNSAMPLE_TARGET = 6000
FRAME_MS = 25
HOP_MS = 12
CROSSFADE_MS = 5
MIN_RATIO = 0.55
MAX_RATIO = 1.90
NOTE_TOKEN = re.compile(r"^([A-Ga-g][#b]?[2-6]):(.+)$")
SEMITONES_FROM_C: dict[str, int] = {
    "c": 0,
    "c#": 1,
    "db": 1,
    "d": 2,
    "d#": 3,
    "eb": 3,
    "e": 4,
    "f": 5,
    "f#": 6,
    "gb": 6,
    "g": 7,
    "g#": 8,
    "ab": 8,
    "a": 9,
    "a#": 10,
    "bb": 10,
    "b": 11,
}


@dataclass(frozen=True)
class SingStyle:
    key: str
    label: str
    notes: tuple[int, ...]
    quantize_scale: bool
    vibrato_hz: float
    vibrato_semitones: float
    glide_ms: float
    reverb: float


DEFAULT_STYLE = "pop"
SING_STYLES: tuple[SingStyle, ...] = (
    SingStyle(
        "pop",
        "Pop · upbeat major melody",
        (0, 4, 7, 9, 7, 4, 5, 2, 0),
        quantize_scale=False,
        vibrato_hz=5.5,
        vibrato_semitones=0.22,
        glide_ms=22.0,
        reverb=0.14,
    ),
    SingStyle(
        "tpain",
        "T-Pain · hard minor pentatonic autotune",
        (0, 3, 5, 7, 10),
        quantize_scale=True,
        vibrato_hz=0.0,
        vibrato_semitones=0.0,
        glide_ms=0.0,
        reverb=0.12,
    ),
    SingStyle(
        "sad",
        "Sad · minor ballad with vibrato",
        (9, 12, 16, 17, 16, 14, 12, 11, 9),
        quantize_scale=False,
        vibrato_hz=5.0,
        vibrato_semitones=0.35,
        glide_ms=42.0,
        reverb=0.18,
    ),
    SingStyle(
        "opera",
        "Opera · dramatic leaps & rich vibrato",
        (0, 7, 9, 12, 11, 7, 4, 0),
        quantize_scale=False,
        vibrato_hz=6.0,
        vibrato_semitones=0.55,
        glide_ms=30.0,
        reverb=0.22,
    ),
    SingStyle(
        "birthday",
        "Birthday · Happy Birthday melody",
        (7, 7, 9, 7, 12, 11, 7, 7, 9, 7, 14, 12),
        quantize_scale=False,
        vibrato_hz=5.2,
        vibrato_semitones=0.20,
        glide_ms=18.0,
        reverb=0.14,
    ),
    SingStyle(
        "robot",
        "Robot · dead-flat monotone lock",
        (0,),
        quantize_scale=False,
        vibrato_hz=0.0,
        vibrato_semitones=0.0,
        glide_ms=0.0,
        reverb=0.08,
    ),
)
STYLES_BY_KEY: dict[str, SingStyle] = {style.key: style for style in SING_STYLES}


def note_to_midi(token: str) -> int | None:
    match = re.fullmatch(r"([A-Ga-g][#b]?)([2-6])", token.strip())
    if match is None:
        return None
    semi = SEMITONES_FROM_C.get(match.group(1).lower())
    if semi is None:
        return None
    octave = int(match.group(2))
    return (octave + 1) * 12 + semi


def midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def hz_to_midi(hz: float) -> float:
    return 69.0 + 12.0 * math.log2(hz / 440.0)


def parse_sing_input(raw: str) -> tuple[SingStyle, str, tuple[int, ...] | None]:
    tokens = raw.strip().split()
    if not tokens:
        return STYLES_BY_KEY[DEFAULT_STYLE], "", None
    style = STYLES_BY_KEY[DEFAULT_STYLE]
    first = tokens[0].casefold()
    if first in STYLES_BY_KEY and len(tokens) > 1:
        style = STYLES_BY_KEY[first]
        tokens = tokens[1:]
    explicit: list[int] = []
    words: list[str] = []
    for token in tokens:
        match = NOTE_TOKEN.match(token)
        if match is not None:
            midi = note_to_midi(match.group(1))
            if midi is not None:
                explicit.append(midi)
                words.append(match.group(2))
                continue
        words.append(token)
    notes = tuple(explicit) if explicit else None
    return style, " ".join(words), notes


def _pcm16_to_floats(raw: bytes) -> list[float]:
    samples = array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    scale = 1.0 / 32768.0
    return [v * scale for v in samples]


def _floats_to_wav(samples: Sequence[float], rate: int) -> bytes:
    pcm16 = array(
        "h",
        (max(-32768, min(32767, round(v * 32767.0))) for v in samples),
    )
    if sys.byteorder != "little":
        pcm16.byteswap()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(PCM_BYTES)
        audio.setframerate(rate)
        audio.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _yin_frame_f0(
    ds: Sequence[float],
    start: int,
    win: int,
    min_lag: int,
    max_lag: int,
    ds_rate: float,
) -> float:
    frame = ds[start : start + win]
    rms = math.sqrt(sum(v * v for v in frame) / win)
    if rms < ENERGY_GATE:
        return 0.0
    diff = [0.0] * (max_lag + 1)
    for lag in range(1, max_lag + 1):
        shifted = ds[start + lag : start + lag + win]
        diff[lag] = sum((a - b) * (a - b) for a, b in zip(frame, shifted, strict=True))
    cmndf = [1.0] * (max_lag + 1)
    running = 0.0
    for lag in range(1, max_lag + 1):
        running += diff[lag]
        cmndf[lag] = diff[lag] * lag / running if running > 1e-12 else 1.0
    best_lag = 0
    for lag in range(min_lag, max_lag):
        if cmndf[lag] < YIN_THRESHOLD:
            while lag + 1 < max_lag and cmndf[lag + 1] < cmndf[lag]:
                lag += 1
            best_lag = lag
            break
    if best_lag == 0:
        cand = min(range(min_lag, max_lag), key=lambda k: cmndf[k])
        if cmndf[cand] >= YIN_VOICED_LIMIT:
            return 0.0
        best_lag = cand
    # Parabolic interpolation around best_lag for sub-sample accuracy
    left = cmndf[best_lag - 1]
    mid = cmndf[best_lag]
    right = cmndf[best_lag + 1]
    denom = left - 2.0 * mid + right
    shift = 0.5 * (left - right) / denom if abs(denom) > 1e-12 else 0.0
    refined = best_lag + max(-0.5, min(0.5, shift))
    return ds_rate / refined if refined > 0 else 0.0


def estimate_f0_track(samples: Sequence[float], rate: int) -> tuple[list[float], int]:
    stride = max(1, rate // DOWNSAMPLE_TARGET)
    # Box-average anti-alias before downsampling
    if stride > 1:
        inv = 1.0 / stride
        ds = [
            sum(samples[i : i + stride]) * inv
            for i in range(0, len(samples) - stride + 1, stride)
        ]
    else:
        ds = list(samples)
    ds_rate = rate / stride
    win = max(32, round(ds_rate * FRAME_MS / 1000.0))
    hop = max(8, round(ds_rate * HOP_MS / 1000.0))
    min_lag = max(2, int(ds_rate / MAX_F0))
    max_lag = max(min_lag + 2, int(ds_rate / MIN_F0))
    f0s: list[float] = []
    limit = len(ds) - win - max_lag - 1
    for start in range(0, max(0, limit), hop):
        f0s.append(_yin_frame_f0(ds, start, win, min_lag, max_lag, ds_rate))
    # 3-frame median filter on voiced frames to remove isolated pitch glitches
    cleaned = list(f0s)
    for i in range(1, len(f0s) - 1):
        tri = [v for v in (f0s[i - 1], f0s[i], f0s[i + 1]) if v > 0.0]
        if len(tri) >= 2:
            tri.sort()
            cleaned[i] = tri[len(tri) // 2]
        elif f0s[i] > 0.0 and f0s[i - 1] == 0.0 and f0s[i + 1] == 0.0:
            cleaned[i] = 0.0
    return cleaned, hop * stride


def _choose_base_midi(voiced_f0s: Sequence[float], offsets: Sequence[int]) -> float:
    ordered = sorted(voiced_f0s)
    median_midi = hz_to_midi(ordered[len(ordered) // 2])
    mean_offset = sum(offsets) / len(offsets)
    # Pick C-octave root nearest to the speaker's natural tessitura
    raw_root = median_midi - mean_offset
    octave_c = round(raw_root / 12.0) * 12.0
    return max(48.0, min(72.0, octave_c))


def _nearest_scale_midi(midi: float, scale: Sequence[int]) -> float:
    base_oct = math.floor(midi / 12.0) * 12
    candidates = [base_oct + shift + deg for shift in (-12, 0, 12) for deg in scale]
    return float(min(candidates, key=lambda note: abs(note - midi)))


def build_target_contour(
    f0s: Sequence[float],
    hop_samples: int,
    rate: int,
    style: SingStyle,
    explicit_midi: Sequence[int] | None = None,
) -> list[float]:
    voiced_indices = [i for i, f in enumerate(f0s) if f > 0.0]
    if not voiced_indices:
        return [0.0] * len(f0s)
    voiced_f0s = [f0s[i] for i in voiced_indices]
    targets = [0.0] * len(f0s)
    if explicit_midi:
        notes = [float(m) for m in explicit_midi]
        total_voiced = len(voiced_indices)
        for rank, idx in enumerate(voiced_indices):
            step = min(len(notes) - 1, rank * len(notes) // total_voiced)
            targets[idx] = notes[step]
    elif style.quantize_scale:
        for idx in voiced_indices:
            targets[idx] = _nearest_scale_midi(hz_to_midi(f0s[idx]), style.notes)
    else:
        base_c = _choose_base_midi(voiced_f0s, style.notes)
        melody = [base_c + offset for offset in style.notes]
        total_voiced = len(voiced_indices)
        # Pace melody to ~2.8 notes per second of voiced speech
        voiced_secs = total_voiced * hop_samples / rate
        note_count = max(1, round(voiced_secs * 2.8))
        for rank, idx in enumerate(voiced_indices):
            slot = min(note_count - 1, rank * note_count // total_voiced)
            targets[idx] = melody[slot % len(melody)]
    # Smooth pitch transitions (portamento glide) inside contiguous voiced runs
    hop_ms = hop_samples * 1000.0 / rate
    alpha = 1.0 - math.exp(-hop_ms / style.glide_ms) if style.glide_ms > 0.5 else 1.0
    smoothed = [0.0] * len(f0s)
    prev = 0.0
    for i, target in enumerate(targets):
        if target <= 0.0:
            prev = 0.0
            continue
        prev = target if prev <= 0.0 else prev + alpha * (target - prev)
        t_sec = i * hop_samples / rate
        vib = (
            style.vibrato_semitones * math.sin(2.0 * math.pi * style.vibrato_hz * t_sec)
            if style.vibrato_hz > 0.0 and style.vibrato_semitones > 0.0
            else 0.0
        )
        hz = midi_to_hz(prev + vib)
        # Keep pitch shift ratio within natural formant-safe range
        src = f0s[i]
        ratio = hz / src
        while ratio > MAX_RATIO:
            hz *= 0.5
            ratio *= 0.5
        while ratio < MIN_RATIO:
            hz *= 2.0
            ratio *= 2.0
        smoothed[i] = hz
    return smoothed


def _voiced_segments(
    f0s: Sequence[float], hop: int, total: int
) -> list[tuple[int, int]]:
    segments: list[tuple[int, int]] = []
    start: int | None = None
    for i, f in enumerate(f0s):
        if f > 0.0 and start is None:
            start = i * hop
        elif f <= 0.0 and start is not None:
            end = min(total, i * hop)
            if end - start >= hop * 2:
                segments.append((start, end))
            start = None
    if start is not None:
        end = min(total, len(f0s) * hop)
        if end - start >= hop * 2:
            segments.append((start, end))
    return segments


def _interp_track(track: Sequence[float], sample_idx: int, hop: int) -> float:
    pos = sample_idx / hop
    lo = max(0, min(len(track) - 1, int(pos)))
    hi = min(len(track) - 1, lo + 1)
    if track[lo] <= 0.0:
        return track[hi]
    if track[hi] <= 0.0:
        return track[lo]
    frac = pos - lo
    return track[lo] + frac * (track[hi] - track[lo])


def _place_pitch_marks(
    samples: Sequence[float],
    f0s: Sequence[float],
    hop: int,
    rate: int,
    seg_start: int,
    seg_end: int,
) -> list[tuple[int, int]]:
    marks: list[tuple[int, int]] = []
    cursor = float(seg_start)
    n = len(samples)
    while cursor < seg_end:
        idx = int(cursor)
        f0 = _interp_track(f0s, idx, hop)
        if f0 <= 0.0:
            break
        period = max(20, round(rate / f0))
        search = max(4, period // 4)
        lo = max(seg_start, idx - search)
        hi = min(n - 1, min(seg_end, idx + search))
        peak = max(range(lo, hi + 1), key=lambda k: samples[k])
        if marks and peak <= marks[-1][0]:
            peak = min(seg_end - 1, marks[-1][0] + period)
        marks.append((peak, period))
        cursor = peak + period
    return marks


def _td_psola_segment(
    samples: Sequence[float],
    f0s: Sequence[float],
    targets: Sequence[float],
    hop: int,
    rate: int,
    seg_start: int,
    seg_end: int,
) -> list[float]:
    marks = _place_pitch_marks(samples, f0s, hop, rate, seg_start, seg_end)
    seg_len = seg_end - seg_start
    if len(marks) < 2:
        return list(samples[seg_start:seg_end])
    out = [0.0] * seg_len
    norm = [0.0] * seg_len
    hann_cache: dict[int, list[float]] = {}
    n = len(samples)
    syn_pos = float(marks[0][0])
    mark_idx = 0
    while syn_pos < seg_end:
        target_hz = _interp_track(targets, int(syn_pos), hop)
        if target_hz <= 0.0:
            break
        while mark_idx + 1 < len(marks) and abs(
            marks[mark_idx + 1][0] - syn_pos
        ) <= abs(marks[mark_idx][0] - syn_pos):
            mark_idx += 1
        mark_pos, src_period = marks[mark_idx]
        win_len = 2 * src_period
        hann = hann_cache.get(win_len)
        if hann is None:
            hann = [
                0.5 * (1.0 - math.cos(2.0 * math.pi * k / win_len))
                for k in range(win_len)
            ]
            hann_cache[win_len] = hann
        syn_center = round(syn_pos)
        for k in range(win_len):
            src_i = mark_pos - src_period + k
            dst_i = syn_center - src_period + k - seg_start
            if 0 <= src_i < n and 0 <= dst_i < seg_len:
                w = hann[k]
                out[dst_i] += samples[src_i] * w
                norm[dst_i] += w
        syn_pos += rate / target_hz
    for i in range(seg_len):
        if norm[i] > 1e-3:
            out[i] /= norm[i]
        else:
            out[i] = samples[seg_start + i]
    return out


def _add_light_reverb(samples: list[float], rate: int, wet: float) -> list[float]:
    if wet <= 0.0:
        return samples
    d1 = round(rate * 0.037)
    d2 = round(rate * 0.071)
    g1 = wet
    g2 = wet * 0.55
    out = list(samples)
    for i in range(d1, len(samples)):
        out[i] += samples[i - d1] * g1
    for i in range(d2, len(samples)):
        out[i] += samples[i - d2] * g2
    return out


def autotune_wav(
    wav: bytes,
    style: SingStyle,
    explicit_midi: Sequence[int] | None = None,
) -> bytes:
    rate, raw = pcm(wav)
    if not raw:
        return wav
    samples = _pcm16_to_floats(raw)
    f0s, hop = estimate_f0_track(samples, rate)
    targets = build_target_contour(f0s, hop, rate, style, explicit_midi)
    segments = _voiced_segments(f0s, hop, len(samples))
    if not segments:
        return wav
    result = list(samples)
    fade = max(1, round(rate * CROSSFADE_MS / 1000.0))
    for seg_start, seg_end in segments:
        shifted = _td_psola_segment(
            samples, f0s, targets, hop, rate, seg_start, seg_end
        )
        seg_len = len(shifted)
        cf = min(fade, seg_len // 4)
        for i in range(seg_len):
            if i < cf:
                mix = i / cf
            elif i >= seg_len - cf:
                mix = (seg_len - 1 - i) / cf
            else:
                mix = 1.0
            orig = samples[seg_start + i]
            result[seg_start + i] = orig * (1.0 - mix) + shifted[i] * mix
    result = _add_light_reverb(result, rate, style.reverb)
    return _floats_to_wav(result, rate)
