from __future__ import annotations

import io
import math
import re
import sys
import wave
from array import array
from collections.abc import Sequence
from dataclasses import dataclass

from friendbot import fast
from friendbot.kokoro_audio import PCM_BYTES, pcm

MIN_F0 = 75.0
MAX_F0 = 480.0
YIN_THRESHOLD = 0.18
YIN_VOICED_LIMIT = 0.30
ENERGY_GATE = 0.012
DOWNSAMPLE_TARGET = 6000
FRAME_MS = 25
HOP_MS = 12
CROSSFADE_MS = 6
MIN_RATIO = 0.45
MAX_RATIO = 2.25
NOTE_TOKEN = re.compile(r"^([A-Ga-g][#b]?[2-6]):(.+)$")
_VOWEL_GROUP = re.compile(r"[aeiouy]+", re.IGNORECASE)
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


@dataclass(frozen=True, slots=True)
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


def estimate_syllables(word: str) -> int:
    """Estimate spoken syllable weight of a word for note-to-lyric alignment."""
    cleaned = re.sub(r"[^a-zA-Z]", "", word).lower()
    if not cleaned:
        return 1
    groups = _VOWEL_GROUP.findall(cleaned)
    count = len(groups)
    if cleaned.endswith("e") and count > 1 and not cleaned.endswith("le"):
        count -= 1
    return max(1, count)


def estimate_note_weights(lyrics: str, note_count: int) -> tuple[float, ...]:
    """Compute syllable-weighted relative durations for explicit note sequences."""
    words = lyrics.split()
    if note_count <= 0:
        return ()
    if len(words) == note_count:
        return tuple(float(estimate_syllables(w)) for w in words)
    return (1.0,) * note_count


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
    raw_bytes = fast.f32_to_pcm16_bytes(samples)
    if raw_bytes is None:
        pcm16 = array(
            "h",
            (max(-32768, min(32767, round(v * 32767.0))) for v in samples),
        )
        if sys.byteorder != "little":
            pcm16.byteswap()
        raw_bytes = pcm16.tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(PCM_BYTES)
        audio.setframerate(rate)
        audio.writeframes(raw_bytes)
    return buf.getvalue()


def _biquad_lowpass(
    samples: Sequence[float], rate: int, cutoff_hz: float
) -> list[float]:
    """2nd-order Butterworth low-pass IIR filter for anti-aliasing / GCI isolation."""
    n = len(samples)
    if n == 0 or cutoff_hz >= rate * 0.48:
        return list(samples)
    native = fast.biquad_lowpass(samples, rate, cutoff_hz)
    if native is not None:
        return native
    k = math.tan(math.pi * cutoff_hz / rate)
    norm = 1.0 / (1.0 + math.sqrt(2.0) * k + k * k)
    b0 = k * k * norm
    b1 = 2.0 * b0
    b2 = b0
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


def _zero_phase_lowpass(
    samples: Sequence[float], rate: int, cutoff_hz: float
) -> list[float]:
    """Forward-backward Butterworth low-pass (zero phase distortion for GCI marks)."""
    fwd = _biquad_lowpass(samples, rate, cutoff_hz)
    fwd.reverse()
    bwd = _biquad_lowpass(fwd, rate, cutoff_hz)
    bwd.reverse()
    return bwd


def _dc_block(samples: list[float], rate: int) -> list[float]:
    """Gentle 35 Hz DC-blocking high-pass filter."""
    if not samples:
        return samples
    native = fast.dc_block(samples, rate)
    if native is not None:
        return native
    r = math.exp(-2.0 * math.pi * 35.0 / rate)
    out = [0.0] * len(samples)
    x_prev = 0.0
    y_prev = 0.0
    for i, x in enumerate(samples):
        y = x - x_prev + r * y_prev
        x_prev = x
        y_prev = y
        out[i] = y
    return out


def _yin_frame_candidates(
    ds: Sequence[float],
    start: int,
    win: int,
    min_lag: int,
    max_lag: int,
    ds_rate: float,
    *,
    ds_f32: array[float] | None = None,
) -> list[tuple[float, float]]:
    """Return top ``(f0_hz, cmndf_cost)`` pitch candidates for one frame."""
    fast_yin = (
        fast.yin_diff_cmndf(ds_f32, start, win, max_lag) if ds_f32 is not None else None
    )
    if fast_yin is not None:
        rms, cmndf_arr = fast_yin
        if rms < ENERGY_GATE:
            return [(0.0, 0.0)]
        cmndf: Sequence[float] = cmndf_arr
    else:
        frame = ds[start : start + win]
        rms = math.sqrt(sum(v * v for v in frame) / win)
        if rms < ENERGY_GATE:
            return [(0.0, 0.0)]

        diff = [0.0] * (max_lag + 1)
        for lag in range(1, max_lag + 1):
            shifted = ds[start + lag : start + lag + win]
            diff[lag] = sum(
                (a - b) * (a - b) for a, b in zip(frame, shifted, strict=True)
            )
        cmndf_list = [1.0] * (max_lag + 1)
        running = 0.0
        for lag in range(1, max_lag + 1):
            running += diff[lag]
            cmndf_list[lag] = diff[lag] * lag / running if running > 1e-12 else 1.0
        cmndf = cmndf_list

    # Collect all local minima within [min_lag, max_lag - 1]
    minima: list[tuple[float, int]] = []
    for lag in range(min_lag, max_lag):
        val = cmndf[lag]
        if val <= cmndf[lag - 1] and val <= cmndf[lag + 1] and val < YIN_VOICED_LIMIT:
            minima.append((val, lag))

    if not minima:
        cand = min(range(min_lag, max_lag), key=lambda k: cmndf[k])
        if cmndf[cand] < YIN_VOICED_LIMIT:
            minima.append((cmndf[cand], cand))

    minima.sort(key=lambda item: item[0])
    # Keep up to 4 best valleys (true F0 + octave alternatives for Viterbi)
    candidates: list[tuple[float, float]] = []
    for val, lag in minima[:4]:
        left = cmndf[lag - 1]
        mid = cmndf[lag]
        right = cmndf[lag + 1]
        denom = left - 2.0 * mid + right
        shift = 0.5 * (left - right) / denom if abs(denom) > 1e-12 else 0.0
        refined = lag + max(-0.5, min(0.5, shift))
        if refined > 0.0:
            # Slight bias toward shorter-lag true fundamental over subharmonics
            subharmonic_bias = 0.015 * (lag / max_lag)
            candidates.append((ds_rate / refined, val + subharmonic_bias))

    # Always include unvoiced hypothesis with cost = YIN_VOICED_LIMIT
    candidates.append((0.0, YIN_VOICED_LIMIT))
    return candidates


def _viterbi_decode_f0(
    frame_cands: Sequence[Sequence[tuple[float, float]]],
) -> list[float]:
    """Viterbi DP pitch tracker enforcing smooth F0 without octave flips."""
    n_frames = len(frame_cands)
    if n_frames == 0:
        return []

    dp_costs: list[list[float]] = []
    backptrs: list[list[int]] = []

    first = frame_cands[0]
    dp_costs.append([cost for _, cost in first])
    backptrs.append([-1] * len(first))

    # Transition weights (in CMNDF-equivalent cost units)
    voicing_switch_cost = 0.14
    semitone_step_cost = 0.055  # strongly penalizes 12-semitone octave jumps (~0.66)

    for t in range(1, n_frames):
        prev_cands = frame_cands[t - 1]
        prev_dp = dp_costs[t - 1]
        curr_cands = frame_cands[t]
        curr_dp: list[float] = []
        curr_bp: list[int] = []
        for f_curr, emit_cost in curr_cands:
            best_total = float("inf")
            best_idx = 0
            for j, (f_prev, _) in enumerate(prev_cands):
                if f_prev == 0.0 and f_curr == 0.0:
                    trans = 0.0
                elif f_prev == 0.0 or f_curr == 0.0:
                    trans = voicing_switch_cost
                else:
                    delta_st = abs(12.0 * math.log2(f_curr / f_prev))
                    # Quadratic penalty on large leaps to crush octave flips
                    trans = semitone_step_cost * delta_st + 0.008 * delta_st * delta_st
                total = prev_dp[j] + trans + emit_cost
                if total < best_total:
                    best_total = total
                    best_idx = j
            curr_dp.append(best_total)
            curr_bp.append(best_idx)
        dp_costs.append(curr_dp)
        backptrs.append(curr_bp)

    # Backtrack optimal pitch sequence
    last_dp = dp_costs[-1]
    state = min(range(len(last_dp)), key=lambda idx: last_dp[idx])
    path = [0.0] * n_frames
    for t in range(n_frames - 1, -1, -1):
        path[t] = frame_cands[t][state][0]
        state = backptrs[t][state]
    return path


def estimate_f0_track(samples: Sequence[float], rate: int) -> tuple[list[float], int]:
    """Estimate smooth F0 via anti-aliased decimation, multi-candidate YIN & Viterbi."""
    native = fast.estimate_f0_track(samples, rate)
    if native is not None:
        return native
    stride = max(1, rate // DOWNSAMPLE_TARGET)
    if stride > 1:
        # Anti-alias low-pass before decimation (cutoff well below Nyquist of ds_rate)
        cutoff = min(1400.0, (rate / stride) * 0.42)
        filtered = _biquad_lowpass(samples, rate, cutoff)
        ds = filtered[::stride]
    else:
        ds = list(samples)
    ds_rate = rate / stride
    win = max(32, round(ds_rate * FRAME_MS / 1000.0))
    hop = max(8, round(ds_rate * HOP_MS / 1000.0))
    min_lag = max(2, int(ds_rate / MAX_F0))
    max_lag = max(min_lag + 2, int(ds_rate / MIN_F0))

    frame_cands: list[list[tuple[float, float]]] = []
    limit = len(ds) - win - max_lag - 1
    ds_f32 = array("f", ds) if fast.is_available() and limit > 0 else None
    for start in range(0, max(0, limit), hop):
        frame_cands.append(
            _yin_frame_candidates(
                ds, start, win, min_lag, max_lag, ds_rate, ds_f32=ds_f32
            )
        )

    f0s = _viterbi_decode_f0(frame_cands)

    # Remove isolated 1-frame voiced spikes & apply gentle 3-frame median smoothing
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
    raw_root = median_midi - mean_offset
    octave_c = round(raw_root / 12.0) * 12.0
    return max(48.0, min(72.0, octave_c))


def _nearest_scale_midi(midi: float, scale: Sequence[int]) -> float:
    base_oct = math.floor(midi / 12.0) * 12
    candidates = [base_oct + shift + deg for shift in (-12, 0, 12) for deg in scale]
    return float(min(candidates, key=lambda note: abs(note - midi)))


def _assign_weighted_slots(
    voiced_indices: Sequence[int],
    notes: Sequence[float],
    weights: Sequence[float] | None,
) -> dict[int, float]:
    """Map voiced frames to notes with syllable weights and inter-word gap snapping."""
    total_voiced = len(voiced_indices)
    n_notes = len(notes)
    if total_voiced == 0 or n_notes == 0:
        return {}
    if weights is None or len(weights) != n_notes or sum(weights) <= 0.0:
        w = [1.0] * n_notes
    else:
        w = [max(0.25, float(x)) for x in weights]
    total_w = sum(w)

    # Detect natural unvoiced gaps between voiced runs (word/syllable boundaries)
    gap_ranks = [
        rank
        for rank in range(1, total_voiced)
        if voiced_indices[rank] - voiced_indices[rank - 1] > 1
    ]

    # Compute ideal cumulative cutpoints in voiced-frame rank coordinates
    cuts = [0]
    cum = 0.0
    for k in range(n_notes - 1):
        cum += w[k]
        ideal = round(total_voiced * cum / total_w)
        # Snap cutpoint to nearest natural word/syllable gap within +/- 12% of a slot
        snap_radius = max(1, round(total_voiced / max(n_notes, 1) * 0.25))
        best = ideal
        best_dist = snap_radius + 1
        for gr in gap_ranks:
            d = abs(gr - ideal)
            if d < best_dist and gr > cuts[-1]:
                best = gr
                best_dist = d
        cuts.append(max(cuts[-1] + 1, min(total_voiced - (n_notes - 1 - k), best)))
    cuts.append(total_voiced)

    mapping: dict[int, float] = {}
    for k in range(n_notes):
        lo, hi = cuts[k], cuts[k + 1]
        note = notes[k]
        for rank in range(lo, hi):
            mapping[voiced_indices[rank]] = note
    return mapping


def build_target_contour(
    f0s: Sequence[float],
    hop_samples: int,
    rate: int,
    style: SingStyle,
    explicit_midi: Sequence[int] | None = None,
    *,
    note_weights: Sequence[float] | None = None,
) -> list[float]:
    voiced_indices = [i for i, f in enumerate(f0s) if f > 0.0]
    if not voiced_indices:
        return [0.0] * len(f0s)
    voiced_f0s = [f0s[i] for i in voiced_indices]
    targets = [0.0] * len(f0s)
    if explicit_midi:
        notes = [float(m) for m in explicit_midi]
        assigned = _assign_weighted_slots(voiced_indices, notes, note_weights)
        for idx, note in assigned.items():
            targets[idx] = note
    elif style.quantize_scale:
        for idx in voiced_indices:
            targets[idx] = _nearest_scale_midi(hz_to_midi(f0s[idx]), style.notes)
    else:
        base_c = _choose_base_midi(voiced_f0s, style.notes)
        melody = [base_c + offset for offset in style.notes]
        total_voiced = len(voiced_indices)
        voiced_secs = total_voiced * hop_samples / rate
        note_count = max(1, round(voiced_secs * 2.8))
        seq = [melody[slot % len(melody)] for slot in range(note_count)]
        assigned = _assign_weighted_slots(voiced_indices, seq, None)
        for idx, note in assigned.items():
            targets[idx] = note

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
        src = f0s[i]
        # Clamp extreme shift ratio smoothly without per-frame octave-flipping mid-note
        lo_hz = src * MIN_RATIO
        hi_hz = src * MAX_RATIO
        if hz > hi_hz:
            hz = hi_hz
        elif hz < lo_hz:
            hz = lo_hz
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
    """Polarity-consistent, zero-phase low-pass GCI pitch-mark placement."""
    if seg_end - seg_start < 16:
        return []
    native_marks = fast.place_pitch_marks_arrays(
        samples, f0s, hop, rate, seg_start, seg_end
    )
    if native_marks is not None:
        m_pos, m_per = native_marks
        return list(zip(m_pos, m_per, strict=True))
    seg = samples[seg_start:seg_end]
    # Isolate fundamental glottal pulse without phase shift
    lp = _zero_phase_lowpass(seg, rate, 900.0)
    # Pick consistent polarity across the entire voiced segment (eliminates phase flips)
    pos_peak = max(lp)
    neg_peak = -min(lp)
    sign = 1.0 if pos_peak >= neg_peak else -1.0

    marks: list[tuple[int, int]] = []
    seg_len = len(seg)
    cursor = 0.0
    while cursor < seg_len:
        idx = int(cursor)
        f0 = _interp_track(f0s, seg_start + idx, hop)
        if f0 <= 0.0:
            break
        period = max(20, round(rate / f0))
        search = max(4, period // 5)
        lo = max(0, idx - search)
        hi = min(seg_len - 1, idx + search)
        best_rel = max(range(lo, hi + 1), key=lambda k: sign * lp[k])
        if marks and best_rel <= marks[-1][0] - seg_start:
            best_rel = min(seg_len - 1, (marks[-1][0] - seg_start) + period)
        marks.append((seg_start + best_rel, period))
        cursor = best_rel + period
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
    native = fast.td_psola_segment(
        samples, marks, targets, hop, rate, seg_start, seg_end
    )
    if native is not None:
        return native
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


def _add_diffuse_reverb(samples: list[float], rate: int, wet: float) -> list[float]:
    """Warm Schroeder reverb: 4 parallel damped combs + 2 allpass diffusers."""
    if wet <= 0.0 or not samples:
        return samples
    native = fast.schroeder_reverb(samples, rate, wet)
    if native is not None:
        return native
    n = len(samples)
    # Prime-spaced comb delays (~29, 37, 43, 53 ms) for smooth modal density
    comb_delays = (
        max(16, round(rate * 0.0297)),
        max(16, round(rate * 0.0371)),
        max(16, round(rate * 0.0433)),
        max(16, round(rate * 0.0531)),
    )
    comb_gains = (0.58, 0.54, 0.50, 0.46)
    damp = 0.25
    acc = [0.0] * n
    for d, g in zip(comb_delays, comb_gains, strict=True):
        buf = [0.0] * d
        lp_state = 0.0
        pos = 0
        for i, x in enumerate(samples):
            y = buf[pos]
            lp_state = (1.0 - damp) * y + damp * lp_state
            buf[pos] = x + lp_state * g
            acc[i] += y * 0.25
            pos += 1
            if pos == d:
                pos = 0

    # Two short series allpass diffusers (~5.1 ms, ~1.7 ms) for lush vocal tail
    for ap_sec, ap_g in ((0.0051, 0.55), (0.0017, 0.45)):
        d = max(8, round(rate * ap_sec))
        buf = [0.0] * d
        pos = 0
        for i in range(n):
            x = acc[i]
            delayed = buf[pos]
            buf[pos] = x + delayed * ap_g
            acc[i] = delayed - ap_g * x
            pos += 1
            if pos == d:
                pos = 0

    dry = 1.0 - 0.35 * wet
    return [samples[i] * dry + acc[i] * wet for i in range(n)]


def autotune_wav(
    wav: bytes,
    style: SingStyle,
    explicit_midi: Sequence[int] | None = None,
    *,
    note_weights: Sequence[float] | None = None,
) -> bytes:
    rate, raw = pcm(wav)
    if not raw:
        return wav
    native_samples = fast.pcm16_to_f32_dc_block(raw, rate)
    if native_samples is not None:
        f0s, hop = estimate_f0_track(native_samples, rate)
        targets = build_target_contour(
            f0s, hop, rate, style, explicit_midi, note_weights=note_weights
        )
        segments = _voiced_segments(f0s, hop, len(native_samples))
        if not segments:
            return wav
        result_arr = array("f", native_samples)
        fade = max(1, round(rate * CROSSFADE_MS / 1000.0))
        for seg_start, seg_end in segments:
            marks_arr = fast.place_pitch_marks_arrays(
                native_samples, f0s, hop, rate, seg_start, seg_end
            )
            if marks_arr is None or len(marks_arr[0]) < 2:
                continue
            shifted_arr = fast.td_psola_segment_arr(
                native_samples,
                marks_arr[0],
                marks_arr[1],
                targets,
                hop,
                rate,
                seg_start,
                seg_end,
            )
            if shifted_arr is not None:
                fast.crossfade_segment_inplace(
                    result_arr, native_samples, shifted_arr, seg_start, fade
                )
        if style.reverb > 0.0:
            rev = fast.schroeder_reverb_arr(result_arr, rate, style.reverb)
            if rev is not None:
                result_arr = rev
        return _floats_to_wav(result_arr, rate)

    samples = _dc_block(_pcm16_to_floats(raw), rate)
    f0s, hop = estimate_f0_track(samples, rate)
    targets = build_target_contour(
        f0s, hop, rate, style, explicit_midi, note_weights=note_weights
    )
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
                mix = 0.5 * (1.0 - math.cos(math.pi * i / cf))
            elif i >= seg_len - cf:
                mix = 0.5 * (1.0 - math.cos(math.pi * (seg_len - 1 - i) / cf))
            else:
                mix = 1.0
            orig = samples[seg_start + i]
            result[seg_start + i] = orig * (1.0 - mix) + shifted[i] * mix
    result = _add_diffuse_reverb(result, rate, style.reverb)
    return _floats_to_wav(result, rate)


def pitch_shift_wav_psola(wav: bytes, semitones: float) -> bytes:
    """Formant-preserving TD-PSOLA constant pitch shift (exact original duration)."""
    if not semitones:
        return wav
    rate, raw = pcm(wav)
    if not raw:
        return wav
    native_samples = fast.pcm16_to_f32_dc_block(raw, rate)
    if native_samples is not None:
        f0s, hop = estimate_f0_track(native_samples, rate)
        factor = 2.0 ** (semitones / 12.0)
        targets = [f * factor if f > 0.0 else 0.0 for f in f0s]
        segments = _voiced_segments(f0s, hop, len(native_samples))
        if not segments:
            return wav
        result_arr = array("f", native_samples)
        fade = max(1, round(rate * CROSSFADE_MS / 1000.0))
        for seg_start, seg_end in segments:
            marks_arr = fast.place_pitch_marks_arrays(
                native_samples, f0s, hop, rate, seg_start, seg_end
            )
            if marks_arr is None or len(marks_arr[0]) < 2:
                continue
            shifted_arr = fast.td_psola_segment_arr(
                native_samples,
                marks_arr[0],
                marks_arr[1],
                targets,
                hop,
                rate,
                seg_start,
                seg_end,
            )
            if shifted_arr is not None:
                fast.crossfade_segment_inplace(
                    result_arr, native_samples, shifted_arr, seg_start, fade
                )
        return _floats_to_wav(result_arr, rate)

    samples = _dc_block(_pcm16_to_floats(raw), rate)
    f0s, hop = estimate_f0_track(samples, rate)
    factor = 2.0 ** (semitones / 12.0)
    targets = [f * factor if f > 0.0 else 0.0 for f in f0s]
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
                mix = 0.5 * (1.0 - math.cos(math.pi * i / cf))
            elif i >= seg_len - cf:
                mix = 0.5 * (1.0 - math.cos(math.pi * (seg_len - 1 - i) / cf))
            else:
                mix = 1.0
            orig = samples[seg_start + i]
            result[seg_start + i] = orig * (1.0 - mix) + shifted[i] * mix
    return _floats_to_wav(result, rate)


def transpose_contour_to_voice(
    ref_f0s: Sequence[float],
    voice_median_hz: float,
) -> tuple[list[float], int]:
    """Shift a reference F0 contour by integer octaves to fit the singer's tessitura.

    Returns ``(transposed_hz, octave_semitone_shift)``.
    """
    voiced = sorted(v for v in ref_f0s if v > 0.0)
    if not voiced or voice_median_hz <= 0.0:
        return list(ref_f0s), 0
    ref_med_midi = hz_to_midi(voiced[len(voiced) // 2])
    voice_midi = hz_to_midi(voice_median_hz)
    best_shift = 0
    best_dist = float("inf")
    for octaves in (-2, -1, 0, 1, 2):
        semi = octaves * 12
        shifted_med = ref_med_midi + semi
        med_hz = midi_to_hz(shifted_med)
        if not (MIN_F0 <= med_hz <= MAX_F0):
            continue
        dist = abs(shifted_med - voice_midi)
        if dist < best_dist:
            best_dist = dist
            best_shift = semi
    factor = 2.0 ** (best_shift / 12.0)
    out = [max(MIN_F0, min(MAX_F0, f * factor)) if f > 0.0 else 0.0 for f in ref_f0s]
    return out, best_shift


def segment_spoken_words(
    samples: Sequence[float],
    rate: int,
    words: Sequence[str],
    *,
    f0s: Sequence[float] | None = None,
    hop: int | None = None,
) -> list[tuple[int, int]]:
    """Segment a spoken utterance into per-word ``(start, end)`` sample spans."""
    n = len(samples)
    if not words or n == 0 or rate <= 0:
        return []
    if f0s is None or hop is None:
        f0s, hop = estimate_f0_track(samples, rate)
    hop = max(1, hop)
    win = max(64, round(rate * 0.024))
    n_frames = max(1, (n - 1) // hop + 1)

    rms = fast.frame_rms(samples, hop, win, n_frames)
    if rms is None:
        rms = []
        for i in range(n_frames):
            s0 = i * hop
            s1 = min(n, s0 + win)
            seg = samples[s0:s1]
            rms.append(math.sqrt(sum(v * v for v in seg) / max(1, len(seg))))

    peak_rms = max(rms) if rms else 0.0
    if peak_rms < 1e-4:
        step = n / len(words)
        return [(round(i * step), round((i + 1) * step)) for i in range(len(words))]

    gate = max(ENERGY_GATE * 0.6, peak_rms * 0.08)
    active = [r >= gate or (i < len(f0s) and f0s[i] > 0.0) for i, r in enumerate(rms)]

    # Collect active islands separated by >= 36 ms silence
    min_gap_frames = max(1, round(0.036 * rate / hop))
    raw_islands: list[tuple[int, int]] = []
    st: int | None = None
    for i, flag in enumerate(active):
        if flag and st is None:
            st = i
        elif not flag and st is not None:
            raw_islands.append((st, i))
            st = None
    if st is not None:
        raw_islands.append((st, n_frames))

    if not raw_islands:
        step = n / len(words)
        return [(round(i * step), round((i + 1) * step)) for i in range(len(words))]

    merged: list[list[int]] = [[raw_islands[0][0], raw_islands[0][1]]]
    for s, e in raw_islands[1:]:
        if s - merged[-1][1] <= min_gap_frames:
            merged[-1][1] = e
        else:
            merged.append([s, e])

    if len(merged) == len(words):
        return [
            (max(0, s * hop), min(n, max((s + 1) * hop, e * hop))) for s, e in merged
        ]

    # Syllable-weighted cuts across [first_active, last_active] snapped to RMS valleys
    first_f = merged[0][0]
    last_f = merged[-1][1]
    span_f = max(len(words), last_f - first_f)
    weights = [float(estimate_syllables(w)) for w in words]
    total_w = sum(weights) or float(len(words))

    cuts: list[int] = [first_f]
    cum = 0.0
    for idx in range(len(words) - 1):
        cum += weights[idx]
        ideal = first_f + round(span_f * (cum / total_w))
        radius = max(1, round(0.32 * span_f / len(words)))
        lo = max(cuts[-1] + 1, ideal - radius)
        hi = min(last_f - (len(words) - 1 - idx), ideal + radius)
        if hi >= lo:
            best = min(
                range(lo, hi + 1),
                key=lambda k: (
                    rms[k] / peak_rms + 0.12 * abs(k - ideal) / max(1, radius)
                ),
            )
        else:
            best = max(cuts[-1] + 1, min(last_f - (len(words) - 1 - idx), ideal))
        cuts.append(best)
    cuts.append(last_f)

    spans: list[tuple[int, int]] = []
    for idx in range(len(words)):
        f0_i = cuts[idx]
        f1_i = cuts[idx + 1]
        # Trim silence inside each word slice
        while f0_i < f1_i - 1 and not active[f0_i]:
            f0_i += 1
        while f1_i > f0_i + 1 and not active[f1_i - 1]:
            f1_i -= 1
        s_samp = max(0, f0_i * hop)
        e_samp = min(n, max(s_samp + hop, f1_i * hop))
        spans.append((s_samp, e_samp))
    return spans


def _wsola_stretch_segment(
    samples: Sequence[float],
    seg_start: int,
    seg_end: int,
    target_len: int,
    rate: int,
) -> list[float]:
    """Simple Hann overlap-add time-scale modification for unvoiced/fallback slices."""
    src_len = seg_end - seg_start
    if target_len <= 0:
        return []
    if src_len <= 0:
        return [0.0] * target_len
    if src_len == target_len:
        return list(samples[seg_start:seg_end])

    win = max(64, min(round(rate * 0.024), src_len, target_len))
    hop_out = max(16, win // 2)
    hann = [0.5 * (1.0 - math.cos(2.0 * math.pi * k / win)) for k in range(win)]
    out = [0.0] * target_len
    norm = [0.0] * target_len
    pos_out = 0
    while pos_out < target_len:
        frac = pos_out / max(1.0, float(target_len - 1))
        pos_src = seg_start + round(frac * max(0, src_len - win))
        for k in range(win):
            dst_i = pos_out + k
            src_i = pos_src + k
            if dst_i < target_len and seg_start <= src_i < seg_end:
                w = hann[k]
                out[dst_i] += samples[src_i] * w
                norm[dst_i] += w
        pos_out += hop_out
    for i in range(target_len):
        if norm[i] > 1e-4:
            out[i] /= norm[i]
    return out


def _td_psola_warp_segment(
    samples: Sequence[float],
    f0s: Sequence[float],
    hop: int,
    rate: int,
    src_start: int,
    src_end: int,
    out_len: int,
    target_hz_at_out: Sequence[float],
    fallback_hz: float,
) -> list[float]:
    """Simultaneous time-scale warping and F0-contour tracking via GCI TD-PSOLA."""
    if out_len <= 0:
        return []
    marks = _place_pitch_marks(samples, f0s, hop, rate, src_start, src_end)
    if len(marks) < 2:
        return _wsola_stretch_segment(samples, src_start, src_end, out_len, rate)

    native = fast.td_psola_warp_segment(
        samples,
        marks,
        out_len,
        target_hz_at_out,
        fallback_hz,
        rate,
        min_f0=MIN_F0,
        max_f0=MAX_F0,
        min_ratio=MIN_RATIO,
        max_ratio=MAX_RATIO,
    )
    if native is not None:
        return native

    out = [0.0] * out_len
    norm = [0.0] * out_len
    hann_cache: dict[int, list[float]] = {}
    n = len(samples)
    first_mark = float(marks[0][0])
    last_mark = float(marks[-1][0])
    mark_span = max(1.0, last_mark - first_mark)

    syn_pos = 0.0
    while syn_pos < out_len:
        out_idx = min(out_len - 1, max(0, int(syn_pos)))
        target_hz = target_hz_at_out[out_idx]
        if target_hz <= 0.0:
            target_hz = fallback_hz
        target_hz = max(MIN_F0, min(MAX_F0, target_hz))

        u = syn_pos / max(1.0, float(out_len - 1))
        mapped_src = first_mark + u * mark_span
        # Binary-like nearest search over monotonic marks
        lo = 0
        hi = len(marks) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if marks[mid][0] < mapped_src:
                lo = mid + 1
            else:
                hi = mid
        mark_idx = lo
        if mark_idx > 0 and abs(marks[mark_idx - 1][0] - mapped_src) < abs(
            marks[mark_idx][0] - mapped_src
        ):
            mark_idx -= 1

        mark_pos, src_period = marks[mark_idx]
        src_hz = rate / max(1.0, float(src_period))
        # Keep pitch shift ratio smooth and artifact-free
        clamped_hz = max(src_hz * MIN_RATIO, min(src_hz * MAX_RATIO, target_hz))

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
            dst_i = syn_center - src_period + k
            if 0 <= src_i < n and 0 <= dst_i < out_len:
                w = hann[k]
                out[dst_i] += samples[src_i] * w
                norm[dst_i] += w
        syn_pos += rate / clamped_hz

    for i in range(out_len):
        if norm[i] > 1e-3:
            out[i] /= norm[i]
    return out


def _apply_edge_fades(buf: list[float], fade_samples: int) -> None:
    n = len(buf)
    if n == 0 or fade_samples <= 0:
        return
    f = min(fade_samples, n // 3)
    if f <= 0:
        return
    for i in range(f):
        gain = 0.5 * (1.0 - math.cos(math.pi * i / f))
        buf[i] *= gain
        buf[n - 1 - i] *= gain


def warp_and_pitch_wav(
    wav: bytes,
    words: Sequence[str],
    target_word_spans_sec: Sequence[tuple[float, float]],
    target_f0_hz: Sequence[float],
    target_f0_hop_sec: float,
    total_duration_sec: float,
    *,
    reverb: float = 0.12,
    glide_ms: float = 18.0,
) -> bytes:
    """Render a spoken WAV time-warped to exact word spans and tracked to target F0.

    Each word's voiced nucleus is resynthesized with time-warped GCI TD-PSOLA
    directly onto the transposed reference melody contour, while unvoiced onset
    and coda consonants preserve natural duration to keep lyrics crisp.
    """
    rate, raw = pcm(wav)
    total_samples = max(1, round(total_duration_sec * rate))
    if not raw or not words or len(words) != len(target_word_spans_sec):
        return _floats_to_wav([0.0] * total_samples, rate)

    native_samples = fast.pcm16_to_f32_dc_block(raw, rate)
    if native_samples is not None:
        f0s, hop = estimate_f0_track(native_samples, rate)
        voiced_src = sorted(v for v in f0s if v > 0.0)
        voice_med_hz = voiced_src[len(voiced_src) // 2] if voiced_src else 185.0
        transposed_ref, _ = transpose_contour_to_voice(target_f0_hz, voice_med_hz)
        smooth_ref = list(transposed_ref)
        if glide_ms > 0.5 and target_f0_hop_sec > 0.0 and smooth_ref:
            alpha = 1.0 - math.exp(-(target_f0_hop_sec * 1000.0) / glide_ms)
            prev = 0.0
            for i, hz in enumerate(smooth_ref):
                if hz <= 0.0:
                    prev = 0.0
                    continue
                prev = hz if prev <= 0.0 else prev + alpha * (hz - prev)
                smooth_ref[i] = prev
        src_spans = segment_spoken_words(native_samples, rate, words, f0s=f0s, hop=hop)
        out_arr = array("f", [0.0]) * total_samples
        fade_samples = max(16, round(rate * CROSSFADE_MS / 1000.0))
        f0s_arr = array("f", f0s)
        ref_arr = array("f", smooth_ref)
        for (src_s, src_e), (tgt_s_sec, tgt_e_sec) in zip(
            src_spans, target_word_spans_sec, strict=True
        ):
            tgt_s = max(0, min(total_samples - 1, round(tgt_s_sec * rate)))
            tgt_e = max(tgt_s + 1, min(total_samples, round(tgt_e_sec * rate)))
            tgt_len = tgt_e - tgt_s
            if tgt_len <= 0 or src_e <= src_s:
                continue
            fast.warp_word_into_mix(
                native_samples,
                f0s_arr,
                hop,
                rate,
                ref_arr,
                target_f0_hop_sec,
                voice_med_hz,
                src_s,
                src_e,
                tgt_s,
                tgt_len,
                fade_samples,
                min_f0=MIN_F0,
                max_f0=MAX_F0,
                min_ratio=MIN_RATIO,
                max_ratio=MAX_RATIO,
                out_mix=out_arr,
            )
        if reverb > 0.0:
            rev = fast.schroeder_reverb_arr(out_arr, rate, reverb)
            if rev is not None:
                out_arr = rev
        return _floats_to_wav(out_arr, rate)

    samples = _dc_block(_pcm16_to_floats(raw), rate)
    f0s, hop = estimate_f0_track(samples, rate)
    voiced_src = sorted(v for v in f0s if v > 0.0)
    voice_med_hz = voiced_src[len(voiced_src) // 2] if voiced_src else 185.0

    # Transpose reference F0 contour by integer octaves to fit this voice naturally
    transposed_ref, _ = transpose_contour_to_voice(target_f0_hz, voice_med_hz)

    # Smooth target F0 contour inside voiced runs to eliminate jitter
    smooth_ref = list(transposed_ref)
    if glide_ms > 0.5 and target_f0_hop_sec > 0.0 and smooth_ref:
        alpha = 1.0 - math.exp(-(target_f0_hop_sec * 1000.0) / glide_ms)
        prev = 0.0
        for i, hz in enumerate(smooth_ref):
            if hz <= 0.0:
                prev = 0.0
                continue
            prev = hz if prev <= 0.0 else prev + alpha * (hz - prev)
            smooth_ref[i] = prev

    def _ref_hz_at(t_sec: float) -> float:
        if not smooth_ref or target_f0_hop_sec <= 0.0:
            return 0.0
        pos = t_sec / target_f0_hop_sec
        if pos < 0.0 or pos >= len(smooth_ref):
            return 0.0
        lo = int(pos)
        hi = min(len(smooth_ref) - 1, lo + 1)
        a = smooth_ref[lo]
        b = smooth_ref[hi]
        if a <= 0.0:
            return b
        if b <= 0.0:
            return a
        return a + (pos - lo) * (b - a)

    src_spans = segment_spoken_words(samples, rate, words, f0s=f0s, hop=hop)
    out = [0.0] * total_samples
    fade_samples = max(16, round(rate * CROSSFADE_MS / 1000.0))

    for (src_s, src_e), (tgt_s_sec, tgt_e_sec) in zip(
        src_spans, target_word_spans_sec, strict=True
    ):
        tgt_s = max(0, min(total_samples - 1, round(tgt_s_sec * rate)))
        tgt_e = max(tgt_s + 1, min(total_samples, round(tgt_e_sec * rate)))
        tgt_len = tgt_e - tgt_s
        if tgt_len <= 0 or src_e <= src_s:
            continue

        # Find voiced bounds inside this source word
        f_lo = max(0, src_s // hop)
        f_hi = min(len(f0s), (src_e + hop - 1) // hop)
        voiced_frames = [i for i in range(f_lo, f_hi) if f0s[i] > 0.0]

        # Build per-sample target F0 array across [tgt_s, tgt_e]
        tgt_f0_line = [_ref_hz_at((tgt_s + k) / rate) for k in range(tgt_len)]
        voiced_tgt = sorted(v for v in tgt_f0_line if v > 0.0)
        fallback_hz = voiced_tgt[len(voiced_tgt) // 2] if voiced_tgt else voice_med_hz

        if not voiced_frames:
            word_out = _wsola_stretch_segment(samples, src_s, src_e, tgt_len, rate)
        else:
            v_src_s = max(src_s, voiced_frames[0] * hop)
            v_src_e = min(src_e, (voiced_frames[-1] + 1) * hop)
            # Keep natural onset/coda consonant durations (vowel keeps >= 45%)
            lead_src = max(0, v_src_s - src_s)
            coda_src = max(0, src_e - v_src_e)
            lead_out = min(lead_src, round(tgt_len * 0.28))
            coda_out = min(coda_src, round(tgt_len * 0.25))
            vowel_out_len = max(1, tgt_len - lead_out - coda_out)

            vowel_target_hz = tgt_f0_line[lead_out : lead_out + vowel_out_len]
            vowel_audio = _td_psola_warp_segment(
                samples,
                f0s,
                hop,
                rate,
                v_src_s,
                v_src_e,
                vowel_out_len,
                vowel_target_hz,
                fallback_hz,
            )

            word_out = [0.0] * tgt_len
            if lead_out > 0:
                lead_slice = samples[src_s : src_s + lead_out]
                for i, val in enumerate(lead_slice):
                    word_out[i] = val
            for i, val in enumerate(vowel_audio):
                dst_i = lead_out + i
                if dst_i < tgt_len:
                    # Smooth crossfade at onset join
                    if lead_out > 0 and i < fade_samples:
                        mix = 0.5 * (1.0 - math.cos(math.pi * i / fade_samples))
                        word_out[dst_i] = word_out[dst_i] * (1.0 - mix) + val * mix
                    else:
                        word_out[dst_i] = val
            if coda_out > 0:
                coda_start_src = max(v_src_e, src_e - coda_out)
                coda_slice = samples[coda_start_src : coda_start_src + coda_out]
                coda_dst_base = lead_out + vowel_out_len
                for i, val in enumerate(coda_slice):
                    dst_i = coda_dst_base + i
                    if dst_i < tgt_len:
                        if i < fade_samples:
                            mix = 0.5 * (1.0 - math.cos(math.pi * i / fade_samples))
                            word_out[dst_i] = word_out[dst_i] * (1.0 - mix) + val * mix
                        else:
                            word_out[dst_i] = val

        _apply_edge_fades(word_out, fade_samples)
        for i, val in enumerate(word_out):
            out[tgt_s + i] += val

    if reverb > 0.0:
        out = _add_diffuse_reverb(out, rate, reverb)
    return _floats_to_wav(out, rate)
