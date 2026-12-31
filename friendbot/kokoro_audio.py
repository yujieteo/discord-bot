from __future__ import annotations

import io
import math
import sys
import wave
from array import array
from collections import deque
from collections.abc import Sequence

from friendbot import fast
from friendbot.speech import MAX_WAVEFORM

PCM_BYTES = 2
VOICE_RATE = 48000
VOICE_FRAME_BYTES = 3840

# Broadcast loudness targets (ITU-R BS.1770-4 / EBU R128).
# Stereo dual-mono VC playback sums L+R power (+3.0103 dB over mono), so mono
# speech targeted to -21.01 LUFS_mono measures -18.0 LUFS in stereo ebur128.
TARGET_LUFS_STEREO = -18.0
TARGET_LUFS_MONO = -18.0
DUAL_MONO_LUFS_OFFSET = 10.0 * math.log10(2.0)  # 3.0103 dB
ACTIVE_GATE_RMS = 184.0
TARGET_ACTIVE_RMS = 3850.0  # legacy constant retained for compatibility
MIN_GAIN = 0.25
MAX_GAIN = 8.0
LIMITER_KNEE = 22938.0
LIMITER_CEILING = 27852.0  # -1.41 dBFS -> keeps 4x true peak <= -1.0 dBTP
BLOCK_MS = 20

# 63-tap Kaiser-windowed (beta=7.5) half-band FIR coefficients for exact 2x
# upsampling (24 kHz -> 48 kHz). Only odd offsets (+/-1, +/-3, ..., +/-31) are
# non-zero. Passband flat to 10 kHz, stopband rejection > 70 dB at 14 kHz+.
_HB_HALF_ORDER = 16  # 16 symmetric pairs => radius 31 in 2x output domain


def _bessel_i0(x: float) -> float:
    """Modified Bessel function of the first kind, order 0 (for Kaiser window)."""
    half_x = 0.5 * x
    term = 1.0
    total = 1.0
    for k in range(1, 24):
        term *= (half_x / k) ** 2
        total += term
        if term < 1e-12 * total:
            break
    return total


def _build_halfband_taps(
    half_order: int = _HB_HALF_ORDER, beta: float = 7.5
) -> tuple[float, ...]:
    """Build positive odd-offset taps h[1]..h[2*half_order-1] for 2x upsampling."""
    radius = 2 * half_order - 1
    inv_i0 = 1.0 / _bessel_i0(beta)
    raw: list[float] = []
    for k in range(half_order):
        n = 2 * k + 1  # 1, 3, 5, ..., 31
        sinc = math.sin(math.pi * n * 0.5) / (math.pi * n * 0.5)
        r = n / (radius + 1.0)
        w = _bessel_i0(beta * math.sqrt(max(0.0, 1.0 - r * r))) * inv_i0
        raw.append(sinc * w)
    # Normalize odd-branch DC gain to 1.0 (each tap appears symmetrically at +n and -n)
    scale = 0.5 / sum(raw)
    return tuple(c * scale for c in raw)


_HB_TAPS = _build_halfband_taps()
_HB_TAPS_F32: array[float] = array("f", _HB_TAPS)


def _k_weight_biquads(
    rate: int,
) -> tuple[
    tuple[float, float, float, float, float],
    tuple[float, float, float, float, float],
]:
    """Compute ITU-R BS.1770-4 K-weighting stage-1 (shelf) and stage-2 (HPF) biquads.

    Derived from the BS.1770-4 analog prototypes via bilinear transform so the
    frequency response is exact at 24 kHz, 48 kHz, and any standard sample rate.
    """
    fs = float(rate)

    # Stage 1: pre-filter high-shelf (+4 dB above ~1682 Hz)
    db = 3.999843853973347
    f0 = 1681.974450955533
    q = 0.7071752369554196
    k = math.tan(math.pi * f0 / fs)
    vh = 10.0 ** (db / 20.0)
    vb = vh**0.4996667741545416
    a0 = 1.0 + k / q + k * k
    b0_1 = (vh + vb * k / q + k * k) / a0
    b1_1 = 2.0 * (k * k - vh) / a0
    b2_1 = (vh - vb * k / q + k * k) / a0
    a1_1 = 2.0 * (k * k - 1.0) / a0
    a2_1 = (1.0 - k / q + k * k) / a0

    # Stage 2: RLB high-pass filter (~38.14 Hz)
    f0_hp = 38.13547087602444
    q_hp = 0.5003270373238773
    k_hp = math.tan(math.pi * f0_hp / fs)
    a0_hp = 1.0 + k_hp / q_hp + k_hp * k_hp
    b0_2 = 1.0 / a0_hp
    b1_2 = -2.0 / a0_hp
    b2_2 = 1.0 / a0_hp
    a1_2 = 2.0 * (k_hp * k_hp - 1.0) / a0_hp
    a2_2 = (1.0 - k_hp / q_hp + k_hp * k_hp) / a0_hp

    return (b0_1, b1_1, b2_1, a1_1, a2_1), (b0_2, b1_2, b2_2, a1_2, a2_2)


def _apply_k_weighting(samples: Sequence[int] | array[int], rate: int) -> list[float]:
    """Filter int16 mono samples through BS.1770-4 K-weighting into normalized float."""
    (b0_1, b1_1, b2_1, a1_1, a2_1), (b0_2, b1_2, b2_2, a1_2, a2_2) = _k_weight_biquads(
        rate
    )
    inv = 1.0 / 32768.0
    z1_1 = 0.0
    z2_1 = 0.0
    z1_2 = 0.0
    z2_2 = 0.0
    out: list[float] = [0.0] * len(samples)
    for i, s in enumerate(samples):
        x = s * inv
        y1 = b0_1 * x + z1_1
        z1_1 = b1_1 * x - a1_1 * y1 + z2_1
        z2_1 = b2_1 * x - a2_1 * y1

        y2 = b0_2 * y1 + z1_2
        z1_2 = b1_2 * y1 - a1_2 * y2 + z2_2
        z2_2 = b2_2 * y1 - a2_2 * y2
        out[i] = y2
    return out


def measure_lufs_mono(samples: array[int], rate: int) -> float:
    """Measure ITU-R BS.1770-4 gated loudness (LUFS) of mono PCM16 samples."""
    n = len(samples)
    if n == 0:
        return -70.0
    bq1, bq2 = _k_weight_biquads(rate)
    native = fast.measure_lufs_mono(samples, rate, bq1, bq2)
    if native is not None:
        return native
    kw = _apply_k_weighting(samples, rate)
    block = max(1, round(rate * 0.400))
    hop = max(1, round(rate * 0.100))

    if n >= block:
        # Prefix-sum squared energy for O(N) overlapping 400 ms blocks
        prefix = [0.0] * (n + 1)
        acc = 0.0
        for i, v in enumerate(kw):
            acc += v * v
            prefix[i + 1] = acc
        block_energies: list[float] = []
        inv_block = 1.0 / block
        for start in range(0, n - block + 1, hop):
            e = (prefix[start + block] - prefix[start]) * inv_block
            if e > 0.0 and (-0.691 + 10.0 * math.log10(e)) > -70.0:
                block_energies.append(e)
        if not block_energies:
            total_e = acc / n
            return -0.691 + 10.0 * math.log10(total_e) if total_e > 1e-12 else -70.0
        ungated_mean = sum(block_energies) / len(block_energies)
        rel_thresh_lufs = -0.691 + 10.0 * math.log10(ungated_mean) - 10.0
        rel_thresh_e = 10.0 ** ((rel_thresh_lufs + 0.691) / 10.0)
        gated = [e for e in block_energies if e >= rel_thresh_e]
        final_e = sum(gated) / len(gated) if gated else ungated_mean
        return -0.691 + 10.0 * math.log10(final_e) if final_e > 1e-12 else -70.0

    # Short clip (< 400 ms): use 20 ms active-gated K-weighted blocks
    short_block = max(1, rate * BLOCK_MS // 1000)
    short_energies: list[float] = []
    for start in range(0, n, short_block):
        chunk = kw[start : start + short_block]
        if not chunk:
            continue
        e = sum(v * v for v in chunk) / len(chunk)
        if e > 1e-7:  # ~ -70 LUFS
            short_energies.append(e)
    if not short_energies:
        mean_e = sum(v * v for v in kw) / n
        return -0.691 + 10.0 * math.log10(mean_e) if mean_e > 1e-12 else -70.0
    final_e = sum(short_energies) / len(short_energies)
    return -0.691 + 10.0 * math.log10(final_e)


def _true_peak_4x_interp(xm1: float, x0: float, x1: float, x2: float) -> float:
    """Estimate max absolute inter-sample peak between x0 and x1 via cubic Hermite."""
    p = max(abs(x0), abs(x1))
    # Catmull-Rom cubic coefficients on t in (0, 1)
    a = -0.5 * xm1 + 1.5 * x0 - 1.5 * x1 + 0.5 * x2
    b = xm1 - 2.5 * x0 + 2.0 * x1 - 0.5 * x2
    c = -0.5 * xm1 + 0.5 * x1
    d = x0
    for t in (0.25, 0.5, 0.75):
        v = abs(((a * t + b) * t + c) * t + d)
        if v > p:
            p = v
    return p


class LookaheadLimiter:
    """Feed-forward lookahead true-peak limiter (zero waveshaping distortion)."""

    def __init__(
        self,
        rate: int = 24000,
        *,
        ceiling: float = LIMITER_CEILING,
        lookahead_ms: float = 2.5,
        release_ms: float = 45.0,
    ) -> None:
        self.rate = rate
        self.ceiling = ceiling
        self.lookahead = max(1, round(rate * lookahead_ms / 1000.0))
        self._release_coeff = math.exp(-1.0 / max(1.0, rate * release_ms / 1000.0))
        self._attack_coeff = math.exp(-1.0 / max(1.0, self.lookahead * 0.45))
        self._delay: deque[float] = deque([0.0] * self.lookahead, maxlen=self.lookahead)
        self._peak_win: deque[float] = deque([0.0] * self.lookahead)
        self._max_deque: deque[tuple[int, float]] = deque()
        self._index = 0
        self._gain = 1.0
        self._h0 = 0.0
        self._h1 = 0.0
        self._h2 = 0.0

    def _step(self, sample: float) -> float:
        tp = _true_peak_4x_interp(self._h0, self._h1, self._h2, sample)
        self._h0, self._h1, self._h2 = self._h1, self._h2, sample

        idx = self._index
        self._index += 1
        while self._max_deque and self._max_deque[-1][1] <= tp:
            self._max_deque.pop()
        self._max_deque.append((idx, tp))
        cutoff = idx - self.lookahead
        while self._max_deque and self._max_deque[0][0] <= cutoff:
            self._max_deque.popleft()

        win_peak = self._max_deque[0][1]
        desired = self.ceiling / win_peak if win_peak > self.ceiling else 1.0
        if desired < self._gain:
            self._gain = (
                self._attack_coeff * self._gain + (1.0 - self._attack_coeff) * desired
            )
        else:
            self._gain = (
                self._release_coeff * self._gain + (1.0 - self._release_coeff) * desired
            )

        delayed = self._delay[0]
        self._delay.append(sample)
        out = delayed * self._gain
        # Hard safety guard only for extreme transient spikes
        if out > self.ceiling:
            return self.ceiling
        if out < -self.ceiling:
            return -self.ceiling
        return out

    def process_streaming(self, samples: Sequence[float]) -> list[float]:
        return [self._step(x) for x in samples]

    def process_offline(self, samples: Sequence[float]) -> list[float]:
        """Zero-latency offline pass (compensates for lookahead delay exactly)."""
        n = len(samples)
        if n == 0:
            return []
        native = fast.lookahead_limit_f32(
            samples,
            self.rate,
            self.ceiling,
            lookahead_ms=self.lookahead * 1000.0 / self.rate,
            release_ms=-1000.0 / (self.rate * math.log(self._release_coeff)),
        )
        if native is not None:
            return native
        out = [0.0] * n
        la = self.lookahead
        for i in range(n):
            y = self._step(samples[i])
            if i >= la:
                out[i - la] = y
        for j in range(la):
            y = self._step(0.0)
            dst = n - la + j
            if dst >= 0:
                out[dst] = y
        return out


class HalfBandUpsampler2x:
    """Stateful 31-tap Blackman-windowed half-band FIR 2x upsampler (24k -> 48k)."""

    def __init__(self) -> None:
        self._taps = _HB_TAPS
        self._half = len(self._taps)  # 16
        # History holds the last 2*half input samples so each new sample emits 2 outputs
        self._hist: list[float] = [0.0] * (2 * self._half)
        self._hist_f32: array[float] = array("f", [0.0]) * (2 * self._half)

    def process(self, samples: array[int]) -> array[int]:
        if not samples:
            return array("h")
        native = fast.halfband_upsample_2x_stream(samples, _HB_TAPS_F32, self._hist_f32)
        if native is not None:
            return native
        taps = self._taps
        half = self._half
        hist = self._hist
        n = len(samples)
        buf = hist + [float(v) for v in samples]
        out = array("h", (0,)) * (2 * n)
        # For input index i (in buf at pos = half + i):
        # - even output 2*i is exact delayed sample buf[pos]
        # - odd output 2*i+1 is symmetric FIR sum around pos + 0.5
        for i in range(n):
            pos = half + i
            even_v = buf[pos]
            acc = 0.0
            for k in range(half):
                acc += taps[k] * (buf[pos - k] + buf[pos + 1 + k])
            ev = round(even_v)
            od = round(acc)
            out[2 * i] = -32768 if ev < -32768 else (32767 if ev > 32767 else ev)
            out[2 * i + 1] = -32768 if od < -32768 else (32767 if od > 32767 else od)
        self._hist = buf[n : n + 2 * half]
        return out

    def process_offline(self, samples: array[int]) -> array[int]:
        """Zero-phase offline 2x upsampling with reflected edges (exact 2*N output)."""
        n = len(samples)
        if n == 0:
            return array("h")
        native = fast.halfband_upsample_2x_offline(samples, _HB_TAPS_F32)
        if native is not None:
            return native
        taps = self._taps
        half = self._half
        # Reflect boundaries to avoid edge transients
        floats = [float(v) for v in samples]
        pad_l = [floats[min(n - 1, half - k)] for k in range(half)]
        pad_r = [floats[max(0, n - 1 - k)] for k in range(half)]
        buf = pad_l + floats + pad_r
        out = array("h", (0,)) * (2 * n)
        for i in range(n):
            pos = half + i
            even_v = buf[pos]
            acc = 0.0
            for k in range(half):
                acc += taps[k] * (buf[pos - k] + buf[pos + 1 + k])
            ev = round(even_v)
            od = round(acc)
            out[2 * i] = -32768 if ev < -32768 else (32767 if ev > 32767 else ev)
            out[2 * i + 1] = -32768 if od < -32768 else (32767 if od > 32767 else od)
        return out


def _resample_poly_sinc(
    samples: array[int], src_rate: int, dst_rate: int
) -> array[int]:
    """General-purpose windowed-sinc resampler for arbitrary sample rates."""
    n = len(samples)
    if n == 0 or src_rate == dst_rate:
        return array("h", samples)
    if dst_rate == 2 * src_rate:
        return HalfBandUpsampler2x().process_offline(samples)
    native = fast.resample_poly_sinc(samples, src_rate, dst_rate)
    if native is not None:
        return native
    out_len = max(1, round(n * dst_rate / src_rate))
    ratio = src_rate / dst_rate
    cutoff = min(1.0, dst_rate / src_rate) * 0.92
    radius = 8
    out = array("h", (0,)) * out_len
    for j in range(out_len):
        src_pos = j * ratio
        center = math.floor(src_pos)
        acc = 0.0
        wsum = 0.0
        for k in range(center - radius + 1, center + radius + 1):
            if 0 <= k < n:
                d = src_pos - k
                if abs(d) < 1e-9:
                    sinc = cutoff
                else:
                    x = math.pi * d * cutoff
                    sinc = math.sin(x) / (math.pi * d)
                # Blackman window over [-radius, +radius]
                u = (d + radius) / (2.0 * radius)
                win = (
                    0.42
                    - 0.5 * math.cos(2.0 * math.pi * u)
                    + 0.08 * math.cos(4.0 * math.pi * u)
                )
                w = sinc * win
                acc += samples[k] * w
                wsum += w
        val = round(acc / wsum) if wsum > 1e-9 else 0
        out[j] = -32768 if val < -32768 else (32767 if val > 32767 else val)
    return out


def _mono_to_stereo_bytes(samples: array[int]) -> bytes:
    """Duplicate mono int16 samples into interleaved stereo s16le bytes."""
    native = fast.mono_to_stereo_pcm16(samples)
    if native is not None:
        return native
    n = len(samples)
    stereo = array("h", (0,)) * (2 * n)
    stereo[0::2] = samples
    stereo[1::2] = samples
    if sys.byteorder != "little":
        stereo.byteswap()
    return stereo.tobytes()


def fade_mono_pcm(
    raw: bytes,
    rate: int,
    *,
    fade_in_ms: float = 4.0,
    fade_out_ms: float = 6.0,
) -> bytes:
    """Apply short raised-cosine fade-in/fade-out ramps to eliminate edge clicks."""
    if not raw:
        return raw
    samples = array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    n = len(samples)
    if n < 4:
        return raw
    fi = min(n // 4, max(0, round(rate * fade_in_ms / 1000.0)))
    fo = min(n // 4, max(0, round(rate * fade_out_ms / 1000.0)))
    if not fast.fade_mono_pcm(samples, fi, fo):
        for i in range(fi):
            g = 0.5 * (1.0 - math.cos(math.pi * i / fi))
            samples[i] = round(samples[i] * g)
        for i in range(fo):
            idx = n - 1 - i
            g = 0.5 * (1.0 - math.cos(math.pi * i / fo))
            samples[idx] = round(samples[idx] * g)
    if sys.byteorder != "little":
        samples.byteswap()
    return samples.tobytes()


def waveform(wav: bytes) -> tuple[float, bytes]:
    with wave.open(io.BytesIO(wav), "rb") as audio:
        if audio.getnchannels() != 1 or audio.getsampwidth() != PCM_BYTES:
            msg = "Kokoro must return mono PCM16 WAV"
            raise ValueError(msg)
        rate = audio.getframerate()
        samples = array("h", audio.readframes(audio.getnframes()))
    if sys.byteorder != "little":
        samples.byteswap()
    if not samples:
        msg = "Kokoro returned empty audio"
        raise ValueError(msg)
    count = min(MAX_WAVEFORM, len(samples))
    native_bars = fast.waveform_rms(samples, count)
    if native_bars is not None:
        return len(samples) / rate, native_bars
    levels: list[float] = []
    for index in range(count):
        part = samples[
            index * len(samples) // count : (index + 1) * len(samples) // count
        ]
        levels.append(math.sqrt(sum(value * value for value in part) / len(part)))
    peak = max(levels) or 1
    scaled = bytes(round(value * 255 / peak) for value in levels)
    return len(samples) / rate, scaled


def pcm(wav: bytes) -> tuple[int, bytes]:
    with wave.open(io.BytesIO(wav), "rb") as audio:
        if audio.getnchannels() != 1 or audio.getsampwidth() != PCM_BYTES:
            msg = "Kokoro must return mono PCM16 WAV"
            raise ValueError(msg)
        rate = audio.getframerate()
        return rate, audio.readframes(audio.getnframes())


def wav_from_mono_pcm(raw: bytes, rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(PCM_BYTES)
        audio.setframerate(rate)
        audio.writeframes(raw)
    return buf.getvalue()


def combine(wavs: Sequence[bytes]) -> bytes:
    output = io.BytesIO()
    rate = 0
    frames: list[bytes] = []
    for wav in wavs:
        current, raw = pcm(wav)
        if rate and rate != current:
            msg = "Speech segments must have the same sample rate"
            raise ValueError(msg)
        rate = current
        frames.append(raw)
    with wave.open(output, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(PCM_BYTES)
        audio.setframerate(rate)
        audio.writeframes(b"".join(frames))
    return output.getvalue()


def pitch_filters(rate: int, frames: int, semitones: float) -> list[str]:
    shifted = round(rate * 2 ** (semitones / 12))
    tempo = rate / shifted
    filters = [
        f"asetrate={shifted}",
        f"aresample={rate}:resampler=soxr:precision=28",
    ]
    minimum_tempo = 0.5
    while tempo < minimum_tempo:
        filters.append("atempo=0.5")
        tempo /= minimum_tempo
    filters.extend(
        [
            f"atempo={tempo:.12f}",
            f"apad=whole_len={frames}",
            f"atrim=end_sample={frames}",
        ]
    )
    return filters


def pitch_options(rate: int, filters: list[str]) -> list[str]:
    return [
        "-af",
        ",".join(filters),
        "-ac",
        "1",
        "-ar",
        str(rate),
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
    ]


def active_rms(samples: array[int], rate: int) -> float:
    native = fast.active_rms(samples, rate, float(ACTIVE_GATE_RMS))
    if native is not None:
        return native
    block = max(1, rate * BLOCK_MS // 1000)
    energies: list[float] = []
    for start in range(0, len(samples), block):
        chunk = samples[start : start + block]
        if not chunk:
            continue
        mean_sq = sum(v * v for v in chunk) / len(chunk)
        if math.sqrt(mean_sq) >= ACTIVE_GATE_RMS:
            energies.append(mean_sq)
    if not energies:
        return math.sqrt(sum(v * v for v in samples) / max(1, len(samples)))
    return math.sqrt(sum(energies) / len(energies))


def apply_gain_and_limiter(raw: bytes, gain: float, *, rate: int = 24000) -> bytes:
    """Apply linear gain + zero-latency lookahead true-peak limiting."""
    samples = array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    if not samples:
        return raw
    native = fast.lookahead_limit_pcm16(samples, rate, gain, LIMITER_CEILING)
    if native is not None:
        if sys.byteorder != "little":
            native.byteswap()
        return native.tobytes()
    scaled = [v * gain for v in samples]
    limited = LookaheadLimiter(rate, ceiling=LIMITER_CEILING).process_offline(scaled)
    out = array(
        "h",
        (max(-32768, min(32767, round(v))) for v in limited),
    )
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


def compute_level_gain(
    raw: bytes,
    rate: int,
    *,
    target_lufs: float = TARGET_LUFS_STEREO - DUAL_MONO_LUFS_OFFSET,
) -> float:
    """Compute BS.1770-4 gain for target_lufs (default -18 LUFS dual-mono)."""
    samples = array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    if not samples:
        return 1.0
    measured = measure_lufs_mono(samples, rate)
    if measured <= -69.5:
        return 1.0
    gain = 10.0 ** ((target_lufs - measured) / 20.0)
    return max(MIN_GAIN, min(MAX_GAIN, gain))


def level_mono_pcm(
    raw: bytes,
    rate: int,
    *,
    target_lufs: float = TARGET_LUFS_STEREO - DUAL_MONO_LUFS_OFFSET,
    fixed_gain: float | None = None,
    apply_fades: bool = True,
) -> bytes:
    """Normalize mono PCM16 to target LUFS with lookahead true-peak limiting."""
    if not raw:
        return raw
    gain = (
        fixed_gain
        if fixed_gain is not None
        else compute_level_gain(raw, rate, target_lufs=target_lufs)
    )
    leveled = apply_gain_and_limiter(raw, gain, rate=rate)
    return fade_mono_pcm(leveled, rate) if apply_fades else leveled


def level_wav_for_voice_note(
    wav: bytes, *, target_lufs: float = TARGET_LUFS_MONO
) -> bytes:
    """Normalize mono PCM16 WAV to -18.0 LUFS / <= -1.0 dBTP for Discord voice notes."""
    rate, raw = pcm(wav)
    if not raw:
        return wav
    leveled = level_mono_pcm(raw, rate, target_lufs=target_lufs, apply_fades=True)
    return wav_from_mono_pcm(leveled, rate)


class StreamingPcmConverter:
    """Stateful polyphase mono->48 kHz stereo converter with lookahead limiter."""

    def __init__(
        self,
        rate: int = 24000,
        *,
        fixed_gain: float | None = None,
        target_lufs: float = TARGET_LUFS_STEREO - DUAL_MONO_LUFS_OFFSET,
    ) -> None:
        self.rate = rate
        self.fixed_gain = fixed_gain
        self.gain: float | None = fixed_gain
        self.target_lufs = target_lufs
        self._limiter = LookaheadLimiter(rate, ceiling=LIMITER_CEILING)
        self._upsampler = HalfBandUpsampler2x()
        self._slew_per_sec_db = 3.0  # smooth adaptive AGC max +/- 3 dB/s
        self._native_2x: fast.NativeStreamConverter2x | None = None
        if 2 * rate == VOICE_RATE and fast.is_available():
            try:
                self._native_2x = fast.NativeStreamConverter2x(
                    rate, LIMITER_CEILING, 2.5, 45.0, _HB_TAPS_F32
                )
            except (OSError, RuntimeError, ValueError, TypeError, AttributeError):
                self._native_2x = None

    def convert_chunk(self, raw: bytes, rate: int | None = None) -> bytes:
        if not raw:
            return b""
        if rate is not None and rate != self.rate:
            self.rate = rate
            self._limiter = LookaheadLimiter(rate, ceiling=LIMITER_CEILING)
            self._upsampler = HalfBandUpsampler2x()
            if self._native_2x is not None:
                self._native_2x.close()
                self._native_2x = None
            if 2 * rate == VOICE_RATE and fast.is_available():
                try:
                    self._native_2x = fast.NativeStreamConverter2x(
                        rate, LIMITER_CEILING, 2.5, 45.0, _HB_TAPS_F32
                    )
                except (OSError, RuntimeError, ValueError, TypeError, AttributeError):
                    self._native_2x = None

        if self.fixed_gain is not None:
            g = self.fixed_gain
            if self._native_2x is not None and fast.is_available():
                native_out = self._native_2x.process_chunk(raw, g)
                if native_out is not None:
                    return native_out
        else:
            measured_gain = compute_level_gain(
                raw, self.rate, target_lufs=self.target_lufs
            )
            if self.gain is None:
                self.gain = measured_gain
            else:
                chunk_secs = (len(raw) // 2) / max(1, self.rate)
                max_ratio = 10.0 ** ((self._slew_per_sec_db * chunk_secs) / 20.0)
                lo = self.gain / max_ratio
                hi = self.gain * max_ratio
                self.gain = max(
                    MIN_GAIN, min(MAX_GAIN, max(lo, min(hi, measured_gain)))
                )
            g = self.gain
            if self._native_2x is not None and fast.is_available():
                native_out = self._native_2x.process_chunk(raw, g)
                if native_out is not None:
                    return native_out

        samples = array("h")
        samples.frombytes(raw)
        if sys.byteorder != "little":
            samples.byteswap()
        if not samples:
            return b""

        scaled = [v * g for v in samples]
        limited = self._limiter.process_streaming(scaled)
        mono = array("h", (max(-32768, min(32767, round(v))) for v in limited))

        if self.rate == VOICE_RATE:
            resampled = mono
        elif 2 * self.rate == VOICE_RATE:
            resampled = self._upsampler.process(mono)
        else:
            resampled = _resample_poly_sinc(mono, self.rate, VOICE_RATE)
        return _mono_to_stereo_bytes(resampled)


def raw_mono_to_voice_pcm(
    raw: bytes,
    rate: int,
    *,
    target_lufs: float = TARGET_LUFS_STEREO - DUAL_MONO_LUFS_OFFSET,
    fixed_gain: float | None = None,
    apply_fades: bool = True,
) -> bytes:
    if not raw:
        return b""
    if 2 * rate == VOICE_RATE and fast.is_available():
        bq1, bq2 = _k_weight_biquads(rate)
        fused = fast.raw_mono_to_voice_pcm_2x(
            raw,
            rate,
            target_lufs=target_lufs,
            fixed_gain=fixed_gain,
            apply_fades=apply_fades,
            bq1=bq1,
            bq2=bq2,
            ceiling=LIMITER_CEILING,
            min_gain=MIN_GAIN,
            max_gain=MAX_GAIN,
            hb_taps_f32=_HB_TAPS_F32,
        )
        if fused is not None:
            remainder = len(fused) % VOICE_FRAME_BYTES
            if remainder:
                fused += b"\x00" * (VOICE_FRAME_BYTES - remainder)
            return fused
    leveled = level_mono_pcm(
        raw,
        rate,
        target_lufs=target_lufs,
        fixed_gain=fixed_gain,
        apply_fades=apply_fades,
    )
    mono = array("h")
    mono.frombytes(leveled)
    if sys.byteorder != "little":
        mono.byteswap()
    resampled = (
        mono if rate == VOICE_RATE else _resample_poly_sinc(mono, rate, VOICE_RATE)
    )
    stereo = _mono_to_stereo_bytes(resampled)
    remainder = len(stereo) % VOICE_FRAME_BYTES
    if remainder:
        stereo += b"\x00" * (VOICE_FRAME_BYTES - remainder)
    return stereo


def to_voice_pcm(
    wav: bytes,
    *,
    target_lufs: float = TARGET_LUFS_STEREO - DUAL_MONO_LUFS_OFFSET,
    fixed_gain: float | None = None,
    apply_fades: bool = True,
) -> bytes:
    rate, raw = pcm(wav)
    return raw_mono_to_voice_pcm(
        raw,
        rate,
        target_lufs=target_lufs,
        fixed_gain=fixed_gain,
        apply_fades=apply_fades,
    )
