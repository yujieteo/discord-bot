import io
import math
import sys
import wave
from array import array
from collections.abc import Sequence

import audioop

from friendbot.speech import MAX_WAVEFORM

PCM_BYTES = 2
VOICE_RATE = 48000
VOICE_FRAME_BYTES = 3840
ACTIVE_GATE_RMS = 184.0
TARGET_ACTIVE_RMS = 3850.0
MIN_GAIN = 0.25
MAX_GAIN = 8.0
LIMITER_KNEE = 22938.0
LIMITER_CEILING = 27852.0
BLOCK_MS = 20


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
    filters = [f"asetrate={shifted}", f"aresample={rate}"]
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


def apply_gain_and_limiter(raw: bytes, gain: float) -> bytes:
    samples = array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    if not samples:
        return raw
    headroom = LIMITER_CEILING - LIMITER_KNEE
    out = array("h", (0,)) * len(samples)
    for i, value in enumerate(samples):
        scaled = value * gain
        mag = abs(scaled)
        if mag > LIMITER_KNEE:
            limited = LIMITER_KNEE + headroom * math.tanh(
                (mag - LIMITER_KNEE) / headroom
            )
            scaled = limited if scaled > 0 else -limited
        out[i] = max(-32768, min(32767, round(scaled)))
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


def compute_level_gain(raw: bytes, rate: int) -> float:
    samples = array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    if not samples:
        return 1.0
    rms = active_rms(samples, rate)
    return max(MIN_GAIN, min(MAX_GAIN, TARGET_ACTIVE_RMS / rms)) if rms > 0 else 1.0


def level_mono_pcm(raw: bytes, rate: int) -> bytes:
    if not raw:
        return raw
    return apply_gain_and_limiter(raw, compute_level_gain(raw, rate))


class StreamingPcmConverter:
    """Stateful mono->48 kHz stereo converter for low-latency audio streaming."""

    def __init__(self, rate: int = 24000, *, fixed_gain: float | None = None) -> None:
        self.rate = rate
        self.gain: float | None = fixed_gain
        self._ratecv_state: tuple[int, tuple[tuple[int, int], ...]] | None = None

    def convert_chunk(self, raw: bytes, rate: int | None = None) -> bytes:
        if not raw:
            return b""
        if rate is not None and rate != self.rate:
            self.rate = rate
            self._ratecv_state = None
        if self.gain is None:
            self.gain = compute_level_gain(raw, self.rate)
        leveled = apply_gain_and_limiter(raw, self.gain)
        if self.rate != VOICE_RATE:
            resampled, self._ratecv_state = audioop.ratecv(
                leveled, PCM_BYTES, 1, self.rate, VOICE_RATE, self._ratecv_state
            )
        else:
            resampled = leveled
        return audioop.tostereo(resampled, PCM_BYTES, 1, 1)


def raw_mono_to_voice_pcm(raw: bytes, rate: int) -> bytes:
    if not raw:
        return b""
    leveled = level_mono_pcm(raw, rate)
    resampled, _ = (
        audioop.ratecv(leveled, PCM_BYTES, 1, rate, VOICE_RATE, None)
        if rate != VOICE_RATE
        else (leveled, None)
    )
    stereo = audioop.tostereo(resampled, PCM_BYTES, 1, 1)
    remainder = len(stereo) % VOICE_FRAME_BYTES
    if remainder:
        stereo += b"\x00" * (VOICE_FRAME_BYTES - remainder)
    return stereo


def to_voice_pcm(wav: bytes) -> bytes:
    rate, raw = pcm(wav)
    return raw_mono_to_voice_pcm(raw, rate)
