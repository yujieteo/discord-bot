import io
import math
import sys
import wave
from array import array
from collections.abc import Sequence

from friendbot.speech import MAX_WAVEFORM

PCM_BYTES = 2


PCM16_BYTES = 2
MAX_TEMPO = 2.0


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
    assert count == len(levels), "one level per slice"
    assert peak > 0, "peak is positive"
    scaled = bytes(round(value * 255 / peak) for value in levels)
    assert len(scaled) <= MAX_WAVEFORM, "waveform fits"
    return len(samples) / rate, scaled


def pcm(wav: bytes) -> tuple[int, bytes]:
    with wave.open(io.BytesIO(wav), "rb") as audio:
        if audio.getnchannels() != 1 or audio.getsampwidth() != PCM_BYTES:
            msg = "Kokoro must return mono PCM16 WAV"
            raise ValueError(msg)
        assert PCM_BYTES == PCM16_BYTES, "samples are 16 bit"
        rate = audio.getframerate()
        assert rate >= 0, "rate is not negative"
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
    assert len(frames) == len(wavs), "one frame block per wav"
    result = output.getvalue()
    assert result.startswith(b"RIFF"), "output is a wav"
    return result


def pitch_filters(rate: int, frames: int, semitones: float) -> list[str]:
    shifted = round(rate * 2 ** (semitones / 12))
    tempo = rate / shifted
    filters = [f"asetrate={shifted}", f"aresample={rate}"]
    minimum_tempo = 0.5
    while tempo < minimum_tempo:
        filters.append("atempo=0.5")
        tempo /= minimum_tempo
    assert tempo >= minimum_tempo, "tempo is at least the minimum"
    assert tempo <= MAX_TEMPO, "tempo stays within one octave"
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
