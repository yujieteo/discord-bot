import math
import random
import sys
from array import array
from collections.abc import Sequence

from friendbot import kokoro_audio

SFX_RATE = 24000


def _envelope(index: int, total: int, attack: int, release: int) -> float:
    if index < attack:
        return index / max(1, attack)
    if index >= total - release:
        return max(0.0, (total - index) / max(1, release))
    return 1.0


def _chord_samples(
    freqs: Sequence[float],
    seconds: float,
    *,
    amp: float = 9000.0,
    wave_kind: str = "sine",
) -> array[int]:
    n = max(1, int(SFX_RATE * seconds))
    attack = min(n // 6, int(SFX_RATE * 0.015))
    release = min(n // 3, int(SFX_RATE * 0.06))
    scale = amp / max(1, len(freqs))
    out = array("h", (0,)) * n
    for i in range(n):
        t = i / SFX_RATE
        env = _envelope(i, n, attack, release)
        val = 0.0
        for f in freqs:
            phase = (t * f) % 1.0
            if wave_kind == "saw":
                val += (2.0 * phase - 1.0) * scale
            elif wave_kind == "tri":
                val += (4.0 * abs(phase - 0.5) - 1.0) * scale
            else:
                val += (
                    math.sin(2.0 * math.pi * f * t)
                    + 0.3 * math.sin(4.0 * math.pi * f * t)
                ) * (scale * 0.78)
        out[i] = max(-32768, min(32767, round(val * env)))
    return out


def _silence(seconds: float) -> array[int]:
    return array("h", (0,)) * max(1, int(SFX_RATE * seconds))


def _to_voice_pcm(chunks: Sequence[array[int]]) -> bytes:
    joined = array("h")
    for chunk in chunks:
        joined.extend(chunk)
    if sys.byteorder != "little":
        joined.byteswap()
    return kokoro_audio.raw_mono_to_voice_pcm(joined.tobytes(), SFX_RATE)


def intro_fanfare() -> bytes:
    return _to_voice_pcm(
        [
            _chord_samples((523.25,), 0.12, wave_kind="tri"),
            _chord_samples((659.25,), 0.12, wave_kind="tri"),
            _chord_samples((783.99,), 0.14, wave_kind="tri"),
            _chord_samples((523.25, 659.25, 783.99, 1046.5), 0.42, wave_kind="sine"),
        ]
    )


def correct_chime() -> bytes:
    return _to_voice_pcm(
        [
            _chord_samples((659.25, 987.77), 0.14, wave_kind="sine"),
            _chord_samples((783.99, 1318.51), 0.34, wave_kind="sine"),
        ]
    )


def wrong_buzzer() -> bytes:
    return _to_voice_pcm(
        [
            _chord_samples((146.83, 155.56), 0.24, amp=7500.0, wave_kind="saw"),
            _silence(0.05),
            _chord_samples((110.0, 116.54), 0.36, amp=7500.0, wave_kind="saw"),
        ]
    )


def tick_tock() -> bytes:
    return _to_voice_pcm(
        [
            _chord_samples((880.0,), 0.045, amp=7000.0, wave_kind="tri"),
            _silence(0.28),
            _chord_samples((660.0,), 0.045, amp=6500.0, wave_kind="tri"),
            _silence(0.28),
            _chord_samples((987.77,), 0.06, amp=8000.0, wave_kind="tri"),
        ]
    )


def drumroll() -> bytes:
    rng = random.Random(42)
    n = int(SFX_RATE * 0.95)
    out = array("h", (0,)) * n
    for i in range(n):
        frac = i / n
        beat = abs(math.sin(math.pi * frac * 18.0))
        swell = 0.25 + 0.75 * frac
        sample = (rng.random() * 2.0 - 1.0) * 6000.0 * beat * swell
        out[i] = max(-32768, min(32767, round(sample)))
    return _to_voice_pcm(
        [out, _chord_samples((523.25, 659.25, 783.99), 0.22, wave_kind="sine")]
    )


def victory_fanfare() -> bytes:
    return _to_voice_pcm(
        [
            _chord_samples((523.25, 659.25), 0.14, wave_kind="tri"),
            _chord_samples((659.25, 783.99), 0.14, wave_kind="tri"),
            _chord_samples((783.99, 987.77), 0.16, wave_kind="tri"),
            _silence(0.03),
            _chord_samples((523.25, 659.25, 783.99, 1046.5), 0.62, wave_kind="sine"),
        ]
    )
