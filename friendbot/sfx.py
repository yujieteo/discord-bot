import asyncio
import functools
import logging
import math
import os
import random
import sys
from array import array
from collections.abc import Sequence
from pathlib import Path

from friendbot import fast, kokoro_audio

log = logging.getLogger(__name__)

SFX_RATE = 24000
DEFAULT_TRIVIA_WAITING_AUDIO = "~/.local/share/discord-bot/trivia_waiting.ogg"
WAITING_DECODE_TIMEOUT = 20.0
_WAITING_CACHE: dict[tuple[str, int, float], bytes] = {}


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
    wk_id = 1 if wave_kind == "saw" else (2 if wave_kind == "tri" else 0)
    native = fast.sfx_chord_samples(freqs, n, SFX_RATE, amp, wk_id)
    if native is not None:
        return native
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


@functools.lru_cache(maxsize=1)
def intro_fanfare() -> bytes:
    return _to_voice_pcm(
        [
            _chord_samples((523.25,), 0.12, wave_kind="tri"),
            _chord_samples((659.25,), 0.12, wave_kind="tri"),
            _chord_samples((783.99,), 0.14, wave_kind="tri"),
            _chord_samples((523.25, 659.25, 783.99, 1046.5), 0.42, wave_kind="sine"),
        ]
    )


@functools.lru_cache(maxsize=1)
def correct_chime() -> bytes:
    return _to_voice_pcm(
        [
            _chord_samples((659.25, 987.77), 0.14, wave_kind="sine"),
            _chord_samples((783.99, 1318.51), 0.34, wave_kind="sine"),
        ]
    )


@functools.lru_cache(maxsize=1)
def wrong_buzzer() -> bytes:
    return _to_voice_pcm(
        [
            _chord_samples((146.83, 155.56), 0.24, amp=7500.0, wave_kind="saw"),
            _silence(0.05),
            _chord_samples((110.0, 116.54), 0.36, amp=7500.0, wave_kind="saw"),
        ]
    )


@functools.lru_cache(maxsize=1)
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


@functools.lru_cache(maxsize=1)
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


@functools.lru_cache(maxsize=1)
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


def trivia_waiting_audio_path() -> Path:
    raw = os.environ.get("TRIVIA_WAITING_AUDIO", DEFAULT_TRIVIA_WAITING_AUDIO).strip()
    return Path(raw or DEFAULT_TRIVIA_WAITING_AUDIO).expanduser()


def _align_voice_pcm(pcm: bytes) -> bytes:
    rem = len(pcm) % kokoro_audio.VOICE_FRAME_BYTES
    if rem:
        return pcm + b"\x00" * (kokoro_audio.VOICE_FRAME_BYTES - rem)
    return pcm


def _fallback_bitcrushed_waiting(seconds: float) -> bytes:
    """Pure-Python 8-bit style thinking jingle fallback if audio file is missing."""
    dur = max(0.5, min(seconds, 30.0))
    n = int(SFX_RATE * dur)
    native_bytes = fast.sfx_bitcrushed_waiting_bytes(n, SFX_RATE)
    if native_bytes is not None:
        return kokoro_audio.raw_mono_to_voice_pcm(native_bytes, SFX_RATE)
    native = fast.sfx_bitcrushed_waiting(n, SFX_RATE)
    if native is not None:
        return _to_voice_pcm([native])
    out = array("h", (0,)) * n
    step_sec = 0.24
    melody = (
        523.25,
        659.25,
        523.25,
        392.0,
        523.25,
        659.25,
        523.25,
        0.0,
        523.25,
        659.25,
        523.25,
        659.25,
        783.99,
        659.25,
        587.33,
        493.88,
    )
    bass = (130.81, 196.0, 146.83, 196.0)
    hold = 4  # ~6 kHz sample-and-hold crush
    held = 0
    for i in range(n):
        if i % hold == 0:
            t = i / SFX_RATE
            step = int(t / step_sec)
            pos = (t % step_sec) / step_sec
            note = melody[step % len(melody)]
            bnote = bass[(step // 2) % len(bass)]
            val = 0.0
            if note > 0.0:
                env = math.exp(-pos * 6.0)
                val += (4.0 * abs((t * note) % 1.0 - 0.5) - 1.0) * 5200.0 * env
            b_env = math.exp(-((t % (step_sec * 2)) / (step_sec * 2)) * 3.5)
            val += math.sin(2.0 * math.pi * bnote * t) * 2600.0 * b_env
            # 5-bit staircase quantization
            quant = round(val / 650.0) * 650
            fade = min(1.0, (n - i) / max(1, int(SFX_RATE * 0.25)))
            held = max(-32768, min(32767, round(quant * fade)))
        out[i] = held
    return _to_voice_pcm([out])


async def trivia_waiting_music(
    seconds: float = 20.0,
    *,
    path: Path | None = None,
    ffmpeg: str | None = None,
) -> bytes:
    target = path if path is not None else trivia_waiting_audio_path()
    dur = max(0.5, min(seconds, 60.0))
    if target.is_file():
        try:
            mtime = target.stat().st_mtime_ns
            cache_key = (str(target), mtime, round(dur, 2))
            cached = _WAITING_CACHE.get(cache_key)
            if cached is not None:
                return cached
            exe = ffmpeg or os.environ.get("KOKORO_FFMPEG", "ffmpeg")
            fade_start = max(0.0, dur - 0.35)
            process = await asyncio.create_subprocess_exec(
                exe,
                "-hide_banner",
                "-loglevel",
                "error",
                "-stream_loop",
                "-1",
                "-t",
                f"{dur:.2f}",
                "-i",
                str(target),
                "-af",
                (
                    f"loudnorm=I=-20:TP=-1.5:LRA=11,"
                    f"alimiter=limit=0.85:attack=5:release=50:level=false:latency=true,"
                    f"afade=t=out:st={fade_start:.2f}:d=0.35"
                ),
                "-f",
                "s16le",
                "-ar",
                str(kokoro_audio.VOICE_RATE),
                "-ac",
                "2",
                "pipe:1",
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                out, err = await asyncio.wait_for(
                    process.communicate(), WAITING_DECODE_TIMEOUT
                )
            finally:
                if process.returncode is None:
                    process.kill()
                    await process.communicate()
            if process.returncode == 0 and out:
                pcm = _align_voice_pcm(out)
                _WAITING_CACHE[cache_key] = pcm
                return pcm
            log.warning(
                "Failed to decode trivia waiting audio %s: %s",
                target,
                err.decode("utf-8", errors="replace").strip(),
            )
        except Exception:
            log.warning(
                "Error loading trivia waiting audio %s; using fallback jingle",
                target,
                exc_info=True,
            )
    return await asyncio.to_thread(_fallback_bitcrushed_waiting, dur)
