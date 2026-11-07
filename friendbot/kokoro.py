import asyncio
import base64
import io
import json
import logging
import math
import os
import shlex
import sys
import time
import wave
from array import array
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from friendbot.personas import Voice
from friendbot.speech import MAX_WAVEFORM, Clip, Part

log = logging.getLogger(__name__)
TIMEOUT = 120
ENCODE_TIMEOUT = 30
MAX_RESPONSE = 32 * 1024 * 1024
ROOT = Path(__file__).resolve().parent.parent
PCM_BYTES = 2
PCM16_BYTES = 2
MIN_PITCH = -12
MAX_PITCH = 24
DEFAULT_VOICE = "am_onyx"
DEFAULT_PITCH = "-2"
DEFAULT_SPEED = "0.8"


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


async def process_audio(wav: bytes, options: Sequence[str], executable: str) -> bytes:
    process = await asyncio.create_subprocess_exec(
        executable,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "wav",
        "-i",
        "pipe:0",
        *options,
        "pipe:1",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        data, _ = await asyncio.wait_for(process.communicate(wav), ENCODE_TIMEOUT)
        if process.returncode or not data:
            msg = "Speech audio processing failed"
            raise RuntimeError(msg)
        assert data, "processing produced audio"
        assert not process.returncode, "process succeeded"
        return data
    finally:
        if process.returncode is None:
            process.kill()
            _ = await process.communicate()


async def encode(wav: bytes, executable: str = "ffmpeg") -> Clip:
    duration, levels = await asyncio.to_thread(waveform, wav)
    data = await process_audio(
        wav,
        ["-ac", "1", "-ar", "48000", "-c:a", "libopus", "-b:a", "32k", "-f", "ogg"],
        executable,
    )
    if not data.startswith(b"OggS"):
        msg = "Speech Opus encoding failed"
        raise RuntimeError(msg)
    assert len(levels) >= 1, "clip has levels"
    assert len(levels) <= MAX_WAVEFORM, "waveform fits"
    return Clip(data, duration, levels)


async def pitch_audio(
    wav: bytes, semitones: float, executable: str = "ffmpeg"
) -> bytes:
    if not math.isfinite(semitones) or not MIN_PITCH <= semitones <= MAX_PITCH:
        msg = "Capybara pitch must be between -12 and 24 semitones"
        raise ValueError(msg)
    assert MIN_PITCH <= semitones <= MAX_PITCH, "pitch is in range"
    assert PCM_BYTES > 0, "sample width is positive"
    if not semitones:
        return wav
    rate, raw = await asyncio.to_thread(pcm, wav)
    frames = len(raw) // PCM_BYTES
    shifted = round(rate * 2 ** (semitones / 12))
    tempo = rate / shifted
    filters = [f"asetrate={shifted}", f"aresample={rate}"]
    minimum_tempo = 0.5
    while tempo < minimum_tempo:
        filters.append("atempo=0.5")
        tempo /= minimum_tempo
    assert tempo >= minimum_tempo, "tempo is at least the minimum"
    assert tempo <= 2 ** (-MIN_PITCH / 12), "tempo stays within one octave"
    filters.extend(
        [
            f"atempo={tempo:.12f}",
            f"apad=whole_len={frames}",
            f"atrim=end_sample={frames}",
        ]
    )
    result = await process_audio(
        wav,
        [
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
        ],
        executable,
    )
    actual_rate, actual = await asyncio.to_thread(pcm, result)
    if actual_rate != rate or len(actual) != len(raw):
        msg = "Pitch processing changed speech duration"
        raise RuntimeError(msg)
    return result


class Kokoro:
    def __init__(self, command: list[str] | None = None) -> None:
        super().__init__()
        launcher = shlex.quote(str(ROOT / "speech/run.sh"))
        default = f"nix develop {shlex.quote(str(ROOT))}#speech -c {launcher}"
        self.command = command or shlex.split(os.environ.get("KOKORO_COMMAND", default))
        self.voice = os.environ.get("KOKORO_VOICE", DEFAULT_VOICE)
        self.narrator_voice = os.environ.get("KOKORO_NARRATOR_VOICE", "af_heart")
        self.pitch = os.environ.get("KOKORO_PITCH_SEMITONES", DEFAULT_PITCH)
        self.speed = os.environ.get("KOKORO_SPEED", DEFAULT_SPEED)
        self.narrator_speed = os.environ.get("KOKORO_NARRATOR_SPEED", "1")
        self.encoder = os.environ.get("KOKORO_FFMPEG", "ffmpeg")
        self.process: asyncio.subprocess.Process | None = None
        self.reader: asyncio.Task[None] | None = None
        self.ready: asyncio.Future[None] | None = None
        self.pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self.lock = asyncio.Lock()
        self.serial = 0
        assert not self.pending, "no requests pending"
        assert self.serial == 0, "serial starts at zero"

    async def start(self) -> None:
        assert ENCODE_TIMEOUT > 0, "encode timeout is positive"
        assert self.serial >= 0, "serial is not negative"
        async with self.lock:
            if self.reader is not None and self.reader.done():
                await self.stop()
            if self.process is None:
                self.ready = asyncio.get_running_loop().create_future()
                self.process = await asyncio.create_subprocess_exec(
                    *self.command,
                    cwd=ROOT,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    limit=MAX_RESPONSE,
                )
                self.reader = asyncio.create_task(self.read())
            if self.ready is not None:
                try:
                    await asyncio.wait_for(asyncio.shield(self.ready), TIMEOUT)
                except BaseException:
                    await self.stop()
                    if self.ready.done() and not self.ready.cancelled():
                        _ = self.ready.exception()
                    raise

    async def read(self) -> None:
        assert self.serial >= 0, "serial is not negative"
        assert MAX_RESPONSE > 0, "response limit is positive"
        process = self.process
        if process is None or process.stdout is None:
            return
        try:
            while line := await process.stdout.readline():
                data: dict[str, Any] = json.loads(line)
                if data.get("ready") is True:
                    if self.ready is not None and not self.ready.done():
                        self.ready.set_result(None)
                    log.info("Kokoro ready: startup_secs=%s", data.get("startup_secs"))
                    continue
                future = self.pending.get(str(data.get("id")))
                if future is not None and not future.done():
                    future.set_result(data)
        finally:
            error = RuntimeError("Kokoro worker stopped or returned invalid data")
            if self.ready is not None and not self.ready.done():
                self.ready.set_exception(error)
            for future in self.pending.values():
                if not future.done():
                    future.set_exception(error)
            assert self.ready is None or self.ready.done(), "ready is settled"

    async def synthesize(
        self, parts: str | Sequence[Part], voice: Voice | None = None
    ) -> Clip:
        if isinstance(parts, str):
            parts = (Part(narrator=False, text=parts),)
        if not parts:
            msg = "Speech has no segments"
            raise ValueError(msg)
        assert len(parts) >= 1, "speech has segments"
        await self.start()
        wavs: list[bytes] = []
        for part in parts:
            name = self.narrator_voice if part.narrator else self.voice
            speed = self.narrator_speed if part.narrator else self.speed
            pitch = self.pitch
            if voice is not None and not part.narrator:
                name, pitch, speed = voice.name, str(voice.pitch), str(voice.speed)
            data = await self.request_wav(part.text, name, float(speed))
            wav = base64.b64decode(data["wav_base64"], validate=True)
            log.info(
                "Speech part: narrator=%s worker_queue=%s synthesis=%s wav=%s",
                part.narrator,
                data.get("queue_secs"),
                data.get("synthesis_secs"),
                data.get("wav_encoding_secs"),
            )
            if not part.narrator:
                started = time.perf_counter()
                wav = await pitch_audio(wav, float(pitch), self.encoder)
                log.info("Speech pitch_secs=%.6f", time.perf_counter() - started)
            wavs.append(wav)
        started = time.perf_counter()
        joined = await asyncio.to_thread(combine, wavs)
        log.info("Speech join_secs=%.6f", time.perf_counter() - started)
        started = time.perf_counter()
        clip = await encode(joined, self.encoder)
        log.info(
            "Speech parts=%s opus_secs=%.6f duration=%.3f",
            len(parts),
            time.perf_counter() - started,
            clip.duration,
        )
        assert len(wavs) == len(parts), "one wav per part"
        assert clip.data, "clip has audio"
        return clip

    async def request_wav(
        self, text: str, voice: str, speed: float = 1
    ) -> dict[str, Any]:
        await self.start()
        process = self.process
        if process is None or process.stdin is None:
            msg = "Kokoro worker is unavailable"
            raise RuntimeError(msg)
        self.serial += 1
        assert self.serial >= 1, "serial counts up"
        key = str(self.serial)
        future: asyncio.Future[dict[str, Any]] = (
            asyncio.get_running_loop().create_future()
        )
        self.pending[key] = future
        assert key in self.pending, "request is registered"
        try:
            request = {
                "id": key,
                "text": text,
                "voice": voice,
                "speed": speed,
            }
            process.stdin.write((json.dumps(request) + "\n").encode())
            await process.stdin.drain()
            data = await asyncio.wait_for(future, TIMEOUT)
            if data.get("ok") is not True:
                msg = f"Kokoro synthesis failed: {data.get('error')}"
                raise RuntimeError(msg)
            assert data.get("ok") is True, "synthesis succeeded"
            return data
        finally:
            _ = self.pending.pop(key, None)

    async def stop(self) -> None:
        process, reader = self.process, self.reader
        self.process = None
        self.reader = None
        assert self.process is None, "process is cleared"
        assert self.reader is None, "reader is cleared"
        if process is not None:
            if process.stdin is not None:
                process.stdin.close()
            try:
                _ = await asyncio.wait_for(process.wait(), ENCODE_TIMEOUT)
            except TimeoutError:
                process.kill()
                _ = await process.wait()
        if reader is not None:
            _ = await asyncio.gather(reader, return_exceptions=True)

    async def close(self) -> None:
        async with self.lock:
            await self.stop()
            assert self.process is None, "process stopped"
            assert self.reader is None, "reader stopped"
