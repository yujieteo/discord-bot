import asyncio
import base64
import json
import logging
import math
import os
import shlex
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from friendbot import kokoro_audio
from friendbot.kokoro_audio import pitch_filters, pitch_options
from friendbot.personas import Voice
from friendbot.speech import MAX_WAVEFORM, Clip, Part

PCM16_BYTES = kokoro_audio.PCM16_BYTES
PCM_BYTES = kokoro_audio.PCM_BYTES
combine = kokoro_audio.combine
pcm = kokoro_audio.pcm
waveform = kokoro_audio.waveform


log = logging.getLogger(__name__)
TIMEOUT = 120
ENCODE_TIMEOUT = 30
MAX_RESPONSE = 32 * 1024 * 1024
ROOT = Path(__file__).resolve().parent.parent
MIN_PITCH = -12
MAX_PITCH = 24
DEFAULT_VOICE = "am_onyx"
DEFAULT_PITCH = "-2"
DEFAULT_SPEED = "0.8"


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
    filters = pitch_filters(rate, len(raw) // PCM_BYTES, semitones)
    result = await process_audio(
        wav,
        pitch_options(rate, filters),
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
        wavs = [await self.synthesize_part(part, voice) for part in parts]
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

    async def synthesize_part(self, part: Part, voice: Voice | None) -> bytes:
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
        return wav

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
