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
from pathlib import Path
from typing import Any

from friendbot.speech import MAX_WAVEFORM, Clip

log = logging.getLogger(__name__)
TIMEOUT = 120
ENCODE_TIMEOUT = 30
MAX_RESPONSE = 32 * 1024 * 1024
ROOT = Path(__file__).resolve().parent.parent
PCM_BYTES = 2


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
    return len(samples) / rate, bytes(round(value * 255 / peak) for value in levels)


async def encode(wav: bytes, executable: str = "ffmpeg") -> Clip:
    duration, levels = await asyncio.to_thread(waveform, wav)
    process = await asyncio.create_subprocess_exec(
        executable,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "wav",
        "-i",
        "pipe:0",
        "-ac",
        "1",
        "-ar",
        "48000",
        "-c:a",
        "libopus",
        "-b:a",
        "32k",
        "-f",
        "ogg",
        "pipe:1",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        data, _ = await asyncio.wait_for(process.communicate(wav), ENCODE_TIMEOUT)
        if process.returncode or not data.startswith(b"OggS"):
            msg = "Speech Opus encoding failed"
            raise RuntimeError(msg)
        return Clip(data, duration, levels)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()


class Kokoro:
    def __init__(self, command: list[str] | None = None) -> None:
        launcher = shlex.quote(str(ROOT / "speech/run.sh"))
        default = f"nix develop {shlex.quote(str(ROOT))}#speech -c {launcher}"
        self.command = command or shlex.split(os.environ.get("KOKORO_COMMAND", default))
        self.voice = os.environ.get("KOKORO_VOICE", "af_heart")
        self.speed = os.environ.get("KOKORO_SPEED", "1")
        self.encoder = os.environ.get("KOKORO_FFMPEG", "ffmpeg")
        self.process: asyncio.subprocess.Process | None = None
        self.reader: asyncio.Task[None] | None = None
        self.ready: asyncio.Future[None] | None = None
        self.pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self.lock = asyncio.Lock()
        self.serial = 0

    async def start(self) -> None:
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
                        self.ready.exception()
                    raise

    async def read(self) -> None:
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

    async def synthesize(self, text: str) -> Clip:
        await self.start()
        process = self.process
        if process is None or process.stdin is None:
            msg = "Kokoro worker is unavailable"
            raise RuntimeError(msg)
        self.serial += 1
        key = str(self.serial)
        future: asyncio.Future[dict[str, Any]] = (
            asyncio.get_running_loop().create_future()
        )
        self.pending[key] = future
        try:
            request = {
                "id": key,
                "text": text,
                "voice": self.voice,
                "speed": float(self.speed),
            }
            process.stdin.write((json.dumps(request) + "\n").encode())
            await process.stdin.drain()
            data = await asyncio.wait_for(future, TIMEOUT)
            if data.get("ok") is not True:
                msg = f"Kokoro synthesis failed: {data.get('error')}"
                raise RuntimeError(msg)
            wav = base64.b64decode(data["wav_base64"], validate=True)
            started = time.perf_counter()
            clip = await encode(wav, self.encoder)
            log.info(
                "Speech stages: worker_queue=%s synthesis=%s wav=%s "
                "opus=%.3f duration=%.3f",
                data.get("queue_secs"),
                data.get("synthesis_secs"),
                data.get("wav_encoding_secs"),
                time.perf_counter() - started,
                clip.duration,
            )
            return clip
        finally:
            self.pending.pop(key, None)

    async def stop(self) -> None:
        process, reader = self.process, self.reader
        self.process = None
        self.reader = None
        if process is not None:
            if process.stdin is not None:
                process.stdin.close()
            try:
                await asyncio.wait_for(process.wait(), ENCODE_TIMEOUT)
            except TimeoutError:
                process.kill()
                await process.wait()
        if reader is not None:
            await asyncio.gather(reader, return_exceptions=True)

    async def close(self) -> None:
        async with self.lock:
            await self.stop()
