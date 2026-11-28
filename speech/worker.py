import argparse
import asyncio
import base64
import importlib
import io
import json
import logging
import math
import sys
import time
import wave
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol, cast


class Samples(Protocol):
    def __len__(self) -> int: ...
    def clip(self, minimum: float, maximum: float) -> "Samples": ...
    def __mul__(self, value: int) -> "Samples": ...
    def astype(self, dtype: str) -> "Samples": ...
    def tobytes(self) -> bytes: ...


class Engine(Protocol):
    def create(
        self, text: str, voice: str, speed: float, lang: str
    ) -> tuple[Samples, int]: ...


class KokoroFactory(Protocol):
    def from_session(self, session: object, voices_path: str) -> Engine: ...


class KokoroModule(Protocol):
    Kokoro: KokoroFactory


class SessionOptions(Protocol):
    intra_op_num_threads: int
    inter_op_num_threads: int


class SessionFactory(Protocol):
    def __call__(
        self, path: str, sess_options: SessionOptions, providers: list[str]
    ) -> object: ...


class Runtime(Protocol):
    SessionOptions: Callable[[], SessionOptions]
    InferenceSession: SessionFactory


def load_engine(assets: Path, threads: int) -> Engine:
    runtime = cast("Runtime", cast("object", importlib.import_module("onnxruntime")))
    kokoro = cast(
        "KokoroModule", cast("object", importlib.import_module("kokoro_onnx"))
    )
    options = runtime.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = runtime.InferenceSession(
        str(assets / "kokoro-v1.0.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    return kokoro.Kokoro.from_session(session, str(assets / "voices-v1.0.bin"))


LOGGER = logging.getLogger(__name__)
MAX_TEXT = 4000
MAX_THREADS = 8
MIN_SPEED = 0.5
MAX_SPEED = 2
MAX_PENDING = 4


class BusyError(Exception):
    pass


class Worker:
    def __init__(self, loader: Callable[[], Engine]) -> None:
        self._loader = loader
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._engine: Engine | None = None
        self._pending = 0
        self._closed = False

    async def start(self) -> float:
        started = time.perf_counter()
        loop = asyncio.get_running_loop()
        self._engine = await loop.run_in_executor(self._executor, self._loader)
        return time.perf_counter() - started

    def _synthesize(self, text: str, voice: str, speed: float) -> dict[str, object]:
        if self._engine is None:
            msg = "worker is not ready"
            raise RuntimeError(msg)
        started = time.perf_counter()
        samples, rate = self._engine.create(
            text, voice=voice, speed=speed, lang="en-us"
        )
        synthesis = time.perf_counter() - started
        pcm = (samples.clip(-1, 1) * 32767).astype("<i2").tobytes()
        output = io.BytesIO()
        with wave.open(output, "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(rate)
            audio.writeframes(pcm)
        return {
            "wav_base64": base64.b64encode(output.getvalue()).decode("ascii"),
            "sample_rate": rate,
            "duration_secs": len(samples) / rate,
            "synthesis_secs": synthesis,
            "wav_encoding_secs": time.perf_counter() - started - synthesis,
        }

    async def synthesize(
        self, text: str, voice: str = "af_heart", speed: float = 1
    ) -> dict[str, object]:
        if self._closed or self._engine is None:
            msg = "worker is not ready"
            raise RuntimeError(msg)
        if not text.strip() or len(text) > MAX_TEXT:
            msg = "text must contain 1 to 4000 characters"
            raise ValueError(msg)
        if not math.isfinite(speed) or not MIN_SPEED <= speed <= MAX_SPEED:
            msg = "speed must be between 0.5 and 2"
            raise ValueError(msg)
        if self._pending >= MAX_PENDING:
            raise BusyError
        self._pending += 1
        queued = time.perf_counter()
        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(
            self._executor, self._timed_synthesize, text, voice, speed, queued
        )
        future.add_done_callback(self._finished)
        return await asyncio.shield(future)

    def _finished(self, future: asyncio.Future[dict[str, object]]) -> None:
        self._pending -= 1
        if not future.cancelled():
            future.exception()

    def _timed_synthesize(
        self, text: str, voice: str, speed: float, queued: float
    ) -> dict[str, object]:
        queue_secs = time.perf_counter() - queued
        result = self._synthesize(text, voice, speed)
        result["queue_secs"] = queue_secs
        return result

    async def close(self) -> None:
        self._closed = True
        await asyncio.to_thread(self._executor.shutdown, wait=True)
        self._engine = None


def emit(message: dict[str, object]) -> None:
    line = json.dumps(message) + "\n"
    sys.stdout.write(line)
    sys.stdout.flush()


def parse_request(line: str) -> tuple[str | int, str, str, float]:
    raw: object = json.loads(line)
    if not isinstance(raw, dict):
        raise TypeError
    request = cast("dict[str, object]", raw)
    candidate = request.get("id")
    if not isinstance(candidate, (str, int)) or isinstance(candidate, bool):
        raise TypeError
    text = request.get("text")
    voice = request.get("voice", "af_heart")
    speed = request.get("speed", 1)
    if (
        not isinstance(text, str)
        or not isinstance(voice, str)
        or not isinstance(speed, (int, float))
        or isinstance(speed, bool)
    ):
        raise TypeError
    return candidate, text, voice, speed


async def respond(worker: Worker, line: str) -> None:
    request_id: str | int | None = None
    try:
        request_id, text, voice, speed = parse_request(line)
        result = await worker.synthesize(text, voice, speed)
        emit({"id": request_id, "ok": True, **result})
    except BusyError:
        emit({"id": request_id, "ok": False, "error": "busy"})
    except (ValueError, TypeError):
        emit({"id": request_id, "ok": False, "error": "invalid_request"})
    except Exception:
        LOGGER.exception("speech synthesis failed")
        emit({"id": request_id, "ok": False, "error": "synthesis_failed"})


async def serve(assets: Path, threads: int) -> None:
    worker = Worker(lambda: load_engine(assets, threads))
    try:
        startup = await worker.start()
        emit(
            {"ready": True, "startup_secs": startup, "provider": "CPUExecutionProvider"}
        )
        pending: set[asyncio.Task[None]] = set()
        while line := await asyncio.to_thread(sys.stdin.readline, 32768):
            task = asyncio.create_task(respond(worker, line))
            pending.add(task)
            task.add_done_callback(pending.discard)
        if pending:
            await asyncio.gather(*pending)
    finally:
        await worker.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--assets", type=Path, default=Path.home() / ".local/share/kokoro"
    )
    parser.add_argument(
        "--threads", type=int, default=2, choices=range(1, MAX_THREADS + 1)
    )
    args = parser.parse_args()
    asyncio.run(serve(args.assets, args.threads))


if __name__ == "__main__":
    main()
