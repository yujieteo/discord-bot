import argparse
import asyncio
import base64
import importlib
import io
import json
import logging
import math
import re
import sys
import time
import wave
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


def load_engine(assets: Path, threads: int) -> Any:
    runtime = importlib.import_module("onnxruntime")
    kokoro = importlib.import_module("kokoro_onnx")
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
MAX_LINE = 32768
MAX_THREADS = 8
MIN_SPEED = 0.5
MAX_SPEED = 2
MAX_PENDING = 4
REQUEST_ID_PATTERN = re.compile(r'"id"\s*:\s*(?:"([^"\\]*)"|(-?\d+))')
LANG_PATTERN = re.compile(r"^[a-zA-Z]{2,3}(?:-[a-zA-Z0-9]{2,8})?$")
VOICE_LANG_BY_PREFIX: dict[str, str] = {
    "a": "en-us",
    "b": "en-gb",
    "e": "es",
    "f": "fr-fr",
    "h": "hi",
    "i": "it",
    "j": "ja",
    "p": "pt-br",
    "z": "cmn",
}


def lang_for_voice(voice: str, explicit_lang: str | None = None) -> str:
    """Resolve kokoro-onnx language code from explicit lang or voice prefix."""
    if explicit_lang:
        cleaned = explicit_lang.strip().lower()
        if LANG_PATTERN.fullmatch(cleaned):
            return cleaned
    if len(voice) >= 2 and voice[0].lower() in VOICE_LANG_BY_PREFIX:
        return VOICE_LANG_BY_PREFIX[voice[0].lower()]
    return "en-us"


class BusyError(Exception):
    pass


class Worker:
    def __init__(self, loader: Callable[[], Any]) -> None:
        self._loader = loader
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._engine: Any = None
        self._pending = 0
        self._closed = False

    async def start(self) -> float:
        started = time.perf_counter()
        loop = asyncio.get_running_loop()
        self._engine = await loop.run_in_executor(self._executor, self._loader)
        return time.perf_counter() - started

    def _synthesize(
        self, text: str, voice: str, speed: float, lang: str | None = None
    ) -> dict[str, object]:
        if self._engine is None:
            msg = "worker is not ready"
            raise RuntimeError(msg)
        resolved_lang = lang_for_voice(voice, lang)
        started = time.perf_counter()
        try:
            samples, rate = self._engine.create(
                text, voice=voice, speed=speed, lang=resolved_lang
            )
        except Exception:
            if resolved_lang == "en-us":
                raise
            LOGGER.warning(
                "Kokoro lang=%s failed for voice=%s; retrying with en-us",
                resolved_lang,
                voice,
            )
            resolved_lang = "en-us"
            samples, rate = self._engine.create(
                text, voice=voice, speed=speed, lang=resolved_lang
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
            "lang": resolved_lang,
            "duration_secs": len(samples) / rate,
            "synthesis_secs": synthesis,
            "wav_encoding_secs": time.perf_counter() - started - synthesis,
        }

    async def synthesize(
        self,
        text: str,
        voice: str = "af_heart",
        speed: float = 1,
        lang: str | None = None,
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
            self._executor, self._timed_synthesize, text, voice, speed, lang, queued
        )
        future.add_done_callback(self._finished)
        return await asyncio.shield(future)

    def _finished(self, future: asyncio.Future[dict[str, object]]) -> None:
        self._pending -= 1
        if not future.cancelled():
            future.exception()

    def _timed_synthesize(
        self,
        text: str,
        voice: str,
        speed: float,
        lang: str | None,
        queued: float,
    ) -> dict[str, object]:
        queue_secs = time.perf_counter() - queued
        result = self._synthesize(text, voice, speed, lang)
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


def parse_request(line: str) -> tuple[str | int, str, str, float, str | None]:
    raw: Any = json.loads(line)
    if not isinstance(raw, dict):
        raise TypeError
    candidate = raw.get("id")
    if not isinstance(candidate, (str, int)) or isinstance(candidate, bool):
        raise TypeError
    text = raw.get("text")
    voice = raw.get("voice", "af_heart")
    speed = raw.get("speed", 1)
    lang = raw.get("lang")
    if (
        not isinstance(text, str)
        or not isinstance(voice, str)
        or not isinstance(speed, (int, float))
        or isinstance(speed, bool)
        or (lang is not None and not isinstance(lang, str))
    ):
        raise TypeError
    return candidate, text, voice, speed, lang


async def respond(worker: Worker, line: str) -> None:
    request_id: str | int | None = None
    try:
        request_id, text, voice, speed, lang = parse_request(line)
        result = await worker.synthesize(text, voice, speed, lang)
        emit({"id": request_id, "ok": True, **result})
    except BusyError:
        emit({"id": request_id, "ok": False, "error": "busy"})
    except (ValueError, TypeError):
        emit({"id": request_id, "ok": False, "error": "invalid_request"})
    except Exception:
        LOGGER.exception("speech synthesis failed")
        emit({"id": request_id, "ok": False, "error": "synthesis_failed"})


def extract_request_id(prefix: str) -> str | int | None:
    match = REQUEST_ID_PATTERN.search(prefix)
    if match is None:
        return None
    if match.group(1) is not None:
        return match.group(1)
    return int(match.group(2))


def read_request_line(
    stream: Any, max_chars: int = MAX_LINE
) -> tuple[str | None, bool]:
    chunk: str = stream.readline(max_chars + 1)
    if not chunk:
        return None, False
    if chunk.endswith("\n"):
        return chunk, len(chunk) > max_chars
    while True:
        rest: str = stream.readline(max_chars)
        if not rest or rest.endswith("\n"):
            break
    return chunk, True


async def serve(assets: Path, threads: int) -> None:
    worker = Worker(lambda: load_engine(assets, threads))
    try:
        startup = await worker.start()
        emit(
            {"ready": True, "startup_secs": startup, "provider": "CPUExecutionProvider"}
        )
        pending: set[asyncio.Task[None]] = set()
        while True:
            line, oversize = await asyncio.to_thread(read_request_line, sys.stdin)
            if line is None:
                break
            if oversize:
                emit(
                    {
                        "id": extract_request_id(line),
                        "ok": False,
                        "error": "request_too_large",
                    }
                )
                continue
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
        "--threads", type=int, default=4, choices=range(1, MAX_THREADS + 1)
    )
    args = parser.parse_args()
    asyncio.run(serve(args.assets, args.threads))


if __name__ == "__main__":
    main()
