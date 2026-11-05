import asyncio
import json
import threading
from collections.abc import Callable
from typing import cast

import pytest

from speech.worker import BusyError, Engine, Samples, Worker, respond


class FailingEngine:
    def __init__(self, entered: Callable[[], None], release: threading.Event) -> None:
        super().__init__()
        self.entered = entered
        self.release = release
        self.calls: list[str] = []

    def create(
        self, text: str, voice: str, speed: float, lang: str
    ) -> tuple[Samples, int]:
        assert voice == "af_heart"
        assert speed == 1
        assert lang == "en-us"
        self.calls.append(text)
        self.entered()
        if not self.release.wait(timeout=5):
            msg = "test did not release inference"
            raise TimeoutError(msg)
        msg = "inference unavailable"
        raise RuntimeError(msg)


async def turn() -> None:
    future = asyncio.get_running_loop().create_future()
    _ = asyncio.get_running_loop().call_soon(future.set_result, None)
    await future


def test_queue_stays_bounded_after_cancellation_and_recovers() -> None:
    """DIB-4 requires one active synthesis, three waiting, and failure recovery."""

    async def exercise() -> None:
        entered = asyncio.Event()
        release = threading.Event()
        loop = asyncio.get_running_loop()

        def notify() -> None:
            _ = loop.call_soon_threadsafe(entered.set)

        engine = FailingEngine(notify, release)
        loads: list[bool] = []

        def load() -> Engine:
            loads.append(True)
            return engine

        worker = Worker(load)
        _ = await worker.start()
        text = "the hot spring is warm. i have reserved a small corner for you."
        first = asyncio.create_task(worker.synthesize(text))
        _ = await entered.wait()
        waiting = [asyncio.create_task(worker.synthesize(text)) for _ in range(3)]
        try:
            await turn()
            with pytest.raises(BusyError):
                _ = await worker.synthesize(text)
            _ = first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            with pytest.raises(BusyError):
                _ = await worker.synthesize(text)
            assert len(engine.calls) == 1
            assert loads == [True]
        finally:
            release.set()
            results = await asyncio.gather(*waiting, return_exceptions=True)
            assert all(isinstance(result, RuntimeError) for result in results)
            await turn()
            with pytest.raises(RuntimeError, match="inference unavailable"):
                _ = await worker.synthesize(text)
            await worker.close()
        assert len(engine.calls) == 5
        with pytest.raises(RuntimeError, match="not ready"):
            _ = await worker.synthesize(text)

    asyncio.run(exercise())


def test_invalid_input_does_not_enter_inference(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """DIB-4 requires empty speech to produce no clip and errors to preserve callers."""

    async def exercise() -> None:
        release = threading.Event()
        engine = FailingEngine(lambda: None, release)
        worker = Worker(lambda: engine)
        _ = await worker.start()
        try:
            for line in (
                '{"id":"empty","text":"  "}',
                '{"id":"speed","text":"hello","speed":0}',
                '{"id":"nan","text":"hello","speed":NaN}',
                '{"id":"type","text":5}',
                "[]",
                "not json",
            ):
                await respond(worker, line)
            assert not engine.calls
        finally:
            await worker.close()

    asyncio.run(exercise())
    responses = [
        cast("dict[str, object]", json.loads(s))
        for s in capsys.readouterr().out.splitlines()
    ]
    assert len(responses) == 6
    assert all(response["error"] == "invalid_request" for response in responses)
    assert all(response["ok"] is False for response in responses)


def test_protocol_failure_does_not_leak_text(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """DIB-4 requires inference failures not to retain or duplicate speech."""

    async def exercise() -> None:
        release = threading.Event()
        release.set()
        engine = FailingEngine(lambda: None, release)
        worker = Worker(lambda: engine)
        _ = await worker.start()
        try:
            await respond(worker, '{"id":1,"text":"i am having a small nap."}')
            await respond(worker, '{"id":2,"text":"the water is very warm."}')
        finally:
            await worker.close()

    asyncio.run(exercise())
    assert [json.loads(s) for s in capsys.readouterr().out.splitlines()] == [
        {"id": 1, "ok": False, "error": "synthesis_failed"},
        {"id": 2, "ok": False, "error": "synthesis_failed"},
    ]
