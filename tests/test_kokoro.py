"""DIB-4 and DIB-7: persistent real worker protocol and in-memory native encoding."""

import asyncio
import json
import sys
from pathlib import Path

import pytest

from friendbot import kokoro as kokoro_module
from friendbot.kokoro import Kokoro, encode, waveform
from friendbot.speech import Clip

FIXTURE = Path(__file__).parent / "fixtures/kokoro-warm-water.wav"


def test_actual_kokoro_pcm_becomes_opus_with_measured_waveform() -> None:
    wav = FIXTURE.read_bytes()
    duration, levels = waveform(wav)
    clip = asyncio.run(encode(wav))
    assert clip.data.startswith(b"OggS")

    async def probe() -> dict[str, object]:
        process = await asyncio.create_subprocess_exec(
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_name,sample_rate,channels",
            "-of",
            "json",
            "pipe:0",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
        )
        output, _ = await process.communicate(clip.data)
        assert process.returncode == 0
        return json.loads(output)["streams"][0]

    stream = asyncio.run(probe())
    assert stream == {"codec_name": "opus", "sample_rate": "48000", "channels": 1}
    assert clip.duration == duration
    assert clip.waveform == levels
    assert duration > 0
    assert len(levels) == 256
    assert max(levels) == 255
    assert min(levels) < max(levels)


def test_encoder_failure_leaves_no_running_process() -> None:
    with pytest.raises(RuntimeError, match="encoding failed"):
        asyncio.run(encode(FIXTURE.read_bytes(), sys.executable))


def test_persistent_protocol_correlates_out_of_order_responses(tmp_path: Path) -> None:
    script = tmp_path / "worker.py"
    script.write_text(
        "import base64,json,sys\n"
        "wav=base64.b64encode(open(sys.argv[1],'rb').read()).decode()\n"
        "print(json.dumps({'ready':True}),flush=True)\n"
        "first=json.loads(sys.stdin.readline())\n"
        "second=json.loads(sys.stdin.readline())\n"
        "print(json.dumps({'id':second['id'],'ok':False,'error':'busy'}),flush=True)\n"
        "print(json.dumps({'id':first['id'],'ok':True,'wav_base64':wav}),flush=True)\n"
        "for line in sys.stdin:\n"
        " request=json.loads(line)\n"
        " response={'id':request['id'],'ok':True,'wav_base64':wav}\n"
        " print(json.dumps(response),flush=True)\n"
    )

    async def run() -> None:
        worker = Kokoro([sys.executable, str(script), str(FIXTURE)])
        try:
            await worker.start()
            process = worker.process
            assert process is not None
            results = await asyncio.gather(
                worker.synthesize("warm water."),
                worker.synthesize("warm water."),
                return_exceptions=True,
            )
            assert isinstance(results[0], Clip)
            assert isinstance(results[1], RuntimeError)
            assert "busy" in str(results[1])
            again = await worker.synthesize("warm water.")
            assert again.duration == results[0].duration
            assert worker.process is process
            assert not worker.pending
        finally:
            await worker.close()
        assert process.returncode == 0

    asyncio.run(run())


def test_worker_failure_before_ready_preserves_caller_control(tmp_path: Path) -> None:
    script = tmp_path / "worker.py"
    script.write_text("raise SystemExit(1)\n")

    async def run() -> None:
        worker = Kokoro([sys.executable, str(script)])
        try:
            with pytest.raises(RuntimeError, match="worker stopped"):
                await worker.synthesize("warm water.")
        finally:
            await worker.close()
        assert not worker.pending
        assert worker.process is None

    asyncio.run(run())


def test_cancellation_cleans_pending_request_and_closes_worker(tmp_path: Path) -> None:
    script = tmp_path / "worker.py"
    script.write_text(
        "import json,sys\n"
        "print(json.dumps({'ready':True}),flush=True)\n"
        "for line in sys.stdin: pass\n"
    )

    async def run() -> None:
        worker = Kokoro([sys.executable, str(script)])
        await worker.start()
        task = asyncio.create_task(worker.synthesize("warm water."))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not worker.pending
        await worker.close()
        assert worker.process is None

    asyncio.run(run())


def test_startup_timeout_closes_worker_without_replaying(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = tmp_path / "worker.py"
    script.write_text("import sys\nfor line in sys.stdin: pass\n")
    monkeypatch.setattr(kokoro_module, "TIMEOUT", 0)

    async def run() -> None:
        worker = Kokoro([sys.executable, str(script)])
        with pytest.raises(TimeoutError):
            await worker.synthesize("warm water.")
        assert worker.process is None
        assert worker.reader is None
        assert not worker.pending
        await worker.close()

    asyncio.run(run())
