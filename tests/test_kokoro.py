"""DIB-4 and DIB-7: persistent real worker protocol and in-memory native encoding."""

import asyncio
import json
import math
import statistics
import sys
import tempfile
from array import array
from pathlib import Path

import pytest

from friendbot import kokoro as kokoro_module
from friendbot.kokoro import Kokoro, encode, waveform
from friendbot.personas import Voice
from friendbot.speech import Clip, Part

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
        _ = asyncio.run(encode(FIXTURE.read_bytes(), sys.executable))


def test_persistent_protocol_correlates_out_of_order_responses(tmp_path: Path) -> None:
    script = tmp_path / "worker.py"
    _ = script.write_text(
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
    _ = script.write_text("raise SystemExit(1)\n")

    async def run() -> None:
        worker = Kokoro([sys.executable, str(script)])
        try:
            with pytest.raises(RuntimeError, match="worker stopped"):
                _ = await worker.synthesize("warm water.")
        finally:
            await worker.close()
        assert not worker.pending
        assert worker.process is None

    asyncio.run(run())


def test_cancellation_cleans_pending_request_and_closes_worker(tmp_path: Path) -> None:
    script = tmp_path / "worker.py"
    _ = script.write_text(
        "import json,sys\n"
        "print(json.dumps({'ready':True}),flush=True)\n"
        "for line in sys.stdin: pass\n"
    )

    async def run() -> None:
        worker = Kokoro([sys.executable, str(script)])
        await worker.start()
        task = asyncio.create_task(worker.synthesize("warm water."))
        await asyncio.sleep(0)
        _ = task.cancel()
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
    _ = script.write_text("import sys\nfor line in sys.stdin: pass\n")
    monkeypatch.setattr(kokoro_module, "TIMEOUT", 0)

    async def run() -> None:
        worker = Kokoro([sys.executable, str(script)])
        with pytest.raises(TimeoutError):
            _ = await worker.synthesize("warm water.")
        assert worker.process is None
        assert worker.reader is None
        assert not worker.pending
        await worker.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    "semitones",
    [12, float(kokoro_module.DEFAULT_PITCH)],
    ids=["chipmunk", "old-capybara-default"],
)
def test_pitch_shift_preserves_duration_and_word_timing(semitones: float) -> None:
    original = FIXTURE.read_bytes()
    shifted = asyncio.run(kokoro_module.pitch_audio(original, semitones))
    rate, before = kokoro_module.pcm(original)
    after_rate, after = kokoro_module.pcm(shifted)
    assert rate == after_rate
    assert len(before) == len(after)
    assert before != after

    def centroid(raw: bytes) -> float:
        samples = array("h", raw)
        energy = sum(value * value for value in samples)
        return (
            sum(index * value * value for index, value in enumerate(samples)) / energy
        )

    assert abs(centroid(before) - centroid(after)) < len(before) / 2 * 0.1

    def fundamental(raw: bytes) -> float:
        samples = array("h", raw)[::4]
        sample_rate = rate / 4
        width = round(sample_rate * 0.04)
        hop = round(sample_rate * 0.02)
        values: list[float] = []
        for start in range(0, len(samples) - width, hop):
            frame = samples[start : start + width]
            mean = sum(frame) / width
            centered = [value - mean for value in frame]
            if sum(value * value for value in centered) / width < 300**2:
                continue
            scores: dict[int, float] = {}
            for lag in range(round(sample_rate / 600), round(sample_rate / 60)):
                left, right = centered[:-lag], centered[lag:]
                norm = (
                    math.sqrt(sum(v * v for v in left) * sum(v * v for v in right)) or 1
                )
                scores[lag] = (
                    sum(a * b for a, b in zip(left, right, strict=True)) / norm
                )
            peak = max(scores.values())
            peaks = [
                lag
                for lag in range(min(scores) + 1, max(scores))
                if scores[lag] >= max(0.65, peak * 0.9)
                and scores[lag] > scores[lag - 1]
                and scores[lag] >= scores[lag + 1]
            ]
            if peaks:
                values.append(sample_rate / min(peaks))
        return statistics.median(values)

    expected_ratio = 2 ** (semitones / 12)
    measured_ratio = fundamental(after) / fundamental(before)
    assert expected_ratio * 0.9 < measured_ratio < expected_ratio * 1.1


def test_two_voices_use_one_ordered_clip_at_role_speeds(tmp_path: Path) -> None:
    script = tmp_path / "worker.py"
    requests = tmp_path / "requests.jsonl"
    _ = script.write_text(
        "import base64,json,sys\n"
        "wav=base64.b64encode(open(sys.argv[1],'rb').read()).decode()\n"
        "print(json.dumps({'ready':True}),flush=True)\n"
        "for line in sys.stdin:\n"
        " request=json.loads(line)\n"
        " with open(sys.argv[2],'a') as log: log.write(line)\n"
        " response={'id':request['id'],'ok':True,'wav_base64':wav}\n"
        " print(json.dumps(response),flush=True)\n"
    )

    async def run() -> None:
        worker = Kokoro([sys.executable, str(script), str(FIXTURE), str(requests)])
        try:
            clip = await worker.synthesize(
                (
                    Part(narrator=True, text="stares at the orange."),
                    Part(narrator=False, text="the orange has hired a lawyer."),
                    Part(narrator=True, text="looks away."),
                )
            )
            expected_duration, _ = waveform(FIXTURE.read_bytes())
            assert clip.duration == expected_duration * 3
        finally:
            await worker.close()
        data = [json.loads(line) for line in requests.read_text().splitlines()]
        old = kokoro_module.DEFAULT_VOICE
        assert [item["voice"] for item in data] == ["af_heart", old, "af_heart"]
        slow = float(kokoro_module.DEFAULT_SPEED)
        assert [item["speed"] for item in data] == [1, slow, 1]
        assert [item["text"] for item in data] == [
            "stares at the orange.",
            "the orange has hired a lawyer.",
            "looks away.",
        ]

    asyncio.run(run())


def test_cancelled_pitch_processing_terminates_and_drains_its_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run() -> None:
        original = asyncio.create_subprocess_exec
        started = asyncio.Event()
        processes: list[asyncio.subprocess.Process] = []

        async def spawn(*args: object, **kwargs: object) -> asyncio.subprocess.Process:
            del args, kwargs
            script = (
                "import sys\n"
                "data=sys.stdin.buffer.read()\n"
                "while True:\n"
                " sys.stdout.buffer.write(data)\n"
                " sys.stdout.buffer.flush()\n"
            )
            process = await original(
                sys.executable,
                "-c",
                script,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            processes.append(process)
            started.set()
            return process

        monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
        task = asyncio.create_task(kokoro_module.pitch_audio(FIXTURE.read_bytes(), 12))
        _ = await started.wait()
        _ = task.cancel()
        with pytest.raises(asyncio.CancelledError):
            _ = await asyncio.wait_for(task, 5)
        assert processes[0].returncode is not None
        assert processes[0].stdout is not None
        assert await processes[0].stdout.read() == b""

    asyncio.run(run())


def test_persona_voice_replaces_capybara_voice_only() -> None:
    requests = Path(tempfile.mkdtemp()) / "requests.jsonl"
    script = Path(requests.parent) / "worker.py"
    _ = script.write_text(
        "import base64,json,sys\n"
        "wav=base64.b64encode(open(sys.argv[1],'rb').read()).decode()\n"
        "print(json.dumps({'ready':True}),flush=True)\n"
        "for line in sys.stdin:\n"
        " request=json.loads(line)\n"
        " with open(sys.argv[2],'a') as log: log.write(line)\n"
        " response={'id':request['id'],'ok':True,'wav_base64':wav}\n"
        " print(json.dumps(response),flush=True)\n"
    )

    async def run() -> None:
        worker = Kokoro([sys.executable, str(script), str(FIXTURE), str(requests)])
        try:
            _ = await worker.synthesize(
                (
                    Part(narrator=True, text="blinks."),
                    Part(narrator=False, text="eep!"),
                ),
                Voice("af_sky", 14, 1.1),
            )
        finally:
            await worker.close()
        data = [json.loads(line) for line in requests.read_text().splitlines()]
        assert [item["voice"] for item in data] == ["af_heart", "af_sky"]
        assert [item["speed"] for item in data] == [1, 1.1]

    asyncio.run(run())
