import asyncio
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web

from tests.persona_model_replay import SEED, TEMPERATURE, local_url, replay_case


def test_model_replay_uses_local_model_and_records_inputs_and_outputs() -> None:
    async def run() -> None:
        seen: list[dict[str, Any]] = []

        async def handler(request: web.Request) -> web.Response:
            seen.append(await request.json())
            return web.json_response(
                {
                    "model": "scripted-test-server",
                    "choices": [{"message": {"content": "The orange is here."}}],
                }
            )

        app = web.Application()
        _ = app.router.add_post("/v1/chat/completions", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        url = f"http://127.0.0.1:{runner.addresses[0][1]}"
        try:
            result = await replay_case(url, "gift", "i gave you a tiny umbrella")
        finally:
            await runner.cleanup()
        assert seen
        assert seen[0]["seed"] == SEED
        assert seen[0]["temperature"] == TEMPERATURE
        assert seen[0]["messages"][0]["role"] == "system"
        assert seen[0]["messages"][-1]["content"] == "i gave you a tiny umbrella"
        assert result["input"] == "i gave you a tiny umbrella"
        assert result["exchanges"][0]["raw"] == "The orange is here."
        assert result["exchanges"][0]["model"] == "scripted-test-server"
        assert result["final"] == "the orange is here."

    asyncio.run(run())


def test_model_replay_rejects_nonlocal_or_credential_urls() -> None:
    for url in (
        "https://example.com",
        "http://192.0.2.1:8080",
        "http://user:pw@127.0.0.1:8080",
    ):
        with pytest.raises(ValueError, match="loopback"):
            _ = local_url(url)
    assert local_url("http://127.0.0.1:8080/") == "http://127.0.0.1:8080"


@pytest.mark.parametrize("status", [302, 503])
def test_model_replay_reports_server_failure(status: int) -> None:
    async def run() -> None:
        async def handler(_request: web.Request) -> web.Response:
            return web.Response(
                status=status, headers={"Location": "http://example.com"}
            )

        app = web.Application()
        _ = app.router.add_post("/v1/chat/completions", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        url = f"http://127.0.0.1:{runner.addresses[0][1]}"
        try:
            with pytest.raises(RuntimeError, match=str(status)):
                _ = await replay_case(url, "ordinary", "hello capy")
        finally:
            await runner.cleanup()

    asyncio.run(run())


async def current_revision(git: str, root: Path) -> str:
    git_process = await asyncio.create_subprocess_exec(
        git,
        "rev-parse",
        "HEAD",
        cwd=root,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    revision_output, revision_error = await git_process.communicate()
    assert git_process.returncode == 0, revision_error.decode()
    return revision_output.decode().strip()


async def serve_model() -> tuple[web.AppRunner, str]:
    async def handler(_request: web.Request) -> web.Response:
        return web.json_response(
            {
                "model": "scripted-test-server",
                "choices": [{"message": {"content": "The orange is here."}}],
            }
        )

    app = web.Application()
    _ = app.router.add_post("/v1/chat/completions", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    url = f"http://127.0.0.1:{runner.addresses[0][1]}"
    return runner, url


def test_model_comparison_writes_both_input_output_records(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parent.parent
    git = shutil.which("git")
    assert git is not None
    output = tmp_path / "comparison"

    async def run() -> None:
        revision = await current_revision(git, root)
        runner, url = await serve_model()
        try:
            process = await asyncio.create_subprocess_exec(
                str(root / "scripts/compare-persona-model"),
                revision,
                str(output),
                url,
                cwd=root,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _stdout, stderr = await process.communicate()
        finally:
            await runner.cleanup()
        assert process.returncode in (0, 1), stderr.decode()
        metadata = json.loads((output / "metadata.json").read_text())
        assert metadata["baseline_commit"] == revision
        assert metadata["candidate_head"] == revision
        assert isinstance(metadata["candidate_dirty"], bool)
        baseline = json.loads((output / "baseline.json").read_text())
        candidate = json.loads((output / "candidate.json").read_text())
        assert len(baseline) == len(candidate) == 24
        assert candidate[0]["exchanges"][0]["model"] == "scripted-test-server"
        assert candidate[0]["exchanges"][0]["raw"] == "The orange is here."
        assert candidate[0]["final"] == "the orange is here."

    asyncio.run(run())
