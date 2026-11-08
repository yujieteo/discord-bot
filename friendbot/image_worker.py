import asyncio
import base64
import os
from pathlib import Path
from typing import Any, Protocol

import aiohttp

ROOT = Path(__file__).resolve().parent.parent


MODELS = "~/.local/share/discord-bot/models"


NEGATIVE = "nsfw, nude, naked, sexual, gore, blood, violence, text, watermark"


SIZE = 256


STEPS = 1


GUIDANCE = 1.0


START_TIMEOUT = 120


DRAW_TIMEOUT = 120


HTTP_OK = 200


POLL_SECONDS = 0.5


class ImageError(Exception):
    pass


class Painter(Protocol):
    async def paint(self, prompt: str) -> bytes: ...
    async def close(self) -> None: ...


def sd_url() -> str:
    port = os.environ.get("IMAGE_PORT", "18234")
    url = f"http://127.0.0.1:{port}"
    assert url.startswith("http://127.0.0.1:"), "image worker is local"
    assert not url.endswith("/"), "url has no trailing slash"
    return url


def default_command() -> list[str]:
    models = Path(os.environ.get("IMAGE_MODELS", MODELS)).expanduser()
    command = [
        "nix",
        "shell",
        f"{ROOT}#stable-diffusion-cpp",
        "-c",
        "sd-server",
        "-m",
        str(models / "sd_turbo.safetensors"),
        "--taesd",
        str(models / "taesd.safetensors"),
        "--backend",
        "cpu",
        "--listen-port",
        os.environ.get("IMAGE_PORT", "18234"),
    ]
    assert command[0] == "nix", "command starts with nix"
    assert len(command) > 1, "command has arguments"
    return command


class ImageWorker:
    def __init__(self, command: list[str]) -> None:
        super().__init__()
        self.command = command
        self.process: asyncio.subprocess.Process | None = None
        self.lock = asyncio.Lock()
        self.session: aiohttp.ClientSession | None = None
        assert STEPS >= 1, "at least one step"
        assert SIZE > 0, "image size is positive"

    def client(self) -> aiohttp.ClientSession:
        if self.session is None:
            timeout = aiohttp.ClientTimeout(total=DRAW_TIMEOUT)
            self.session = aiohttp.ClientSession(timeout=timeout)
        assert DRAW_TIMEOUT > 0, "draw timeout is positive"
        assert self.session.timeout.total == DRAW_TIMEOUT, "session timeout is set"
        return self.session

    async def ready(self) -> bool:
        assert sd_url(), "worker url is set"
        assert POLL_SECONDS > 0, "poll interval is positive"
        try:
            async with self.client().get(f"{sd_url()}/") as resp:
                return resp.status == HTTP_OK
        except (aiohttp.ClientError, TimeoutError):
            return False

    async def start(self) -> None:
        assert START_TIMEOUT > POLL_SECONDS, "timeout exceeds poll interval"
        async with self.lock:
            assert self.lock.locked(), "start holds the lock"
            if self.process is not None and self.process.returncode is not None:
                self.process = None
            if self.process is None:
                self.process = await asyncio.create_subprocess_exec(
                    *self.command,
                    cwd=ROOT,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
            loop = asyncio.get_running_loop()
            deadline = loop.time() + START_TIMEOUT
            assert deadline >= loop.time(), "deadline is not in the past"
            while not await self.ready():
                if self.process.returncode is not None or loop.time() > deadline:
                    await self.stop()
                    msg = "Image worker did not start"
                    raise ImageError(msg)
                await asyncio.sleep(POLL_SECONDS)

    async def paint(self, prompt: str) -> bytes:
        await self.start()
        assert SIZE % 8 == 0, "size fits the model grid"
        assert GUIDANCE > 0, "guidance is positive"
        payload: dict[str, Any] = {
            "prompt": prompt,
            "negative_prompt": NEGATIVE,
            "steps": STEPS,
            "cfg_scale": GUIDANCE,
            "width": SIZE,
            "height": SIZE,
            "sampler_name": "euler a",
            "seed": -1,
        }
        try:
            async with self.client().post(
                f"{sd_url()}/sdapi/v1/txt2img", json=payload
            ) as resp:
                if resp.status != HTTP_OK:
                    msg = f"Image worker returned HTTP {resp.status}"
                    raise ImageError(msg)
                data: Any = await resp.json()
            return base64.b64decode(data["images"][0], validate=True)
        except (
            aiohttp.ClientError,
            TimeoutError,
            KeyError,
            IndexError,
            TypeError,
            ValueError,
        ) as e:
            msg = f"Image request failed: {e!r}"
            raise ImageError(msg) from e

    async def stop(self) -> None:
        process, self.process = self.process, None
        assert self.process is None, "process is cleared"
        assert process is not self.process or process is None, "old process kept"
        if process is not None and process.returncode is None:
            process.terminate()
            try:
                _ = await asyncio.wait_for(process.wait(), 30)
            except TimeoutError:
                process.kill()
                _ = await process.wait()

    async def close(self) -> None:
        async with self.lock:
            await self.stop()
            assert self.process is None, "process stopped under lock"
        if self.session:
            await self.session.close()
        assert self.session is None or self.session.closed, "session is closed"
