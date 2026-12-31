import asyncio
import base64
import contextlib
import logging
import os
import shutil
from collections import deque
from pathlib import Path
from typing import Any, Protocol

import aiohttp

from friendbot import config
from friendbot.speculate import (
    current_priority,
    default_governor,
    kill_process_group,
)

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent.parent
MODELS = config.DEFAULT_IMAGE_MODELS
NEGATIVE = "nsfw, nude, naked, sexual, gore, blood, violence, text, watermark"
SIZE = config.DEFAULT_IMAGE_SIZE
STEPS = config.DEFAULT_IMAGE_STEPS
SUPER_SIZE = config.DEFAULT_IMAGE_SUPER_SIZE
SUPER_STEPS = config.DEFAULT_IMAGE_SUPER_STEPS
GUIDANCE = 1.0
START_TIMEOUT = 120
DRAW_TIMEOUT = 120
HTTP_OK = 200
POLL_SECONDS = 0.5
MODEL_FILES: tuple[str, str] = ("sd_turbo.safetensors", "taesd.safetensors")


class ImageError(Exception):
    pass


class Painter(Protocol):
    async def paint(self, prompt: str) -> bytes: ...
    async def close(self) -> None: ...


def sd_url() -> str:
    override = config.image_url()
    if override:
        return override
    return f"http://127.0.0.1:{config.image_port()}"


def find_sd_server_bin() -> str | None:
    override = config.image_server_bin()
    if override:
        candidate = Path(override).expanduser()
        if candidate.is_file():
            return str(candidate)
        found = shutil.which(override)
        if found is not None:
            return found
    on_path = shutil.which("sd-server")
    if on_path is not None:
        return on_path
    for location in (
        Path("~/.local/bin/sd-server").expanduser(),
        Path("/usr/local/bin/sd-server"),
    ):
        if location.is_file() and os.access(location, os.X_OK):
            return str(location)
    return None


def local_models_present(models_dir: Path | None = None) -> bool:
    base = models_dir if models_dir is not None else config.image_models_dir()
    return all((base / name).is_file() for name in MODEL_FILES)


def local_sd_configured() -> bool:
    if config.image_url():
        return True
    if os.environ.get("IMAGE_COMMAND", "").strip():
        return True
    if not local_models_present():
        return False
    return find_sd_server_bin() is not None or shutil.which("nix") is not None


def _sd_server_args(models: Path) -> list[str]:
    args = [
        "-m",
        str(models / MODEL_FILES[0]),
        "--taesd",
        str(models / MODEL_FILES[1]),
        "--backend",
        "cpu",
        "--listen-port",
        config.image_port(),
    ]
    threads = config.image_threads()
    if threads is not None:
        args.extend(["--threads", str(threads)])
    return args


def default_command() -> list[str]:
    models = config.image_models_dir()
    args = _sd_server_args(models)
    sd_bin = find_sd_server_bin()
    if sd_bin is not None:
        return [sd_bin, *args]
    if shutil.which("nix") is not None:
        return [
            "nix",
            "shell",
            f"{ROOT}#stable-diffusion-cpp",
            "-c",
            "sd-server",
            *args,
        ]
    return ["sd-server", *args]


def _missing_model_arg(command: list[str]) -> str | None:
    for idx, token in enumerate(command[:-1]):
        if token in {"-m", "--taesd"}:
            target = Path(command[idx + 1]).expanduser()
            if target.name in MODEL_FILES and not target.is_file():
                return str(target)
    return None


class ImageWorker:
    def __init__(self, command: list[str]) -> None:
        self.command = command
        self.process: asyncio.subprocess.Process | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._stderr_tail: deque[str] = deque(maxlen=12)
        self.lock = asyncio.Lock()
        self.session: aiohttp.ClientSession | None = None

    def client(self) -> aiohttp.ClientSession:
        if self.session is None or self.session.closed:
            timeout = aiohttp.ClientTimeout(total=DRAW_TIMEOUT)
            self.session = aiohttp.ClientSession(timeout=timeout)
        return self.session

    async def _drain_stderr(self, stream: asyncio.StreamReader) -> None:
        try:
            while raw := await stream.readline():
                line = raw.decode("utf-8", errors="replace").strip()
                if line:
                    self._stderr_tail.append(line)
        except asyncio.CancelledError:
            raise
        except OSError:
            return

    def _stderr_summary(self) -> str:
        if not self._stderr_tail:
            return ""
        return " | ".join(list(self._stderr_tail)[-4:])

    async def ready(self) -> bool:
        try:
            async with self.client().get(f"{sd_url()}/") as resp:
                return resp.status == HTTP_OK
        except (aiohttp.ClientError, TimeoutError):
            return False

    async def _spawn_worker(self) -> None:
        missing = _missing_model_arg(self.command)
        if missing is not None:
            msg = (
                f"Image model missing: {missing} "
                "(run ./scripts/fetch-image-model.sh or set "
                "IMAGE_BACKEND=gemini)"
            )
            raise ImageError(msg)
        self._stderr_tail.clear()
        try:
            self.process = await asyncio.create_subprocess_exec(
                *self.command,
                cwd=ROOT,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
        except FileNotFoundError as exc:
            msg = (
                f"Image worker binary not found: {self.command[0]} "
                "(install sd-server or set IMAGE_BACKEND=gemini)"
            )
            raise ImageError(msg) from exc
        if self.process.stderr is not None:
            self._stderr_task = asyncio.create_task(
                self._drain_stderr(self.process.stderr)
            )

    async def _wait_until_ready(self) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + START_TIMEOUT
        try:
            while not await self.ready():
                proc = self.process
                if (
                    proc is None
                    or proc.returncode is not None
                    or loop.time() > deadline
                ):
                    code = None if proc is None else proc.returncode
                    await self.stop()
                    tail = self._stderr_summary()
                    if tail:
                        log.warning("sd-server stderr tail: %s", tail)
                        msg = f"Image worker did not start (exit={code}): {tail}"
                    else:
                        msg = "Image worker did not start"
                    raise ImageError(msg)
                await asyncio.sleep(POLL_SECONDS)
        except BaseException:
            await self.stop()
            raise

    async def start(self) -> None:
        async with self.lock:
            if config.image_url():
                if not await self.ready():
                    msg = f"External image worker at {sd_url()} is not reachable"
                    raise ImageError(msg)
                return
            if self.process is not None and self.process.returncode is not None:
                await self.stop()
            if self.process is None:
                await self._spawn_worker()
            await self._wait_until_ready()

    async def paint(self, prompt: str) -> bytes:
        return await self._paint_with(
            prompt, size=config.image_size(), steps=config.image_steps()
        )

    async def paint_super(self, prompt: str) -> bytes:
        return await self._paint_with(
            prompt,
            size=config.image_super_size(),
            steps=config.image_super_steps(),
        )

    async def _paint_with(self, prompt: str, *, size: int, steps: int) -> bytes:
        gov = default_governor()
        async with gov.gate_current("sd_server", feature="image.sd_server"):
            with gov.spans.span(
                "image.sd_server", "compute", priority=current_priority()
            ):
                await self.start()
                payload: dict[str, Any] = {
                    "prompt": prompt,
                    "negative_prompt": NEGATIVE,
                    "steps": steps,
                    "cfg_scale": GUIDANCE,
                    "width": size,
                    "height": size,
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
        stderr_task, self._stderr_task = self._stderr_task, None
        if process is not None and process.returncode is None:
            if isinstance(getattr(process, "pid", None), int):
                await kill_process_group(process, grace_s=30.0)
            else:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), 30)
                except TimeoutError:
                    process.kill()
                    await process.wait()
        if stderr_task is not None:
            if not stderr_task.done():
                with contextlib.suppress(TimeoutError, asyncio.CancelledError):
                    await asyncio.wait_for(asyncio.shield(stderr_task), 0.2)
            if not stderr_task.done():
                stderr_task.cancel()
            await asyncio.gather(stderr_task, return_exceptions=True)

    async def close(self) -> None:
        async with self.lock:
            await self.stop()
        if self.session is not None:
            if not self.session.closed:
                await self.session.close()
            self.session = None
