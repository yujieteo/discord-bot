import asyncio
import base64
import contextlib
import io
import logging
import os
import random
import re
import shlex
from pathlib import Path
from typing import Any, Protocol

import aiohttp
import discord
from discord.ext import commands

from friendbot import messages, ui

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent.parent
MODELS = "~/.local/share/discord-bot/models"
STYLE = "crayon drawing"
NEGATIVE = "nsfw, nude, naked, sexual, gore, blood, violence, text, watermark"
SIZE = 256
STEPS = 1
GUIDANCE = 1.0
MAX_PROMPT = 200
MAX_QUEUE = 4
START_TIMEOUT = 120
DRAW_TIMEOUT = 120
POLL_SECONDS = 0.5
FILENAME = "capy-drawing.png"
WAIT_EMOJI = "\N{HOURGLASS WITH FLOWING SAND}"
SKILL = re.compile(
    r"^\s*(?:please\s+)?(?:draw|paint|sketch|doodle)\b[\s:,]*(?P<text>\S.*)$",
    re.IGNORECASE | re.DOTALL,
)

BLOCKED_WORDS = (
    "sex",
    "sexy",
    "sexual",
    "sexually",
    "porn",
    "porno",
    "pornographic",
    "nsfw",
    "nude",
    "nudes",
    "nudity",
    "naked",
    "topless",
    "bottomless",
    "boob",
    "boobs",
    "tit",
    "tits",
    "titty",
    "titties",
    "nipple",
    "nipples",
    "penis",
    "dick",
    "cock",
    "vagina",
    "pussy",
    "genital",
    "genitals",
    "genitalia",
    "cum",
    "orgasm",
    "erotic",
    "erection",
    "hentai",
    "blowjob",
    "handjob",
    "fetish",
    "bdsm",
    "rape",
    "rapist",
    "gore",
    "gory",
    "blood",
    "bloody",
    "bleed",
    "bleeding",
    "decapitate",
    "decapitated",
    "decapitation",
    "behead",
    "beheaded",
    "dismember",
    "dismembered",
    "mutilate",
    "mutilated",
    "mutilation",
    "disembowel",
    "disemboweled",
    "guts",
    "entrails",
    "intestines",
    "viscera",
    "severed",
    "corpse",
    "corpses",
    "cadaver",
    "gutted",
    "mangled",
    "slaughter",
    "slaughtered",
)
BLOCKED = re.compile(r"\b(?:" + "|".join(BLOCKED_WORDS) + r")\b")
LEET = str.maketrans("01345$@!", "oieassai")
SPELLED = re.compile(r"\b(?:\w[\s.\-_*]+){2,}\w\b")


class ImageError(Exception):
    pass


class BusyError(Exception):
    pass


class Painter(Protocol):
    async def paint(self, prompt: str) -> bytes: ...
    async def close(self) -> None: ...


def squash(match: re.Match[str]) -> str:
    return re.sub(r"[\s.\-_*]", "", match.group())


def blocked(text: str) -> bool:
    plain = text.lower().translate(LEET)
    joined = SPELLED.sub(squash, plain)
    return any(BLOCKED.search(candidate) for candidate in (plain, joined))


def request_for(text: str) -> str:
    return f"{' '.join(text.split())[:MAX_PROMPT]}, {STYLE}"


def sd_url() -> str:
    port = os.environ.get("IMAGE_PORT", "18234")
    return f"http://127.0.0.1:{port}"


def default_command() -> list[str]:
    models = Path(os.environ.get("IMAGE_MODELS", MODELS)).expanduser()
    return [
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


class StableDiffusion:
    def __init__(self, command: list[str] | None = None) -> None:
        self.command = command or shlex.split(
            os.environ.get("IMAGE_COMMAND", shlex.join(default_command()))
        )
        self.process: asyncio.subprocess.Process | None = None
        self.lock = asyncio.Lock()
        self.session: aiohttp.ClientSession | None = None

    def client(self) -> aiohttp.ClientSession:
        if self.session is None:
            timeout = aiohttp.ClientTimeout(total=DRAW_TIMEOUT)
            self.session = aiohttp.ClientSession(timeout=timeout)
        return self.session

    async def ready(self) -> bool:
        try:
            async with self.client().get(f"{sd_url()}/") as resp:
                return resp.status == 200  # noqa: PLR2004
        except (aiohttp.ClientError, TimeoutError):
            return False

    async def start(self) -> None:
        async with self.lock:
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
            while not await self.ready():
                if self.process.returncode is not None or loop.time() > deadline:
                    await self.stop()
                    msg = "Image worker did not start"
                    raise ImageError(msg)
                await asyncio.sleep(POLL_SECONDS)

    async def paint(self, prompt: str) -> bytes:
        await self.start()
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
                if resp.status != 200:  # noqa: PLR2004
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
        if process is not None and process.returncode is None:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), 30)
            except TimeoutError:
                process.kill()
                await process.wait()

    async def close(self) -> None:
        async with self.lock:
            await self.stop()
        if self.session:
            await self.session.close()


class Draw(commands.Cog):
    def __init__(
        self, painter: Painter | None = None, rng: random.Random | None = None
    ) -> None:
        self.painter: Painter = painter or StableDiffusion()
        self.rng = rng or random.Random()  # noqa: S311
        self.lock = asyncio.Lock()
        self.queued = 0

    async def cog_unload(self) -> None:
        await self.painter.close()

    async def picture(self, text: str) -> bytes:
        if self.queued >= MAX_QUEUE:
            raise BusyError
        self.queued += 1
        try:
            async with self.lock:
                return await self.painter.paint(request_for(text))
        finally:
            self.queued -= 1

    async def post(
        self,
        ctx: commands.Context[commands.Bot],
        text: str,
        *,
        loud: bool,
    ) -> bool:
        if blocked(text):
            if loud:
                await ctx.reply(
                    view=ui.card(self.rng.choice(messages.DRAW_BLOCKED), ui.CAPY),
                    allowed_mentions=ui.NONE,
                )
            return False
        waiting = self.lock.locked()
        if waiting:
            with contextlib.suppress(discord.HTTPException):
                await ctx.message.add_reaction(WAIT_EMOJI)
        try:
            async with ctx.typing():
                data = await self.picture(text)
        except BusyError:
            if loud:
                await ctx.reply(
                    view=ui.card(messages.DRAW_BUSY, ui.CAPY),
                    allowed_mentions=ui.NONE,
                )
            return False
        except ImageError:
            log.exception("Image generation failed")
            if loud:
                await ctx.reply(
                    view=ui.card(messages.DRAW_DOWN, ui.CAPY),
                    allowed_mentions=ui.NONE,
                )
            return False
        finally:
            if waiting:
                with contextlib.suppress(discord.HTTPException):
                    await ctx.message.remove_reaction(WAIT_EMOJI, ctx.me)
        try:
            await ctx.reply(
                view=ui.card("", ui.CAPY, image=FILENAME),
                file=discord.File(io.BytesIO(data), filename=FILENAME),
                allowed_mentions=ui.NONE,
            )
        except discord.HTTPException:
            log.exception("Posting the drawing failed")
            return False
        return True

    async def skill(self, ctx: commands.Context[commands.Bot], text: str) -> None:
        await self.post(ctx, text, loud=True)

    @commands.command(help="Ask capy to draw something with crayons.")
    async def draw(
        self, ctx: commands.Context[commands.Bot], *, text: str = ""
    ) -> None:
        if not text.strip():
            await ui.show(ctx, ui.card(messages.DRAW_USAGE, ui.CAPY))
            return
        await self.post(ctx, text, loud=True)

    async def quiet(self, ctx: commands.Context[commands.Bot], text: str) -> None:
        await self.post(ctx, text, loud=False)
