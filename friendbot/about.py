import asyncio
import logging
import os
import platform
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import override

import aiohttp
import discord
import psutil
from discord.ext import commands

from friendbot import config, messages, ui
from friendbot.ask_text import llm_url
from friendbot.caprules import DAY, HOUR
from friendbot.message_text import plural
from friendbot.speculate import communicate_cancel_safe

START = time.monotonic()
log = logging.getLogger(__name__)
OWNER = "capyblud"
UNKNOWN = "unknown"
MODEL_TIMEOUT = 3
GIT_TIMEOUT = 3
REPO = Path(__file__).resolve().parent.parent
MIB = 1024 * 1024


async def repo_version(repo: Path) -> str:
    git = shutil.which("git")
    if git is None:
        return UNKNOWN
    try:
        process = await asyncio.create_subprocess_exec(
            git,
            "-C",
            str(repo),
            "log",
            "-1",
            "--format=%h (%cs)",
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
    except OSError:
        log.exception("Could not start git to read the version")
        return UNKNOWN
    try:
        out, err = await communicate_cancel_safe(process, timeout_s=GIT_TIMEOUT)
    except TimeoutError:
        log.warning("git took longer than %s s to read the version", GIT_TIMEOUT)
        return UNKNOWN
    if process.returncode != 0:
        reason = err.decode(errors="replace").strip()
        log.warning("git could not read the version of %s: %s", repo, reason)
        return UNKNOWN
    return out.decode(errors="replace").strip() or UNKNOWN


async def git_version(repo: Path = REPO) -> str:
    version = os.environ.get("CAPYSLOP_VERSION", "").strip()
    return version or await repo_version(repo)


def uptime_seconds() -> float:
    return time.monotonic() - START


def uptime_text(seconds: float) -> str:
    total = int(seconds)
    return f"{plural(total // DAY, 'day')} {plural(total % DAY // HOUR, 'hour')}"


def cpu_usage() -> str:
    return f"{psutil.cpu_percent(interval=None):.1f}%"


def memory_usage() -> str:
    mem = psutil.virtual_memory()
    return f"{mem.used // MIB}/{mem.total // MIB} MiB ({mem.percent:.1f}%)"


def python_version() -> str:
    return f"{platform.python_version()} (discord.py: {discord.__version__})"


def os_name() -> str:
    try:
        return platform.freedesktop_os_release()["PRETTY_NAME"]
    except OSError:
        return f"{platform.system()} {platform.release()}".strip() or UNKNOWN


def kernel() -> str:
    return platform.platform()


def owner_name() -> str:
    return config.bot_owner_name()


def model_id(data: dict[str, list[dict[str, str]]]) -> str:
    items = data.get("data")
    if not items:
        return UNKNOWN
    raw_id = str(items[0]["id"])
    name = Path(raw_id).name.removesuffix(".gguf")
    if config.llm_api_key() and not raw_id.endswith(".gguf"):
        return name
    return f"{name} (llama.cpp)"


async def model_name(url: str) -> str:
    cleaned = url.strip().rstrip("/")
    if not cleaned or cleaned.casefold() == "gemini":
        configured = config.llm_model()
        if configured:
            return configured
        return "Gemini" if config.llm_fallback_gemini() else UNKNOWN
    headers: dict[str, str] = {}
    api_key = config.llm_api_key()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    timeout = aiohttp.ClientTimeout(total=MODEL_TIMEOUT)
    async with (
        aiohttp.ClientSession(timeout=timeout) as session,
        session.get(f"{cleaned}/v1/models", headers=headers or None) as resp,
    ):
        resp.raise_for_status()
        return model_id(await resp.json())


def safe(read: Callable[[], object]) -> str:
    try:
        return str(read())
    except (OSError, RuntimeError, ValueError, TypeError, LookupError, ArithmeticError):
        log.exception("Could not read a bot status value")
        return UNKNOWN


async def safe_model(url: str) -> str:
    try:
        return await model_name(url)
    except (
        aiohttp.ClientError,
        TimeoutError,
        KeyError,
        IndexError,
        TypeError,
        ValueError,
        OSError,
    ):
        log.exception("Could not read the model name")
        return UNKNOWN


def invite_url(app_id: int | None) -> str:
    client_id = UNKNOWN if app_id is None else str(app_id)
    return (
        f"https://discord.com/oauth2/authorize?client_id={client_id}"
        "&scope=bot%20applications.commands"
    )


async def about_message(
    bot: commands.Bot, version: str, url: str, capy: str | None = None
) -> str:
    rows = [
        ("Owner", owner_name()),
        ("Version", version),
        ("Servers", safe(lambda: len(bot.guilds))),
        ("Members", safe(lambda: sum(g.member_count or 0 for g in bot.guilds))),
        ("Commands", safe(lambda: len(bot.commands))),
        ("Uptime", safe(lambda: uptime_text(uptime_seconds()))),
        ("CPU Usage", safe(cpu_usage)),
        ("Memory", safe(memory_usage)),
        ("Python", safe(python_version)),
        ("OS", safe(os_name)),
        ("Kernel", safe(kernel)),
        ("Model", await safe_model(url)),
    ]
    if capy is not None:
        rows.append(("Capy", capy))
    return messages.about_text(rows, invite_url(bot.application_id))


class About(commands.Cog):
    def __init__(
        self,
        bot: commands.Bot,
        capy: Callable[[int], str] | None = None,
        url: str | None = None,
    ) -> None:
        super().__init__()
        self.bot = bot
        self.capy = capy
        self.url = llm_url() if url is None else url
        self.version = UNKNOWN
        safe(cpu_usage)

    @override
    async def cog_load(self) -> None:
        self.version = await git_version()

    @commands.command(help="Show bot facts and an invite link.")
    async def about(self, ctx: commands.Context[commands.Bot]) -> None:
        capy = None
        read, guild = self.capy, ctx.guild
        if read is not None and guild is not None:
            capy = safe(lambda: read(guild.id))
        text = await about_message(self.bot, self.version, self.url, capy)
        await ctx.send(
            view=ui.card(text, ui.OTHER),
            suppress_embeds=True,
            allowed_mentions=ui.NONE,
        )
