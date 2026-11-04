import platform
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import aiohttp
import discord
import psutil
from discord.ext import commands

from friendbot import messages, ui
from friendbot.ask import llm_url

START = time.monotonic()
OWNER = "capyblud"
UNKNOWN = "unknown"
REPO = Path(__file__).resolve().parent.parent
MODEL_TIMEOUT = 3
MIB = 1024 * 1024
HOUR = 3600
DAY = 24 * HOUR


def git_version() -> str:
    try:
        out = subprocess.run(  # noqa: S603
            ["git", "-C", str(REPO), "log", "-1", "--format=%h %cs"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return UNKNOWN
    if len(out) != 2:  # noqa: PLR2004
        return UNKNOWN
    return f"{out[0]} ({out[1]})"


def uptime_seconds() -> float:
    return time.monotonic() - START


def plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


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
    return platform.freedesktop_os_release()["PRETTY_NAME"]


def kernel() -> str:
    return platform.platform()


def model_id(data: Any) -> str:  # noqa: ANN401
    name = Path(str(data["data"][0]["id"])).name.removesuffix(".gguf")
    return f"{name} (llama.cpp)"


async def model_name(url: str) -> str:
    timeout = aiohttp.ClientTimeout(total=MODEL_TIMEOUT)
    async with (
        aiohttp.ClientSession(timeout=timeout) as session,
        session.get(f"{url}/v1/models") as resp,
    ):
        resp.raise_for_status()
        return model_id(await resp.json())


def safe(read: Any) -> str:  # noqa: ANN401
    try:
        return str(read())
    except Exception:  # noqa: BLE001
        return UNKNOWN


async def safe_model(url: str) -> str:
    try:
        return await model_name(url)
    except Exception:  # noqa: BLE001
        return UNKNOWN


def invite_url(app_id: int | None) -> str:
    client_id = UNKNOWN if app_id is None else str(app_id)
    return f"https://discord.com/oauth2/authorize?client_id={client_id}&scope=bot"


async def about_message(
    bot: commands.Bot, version: str, url: str, capy: str | None = None
) -> str:
    rows = [
        ("Owner", OWNER),
        ("Version", version),
        ("Guilds", safe(lambda: len(bot.guilds))),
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
        self.bot = bot
        self.capy = capy
        self.url = url or llm_url()
        self.version = git_version()
        safe(cpu_usage)

    @commands.command(help="Show bot facts and an invite link.")
    async def about(self, ctx: commands.Context[commands.Bot]) -> None:
        capy = None
        read, guild = self.capy, ctx.guild
        if read is not None and guild is not None:
            capy = safe(lambda: read(guild.id))
        text = await about_message(self.bot, self.version, self.url, capy)
        await ctx.send(view=ui.card(text, ui.OTHER), suppress_embeds=True)
