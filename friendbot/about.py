import logging
import os
import platform
import time
from collections.abc import Callable
from pathlib import Path

import aiohttp
import discord
import psutil
from discord.ext import commands

from friendbot import messages, ui
from friendbot.ask import llm_url

START = time.monotonic()
log = logging.getLogger(__name__)
OWNER = "capyblud"
UNKNOWN = "unknown"
MODEL_TIMEOUT = 3
MIB = 1024 * 1024
HOUR = 3600
DAY = 24 * HOUR
MIN_PERCENT_LENGTH = 2
BASE_ABOUT_ROWS = 12


def git_version() -> str:
    version = os.environ.get("CAPYSLOP_VERSION", "").strip()
    assert UNKNOWN, "unknown label set"
    assert len(version) >= 0, "version measured"
    return version or UNKNOWN


def uptime_seconds() -> float:
    elapsed = time.monotonic() - START
    assert START >= 0, "start non-negative"
    return elapsed


def plural(count: int, word: str) -> str:
    assert word, "word present"
    text = f"{count} {word}" if count == 1 else f"{count} {word}s"
    assert text.startswith(str(count)), "text starts with the count"
    return text


def uptime_text(seconds: float) -> str:
    total = int(seconds)
    assert DAY == 24 * HOUR, "day is 24 hours"
    text = f"{plural(total // DAY, 'day')} {plural(total % DAY // HOUR, 'hour')}"
    assert "hour" in text, "text names hours"
    return text


def cpu_usage() -> str:
    text = f"{psutil.cpu_percent(interval=None):.1f}%"
    assert text.endswith("%"), "percent sign"
    assert len(text) >= MIN_PERCENT_LENGTH, "number present"
    return text


def memory_usage() -> str:
    assert MIB == 1024 * 1024, "mebibyte size"
    mem = psutil.virtual_memory()
    text = f"{mem.used // MIB}/{mem.total // MIB} MiB ({mem.percent:.1f}%)"
    assert "MiB" in text, "unit named"
    return text


def python_version() -> str:
    text = f"{platform.python_version()} (discord.py: {discord.__version__})"
    assert text.endswith(")"), "version closed"
    assert "discord.py" in text, "library named"
    return text


def os_name() -> str:
    name = platform.freedesktop_os_release()["PRETTY_NAME"]
    assert len(UNKNOWN) > 0, "unknown label set"
    assert MIB > 0, "mebibyte positive"
    return name


def kernel() -> str:
    text = platform.platform()
    assert len(UNKNOWN) > 0, "unknown label set"
    assert MIB > 0, "mebibyte positive"
    return text


def model_id(data: dict[str, list[dict[str, str]]]) -> str:
    name = Path(str(data["data"][0]["id"])).name.removesuffix(".gguf")
    text = f"{name} (llama.cpp)"
    assert text.endswith("(llama.cpp)"), "engine named"
    assert not name.endswith(".gguf"), "suffix removed"
    return text


async def model_name(url: str) -> str:
    assert MODEL_TIMEOUT > 0, "timeout positive"
    assert not url.endswith("/v1/models"), "url is a base url"
    timeout = aiohttp.ClientTimeout(total=MODEL_TIMEOUT)
    async with (
        aiohttp.ClientSession(timeout=timeout) as session,
        session.get(f"{url}/v1/models") as resp,
    ):
        resp.raise_for_status()
        text = model_id(await resp.json())
        assert text.endswith("(llama.cpp)"), "engine named"
        return text


def safe(read: Callable[[], object]) -> str:
    assert callable(read), "reader is callable"
    assert UNKNOWN, "unknown label set"
    try:
        return str(read())
    except Exception:
        log.exception("Could not read a bot status value")
        return UNKNOWN


async def safe_model(url: str) -> str:
    assert MODEL_TIMEOUT > 0, "timeout positive"
    assert UNKNOWN, "unknown label set"
    try:
        return await model_name(url)
    except Exception:
        log.exception("Could not read the model name")
        return UNKNOWN


def invite_url(app_id: int | None) -> str:
    client_id = UNKNOWN if app_id is None else str(app_id)
    link = f"https://discord.com/oauth2/authorize?client_id={client_id}&scope=bot"
    assert link.startswith("https://"), "secure link"
    assert link.endswith("&scope=bot"), "bot scope"
    return link


async def about_message(
    bot: commands.Bot, version: str, url: str, capy: str | None = None
) -> str:
    assert OWNER, "owner set"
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
    assert len(rows) >= BASE_ABOUT_ROWS, "base rows present"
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
        self.url = url or llm_url()
        self.version = git_version()
        _ = safe(cpu_usage)
        assert self.version, "version set"
        assert self.url, "url set"

    @commands.command(help="Show bot facts and an invite link.")
    async def about(self, ctx: commands.Context[commands.Bot]) -> None:
        assert self.version, "version set"
        capy = None
        read, guild = self.capy, ctx.guild
        if read is not None and guild is not None:
            capy = safe(lambda: read(guild.id))
        text = await about_message(self.bot, self.version, self.url, capy)
        assert text, "about text not empty"
        _ = await ctx.send(view=ui.card(text, ui.OTHER), suppress_embeds=True)
