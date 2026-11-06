import asyncio
import platform
from types import SimpleNamespace
from typing import cast

import pytest
from aiohttp import web
from discord.ext import commands

from friendbot import about

EXPECTED = """## About capyslop
I am a fun bot for our friend group, coded in discord.py.
Use `?help` to see all my commands.
`     Owner:` capyblud
`   Version:` 4715c92 (2026-11-04)
`    Guilds:` 2
`   Members:` 12
`  Commands:` 3
`    Uptime:` 2 days 4 hours
` CPU Usage:` 0.4%
`    Memory:` 5120/31900 MiB (16.0%)
`    Python:` 3.13.9 (discord.py: 2.6.4)
`        OS:` NixOS 26.05
`    Kernel:` Linux-6.18.2-x86_64-with-glibc2.42
`     Model:` Qwen3-4B-Instruct-2507-Q4_K_M (llama.cpp)
-# [Invite me](https://discord.com/oauth2/authorize?client_id=42&scope=bot)"""


def fake_bot(app_id: int | None = 42) -> commands.Bot:
    guilds = [SimpleNamespace(member_count=9), SimpleNamespace(member_count=3)]
    bot = SimpleNamespace(guilds=guilds, commands={1, 2, 3}, application_id=app_id)
    return cast("commands.Bot", bot)


def fake_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    async def model(_: str) -> str:
        return "Qwen3-4B-Instruct-2507-Q4_K_M (llama.cpp)"

    monkeypatch.setattr(about, "uptime_seconds", lambda: 2 * 86400 + 4 * 3600 + 59)
    monkeypatch.setattr(about, "cpu_usage", lambda: "0.4%")
    monkeypatch.setattr(about, "memory_usage", lambda: "5120/31900 MiB (16.0%)")
    monkeypatch.setattr(about, "python_version", lambda: "3.13.9 (discord.py: 2.6.4)")
    monkeypatch.setattr(about, "os_name", lambda: "NixOS 26.05")
    monkeypatch.setattr(about, "kernel", lambda: "Linux-6.18.2-x86_64-with-glibc2.42")
    monkeypatch.setattr(about, "model_name", model)


def test_about_message_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_sources(monkeypatch)
    text = asyncio.run(about.about_message(fake_bot(), "4715c92 (2026-11-04)", "u"))
    assert text == EXPECTED


def test_about_unreadable_values_show_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_sources(monkeypatch)

    def fail() -> str:
        raise OSError

    async def model_fail(_: str) -> str:
        raise OSError

    monkeypatch.setattr(about, "os_name", fail)
    monkeypatch.setattr(about, "model_name", model_fail)
    text = asyncio.run(about.about_message(fake_bot(None), "unknown", "u"))
    assert "`        OS:` unknown" in text
    assert "`     Model:` unknown" in text
    assert "client_id=unknown&" in text


def test_uptime_text() -> None:
    assert about.uptime_text(3600 + 59) == "0 days 1 hour"
    assert about.uptime_text(86400) == "1 day 0 hours"


def test_os_name_reads_pretty_name(monkeypatch: pytest.MonkeyPatch) -> None:
    release = {"PRETTY_NAME": "NixOS 26.05", "NAME": "NixOS"}
    monkeypatch.setattr(platform, "freedesktop_os_release", lambda: release)
    assert about.os_name() == "NixOS 26.05"


def test_git_version_without_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CAPYSLOP_VERSION", raising=False)
    assert about.git_version() == "unknown"
    monkeypatch.setenv("CAPYSLOP_VERSION", "  ")
    assert about.git_version() == "unknown"


def test_git_version_from_launcher(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAPYSLOP_VERSION", "abc1234 (2024-01-01)")
    assert about.git_version() == "abc1234 (2024-01-01)"


def test_model_name_from_server() -> None:
    async def models(_: web.Request) -> web.Response:
        body = {"data": [{"id": "/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"}]}
        return web.json_response(body)

    async def run() -> str:
        app = web.Application()
        _ = app.router.add_get("/v1/models", models)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        try:
            port = runner.addresses[0][1]
            return await about.model_name(f"http://127.0.0.1:{port}")
        finally:
            await runner.cleanup()

    assert asyncio.run(run()) == "Qwen3-4B-Instruct-2507-Q4_K_M (llama.cpp)"
