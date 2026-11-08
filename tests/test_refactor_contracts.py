import asyncio
import random
import sqlite3
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, Mock

import discord
import pytest
from discord.ext import commands

from friendbot import ask as ask_module
from friendbot import imagegen
from friendbot.ask import Ask
from friendbot.capy import Capy
from friendbot.imagegen import Draw
from friendbot.speech import Speech
from friendbot.storage import CapyEvent, Store

if TYPE_CHECKING:
    from friendbot.speech import Worker

CAPY_COMMANDS = {"capyproject", "givecapy", "remix", "play", "museum", "wants", "capy"}


def test_ask_uses_public_url_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = Mock(return_value="http://configured:1234")
    monkeypatch.setattr(ask_module, "llm_url", provider)
    ask = Ask()
    assert ask.url == "http://configured:1234"
    provider.assert_called_once_with()


def test_ask_uses_public_request_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    request = AsyncMock(return_value="stubbed")
    monkeypatch.setattr(ask_module, "request_reply", request)

    async def run() -> None:
        ask = Ask("http://127.0.0.1:1")
        chat = [{"role": "user", "content": "hello"}]
        try:
            assert await ask.request(chat, 37, 0.6) == "stubbed"
            request.assert_awaited_once_with(ask.session, ask.url, chat, 37, 0.6)
        finally:
            await ask.cog_unload()

    asyncio.run(run())


def test_image_worker_uses_public_command_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("IMAGE_COMMAND", raising=False)
    provider = Mock(return_value=["custom-renderer"])
    monkeypatch.setattr(imagegen, "default_command", provider)
    worker = imagegen.StableDiffusion()
    assert worker.command == ["custom-renderer"]
    provider.assert_called_once_with()


async def capy_cog_lifecycle(bot: commands.Bot, store: Store) -> None:
    capy = Capy(bot, store, random.Random(1), Ask())
    await bot.add_cog(capy)
    assert {command.name for command in capy.get_commands()} == CAPY_COMMANDS
    assert capy.get_listeners() == [("on_message", capy.on_message)]
    assert bot.extra_events["on_message"] == [capy.on_message]
    assert capy.capy_loop.is_running()
    for name in CAPY_COMMANDS:
        command = bot.get_command(name)
        assert command is not None
        assert command.cog is capy
    assert await bot.remove_cog("Capy") is capy
    await asyncio.sleep(0)
    assert bot.get_cog("Capy") is None
    assert all(bot.get_command(name) is None for name in CAPY_COMMANDS)
    assert bot.extra_events["on_message"] == []
    assert not capy.capy_loop.is_running()


def test_capy_cog_registers_and_removes_commands_listener_and_loop() -> None:
    async def run() -> None:
        store = Store(":memory:")
        try:
            async with commands.Bot(
                command_prefix="?", intents=discord.Intents.none()
            ) as bot:
                await capy_cog_lifecycle(bot, store)
        finally:
            store.db.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("cog_type", "names"), [(Ask, {"ask", "capys"}), (Draw, {"draw"})]
)
def test_other_cogs_register_and_remove_commands(
    cog_type: type[Ask] | type[Draw], names: set[str]
) -> None:
    async def run() -> None:
        async with commands.Bot(
            command_prefix="?", intents=discord.Intents.none()
        ) as bot:
            cog = cog_type()
            await bot.add_cog(cog)
            assert {command.name for command in cog.get_commands()} == names
            for name in names:
                command = bot.get_command(name)
                assert command is not None
                assert command.cog is cog
            assert await bot.remove_cog(cog.qualified_name) is cog
            assert all(bot.get_command(name) is None for name in names)

    asyncio.run(run())


def test_removing_ask_closes_http_session_and_speech_worker() -> None:
    async def run() -> None:
        worker = AsyncMock()
        ask = Ask(speech=Speech(cast("Worker", worker)))
        session = ask.client()
        try:
            async with commands.Bot(
                command_prefix="?", intents=discord.Intents.none()
            ) as bot:
                await bot.add_cog(ask)
                assert not session.closed
                assert await bot.remove_cog("Ask") is ask
                assert session.closed
                worker.close.assert_awaited_once_with()
        finally:
            await session.close()

    asyncio.run(run())


@pytest.mark.parametrize("table", ["capy_log", "capy_kills", "capy_faints"])
def test_gift_transaction_rolls_back_every_table_after_write_failure(
    table: str,
) -> None:
    store = Store(":memory:")
    try:
        _ = store.capy_state(101, 1000)
        _ = store.capy_state(202, 1000)
        store.db.execute(
            f"CREATE TRIGGER reject_write BEFORE INSERT ON {table} "
            "BEGIN SELECT RAISE(ABORT, 'reject gift write'); END"
        ).close()
        before = list(store.db.iterdump())
        with pytest.raises(sqlite3.IntegrityError, match="reject gift write"):
            _ = store.capy_event(
                101, CapyEvent(8, "gift", "rock", -10, 0), 1000, 20, faint=True
            )
        assert not store.db.in_transaction
        assert list(store.db.iterdump()) == before
    finally:
        store.db.close()
