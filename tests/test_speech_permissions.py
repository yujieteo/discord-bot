import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import discord
import pytest

from friendbot import messages
from friendbot.limits import TEXACKERS
from friendbot.speech import (
    Speech,
    permitted,
)

if TYPE_CHECKING:
    from discord.ext import commands


from tests.test_speech import BlockedWorker, Context, context


@pytest.mark.parametrize(
    "missing",
    ["view_channel", "send_messages", "attach_files", "send_voice_messages"],
)
def test_missing_permission_leaves_text_and_never_starts_worker(missing: str) -> None:
    async def run() -> None:
        worker = BlockedWorker()
        speech = Speech(worker)
        ctx = Context()
        flags = {
            "view_channel": True,
            "send_messages": True,
            "attach_files": True,
            "send_voice_messages": True,
        }
        permissions = SimpleNamespace(**{**flags, missing: False})
        guild = SimpleNamespace(id=1, me=object(), members=[], channels=[], roles=[])
        typed = context(ctx)
        ctx.guild = guild
        ctx.channel.guild = guild

        def permissions_for(_: object) -> SimpleNamespace:
            return permissions

        ctx.channel.permissions_for = permissions_for
        ctx.sent.append("capy floats.")
        await speech.submit(
            typed, "capy floats.", cast("discord.Message", SimpleNamespace(id=8))
        )
        assert ctx.sent == ["capy floats.", messages.SPEECH_PERMISSION]
        assert not speech.tasks
        assert not worker.calls

    asyncio.run(run())


def test_speech_stays_silent_in_restricted_channels() -> None:
    async def run() -> None:
        worker = BlockedWorker()
        speech = Speech(worker)
        ctx = Context()
        ctx.channel.guild = SimpleNamespace(id=TEXACKERS)
        await speech.submit(
            context(ctx), "capy floats.", cast("discord.Message", SimpleNamespace(id=8))
        )
        assert not ctx.sent
        assert not speech.tasks

    asyncio.run(run())


def test_threads_require_thread_send_permission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    permissions = discord.Permissions.all()
    permissions.send_messages = False

    def permissions_for(thread: object, member: object) -> discord.Permissions:
        del thread, member
        return permissions

    monkeypatch.setattr(discord.Thread, "permissions_for", permissions_for)
    thread = object.__new__(discord.Thread)
    thread.id = 10
    thread.guild = cast("discord.Guild", SimpleNamespace(id=1))
    ctx = cast(
        "commands.Context[commands.Bot]",
        SimpleNamespace(channel=thread, guild=SimpleNamespace(me=object())),
    )
    assert permitted(ctx)
    permissions.send_messages_in_threads = False
    assert not permitted(ctx)
