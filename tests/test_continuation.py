"""DIB-4: replying to capyslop continues through the same ask path."""

import asyncio
from types import SimpleNamespace
from typing import cast, override

import discord
from discord.ext import commands

from friendbot.app import FriendBot
from friendbot.ask import continuation
from friendbot.storage import Store


class OfflineBot(FriendBot):
    @property
    @override
    def user(self) -> discord.ClientUser:
        return cast("discord.ClientUser", SimpleNamespace(id=8))


def test_continuation_routes_whole_reply_through_ask_command() -> None:
    async def run() -> None:
        bot = OfflineBot(Store(":memory:"))
        received: list[str] = []

        @commands.command(name="ask")
        async def ask(ctx: "commands.Context[commands.Bot]", *, text: str = "") -> None:
            del ctx
            received.append(text)

        bot.add_command(ask)
        parent = SimpleNamespace(author=bot.user, content="capy floats.")

        async def fetch(_: int) -> discord.Message:
            return cast("discord.Message", parent)

        message = SimpleNamespace(
            content="is the orange warm?",
            author=SimpleNamespace(id=7, bot=False),
            reference=SimpleNamespace(message_id=11, resolved=None),
            channel=SimpleNamespace(id=10, guild=None, fetch_message=fetch),
            guild=None,
            attachments=[],
            _state=object(),
        )
        async with bot:
            await bot.process_commands(cast("discord.Message", message))
        assert received == ["is the orange warm?"]

    asyncio.run(run())


def test_replies_to_friends_and_voice_only_messages_are_not_continuations() -> None:
    async def run() -> None:
        parent = SimpleNamespace(author=SimpleNamespace(id=7), content="hello")

        async def fetch(_: int) -> discord.Message:
            return cast("discord.Message", parent)

        message = cast(
            "discord.Message",
            SimpleNamespace(
                author=SimpleNamespace(bot=False),
                content="hello",
                reference=SimpleNamespace(message_id=11, resolved=None),
                channel=SimpleNamespace(fetch_message=fetch),
            ),
        )
        user = cast("discord.ClientUser", SimpleNamespace(id=8))
        assert not await continuation(message, user)
        parent.author.id = 8
        parent.content = ""
        parent.components = []
        assert not await continuation(message, user)

    asyncio.run(run())
