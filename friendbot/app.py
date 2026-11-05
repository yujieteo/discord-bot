import os
import random
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import discord
from discord.ext import commands

from friendbot import menus, messages, ui
from friendbot.about import About
from friendbot.ask import Ask, continuation
from friendbot.aura import Aura
from friendbot.awards import Awards
from friendbot.capy import Capy
from friendbot.court import Court
from friendbot.help import Help
from friendbot.imagegen import Draw
from friendbot.kokoro import Kokoro
from friendbot.limits import can_post
from friendbot.profiles import Profiles
from friendbot.speech import Speech
from friendbot.storage import Store

if TYPE_CHECKING:
    from discord.guild import GuildChannel

DEFAULT_DB = "~/.local/share/discord-bot/bot.db"


def db_path() -> Path:
    return Path(os.environ.get("DISCORD_BOT_DB", DEFAULT_DB)).expanduser()


def error_reply(error: commands.CommandError) -> str | None:
    if isinstance(error, commands.CommandNotFound):
        return None
    if isinstance(error, commands.NotOwner):
        return messages.NOT_OWNER
    if isinstance(error, commands.NoPrivateMessage):
        return messages.GUILD_ONLY
    if isinstance(
        error,
        commands.MemberNotFound
        | commands.MissingRequiredArgument
        | commands.BadArgument,
    ):
        return messages.BAD_ARGUMENT
    if isinstance(error, commands.UserInputError):
        return messages.UNREADABLE
    raise error


class FriendBot(commands.Bot):
    def __init__(self, store: Store) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        intents.members = True
        super().__init__(
            command_prefix="?",
            description=messages.BOT_DESCRIPTION,
            help_command=Help(),
            intents=intents,
            allowed_mentions=discord.AllowedMentions.none(),
        )
        self.store = store

    async def setup_hook(self) -> None:
        rng = random.Random()  # noqa: S311
        await self.add_cog(Awards(self.store))
        ask = Ask(speech=Speech(Kokoro()), store=self.store, rng=rng)
        await self.add_cog(ask)
        draw = Draw(rng=rng)
        await self.add_cog(draw)
        ask.drawing = draw.skill
        await self.add_cog(Aura(self.store, rng, ask))
        await self.add_cog(Profiles(self.store))
        await self.add_cog(Court(self.store, rng, ask))
        capy = Capy(self, self.store, rng, ask)
        ask.status = capy.status_for
        ask.dream = capy.reply_ask_dream
        capy.pictures = draw.quiet
        await self.add_cog(capy)
        await self.add_cog(About(self, capy.summary_for))
        await self.tree.sync()

    def get_channel(
        self, channel_id: int, /
    ) -> "GuildChannel | discord.Thread | discord.abc.PrivateChannel | None":
        channel = super().get_channel(channel_id)
        return channel if can_post(channel) else None

    async def process_commands(self, message: discord.Message, /) -> None:
        if not can_post(message.channel):
            return
        if not message.content.startswith("?") and await continuation(
            message, self.user
        ):
            ctx = await self.get_context(message)
            ctx.command = self.get_command("ask")
            await self.invoke(ctx)
            return
        await super().process_commands(message)

    async def on_ready(self) -> None:
        sys.stdout.write(f"online as {self.user}\n")

    async def on_command_error(
        self, ctx: commands.Context[Any], error: commands.CommandError
    ) -> None:
        reply = error_reply(error)
        command = ctx.command
        if reply:
            actions = (
                [] if command is None else [menus.help_for(command.qualified_name)]
            )
            view = ui.card(reply, ui.colour_of(command), actions=actions)
            await ui.show(ctx, view, reply=False)


def build_bot() -> FriendBot:
    return FriendBot(Store(db_path()))
