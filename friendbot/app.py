import logging
import os
import secrets
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, override

import discord
from discord.ext import commands

from friendbot import menus, messages, ui
from friendbot.about import About
from friendbot.arcade import Arcade
from friendbot.art import Art
from friendbot.ask import Ask, continuation
from friendbot.aura import Aura
from friendbot.awards import Awards
from friendbot.capy import Capy
from friendbot.court import Court
from friendbot.fortune import Fortune
from friendbot.help import Help
from friendbot.imagegen import Draw
from friendbot.kokoro import Kokoro
from friendbot.limits import can_post
from friendbot.party import Party
from friendbot.profiles import Profiles
from friendbot.quips import Quips
from friendbot.speech import Speech
from friendbot.storage import Store
from friendbot.tabletop import Tabletop

if TYPE_CHECKING:
    from discord.guild import GuildChannel

log = logging.getLogger(__name__)
DEFAULT_DB = "~/.local/share/discord-bot/bot.db"


def db_path() -> Path:
    result = Path(os.environ.get("DISCORD_BOT_DB", DEFAULT_DB)).expanduser()
    assert str(result), "db path is set"
    return result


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
    return messages.COMMAND_FAILED


class FriendBot(commands.Bot):
    def __init__(self, store: Store) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        intents.members = True
        assert intents.message_content, "message content intent is on"
        assert intents.members, "members intent is on"
        super().__init__(
            command_prefix="?",
            description=messages.BOT_DESCRIPTION,
            help_command=Help(),
            intents=intents,
            allowed_mentions=discord.AllowedMentions.none(),
        )
        self.store = store

    @override
    async def setup_hook(self) -> None:
        rng = secrets.SystemRandom()
        await self.add_cog(Awards(self.store))
        ask = Ask(speech=Speech(Kokoro()), store=self.store, rng=rng)
        await self.add_cog(ask)
        draw = Draw(rng=rng)
        await self.add_cog(draw)
        ask.drawing = draw.skill
        draw.turn = ask.plan
        draw.record = ask.remember
        await self.add_cog(Aura(self.store, rng, ask))
        await self.add_cog(Profiles(self.store))
        await self.add_cog(Court(self.store, rng, ask))
        await self.add_cog(Quips(self.store, rng, ask))
        await self.add_cog(Party(self.store, rng, ask))
        await self.add_cog(Fortune(rng, ask))
        await self.add_cog(Art(rng))
        await self.add_cog(Arcade(self.store, rng))
        await self.add_cog(Tabletop(self.store, rng))
        capy = Capy(self, self.store, rng, ask)
        ask.status = capy.status_for
        ask.dream = capy.reply_ask_dream
        capy.pictures = draw.quiet
        assert ask.drawing == draw.skill, "ask draws through the cog"
        assert capy.pictures == draw.quiet, "capy draws quietly"
        await self.add_cog(capy)
        await self.add_cog(About(self, capy.summary_for))

    @override
    def get_channel(
        self, channel_id: int, /
    ) -> "GuildChannel | discord.Thread | discord.abc.PrivateChannel | None":
        channel = super().get_channel(channel_id)
        result = channel if can_post(channel) else None
        assert result is None or result is channel, "channel is unchanged"
        assert result is None or can_post(result), "channel is allowed"
        return result

    @override
    async def process_commands(self, message: discord.Message, /) -> None:
        if not can_post(message.channel):
            return
        assert can_post(message.channel), "channel is allowed"
        assert self.description == messages.BOT_DESCRIPTION, "description is set"
        if not message.content.startswith("?") and await continuation(
            message, self.user
        ):
            ctx = await self.get_context(message)
            ctx.command = self.get_command("ask")
            await self.invoke(ctx)
            return
        await super().process_commands(message)

    async def on_ready(self) -> None:
        line = f"online as {self.user}\n"
        assert line.startswith("online as "), "line starts with online"
        assert line.endswith("\n"), "line ends with a newline"
        _ = sys.stdout.write(line)

    @override
    async def on_command_error(
        self, ctx: commands.Context[Any], error: commands.CommandError
    ) -> None:
        reply = error_reply(error)
        if reply == messages.COMMAND_FAILED:
            log.error("Command failed", exc_info=error)
        command = ctx.command
        assert reply is None or len(reply) > 0, "reply has text"
        assert command is None or command.qualified_name, "command has a name"
        if reply:
            actions = (
                [] if command is None else [menus.help_for(command.qualified_name)]
            )
            view = ui.card(reply, ui.colour_of(command), actions=actions)
            await ui.show(ctx, view, reply=False)


def build_bot() -> FriendBot:
    bot = FriendBot(Store(db_path()))
    assert bot.description == messages.BOT_DESCRIPTION, "description is set"
    assert bot.help_command is not None, "help command is set"
    return bot
