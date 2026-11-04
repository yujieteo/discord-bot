import os
import random
from pathlib import Path
from typing import Any

import discord
from discord.ext import commands

from friendbot import messages
from friendbot.about import About
from friendbot.ask import Ask
from friendbot.awards import Awards
from friendbot.boss import Boss
from friendbot.capy import Capy
from friendbot.choose import Choose
from friendbot.court import Court
from friendbot.dice import Dice
from friendbot.duels import Duels
from friendbot.eightball import EightBall
from friendbot.missions import Missions
from friendbot.profiles import Profiles
from friendbot.storage import Store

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
            intents=intents,
            allowed_mentions=discord.AllowedMentions.none(),
        )
        self.store = store

    async def setup_hook(self) -> None:
        rng = random.Random()  # noqa: S311
        await self.add_cog(EightBall(self.store, rng))
        await self.add_cog(Choose(rng))
        await self.add_cog(Dice(rng))
        await self.add_cog(Awards(self.store))
        await self.add_cog(Duels(self.store, rng))
        await self.add_cog(Profiles(self.store))
        ask = Ask()
        await self.add_cog(ask)
        await self.add_cog(Court(self.store, rng, ask))
        await self.add_cog(Missions(self.store, rng))
        await self.add_cog(Boss(self.store))
        capy = Capy(self, self.store, rng, ask)
        ask.status = capy.status_for
        await self.add_cog(capy)
        await self.add_cog(About(self, capy.summary_for))
        await self.tree.sync()

    async def on_ready(self) -> None:
        print(f"online as {self.user}")

    async def on_command_error(
        self, ctx: commands.Context[Any], error: commands.CommandError
    ) -> None:
        reply = error_reply(error)
        if reply:
            await ctx.send(reply)


def build_bot() -> FriendBot:
    bot = FriendBot(Store(db_path()))

    @bot.tree.command(name="ping", description="Reply with pong")
    async def ping(interaction: discord.Interaction) -> None:
        await interaction.response.send_message("pong")

    return bot
