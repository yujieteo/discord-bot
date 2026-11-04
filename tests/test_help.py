from typing import Any

from discord.ext import commands

from friendbot import app


def all_commands() -> list[commands.Command[Any, ..., Any]]:
    found: list[commands.Command[Any, ..., Any]] = []
    for name in dir(app):
        cog = getattr(app, name)
        if isinstance(cog, type) and issubclass(cog, commands.Cog):
            for command in cog.__cog_commands__:
                found.append(command)
                if isinstance(command, commands.Group):
                    found.extend(command.walk_commands())
    return found


def test_every_command_has_help() -> None:
    found = all_commands()
    names = {c.qualified_name for c in found}
    assert {"givecapy", "play", "wants", "capy", "ask", "about", "museum"} <= names
    assert {"aura", "auraboard"} <= names
    assert {"buy", "sell", "portfolio", "market"} <= names
    assert [c.qualified_name for c in found if not c.help] == []
