import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from friendbot.app import build_bot
from friendbot.capy import Capy

COGS = {
    "About",
    "Arcade",
    "Art",
    "Ask",
    "Aura",
    "Awards",
    "Capy",
    "Court",
    "Draw",
    "Execute",
    "Fortune",
    "Party",
    "Profiles",
    "Quips",
    "Review",
    "Tabletop",
}
COMMANDS = {"art", "ask", "execute", "four", "help", "review", "wyr"}


async def no_loop(_capy: Capy) -> None:
    await asyncio.sleep(0)


class SetupHookTests(unittest.IsolatedAsyncioTestCase):
    async def test_setup_hook_loads_every_cog(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bot.db"
            with (
                patch.dict(os.environ, {"DISCORD_BOT_DB": str(path)}),
                patch.object(Capy, "cog_load", no_loop),
            ):
                bot = build_bot()
                await bot.setup_hook()
                loaded = set(bot.cogs)
                names = {command.name for command in bot.commands}
                capy = bot.get_cog("Capy")
                assert isinstance(capy, Capy)
                assert not capy.capy_loop.is_running()
                await bot.close()
            assert path.exists()
        assert loaded == COGS, loaded ^ COGS
        assert names >= COMMANDS, COMMANDS - names


if __name__ == "__main__":
    _ = unittest.main()
