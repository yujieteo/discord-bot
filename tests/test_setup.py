import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from friendbot.app import build_bot

COMMANDS = {
    "art",
    "ask",
    "autotts",
    "c",
    "choir",
    "clip",
    "execute",
    "filters",
    "four",
    "gameshow",
    "hanabi",
    "help",
    "intro",
    "join",
    "leave",
    "menu",
    "pause",
    "play",
    "queue",
    "review",
    "s",
    "sing",
    "skip",
    "skit",
    "stop",
    "super",
    "translate",
    "tts",
    "voice",
    "wordle",
    "wyr",
}


class SetupHookTests(unittest.IsolatedAsyncioTestCase):
    async def test_setup_hook_loads_cogs_and_commands(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bot.db"
            with patch.dict(os.environ, {"DISCORD_BOT_DB": str(path)}):
                bot = build_bot()
                await bot.setup_hook()
                loaded = set(bot.cogs)
                names = {command.name for command in bot.commands}
                await bot.close()
            assert path.exists()
        assert loaded
        assert names >= COMMANDS, COMMANDS - names


if __name__ == "__main__":
    unittest.main()
