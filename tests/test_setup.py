import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from friendbot.app import build_bot

COMMANDS = {
    "about",
    "ask",
    "autotts",
    "c",
    "capy",
    "capywordle",
    "choir",
    "clip",
    "cryptic",
    "debug",
    "draw",
    "filters",
    "gameshow",
    "help",
    "intro",
    "join",
    "karaoke",
    "leave",
    "menu",
    "pause",
    "play",
    "priorities",
    "queue",
    "s",
    "sing",
    "skip",
    "skit",
    "stop",
    "super",
    "tex",
    "translate",
    "tts",
    "typst",
    "voice",
    "wordle",
    "wordle_analyse",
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
