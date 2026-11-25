import asyncio
import os
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import override
from unittest.mock import patch

from friendbot import about

VERSION = re.compile(r"[0-9a-f]{7,} \(\d{4}-\d{2}-\d{2}\)")
NAMES = ("-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false")


async def git(*args: str) -> None:
    program = shutil.which("git")
    assert program is not None, "the test needs git"
    process = await asyncio.create_subprocess_exec(program, *NAMES, *args)
    assert await process.wait() == 0, args


class GitVersionTests(unittest.IsolatedAsyncioTestCase):
    @override
    def setUp(self) -> None:
        env = {k: v for k, v in os.environ.items() if k != "CAPYSLOP_VERSION"}
        stack = patch.dict(os.environ, env, clear=True)
        _ = stack.start()
        self.addCleanup(stack.stop)

    async def test_env_var_wins(self) -> None:
        os.environ["CAPYSLOP_VERSION"] = "abc1234 (2026-11-25)"
        with patch.object(about.shutil, "which") as which:
            assert await about.git_version() == "abc1234 (2026-11-25)"
        which.assert_not_called()

    async def test_reads_hash_and_date_from_git(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            await git("init", "-q", folder)
            await git("-C", folder, "commit", "-q", "--allow-empty", "-m", "x")
            version = await about.git_version(Path(folder))
        assert VERSION.fullmatch(version), version

    async def test_folder_without_git_history_is_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as folder, self.assertLogs(about.log):
            assert await about.git_version(Path(folder)) == about.UNKNOWN

    async def test_missing_git_is_unknown(self) -> None:
        with patch.object(about.shutil, "which", return_value=None):
            assert await about.git_version() == about.UNKNOWN

    async def test_slow_git_is_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            slow = Path(folder) / "git"
            _ = slow.write_text("#!/bin/sh\nexec sleep 5\n")
            slow.chmod(0o700)
            with (
                patch.object(about.shutil, "which", return_value=str(slow)),
                patch.object(about, "GIT_TIMEOUT", 0.1),
                self.assertLogs(about.log),
            ):
                assert await about.git_version(Path(folder)) == about.UNKNOWN


if __name__ == "__main__":
    _ = unittest.main()
