import asyncio
import shutil

import pytest

from friendbot.lint import binary_path, lint_text
from friendbot.messages import sample_messages


def test_every_fixed_message_passes_goosemarklint() -> None:
    if shutil.which(binary_path()) is None:
        pytest.fail(
            f"goosemarklint is missing ({binary_path()}). "
            "Run inside nix develop or set GOOSEMARKLINT."
        )
    bad: list[str] = []

    async def run() -> None:
        for name, text in sample_messages().items():
            report = await lint_text(text)
            assert report is not None, f"goosemarklint failed on {name}"
            bad.extend(f"{name}: {f.rule}: {f.message}" for f in report.errors)

    asyncio.run(run())
    assert not bad, "\n".join(bad)
