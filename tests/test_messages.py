import asyncio
import re
import shutil

import pytest

from friendbot.ask import COSY, COSY_FUNNY, PERSONA
from friendbot.capy import GIFT_PROMPT
from friendbot.court import JUDGE_PROMPT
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


def test_capy_voice_has_no_brainrot_slang() -> None:
    slang = re.compile(r"\b(fr|ngl|no cap|lowkey|bestie|bussin|skibidi|rizz|stonks)\b")
    texts = [*sample_messages().values(), PERSONA, GIFT_PROMPT, JUDGE_PROMPT]
    assert not [t for t in texts if slang.search(t)]
    assert COSY in PERSONA
    assert "funny" not in PERSONA
    assert all(COSY_FUNNY in t for t in (GIFT_PROMPT, JUDGE_PROMPT))
