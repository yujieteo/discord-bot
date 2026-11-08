import asyncio
import re
import shutil

import pytest

from friendbot.ask import CAPY_ETHOS, COSY_FUNNY, PERSONA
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
    assert "You are Grandpa" in PERSONA
    assert "funny" not in PERSONA
    assert all(COSY_FUNNY in t for t in (GIFT_PROMPT, JUDGE_PROMPT))


def test_shared_ethos_is_present_in_persona_gift_and_court() -> None:
    assert CAPY_ETHOS in PERSONA
    assert CAPY_ETHOS in GIFT_PROMPT
    assert CAPY_ETHOS in JUDGE_PROMPT
    assert "fictional game claims" in JUDGE_PROMPT
    assert "Do not use guilt" in CAPY_ETHOS
    assert "Be honest about uncertainty" in CAPY_ETHOS
    assert "do not invent real facts" in CAPY_ETHOS.lower()
