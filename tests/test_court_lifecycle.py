import asyncio
import random
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest

from friendbot import court as court_module
from friendbot.ask import Ask
from friendbot.court import Court, Judgement
from friendbot.storage import Store


def typing() -> nullcontext[None]:
    return nullcontext()


def context() -> tuple[Any, Any]:
    ctx = SimpleNamespace(
        channel=SimpleNamespace(id=10),
        author=SimpleNamespace(id=1, display_name="Sam"),
        send=AsyncMock(),
        typing=typing,
    )
    defendant = SimpleNamespace(
        id=2, display_name="Alex", bot=False, guild=SimpleNamespace(id=1)
    )
    return ctx, defendant


@pytest.mark.parametrize("stage", ["opening", "judge", "verdict"])
@pytest.mark.parametrize("failure", [RuntimeError, asyncio.CancelledError])
def test_case_cleanup_survives_send_model_failure_and_cancellation(
    monkeypatch: pytest.MonkeyPatch, stage: str, failure: type[BaseException]
) -> None:
    court = Court(Store(":memory:"), random.Random(1), Ask("http://stub"))
    ctx, defendant = context()
    error = failure("interrupted")

    async def show(*_: object, **__: object) -> None:
        assert defendant.id in court.cases
        if stage == "opening":
            raise error
        court.cases[defendant.id].defence.set_result("The orange rolled away.")

    judge = AsyncMock(return_value=Judgement("NOT GUILTY", "the orange has spoken."))
    if stage == "judge":
        judge.side_effect = error
    if stage == "verdict":
        ctx.send.side_effect = error
    monkeypatch.setattr(court_module.ui, "show", show)
    monkeypatch.setattr(court, "judge", judge)
    with pytest.raises(failure, match="interrupted"):
        asyncio.run(
            cast("Any", Court.court.callback)(
                court, ctx, defendant, claim="hid the orange"
            )
        )
    assert not court.cases
    assert judge.await_count == (stage != "opening")
