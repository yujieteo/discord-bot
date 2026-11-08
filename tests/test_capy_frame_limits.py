import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock

import pytest

from friendbot import ui
from friendbot.limits import ALL_BOTS, CAPYSLOP_ONLY, TEXACKERS
from tests.test_capy import stub_capy

if TYPE_CHECKING:
    from discord.ext import commands

OTHER = 5
FRAMES = ["Capy finds an orange.", "Capy keeps the orange."]


def frame_context(number: int) -> tuple[SimpleNamespace, SimpleNamespace]:
    message = SimpleNamespace(edit=AsyncMock())
    guild = SimpleNamespace(id=TEXACKERS)
    ctx = SimpleNamespace(
        channel=SimpleNamespace(id=number, guild=guild),
        guild=guild,
        reply=AsyncMock(return_value=message),
    )
    return ctx, message


def test_blocked_frames_never_post_edit_or_sleep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capy = stub_capy([])
    sleep = AsyncMock()
    monkeypatch.setattr(capy, "sleep", sleep)
    ctx, message = frame_context(OTHER)
    capture: list[ui.Card] = []
    result = asyncio.run(
        capy.reply_frames(
            cast("commands.Context[commands.Bot]", ctx), FRAMES, 0.25, capture=capture
        )
    )
    assert result is None
    assert capture == []
    ctx.reply.assert_not_called()
    message.edit.assert_not_called()
    sleep.assert_not_called()


@pytest.mark.parametrize("number", [CAPYSLOP_ONLY, ALL_BOTS])
def test_allowed_frames_post_then_edit_one_message(
    monkeypatch: pytest.MonkeyPatch, number: int
) -> None:
    capy = stub_capy([])
    sleep = AsyncMock()
    monkeypatch.setattr(capy, "sleep", sleep)
    ctx, message = frame_context(number)
    capture: list[ui.Card] = []
    result = asyncio.run(
        capy.reply_frames(
            cast("commands.Context[commands.Bot]", ctx), FRAMES, 0.25, capture=capture
        )
    )
    assert result is message
    ctx.reply.assert_awaited_once()
    message.edit.assert_awaited_once()
    sleep.assert_awaited_once_with(0.25)
    assert ctx.reply.await_args is not None
    assert message.edit.await_args is not None
    first = cast("ui.Card", ctx.reply.await_args.kwargs["view"])
    final = cast("ui.Card", message.edit.await_args.kwargs["view"])
    assert first.pages == [FRAMES[0]]
    assert final.pages == [FRAMES[1]]
    assert first.message is final.message is message
    assert capture == [final]
    assert ctx.reply.await_args.kwargs["allowed_mentions"] is ui.NONE
    assert message.edit.await_args.kwargs["allowed_mentions"] is ui.NONE
