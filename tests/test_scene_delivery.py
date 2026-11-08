import asyncio
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest

from friendbot import capy as capy_module
from friendbot import menus, ui
from friendbot.capy import Capy, GiftJudgement
from tests.test_capy import gift_context, stub_capy


def scene_capy(
    monkeypatch: pytest.MonkeyPatch, story: str
) -> tuple[Capy, AsyncMock, AsyncMock]:
    capy = stub_capy([])
    judgement = GiftJudgement(5, food=False, wish=False, reaction="A gift.")
    monkeypatch.setattr(capy, "judge", AsyncMock(return_value=judgement))
    monkeypatch.setattr(capy, "reply_dream", AsyncMock(return_value=False))
    model = AsyncMock(return_value=story)
    monkeypatch.setattr(capy.voice, "shared_scene", model)
    replies = AsyncMock()
    monkeypatch.setattr(capy, "reply_frames", replies)

    def gain(*_: object, **__: object) -> int:
        return 20

    monkeypatch.setattr(capy_module, "gift_hp", gain)
    return capy, model, replies


def test_gift_handler_saves_scene_and_remix_attribution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capy, model, replies = scene_capy(monkeypatch, "The spoon crowns capy.")

    ctx = gift_context()
    asyncio.run(capy.give_gift(cast("Any", ctx), "a crown"))
    ctx.author = SimpleNamespace(id=8, display_name="Alex")
    asyncio.run(capy.give_gift(cast("Any", ctx), "a spoon"))
    scene = capy.store.capy_scene(1, 1)
    assert scene is not None
    assert scene.story == "The spoon crowns capy."
    assert replies.await_args is not None
    assert "The spoon crowns capy." in replies.await_args.args[1][0]
    actions = replies.await_args.args[3]
    assert menus.remix_scene(scene.id) in actions
    assert menus.remix_scene(scene.id).command == "remix 1"
    assert len(menus.remix_scene(scene.id).fields) == 1
    ctx.author = SimpleNamespace(id=7, display_name="Sam")
    asyncio.run(capy.give_gift(cast("Any", ctx), "a bowl", scene))
    assert replies.await_args is not None
    assert "Inspired by museum scene #1." in replies.await_args.args[1][0]
    assert model.await_count == 2
    model.assert_awaited_with(
        "a spoon", "a bowl", context="a crown; a spoon; The spoon crowns capy."
    )
    callback = capy.store.capy_latest_remix(1, 1)
    assert callback is not None
    assert callback.gift.text == "a bowl"
    assert callback.story == "The spoon crowns capy."
    assert capy.store.capy_latest_remix(2, 1) is None
    assert "a bowl" in capy.museum_scene(1, scene)
    assert "The spoon crowns capy." in capy.museum_scene(1, scene)


class SceneDelivery:
    def __init__(self) -> None:
        super().__init__()
        self.posted: list[str] = []
        self.sent_view: list[ui.Card] = []
        self.message = SimpleNamespace(edit=AsyncMock())

    async def reply(
        self,
        _ctx: object,
        frames: list[str],
        _delay: float,
        actions: list[ui.Action],
        capture: list[ui.Card],
    ) -> object:
        self.posted.append(frames[-1])
        view = ui.card(frames[-1], ui.CAPY, actions=actions)
        self.sent_view.append(view)
        capture.append(view)
        return self.message

    async def make_scene(self, _first: str, _second: str) -> str:
        assert len(self.posted) == 1
        assert "The spoon crowns capy." not in self.posted[0]
        return "The spoon crowns capy."


def test_gift_reply_is_posted_before_scene_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capy = stub_capy([])
    judgement = GiftJudgement(5, food=False, wish=False, reaction="A gift.")
    _ = capy.apply_gift(1, 7, "a crown", judgement)
    result = capy.apply_gift(1, 8, "a spoon", judgement)
    assert result.scene is not None
    delivery = SceneDelivery()
    monkeypatch.setattr(capy, "reply_frames", delivery.reply)
    monkeypatch.setattr(capy.voice, "shared_scene", delivery.make_scene)
    ctx = cast("Any", SimpleNamespace())
    asyncio.run(capy.post_gift(ctx, 1, result, result.frames))
    assert "The spoon crowns capy." in result.frames[0]
    assert delivery.message.edit.await_args is not None
    assert delivery.message.edit.await_args.kwargs["view"] is delivery.sent_view[0]
    assert "The spoon crowns capy." in delivery.sent_view[0].pages[0]
    assert menus.remix_scene(result.scene.id) in delivery.sent_view[0].actions


def test_remix_uses_selected_scene_when_no_new_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capy, model, replies = scene_capy(monkeypatch, "The spoon crowns the bowl.")
    replies.return_value = None
    judgement = GiftJudgement(5, food=False, wish=False, reaction="A gift.")
    _ = capy.apply_gift(1, 7, "a paper crown", judgement)
    created = capy.apply_gift(1, 8, "a spoon", judgement)
    assert created.scene is not None

    ctx = gift_context(8, "Alex")
    asyncio.run(capy.give_gift(cast("Any", ctx), "a bowl", created.scene))
    model.assert_awaited_once_with(
        "a spoon", "a bowl", context="a paper crown; a spoon"
    )
    assert replies.await_args is not None
    assert "The spoon crowns the bowl." in replies.await_args.args[1][0]
    assert len(capy.store.capy_scenes(1, 10)) == 1
    callback = capy.store.capy_latest_remix(1, created.scene.id)
    assert callback is not None
    assert callback.gift.text == "a bowl"
