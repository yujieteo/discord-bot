import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest

from friendbot import capy as capy_module
from friendbot import menus, messages, ui
from friendbot.capy import Capy, GiftJudgement
from friendbot.scenes import SCENE_WINDOW, Scene, SceneGift, can_pair, scene_text
from friendbot.storage import CapyEvent, Store
from tests.test_capy import stub_capy


def test_pair_window_and_contributors() -> None:
    first = SceneGift(1, 7, "a crown", 100)
    assert can_pair(first, SceneGift(2, 8, "a spoon", 100 + SCENE_WINDOW))
    assert not can_pair(first, SceneGift(2, 8, "a spoon", 101 + SCENE_WINDOW))
    assert not can_pair(first, SceneGift(2, 7, "a spoon", 101))
    assert not can_pair(first, SceneGift(2, 8, "a spoon", 99))
    assert not can_pair(None, SceneGift(2, 8, "a spoon", 101))


def test_scene_text_escapes_user_content() -> None:
    scene = Scene(
        1, SceneGift(1, 7, "<@everyone> **crown**", 1), SceneGift(2, 8, "a spoon", 2)
    )
    text = scene_text(scene)
    assert "@everyone" not in text
    assert "**crown**" not in text
    assert "<@7>" in text
    assert "<@8>" in text
    assert text == scene_text(scene)


def test_scene_is_saved_and_scoped_to_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def gain(*_: object, **__: object) -> int:
        return 20

    monkeypatch.setattr(capy_module, "gift_hp", gain)
    monkeypatch.setattr(capy_module.time, "time", lambda: 1000)
    path = tmp_path / "bot.db"
    capy = stub_capy([])
    capy.store = Store(path)
    judgement = GiftJudgement(5, food=False, wish=False, reaction="A gift.")
    first = capy.apply_gift(1, 7, "a crown", judgement)
    second = capy.apply_gift(1, 8, "a spoon", judgement)
    assert messages.SCENE_INVITE not in first.frames[0]
    assert messages.SCENE_INVITE not in second.frames[0]
    assert first.change == 20
    assert second.change == 30
    assert "#1:" in second.frames[0]
    assert "a crown" in second.frames[0]
    assert "a spoon" in second.frames[0]
    restarted = Store(path)
    saved = restarted.capy_scenes(1, 10)
    assert len(saved) == 1
    assert saved[0].first.user == 7
    assert saved[0].second.user == 8
    assert restarted.capy_scene(2, saved[0].id) is None
    assert restarted.capy_scenes(2, 10) == []


def test_remix_validates_server_and_passes_selected_scene(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capy = stub_capy([])
    first = SceneGift(1, 7, "a crown", 1)
    second = SceneGift(2, 8, "a spoon", 2)
    scene = Scene(5, first, second)
    give = AsyncMock()
    show = AsyncMock()

    def select(guild: int, number: int) -> Scene | None:
        return scene if guild == 1 and number == 5 else None

    monkeypatch.setattr(capy.store, "capy_scene", select)
    monkeypatch.setattr(capy, "give_gift", give)
    monkeypatch.setattr(capy_module.ui, "show", show)
    ctx = SimpleNamespace(guild=SimpleNamespace(id=1))
    asyncio.run(cast("Any", Capy.remix.callback)(capy, ctx, 5, gift="a bowl"))
    give.assert_awaited_once_with(ctx, "a bowl", source=scene)
    asyncio.run(cast("Any", Capy.remix.callback)(capy, ctx, 6, gift="a bowl"))
    assert give.await_count == 1
    assert show.await_count == 1


def test_enriched_scene_is_stored_without_cross_server_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capy = stub_capy([])
    capy.store = Store(tmp_path / "bot.db")
    judgement = GiftJudgement(5, food=False, wish=False, reaction="A gift.")
    _ = capy.apply_gift(1, 7, "a crown", judgement)
    result = capy.apply_gift(1, 8, "a spoon", judgement)
    assert result.scene is not None
    monkeypatch.setattr(
        capy.voice, "shared_scene", AsyncMock(return_value="The spoon crowns capy.")
    )
    asyncio.run(capy.enrich_scene(1, result.scene, result.frames))
    assert "The spoon crowns capy." in result.frames[0]
    saved = Store(tmp_path / "bot.db").capy_scene(1, result.scene.id)
    assert saved is not None
    assert saved.story == "The spoon crowns capy."
    capy.store.capy_scene_story(2, result.scene.id, "Wrong server.")
    assert capy.store.capy_scene(1, result.scene.id) == saved


def test_scene_storage_upgrades_existing_database(tmp_path: Path) -> None:
    path = tmp_path / "bot.db"
    store = Store(path)
    store.db.execute("DROP TABLE capy_scenes").close()
    store.db.execute(
        "CREATE TABLE capy_scenes (id INTEGER PRIMARY KEY, guild_id INTEGER NOT NULL,"
        " first_gift INTEGER NOT NULL, second_gift INTEGER NOT NULL UNIQUE)"
    ).close()
    store.db.commit()
    store.db.close()
    upgraded = Store(path)
    names = [row[1] for row in upgraded.db.execute("PRAGMA table_info(capy_scenes)")]
    assert "story" in names
    assert upgraded.capy_scenes(1, 10) == []


def test_gift_handler_saves_scene_and_remix_attribution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capy = stub_capy([])
    judgement = GiftJudgement(5, food=False, wish=False, reaction="A gift.")
    monkeypatch.setattr(capy, "judge", AsyncMock(return_value=judgement))
    monkeypatch.setattr(capy, "reply_dream", AsyncMock(return_value=False))
    model = AsyncMock(return_value="The spoon crowns capy.")
    monkeypatch.setattr(capy.voice, "shared_scene", model)
    replies = AsyncMock()
    monkeypatch.setattr(capy, "reply_frames", replies)

    def gain(*_: object, **__: object) -> int:
        return 20

    monkeypatch.setattr(capy_module, "gift_hp", gain)

    @asynccontextmanager
    async def typing() -> AsyncGenerator[None]:
        yield

    ctx = SimpleNamespace(
        guild=SimpleNamespace(id=1),
        channel=SimpleNamespace(id=10),
        author=SimpleNamespace(id=7, display_name="Sam"),
        typing=typing,
    )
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


def test_museum_scene_picker_targets_the_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capy = stub_capy([])
    judgement = GiftJudgement(5, food=False, wish=False, reaction="A gift.")

    def gain(*_: object, **__: object) -> int:
        return 20

    monkeypatch.setattr(capy_module, "gift_hp", gain)
    _ = capy.apply_gift(1, 7, "a crown", judgement)
    _ = capy.apply_gift(1, 8, "a spoon", judgement)
    _ = capy.apply_gift(1, 7, "a bowl", judgement)
    show = AsyncMock()
    monkeypatch.setattr(capy_module.ui, "show", show)
    ctx = SimpleNamespace(guild=SimpleNamespace(id=1))
    asyncio.run(cast("Any", Capy.museum.callback)(capy, ctx))
    assert show.await_args is not None
    view = cast("ui.Card", show.await_args.args[1])
    assert len(view.pages) == 3
    assert view.picks[0] == []
    assert view.picks[1] == [menus.remix_scene(2)]
    assert view.picks[2] == [menus.remix_scene(1)]
    view.page = 1
    view.build()
    picks = [item for item in view.walk_children() if isinstance(item, ui.PickMenu)]
    assert len(picks) == 1
    assert picks[0].choices[0].command == "remix 2"


def test_gift_reply_is_posted_before_scene_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capy = stub_capy([])
    judgement = GiftJudgement(5, food=False, wish=False, reaction="A gift.")
    _ = capy.apply_gift(1, 7, "a crown", judgement)
    result = capy.apply_gift(1, 8, "a spoon", judgement)
    assert result.scene is not None
    posted: list[str] = []
    sent_view: list[ui.Card] = []
    message = SimpleNamespace(edit=AsyncMock())

    async def reply(
        _ctx: object,
        frames: list[str],
        _delay: float,
        actions: list[ui.Action],
        capture: list[ui.Card],
    ) -> object:
        posted.append(frames[-1])
        view = ui.card(frames[-1], ui.CAPY, actions=actions)
        sent_view.append(view)
        capture.append(view)
        return message

    async def make_scene(_first: str, _second: str) -> str:
        assert len(posted) == 1
        assert "The spoon crowns capy." not in posted[0]
        return "The spoon crowns capy."

    monkeypatch.setattr(capy, "reply_frames", reply)
    monkeypatch.setattr(capy.voice, "shared_scene", make_scene)
    ctx = cast("Any", SimpleNamespace())
    asyncio.run(capy.post_gift(ctx, 1, result, result.frames))
    assert "The spoon crowns capy." in result.frames[0]
    assert message.edit.await_args is not None
    assert message.edit.await_args.kwargs["view"] is sent_view[0]
    assert "The spoon crowns capy." in sent_view[0].pages[0]
    assert menus.remix_scene(result.scene.id) in sent_view[0].actions


def test_remix_uses_selected_scene_when_no_new_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capy = stub_capy([])
    judgement = GiftJudgement(5, food=False, wish=False, reaction="A gift.")
    monkeypatch.setattr(capy, "judge", AsyncMock(return_value=judgement))
    monkeypatch.setattr(capy, "reply_dream", AsyncMock(return_value=False))
    model = AsyncMock(return_value="The spoon crowns the bowl.")
    monkeypatch.setattr(capy.voice, "shared_scene", model)
    replies = AsyncMock(return_value=None)
    monkeypatch.setattr(capy, "reply_frames", replies)

    def gain(*_: object, **__: object) -> int:
        return 20

    monkeypatch.setattr(capy_module, "gift_hp", gain)
    _ = capy.apply_gift(1, 7, "a paper crown", judgement)
    created = capy.apply_gift(1, 8, "a spoon", judgement)
    assert created.scene is not None

    @asynccontextmanager
    async def typing() -> AsyncGenerator[None]:
        yield

    ctx = SimpleNamespace(
        guild=SimpleNamespace(id=1),
        channel=SimpleNamespace(id=10),
        author=SimpleNamespace(id=8, display_name="Alex"),
        typing=typing,
    )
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


def test_remix_stories_survive_restart_and_late_results(tmp_path: Path) -> None:
    path = tmp_path / "bot.db"
    store = Store(path)
    _ = store.capy_state(1, 10)
    _ = store.capy_event(1, CapyEvent(7, "gift", "a hat", 0), 10)
    first = store.capy_recent_gift(1)
    assert first is not None
    store.capy_add_remix(1, 42, first)
    _ = store.capy_event(1, CapyEvent(8, "gift", "a cup", 0), 11)
    second = store.capy_recent_gift(1)
    assert second is not None
    store.capy_add_remix(1, 42, second)
    store.capy_remix_story(1, second.id, "The cup floats.")
    store.capy_remix_story(1, first.id, "The hat returns late.")
    store.capy_remix_story(2, second.id, "Wrong server.")
    saved = Store(path).capy_latest_remix(1, 42)
    assert saved is not None
    assert saved.gift == second
    assert saved.story == "The cup floats."
    assert Store(path).capy_latest_remix(2, 42) is None


def test_remix_story_column_upgrades_without_losing_records(tmp_path: Path) -> None:
    path = tmp_path / "bot.db"
    store = Store(path)
    _ = store.capy_state(1, 10)
    _ = store.capy_event(1, CapyEvent(7, "gift", "a hat", 0), 10)
    gift = store.capy_recent_gift(1)
    assert gift is not None
    store.db.execute("DROP TABLE capy_remixes").close()
    store.db.execute(
        "CREATE TABLE capy_remixes (guild_id INTEGER NOT NULL,"
        " scene_id INTEGER NOT NULL, gift_id INTEGER NOT NULL UNIQUE)"
    ).close()
    store.db.execute(
        "INSERT INTO capy_remixes (guild_id, scene_id, gift_id) VALUES (1, 42, ?)",
        (gift.id,),
    ).close()
    store.db.commit()
    store.db.close()
    upgraded = Store(path)
    saved = upgraded.capy_latest_remix(1, 42)
    assert saved is not None
    assert saved.gift == gift
    assert saved.story == ""
