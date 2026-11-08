import asyncio
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import pytest

from friendbot import capy as capy_module
from friendbot import menus, messages
from friendbot.capy import Capy, GiftJudgement, gift_actions
from friendbot.continuity import PROJECTS, project_text
from friendbot.lint import lint_text
from tests.test_capy import stub_capy


def test_gifts_connect_to_project_milestones_and_complete_without_restarting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capy = stub_capy([])
    monkeypatch.setattr(capy_module.time, "time", lambda: 1000)
    _ = capy.store.start_capy_project(1, 7, "young_male", 1000)
    normal = GiftJudgement(5, food=False, wish=False, reaction="a quiet gift.")
    first = capy.apply_gift(1, 7, "a tiny umbrella", normal)
    project = capy.store.capy_project(1, 7, "young_male")
    assert project is not None
    assert project.progress == 1
    assert project.status == "active"
    assert "Orange-powered prototype" in first.frames[0]
    assert "1/3" in first.frames[0]
    assert gift_actions(first) == [menus.GIVE, menus.WANTS, menus.MUSEUM]
    assert messages.COMBO_INVITE not in first.frames[0]
    assert messages.SCENE_INVITE not in first.frames[0]
    second = capy.apply_gift(1, 8, "a little wheel", normal)
    assert "Orange-powered prototype" not in second.frames[0]
    wish = GiftJudgement(5, food=False, wish=True, reaction="a wish granted.")
    third = capy.apply_gift(1, 7, "an orange", wish, new_wish="a smooth stone")
    assert third.scene is not None
    project = capy.store.capy_project(1, 7, "young_male")
    assert project is not None
    assert project.progress == 3
    assert project.status == "completed"
    assert "completed, 3/3" in third.frames[0]
    fourth = capy.apply_gift(1, 7, "a soft leaf", normal)
    assert "Orange-powered prototype" not in fourth.frames[0]
    assert capy.store.capy_project(1, 7, "young_male") == project
    assert capy.store.capy_project(2, 7, "young_male") is None


@pytest.mark.parametrize("persona", PROJECTS)
def test_no_project_is_created_just_by_giving_a_gift(persona: str) -> None:
    capy = stub_capy([])
    result = capy.apply_gift(
        1, 7, "a leaf", GiftJudgement(5, food=False, wish=False, reaction="a leaf.")
    )
    assert result.applied
    assert capy.store.capy_project(1, 7, persona) is None


def test_project_controls_allow_finish_stop_and_explicit_restart() -> None:
    async def run() -> None:
        capy = stub_capy([])
        ctx = SimpleNamespace(guild=SimpleNamespace(id=1), author=SimpleNamespace(id=7))
        command = cast("Any", Capy.capyproject.callback)
        with patch("friendbot.capy.ui.show", AsyncMock()):
            await command(capy, ctx, "start", capy="Pip")
            original = capy.store.capy_project(1, 7, "young_male")
            assert original is not None
            assert original.status == "active"
            await command(capy, ctx, "finish", capy="Pip")
            finished = capy.store.capy_project(1, 7, "young_male")
            assert finished is not None
            assert finished.status == "completed"
            assert finished.progress == 0
            await command(capy, ctx, "start", capy="Pip")
            assert capy.store.capy_project(1, 7, "young_male") == finished
            await command(capy, ctx, "restart", capy="Pip")
            restarted = capy.store.capy_project(1, 7, "young_male")
            assert restarted is not None
            assert restarted.status == "active"
            await command(capy, ctx, "stop", capy="Pip")
            stopped = capy.store.capy_project(1, 7, "young_male")
            assert stopped is not None
            assert stopped.status == "stopped"
            _ = capy.store.advance_capy_projects(1, 7, "gift", stopped.started_at)
            assert capy.store.capy_project(1, 7, "young_male") == stopped

    asyncio.run(run())


def test_invalid_or_private_project_commands_do_not_write() -> None:
    async def run() -> None:
        capy = stub_capy([])
        command = cast("Any", Capy.capyproject.callback)
        server = SimpleNamespace(
            guild=SimpleNamespace(id=1), author=SimpleNamespace(id=7)
        )
        private = SimpleNamespace(guild=None, author=server.author)
        before = capy.store.db.total_changes
        with patch("friendbot.capy.ui.show", AsyncMock()):
            await command(capy, server, "start", capy="Pip or Karen")
            await command(capy, server, "erase", capy="Pip")
            await command(capy, private, "start", capy="Pip")
        assert capy.store.db.total_changes == before

    asyncio.run(run())


def test_shared_scene_credits_both_members_without_showing_their_private_project(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capy = stub_capy([])
    monkeypatch.setattr(capy_module.time, "time", lambda: 1000)
    _ = capy.store.start_capy_project(1, 7, "young_male", 1000)
    _ = capy.store.start_capy_project(1, 8, "young_female", 1000)
    normal = GiftJudgement(5, food=False, wish=False, reaction="a small gift.")
    _ = capy.apply_gift(1, 7, "orange boat", normal)
    result = capy.apply_gift(1, 8, "paper sail", normal)
    assert result.scene is not None
    for user, persona in ((7, "young_male"), (8, "young_female")):
        project = capy.store.capy_project(1, user, persona)
        assert project is not None
        assert project.gift
        assert project.museum
    assert "Orange-powered prototype" not in result.frames[0]
    assert "The tiny museum" in result.frames[0]


def test_project_cards_pass_the_real_discord_text_linter() -> None:
    capy = stub_capy([])
    for persona in PROJECTS:
        project = capy.store.start_capy_project(1, 7, persona, 0)
        report = asyncio.run(lint_text(project_text(project)))
        assert report is not None
        assert not report.errors


def test_remix_marks_the_museum_step_for_its_giver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capy = stub_capy([])
    monkeypatch.setattr(capy_module.time, "time", lambda: 1000)
    normal = GiftJudgement(5, food=False, wish=False, reaction="a small gift.")
    _ = capy.apply_gift(1, 8, "orange boat", normal)
    source = capy.apply_gift(1, 9, "paper sail", normal).scene
    assert source is not None
    _ = capy.store.start_capy_project(1, 7, "young_female", 1000)
    result = capy.apply_gift(1, 7, "tiny paddle", normal)
    result = capy.record_remix(1, source, result)
    project = capy.store.capy_project(1, 7, "young_female")
    assert project is not None
    assert project.gift
    assert project.museum
    assert "The tiny museum: active, 2/3." in result.frames[0]
