from pathlib import Path

import pytest

from friendbot.continuity import PROJECT_EVENTS, PROJECTS, project_context, project_text
from friendbot.storage import Store


def test_project_is_explicit_and_scoped_to_server_member_character() -> None:
    store = Store(":memory:")
    assert store.advance_capy_projects(1, 7, "gift", 10) == []
    assert store.capy_project(1, 7, "old_man") is None
    project = store.start_capy_project(1, 7, "old_man", 20)
    assert project.status == "active"
    assert project.progress == 0
    assert store.capy_project(2, 7, "old_man") is None
    assert store.capy_project(1, 8, "old_man") is None
    assert store.capy_project(1, 7, "baby") is None
    assert store.advance_capy_projects(2, 7, "gift", 30) == []
    assert store.advance_capy_projects(1, 8, "gift", 30) == []
    assert store.advance_capy_projects(1, 7, "gift", 19) == []
    assert store.capy_project(1, 7, "old_man") == project


def test_projects_count_distinct_events_and_complete_without_restarting() -> None:
    store = Store(":memory:")
    _ = store.start_capy_project(1, 7, "young_male", 10)
    _ = store.start_capy_project(1, 7, "baby", 10)
    changed = store.advance_capy_projects(1, 7, "gift", 20)
    assert len(changed) == 2
    assert all(project.progress == 1 for project in changed)
    assert store.advance_capy_projects(1, 7, "gift", 30) == []
    changed = store.advance_capy_projects(1, 7, "wish", 40)
    assert all(project.progress == 2 for project in changed)
    changed = store.advance_capy_projects(1, 7, "museum", 50)
    assert all(project.status == "completed" for project in changed)
    assert all(project.progress == 3 for project in changed)
    assert store.advance_capy_projects(1, 7, "gift", 60) == []
    assert store.start_capy_project(1, 7, "baby", 70) == changed[1]
    assert store.db.execute("SELECT COUNT(*) FROM capy_projects").fetchone() == (2,)


def test_only_explicit_restart_replaces_finished_project_state() -> None:
    store = Store(":memory:")
    _ = store.start_capy_project(1, 7, "young_female", 10)
    _ = store.advance_capy_projects(1, 7, "gift", 20)
    finished = store.finish_capy_project(1, 7, "young_female")
    assert finished is not None
    assert finished.status == "completed"
    assert finished.progress == 1
    assert store.start_capy_project(1, 7, "young_female", 30) == finished
    restarted = store.start_capy_project(1, 7, "young_female", 40, restart=True)
    assert restarted.status == "active"
    assert restarted.progress == 0
    assert restarted.started_at == 40
    assert store.db.execute("SELECT COUNT(*) FROM capy_projects").fetchone() == (1,)


def test_stopped_project_does_not_advance_or_reopen() -> None:
    store = Store(":memory:")
    assert store.stop_capy_project(1, 7, "karen") is None
    assert store.finish_capy_project(1, 7, "karen") is None
    _ = store.start_capy_project(1, 7, "karen", 10)
    _ = store.advance_capy_projects(1, 7, "museum", 20)
    stopped = store.stop_capy_project(1, 7, "karen")
    assert stopped is not None
    assert stopped.status == "stopped"
    assert stopped.museum
    assert store.advance_capy_projects(1, 7, "wish", 30) == []
    assert store.finish_capy_project(1, 7, "karen") == stopped
    assert store.start_capy_project(1, 7, "karen", 40) == stopped


def test_fixed_projects_are_distinct_and_state_is_transparent() -> None:
    store = Store(":memory:")
    assert len({definition.title for definition in PROJECTS.values()}) == 5
    assert len({definition.goal for definition in PROJECTS.values()}) == 5
    for persona, definition in PROJECTS.items():
        project = store.start_capy_project(1, 7, persona, 10)
        rendered = project_text(project)
        assert definition.title in rendered
        assert "fictional project" in rendered
        assert "active" in rendered
        assert "0/3" in rendered
        assert "not a real obligation" in project_context(project)
        assert "Never invent progress" in project_context(project)
    assert project_context(None) == ""
    with pytest.raises(AssertionError, match="fixed"):
        _ = store.start_capy_project(1, 7, "unbounded arbitrary name", 10)


def test_project_progress_survives_database_reopen(tmp_path: Path) -> None:
    path = tmp_path / "bot.db"
    store = Store(path)
    _ = store.start_capy_project(1, 7, "old_man", 10)
    _ = store.advance_capy_projects(1, 7, "gift", 20)
    store.db.close()
    store = Store(path)
    project = store.capy_project(1, 7, "old_man")
    assert project is not None
    assert project.gift
    assert not project.wish
    assert project.started_at == 10
    assert project.updated_at == 20
    for event in PROJECT_EVENTS[1:]:
        _ = store.advance_capy_projects(1, 7, event, 30)
    store.db.close()
    store = Store(path)
    project = store.capy_project(1, 7, "old_man")
    assert project is not None
    assert project.status == "completed"
    assert project.progress == 3
