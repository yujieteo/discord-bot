from pathlib import Path

from friendbot.storage import Store


def test_creates_database_file(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "bot.db"
    _ = Store(path)
    assert path.exists()


def test_award_saved_with_details() -> None:
    store = Store(":memory:")
    store.add_award(1, "Best Excuse", 2, today="2026-11-03")
    awards = store.awards_for(1)
    assert [(a.name, a.sender, a.given_on) for a in awards] == [
        ("Best Excuse", 2, "2026-11-03")
    ]
    assert store.awards_for(2) == []


def test_sender_removes_own_award_only() -> None:
    store = Store(":memory:")
    store.add_award(1, "Best Excuse", 2)
    assert not store.remove_award(1, "Best Excuse", 3, is_owner=False)
    assert store.remove_award(1, "best excuse", 2, is_owner=False)
    assert store.awards_for(1) == []


def test_owner_removes_any_award() -> None:
    store = Store(":memory:")
    store.add_award(1, "Best Excuse", 2)
    store.add_award(1, "Best Excuse", 3)
    assert store.remove_award(1, "Best Excuse", 99, is_owner=True)
    assert len(store.awards_for(1)) == 1


def test_verdicts() -> None:
    store = Store(":memory:")
    store.record_verdict(1, "GUILTY")
    store.record_verdict(1, "GUILTY")
    store.record_verdict(1, "GUILTY DEATH PENALTY")
    assert store.verdicts_for(1) == {"GUILTY": 2, "GUILTY DEATH PENALTY": 1}
