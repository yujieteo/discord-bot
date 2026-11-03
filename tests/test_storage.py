import random
from pathlib import Path

from friendbot.storage import Record, Store


def test_creates_database_file(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "bot.db"
    Store(path)
    assert path.exists()


def test_answers() -> None:
    store = Store(":memory:")
    assert store.random_answer(random.Random(1)) is None
    assert store.add_answer("Yes")
    assert not store.add_answer("Yes")
    assert store.add_answer("No")
    assert store.list_answers() == ["Yes", "No"]
    assert store.random_answer(random.Random(1)) in {"Yes", "No"}
    assert store.remove_answer("Yes")
    assert not store.remove_answer("Yes")
    assert store.list_answers() == ["No"]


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


def test_duel_records() -> None:
    store = Store(":memory:")
    store.record_duel(1, 2, "win")
    store.record_duel(1, 2, "loss")
    store.record_duel(1, 2, "draw")
    assert store.record_for(1) == Record(1, 1, 1)
    assert store.record_for(2) == Record(1, 1, 1)
    store.record_duel(1, 2, "win")
    assert store.record_for(1) == Record(2, 1, 1)
    assert store.record_for(2) == Record(1, 2, 1)
    assert store.record_for(3) == Record(0, 0, 0)
