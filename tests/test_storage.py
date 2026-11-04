import sqlite3
from pathlib import Path

from friendbot.storage import Record, Rivalry, Store


def test_creates_database_file(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "bot.db"
    Store(path)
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


def test_duel_records_and_rivalry() -> None:
    store = Store(":memory:")
    store.record_duel(5, 2)
    store.record_duel(5, 2)
    store.record_duel(2, 5)
    assert store.record_for(5) == Record(2, 1, 0)
    assert store.record_for(2) == Record(1, 2, 0)
    assert store.record_for(3) == Record(0, 0, 0)
    assert store.rivalry(5, 2) == Rivalry(2, 2, 1, last_won=False)
    assert store.rivalry(2, 5) == Rivalry(5, 1, 2, last_won=True)
    assert store.rivalry(1, 2) == Rivalry(2, 0, 0, None)
    assert store.rivalries_for(5) == [Rivalry(2, 2, 1, last_won=False)]
    assert store.rivalries_for(9) == []


def test_old_database_migrates_without_loss(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.executescript(
        """
        CREATE TABLE answers (text TEXT PRIMARY KEY);
        CREATE TABLE awards (
            id INTEGER PRIMARY KEY AUTOINCREMENT, recipient INTEGER NOT NULL,
            name TEXT NOT NULL COLLATE NOCASE, sender INTEGER NOT NULL,
            given_on TEXT NOT NULL);
        CREATE TABLE records (
            user_id INTEGER PRIMARY KEY, wins INTEGER NOT NULL DEFAULT 0,
            losses INTEGER NOT NULL DEFAULT 0, draws INTEGER NOT NULL DEFAULT 0);
        INSERT INTO answers VALUES ('Yes');
        INSERT INTO awards (recipient, name, sender, given_on)
            VALUES (1, 'Best Excuse', 2, '2026-11-01');
        INSERT INTO records VALUES (1, 4, 3, 2), (2, 3, 4, 2);
        """
    )
    old.commit()
    old.close()
    store = Store(path)
    assert store.record_for(1) == Record(4, 3, 2)
    assert store.record_for(2) == Record(3, 4, 2)
    assert [a.name for a in store.awards_for(1)] == ["Best Excuse"]
    store.record_duel(1, 2)
    assert store.record_for(1) == Record(5, 3, 2)
    assert store.rivalry(1, 2) == Rivalry(2, 1, 0, last_won=True)
    assert Store(path).record_for(1) == Record(5, 3, 2)


def test_verdicts() -> None:
    store = Store(":memory:")
    store.record_verdict(1, "GUILTY")
    store.record_verdict(1, "GUILTY")
    store.record_verdict(1, "GUILTY DEATH PENALTY")
    assert store.verdicts_for(1) == {"GUILTY": 2, "GUILTY DEATH PENALTY": 1}
