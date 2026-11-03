import random
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

Outcome = Literal["win", "loss", "draw"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS answers (
    text TEXT PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS awards (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    recipient INTEGER NOT NULL,
    name TEXT NOT NULL COLLATE NOCASE,
    sender INTEGER NOT NULL,
    given_on TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS records (
    user_id INTEGER PRIMARY KEY,
    wins INTEGER NOT NULL DEFAULT 0,
    losses INTEGER NOT NULL DEFAULT 0,
    draws INTEGER NOT NULL DEFAULT 0
);
"""


@dataclass(frozen=True)
class Award:
    name: str
    sender: int
    given_on: str


@dataclass(frozen=True)
class Record:
    wins: int
    losses: int
    draws: int


class Store:
    def __init__(self, path: Path | str) -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.executescript(SCHEMA)

    def add_answer(self, text: str) -> bool:
        with self.db:
            cursor = self.db.execute(
                "INSERT OR IGNORE INTO answers (text) VALUES (?)", (text,)
            )
        return cursor.rowcount == 1

    def remove_answer(self, text: str) -> bool:
        with self.db:
            cursor = self.db.execute("DELETE FROM answers WHERE text = ?", (text,))
        return cursor.rowcount == 1

    def list_answers(self) -> list[str]:
        rows = self.db.execute("SELECT text FROM answers ORDER BY rowid").fetchall()
        return [str(row[0]) for row in rows]

    def random_answer(self, rng: random.Random) -> str | None:
        answers = self.list_answers()
        return rng.choice(answers) if answers else None

    def add_award(
        self, recipient: int, name: str, sender: int, today: str | None = None
    ) -> None:
        given_on = today or datetime.now(UTC).date().isoformat()
        with self.db:
            self.db.execute(
                "INSERT INTO awards (recipient, name, sender, given_on)"
                " VALUES (?, ?, ?, ?)",
                (recipient, name, sender, given_on),
            )

    def remove_award(
        self, recipient: int, name: str, requester: int, *, is_owner: bool
    ) -> bool:
        query = (
            "DELETE FROM awards WHERE id = (SELECT id FROM awards"
            " WHERE recipient = ? AND name = ?"
        )
        params: list[int | str] = [recipient, name]
        if not is_owner:
            query += " AND sender = ?"
            params.append(requester)
        query += " ORDER BY id DESC LIMIT 1)"
        with self.db:
            cursor = self.db.execute(query, params)
        return cursor.rowcount == 1

    def awards_for(self, recipient: int) -> list[Award]:
        rows = self.db.execute(
            "SELECT name, sender, given_on FROM awards WHERE recipient = ? ORDER BY id",
            (recipient,),
        ).fetchall()
        return [Award(str(r[0]), int(r[1]), str(r[2])) for r in rows]

    def record_duel(self, challenger: int, opponent: int, outcome: Outcome) -> None:
        columns = {
            "win": ("wins", "losses"),
            "loss": ("losses", "wins"),
            "draw": ("draws", "draws"),
        }[outcome]
        with self.db:
            for user, column in zip((challenger, opponent), columns, strict=True):
                self.db.execute(
                    "INSERT OR IGNORE INTO records (user_id) VALUES (?)", (user,)
                )
                self.db.execute(
                    f"UPDATE records SET {column} = {column} + 1 WHERE user_id = ?",  # noqa: S608
                    (user,),
                )

    def record_for(self, user: int) -> Record:
        row = self.db.execute(
            "SELECT wins, losses, draws FROM records WHERE user_id = ?", (user,)
        ).fetchone()
        if row is None:
            return Record(0, 0, 0)
        return Record(int(row[0]), int(row[1]), int(row[2]))
