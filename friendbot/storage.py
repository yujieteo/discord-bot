import random
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from friendbot.bossrules import Chain, Kind, apply_count
from friendbot.caprules import START_HP, clamp_hp, decay, level, max_hp
from friendbot.messages import WISHES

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
CREATE TABLE IF NOT EXISTS rivalries (
    low INTEGER NOT NULL,
    high INTEGER NOT NULL,
    low_wins INTEGER NOT NULL DEFAULT 0,
    high_wins INTEGER NOT NULL DEFAULT 0,
    last_winner INTEGER,
    PRIMARY KEY (low, high)
);
CREATE TABLE IF NOT EXISTS missions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS mission_claims (
    user_id INTEGER NOT NULL,
    day TEXT NOT NULL,
    witness INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    PRIMARY KEY (user_id, day)
);
CREATE TABLE IF NOT EXISTS mission_targets (
    user_id INTEGER NOT NULL,
    day TEXT NOT NULL,
    target INTEGER NOT NULL,
    PRIMARY KEY (user_id, day)
);
CREATE TABLE IF NOT EXISTS verdicts (
    user_id INTEGER NOT NULL,
    verdict TEXT NOT NULL,
    n INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, verdict)
);
CREATE TABLE IF NOT EXISTS boss (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    hp INTEGER NOT NULL DEFAULT 0,
    max_hp INTEGER NOT NULL DEFAULT 0,
    next_number INTEGER NOT NULL DEFAULT 1,
    last_user INTEGER,
    active INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS boss_damage (
    user_id INTEGER PRIMARY KEY,
    damage INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS boss_kills (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS capy (
    guild_id INTEGER PRIMARY KEY,
    hp INTEGER NOT NULL,
    since INTEGER NOT NULL,
    wish TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS capy_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    kind TEXT NOT NULL,
    text TEXT NOT NULL,
    hp INTEGER NOT NULL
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


@dataclass(frozen=True)
class Rivalry:
    opponent: int
    wins: int
    losses: int
    last_won: bool | None


@dataclass(frozen=True)
class Mission:
    id: int
    text: str


@dataclass(frozen=True)
class BossState:
    hp: int
    max_hp: int
    next_number: int
    active: bool


@dataclass(frozen=True)
class BossResult:
    kind: Kind
    damage: int
    expected: int
    state: BossState


@dataclass(frozen=True)
class CapyState:
    hp: int
    wish: str
    level: int


@dataclass(frozen=True)
class CapyEvent:
    user_id: int
    kind: str
    text: str
    hp: int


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

    def record_duel(self, winner: int, loser: int) -> None:
        low, high = min(winner, loser), max(winner, loser)
        win_column = "low_wins" if winner == low else "high_wins"
        with self.db:
            for user, column in ((winner, "wins"), (loser, "losses")):
                self.db.execute(
                    "INSERT OR IGNORE INTO records (user_id) VALUES (?)", (user,)
                )
                self.db.execute(
                    f"UPDATE records SET {column} = {column} + 1 WHERE user_id = ?",  # noqa: S608
                    (user,),
                )
            self.db.execute(
                "INSERT OR IGNORE INTO rivalries (low, high) VALUES (?, ?)",
                (low, high),
            )
            self.db.execute(
                f"UPDATE rivalries SET {win_column} = {win_column} + 1,"  # noqa: S608
                " last_winner = ? WHERE low = ? AND high = ?",
                (winner, low, high),
            )

    def rivalry(self, user: int, opponent: int) -> Rivalry:
        low, high = min(user, opponent), max(user, opponent)
        row = self.db.execute(
            "SELECT low_wins, high_wins, last_winner FROM rivalries"
            " WHERE low = ? AND high = ?",
            (low, high),
        ).fetchone()
        if row is None:
            return Rivalry(opponent, 0, 0, None)
        mine, theirs = (row[0], row[1]) if user == low else (row[1], row[0])
        last = None if row[2] is None else row[2] == user
        return Rivalry(opponent, int(mine), int(theirs), last)

    def rivalries_for(self, user: int) -> list[Rivalry]:
        rows = self.db.execute(
            "SELECT low, high FROM rivalries WHERE low = ? OR high = ? ORDER BY rowid",
            (user, user),
        ).fetchall()
        return [self.rivalry(user, int(r[1] if r[0] == user else r[0])) for r in rows]

    def record_for(self, user: int) -> Record:
        row = self.db.execute(
            "SELECT wins, losses, draws FROM records WHERE user_id = ?", (user,)
        ).fetchone()
        if row is None:
            return Record(0, 0, 0)
        return Record(int(row[0]), int(row[1]), int(row[2]))

    def known_users(self) -> set[int]:
        rows = self.db.execute(
            "SELECT user_id FROM records UNION SELECT recipient FROM awards"
            " UNION SELECT sender FROM awards UNION SELECT user_id FROM mission_claims"
            " UNION SELECT user_id FROM verdicts"
        ).fetchall()
        return {int(r[0]) for r in rows}

    def add_mission(self, text: str) -> int:
        with self.db:
            cursor = self.db.execute("INSERT INTO missions (text) VALUES (?)", (text,))
        return int(cursor.lastrowid or 0)

    def remove_mission(self, mission_id: int) -> bool:
        with self.db:
            cursor = self.db.execute("DELETE FROM missions WHERE id = ?", (mission_id,))
        return cursor.rowcount == 1

    def list_missions(self) -> list[Mission]:
        rows = self.db.execute("SELECT id, text FROM missions ORDER BY id").fetchall()
        return [Mission(int(r[0]), str(r[1])) for r in rows]

    def fix_target(self, user: int, day: str, target: int) -> int:
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO mission_targets (user_id, day, target)"
                " VALUES (?, ?, ?)",
                (user, day, target),
            )
        row = self.db.execute(
            "SELECT target FROM mission_targets WHERE user_id = ? AND day = ?",
            (user, day),
        ).fetchone()
        return int(row[0])

    def start_claim(self, user: int, day: str, witness: int) -> bool:
        with self.db:
            cursor = self.db.execute(
                "INSERT OR IGNORE INTO mission_claims (user_id, day, witness)"
                " VALUES (?, ?, ?)",
                (user, day, witness),
            )
        return cursor.rowcount == 1

    def cancel_claim(self, user: int, day: str) -> None:
        with self.db:
            self.db.execute(
                "DELETE FROM mission_claims"
                " WHERE user_id = ? AND day = ? AND status = 'pending'",
                (user, day),
            )

    def resolve_claim(self, user: int, day: str, *, approved: bool) -> bool:
        with self.db:
            cursor = self.db.execute(
                "UPDATE mission_claims SET status = ?"
                " WHERE user_id = ? AND day = ? AND status = 'pending'",
                ("approved" if approved else "rejected", user, day),
            )
        return cursor.rowcount == 1

    def missions_done(self, user: int) -> int:
        row = self.db.execute(
            "SELECT COUNT(*) FROM mission_claims WHERE user_id = ?"
            " AND status = 'approved'",
            (user,),
        ).fetchone()
        return int(row[0])

    def record_verdict(self, user: int, verdict: str) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO verdicts (user_id, verdict, n) VALUES (?, ?, 1)"
                " ON CONFLICT (user_id, verdict) DO UPDATE SET n = n + 1",
                (user, verdict),
            )

    def verdicts_for(self, user: int) -> dict[str, int]:
        rows = self.db.execute(
            "SELECT verdict, n FROM verdicts WHERE user_id = ? ORDER BY verdict",
            (user,),
        ).fetchall()
        return {str(r[0]): int(r[1]) for r in rows}

    def start_boss(self, hp: int) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO boss (id, hp, max_hp, next_number, last_user, active)"
                " VALUES (1, ?, ?, 1, NULL, 1) ON CONFLICT (id) DO UPDATE SET"
                " hp = excluded.hp, max_hp = excluded.max_hp, next_number = 1,"
                " last_user = NULL, active = 1",
                (hp, hp),
            )
            self.db.execute("DELETE FROM boss_damage")

    def boss_state(self) -> BossState | None:
        row = self.db.execute(
            "SELECT hp, max_hp, next_number, active FROM boss WHERE id = 1"
        ).fetchone()
        if row is None:
            return None
        return BossState(int(row[0]), int(row[1]), int(row[2]), bool(row[3]))

    def boss_count(self, user: int, number: int) -> BossResult | None:
        state = self.boss_state()
        if state is None or not state.active:
            return None
        row = self.db.execute("SELECT last_user FROM boss WHERE id = 1").fetchone()
        chain = Chain(state.hp, state.next_number, row[0])
        after, kind, damage = apply_count(chain, user, number)
        active = after.hp > 0
        with self.db:
            self.db.execute(
                "UPDATE boss SET hp = ?, next_number = ?, last_user = ?, active = ?"
                " WHERE id = 1",
                (after.hp, after.next_number, after.last_user, int(active)),
            )
            if damage:
                self.db.execute(
                    "INSERT INTO boss_damage (user_id, damage) VALUES (?, ?)"
                    " ON CONFLICT (user_id) DO UPDATE SET damage = damage + ?",
                    (user, damage, damage),
                )
            if kind == "defeated":
                self.db.execute("INSERT INTO boss_kills (user_id) VALUES (?)", (user,))
        new = BossState(after.hp, state.max_hp, after.next_number, active)
        return BossResult(kind, damage, chain.next_number, new)

    def boss_top(self, limit: int) -> list[tuple[int, int]]:
        rows = self.db.execute(
            "SELECT user_id, damage FROM boss_damage ORDER BY damage DESC, user_id"
            " LIMIT ?",
            (limit,),
        ).fetchall()
        return [(int(r[0]), int(r[1])) for r in rows]

    def boss_kills_for(self, user: int) -> int:
        row = self.db.execute(
            "SELECT COUNT(*) FROM boss_kills WHERE user_id = ?", (user,)
        ).fetchone()
        return int(row[0])

    def capy_state(self, guild: int, now: int) -> CapyState:
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO capy (guild_id, hp, since, wish)"
                " VALUES (?, ?, ?, ?)",
                (guild, START_HP, now, WISHES[0]),
            )
            row = self.db.execute(
                "SELECT hp, since, wish FROM capy WHERE guild_id = ?", (guild,)
            ).fetchone()
            number = level(self.capy_eaten(guild))
            hp, since = decay(int(row[0]), int(row[1]), now, number)
            self.db.execute(
                "UPDATE capy SET hp = ?, since = ? WHERE guild_id = ?",
                (hp, since, guild),
            )
        return CapyState(hp, str(row[2]), number)

    def capy_event(self, guild: int, event: CapyEvent, now: int) -> int:
        state = self.capy_state(guild, now)
        with self.db:
            self.db.execute(
                "INSERT INTO capy_log (guild_id, user_id, kind, text, hp)"
                " VALUES (?, ?, ?, ?, ?)",
                (guild, event.user_id, event.kind, event.text, event.hp),
            )
            top = max_hp(level(self.capy_eaten(guild)))
            hp = clamp_hp(state.hp + event.hp, top)
            self.db.execute("UPDATE capy SET hp = ? WHERE guild_id = ?", (hp, guild))
        return hp

    def capy_set_wish(self, guild: int, wish: str) -> None:
        with self.db:
            self.db.execute(
                "UPDATE capy SET wish = ? WHERE guild_id = ?", (wish, guild)
            )

    def capy_eaten(self, guild: int) -> int:
        row = self.db.execute(
            "SELECT COALESCE(SUM(MAX(hp, 0)), 0) FROM capy_log"
            " WHERE guild_id = ? AND kind = 'gift'",
            (guild,),
        ).fetchone()
        return int(row[0])

    def capy_top(self, guild: int, limit: int) -> list[tuple[int, int]]:
        rows = self.db.execute(
            "SELECT user_id, SUM(hp) AS given FROM capy_log"
            " WHERE guild_id = ? AND kind = 'gift'"
            " GROUP BY user_id ORDER BY given DESC, user_id LIMIT ?",
            (guild, limit),
        ).fetchall()
        return [(int(r[0]), int(r[1])) for r in rows]

    def capy_recent(self, guild: int, limit: int) -> list[CapyEvent]:
        rows = self.db.execute(
            "SELECT user_id, kind, text, hp FROM capy_log WHERE guild_id = ?"
            " ORDER BY id DESC LIMIT ?",
            (guild, limit),
        ).fetchall()
        return [CapyEvent(int(r[0]), str(r[1]), str(r[2]), int(r[3])) for r in rows]

    def capy_extreme_gift(self, guild: int, *, best: bool) -> CapyEvent | None:
        order = "DESC" if best else "ASC"
        row = self.db.execute(
            "SELECT user_id, kind, text, hp FROM capy_log"  # noqa: S608
            f" WHERE guild_id = ? AND kind = 'gift' ORDER BY hp {order}, id LIMIT 1",
            (guild,),
        ).fetchone()
        if row is None:
            return None
        return CapyEvent(int(row[0]), str(row[1]), str(row[2]), int(row[3]))
