import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from friendbot.caprules import (
    FAINT_SECONDS,
    GRUDGE_SECONDS,
    MIN_HP,
    NO_COMBO,
    START_HP,
    START_XP,
    WAKE_HP,
    Beg,
    Combo,
    clamp,
    decay,
    hungry,
    level,
    max_hp,
    scale,
)
from friendbot.messages import WISHES

SCHEMA = """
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
CREATE TABLE IF NOT EXISTS verdicts (
    user_id INTEGER NOT NULL,
    verdict TEXT NOT NULL,
    n INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, verdict)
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
CREATE TABLE IF NOT EXISTS capy_kills (
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    n INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (guild_id, user_id)
);
CREATE TABLE IF NOT EXISTS capy_beg (
    guild_id INTEGER PRIMARY KEY,
    channel_id INTEGER NOT NULL,
    last_beg INTEGER,
    step INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS capy_combo (
    guild_id INTEGER PRIMARY KEY,
    step INTEGER NOT NULL,
    last_gift INTEGER NOT NULL,
    user_id INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS capy_grudge (
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    ends INTEGER,
    PRIMARY KEY (guild_id, user_id)
);
CREATE TABLE IF NOT EXISTS capy_faints (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    user_id INTEGER,
    fainted INTEGER NOT NULL,
    channel_id INTEGER,
    sue_at INTEGER,
    told INTEGER NOT NULL DEFAULT 0,
    sued INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS capy_news (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    at INTEGER NOT NULL,
    text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS capy_diary (
    guild_id INTEGER PRIMARY KEY,
    day TEXT NOT NULL,
    post_at INTEGER
);
CREATE TABLE IF NOT EXISTS capy_dream (
    guild_id INTEGER PRIMARY KEY,
    wake INTEGER NOT NULL,
    at INTEGER NOT NULL,
    text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS aura_titles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    score INTEGER NOT NULL,
    description TEXT NOT NULL,
    at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS market_stocks (
    guild_id INTEGER NOT NULL,
    emoji_id INTEGER NOT NULL,
    price REAL NOT NULL,
    uses INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (guild_id, emoji_id)
);
CREATE TABLE IF NOT EXISTS market_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    emoji_id INTEGER NOT NULL,
    tick INTEGER NOT NULL,
    price REAL NOT NULL,
    uses INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS market_history_emoji
    ON market_history (guild_id, emoji_id, tick);
CREATE TABLE IF NOT EXISTS market_ticks (
    guild_id INTEGER PRIMARY KEY,
    tick INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS market_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    emoji_id INTEGER NOT NULL,
    change REAL NOT NULL,
    at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS market_shares (
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    emoji_id INTEGER NOT NULL,
    n INTEGER NOT NULL,
    PRIMARY KEY (guild_id, user_id, emoji_id)
);
CREATE TABLE IF NOT EXISTS wallets (
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    cash REAL NOT NULL,
    earned REAL NOT NULL,
    paid_at INTEGER NOT NULL,
    PRIMARY KEY (guild_id, user_id)
);
CREATE TABLE IF NOT EXISTS bets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    channel_id INTEGER NOT NULL,
    ticker TEXT NOT NULL,
    title TEXT NOT NULL,
    side TEXT NOT NULL,
    n INTEGER NOT NULL,
    price REAL NOT NULL,
    mark REAL NOT NULL,
    open INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS market_buys (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    emoji_id INTEGER NOT NULL,
    n INTEGER NOT NULL,
    price REAL NOT NULL,
    at INTEGER NOT NULL,
    reactions INTEGER NOT NULL DEFAULT 0,
    caught_at INTEGER,
    judged INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS market_shorts (
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    emoji_id INTEGER NOT NULL,
    n INTEGER NOT NULL,
    collateral REAL NOT NULL,
    proceeds REAL NOT NULL,
    channel_id INTEGER NOT NULL,
    PRIMARY KEY (guild_id, user_id, emoji_id)
);
CREATE TABLE IF NOT EXISTS market_channels (
    guild_id INTEGER PRIMARY KEY,
    channel_id INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS ipos (
    guild_id INTEGER NOT NULL,
    emoji_id INTEGER NOT NULL,
    ends INTEGER NOT NULL,
    PRIMARY KEY (guild_id, emoji_id)
);
CREATE TABLE IF NOT EXISTS ipo_bids (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    emoji_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    price REAL NOT NULL,
    n INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS predict_markets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    channel_id INTEGER NOT NULL,
    kind TEXT NOT NULL,
    question TEXT NOT NULL,
    author INTEGER,
    opened INTEGER NOT NULL,
    closes INTEGER NOT NULL,
    line INTEGER,
    day TEXT,
    q_yes REAL NOT NULL DEFAULT 0,
    q_no REAL NOT NULL DEFAULT 0,
    case_ends INTEGER,
    result TEXT
);
CREATE TABLE IF NOT EXISTS predict_positions (
    market_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    side TEXT NOT NULL,
    shares REAL NOT NULL,
    cost REAL NOT NULL,
    PRIMARY KEY (market_id, user_id, side)
);
CREATE TABLE IF NOT EXISTS predict_evidence (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    market_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    text TEXT NOT NULL
);
"""
NEGLECT_NEWS = "Capy fainted from hunger. Nobody gave capy food."
NEW_COLUMNS = {
    "capy": {
        "xp": f"xp INTEGER NOT NULL DEFAULT {START_XP}",
        "fainted": "fainted INTEGER",
    },
    "capy_log": {"score": "score INTEGER", "at": "at INTEGER"},
}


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
class CapyState:
    hp: int
    wish: str
    xp: int
    wake: int | None

    @property
    def level(self) -> int:
        return level(self.xp)


@dataclass(frozen=True)
class Faint:
    id: int
    guild_id: int
    user_id: int | None
    channel_id: int | None


@dataclass(frozen=True)
class CapyEvent:
    user_id: int
    kind: str
    text: str
    hp: int
    score: int | None = None


@dataclass(frozen=True)
class MuseumGift:
    user_id: int
    text: str
    score: int
    hp: int
    at: int


@dataclass(frozen=True)
class Dream:
    wake: int
    at: int
    text: str


@dataclass(frozen=True)
class AuraTitle:
    user_id: int
    title: str
    score: int
    description: str
    at: int


@dataclass(frozen=True)
class Stock:
    emoji: int
    price: float
    uses: int


@dataclass(frozen=True)
class Tick:
    price: float
    uses: int


@dataclass(frozen=True)
class Wallet:
    cash: float
    earned: float


@dataclass(frozen=True)
class Event:
    emoji: int
    change: float
    at: int


@dataclass(frozen=True)
class Pump:
    id: int
    emoji: int
    count: int
    price: float
    bought_at: int
    reactions: int
    caught_at: int


@dataclass(frozen=True)
class Prediction:
    id: int
    guild: int
    channel: int
    kind: str
    question: str
    author: int | None
    opened: int
    closes: int
    line: int | None
    q_yes: float
    q_no: float
    case_ends: int | None
    result: str | None


@dataclass(frozen=True)
class Position:
    market: int
    user: int
    side: str
    shares: float
    cost: float


PREDICTION_COLUMNS = (
    "id, guild_id, channel_id, kind, question, author, opened, closes, line,"
    " q_yes, q_no, case_ends, result"
)


def prediction(row: tuple[object, ...]) -> Prediction:
    def num(value: object) -> int | None:
        return None if value is None else int(str(value))

    return Prediction(
        int(str(row[0])),
        int(str(row[1])),
        int(str(row[2])),
        str(row[3]),
        str(row[4]),
        num(row[5]),
        int(str(row[6])),
        int(str(row[7])),
        num(row[8]),
        float(str(row[9])),
        float(str(row[10])),
        num(row[11]),
        None if row[12] is None else str(row[12]),
    )


@dataclass(frozen=True)
class Bet:
    id: int
    guild: int
    user: int
    channel: int
    ticker: str
    title: str
    side: str
    count: int
    price: float
    mark: float


@dataclass(frozen=True)
class Short:
    user: int
    emoji: int
    count: int
    collateral: float
    proceeds: float
    channel: int

    def value(self, price: float) -> float:
        return round(self.collateral + self.proceeds - price * self.count, 2)


@dataclass(frozen=True)
class Ipo:
    guild: int
    emoji: int
    ends: int


@dataclass(frozen=True)
class Bid:
    id: int
    user: int
    price: float
    count: int


class Store:
    def __init__(self, path: Path | str) -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.executescript(SCHEMA)
        with self.db:
            for table, columns in NEW_COLUMNS.items():
                info = self.db.execute(f"PRAGMA table_info({table})")
                have = {str(r[1]) for r in info}
                for name, column in columns.items():
                    if name not in have:
                        self.db.execute(f"ALTER TABLE {table} ADD COLUMN {column}")
            grudge = self.db.execute("PRAGMA table_info(capy_grudge)")
            if "ends" not in {str(r[1]) for r in grudge}:
                self.db.execute("ALTER TABLE capy_grudge ADD COLUMN ends INTEGER")
            self.db.execute(
                "UPDATE capy_grudge SET ends = ? + COALESCE((SELECT MAX(fainted)"
                " FROM capy_faints f WHERE f.guild_id = capy_grudge.guild_id"
                " AND f.user_id = capy_grudge.user_id), ?) WHERE ends IS NULL",
                (GRUDGE_SECONDS, int(datetime.now(UTC).timestamp())),
            )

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
            " UNION SELECT sender FROM awards"
            " UNION SELECT user_id FROM verdicts"
        ).fetchall()
        return {int(r[0]) for r in rows}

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

    def capy_state(self, guild: int, now: int) -> CapyState:
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO capy (guild_id, hp, since, wish, xp)"
                " VALUES (?, ?, ?, ?, ?)",
                (guild, START_HP, now, WISHES[0], START_XP),
            )
            row = self.db.execute(
                "SELECT hp, since, wish, xp, fainted FROM capy WHERE guild_id = ?",
                (guild,),
            ).fetchone()
            hp, since, fainted = int(row[0]), int(row[1]), row[4]
            number = level(int(row[3]))
            neglect = None
            while True:
                if fainted is not None:
                    wake = int(fainted) + FAINT_SECONDS
                    if now < wake:
                        break
                    hp, since, fainted = scale(WAKE_HP, number), wake, None
                hp, since = decay(hp, since, now, number)
                if hp > 0:
                    break
                fainted = neglect = since
            self.db.execute(
                "UPDATE capy SET hp = ?, since = ?, fainted = ? WHERE guild_id = ?",
                (hp, since, fainted, guild),
            )
            if neglect is not None:
                self.add_neglect(guild, neglect)
        if fainted is not None:
            return CapyState(0, str(row[2]), int(row[3]), int(fainted) + FAINT_SECONDS)
        return CapyState(hp, str(row[2]), int(row[3]), None)

    def add_neglect(self, guild: int, fainted: int) -> None:
        self.db.execute(
            "UPDATE capy_beg SET last_beg = NULL, step = 0 WHERE guild_id = ?",
            (guild,),
        )
        cursor = self.db.execute(
            "INSERT INTO capy_faints (guild_id, fainted, sued)"
            " SELECT ?, ?, 1 WHERE NOT EXISTS (SELECT 1 FROM capy_faints"
            " WHERE guild_id = ? AND user_id IS NULL AND told = 0)",
            (guild, fainted, guild),
        )
        if cursor.rowcount:
            self.db.execute(
                "INSERT INTO capy_news (guild_id, at, text) VALUES (?, ?, ?)",
                (guild, fainted, NEGLECT_NEWS),
            )

    def capy_event(self, guild: int, event: CapyEvent, now: int, xp: int = 0) -> int:
        state = self.capy_state(guild, now)
        low = 0 if event.kind == "gift" else MIN_HP
        top = max_hp(state.level)
        hp = clamp(state.hp + event.hp, low, top)
        with self.db:
            self.db.execute(
                "INSERT INTO capy_log (guild_id, user_id, kind, text, hp, score, at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    guild,
                    event.user_id,
                    event.kind,
                    event.text,
                    event.hp,
                    event.score,
                    now,
                ),
            )
            self.db.execute(
                "UPDATE capy SET hp = ?, xp = xp + ?, fainted = ? WHERE guild_id = ?",
                (hp, xp, now if hp == 0 else None, guild),
            )
            if hp == 0:
                self.db.execute(
                    "INSERT INTO capy_kills (guild_id, user_id, n) VALUES (?, ?, 1)"
                    " ON CONFLICT (guild_id, user_id) DO UPDATE SET n = n + 1",
                    (guild, event.user_id),
                )
            if hp == 0 or not hungry(hp, top):
                self.db.execute(
                    "UPDATE capy_beg SET last_beg = NULL, step = 0 WHERE guild_id = ?",
                    (guild,),
                )
        return hp

    def capy_record_kill(
        self, guild: int, user: int, channel: int, fainted: int, sue_at: int
    ) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO capy_grudge (guild_id, user_id, ends) VALUES (?, ?, ?)"
                " ON CONFLICT (guild_id, user_id) DO UPDATE SET ends = excluded.ends",
                (guild, user, fainted + GRUDGE_SECONDS),
            )
            self.db.execute(
                "INSERT INTO capy_faints (guild_id, user_id, fainted, channel_id,"
                " sue_at) VALUES (?, ?, ?, ?, ?)",
                (guild, user, fainted, channel, sue_at),
            )

    def capy_has_grudge(self, guild: int, user: int, now: int) -> bool:
        row = self.db.execute(
            "SELECT 1 FROM capy_grudge WHERE guild_id = ? AND user_id = ? AND ends > ?",
            (guild, user, now),
        ).fetchone()
        return row is not None

    def capy_faints(self, guild: int, now: int, *, sue: bool) -> list[Faint]:
        due = (
            "sued = 0 AND sue_at <= ?"
            if sue
            else "told = 0 AND (user_id IS NULL OR fainted + ? <= ?)"
        )
        params = (guild, now) if sue else (guild, FAINT_SECONDS, now)
        rows = self.db.execute(
            "SELECT f.id, f.user_id, COALESCE(f.channel_id, b.channel_id)"  # noqa: S608
            " FROM capy_faints f LEFT JOIN capy_beg b USING (guild_id)"
            f" WHERE f.guild_id = ? AND {due} ORDER BY f.id",
            params,
        ).fetchall()
        return [
            Faint(
                int(r[0]),
                guild,
                None if r[1] is None else int(r[1]),
                None if r[2] is None else int(r[2]),
            )
            for r in rows
        ]

    def capy_mark_faint(self, faint: int, *, sue: bool) -> None:
        column = "sued" if sue else "told"
        with self.db:
            self.db.execute(
                f"UPDATE capy_faints SET {column} = 1 WHERE id = ?",  # noqa: S608
                (faint,),
            )

    def capy_feeders(self, guild: int) -> list[tuple[int, int]]:
        rows = self.db.execute(
            "SELECT DISTINCT l.user_id, COALESCE(k.n, 0) FROM capy_log l"
            " LEFT JOIN capy_kills k"
            " ON k.guild_id = l.guild_id AND k.user_id = l.user_id"
            " WHERE l.guild_id = ? AND l.kind = 'gift' ORDER BY l.user_id",
            (guild,),
        ).fetchall()
        return [(int(r[0]), int(r[1])) for r in rows]

    def capy_top_killers(self, guild: int, limit: int) -> list[tuple[int, int]]:
        rows = self.db.execute(
            "SELECT user_id, n FROM capy_kills WHERE guild_id = ?"
            " ORDER BY n DESC, user_id LIMIT ?",
            (guild, limit),
        ).fetchall()
        return [(int(r[0]), int(r[1])) for r in rows]

    def capy_kills_for(self, user: int, guild: int | None) -> int:
        query = "SELECT COALESCE(SUM(n), 0) FROM capy_kills WHERE user_id = ?"
        params = [user]
        if guild is not None:
            query += " AND guild_id = ?"
            params.append(guild)
        return int(self.db.execute(query, params).fetchone()[0])

    def capy_set_channel(self, guild: int, channel: int) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO capy_beg (guild_id, channel_id) VALUES (?, ?)"
                " ON CONFLICT (guild_id)"
                " DO UPDATE SET channel_id = excluded.channel_id",
                (guild, channel),
            )

    def capy_begs(self) -> list[tuple[int, int, Beg]]:
        rows = self.db.execute(
            "SELECT guild_id, channel_id, last_beg, step FROM capy_beg"
        ).fetchall()
        return [
            (int(r[0]), int(r[1]), Beg(None if r[2] is None else int(r[2]), int(r[3])))
            for r in rows
        ]

    def capy_set_beg(self, guild: int, beg: Beg) -> None:
        with self.db:
            self.db.execute(
                "UPDATE capy_beg SET last_beg = ?, step = ? WHERE guild_id = ?",
                (beg.last, beg.step, guild),
            )

    def capy_combo(self, guild: int) -> Combo:
        row = self.db.execute(
            "SELECT step, last_gift, user_id FROM capy_combo WHERE guild_id = ?",
            (guild,),
        ).fetchone()
        if row is None:
            return NO_COMBO
        return Combo(int(row[0]), int(row[1]), int(row[2]))

    def capy_set_combo(self, guild: int, combo: Combo) -> None:
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO capy_combo (guild_id, step, last_gift, user_id)"
                " VALUES (?, ?, ?, ?)",
                (guild, combo.step, combo.last, combo.user),
            )

    def capy_set_wish(self, guild: int, wish: str) -> None:
        with self.db:
            self.db.execute(
                "UPDATE capy SET wish = ? WHERE guild_id = ?", (wish, guild)
            )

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

    def add_news(self, guild: int, at: int, text: str) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO capy_news (guild_id, at, text) VALUES (?, ?, ?)",
                (guild, at, text),
            )

    def capy_news(self, guild: int, since: int, until: int) -> list[str]:
        rows = self.db.execute(
            "SELECT text FROM capy_news WHERE guild_id = ? AND at >= ? AND at <= ?"
            " ORDER BY at, id",
            (guild, since, until),
        ).fetchall()
        return [str(r[0]) for r in rows]

    def capy_diary(self, guild: int) -> tuple[str, int | None] | None:
        row = self.db.execute(
            "SELECT day, post_at FROM capy_diary WHERE guild_id = ?", (guild,)
        ).fetchone()
        if row is None:
            return None
        return str(row[0]), None if row[1] is None else int(row[1])

    def capy_set_diary(self, guild: int, day: str, post_at: int | None) -> None:
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO capy_diary (guild_id, day, post_at)"
                " VALUES (?, ?, ?)",
                (guild, day, post_at),
            )

    def capy_killer(self, guild: int, fainted: int) -> int | None:
        row = self.db.execute(
            "SELECT user_id FROM capy_faints WHERE guild_id = ? AND fainted = ?"
            " AND user_id IS NOT NULL ORDER BY id DESC LIMIT 1",
            (guild, fainted),
        ).fetchone()
        return None if row is None else int(row[0])

    def capy_dream(self, guild: int) -> Dream | None:
        row = self.db.execute(
            "SELECT wake, at, text FROM capy_dream WHERE guild_id = ?", (guild,)
        ).fetchone()
        if row is None:
            return None
        return Dream(int(row[0]), int(row[1]), str(row[2]))

    def capy_set_dream(self, guild: int, dream: Dream) -> None:
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO capy_dream (guild_id, wake, at, text)"
                " VALUES (?, ?, ?, ?)",
                (guild, dream.wake, dream.at, dream.text),
            )

    def capy_museum(self, guild: int, limit: int) -> list[MuseumGift]:
        rows = self.db.execute(
            "SELECT user_id, text, score, hp, at FROM capy_log"
            " WHERE guild_id = ? AND kind = 'gift' AND score IS NOT NULL"
            " ORDER BY score DESC, hp DESC, id LIMIT ?",
            (guild, limit),
        ).fetchall()
        return [
            MuseumGift(int(r[0]), str(r[1]), int(r[2]), int(r[3]), int(r[4]))
            for r in rows
        ]

    def add_aura_title(self, guild: int, title: AuraTitle) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO aura_titles"
                " (guild_id, user_id, title, score, description, at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (
                    guild,
                    title.user_id,
                    title.title,
                    title.score,
                    title.description,
                    title.at,
                ),
            )

    def aura_board(self, guild: int, limit: int) -> list[AuraTitle]:
        rows = self.db.execute(
            "SELECT user_id, title, score, description, at FROM aura_titles"
            " WHERE guild_id = ? ORDER BY id DESC LIMIT ?",
            (guild, limit),
        ).fetchall()
        return [
            AuraTitle(int(r[0]), str(r[1]), int(r[2]), str(r[3]), int(r[4]))
            for r in rows
        ]

    def market_add_stocks(self, guild: int, emojis: list[int], price: float) -> None:
        with self.db:
            self.db.executemany(
                "INSERT OR IGNORE INTO market_stocks (guild_id, emoji_id, price)"
                " VALUES (?, ?, ?)",
                [(guild, e, price) for e in emojis],
            )

    def market_use(self, guild: int, emoji: int, count: int = 1) -> None:
        with self.db:
            self.db.execute(
                "UPDATE market_stocks SET uses = uses + ?"
                " WHERE guild_id = ? AND emoji_id = ?",
                (count, guild, emoji),
            )

    def market_stocks(self, guild: int) -> dict[int, Stock]:
        rows = self.db.execute(
            "SELECT emoji_id, price, uses FROM market_stocks WHERE guild_id = ?",
            (guild,),
        ).fetchall()
        return {int(r[0]): Stock(int(r[0]), float(r[1]), int(r[2])) for r in rows}

    def market_history(self, guild: int, emoji: int, limit: int) -> list[Tick]:
        rows = self.db.execute(
            "SELECT price, uses FROM market_history WHERE guild_id = ?"
            " AND emoji_id = ? ORDER BY id DESC LIMIT ?",
            (guild, emoji, limit),
        ).fetchall()
        return [Tick(float(r[0]), int(r[1])) for r in reversed(rows)]

    def market_uses(self, guild: int, emoji: int, since: int) -> tuple[int, int]:
        row = self.db.execute(
            "SELECT COALESCE(SUM(uses), 0), COUNT(*) FROM market_history"
            " WHERE guild_id = ? AND emoji_id = ? AND tick >= ?",
            (guild, emoji, since),
        ).fetchone()
        return int(row[0]), int(row[1])

    def market_last_tick(self, guild: int) -> int | None:
        row = self.db.execute(
            "SELECT tick FROM market_ticks WHERE guild_id = ?", (guild,)
        ).fetchone()
        return None if row is None else int(row[0])

    def market_tick(
        self, guild: int, tick: int, prices: dict[int, float], since: int = 0
    ) -> None:
        with self.db:
            for emoji, price in prices.items():
                self.db.execute(
                    "DELETE FROM market_history"
                    " WHERE guild_id = ? AND emoji_id = ? AND tick < ?",
                    (guild, emoji, since),
                )
                self.db.execute(
                    "INSERT INTO market_history (guild_id, emoji_id, tick, price, uses)"
                    " SELECT guild_id, emoji_id, ?, ?, uses FROM market_stocks"
                    " WHERE guild_id = ? AND emoji_id = ?",
                    (tick, price, guild, emoji),
                )
                self.db.execute(
                    "UPDATE market_stocks SET price = ?, uses = 0"
                    " WHERE guild_id = ? AND emoji_id = ?",
                    (price, guild, emoji),
                )
            self.db.execute(
                "INSERT OR REPLACE INTO market_ticks (guild_id, tick) VALUES (?, ?)",
                (guild, tick),
            )

    def market_add_event(self, guild: int, event: Event) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO market_events (guild_id, emoji_id, change, at)"
                " VALUES (?, ?, ?, ?)",
                (guild, event.emoji, event.change, event.at),
            )

    def market_events(self, guild: int, since: int, limit: int) -> list[Event]:
        rows = self.db.execute(
            "SELECT emoji_id, change, at FROM market_events"
            " WHERE guild_id = ? AND at >= ? ORDER BY id DESC LIMIT ?",
            (guild, since, limit),
        ).fetchall()
        return [Event(int(r[0]), float(r[1]), int(r[2])) for r in rows]

    def market_shares(self, guild: int, user: int) -> dict[int, int]:
        rows = self.db.execute(
            "SELECT emoji_id, n FROM market_shares"
            " WHERE guild_id = ? AND user_id = ? AND n > 0",
            (guild, user),
        ).fetchall()
        return {int(r[0]): int(r[1]) for r in rows}

    def market_held(self, guild: int) -> dict[int, int]:
        rows = self.db.execute(
            "SELECT emoji_id, SUM(n) FROM market_shares WHERE guild_id = ?"
            " GROUP BY emoji_id",
            (guild,),
        ).fetchall()
        return {int(r[0]): int(r[1]) for r in rows}

    def market_trade(
        self, guild: int, user: int, emoji: int, shares: int, cash: float
    ) -> None:
        with self.db:
            self.set_cash(guild, user, cash)
            self.db.execute(
                "INSERT OR REPLACE INTO market_shares (guild_id, user_id, emoji_id, n)"
                " VALUES (?, ?, ?, ?)",
                (guild, user, emoji, shares),
            )

    def wallet(  # noqa: PLR0913
        self,
        guild: int,
        user: int,
        now: int,
        *,
        start: float,
        rate: float,
        period: int,
    ) -> Wallet:
        row = self.db.execute(
            "SELECT cash, earned, paid_at FROM wallets"
            " WHERE guild_id = ? AND user_id = ?",
            (guild, user),
        ).fetchone()
        if row is None:
            cash, earned, paid_at = start, start, now
        else:
            cash, earned, paid_at = float(row[0]), float(row[1]), int(row[2])
        periods = max(0, (now - paid_at) // period)
        if row is None or periods:
            pay = periods * rate
            cash, earned = round(cash + pay, 2), round(earned + pay, 2)
            with self.db:
                self.db.execute(
                    "INSERT OR REPLACE INTO wallets"
                    " (guild_id, user_id, cash, earned, paid_at)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (guild, user, cash, earned, paid_at + periods * period),
                )
        return Wallet(cash, earned)

    def set_cash(self, guild: int, user: int, cash: float) -> None:
        self.db.execute(
            "UPDATE wallets SET cash = ? WHERE guild_id = ? AND user_id = ?",
            (cash, guild, user),
        )

    def wallet_users(self, guild: int) -> list[int]:
        rows = self.db.execute(
            "SELECT user_id FROM wallets WHERE guild_id = ?", (guild,)
        ).fetchall()
        return [int(r[0]) for r in rows]

    def add_bet(self, bet: Bet, cash: float) -> None:
        with self.db:
            self.set_cash(bet.guild, bet.user, cash)
            self.db.execute(
                "INSERT INTO bets (guild_id, user_id, channel_id, ticker, title,"
                " side, n, price, mark) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    bet.guild,
                    bet.user,
                    bet.channel,
                    bet.ticker,
                    bet.title,
                    bet.side,
                    bet.count,
                    bet.price,
                    bet.mark,
                ),
            )

    def open_bets(self, guild: int | None = None, user: int | None = None) -> list[Bet]:
        rows = self.db.execute(
            "SELECT id, guild_id, user_id, channel_id, ticker, title, side, n,"
            " price, mark FROM bets WHERE open = 1"
            " AND (? IS NULL OR guild_id = ?) AND (? IS NULL OR user_id = ?)"
            " ORDER BY id",
            (guild, guild, user, user),
        ).fetchall()
        return [
            Bet(
                int(r[0]),
                int(r[1]),
                int(r[2]),
                int(r[3]),
                str(r[4]),
                str(r[5]),
                str(r[6]),
                int(r[7]),
                float(r[8]),
                float(r[9]),
            )
            for r in rows
        ]

    def mark_bets(self, ticker: str, side: str, mark: float) -> None:
        with self.db:
            self.db.execute(
                "UPDATE bets SET mark = ? WHERE ticker = ? AND side = ? AND open = 1",
                (mark, ticker, side),
            )

    def close_bet(self, bet: Bet, cash: float) -> None:
        with self.db:
            self.set_cash(bet.guild, bet.user, cash)
            self.db.execute("UPDATE bets SET open = 0 WHERE id = ?", (bet.id,))

    def market_add_buy(  # noqa: PLR0913
        self, guild: int, user: int, emoji: int, *, count: int, price: float, at: int
    ) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO market_buys (guild_id, user_id, emoji_id, n, price, at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (guild, user, emoji, count, price, at),
            )

    def market_react(  # noqa: PLR0913
        self, guild: int, user: int, emoji: int, at: int, *, window: int, limit: int
    ) -> None:
        with self.db:
            self.db.execute(
                "UPDATE market_buys SET reactions = reactions + 1,"
                " caught_at = CASE WHEN caught_at IS NULL AND reactions + 1 >= ?"
                " THEN ? ELSE caught_at END"
                " WHERE id = (SELECT MAX(id) FROM market_buys WHERE guild_id = ?"
                " AND user_id = ? AND emoji_id = ? AND at >= ?)",
                (limit, at, guild, user, emoji, at - window),
            )

    def market_pump(self, guild: int, user: int, since: int) -> Pump | None:
        row = self.db.execute(
            "SELECT id, emoji_id, n, price, at, reactions, caught_at FROM market_buys"
            " WHERE guild_id = ? AND user_id = ? AND caught_at >= ? AND judged = 0"
            " ORDER BY caught_at DESC LIMIT 1",
            (guild, user, since),
        ).fetchone()
        if row is None:
            return None
        return Pump(
            int(row[0]),
            int(row[1]),
            int(row[2]),
            float(row[3]),
            int(row[4]),
            int(row[5]),
            int(row[6]),
        )

    def market_judge_pump(self, pump: int) -> None:
        with self.db:
            self.db.execute("UPDATE market_buys SET judged = 1 WHERE id = ?", (pump,))

    def move_cash(self, guild: int, payer: int, payee: int, amount: float) -> None:
        with self.db:
            for user, change in ((payer, -amount), (payee, amount)):
                self.db.execute(
                    "UPDATE wallets SET cash = ROUND(cash + ?, 2)"
                    " WHERE guild_id = ? AND user_id = ?",
                    (change, guild, user),
                )

    def market_shorts(self, guild: int, user: int | None = None) -> list[Short]:
        rows = self.db.execute(
            "SELECT user_id, emoji_id, n, collateral, proceeds, channel_id"
            " FROM market_shorts"
            " WHERE guild_id = ? AND (? IS NULL OR user_id = ?) ORDER BY rowid",
            (guild, user, user),
        ).fetchall()
        return [
            Short(int(r[0]), int(r[1]), int(r[2]), float(r[3]), float(r[4]), int(r[5]))
            for r in rows
        ]

    def market_set_short(self, guild: int, short: Short, cash: float) -> None:
        with self.db:
            self.set_cash(guild, short.user, cash)
            if short.count <= 0:
                self.db.execute(
                    "DELETE FROM market_shorts"
                    " WHERE guild_id = ? AND user_id = ? AND emoji_id = ?",
                    (guild, short.user, short.emoji),
                )
                return
            self.db.execute(
                "INSERT OR REPLACE INTO market_shorts"
                " (guild_id, user_id, emoji_id, n, collateral, proceeds, channel_id)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    guild,
                    short.user,
                    short.emoji,
                    short.count,
                    short.collateral,
                    short.proceeds,
                    short.channel,
                ),
            )

    def market_channel(self, guild: int) -> int | None:
        row = self.db.execute(
            "SELECT channel_id FROM market_channels WHERE guild_id = ?", (guild,)
        ).fetchone()
        return None if row is None else int(row[0])

    def market_set_channel(self, guild: int, channel: int) -> None:
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO market_channels (guild_id, channel_id)"
                " VALUES (?, ?)",
                (guild, channel),
            )

    def ipo_open(self, ipo: Ipo) -> None:
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO ipos (guild_id, emoji_id, ends)"
                " VALUES (?, ?, ?)",
                (ipo.guild, ipo.emoji, ipo.ends),
            )

    def ipos(self, guild: int | None = None) -> list[Ipo]:
        rows = self.db.execute(
            "SELECT guild_id, emoji_id, ends FROM ipos"
            " WHERE ? IS NULL OR guild_id = ? ORDER BY ends",
            (guild, guild),
        ).fetchall()
        return [Ipo(int(r[0]), int(r[1]), int(r[2])) for r in rows]

    def ipo_bids(self, ipo: Ipo) -> list[Bid]:
        rows = self.db.execute(
            "SELECT id, user_id, price, n FROM ipo_bids"
            " WHERE guild_id = ? AND emoji_id = ? ORDER BY id",
            (ipo.guild, ipo.emoji),
        ).fetchall()
        return [Bid(int(r[0]), int(r[1]), float(r[2]), int(r[3])) for r in rows]

    def ipo_locked(self, guild: int, user: int) -> float:
        row = self.db.execute(
            "SELECT COALESCE(SUM(price * n), 0) FROM ipo_bids"
            " WHERE guild_id = ? AND user_id = ?",
            (guild, user),
        ).fetchone()
        return round(float(row[0]), 2)

    def ipo_add_bid(self, ipo: Ipo, bid: Bid, cash: float) -> None:
        with self.db:
            self.set_cash(ipo.guild, bid.user, cash)
            self.db.execute(
                "INSERT INTO ipo_bids (guild_id, emoji_id, user_id, price, n)"
                " VALUES (?, ?, ?, ?, ?)",
                (ipo.guild, ipo.emoji, bid.user, bid.price, bid.count),
            )

    def ipo_close(
        self,
        ipo: Ipo,
        price: float,
        cash: dict[int, float],
        shares: dict[int, int],
    ) -> None:
        with self.db:
            for user, amount in cash.items():
                self.set_cash(ipo.guild, user, amount)
            for user, count in shares.items():
                self.db.execute(
                    "INSERT INTO market_shares (guild_id, user_id, emoji_id, n)"
                    " VALUES (?, ?, ?, ?) ON CONFLICT (guild_id, user_id, emoji_id)"
                    " DO UPDATE SET n = n + excluded.n",
                    (ipo.guild, user, ipo.emoji, count),
                )
            self.db.execute(
                "INSERT OR REPLACE INTO market_stocks (guild_id, emoji_id, price, uses)"
                " VALUES (?, ?, ?, 0)",
                (ipo.guild, ipo.emoji, price),
            )
            for table in ("market_history", "market_events", "ipo_bids", "ipos"):
                self.db.execute(
                    f"DELETE FROM {table} WHERE guild_id = ? AND emoji_id = ?",  # noqa: S608
                    (ipo.guild, ipo.emoji),
                )

    def predict_open(  # noqa: PLR0913
        self,
        guild: int,
        channel: int,
        kind: str,
        question: str,
        *,
        author: int | None,
        opened: int,
        closes: int,
        line: int | None = None,
        day: str | None = None,
    ) -> int:
        with self.db:
            cursor = self.db.execute(
                "INSERT INTO predict_markets (guild_id, channel_id, kind, question,"
                " author, opened, closes, line, day)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (guild, channel, kind, question, author, opened, closes, line, day),
            )
        return int(cursor.lastrowid or 0)

    def predict_has_day(self, guild: int, day: str) -> bool:
        row = self.db.execute(
            "SELECT 1 FROM predict_markets WHERE guild_id = ? AND day = ?",
            (guild, day),
        ).fetchone()
        return row is not None

    def predict_market(self, guild: int, market: int) -> Prediction | None:
        row = self.db.execute(
            f"SELECT {PREDICTION_COLUMNS} FROM predict_markets"  # noqa: S608
            " WHERE guild_id = ? AND id = ?",
            (guild, market),
        ).fetchone()
        return None if row is None else prediction(tuple(row))

    def predict_unsettled(self, guild: int | None = None) -> list[Prediction]:
        rows = self.db.execute(
            f"SELECT {PREDICTION_COLUMNS} FROM predict_markets"  # noqa: S608
            " WHERE result IS NULL AND (? IS NULL OR guild_id = ?) ORDER BY id",
            (guild, guild),
        ).fetchall()
        return [prediction(tuple(r)) for r in rows]

    def predict_trade(  # noqa: PLR0913
        self,
        market: Prediction,
        user: int,
        side: str,
        shares: float,
        cost: float,
        *,
        cash: float,
    ) -> None:
        column = "q_yes" if side == "yes" else "q_no"
        with self.db:
            self.set_cash(market.guild, user, cash)
            self.db.execute(
                f"UPDATE predict_markets SET {column} = {column} + ?"  # noqa: S608
                " WHERE id = ?",
                (shares, market.id),
            )
            self.db.execute(
                "INSERT INTO predict_positions (market_id, user_id, side, shares, cost)"
                " VALUES (?, ?, ?, ?, ?) ON CONFLICT (market_id, user_id, side)"
                " DO UPDATE SET shares = shares + excluded.shares,"
                " cost = cost + excluded.cost",
                (market.id, user, side, shares, cost),
            )

    def predict_positions(
        self,
        market: int | None = None,
        guild: int | None = None,
        user: int | None = None,
    ) -> list[Position]:
        rows = self.db.execute(
            "SELECT p.market_id, p.user_id, p.side, p.shares, p.cost"
            " FROM predict_positions p JOIN predict_markets m ON m.id = p.market_id"
            " WHERE m.result IS NULL AND (? IS NULL OR m.id = ?)"
            " AND (? IS NULL OR m.guild_id = ?) AND (? IS NULL OR p.user_id = ?)"
            " ORDER BY p.market_id, p.side",
            (market, market, guild, guild, user, user),
        ).fetchall()
        return [
            Position(int(r[0]), int(r[1]), str(r[2]), float(r[3]), float(r[4]))
            for r in rows
        ]

    def predict_start_case(self, market: int, ends: int) -> None:
        with self.db:
            self.db.execute(
                "UPDATE predict_markets SET case_ends = ? WHERE id = ?", (ends, market)
            )

    def predict_add_evidence(self, market: int, user: int, text: str) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO predict_evidence (market_id, user_id, text)"
                " VALUES (?, ?, ?)",
                (market, user, text),
            )

    def predict_evidence(self, market: int) -> list[tuple[int, str]]:
        rows = self.db.execute(
            "SELECT user_id, text FROM predict_evidence WHERE market_id = ?"
            " ORDER BY id",
            (market,),
        ).fetchall()
        return [(int(r[0]), str(r[1])) for r in rows]

    def predict_settle(
        self, market: Prediction, result: str, payouts: dict[int, float]
    ) -> None:
        with self.db:
            for user, cash in payouts.items():
                self.set_cash(market.guild, user, cash)
            self.db.execute(
                "UPDATE predict_markets SET result = ? WHERE id = ?",
                (result, market.id),
            )

    def capy_fainted_between(self, guild: int, start: int, end: int) -> bool:
        row = self.db.execute(
            "SELECT 1 FROM capy_faints WHERE guild_id = ? AND fainted >= ?"
            " AND fainted < ?",
            (guild, start, end),
        ).fetchone()
        return row is not None
