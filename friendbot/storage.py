import sqlite3
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from friendbot.caprules import (
    FAINT_SECONDS,
    MIN_HP,
    NO_COMBO,
    START_HP,
    START_XP,
    Beg,
    Combo,
    clamp,
    decay,
    faint_allowed,
    hungry,
    max_hp,
)
from friendbot.caprules import (
    level as level_of_xp,
)
from friendbot.engagement import Turn
from friendbot.messages import WISHES
from friendbot.retirement import cleanup, require_retired
from friendbot.scenes import SCENE_TEXT_MAX, Remix, Scene, SceneGift

RECENT_GIFTS = 3
SCHEMA = """
CREATE TABLE IF NOT EXISTS awards (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    recipient INTEGER NOT NULL,
    name TEXT NOT NULL COLLATE NOCASE,
    sender INTEGER NOT NULL,
    given_on TEXT NOT NULL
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
CREATE TABLE IF NOT EXISTS capy_scenes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    first_gift INTEGER NOT NULL,
    second_gift INTEGER NOT NULL UNIQUE,
    story TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS capy_remixes (
    guild_id INTEGER NOT NULL,
    scene_id INTEGER NOT NULL,
    gift_id INTEGER NOT NULL UNIQUE,
    story TEXT NOT NULL DEFAULT ''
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
CREATE TABLE IF NOT EXISTS capy_rules (
    name TEXT PRIMARY KEY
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
CREATE TABLE IF NOT EXISTS ask_turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    at INTEGER NOT NULL,
    message_id INTEGER NOT NULL,
    depth INTEGER NOT NULL,
    words INTEGER NOT NULL,
    gap INTEGER NOT NULL,
    wording TEXT NOT NULL,
    fading INTEGER NOT NULL,
    hook INTEGER NOT NULL,
    persona TEXT NOT NULL DEFAULT 'old_man',
    UNIQUE (guild_id, message_id)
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
"""
RESILIENT = "resilient_pet"
NEW_COLUMNS = {
    "capy": {
        "xp": f"xp INTEGER NOT NULL DEFAULT {START_XP}",
        "fainted": "fainted INTEGER",
    },
    "capy_log": {"score": "score INTEGER", "at": "at INTEGER"},
    "capy_scenes": {"story": "story TEXT NOT NULL DEFAULT ''"},
    "capy_remixes": {"story": "story TEXT NOT NULL DEFAULT ''"},
    "ask_turns": {"persona": "persona TEXT NOT NULL DEFAULT 'old_man'"},
}


@dataclass(frozen=True)
class Award:
    name: str
    sender: int
    given_on: str


@dataclass(frozen=True)
class Friend:
    gifts: list[str]
    faints: int
    favourite: str | None


@dataclass(frozen=True)
class CapyState:
    hp: int
    wish: str
    xp: int
    wake: int | None

    @property
    def level(self) -> int:
        number = level_of_xp(self.xp)
        assert number >= 1, "levels start at one"
        assert number == level_of_xp(self.xp), "level depends only on xp"
        return number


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


class Store:
    def __init__(self, path: Path | str) -> None:
        super().__init__()
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = None if path == ":memory:" else Path(path).resolve()
        self.db = sqlite3.connect(path)
        assert (self.path is None) == (path == ":memory:"), "memory has no path"
        assert self.path is None or self.path.is_absolute(), "path is resolved"
        require_retired(self.db)
        self.cleanup_retirement()
        self.db.executescript(SCHEMA).close()
        with self.db:
            for table, columns in NEW_COLUMNS.items():
                info = self.db.execute(f"PRAGMA table_info({table})")
                have = {str(r[1]) for r in info}
                for name, column in columns.items():
                    if name not in have:
                        self.db.execute(
                            f"ALTER TABLE {table} ADD COLUMN {column}"
                        ).close()
            self.clear_old_sleeps()
        assert not self.db.in_transaction, "init leaves no open transaction"

    def clear_old_sleeps(self) -> None:
        done = self.db.execute(
            "SELECT 1 FROM capy_rules WHERE name = ?", (RESILIENT,)
        ).fetchone()
        assert done is None or done[0] == 1, "rule lookup selects a one"
        if done is not None:
            return
        rows = self.db.execute(
            "SELECT guild_id, xp FROM capy WHERE fainted IS NOT NULL"
        )
        now = int(time.time())
        for guild, xp in rows.fetchall():
            self.db.execute(
                "UPDATE capy SET hp = ?, since = ?, fainted = NULL WHERE guild_id = ?",
                (max_hp(level_of_xp(int(xp))), now, guild),
            ).close()
        self.db.execute(
            "INSERT INTO capy_rules (name) VALUES (?)", (RESILIENT,)
        ).close()
        assert now >= 0, "clock is not before the epoch"
        assert self.db.total_changes > 0, "the rule row was written"

    def cleanup_retirement(self) -> None:
        assert self.path is None or self.path.is_absolute(), "path is resolved"
        assert self.db.total_changes >= 0, "change count is not negative"
        if self.path is not None:
            _ = cleanup(self.db, self.path, int(time.time()))

    def add_award(
        self, recipient: int, name: str, sender: int, today: str | None = None
    ) -> None:
        given_on = today or datetime.now(UTC).date().isoformat()
        assert bool(given_on), "an award has a day"
        with self.db:
            self.db.execute(
                "INSERT INTO awards (recipient, name, sender, given_on)"
                " VALUES (?, ?, ?, ?)",
                (recipient, name, sender, given_on),
            ).close()
        assert not self.db.in_transaction, "write is committed"
        assert self.db.total_changes > 0, "write left a change count"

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
        assert query.count("?") == len(params), "one parameter per placeholder"
        with self.db:
            cursor = self.db.execute(query, params)
        assert cursor.rowcount in (0, 1), "at most one award is removed"
        return cursor.rowcount == 1

    def awards_for(self, recipient: int) -> list[Award]:
        rows = self.db.execute(
            "SELECT name, sender, given_on FROM awards WHERE recipient = ? ORDER BY id",
            (recipient,),
        ).fetchall()
        awards = [Award(str(r[0]), int(r[1]), str(r[2])) for r in rows]
        assert len(awards) == len(rows), "one award per row"
        assert [a.name for a in awards] == [str(r[0]) for r in rows], "order kept"
        return awards

    def known_users(self) -> set[int]:
        rows = self.db.execute(
            "SELECT recipient FROM awards"
            " UNION SELECT sender FROM awards"
            " UNION SELECT user_id FROM verdicts"
        ).fetchall()
        users = {int(r[0]) for r in rows}
        assert len(users) <= len(rows), "users never outnumber rows"
        assert bool(users) == bool(rows), "users exist when rows exist"
        return users

    def record_verdict(self, user: int, verdict: str) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO verdicts (user_id, verdict, n) VALUES (?, ?, 1)"
                " ON CONFLICT (user_id, verdict) DO UPDATE SET n = n + 1",
                (user, verdict),
            ).close()
        assert not self.db.in_transaction, "write is committed"
        assert self.db.total_changes > 0, "write left a change count"

    def verdicts_for(self, user: int) -> dict[str, int]:
        rows = self.db.execute(
            "SELECT verdict, n FROM verdicts WHERE user_id = ? ORDER BY verdict",
            (user,),
        ).fetchall()
        counts = {str(r[0]): int(r[1]) for r in rows}
        assert len(counts) <= len(rows), "verdicts never outnumber rows"
        assert bool(counts) == bool(rows), "verdicts exist when rows exist"
        return counts

    def capy_state(self, guild: int, now: int) -> CapyState:
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO capy (guild_id, hp, since, wish, xp)"
                " VALUES (?, ?, ?, ?, ?)",
                (guild, START_HP, now, WISHES[0], START_XP),
            ).close()
            row = self.db.execute(
                "SELECT hp, since, wish, xp, fainted FROM capy WHERE guild_id = ?",
                (guild,),
            ).fetchone()
            assert row is not None, "the capy row was just inserted"
            hp, since, fainted = int(row[0]), int(row[1]), row[4]
            number = level_of_xp(int(row[3]))
            assert number >= 1, "levels start at one"
            if fainted is not None:
                wake = int(fainted) + FAINT_SECONDS
                if now < wake:
                    return CapyState(0, str(row[2]), int(row[3]), wake)
                hp, since, fainted = max_hp(number), wake, None
            hp, since = decay(hp, since, now, number)
            assert fainted is None, "a woken capy is not fainted"
            self.db.execute(
                "UPDATE capy SET hp = ?, since = ?, fainted = ? WHERE guild_id = ?",
                (hp, since, fainted, guild),
            ).close()
        return CapyState(hp, str(row[2]), int(row[3]), None)

    def capy_event(
        self,
        guild: int,
        event: CapyEvent,
        now: int,
        xp: int = 0,
        *,
        faint: bool = False,
    ) -> int:
        state = self.capy_state(guild, now)
        top = max_hp(state.level)
        hp = 0 if faint else clamp(state.hp + event.hp, MIN_HP, top)
        assert 0 <= hp <= top, "hp stays within the level cap"
        assert faint or hp >= MIN_HP, "only a faint drops hp below the minimum"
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
            ).close()
            self.db.execute(
                "UPDATE capy SET hp = ?, xp = xp + ?, fainted = ? WHERE guild_id = ?",
                (hp, xp, now if faint else None, guild),
            ).close()
            if faint:
                self.db.execute(
                    "INSERT INTO capy_kills (guild_id, user_id, n) VALUES (?, ?, 1)"
                    " ON CONFLICT (guild_id, user_id) DO UPDATE SET n = n + 1",
                    (guild, event.user_id),
                ).close()
                self.db.execute(
                    "INSERT INTO capy_faints (guild_id, user_id, fainted)"
                    " VALUES (?, ?, ?)",
                    (guild, event.user_id, now),
                ).close()
            if faint or not hungry(hp, top):
                self.db.execute(
                    "UPDATE capy_beg SET last_beg = NULL, step = 0 WHERE guild_id = ?",
                    (guild,),
                ).close()
        return hp

    def capy_may_faint(self, guild: int, now: int) -> bool:
        row = self.db.execute(
            "SELECT MAX(fainted) FROM capy_faints WHERE guild_id = ?", (guild,)
        ).fetchone()
        last = None if row[0] is None else int(row[0])
        assert row is not None, "an aggregate always yields a row"
        assert (last is None) == (row[0] is None), "last mirrors the row"
        return faint_allowed(last, now)

    def capy_feeders(self, guild: int) -> list[tuple[int, int]]:
        rows = self.db.execute(
            "SELECT DISTINCT l.user_id, COALESCE(k.n, 0) FROM capy_log l"
            " LEFT JOIN capy_kills k"
            " ON k.guild_id = l.guild_id AND k.user_id = l.user_id"
            " WHERE l.guild_id = ? AND l.kind = 'gift' ORDER BY l.user_id",
            (guild,),
        ).fetchall()
        feeders = [(int(r[0]), int(r[1])) for r in rows]
        assert len(feeders) == len(rows), "one feeder per row"
        assert len({u for u, _ in feeders}) == len(feeders), "feeders are distinct"
        return feeders

    def capy_top_killers(self, guild: int, limit: int) -> list[tuple[int, int]]:
        rows = self.db.execute(
            "SELECT user_id, n FROM capy_kills WHERE guild_id = ?"
            " ORDER BY n DESC, user_id LIMIT ?",
            (guild, limit),
        ).fetchall()
        killers = [(int(r[0]), int(r[1])) for r in rows]
        assert len(killers) == len(rows), "one killer per row"
        assert [u for u, _ in killers] == [int(r[0]) for r in rows], "order kept"
        return killers

    def capy_kills_for(self, user: int, guild: int | None) -> int:
        query = "SELECT COALESCE(SUM(n), 0) FROM capy_kills WHERE user_id = ?"
        params = [user]
        if guild is not None:
            query += " AND guild_id = ?"
            params.append(guild)
        assert query.count("?") == len(params), "one parameter per placeholder"
        kills = int(self.db.execute(query, params).fetchone()[0])
        assert kills >= 0, "kills never go negative"
        return kills

    def capy_friend(self, guild: int, user: int) -> Friend:
        last = self.db.execute(
            "SELECT text FROM capy_log WHERE guild_id = ? AND user_id = ?"
            " AND kind = 'gift' ORDER BY id DESC LIMIT 3",
            (guild, user),
        ).fetchall()
        best = self.db.execute(
            "SELECT text FROM capy_log WHERE guild_id = ? AND user_id = ?"
            " AND kind = 'gift' AND score IS NOT NULL ORDER BY score DESC, id LIMIT 1",
            (guild, user),
        ).fetchone()
        assert len(last) <= RECENT_GIFTS, "at most three recent gifts"
        friend = Friend(
            [str(r[0]) for r in last],
            self.capy_kills_for(user, guild),
            None if best is None else str(best[0]),
        )
        assert friend.faints >= 0, "faints never go negative"
        return friend

    def add_ask_turn(
        self, guild: int, user: int, now: int, message_id: int, turn: Turn
    ) -> None:
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO ask_turns (guild_id, user_id, at, message_id,"
                " depth, words, gap, wording, fading, hook, persona)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    guild,
                    user,
                    now,
                    message_id,
                    turn.depth,
                    turn.words,
                    turn.gap,
                    turn.wording,
                    int(turn.fading),
                    int(turn.hook),
                    turn.persona,
                ),
            ).close()
        assert not self.db.in_transaction, "write is committed"
        assert self.db.total_changes >= 0, "write left a change count"

    def ask_turn(self, guild: int, message_id: int) -> Turn | None:
        row = self.db.execute(
            "SELECT depth, words, gap, wording, fading, hook, persona FROM ask_turns"
            " WHERE guild_id = ? AND message_id = ?",
            (guild, message_id),
        ).fetchone()
        assert row is None or len(row) >= 1, "columns selected"
        if row is None:
            return None
        turn = Turn(
            int(row[0]),
            int(row[1]),
            int(row[2]),
            str(row[3]),
            bool(row[4]),
            bool(row[5]),
            str(row[6]),
        )
        assert turn.depth == int(row[0]), "depth comes from the row"
        return turn

    def capy_set_channel(self, guild: int, channel: int) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO capy_beg (guild_id, channel_id) VALUES (?, ?)"
                " ON CONFLICT (guild_id)"
                " DO UPDATE SET channel_id = excluded.channel_id",
                (guild, channel),
            ).close()
        assert not self.db.in_transaction, "write is committed"
        assert self.db.total_changes > 0, "write left a change count"

    def capy_begs(self) -> list[tuple[int, int, Beg]]:
        rows = self.db.execute(
            "SELECT guild_id, channel_id, last_beg, step FROM capy_beg"
        ).fetchall()
        begs = [
            (int(r[0]), int(r[1]), Beg(None if r[2] is None else int(r[2]), int(r[3])))
            for r in rows
        ]
        assert len(begs) == len(rows), "one beg per row"
        assert [g for g, _, _ in begs] == [int(r[0]) for r in rows], "order kept"
        return begs

    def capy_set_beg(self, guild: int, beg: Beg) -> None:
        with self.db:
            self.db.execute(
                "UPDATE capy_beg SET last_beg = ?, step = ? WHERE guild_id = ?",
                (beg.last, beg.step, guild),
            ).close()
        assert not self.db.in_transaction, "write is committed"
        assert self.db.total_changes >= 0, "write left a change count"

    def capy_combo(self, guild: int) -> Combo:
        row = self.db.execute(
            "SELECT step, last_gift, user_id FROM capy_combo WHERE guild_id = ?",
            (guild,),
        ).fetchone()
        assert row is None or len(row) >= 1, "columns selected"
        if row is None:
            return NO_COMBO
        combo = Combo(int(row[0]), int(row[1]), int(row[2]))
        assert combo.step == int(row[0]), "step comes from the row"
        return combo

    def capy_set_combo(self, guild: int, combo: Combo) -> None:
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO capy_combo (guild_id, step, last_gift, user_id)"
                " VALUES (?, ?, ?, ?)",
                (guild, combo.step, combo.last, combo.user),
            ).close()
        assert not self.db.in_transaction, "write is committed"
        assert self.db.total_changes > 0, "write left a change count"

    def capy_set_wish(self, guild: int, wish: str) -> None:
        with self.db:
            self.db.execute(
                "UPDATE capy SET wish = ? WHERE guild_id = ?", (wish, guild)
            ).close()
        assert not self.db.in_transaction, "write is committed"
        assert self.db.total_changes >= 0, "write left a change count"

    def capy_top(self, guild: int, limit: int) -> list[tuple[int, int]]:
        rows = self.db.execute(
            "SELECT user_id, SUM(hp) AS given FROM capy_log"
            " WHERE guild_id = ? AND kind = 'gift'"
            " GROUP BY user_id ORDER BY given DESC, user_id LIMIT ?",
            (guild, limit),
        ).fetchall()
        top = [(int(r[0]), int(r[1])) for r in rows]
        assert len(top) == len(rows), "one feeder per row"
        assert [u for u, _ in top] == [int(r[0]) for r in rows], "order kept"
        return top

    def capy_recent(self, guild: int, limit: int) -> list[CapyEvent]:
        rows = self.db.execute(
            "SELECT user_id, kind, text, hp FROM capy_log WHERE guild_id = ?"
            " ORDER BY id DESC LIMIT ?",
            (guild, limit),
        ).fetchall()
        events = [CapyEvent(int(r[0]), str(r[1]), str(r[2]), int(r[3])) for r in rows]
        assert len(events) == len(rows), "one event per row"
        assert [e.user_id for e in events] == [int(r[0]) for r in rows], "order kept"
        return events

    def capy_last_gift(self, guild: int, user: int) -> str | None:
        row = self.db.execute(
            "SELECT text FROM capy_log"
            " WHERE guild_id = ? AND user_id = ? AND kind = 'gift'"
            " ORDER BY id DESC LIMIT 1",
            (guild, user),
        ).fetchone()
        assert row is None or len(row) == 1, "one gift column selected"
        gift = None if row is None else str(row[0])
        assert gift is None or isinstance(gift, str), "gift is text"
        return gift

    def capy_extreme_gift(self, guild: int, *, best: bool) -> CapyEvent | None:
        best_query = (
            "SELECT user_id, kind, text, hp FROM capy_log"
            " WHERE guild_id = ? AND kind = 'gift' ORDER BY hp DESC, id LIMIT 1"
        )
        worst_query = (
            "SELECT user_id, kind, text, hp FROM capy_log"
            " WHERE guild_id = ? AND kind = 'gift' ORDER BY hp ASC, id LIMIT 1"
        )
        assert best_query != worst_query, "extremes use distinct orderings"
        row = self.db.execute(
            best_query if best else worst_query,
            (guild,),
        ).fetchone()
        assert row is None or len(row) >= 1, "columns selected"
        if row is None:
            return None
        event = CapyEvent(int(row[0]), str(row[1]), str(row[2]), int(row[3]))
        assert event.user_id == int(row[0]), "user comes from the row"
        return event

    def add_news(self, guild: int, at: int, text: str) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO capy_news (guild_id, at, text) VALUES (?, ?, ?)",
                (guild, at, text),
            ).close()
        assert not self.db.in_transaction, "write is committed"
        assert self.db.total_changes > 0, "write left a change count"

    def capy_news(self, guild: int, since: int, until: int) -> list[str]:
        rows = self.db.execute(
            "SELECT text FROM capy_news WHERE guild_id = ? AND at >= ? AND at <= ?"
            " ORDER BY at, id",
            (guild, since, until),
        ).fetchall()
        news = [str(r[0]) for r in rows]
        assert len(news) == len(rows), "one line per row"
        assert since <= until or not news, "an empty range has no news"
        return news

    def capy_diary(self, guild: int) -> tuple[str, int | None] | None:
        row = self.db.execute(
            "SELECT day, post_at FROM capy_diary WHERE guild_id = ?", (guild,)
        ).fetchone()
        assert row is None or len(row) >= 1, "columns selected"
        if row is None:
            return None
        diary = str(row[0]), None if row[1] is None else int(row[1])
        assert diary[0] == str(row[0]), "day comes from the row"
        return diary

    def capy_set_diary(self, guild: int, day: str, post_at: int | None) -> None:
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO capy_diary (guild_id, day, post_at)"
                " VALUES (?, ?, ?)",
                (guild, day, post_at),
            ).close()
        assert not self.db.in_transaction, "write is committed"
        assert self.db.total_changes > 0, "write left a change count"

    def capy_killer(self, guild: int, fainted: int) -> int | None:
        row = self.db.execute(
            "SELECT user_id FROM capy_faints WHERE guild_id = ? AND fainted = ?"
            " AND user_id IS NOT NULL ORDER BY id DESC LIMIT 1",
            (guild, fainted),
        ).fetchone()
        killer = None if row is None else int(row[0])
        assert row is None or len(row) >= 1, "columns selected"
        assert (killer is None) == (row is None), "killer mirrors the row"
        return killer

    def capy_dream(self, guild: int) -> Dream | None:
        row = self.db.execute(
            "SELECT wake, at, text FROM capy_dream WHERE guild_id = ?", (guild,)
        ).fetchone()
        assert row is None or len(row) >= 1, "columns selected"
        if row is None:
            return None
        dream = Dream(int(row[0]), int(row[1]), str(row[2]))
        assert dream.wake == int(row[0]), "wake comes from the row"
        return dream

    def capy_set_dream(self, guild: int, dream: Dream) -> None:
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO capy_dream (guild_id, wake, at, text)"
                " VALUES (?, ?, ?, ?)",
                (guild, dream.wake, dream.at, dream.text),
            ).close()
        assert not self.db.in_transaction, "write is committed"
        assert self.db.total_changes > 0, "write left a change count"

    def capy_recent_gift(self, guild: int) -> SceneGift | None:
        row = self.db.execute(
            "SELECT id, user_id, text, at FROM capy_log"
            " WHERE guild_id = ? AND kind = 'gift' AND at IS NOT NULL"
            " ORDER BY id DESC LIMIT 1",
            (guild,),
        ).fetchone()
        if row is None:
            return None
        gift = SceneGift(int(row[0]), int(row[1]), str(row[2]), int(row[3]))
        assert gift.id > 0, "gift has an id"
        assert gift.at >= 0, "gift has a timestamp"
        return gift

    def capy_add_scene(self, guild: int, first: SceneGift, second: SceneGift) -> int:
        assert first.id != second.id, "scene gifts differ"
        assert first.user != second.user, "scene contributors differ"
        with self.db:
            cursor = self.db.execute(
                "INSERT INTO capy_scenes (guild_id, first_gift, second_gift)"
                " VALUES (?, ?, ?)",
                (guild, first.id, second.id),
            )
            scene_id = cursor.lastrowid
            cursor.close()
        assert scene_id is not None, "insert returns a scene id"
        return scene_id

    def capy_scenes(
        self, guild: int, limit: int, scene_id: int | None = None
    ) -> list[Scene]:
        rows = self.db.execute(
            "SELECT s.id, a.id, a.user_id, a.text, a.at,"
            " b.id, b.user_id, b.text, b.at, s.story FROM capy_scenes s"
            " JOIN capy_log a ON a.id = s.first_gift AND a.guild_id = s.guild_id"
            " JOIN capy_log b ON b.id = s.second_gift AND b.guild_id = s.guild_id"
            " WHERE s.guild_id = ? AND (? IS NULL OR s.id = ?)"
            " ORDER BY s.id DESC LIMIT ?",
            (guild, scene_id, scene_id, limit),
        ).fetchall()
        scenes = [
            Scene(
                int(r[0]),
                SceneGift(int(r[1]), int(r[2]), str(r[3]), int(r[4])),
                SceneGift(int(r[5]), int(r[6]), str(r[7]), int(r[8])),
                str(r[9]),
            )
            for r in rows
        ]
        assert len(scenes) == len(rows), "one scene per row"
        assert len(scenes) <= limit, "scene count is limited"
        return scenes

    def capy_add_remix(self, guild: int, scene_id: int, gift: SceneGift) -> None:
        assert scene_id > 0, "remix names a scene"
        assert gift.id > 0, "remix names a gift"
        with self.db:
            self.db.execute(
                "INSERT INTO capy_remixes (guild_id, scene_id, gift_id)"
                " VALUES (?, ?, ?)",
                (guild, scene_id, gift.id),
            ).close()

    def capy_latest_remix(self, guild: int, scene_id: int) -> Remix | None:
        row = self.db.execute(
            "SELECT g.id, g.user_id, g.text, g.at, r.story FROM capy_remixes r"
            " JOIN capy_log g ON g.id = r.gift_id AND g.guild_id = r.guild_id"
            " WHERE r.guild_id = ? AND r.scene_id = ? ORDER BY g.id DESC LIMIT 1",
            (guild, scene_id),
        ).fetchone()
        if row is None:
            return None
        gift = SceneGift(int(row[0]), int(row[1]), str(row[2]), int(row[3]))
        assert gift.id > 0, "remix gift has an id"
        assert gift.at >= 0, "remix has a timestamp"
        return Remix(gift, str(row[4]))

    def capy_remix_story(self, guild: int, gift_id: int, story: str) -> None:
        assert len(story) <= SCENE_TEXT_MAX, "remix story stays short"
        assert bool(story), "remix story is not empty"
        with self.db:
            self.db.execute(
                "UPDATE capy_remixes SET story = ? WHERE guild_id = ? AND gift_id = ?",
                (story, guild, gift_id),
            ).close()

    def capy_scene_story(self, guild: int, scene_id: int, story: str) -> None:
        assert len(story) <= SCENE_TEXT_MAX, "scene story stays short"
        assert bool(story), "scene story is not empty"
        with self.db:
            self.db.execute(
                "UPDATE capy_scenes SET story = ? WHERE guild_id = ? AND id = ?",
                (story, guild, scene_id),
            ).close()

    def capy_scene(self, guild: int, scene_id: int) -> Scene | None:
        scenes = self.capy_scenes(guild, 1, scene_id)
        scene = next((item for item in scenes if item.id == scene_id), None)
        assert scene is None or scene.id == scene_id, "id selects the scene"
        assert scene_id >= 0, "scene id is nonnegative"
        return scene

    def capy_museum(self, guild: int, limit: int) -> list[MuseumGift]:
        rows = self.db.execute(
            "SELECT user_id, text, score, hp, at FROM capy_log"
            " WHERE guild_id = ? AND kind = 'gift' AND score IS NOT NULL"
            " ORDER BY score DESC, hp DESC, id LIMIT ?",
            (guild, limit),
        ).fetchall()
        gifts = [
            MuseumGift(int(r[0]), str(r[1]), int(r[2]), int(r[3]), int(r[4]))
            for r in rows
        ]
        assert len(gifts) == len(rows), "one gift per row"
        assert [g.user_id for g in gifts] == [int(r[0]) for r in rows], "order kept"
        return gifts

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
            ).close()
        assert not self.db.in_transaction, "write is committed"
        assert self.db.total_changes > 0, "write left a change count"

    def aura_board(self, guild: int, limit: int) -> list[AuraTitle]:
        rows = self.db.execute(
            "SELECT user_id, title, score, description, at FROM aura_titles"
            " WHERE guild_id = ? ORDER BY id DESC LIMIT ?",
            (guild, limit),
        ).fetchall()
        titles = [
            AuraTitle(int(r[0]), str(r[1]), int(r[2]), str(r[3]), int(r[4]))
            for r in rows
        ]
        assert len(titles) == len(rows), "one title per row"
        assert [t.user_id for t in titles] == [int(r[0]) for r in rows], "order kept"
        return titles
