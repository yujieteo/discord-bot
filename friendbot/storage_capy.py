from friendbot.caprules import (
    FAINT_SECONDS,
    MIN_HP,
    START_HP,
    START_XP,
    clamp,
    decay,
    faint_allowed,
    hungry,
    max_hp,
)
from friendbot.caprules import (
    level as level_of_xp,
)
from friendbot.messages import WISHES
from friendbot.storage_database import Database
from friendbot.storage_models import CapyEvent, CapyState, Friend

RECENT_GIFTS = 3


class CapyStorage(Database):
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
            self.log_capy_event(guild, event, now)
            self.db.execute(
                "UPDATE capy SET hp = ?, xp = xp + ?, fainted = ? WHERE guild_id = ?",
                (hp, xp, now if faint else None, guild),
            ).close()
            if faint:
                self.log_capy_faint(guild, event.user_id, now)
            if faint or not hungry(hp, top):
                self.db.execute(
                    "UPDATE capy_beg SET last_beg = NULL, step = 0 WHERE guild_id = ?",
                    (guild,),
                ).close()
        return hp

    def log_capy_event(self, guild: int, event: CapyEvent, now: int) -> None:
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

    def log_capy_faint(self, guild: int, user: int, now: int) -> None:
        self.db.execute(
            "INSERT INTO capy_kills (guild_id, user_id, n) VALUES (?, ?, 1)"
            " ON CONFLICT (guild_id, user_id) DO UPDATE SET n = n + 1",
            (guild, user),
        ).close()
        self.db.execute(
            "INSERT INTO capy_faints (guild_id, user_id, fainted) VALUES (?, ?, ?)",
            (guild, user, now),
        ).close()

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
