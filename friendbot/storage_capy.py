from friendbot.caprules import (
    FAINT_SECONDS,
    MIN_HP,
    START_HP,
    START_XP,
    clamp,
    decay,
    faint_allowed,
    max_hp,
)
from friendbot.caprules import (
    level as level_of_xp,
)
from friendbot.messages import WISHES
from friendbot.storage_database import Database
from friendbot.storage_models import CapyEvent, CapyState


class CapyStorage(Database):
    def capy_state(self, guild: int, now: int) -> CapyState:
        query = "SELECT hp, since, wish, xp, fainted FROM capy WHERE guild_id = ?"
        row = self.db.execute(query, (guild,)).fetchone()
        if row is None:
            with self.db:
                self.db.execute(
                    "INSERT OR IGNORE INTO capy (guild_id, hp, since, wish, xp)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (guild, START_HP, now, WISHES[0], START_XP),
                ).close()
            row = self.db.execute(query, (guild,)).fetchone()
        hp, since, fainted = int(row[0]), int(row[1]), row[4]
        number = level_of_xp(int(row[3]))
        if fainted is not None:
            wake = int(fainted) + FAINT_SECONDS
            if now < wake:
                return CapyState(0, str(row[2]), int(row[3]), wake)
            hp, since = max_hp(number), wake
        hp, since = decay(hp, since, now, number)
        if (hp, since, fainted) != (int(row[0]), int(row[1]), None):
            with self.db:
                self.db.execute(
                    "UPDATE capy SET hp = ?, since = ?, fainted = NULL"
                    " WHERE guild_id = ?",
                    (hp, since, guild),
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
        with self.db:
            self.log_capy_event(guild, event, now)
            self.db.execute(
                "UPDATE capy SET hp = ?, xp = xp + ?, fainted = ? WHERE guild_id = ?",
                (hp, xp, now if faint else None, guild),
            ).close()
            if faint:
                self.log_capy_faint(guild, event.user_id, now)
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
        return faint_allowed(last, now)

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

    def capy_last_gift(self, guild: int, user: int) -> str | None:
        row = self.db.execute(
            "SELECT text FROM capy_log"
            " WHERE guild_id = ? AND user_id = ? AND kind = 'gift'"
            " ORDER BY id DESC LIMIT 1",
            (guild, user),
        ).fetchone()
        return None if row is None else str(row[0])

    def capy_extreme_gift(self, guild: int, *, best: bool) -> CapyEvent | None:
        best_query = (
            "SELECT user_id, kind, text, hp FROM capy_log"
            " WHERE guild_id = ? AND kind = 'gift' ORDER BY hp DESC, id LIMIT 1"
        )
        worst_query = (
            "SELECT user_id, kind, text, hp FROM capy_log"
            " WHERE guild_id = ? AND kind = 'gift' ORDER BY hp ASC, id LIMIT 1"
        )
        row = self.db.execute(
            best_query if best else worst_query,
            (guild,),
        ).fetchone()
        if row is None:
            return None
        return CapyEvent(int(row[0]), str(row[1]), str(row[2]), int(row[3]))
