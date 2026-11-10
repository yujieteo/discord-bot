from friendbot.caprules import MUSEUM_SIZE
from friendbot.continuity import (
    CALLBACK_HISTORY,
    MEMORY_LIMIT,
    MEMORY_MAX_AGE,
    MEMORY_TEXT_LIMIT,
    Callback,
    MemoryFact,
)
from friendbot.storage_database import Database
from friendbot.storage_models import AuraTitle


def memory_gift_parameters(guild: int, user: int, now: int) -> tuple[int, ...]:
    return (
        MEMORY_TEXT_LIMIT,
        guild,
        MUSEUM_SIZE,
        guild,
        user,
        max(0, now - MEMORY_MAX_AGE),
        now,
        MEMORY_LIMIT,
    )


class MemoryStorage(Database):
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

    def memory_gifts(self, guild: int, user: int, now: int) -> list[MemoryFact]:
        rows = self.db.execute(
            "SELECT g.id, substr(g.text, 1, ?), g.at, g.score,"
            " (g.id IN (SELECT id FROM capy_log WHERE guild_id = ?"
            " AND kind = 'gift' AND score IS NOT NULL AND at IS NOT NULL"
            " ORDER BY score DESC, hp DESC, id LIMIT ?)"
            " OR EXISTS (SELECT 1 FROM capy_scenes s WHERE s.guild_id = g.guild_id"
            " AND (s.first_gift = g.id OR s.second_gift = g.id))"
            " OR EXISTS (SELECT 1 FROM capy_remixes r WHERE r.guild_id = g.guild_id"
            " AND r.gift_id = g.id))"
            " FROM capy_log g WHERE g.guild_id = ? AND g.user_id = ?"
            " AND g.kind = 'gift' AND g.at BETWEEN ? AND ?"
            " ORDER BY g.id DESC LIMIT ?",
            memory_gift_parameters(guild, user, now),
        ).fetchall()
        facts = [
            MemoryFact(
                f"gift:{int(row[0])}",
                "museum" if row[4] else "gift",
                str(row[1]),
                int(row[2]),
                None if row[3] is None else int(row[3]),
            )
            for row in rows
        ]
        assert len(facts) <= MEMORY_LIMIT, "gift recall is bounded"
        assert all(len(fact.text) <= MEMORY_TEXT_LIMIT for fact in facts)
        return facts

    def memory_candidates(self, guild: int, user: int, now: int) -> list[MemoryFact]:
        rows = self.db.execute(
            "SELECT id, substr(title, 1, ?), score, at FROM aura_titles"
            " WHERE guild_id = ? AND user_id = ? AND at BETWEEN ? AND ?"
            " ORDER BY id DESC LIMIT ?",
            (
                MEMORY_TEXT_LIMIT,
                guild,
                user,
                max(0, now - MEMORY_MAX_AGE),
                now,
                MEMORY_LIMIT,
            ),
        ).fetchall()
        aura = [
            MemoryFact(
                f"aura:{int(row[0])}", "aura", str(row[1]), int(row[3]), int(row[2])
            )
            for row in rows
        ]
        facts = self.memory_gifts(guild, user, now) + aura
        assert len(facts) <= MEMORY_LIMIT * 2, "each evidence source is bounded"
        assert all(0 <= now - fact.at <= MEMORY_MAX_AGE for fact in facts)
        return facts

    def recent_callbacks(self, guild: int, user: int) -> list[Callback]:
        rows = self.db.execute(
            "SELECT source_key, at FROM capy_callbacks"
            " WHERE guild_id = ? AND user_id = ? ORDER BY at DESC, rowid DESC LIMIT ?",
            (guild, user, CALLBACK_HISTORY),
        ).fetchall()
        callbacks = [Callback(str(row[0]), int(row[1])) for row in rows]
        assert len(callbacks) <= CALLBACK_HISTORY, "callback history is bounded"
        assert len({item.key for item in callbacks}) == len(callbacks)
        return callbacks

    def record_callback(self, guild: int, user: int, key: str, now: int) -> None:
        kind, separator, identifier = key.partition(":")
        assert separator
        assert kind in {"gift", "aura"}
        assert identifier.isdecimal()
        assert now >= 0, "callback clock is not before the epoch"
        with self.db:
            self.db.execute(
                "INSERT INTO capy_callbacks (guild_id, user_id, source_key, at)"
                " VALUES (?, ?, ?, ?) ON CONFLICT (guild_id, user_id, source_key)"
                " DO UPDATE SET at = MAX(at, excluded.at)",
                (guild, user, key, now),
            ).close()
            self.db.execute(
                "DELETE FROM capy_callbacks WHERE guild_id = ? AND user_id = ?"
                " AND rowid NOT IN (SELECT rowid FROM capy_callbacks"
                " WHERE guild_id = ? AND user_id = ?"
                " ORDER BY at DESC, rowid DESC LIMIT ?)",
                (guild, user, guild, user, CALLBACK_HISTORY),
            ).close()
        assert not self.db.in_transaction, "callbacks are durable after delivery"
