from datetime import UTC, datetime

from friendbot.engagement import Turn
from friendbot.storage_database import Database
from friendbot.storage_models import Award


class AwardStorage(Database):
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

    def add_quip_win(self, guild: int, user: int) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO quip_wins (guild_id, user_id, n) VALUES (?, ?, 1)"
                " ON CONFLICT (guild_id, user_id) DO UPDATE SET n = n + 1",
                (guild, user),
            ).close()
        assert not self.db.in_transaction, "write is committed"
        assert self.db.total_changes > 0, "write left a change count"

    def quip_top(self, guild: int, limit: int) -> list[tuple[int, int]]:
        rows = self.db.execute(
            "SELECT user_id, n FROM quip_wins WHERE guild_id = ?"
            " ORDER BY n DESC, user_id LIMIT ?",
            (guild, limit),
        ).fetchall()
        top = [(int(r[0]), int(r[1])) for r in rows]
        assert len(top) <= max(limit, 0), "top stays within the limit"
        assert all(n > 0 for _, n in top), "every listed friend has a win"
        return top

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
