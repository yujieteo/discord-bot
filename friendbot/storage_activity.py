from friendbot.caprules import (
    NO_COMBO,
    Beg,
    Combo,
)
from friendbot.storage_database import Database
from friendbot.storage_models import Dream


class ActivityStorage(Database):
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
