from friendbot.caprules import (
    NO_COMBO,
    Combo,
)
from friendbot.storage_database import Database
from friendbot.storage_models import Dream


class ActivityStorage(Database):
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
            ).close()

    def capy_set_wish(self, guild: int, wish: str) -> None:
        with self.db:
            self.db.execute(
                "UPDATE capy SET wish = ? WHERE guild_id = ?", (wish, guild)
            ).close()

    def add_news(self, guild: int, at: int, text: str) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO capy_news (guild_id, at, text) VALUES (?, ?, ?)",
                (guild, at, text),
            ).close()

    def capy_news(self, guild: int, since: int, until: int) -> list[str]:
        rows = self.db.execute(
            "SELECT text FROM capy_news WHERE guild_id = ? AND at >= ? AND at <= ?"
            " ORDER BY at, id",
            (guild, since, until),
        ).fetchall()
        return [str(r[0]) for r in rows]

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
            ).close()
