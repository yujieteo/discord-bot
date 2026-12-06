from dataclasses import dataclass

from friendbot.storage_database import Database


@dataclass(frozen=True)
class VoiceIntro:
    text: str
    use_super: bool = False
    filter_name: str = ""


class VoiceStorage(Database):
    def vc_intro(self, guild_id: int, user_id: int) -> VoiceIntro | None:
        row = self.db.execute(
            "SELECT text, use_super, filter_name FROM vc_intros "
            "WHERE guild_id = ? AND user_id = ?",
            (guild_id, user_id),
        ).fetchone()
        if row is None:
            return None
        return VoiceIntro(str(row[0]), bool(row[1]), str(row[2] or ""))

    def set_vc_intro(
        self,
        guild_id: int,
        user_id: int,
        text: str,
        *,
        use_super: bool = False,
        filter_name: str = "",
    ) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO vc_intros "
                "(guild_id, user_id, text, use_super, filter_name) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(guild_id, user_id) DO UPDATE SET "
                "text = excluded.text, use_super = excluded.use_super, "
                "filter_name = excluded.filter_name",
                (guild_id, user_id, text, int(use_super), filter_name),
            ).close()

    def clear_vc_intro(self, guild_id: int, user_id: int) -> bool:
        with self.db:
            cur = self.db.execute(
                "DELETE FROM vc_intros WHERE guild_id = ? AND user_id = ?",
                (guild_id, user_id),
            )
            deleted = cur.rowcount > 0
            cur.close()
        return deleted
