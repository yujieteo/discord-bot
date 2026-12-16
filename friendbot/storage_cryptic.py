import time

from friendbot.storage_database import Database


class CrypticStorage(Database):
    def load_cryptic_state(self, user_id: int) -> str | None:
        row = self.db.execute(
            "SELECT state_json FROM cryptic_progress WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        if row is None:
            return None
        return str(row[0])

    def save_cryptic_state(self, user_id: int, state_json: str) -> None:
        now = int(time.time())
        with self.db:
            self.db.execute(
                "INSERT INTO cryptic_progress (user_id, state_json, updated_at)"
                " VALUES (?, ?, ?)"
                " ON CONFLICT (user_id) DO UPDATE"
                " SET state_json = excluded.state_json,"
                "     updated_at = excluded.updated_at",
                (user_id, state_json, now),
            ).close()
