import sqlite3
import time
from pathlib import Path

from friendbot.caprules import (
    level as level_of_xp,
)
from friendbot.caprules import (
    max_hp,
)
from friendbot.retirement import cleanup, require_retired
from friendbot.storage_schema import NEW_COLUMNS, RESILIENT, SCHEMA


class Database:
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
