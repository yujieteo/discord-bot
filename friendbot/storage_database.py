import sqlite3
import time
from pathlib import Path

from friendbot.caprules import DAY
from friendbot.retirement import cleanup, require_retired
from friendbot.storage_schema import NEW_COLUMNS, SCHEMA

ASK_TURN_DAYS = 30
NEWS_DAYS = 7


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
            self.prune(int(time.time()))
        assert not self.db.in_transaction, "init leaves no open transaction"

    def prune(self, now: int) -> None:
        assert ASK_TURN_DAYS >= NEWS_DAYS, "chat turns outlive the daily news"
        self.db.execute(
            "DELETE FROM ask_turns WHERE at < ?", (now - ASK_TURN_DAYS * DAY,)
        ).close()
        self.db.execute(
            "DELETE FROM capy_news WHERE at < ?", (now - NEWS_DAYS * DAY,)
        ).close()
        assert now >= 0, "clock is not before the epoch"

    def cleanup_retirement(self) -> None:
        assert self.path is None or self.path.is_absolute(), "path is resolved"
        assert self.db.total_changes >= 0, "change count is not negative"
        if self.path is not None:
            _ = cleanup(self.db, self.path, int(time.time()))
