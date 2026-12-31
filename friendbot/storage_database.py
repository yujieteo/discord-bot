import sqlite3
import time
from pathlib import Path
from typing import Self

from friendbot.caprules import DAY
from friendbot.retirement import cleanup, require_retired
from friendbot.storage_schema import NEW_COLUMNS, SCHEMA

ASK_TURN_DAYS = 30
NEWS_DAYS = 7


class Database:
    def __init__(self, path: Path | str) -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = None if path == ":memory:" else Path(path).resolve()
        self.db = sqlite3.connect(path)
        self._closed = False
        try:
            self.db.execute("PRAGMA foreign_keys=ON").close()
            if path != ":memory:":
                self.db.execute("PRAGMA journal_mode=WAL").close()
                self.db.execute("PRAGMA synchronous=NORMAL").close()
                self.db.execute("PRAGMA busy_timeout=15000").close()
                self.db.execute("PRAGMA cache_size=-32768").close()
                self.db.execute("PRAGMA mmap_size=268435456").close()
                self.db.execute("PRAGMA temp_store=MEMORY").close()
            require_retired(self.db)
            self.cleanup_retirement()
            self.db.executescript(SCHEMA).close()
            with self.db:
                for table, columns in NEW_COLUMNS.items():
                    info = self.db.execute(f"PRAGMA table_info({table})")
                    try:
                        have = {str(r[1]) for r in info}
                    finally:
                        info.close()
                    for name, column in columns.items():
                        if name not in have:
                            self.db.execute(
                                f"ALTER TABLE {table} ADD COLUMN {column}"
                            ).close()
                self.prune(int(time.time()))
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def prune(self, now: int) -> None:
        self.db.execute(
            "DELETE FROM ask_turns WHERE at < ?", (now - ASK_TURN_DAYS * DAY,)
        ).close()
        self.db.execute(
            "DELETE FROM capy_news WHERE at < ?", (now - NEWS_DAYS * DAY,)
        ).close()

    def cleanup_retirement(self) -> None:
        if self.path is not None:
            cleanup(self.db, self.path, int(time.time()))

    def maintenance(self, now: int | None = None) -> None:
        ts = int(time.time()) if now is None else now
        self.cleanup_retirement()
        with self.db:
            self.prune(ts)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.db.close()
