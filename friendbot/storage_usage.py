import time
from dataclasses import dataclass

from friendbot.storage_database import Database

VALID_SURFACES = frozenset({"prefix", "slash", "button", "tombstone"})


@dataclass(frozen=True, slots=True)
class CommandUsageRow:
    command_name: str
    surface: str
    ok_count: int
    error_count: int
    last_used_at: int

    @property
    def total(self) -> int:
        return self.ok_count + self.error_count


class UsageStorage(Database):
    def record_command_usage(
        self,
        command_name: str,
        surface: str,
        *,
        ok: bool = True,
        now: int | None = None,
    ) -> None:
        name = command_name.strip().casefold()[:64]
        surf = surface.strip().casefold()
        if not name or surf not in VALID_SURFACES:
            return
        ts = int(time.time()) if now is None else int(now)
        ok_inc = 1 if ok else 0
        err_inc = 0 if ok else 1
        with self.db:
            self.db.execute(
                "INSERT INTO command_usage "
                "(command_name, surface, ok_count, error_count, last_used_at) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(command_name, surface) DO UPDATE SET "
                "ok_count = ok_count + excluded.ok_count, "
                "error_count = error_count + excluded.error_count, "
                "last_used_at = MAX(last_used_at, excluded.last_used_at)",
                (name, surf, ok_inc, err_inc, ts),
            ).close()

    def command_usage_rows(self) -> list[CommandUsageRow]:
        rows = self.db.execute(
            "SELECT command_name, surface, ok_count, error_count, last_used_at "
            "FROM command_usage "
            "ORDER BY (ok_count + error_count) DESC, last_used_at DESC, "
            "command_name ASC"
        ).fetchall()
        return [
            CommandUsageRow(
                command_name=str(r[0]),
                surface=str(r[1]),
                ok_count=int(r[2]),
                error_count=int(r[3]),
                last_used_at=int(r[4]),
            )
            for r in rows
        ]
