import argparse
import hashlib
import json
import os
import sqlite3
import stat
import sys
import tempfile
import time
from pathlib import Path

RETIRED_COUNT_SQL = {
    "wallets": 'SELECT COUNT(*) FROM "wallets"',
    "market_stocks": 'SELECT COUNT(*) FROM "market_stocks"',
    "market_history": 'SELECT COUNT(*) FROM "market_history"',
    "market_ticks": 'SELECT COUNT(*) FROM "market_ticks"',
    "market_events": 'SELECT COUNT(*) FROM "market_events"',
    "market_shares": 'SELECT COUNT(*) FROM "market_shares"',
    "market_buys": 'SELECT COUNT(*) FROM "market_buys"',
    "market_shorts": 'SELECT COUNT(*) FROM "market_shorts"',
    "market_channels": 'SELECT COUNT(*) FROM "market_channels"',
    "ipos": 'SELECT COUNT(*) FROM "ipos"',
    "ipo_bids": 'SELECT COUNT(*) FROM "ipo_bids"',
    "bets": 'SELECT COUNT(*) FROM "bets"',
    "predict_markets": 'SELECT COUNT(*) FROM "predict_markets"',
    "predict_positions": 'SELECT COUNT(*) FROM "predict_positions"',
    "predict_evidence": 'SELECT COUNT(*) FROM "predict_evidence"',
    "records": 'SELECT COUNT(*) FROM "records"',
    "rivalries": 'SELECT COUNT(*) FROM "rivalries"',
}
RETIRED = tuple(RETIRED_COUNT_SQL)
RETENTION = 7 * 24 * 60 * 60
METADATA = "economy_retirement"
BACKUP = "verified.sqlite3"
DIGEST_LENGTH = 64


def tables(db: sqlite3.Connection) -> set[str]:
    names = {
        str(r[0])
        for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    assert all(names), "table names are non-empty"
    assert len(names) >= 0, "names form a set"
    return names


def require_retired(db: sqlite3.Connection) -> None:
    assert len(RETIRED) == len(set(RETIRED)), "retired tables are unique"
    assert METADATA not in RETIRED, "metadata table is never retired"
    if tables(db).intersection(RETIRED):
        msg = "Stop the bot and run the approved offline retirement migration first."
        raise RuntimeError(msg)


def backup_dir(path: Path) -> Path:
    folder = path.parent / f".{path.name}-economy-retirement"
    assert folder.parent == path.parent, "backup sits beside the database"
    assert folder.name.startswith("."), "backup folder is hidden"
    return folder


def digest(path: Path) -> str:
    text = hashlib.sha256(path.read_bytes()).hexdigest()
    assert len(text) == DIGEST_LENGTH, "sha256 hex has 64 characters"
    assert text == text.lower(), "hex digest is lower case"
    return text


def logical_digest(db: sqlite3.Connection) -> str:
    text = hashlib.sha256("\n".join(db.iterdump()).encode()).hexdigest()
    assert len(text) == DIGEST_LENGTH, "sha256 hex has 64 characters"
    assert text == text.lower(), "hex digest is lower case"
    return text


def inspect(db: sqlite3.Connection) -> dict[str, int | float]:
    found = tables(db).intersection(RETIRED)
    result: dict[str, int | float] = {}
    for table in sorted(found):
        result[table] = int(db.execute(RETIRED_COUNT_SQL[table]).fetchone()[0])
    if "wallets" in found:
        result["cash"] = float(
            db.execute("SELECT COALESCE(SUM(cash), 0) FROM wallets").fetchone()[0]
        )
    assert set(result) - {"cash"} <= set(RETIRED), "counts are for retired tables"
    assert len(result) >= len(found), "every found table is counted"
    return result


def create_backup(path: Path) -> Path:
    folder = backup_dir(path)
    folder.mkdir(mode=0o700)
    backup = folder / BACKUP
    fd = os.open(backup, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    with (
        sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as source,
        sqlite3.connect(backup) as copy,
    ):
        source.backup(copy)
    return backup


def verify_backup(db: sqlite3.Connection, backup: Path) -> None:
    with sqlite3.connect(backup) as copy:
        if copy.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            msg = "Backup integrity check failed; active tables were not deleted."
            raise RuntimeError(msg)
        with (
            tempfile.TemporaryDirectory(dir=backup.parent) as scratch,
            sqlite3.connect(Path(scratch) / "restored.sqlite3") as restored,
        ):
            copy.backup(restored)
            if restored.execute("PRAGMA integrity_check").fetchone() != (
                "ok",
            ) or logical_digest(restored) != logical_digest(db):
                msg = "Restore differs; active tables were not deleted."
                raise RuntimeError(msg)


def sync_backup(backup: Path) -> None:
    with backup.open("rb") as stream:
        os.fsync(stream.fileno())
    for directory in (backup.parent, backup.parent.parent):
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def migrate(path: Path) -> dict[str, int | float]:
    assert BACKUP.endswith(".sqlite3"), "backup is a database file"
    assert RETENTION > 0, "retention is positive"
    with sqlite3.connect(f"{path.resolve().as_uri()}?mode=rw", uri=True) as db:
        if METADATA in tables(db):
            require_retired(db)
            return {}
        db.execute("PRAGMA secure_delete=ON").close()
        db.execute("BEGIN IMMEDIATE").close()
        counts = inspect(db)
        if not tables(db).intersection(RETIRED):
            return counts
        backup = create_backup(path)
        verify_backup(db, backup)
        sync_backup(backup)
        db.execute(
            "CREATE TABLE economy_retirement (id INTEGER PRIMARY KEY CHECK(id=1),"
            " backup_sha256 TEXT NOT NULL, deployed_at INTEGER,"
            " expired INTEGER NOT NULL DEFAULT 0)"
        ).close()
        db.execute(
            "INSERT INTO economy_retirement (id, backup_sha256) VALUES (1, ?)",
            (digest(backup),),
        ).close()
        for table in RETIRED:
            db.execute(f'DROP TABLE IF EXISTS "{table}"').close()
        db.commit()
        return counts


def mark_deployed(db: sqlite3.Connection, now: int) -> None:
    assert RETENTION > 0, "retention is positive"
    assert METADATA not in RETIRED, "metadata table is never retired"
    require_retired(db)
    if METADATA in tables(db):
        with db:
            db.execute(
                "UPDATE economy_retirement SET deployed_at = ?"
                " WHERE id=1 AND deployed_at IS NULL",
                (now,),
            ).close()


def cleanup(db: sqlite3.Connection, path: Path, now: int) -> bool:
    assert RETENTION > 0, "retention is positive"
    assert BACKUP, "backup name is set"
    if METADATA not in tables(db):
        return False
    row = db.execute(
        "SELECT backup_sha256, deployed_at, expired FROM economy_retirement WHERE id=1"
    ).fetchone()
    if row is None or row[1] is None or row[2] or now < int(row[1]) + RETENTION:
        return False
    folder = backup_dir(path)
    backup = folder / BACKUP
    if folder.is_symlink() or backup.is_symlink():
        msg = "Refusing migration-backup cleanup through a symbolic link."
        raise RuntimeError(msg)
    if backup.exists():
        if not stat.S_ISREG(backup.stat().st_mode) or digest(backup) != row[0]:
            msg = "Migration backup changed; refusing to delete an unknown file."
            raise RuntimeError(msg)
        backup.unlink()
    with db:
        db.execute("UPDATE economy_retirement SET expired=1 WHERE id=1").close()
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Offline retirement; stop all bot writers before migrate."
    )
    _ = parser.add_argument(
        "action", choices=("inspect", "migrate", "deployed", "cleanup")
    )
    _ = parser.add_argument("--db", type=Path, required=True)
    args = parser.parse_args()
    assert args.action in ("inspect", "migrate", "deployed", "cleanup"), "known action"
    path = Path(args.db).expanduser().resolve()
    if args.action == "migrate":
        _ = sys.stdout.write(json.dumps(migrate(path), sort_keys=True) + "\n")
        return
    with sqlite3.connect(
        f"{path.as_uri()}?mode={'ro' if args.action == 'inspect' else 'rw'}", uri=True
    ) as db:
        now = int(time.time())
        assert now >= 0, "clock is not before the epoch"
        if args.action == "inspect":
            _ = sys.stdout.write(json.dumps(inspect(db), sort_keys=True) + "\n")
        elif args.action == "deployed":
            mark_deployed(db, now)
        else:
            _ = sys.stdout.write(json.dumps({"expired": cleanup(db, path, now)}) + "\n")


if __name__ == "__main__":
    main()
