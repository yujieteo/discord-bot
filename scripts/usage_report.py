#!/usr/bin/env python3
"""Read-only usage & tombstone telemetry report for Capyslop's SQLite database.

Usage:
  python scripts/usage_report.py [--db ~/.local/share/discord-bot/bot.db]
"""

from __future__ import annotations

import argparse
import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path


def _fmt_ts(ts: int | float | str | None) -> str:
    if ts is None or ts == "":
        return "-"
    if isinstance(ts, str):
        return ts
    if ts <= 0:
        return "-"
    try:
        return datetime.fromtimestamp(float(ts), tz=UTC).strftime("%Y-%m-%d %H:%M UTC")
    except (OverflowError, OSError, ValueError):
        return str(ts)


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect Capyslop command telemetry.")
    parser.add_argument(
        "--db",
        default=os.environ.get("DISCORD_BOT_DB", "~/.local/share/discord-bot/bot.db"),
        help="Path to SQLite bot.db (opened strictly read-only).",
    )
    args = parser.parse_args()
    db_path = Path(args.db).expanduser()
    if not db_path.exists():
        print(f"Database not found: {db_path}")
        return 1

    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = {
            r[0]
            for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name NOT LIKE 'sqlite_%'"
            )
        }
        print(f"=== Capyslop Usage Report ({db_path}) ===")
        if "command_usage" in tables:
            rows = con.execute(
                "SELECT command_name, surface, ok_count, error_count, last_used_at "
                "FROM command_usage "
                "ORDER BY (ok_count + error_count) DESC, last_used_at DESC"
            ).fetchall()
            live = [r for r in rows if r[1] != "tombstone"]
            tombs = [r for r in rows if r[1] == "tombstone"]
            print(f"\n[Command & Interaction Telemetry ({len(live)} rows)]")
            if not live:
                print("  (no invocations recorded yet)")
            for name, surf, ok, err, ts in live:
                total = ok + err
                err_pct = (100.0 * err / total) if total else 0.0
                print(
                    f"  {name:20s} {surf:8s} ok={ok:<6d} err={err:<5d} "
                    f"({err_pct:4.1f}%) last={_fmt_ts(ts)}"
                )
            print(f"\n[Retired Command Tombstone Hits ({len(tombs)} rows)]")
            if not tombs:
                print("  (none — no user has invoked a retired command)")
            for name, _surf, ok, err, ts in tombs:
                print(f"  ?{name:19s} hits={ok + err:<6d} last={_fmt_ts(ts)}")
        else:
            print("\n[Command & Interaction Telemetry]\n  (table not created yet)")

        print("\n[Feature Table Row Counts]")
        for table in sorted(tables - {"command_usage"}):
            cnt = con.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
            if cnt == 0:
                continue
            print(f"  {table:28s} rows={cnt}")
    finally:
        con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
