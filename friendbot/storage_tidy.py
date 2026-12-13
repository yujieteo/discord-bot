"""SQLite WAL storage for per-channel tidy policies & crash-safe GC tombstones."""

from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import dataclass

from friendbot.storage_database import Database

GC_KIND_BOT = 0
GC_KIND_USER_TRIGGER = 1
GC_KIND_ERROR_NOTICE = 2


@dataclass(frozen=True, slots=True)
class ChannelTidyPolicy:
    channel_id: int
    guild_id: int
    enabled: bool = True
    delete_bot_after_s: int = 180
    delete_user_after_s: int = 15
    error_delete_after_s: int = 12
    max_live_messages: int = 8
    coalesce_window_s: float = 2.5
    user_emission_ms: int = 2500
    user_burst_units: int = 6
    channel_emission_ms: int = 750
    channel_burst_units: int = 18
    dedup_window_s: float = 6.0
    updated_at: int = 0


@dataclass(frozen=True, slots=True)
class PersistedGcEntry:
    message_id: int
    channel_id: int
    guild_id: int
    kind: int
    expire_at: int
    leased: bool
    created_at: int


class TidyStorage(Database):
    def get_channel_tidy_policy(self, channel_id: int) -> ChannelTidyPolicy | None:
        row = self.db.execute(
            "SELECT channel_id, guild_id, enabled, delete_bot_after_s, "
            "delete_user_after_s, error_delete_after_s, max_live_messages, "
            "coalesce_window_s, user_emission_ms, user_burst_units, "
            "channel_emission_ms, channel_burst_units, dedup_window_s, updated_at "
            "FROM channel_tidy_policy WHERE channel_id = ?",
            (channel_id,),
        ).fetchone()
        if row is None:
            return None
        return ChannelTidyPolicy(
            channel_id=int(row[0]),
            guild_id=int(row[1]),
            enabled=bool(row[2]),
            delete_bot_after_s=int(row[3]),
            delete_user_after_s=int(row[4]),
            error_delete_after_s=int(row[5]),
            max_live_messages=int(row[6]),
            coalesce_window_s=float(row[7]),
            user_emission_ms=int(row[8]),
            user_burst_units=int(row[9]),
            channel_emission_ms=int(row[10]),
            channel_burst_units=int(row[11]),
            dedup_window_s=float(row[12]),
            updated_at=int(row[13]),
        )

    def list_channel_tidy_policies(self) -> list[ChannelTidyPolicy]:
        rows = self.db.execute(
            "SELECT channel_id, guild_id, enabled, delete_bot_after_s, "
            "delete_user_after_s, error_delete_after_s, max_live_messages, "
            "coalesce_window_s, user_emission_ms, user_burst_units, "
            "channel_emission_ms, channel_burst_units, dedup_window_s, updated_at "
            "FROM channel_tidy_policy"
        ).fetchall()
        return [
            ChannelTidyPolicy(
                channel_id=int(r[0]),
                guild_id=int(r[1]),
                enabled=bool(r[2]),
                delete_bot_after_s=int(r[3]),
                delete_user_after_s=int(r[4]),
                error_delete_after_s=int(r[5]),
                max_live_messages=int(r[6]),
                coalesce_window_s=float(r[7]),
                user_emission_ms=int(r[8]),
                user_burst_units=int(r[9]),
                channel_emission_ms=int(r[10]),
                channel_burst_units=int(r[11]),
                dedup_window_s=float(r[12]),
                updated_at=int(r[13]),
            )
            for r in rows
        ]

    def upsert_channel_tidy_policy(self, policy: ChannelTidyPolicy) -> None:
        now = int(time.time())
        with self.db:
            self.db.execute(
                """
                INSERT INTO channel_tidy_policy (
                    channel_id, guild_id, enabled, delete_bot_after_s,
                    delete_user_after_s, error_delete_after_s, max_live_messages,
                    coalesce_window_s, user_emission_ms, user_burst_units,
                    channel_emission_ms, channel_burst_units, dedup_window_s,
                    updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(channel_id) DO UPDATE SET
                    guild_id = excluded.guild_id,
                    enabled = excluded.enabled,
                    delete_bot_after_s = excluded.delete_bot_after_s,
                    delete_user_after_s = excluded.delete_user_after_s,
                    error_delete_after_s = excluded.error_delete_after_s,
                    max_live_messages = excluded.max_live_messages,
                    coalesce_window_s = excluded.coalesce_window_s,
                    user_emission_ms = excluded.user_emission_ms,
                    user_burst_units = excluded.user_burst_units,
                    channel_emission_ms = excluded.channel_emission_ms,
                    channel_burst_units = excluded.channel_burst_units,
                    dedup_window_s = excluded.dedup_window_s,
                    updated_at = excluded.updated_at
                """,
                (
                    policy.channel_id,
                    policy.guild_id,
                    1 if policy.enabled else 0,
                    policy.delete_bot_after_s,
                    policy.delete_user_after_s,
                    policy.error_delete_after_s,
                    policy.max_live_messages,
                    policy.coalesce_window_s,
                    policy.user_emission_ms,
                    policy.user_burst_units,
                    policy.channel_emission_ms,
                    policy.channel_burst_units,
                    policy.dedup_window_s,
                    now,
                ),
            ).close()

    def gc_batch_commit(
        self,
        upserts: Iterable[tuple[int, int, int, int, int, int, int]],
        deletes: Iterable[int],
    ) -> None:
        """Write-back batched WAL commit for new/updated and retired tombstones.

        Each upsert tuple is:
            (message_id, channel_id, guild_id, kind, expire_at, leased_int, created_at)
        """
        up_list = list(upserts)
        del_list = [(mid,) for mid in deletes]
        if not up_list and not del_list:
            return
        with self.db:
            if up_list:
                self.db.executemany(
                    """
                    INSERT INTO channel_gc_queue (
                        message_id, channel_id, guild_id, kind,
                        expire_at, leased, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(message_id) DO UPDATE SET
                        expire_at = excluded.expire_at,
                        leased = excluded.leased,
                        kind = excluded.kind
                    """,
                    up_list,
                ).close()
            if del_list:
                self.db.executemany(
                    "DELETE FROM channel_gc_queue WHERE message_id = ?",
                    del_list,
                ).close()

    def gc_load_pending(self, limit: int = 10000) -> list[PersistedGcEntry]:
        rows = self.db.execute(
            "SELECT message_id, channel_id, guild_id, kind, expire_at, leased, "
            "created_at FROM channel_gc_queue ORDER BY expire_at ASC LIMIT ?",
            (limit,),
        ).fetchall()
        return [
            PersistedGcEntry(
                message_id=int(r[0]),
                channel_id=int(r[1]),
                guild_id=int(r[2]),
                kind=int(r[3]),
                expire_at=int(r[4]),
                leased=bool(r[5]),
                created_at=int(r[6]),
            )
            for r in rows
        ]

    def gc_count_pending(self) -> int:
        row = self.db.execute("SELECT COUNT(*) FROM channel_gc_queue").fetchone()
        return int(row[0]) if row is not None else 0
