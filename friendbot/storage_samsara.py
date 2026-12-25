"""Atomic SQLite persistence for Capyslop's ``?samsara`` guild worlds and HCS scores."""

from __future__ import annotations

import time
from dataclasses import dataclass

from friendbot.storage_database import Database


@dataclass(frozen=True, slots=True)
class SamsaraGuildRecord:
    guild_id: int
    epoch: int
    state_blob: bytes
    announce_channel_id: int | None
    last_activity_at: int
    updated_at: int


@dataclass(frozen=True, slots=True)
class SamsaraScoreRow:
    guild_id: int
    user_id: int
    display_name: str
    best_hcs: int
    best_mission_size: int
    best_at: int
    total_hcs: int
    total_missions: int
    messiah_sightings: int
    last_mission_at: int


class SamsaraStorage(Database):
    def load_samsara_guild(self, guild_id: int) -> SamsaraGuildRecord | None:
        row = self.db.execute(
            "SELECT guild_id, epoch, state_blob, announce_channel_id,"
            "       last_activity_at, updated_at"
            " FROM samsara_guilds WHERE guild_id = ?",
            (guild_id,),
        ).fetchone()
        if row is None:
            return None
        return SamsaraGuildRecord(
            guild_id=int(row[0]),
            epoch=int(row[1]),
            state_blob=bytes(row[2]),
            announce_channel_id=int(row[3]) if row[3] is not None else None,
            last_activity_at=int(row[4]),
            updated_at=int(row[5]),
        )

    def list_active_samsara_guilds(self, since_ts: int) -> list[SamsaraGuildRecord]:
        rows = self.db.execute(
            "SELECT guild_id, epoch, state_blob, announce_channel_id,"
            "       last_activity_at, updated_at"
            " FROM samsara_guilds"
            " WHERE announce_channel_id IS NOT NULL AND last_activity_at >= ?",
            (since_ts,),
        ).fetchall()
        return [
            SamsaraGuildRecord(
                guild_id=int(r[0]),
                epoch=int(r[1]),
                state_blob=bytes(r[2]),
                announce_channel_id=int(r[3]) if r[3] is not None else None,
                last_activity_at=int(r[4]),
                updated_at=int(r[5]),
            )
            for r in rows
        ]

    def save_samsara_guild(
        self,
        guild_id: int,
        epoch: int,
        state_blob: bytes,
        *,
        announce_channel_id: int | None = None,
        last_activity_at: int | None = None,
        now: int | None = None,
    ) -> None:
        ts = int(time.time()) if now is None else now
        with self.db:
            if announce_channel_id is None and last_activity_at is None:
                self.db.execute(
                    "INSERT INTO samsara_guilds"
                    " (guild_id, epoch, state_blob, announce_channel_id,"
                    "  last_activity_at, updated_at)"
                    " VALUES (?, ?, ?, NULL, 0, ?)"
                    " ON CONFLICT (guild_id) DO UPDATE"
                    " SET epoch = excluded.epoch,"
                    "     state_blob = excluded.state_blob,"
                    "     updated_at = excluded.updated_at",
                    (guild_id, epoch, state_blob, ts),
                ).close()
            else:
                self.db.execute(
                    "INSERT INTO samsara_guilds"
                    " (guild_id, epoch, state_blob, announce_channel_id,"
                    "  last_activity_at, updated_at)"
                    " VALUES (?, ?, ?, ?, ?, ?)"
                    " ON CONFLICT (guild_id) DO UPDATE"
                    " SET epoch = excluded.epoch,"
                    "     state_blob = excluded.state_blob,"
                    "     announce_channel_id = COALESCE("
                    "         excluded.announce_channel_id,"
                    "         samsara_guilds.announce_channel_id"
                    "     ),"
                    "     last_activity_at = MAX("
                    "         samsara_guilds.last_activity_at,"
                    "         excluded.last_activity_at"
                    "     ),"
                    "     updated_at = excluded.updated_at",
                    (
                        guild_id,
                        epoch,
                        state_blob,
                        announce_channel_id,
                        last_activity_at or 0,
                        ts,
                    ),
                ).close()

    def record_samsara_mission(
        self,
        *,
        guild_id: int,
        epoch: int,
        state_blob: bytes,
        announce_channel_id: int | None,
        user_id: int,
        display_name: str,
        hcs: int,
        mission_size: int,
        messiah_present: bool,
        now: int,
    ) -> tuple[bool, int]:
        """Atomically persist world snapshot and record a player's HCS score.

        Returns ``(is_new_personal_best, previous_best_hcs)``.
        """
        with self.db:
            self.db.execute(
                "INSERT INTO samsara_guilds"
                " (guild_id, epoch, state_blob, announce_channel_id,"
                "  last_activity_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?)"
                " ON CONFLICT (guild_id) DO UPDATE"
                " SET epoch = excluded.epoch,"
                "     state_blob = excluded.state_blob,"
                "     announce_channel_id = COALESCE("
                "         excluded.announce_channel_id,"
                "         samsara_guilds.announce_channel_id"
                "     ),"
                "     last_activity_at = MAX("
                "         samsara_guilds.last_activity_at,"
                "         excluded.last_activity_at"
                "     ),"
                "     updated_at = excluded.updated_at",
                (guild_id, epoch, state_blob, announce_channel_id, now, now),
            ).close()
            prev_row = self.db.execute(
                "SELECT best_hcs FROM samsara_scores"
                " WHERE guild_id = ? AND user_id = ?",
                (guild_id, user_id),
            ).fetchone()
            prev_best = int(prev_row[0]) if prev_row is not None else 0
            is_new_best = hcs > prev_best
            sight = 1 if messiah_present else 0
            self.db.execute(
                "INSERT INTO samsara_scores"
                " (guild_id, user_id, display_name, best_hcs, best_mission_size,"
                "  best_at, total_hcs, total_missions, messiah_sightings,"
                "  last_mission_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)"
                " ON CONFLICT (guild_id, user_id) DO UPDATE"
                " SET display_name = excluded.display_name,"
                "     best_hcs = CASE"
                "         WHEN excluded.best_hcs > samsara_scores.best_hcs"
                "         THEN excluded.best_hcs ELSE samsara_scores.best_hcs END,"
                "     best_mission_size = CASE"
                "         WHEN excluded.best_hcs > samsara_scores.best_hcs"
                "         THEN excluded.best_mission_size"
                "         ELSE samsara_scores.best_mission_size END,"
                "     best_at = CASE"
                "         WHEN excluded.best_hcs > samsara_scores.best_hcs"
                "         THEN excluded.best_at ELSE samsara_scores.best_at END,"
                "     total_hcs = samsara_scores.total_hcs + excluded.total_hcs,"
                "     total_missions = samsara_scores.total_missions + 1,"
                "     messiah_sightings = samsara_scores.messiah_sightings + ?,"
                "     last_mission_at = excluded.last_mission_at",
                (
                    guild_id,
                    user_id,
                    display_name,
                    hcs,
                    mission_size,
                    now,
                    hcs,
                    sight,
                    now,
                    sight,
                ),
            ).close()
        return is_new_best, prev_best

    def samsara_leaderboard(
        self, guild_id: int, *, limit: int = 15
    ) -> list[SamsaraScoreRow]:
        rows = self.db.execute(
            "SELECT guild_id, user_id, display_name, best_hcs, best_mission_size,"
            "       best_at, total_hcs, total_missions, messiah_sightings,"
            "       last_mission_at"
            " FROM samsara_scores"
            " WHERE guild_id = ?"
            " ORDER BY best_hcs DESC, total_hcs DESC, best_at ASC"
            " LIMIT ?",
            (guild_id, limit),
        ).fetchall()
        return [
            SamsaraScoreRow(
                guild_id=int(r[0]),
                user_id=int(r[1]),
                display_name=str(r[2]),
                best_hcs=int(r[3]),
                best_mission_size=int(r[4]),
                best_at=int(r[5]),
                total_hcs=int(r[6]),
                total_missions=int(r[7]),
                messiah_sightings=int(r[8]),
                last_mission_at=int(r[9]),
            )
            for r in rows
        ]

    def samsara_user_rank(
        self, guild_id: int, user_id: int
    ) -> tuple[int, SamsaraScoreRow] | None:
        rows = self.samsara_leaderboard(guild_id, limit=500)
        for idx, row in enumerate(rows, start=1):
            if row.user_id == user_id:
                return idx, row
        return None
