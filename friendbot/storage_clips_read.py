"""Read-only SQLite queries for shared guild clips, search, stats, and audit logs."""

from __future__ import annotations

import json
import sqlite3
import unicodedata
from collections.abc import Sequence

from friendbot.storage_clips_models import (
    ClipAttachmentRecord,
    ClipAuditRecord,
    ClipNameError,
    ClipRecord,
    ClipSearchHit,
    GuildClipSettings,
    GuildClipStats,
    MediaBlobRecord,
    as_int,
    fts_quote,
    normalize_clip_name,
    opt_int,
)
from friendbot.storage_database import Database

_CLIP_SEARCH_SELECT = """
    SELECT c.id, c.canonical_name, c.display_name, c.content_text,
           (SELECT COUNT(*) FROM clip_attachments ca WHERE ca.clip_id = c.id),
           EXISTS(
               SELECT 1 FROM clip_attachments ca
               JOIN media_blobs mb ON mb.sha256 = ca.blob_sha256
               WHERE ca.clip_id = c.id AND mb.mime_type LIKE 'video/%'
           ),
           EXISTS(
               SELECT 1 FROM clip_attachments ca
               JOIN media_blobs mb ON mb.sha256 = ca.blob_sha256
               WHERE ca.clip_id = c.id AND mb.mime_type LIKE 'image/%'
           ),
           c.source_is_nsfw, c.use_count, c.created_at
"""


def _row_to_search_hit(
    row: Sequence[object],
    *,
    matched_name: str | None = None,
    is_alias: bool = False,
) -> ClipSearchHit:
    display = str(row[2])
    text = str(row[3] or "").strip().replace("\n", " ")
    preview = text[:80] + ("…" if len(text) > 80 else "") if text else ""
    return ClipSearchHit(
        clip_id=str(row[0]),
        canonical_name=str(row[1]),
        display_name=display,
        matched_name=matched_name or display,
        is_alias=is_alias,
        content_preview=preview,
        attachment_count=as_int(row[4]),
        has_video=bool(row[5]),
        has_image=bool(row[6]),
        source_is_nsfw=bool(row[7]),
        use_count=as_int(row[8]),
        created_at=as_int(row[9]),
    )


class ClipStorageRead(Database):
    """Read-only SQLite mixin for guild clips, blobs, search, and audit logs."""

    def get_clip_settings(self, guild_id: int) -> GuildClipSettings:
        row = self.db.execute(
            """
            SELECT guild_id, storage_quota_bytes, max_clips, max_file_bytes,
                   max_clip_bytes, allow_private_source, allow_nsfw_clips,
                   creator_can_delete, mod_role_ids_json, user_cooldown_secs,
                   channel_burst_limit, mod_log_channel_id, updated_at
            FROM guild_clip_settings
            WHERE guild_id = ?
            """,
            (guild_id,),
        ).fetchone()
        if row is None:
            return GuildClipSettings(guild_id=guild_id)
        try:
            raw_roles = json.loads(str(row[8] or "[]"))
            roles = tuple(int(r) for r in raw_roles if isinstance(r, int))
        except (TypeError, ValueError):
            roles = ()
        return GuildClipSettings(
            guild_id=as_int(row[0]),
            storage_quota_bytes=as_int(row[1]),
            max_clips=as_int(row[2]),
            max_file_bytes=as_int(row[3]),
            max_clip_bytes=as_int(row[4]),
            allow_private_source=bool(row[5]),
            allow_nsfw_clips=bool(row[6]),
            creator_can_delete=bool(row[7]),
            mod_role_ids=roles,
            user_cooldown_secs=as_int(row[9]),
            channel_burst_limit=as_int(row[10]),
            mod_log_channel_id=opt_int(row[11]),
            updated_at=as_int(row[12]),
        )

    def get_blob(self, sha256: str) -> MediaBlobRecord | None:
        row = self.db.execute(
            """
            SELECT sha256, storage_key, mime_type, byte_size, width, height,
                   duration_ms, ref_count, is_banned, ban_reason, created_at, updated_at
            FROM media_blobs
            WHERE sha256 = ?
            """,
            (sha256,),
        ).fetchone()
        if row is None:
            return None
        return MediaBlobRecord(
            sha256=str(row[0]),
            storage_key=str(row[1]),
            mime_type=str(row[2]),
            byte_size=as_int(row[3]),
            width=opt_int(row[4]),
            height=opt_int(row[5]),
            duration_ms=opt_int(row[6]),
            ref_count=as_int(row[7]),
            is_banned=bool(row[8]),
            ban_reason=None if row[9] is None else str(row[9]),
            created_at=as_int(row[10]),
            updated_at=as_int(row[11]),
        )

    def is_blob_banned(self, sha256: str) -> tuple[bool, str | None]:
        row = self.db.execute(
            "SELECT is_banned, ban_reason FROM media_blobs WHERE sha256 = ?",
            (sha256,),
        ).fetchone()
        if row is None:
            return False, None
        return bool(row[0]), None if row[1] is None else str(row[1])

    def get_guild_clip_stats(self, guild_id: int) -> GuildClipStats:
        settings = self.get_clip_settings(guild_id)
        active_row = self.db.execute(
            """
            SELECT COUNT(*), COALESCE(SUM(use_count), 0)
            FROM clips
            WHERE guild_id = ? AND deleted_at IS NULL
            """,
            (guild_id,),
        ).fetchone()
        deleted_row = self.db.execute(
            """
            SELECT COUNT(*)
            FROM clips
            WHERE guild_id = ? AND deleted_at IS NOT NULL
            """,
            (guild_id,),
        ).fetchone()
        logical_row = self.db.execute(
            """
            SELECT COALESCE(SUM(mb.byte_size), 0)
            FROM clip_attachments ca
            JOIN clips c ON c.id = ca.clip_id
            JOIN media_blobs mb ON mb.sha256 = ca.blob_sha256
            WHERE c.guild_id = ? AND c.deleted_at IS NULL
            """,
            (guild_id,),
        ).fetchone()
        unique_row = self.db.execute(
            """
            SELECT COALESCE(SUM(byte_size), 0)
            FROM (
                SELECT DISTINCT mb.sha256, mb.byte_size
                FROM clip_attachments ca
                JOIN clips c ON c.id = ca.clip_id
                JOIN media_blobs mb ON mb.sha256 = ca.blob_sha256
                WHERE c.guild_id = ? AND c.deleted_at IS NULL
            )
            """,
            (guild_id,),
        ).fetchone()
        return GuildClipStats(
            guild_id=guild_id,
            active_clips=as_int(active_row[0]) if active_row else 0,
            soft_deleted_clips=as_int(deleted_row[0]) if deleted_row else 0,
            logical_bytes=as_int(logical_row[0]) if logical_row else 0,
            unique_blob_bytes=as_int(unique_row[0]) if unique_row else 0,
            total_uses=as_int(active_row[1]) if active_row else 0,
            settings=settings,
        )

    def _load_clip_by_row(self, row: sqlite3.Row | Sequence[object]) -> ClipRecord:
        clip_id = str(row[0])
        alias_rows = self.db.execute(
            """
            SELECT display_name
            FROM clip_names
            WHERE clip_id = ? AND is_canonical = 0 AND deleted_at IS NULL
            ORDER BY normalized_name ASC
            """,
            (clip_id,),
        ).fetchall()
        att_rows = self.db.execute(
            """
            SELECT ca.id, ca.clip_id, ca.position, ca.blob_sha256, mb.storage_key,
                   mb.mime_type, mb.byte_size, ca.original_filename, ca.description,
                   ca.is_spoiler, ca.source_kind, mb.width, mb.height, mb.duration_ms
            FROM clip_attachments ca
            JOIN media_blobs mb ON mb.sha256 = ca.blob_sha256
            WHERE ca.clip_id = ?
            ORDER BY ca.position ASC
            """,
            (clip_id,),
        ).fetchall()
        attachments = tuple(
            ClipAttachmentRecord(
                id=str(a[0]),
                clip_id=str(a[1]),
                position=as_int(a[2]),
                blob_sha256=str(a[3]),
                storage_key=str(a[4]),
                mime_type=str(a[5]),
                byte_size=as_int(a[6]),
                original_filename=str(a[7]),
                description=None if a[8] is None else str(a[8]),
                is_spoiler=bool(a[9]),
                source_kind=str(a[10]),
                width=opt_int(a[11]),
                height=opt_int(a[12]),
                duration_ms=opt_int(a[13]),
            )
            for a in att_rows
        )
        return ClipRecord(
            id=clip_id,
            guild_id=as_int(row[1]),
            canonical_name=str(row[2]),
            display_name=str(row[3]),
            content_text=None if row[4] is None else str(row[4]),
            source_guild_id=as_int(row[5]),
            source_channel_id=as_int(row[6]),
            source_message_id=as_int(row[7]),
            source_author_id=as_int(row[8]),
            source_created_at=opt_int(row[9]),
            source_is_nsfw=bool(row[10]),
            source_is_private=bool(row[11]),
            source_was_forwarded=bool(row[12]),
            created_by_user_id=as_int(row[13]),
            created_at=as_int(row[14]),
            updated_by_user_id=as_int(row[15]),
            updated_at=as_int(row[16]),
            use_count=as_int(row[17]),
            last_used_at=opt_int(row[18]),
            deleted_at=opt_int(row[19]),
            deleted_by_user_id=opt_int(row[20]),
            delete_reason=None if row[21] is None else str(row[21]),
            aliases=tuple(str(r[0]) for r in alias_rows),
            attachments=attachments,
        )

    def get_clip_by_id(
        self,
        guild_id: int,
        clip_id: str,
        *,
        include_deleted: bool = False,
    ) -> ClipRecord | None:
        clause = "" if include_deleted else "AND deleted_at IS NULL"
        row = self.db.execute(
            f"""
            SELECT id, guild_id, canonical_name, display_name, content_text,
                   source_guild_id, source_channel_id, source_message_id,
                   source_author_id, source_created_at, source_is_nsfw,
                   source_is_private, source_was_forwarded, created_by_user_id,
                   created_at, updated_by_user_id, updated_at, use_count,
                   last_used_at, deleted_at, deleted_by_user_id, delete_reason
            FROM clips
            WHERE guild_id = ? AND id = ? {clause}
            """,
            (guild_id, clip_id),
        ).fetchone()
        if row is None:
            return None
        return self._load_clip_by_row(row)

    def get_clip(self, guild_id: int, raw_name: str) -> ClipRecord | None:
        try:
            normalized, _ = normalize_clip_name(raw_name, allow_reserved=True)
        except ClipNameError:
            return None
        row = self.db.execute(
            """
            SELECT c.id, c.guild_id, c.canonical_name, c.display_name, c.content_text,
                   c.source_guild_id, c.source_channel_id, c.source_message_id,
                   c.source_author_id, c.source_created_at, c.source_is_nsfw,
                   c.source_is_private, c.source_was_forwarded, c.created_by_user_id,
                   c.created_at, c.updated_by_user_id, c.updated_at, c.use_count,
                   c.last_used_at, c.deleted_at, c.deleted_by_user_id, c.delete_reason
            FROM clip_names cn
            JOIN clips c ON c.id = cn.clip_id
            WHERE cn.guild_id = ? AND cn.normalized_name = ?
              AND cn.deleted_at IS NULL AND c.deleted_at IS NULL
            """,
            (guild_id, normalized),
        ).fetchone()
        if row is None:
            return None
        return self._load_clip_by_row(row)

    def _search_empty_query(
        self,
        guild_id: int,
        *,
        nsfw_filter: str,
        sort: str,
        limit: int,
    ) -> list[ClipSearchHit]:
        order_sql = {
            "popular": "c.use_count DESC, c.last_used_at DESC, c.canonical_name ASC",
            "recent": "c.created_at DESC, c.canonical_name ASC",
            "alpha": "c.canonical_name ASC",
        }.get(sort, "c.use_count DESC, c.canonical_name ASC")
        rows = self.db.execute(
            f"""
            {_CLIP_SEARCH_SELECT}
            FROM clips c
            WHERE c.guild_id = ? AND c.deleted_at IS NULL {nsfw_filter}
            ORDER BY {order_sql}
            LIMIT ?
            """,
            (guild_id, limit),
        ).fetchall()
        return [_row_to_search_hit(r) for r in rows]

    def _search_by_names(
        self,
        guild_id: int,
        needle: str,
        *,
        nsfw_filter: str,
        limit: int,
    ) -> tuple[list[ClipSearchHit], set[str]]:
        like_prefix = f"{needle}%"
        like_sub = f"%{needle}%"
        hits: list[ClipSearchHit] = []
        seen_ids: set[str] = set()
        name_rows = self.db.execute(
            f"""
            {_CLIP_SEARCH_SELECT}, cn.display_name, cn.is_canonical,
                   CASE
                       WHEN cn.normalized_name = ? THEN 0
                       WHEN cn.normalized_name LIKE ? THEN 1
                       ELSE 2
                   END AS match_rank
            FROM clip_names cn
            JOIN clips c ON c.id = cn.clip_id
            WHERE cn.guild_id = ? AND cn.deleted_at IS NULL AND c.deleted_at IS NULL
              {nsfw_filter}
              AND cn.normalized_name LIKE ?
            ORDER BY match_rank ASC, cn.is_canonical DESC, c.use_count DESC,
                     cn.normalized_name ASC
            LIMIT ?
            """,
            (needle, like_prefix, guild_id, like_sub, limit * 2),
        ).fetchall()
        for r in name_rows:
            cid = str(r[0])
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            hits.append(
                _row_to_search_hit(
                    r[:10],
                    matched_name=str(r[10]),
                    is_alias=not bool(r[11]),
                )
            )
            if len(hits) >= limit:
                break
        return hits, seen_ids

    def _search_by_content(
        self,
        guild_id: int,
        needle: str,
        *,
        nsfw_filter: str,
        limit: int,
        seen_ids: set[str],
    ) -> list[ClipSearchHit]:
        if len(needle) >= 3:
            extra_sql = f"""
                {_CLIP_SEARCH_SELECT}
                FROM clips_fts f
                JOIN clips c ON c.id = f.clip_id
                WHERE f.guild_id = ? AND c.deleted_at IS NULL {nsfw_filter}
                  AND clips_fts MATCH ?
                ORDER BY bm25(clips_fts), c.use_count DESC
                LIMIT ?
            """
            extra_params: tuple[object, ...] = (guild_id, fts_quote(needle), limit)
        else:
            extra_sql = f"""
                {_CLIP_SEARCH_SELECT}
                FROM clips c
                WHERE c.guild_id = ? AND c.deleted_at IS NULL {nsfw_filter}
                  AND lower(coalesce(c.content_text, '')) LIKE ?
                ORDER BY c.use_count DESC, c.canonical_name ASC
                LIMIT ?
            """
            extra_params = (guild_id, f"%{needle}%", limit)
        extra_hits: list[ClipSearchHit] = []
        for r in self.db.execute(extra_sql, extra_params).fetchall():
            cid = str(r[0])
            if cid not in seen_ids:
                seen_ids.add(cid)
                extra_hits.append(_row_to_search_hit(r))
        return extra_hits

    def search_clips(
        self,
        guild_id: int,
        query: str = "",
        *,
        include_nsfw: bool = True,
        sort: str = "popular",
        limit: int = 50,
    ) -> list[ClipSearchHit]:
        nsfw_filter = "" if include_nsfw else "AND c.source_is_nsfw = 0"
        cleaned = query.strip()
        if not cleaned:
            return self._search_empty_query(
                guild_id, nsfw_filter=nsfw_filter, sort=sort, limit=limit
            )
        needle = unicodedata.normalize("NFKC", cleaned).casefold()
        hits, seen_ids = self._search_by_names(
            guild_id, needle, nsfw_filter=nsfw_filter, limit=limit
        )
        if len(hits) >= limit:
            return hits
        extra_hits = self._search_by_content(
            guild_id, needle, nsfw_filter=nsfw_filter, limit=limit, seen_ids=seen_ids
        )
        hits.extend(extra_hits[: limit - len(hits)])
        return hits

    def autocomplete_clips(
        self,
        guild_id: int,
        query: str,
        *,
        include_nsfw: bool,
        limit: int = 25,
    ) -> list[ClipSearchHit]:
        return self.search_clips(
            guild_id,
            query,
            include_nsfw=include_nsfw,
            sort="popular",
            limit=min(25, max(1, limit)),
        )

    def list_clip_audit_logs(
        self, guild_id: int, *, limit: int = 20
    ) -> list[ClipAuditRecord]:
        rows = self.db.execute(
            """
            SELECT id, guild_id, clip_id, actor_user_id, action, metadata_json,
                   created_at
            FROM clip_audit_logs
            WHERE guild_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (guild_id, limit),
        ).fetchall()
        results: list[ClipAuditRecord] = []
        for r in rows:
            try:
                meta = json.loads(str(r[5] or "{}"))
                if not isinstance(meta, dict):
                    meta = {}
            except ValueError:
                meta = {}
            results.append(
                ClipAuditRecord(
                    id=as_int(r[0]),
                    guild_id=as_int(r[1]),
                    clip_id=None if r[2] is None else str(r[2]),
                    actor_user_id=as_int(r[3]),
                    action=str(r[4]),
                    metadata=meta,
                    created_at=as_int(r[6]),
                )
            )
        return results
