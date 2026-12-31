"""SQLite storage layer for shared server clips, aliases, blobs, and audit logs."""

from __future__ import annotations

import time
import unicodedata

from friendbot.storage_clips_models import (
    DEFAULT_CHANNEL_BURST_LIMIT,
    DEFAULT_MAX_CLIP_BYTES,
    DEFAULT_MAX_CLIPS,
    DEFAULT_MAX_FILE_BYTES,
    DEFAULT_STORAGE_QUOTA_BYTES,
    DEFAULT_USER_COOLDOWN_SECS,
    MAX_ALIASES_PER_CLIP,
    MAX_ATTACHMENTS_PER_CLIP,
    MAX_CLIP_NAME_LEN,
    ORPHAN_BLOB_GRACE_SECS,
    RESERVED_CLIP_NAMES,
    SOFT_DELETE_RETENTION_DAYS,
    UNSET,
    BannedMediaError,
    ClipAttachmentRecord,
    ClipAuditRecord,
    ClipConflictError,
    ClipNameError,
    ClipNotFoundError,
    ClipQuotaError,
    ClipRecord,
    ClipSearchHit,
    ClipStorageError,
    GuildClipSettings,
    GuildClipStats,
    MediaBlobRecord,
    NewClipAttachment,
    UnsetType,
    as_int,
    fts_quote,
    normalize_clip_name,
)
from friendbot.storage_clips_write import ClipStorageWrite

_UNSET = UNSET
_fts_quote = fts_quote

__all__ = [
    "DEFAULT_CHANNEL_BURST_LIMIT",
    "DEFAULT_MAX_CLIPS",
    "DEFAULT_MAX_CLIP_BYTES",
    "DEFAULT_MAX_FILE_BYTES",
    "DEFAULT_STORAGE_QUOTA_BYTES",
    "DEFAULT_USER_COOLDOWN_SECS",
    "MAX_ALIASES_PER_CLIP",
    "MAX_ATTACHMENTS_PER_CLIP",
    "MAX_CLIP_NAME_LEN",
    "ORPHAN_BLOB_GRACE_SECS",
    "RESERVED_CLIP_NAMES",
    "SOFT_DELETE_RETENTION_DAYS",
    "UNSET",
    "BannedMediaError",
    "ClipAttachmentRecord",
    "ClipAuditRecord",
    "ClipConflictError",
    "ClipNameError",
    "ClipNotFoundError",
    "ClipQuotaError",
    "ClipRecord",
    "ClipSearchHit",
    "ClipStorage",
    "ClipStorageError",
    "GuildClipSettings",
    "GuildClipStats",
    "MediaBlobRecord",
    "NewClipAttachment",
    "UnsetType",
    "normalize_clip_name",
]


class ClipStorage(ClipStorageWrite):
    """SQLite mixin for shared guild clips, aliases, media blobs, and audit logs."""

    def add_clip_alias(
        self,
        guild_id: int,
        target_name: str,
        raw_alias: str,
        *,
        actor_user_id: int,
        now: int | None = None,
    ) -> tuple[ClipRecord, str]:
        clip = self.get_clip(guild_id, target_name)
        if clip is None:
            raise ClipNotFoundError(f"No clip named `{target_name}` exists.")
        a_norm, a_disp = normalize_clip_name(raw_alias)
        if len(clip.aliases) >= MAX_ALIASES_PER_CLIP:
            raise ClipQuotaError(
                f"Clip `{clip.display_name}` already has the maximum "
                f"{MAX_ALIASES_PER_CLIP} aliases."
            )
        ts = int(time.time()) if now is None else now
        with self.db:
            conflict = self.db.execute(
                """
                SELECT clip_id FROM clip_names
                WHERE guild_id = ? AND normalized_name = ? AND deleted_at IS NULL
                """,
                (guild_id, a_norm),
            ).fetchone()
            if conflict is not None:
                raise ClipConflictError(f"`{a_norm}` is already taken in this server.")
            self._insert_clip_name(
                guild_id,
                clip.id,
                a_norm,
                a_disp,
                is_canonical=False,
                actor_user_id=actor_user_id,
                ts=ts,
            )
            self._sync_clip_fts(clip.id)
            self._write_clip_audit(
                guild_id=guild_id,
                clip_id=clip.id,
                actor_user_id=actor_user_id,
                action="alias_add",
                metadata={"alias": a_norm, "target": clip.canonical_name},
                now=ts,
            )
        updated = self.get_clip_by_id(guild_id, clip.id)
        assert updated is not None
        return updated, a_disp

    def remove_clip_alias(
        self,
        guild_id: int,
        raw_alias: str,
        *,
        actor_user_id: int,
        now: int | None = None,
    ) -> tuple[ClipRecord, str]:
        a_norm, _ = normalize_clip_name(raw_alias, allow_reserved=True)
        ts = int(time.time()) if now is None else now
        with self.db:
            row = self.db.execute(
                """
                SELECT id, clip_id, is_canonical, display_name
                FROM clip_names
                WHERE guild_id = ? AND normalized_name = ? AND deleted_at IS NULL
                """,
                (guild_id, a_norm),
            ).fetchone()
            if row is None:
                raise ClipNotFoundError(f"No alias named `{a_norm}` exists.")
            if bool(row[2]):
                raise ClipNameError(
                    f"`{a_norm}` is the clip's primary name — use `rename` or `delete`."
                )
            clip_id = str(row[1])
            disp = str(row[3])
            self.db.execute(
                "UPDATE clip_names SET deleted_at = ? WHERE id = ?",
                (ts, str(row[0])),
            ).close()
            self._sync_clip_fts(clip_id)
            self._write_clip_audit(
                guild_id=guild_id,
                clip_id=clip_id,
                actor_user_id=actor_user_id,
                action="alias_remove",
                metadata={"alias": a_norm},
                now=ts,
            )
        updated = self.get_clip_by_id(guild_id, clip_id)
        assert updated is not None
        return updated, disp

    def _retire_previous_canonical_name(
        self, clip_id: str, *, keep_old_alias: bool, ts: int
    ) -> None:
        if keep_old_alias:
            self.db.execute(
                """
                UPDATE clip_names
                SET is_canonical = 0
                WHERE clip_id = ? AND is_canonical = 1 AND deleted_at IS NULL
                """,
                (clip_id,),
            ).close()
            return
        self.db.execute(
            """
            UPDATE clip_names
            SET deleted_at = ?
            WHERE clip_id = ? AND is_canonical = 1 AND deleted_at IS NULL
            """,
            (ts, clip_id),
        ).close()

    def rename_clip(
        self,
        guild_id: int,
        old_name: str,
        new_raw_name: str,
        *,
        actor_user_id: int,
        keep_old_alias: bool = False,
        now: int | None = None,
    ) -> ClipRecord:
        clip = self.get_clip(guild_id, old_name)
        if clip is None:
            raise ClipNotFoundError(f"No clip named `{old_name}` exists.")
        new_norm, new_disp = normalize_clip_name(new_raw_name)
        if new_norm == clip.canonical_name:
            return clip
        ts = int(time.time()) if now is None else now
        with self.db:
            conflict = self.db.execute(
                """
                SELECT clip_id FROM clip_names
                WHERE guild_id = ? AND normalized_name = ? AND deleted_at IS NULL
                """,
                (guild_id, new_norm),
            ).fetchone()
            if conflict is not None:
                raise ClipConflictError(
                    f"Name `{new_norm}` is already used in this server."
                )
            self._retire_previous_canonical_name(
                clip.id, keep_old_alias=keep_old_alias, ts=ts
            )
            self._insert_clip_name(
                guild_id,
                clip.id,
                new_norm,
                new_disp,
                is_canonical=True,
                actor_user_id=actor_user_id,
                ts=ts,
            )
            self.db.execute(
                """
                UPDATE clips
                SET canonical_name = ?, display_name = ?,
                    updated_by_user_id = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_norm, new_disp, actor_user_id, ts, clip.id),
            ).close()
            self._sync_clip_fts(clip.id)
            self._write_clip_audit(
                guild_id=guild_id,
                clip_id=clip.id,
                actor_user_id=actor_user_id,
                action="rename",
                metadata={
                    "old_name": clip.canonical_name,
                    "new_name": new_norm,
                    "keep_old_alias": keep_old_alias,
                },
                now=ts,
            )
        updated = self.get_clip_by_id(guild_id, clip.id)
        assert updated is not None
        return updated

    def edit_clip_metadata(
        self,
        guild_id: int,
        name: str,
        *,
        actor_user_id: int,
        content_text: str | UnsetType | None = UNSET,
        source_is_nsfw: bool | None = None,
        now: int | None = None,
    ) -> ClipRecord:
        clip = self.get_clip(guild_id, name)
        if clip is None:
            raise ClipNotFoundError(f"No clip named `{name}` exists.")
        is_unset = isinstance(content_text, UnsetType)
        new_text: str | None = (
            clip.content_text
            if is_unset
            else (
                content_text.strip()
                if content_text is not None and content_text.strip()
                else None
            )
        )
        if new_text is None and not clip.attachments:
            raise ClipStorageError(
                "Cannot clear text on a clip that has no attachments."
            )
        new_nsfw = clip.source_is_nsfw if source_is_nsfw is None else source_is_nsfw
        ts = int(time.time()) if now is None else now
        with self.db:
            self.db.execute(
                """
                UPDATE clips
                SET content_text = ?, source_is_nsfw = ?,
                    updated_by_user_id = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_text, int(new_nsfw), actor_user_id, ts, clip.id),
            ).close()
            self._sync_clip_fts(clip.id)
            self._write_clip_audit(
                guild_id=guild_id,
                clip_id=clip.id,
                actor_user_id=actor_user_id,
                action="edit",
                metadata={
                    "name": clip.canonical_name,
                    "text_updated": not is_unset,
                    "nsfw": new_nsfw,
                },
                now=ts,
            )
        updated = self.get_clip_by_id(guild_id, clip.id)
        assert updated is not None
        return updated

    def soft_delete_clip(
        self,
        guild_id: int,
        name: str,
        *,
        actor_user_id: int,
        reason: str = "",
        now: int | None = None,
    ) -> ClipRecord:
        clip = self.get_clip(guild_id, name)
        if clip is None:
            raise ClipNotFoundError(f"No clip named `{name}` exists.")
        ts = int(time.time()) if now is None else now
        with self.db:
            self.db.execute(
                """
                UPDATE clips
                SET deleted_at = ?, deleted_by_user_id = ?, delete_reason = ?,
                    updated_by_user_id = ?, updated_at = ?
                WHERE id = ?
                """,
                (ts, actor_user_id, reason or None, actor_user_id, ts, clip.id),
            ).close()
            self.db.execute(
                """
                UPDATE clip_names
                SET deleted_at = ?
                WHERE clip_id = ? AND deleted_at IS NULL
                """,
                (ts, clip.id),
            ).close()
            self.db.execute(
                "DELETE FROM clips_fts WHERE clip_id = ?", (clip.id,)
            ).close()
            self._write_clip_audit(
                guild_id=guild_id,
                clip_id=clip.id,
                actor_user_id=actor_user_id,
                action="soft_delete",
                metadata={"name": clip.canonical_name, "reason": reason},
                now=ts,
            )
        deleted = self.get_clip_by_id(guild_id, clip.id, include_deleted=True)
        assert deleted is not None
        return deleted

    def restore_clip(
        self,
        guild_id: int,
        identifier: str,
        *,
        actor_user_id: int,
        now: int | None = None,
    ) -> ClipRecord:
        ident = identifier.strip()
        row = self.db.execute(
            """
            SELECT id, canonical_name, display_name
            FROM clips
            WHERE guild_id = ? AND deleted_at IS NOT NULL
              AND (id = ? OR canonical_name = ?)
            ORDER BY deleted_at DESC
            LIMIT 1
            """,
            (guild_id, ident, unicodedata.normalize("NFKC", ident).casefold()),
        ).fetchone()
        if row is None:
            raise ClipNotFoundError(f"No deleted clip matching `{ident}` was found.")
        clip_id, canonical, display = str(row[0]), str(row[1]), str(row[2])
        ts = int(time.time()) if now is None else now
        with self.db:
            conflict = self.db.execute(
                """
                SELECT clip_id FROM clip_names
                WHERE guild_id = ? AND normalized_name = ? AND deleted_at IS NULL
                """,
                (guild_id, canonical),
            ).fetchone()
            if conflict is not None:
                raise ClipConflictError(
                    f"Cannot restore `{canonical}` because another active clip "
                    "now uses that name."
                )
            self.db.execute(
                """
                UPDATE clips
                SET deleted_at = NULL, deleted_by_user_id = NULL, delete_reason = NULL,
                    updated_by_user_id = ?, updated_at = ?
                WHERE id = ?
                """,
                (actor_user_id, ts, clip_id),
            ).close()
            self._insert_clip_name(
                guild_id,
                clip_id,
                canonical,
                display,
                is_canonical=True,
                actor_user_id=actor_user_id,
                ts=ts,
            )
            self._sync_clip_fts(clip_id)
            self._write_clip_audit(
                guild_id=guild_id,
                clip_id=clip_id,
                actor_user_id=actor_user_id,
                action="restore",
                metadata={"name": canonical},
                now=ts,
            )
        restored = self.get_clip_by_id(guild_id, clip_id)
        assert restored is not None
        return restored

    def _resolve_clip_for_purge(self, guild_id: int, identifier: str) -> ClipRecord:
        clip = self.get_clip(guild_id, identifier)
        if clip is None:
            clip = self.get_clip_by_id(guild_id, identifier, include_deleted=True)
        if clip is None:
            norm = unicodedata.normalize("NFKC", identifier.strip()).casefold()
            row = self.db.execute(
                """
                SELECT id FROM clips
                WHERE guild_id = ? AND canonical_name = ?
                ORDER BY deleted_at DESC NULLS FIRST
                LIMIT 1
                """,
                (guild_id, norm),
            ).fetchone()
            if row is not None:
                clip = self.get_clip_by_id(guild_id, str(row[0]), include_deleted=True)
        if clip is None:
            raise ClipNotFoundError(f"No clip matching `{identifier}` was found.")
        return clip

    def _purge_clip_blobs(
        self, clip: ClipRecord, *, reason: str, ban_media: bool, ts: int
    ) -> list[str]:
        keys_to_delete: list[str] = []
        for att in clip.attachments:
            self._decrement_blob_ref(att.blob_sha256, ts)
            if ban_media:
                self.db.execute(
                    """
                    UPDATE media_blobs
                    SET is_banned = 1, ban_reason = ?, updated_at = ?
                    WHERE sha256 = ?
                    """,
                    (reason or "Mod hard-purge ban", ts, att.blob_sha256),
                ).close()
            blob_row = self.db.execute(
                """
                SELECT storage_key, ref_count, is_banned
                FROM media_blobs
                WHERE sha256 = ?
                """,
                (att.blob_sha256,),
            ).fetchone()
            if blob_row is not None and as_int(blob_row[1]) == 0:
                keys_to_delete.append(str(blob_row[0]))
                if not bool(blob_row[2]):
                    self.db.execute(
                        "DELETE FROM media_blobs WHERE sha256 = ?",
                        (att.blob_sha256,),
                    ).close()
        return keys_to_delete

    def hard_purge_clip(
        self,
        guild_id: int,
        identifier: str,
        *,
        actor_user_id: int,
        reason: str = "",
        ban_media: bool = False,
        now: int | None = None,
    ) -> tuple[ClipRecord, list[str]]:
        clip = self._resolve_clip_for_purge(guild_id, identifier)
        ts = int(time.time()) if now is None else now
        with self.db:
            self._delete_clip_rows(clip.id)
            keys_to_delete = self._purge_clip_blobs(
                clip, reason=reason, ban_media=ban_media, ts=ts
            )
            self._write_clip_audit(
                guild_id=guild_id,
                clip_id=clip.id,
                actor_user_id=actor_user_id,
                action="hard_purge",
                metadata={
                    "name": clip.canonical_name,
                    "reason": reason,
                    "ban_media": ban_media,
                    "purged_blobs": len(keys_to_delete),
                },
                now=ts,
            )
            if ban_media and clip.attachments:
                self._write_clip_audit(
                    guild_id=guild_id,
                    clip_id=clip.id,
                    actor_user_id=actor_user_id,
                    action="blob_ban",
                    metadata={
                        "sha256s": [a.blob_sha256 for a in clip.attachments],
                        "reason": reason,
                    },
                    now=ts,
                )
        return clip, list(dict.fromkeys(keys_to_delete))

    def prune_expired_clips(
        self,
        now: int | None = None,
        *,
        retention_days: int = SOFT_DELETE_RETENTION_DAYS,
        orphan_grace_secs: int = ORPHAN_BLOB_GRACE_SECS,
    ) -> list[str]:
        """Hard-delete expired clips and return orphan blob keys to delete."""
        ts = int(time.time()) if now is None else now
        cutoff = ts - retention_days * 86400
        orphan_cutoff = ts - orphan_grace_secs
        keys_to_delete: list[str] = []

        with self.db:
            expired_rows = self.db.execute(
                "SELECT id FROM clips WHERE deleted_at IS NOT NULL AND deleted_at <= ?",
                (cutoff,),
            ).fetchall()
            for (clip_id_raw,) in expired_rows:
                clip_id = str(clip_id_raw)
                att_rows = self.db.execute(
                    "SELECT blob_sha256 FROM clip_attachments WHERE clip_id = ?",
                    (clip_id,),
                ).fetchall()
                self._delete_clip_rows(clip_id)
                for (sha,) in att_rows:
                    self._decrement_blob_ref(str(sha), ts)

            orphan_rows = self.db.execute(
                """
                SELECT sha256, storage_key
                FROM media_blobs
                WHERE ref_count = 0 AND is_banned = 0 AND updated_at <= ?
                """,
                (orphan_cutoff,),
            ).fetchall()
            for sha, key in orphan_rows:
                keys_to_delete.append(str(key))
                self.db.execute(
                    "DELETE FROM media_blobs WHERE sha256 = ?", (str(sha),)
                ).close()

        return keys_to_delete
