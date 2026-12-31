"""Write SQLite operations for saving, editing, renaming, and aliasing clips."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, replace

from friendbot.storage_clips_models import (
    MAX_ALIASES_PER_CLIP,
    MAX_ATTACHMENTS_PER_CLIP,
    UNSET,
    BannedMediaError,
    ClipConflictError,
    ClipNameError,
    ClipQuotaError,
    ClipRecord,
    ClipStorageError,
    GuildClipSettings,
    NewClipAttachment,
    UnsetType,
    as_int,
    normalize_clip_name,
)
from friendbot.storage_clips_read import ClipStorageRead


def _pick[T](current: T, override: T | None) -> T:
    return current if override is None else override


@dataclass(frozen=True, slots=True)
class _ClipSourceSpec:
    guild_id: int
    normalized: str
    display: str
    clean_text: str | None
    source_guild_id: int
    source_channel_id: int
    source_message_id: int
    source_author_id: int
    source_created_at: int | None
    source_is_nsfw: bool
    source_is_private: bool
    source_was_forwarded: bool
    actor_user_id: int
    ts: int


def _parse_extra_aliases(
    normalized: str, extra_aliases: list[str] | None
) -> list[tuple[str, str]]:
    parsed: list[tuple[str, str]] = []
    seen_names = {normalized}
    for raw_alias in extra_aliases or []:
        if not raw_alias.strip():
            continue
        a_norm, a_disp = normalize_clip_name(raw_alias)
        if a_norm in seen_names:
            continue
        seen_names.add(a_norm)
        parsed.append((a_norm, a_disp))
    if len(parsed) > MAX_ALIASES_PER_CLIP:
        raise ClipNameError(f"A clip can have at most {MAX_ALIASES_PER_CLIP} aliases.")
    return parsed


class ClipStorageWrite(ClipStorageRead):
    """SQLite mixin for clip creation, settings, aliases, renames, and edits."""

    def _write_clip_audit(
        self,
        *,
        guild_id: int,
        clip_id: str | None,
        actor_user_id: int,
        action: str,
        metadata: dict[str, object],
        now: int,
    ) -> None:
        self.db.execute(
            """
            INSERT INTO clip_audit_logs (
                guild_id, clip_id, actor_user_id, action, metadata_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                guild_id,
                clip_id,
                actor_user_id,
                action,
                json.dumps(metadata, sort_keys=True),
                now,
            ),
        ).close()

    def _insert_clip_name(
        self,
        guild_id: int,
        clip_id: str,
        normalized: str,
        display: str,
        *,
        is_canonical: bool,
        actor_user_id: int,
        ts: int,
    ) -> None:
        self.db.execute(
            """
            INSERT INTO clip_names (
                id, guild_id, clip_id, normalized_name, display_name,
                is_canonical, created_by_user_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(uuid.uuid4()),
                guild_id,
                clip_id,
                normalized,
                display,
                int(is_canonical),
                actor_user_id,
                ts,
            ),
        ).close()

    def _decrement_blob_ref(self, sha256: str, ts: int) -> None:
        self.db.execute(
            """
            UPDATE media_blobs
            SET ref_count = MAX(0, ref_count - 1), updated_at = ?
            WHERE sha256 = ?
            """,
            (ts, sha256),
        ).close()

    def _delete_clip_rows(self, clip_id: str) -> None:
        for table, col in (
            ("clips_fts", "clip_id"),
            ("clip_names", "clip_id"),
            ("clip_attachments", "clip_id"),
            ("clips", "id"),
        ):
            self.db.execute(f"DELETE FROM {table} WHERE {col} = ?", (clip_id,)).close()

    def _sync_clip_fts(self, clip_id: str) -> None:
        self.db.execute("DELETE FROM clips_fts WHERE clip_id = ?", (clip_id,)).close()
        row = self.db.execute(
            """
            SELECT guild_id, display_name, content_text, deleted_at
            FROM clips
            WHERE id = ?
            """,
            (clip_id,),
        ).fetchone()
        if row is None or row[3] is not None:
            return
        name_rows = self.db.execute(
            """
            SELECT normalized_name, display_name
            FROM clip_names
            WHERE clip_id = ? AND deleted_at IS NULL
            ORDER BY is_canonical DESC, normalized_name ASC
            """,
            (clip_id,),
        ).fetchall()
        names_tokens: list[str] = []
        for norm, disp in name_rows:
            names_tokens.append(str(norm))
            if str(disp).casefold() != str(norm):
                names_tokens.append(str(disp))
        names_text = " ".join(names_tokens) or str(row[1])
        self.db.execute(
            """
            INSERT INTO clips_fts (clip_id, guild_id, names_text, content_text)
            VALUES (?, ?, ?, ?)
            """,
            (clip_id, as_int(row[0]), names_text, str(row[2] or "")),
        ).close()

    def update_clip_settings(
        self,
        guild_id: int,
        *,
        actor_user_id: int,
        storage_quota_bytes: int | None = None,
        max_clips: int | None = None,
        max_file_bytes: int | None = None,
        max_clip_bytes: int | None = None,
        allow_private_source: bool | None = None,
        allow_nsfw_clips: bool | None = None,
        creator_can_delete: bool | None = None,
        mod_role_ids: tuple[int, ...] | None = None,
        user_cooldown_secs: int | None = None,
        channel_burst_limit: int | None = None,
        mod_log_channel_id: int | UnsetType | None = UNSET,
        now: int | None = None,
    ) -> GuildClipSettings:
        ts = int(time.time()) if now is None else now
        current = self.get_clip_settings(guild_id)
        next_mod_log = (
            current.mod_log_channel_id
            if isinstance(mod_log_channel_id, UnsetType)
            else mod_log_channel_id
        )
        updated = replace(
            current,
            storage_quota_bytes=_pick(current.storage_quota_bytes, storage_quota_bytes),
            max_clips=_pick(current.max_clips, max_clips),
            max_file_bytes=_pick(current.max_file_bytes, max_file_bytes),
            max_clip_bytes=_pick(current.max_clip_bytes, max_clip_bytes),
            allow_private_source=_pick(
                current.allow_private_source, allow_private_source
            ),
            allow_nsfw_clips=_pick(current.allow_nsfw_clips, allow_nsfw_clips),
            creator_can_delete=_pick(current.creator_can_delete, creator_can_delete),
            mod_role_ids=_pick(current.mod_role_ids, mod_role_ids),
            user_cooldown_secs=_pick(current.user_cooldown_secs, user_cooldown_secs),
            channel_burst_limit=_pick(current.channel_burst_limit, channel_burst_limit),
            mod_log_channel_id=next_mod_log,
            updated_at=ts,
        )
        with self.db:
            self._upsert_guild_clip_settings(updated)
            self._write_clip_audit(
                guild_id=guild_id,
                clip_id=None,
                actor_user_id=actor_user_id,
                action="settings_update",
                metadata={
                    "storage_quota_bytes": updated.storage_quota_bytes,
                    "max_clips": updated.max_clips,
                    "allow_private_source": updated.allow_private_source,
                    "allow_nsfw_clips": updated.allow_nsfw_clips,
                    "creator_can_delete": updated.creator_can_delete,
                    "user_cooldown_secs": updated.user_cooldown_secs,
                    "channel_burst_limit": updated.channel_burst_limit,
                    "mod_role_ids": list(updated.mod_role_ids),
                    "mod_log_channel_id": updated.mod_log_channel_id,
                },
                now=ts,
            )
        return updated

    def _upsert_guild_clip_settings(self, updated: GuildClipSettings) -> None:
        self.db.execute(
            """
            INSERT INTO guild_clip_settings (
                guild_id, storage_quota_bytes, max_clips, max_file_bytes,
                max_clip_bytes, allow_private_source, allow_nsfw_clips,
                creator_can_delete, mod_role_ids_json, user_cooldown_secs,
                channel_burst_limit, mod_log_channel_id, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(guild_id) DO UPDATE SET
                storage_quota_bytes = excluded.storage_quota_bytes,
                max_clips = excluded.max_clips,
                max_file_bytes = excluded.max_file_bytes,
                max_clip_bytes = excluded.max_clip_bytes,
                allow_private_source = excluded.allow_private_source,
                allow_nsfw_clips = excluded.allow_nsfw_clips,
                creator_can_delete = excluded.creator_can_delete,
                mod_role_ids_json = excluded.mod_role_ids_json,
                user_cooldown_secs = excluded.user_cooldown_secs,
                channel_burst_limit = excluded.channel_burst_limit,
                mod_log_channel_id = excluded.mod_log_channel_id,
                updated_at = excluded.updated_at
            """,
            (
                updated.guild_id,
                updated.storage_quota_bytes,
                updated.max_clips,
                updated.max_file_bytes,
                updated.max_clip_bytes,
                int(updated.allow_private_source),
                int(updated.allow_nsfw_clips),
                int(updated.creator_can_delete),
                json.dumps(list(updated.mod_role_ids)),
                updated.user_cooldown_secs,
                updated.channel_burst_limit,
                updated.mod_log_channel_id,
                updated.updated_at,
            ),
        ).close()

    def _ensure_blobs_not_banned(self, attachments: list[NewClipAttachment]) -> None:
        for att in attachments:
            banned, reason = self.is_blob_banned(att.sha256)
            if banned:
                suffix = f" ({reason})" if reason else ""
                raise BannedMediaError(
                    f"This media file is blocked from being clipped{suffix}."
                )

    def _resolve_overwrite_target(
        self, guild_id: int, normalized: str, *, overwrite: bool
    ) -> tuple[str | None, int]:
        existing_name_row = self.db.execute(
            """
            SELECT clip_id, is_canonical
            FROM clip_names
            WHERE guild_id = ? AND normalized_name = ? AND deleted_at IS NULL
            """,
            (guild_id, normalized),
        ).fetchone()
        if existing_name_row is None:
            return None, 0
        if not overwrite:
            raise ClipConflictError(
                f"A clip or alias named `{normalized}` already exists. "
                "Choose another name or pass `--overwrite`."
            )
        replacing_clip_id = str(existing_name_row[0])
        old_bytes_row = self.db.execute(
            """
            SELECT COALESCE(SUM(mb.byte_size), 0)
            FROM clip_attachments ca
            JOIN media_blobs mb ON mb.sha256 = ca.blob_sha256
            WHERE ca.clip_id = ?
            """,
            (replacing_clip_id,),
        ).fetchone()
        old_clip_bytes = as_int(old_bytes_row[0]) if old_bytes_row else 0
        return replacing_clip_id, old_clip_bytes

    def _check_guild_quotas(
        self,
        guild_id: int,
        settings: GuildClipSettings,
        *,
        replacing_clip_id: str | None,
        old_clip_bytes: int,
        incoming_bytes: int,
    ) -> None:
        count_row = self.db.execute(
            "SELECT COUNT(*) FROM clips WHERE guild_id = ? AND deleted_at IS NULL",
            (guild_id,),
        ).fetchone()
        active_count = as_int(count_row[0]) if count_row else 0
        if replacing_clip_id is None and active_count >= settings.max_clips:
            raise ClipQuotaError(
                f"Server clip limit reached ({settings.max_clips} clips). "
                "Delete old clips or ask an admin to raise the limit."
            )
        used_row = self.db.execute(
            """
            SELECT COALESCE(SUM(mb.byte_size), 0)
            FROM clip_attachments ca
            JOIN clips c ON c.id = ca.clip_id
            JOIN media_blobs mb ON mb.sha256 = ca.blob_sha256
            WHERE c.guild_id = ? AND c.deleted_at IS NULL
            """,
            (guild_id,),
        ).fetchone()
        current_bytes = as_int(used_row[0]) if used_row else 0
        projected_bytes = current_bytes - old_clip_bytes + incoming_bytes
        if projected_bytes > settings.storage_quota_bytes:
            avail_mib = max(
                0.0,
                (settings.storage_quota_bytes - (current_bytes - old_clip_bytes))
                / (1024 * 1024),
            )
            raise ClipQuotaError(
                f"Server clip storage quota exceeded ({avail_mib:.1f} MiB remaining)."
            )

    def _check_alias_conflicts(
        self,
        guild_id: int,
        parsed_aliases: list[tuple[str, str]],
        replacing_clip_id: str | None,
    ) -> None:
        for a_norm, _ in parsed_aliases:
            conflict = self.db.execute(
                """
                SELECT clip_id FROM clip_names
                WHERE guild_id = ? AND normalized_name = ? AND deleted_at IS NULL
                """,
                (guild_id, a_norm),
            ).fetchone()
            if conflict is not None and str(conflict[0]) != replacing_clip_id:
                raise ClipConflictError(
                    f"Alias `{a_norm}` is already used by another clip."
                )

    def _upsert_media_blobs(
        self, attachments: list[NewClipAttachment], ts: int
    ) -> None:
        for att in attachments:
            self.db.execute(
                """
                INSERT INTO media_blobs (
                    sha256, storage_key, mime_type, byte_size,
                    width, height, duration_ms, ref_count, is_banned,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, 0, ?, ?)
                ON CONFLICT(sha256) DO UPDATE SET
                    ref_count = media_blobs.ref_count + 1,
                    updated_at = excluded.updated_at
                """,
                (
                    att.sha256,
                    att.storage_key,
                    att.mime_type,
                    att.byte_size,
                    att.width,
                    att.height,
                    att.duration_ms,
                    ts,
                    ts,
                ),
            ).close()

    def _overwrite_clip_row(self, clip_id: str, spec: _ClipSourceSpec) -> None:
        prev_att_rows = self.db.execute(
            "SELECT blob_sha256 FROM clip_attachments WHERE clip_id = ?",
            (clip_id,),
        ).fetchall()
        self.db.execute(
            "DELETE FROM clip_attachments WHERE clip_id = ?", (clip_id,)
        ).close()
        for (old_sha,) in prev_att_rows:
            self._decrement_blob_ref(str(old_sha), spec.ts)
        self.db.execute(
            """
            UPDATE clips
            SET content_text = ?,
                source_channel_id = ?,
                source_message_id = ?,
                source_author_id = ?,
                source_created_at = ?,
                source_is_nsfw = ?,
                source_is_private = ?,
                source_was_forwarded = ?,
                updated_by_user_id = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                spec.clean_text,
                spec.source_channel_id,
                spec.source_message_id,
                spec.source_author_id,
                spec.source_created_at,
                int(spec.source_is_nsfw),
                int(spec.source_is_private),
                int(spec.source_was_forwarded),
                spec.actor_user_id,
                spec.ts,
                clip_id,
            ),
        ).close()

    def _insert_clip_row(self, spec: _ClipSourceSpec) -> str:
        clip_id = str(uuid.uuid4())
        self.db.execute(
            """
            INSERT INTO clips (
                id, guild_id, canonical_name, display_name, content_text,
                source_guild_id, source_channel_id, source_message_id,
                source_author_id, source_created_at, source_is_nsfw,
                source_is_private, source_was_forwarded, created_by_user_id,
                created_at, updated_by_user_id, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                clip_id,
                spec.guild_id,
                spec.normalized,
                spec.display,
                spec.clean_text,
                spec.source_guild_id,
                spec.source_channel_id,
                spec.source_message_id,
                spec.source_author_id,
                spec.source_created_at,
                int(spec.source_is_nsfw),
                int(spec.source_is_private),
                int(spec.source_was_forwarded),
                spec.actor_user_id,
                spec.ts,
                spec.actor_user_id,
                spec.ts,
            ),
        ).close()
        self._insert_clip_name(
            spec.guild_id,
            clip_id,
            spec.normalized,
            spec.display,
            is_canonical=True,
            actor_user_id=spec.actor_user_id,
            ts=spec.ts,
        )
        return clip_id

    def _attach_media_and_aliases(
        self,
        guild_id: int,
        clip_id: str,
        attachments: list[NewClipAttachment],
        parsed_aliases: list[tuple[str, str]],
        *,
        actor_user_id: int,
        ts: int,
    ) -> None:
        for pos, att in enumerate(attachments):
            self.db.execute(
                """
                INSERT INTO clip_attachments (
                    id, clip_id, position, blob_sha256, original_filename,
                    description, is_spoiler, source_kind
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    clip_id,
                    pos,
                    att.sha256,
                    att.original_filename,
                    att.description,
                    int(att.is_spoiler),
                    att.source_kind,
                ),
            ).close()
        for a_norm, a_disp in parsed_aliases:
            already = self.db.execute(
                """
                SELECT 1 FROM clip_names
                WHERE guild_id = ? AND normalized_name = ? AND deleted_at IS NULL
                """,
                (guild_id, a_norm),
            ).fetchone()
            if already is None:
                self._insert_clip_name(
                    guild_id,
                    clip_id,
                    a_norm,
                    a_disp,
                    is_canonical=False,
                    actor_user_id=actor_user_id,
                    ts=ts,
                )

    def _commit_clip_save(
        self,
        spec: _ClipSourceSpec,
        settings: GuildClipSettings,
        attachments: list[NewClipAttachment],
        parsed_aliases: list[tuple[str, str]],
        *,
        overwrite: bool,
        incoming_bytes: int,
    ) -> str:
        with self.db:
            self._ensure_blobs_not_banned(attachments)
            replacing_clip_id, old_clip_bytes = self._resolve_overwrite_target(
                spec.guild_id, spec.normalized, overwrite=overwrite
            )
            self._check_guild_quotas(
                spec.guild_id,
                settings,
                replacing_clip_id=replacing_clip_id,
                old_clip_bytes=old_clip_bytes,
                incoming_bytes=incoming_bytes,
            )
            self._check_alias_conflicts(
                spec.guild_id, parsed_aliases, replacing_clip_id
            )
            self._upsert_media_blobs(attachments, spec.ts)
            if replacing_clip_id is not None:
                clip_id = replacing_clip_id
                self._overwrite_clip_row(clip_id, spec)
                action = "overwrite"
            else:
                clip_id = self._insert_clip_row(spec)
                action = "save"
            self._attach_media_and_aliases(
                spec.guild_id,
                clip_id,
                attachments,
                parsed_aliases,
                actor_user_id=spec.actor_user_id,
                ts=spec.ts,
            )
            self._sync_clip_fts(clip_id)
            self._write_clip_audit(
                guild_id=spec.guild_id,
                clip_id=clip_id,
                actor_user_id=spec.actor_user_id,
                action=action,
                metadata={
                    "name": spec.normalized,
                    "source_channel_id": spec.source_channel_id,
                    "source_message_id": spec.source_message_id,
                    "attachments": len(attachments),
                    "total_bytes": incoming_bytes,
                    "nsfw": spec.source_is_nsfw,
                },
                now=spec.ts,
            )
        return clip_id

    def save_clip(
        self,
        *,
        guild_id: int,
        raw_name: str,
        content_text: str | None,
        attachments: list[NewClipAttachment],
        source_guild_id: int,
        source_channel_id: int,
        source_message_id: int,
        source_author_id: int,
        source_created_at: int | None,
        source_is_nsfw: bool,
        source_is_private: bool,
        source_was_forwarded: bool,
        actor_user_id: int,
        overwrite: bool = False,
        extra_aliases: list[str] | None = None,
        now: int | None = None,
    ) -> ClipRecord:
        if guild_id != source_guild_id:
            raise ClipStorageError("Cross-guild clipping is forbidden.")
        normalized, display = normalize_clip_name(raw_name)
        clean_text = content_text if content_text and content_text.strip() else None
        if clean_text is None and not attachments:
            raise ClipStorageError("Message has no text or supported media to clip.")
        if len(attachments) > MAX_ATTACHMENTS_PER_CLIP:
            raise ClipStorageError(
                f"A clip can store at most {MAX_ATTACHMENTS_PER_CLIP} attachments."
            )
        parsed_aliases = _parse_extra_aliases(normalized, extra_aliases)
        ts = int(time.time()) if now is None else now
        settings = self.get_clip_settings(guild_id)
        incoming_bytes = sum(a.byte_size for a in attachments)
        if incoming_bytes > settings.max_clip_bytes:
            raise ClipQuotaError(
                f"Clip media total ({incoming_bytes // (1024 * 1024)} MiB) exceeds "
                f"per-clip limit ({settings.max_clip_bytes // (1024 * 1024)} MiB)."
            )
        spec = _ClipSourceSpec(
            guild_id=guild_id,
            normalized=normalized,
            display=display,
            clean_text=clean_text,
            source_guild_id=source_guild_id,
            source_channel_id=source_channel_id,
            source_message_id=source_message_id,
            source_author_id=source_author_id,
            source_created_at=source_created_at,
            source_is_nsfw=source_is_nsfw,
            source_is_private=source_is_private,
            source_was_forwarded=source_was_forwarded,
            actor_user_id=actor_user_id,
            ts=ts,
        )
        clip_id = self._commit_clip_save(
            spec,
            settings,
            attachments,
            parsed_aliases,
            overwrite=overwrite,
            incoming_bytes=incoming_bytes,
        )
        loaded = self.get_clip_by_id(guild_id, clip_id)
        assert loaded is not None
        return loaded

    def record_clip_use(
        self, guild_id: int, clip_id: str, *, now: int | None = None
    ) -> None:
        ts = int(time.time()) if now is None else now
        with self.db:
            self.db.execute(
                """
                UPDATE clips
                SET use_count = use_count + 1, last_used_at = ?
                WHERE guild_id = ? AND id = ? AND deleted_at IS NULL
                """,
                (ts, guild_id, clip_id),
            ).close()
