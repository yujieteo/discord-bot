"""SQLite storage layer for shared server clips, aliases, blobs, and audit logs."""

from __future__ import annotations

import json
import re
import sqlite3
import time
import unicodedata
import uuid
from dataclasses import dataclass

from friendbot.storage_database import Database

DEFAULT_STORAGE_QUOTA_BYTES = 1024 * 1024 * 1024  # 1 GiB
DEFAULT_MAX_CLIPS = 1000
DEFAULT_MAX_FILE_BYTES = 20 * 1024 * 1024  # 20 MiB (Discord standard upload limit)
DEFAULT_MAX_CLIP_BYTES = 50 * 1024 * 1024  # 50 MiB total per clip
DEFAULT_USER_COOLDOWN_SECS = 3
DEFAULT_CHANNEL_BURST_LIMIT = 3
MAX_ATTACHMENTS_PER_CLIP = 10
MAX_ALIASES_PER_CLIP = 5
MAX_CLIP_NAME_LEN = 32
SOFT_DELETE_RETENTION_DAYS = 30
ORPHAN_BLOB_GRACE_SECS = 3600

RESERVED_CLIP_NAMES: frozenset[str] = frozenset(
    {
        "save",
        "add",
        "create",
        "play",
        "list",
        "ls",
        "search",
        "find",
        "info",
        "show",
        "alias",
        "aliases",
        "edit",
        "rename",
        "overwrite",
        "delete",
        "del",
        "rm",
        "remove",
        "purge",
        "restore",
        "stats",
        "quota",
        "settings",
        "config",
        "audit",
        "help",
    }
)

_WHITESPACE_RE = re.compile(r"\s+")
_DASH_RUN_RE = re.compile(r"-{2,}")
_UNSET = object()


class ClipStorageError(Exception):
    """Base error for clip storage operations."""


class ClipNameError(ClipStorageError):
    """Raised when a clip name or alias is invalid or reserved."""


class ClipConflictError(ClipStorageError):
    """Raised when a clip name or alias already exists in the guild."""


class ClipNotFoundError(ClipStorageError):
    """Raised when a requested clip or alias does not exist."""


class ClipQuotaError(ClipStorageError):
    """Raised when a guild clip count or storage quota is exceeded."""


class BannedMediaError(ClipStorageError):
    """Raised when an attachment matches a banned media SHA-256 hash."""


def normalize_clip_name(raw: str, *, allow_reserved: bool = False) -> tuple[str, str]:
    """Return ``(normalized_name, clean_display_name)`` or raise ``ClipNameError``."""
    nfkc = unicodedata.normalize("NFKC", raw)
    stripped = "".join(
        ch for ch in nfkc if unicodedata.category(ch) not in {"Cf", "Cc", "Cs"}
    ).strip()
    display = _WHITESPACE_RE.sub("-", stripped)
    display = _DASH_RUN_RE.sub("-", display).strip("-")
    normalized = display.casefold()

    if not normalized:
        raise ClipNameError("Clip name cannot be empty.")
    if len(normalized) > MAX_CLIP_NAME_LEN:
        raise ClipNameError(
            f"Clip name must be at most {MAX_CLIP_NAME_LEN} characters."
        )
    if not all(ch.isalnum() or ch in {"_", "-"} for ch in normalized):
        raise ClipNameError(
            "Clip name may only contain letters, numbers, `-`, and `_`."
        )
    if not allow_reserved and normalized in RESERVED_CLIP_NAMES:
        raise ClipNameError(
            f"`{normalized}` is a reserved subcommand name. Pick another clip name."
        )
    return normalized, display[:MAX_CLIP_NAME_LEN]


def _fts_quote(query: str) -> str:
    escaped = query.replace('"', '""')
    return f'"{escaped}"'


@dataclass(frozen=True)
class GuildClipSettings:
    guild_id: int
    storage_quota_bytes: int = DEFAULT_STORAGE_QUOTA_BYTES
    max_clips: int = DEFAULT_MAX_CLIPS
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES
    max_clip_bytes: int = DEFAULT_MAX_CLIP_BYTES
    allow_private_source: bool = False
    allow_nsfw_clips: bool = True
    creator_can_delete: bool = True
    mod_role_ids: tuple[int, ...] = ()
    user_cooldown_secs: int = DEFAULT_USER_COOLDOWN_SECS
    channel_burst_limit: int = DEFAULT_CHANNEL_BURST_LIMIT
    mod_log_channel_id: int | None = None
    updated_at: int = 0


@dataclass(frozen=True)
class MediaBlobRecord:
    sha256: str
    storage_key: str
    mime_type: str
    byte_size: int
    width: int | None = None
    height: int | None = None
    duration_ms: int | None = None
    ref_count: int = 0
    is_banned: bool = False
    ban_reason: str | None = None
    created_at: int = 0
    updated_at: int = 0


@dataclass(frozen=True)
class NewClipAttachment:
    sha256: str
    storage_key: str
    mime_type: str
    byte_size: int
    original_filename: str
    source_kind: str
    description: str | None = None
    is_spoiler: bool = False
    width: int | None = None
    height: int | None = None
    duration_ms: int | None = None


@dataclass(frozen=True)
class ClipAttachmentRecord:
    id: str
    clip_id: str
    position: int
    blob_sha256: str
    storage_key: str
    mime_type: str
    byte_size: int
    original_filename: str
    description: str | None
    is_spoiler: bool
    source_kind: str
    width: int | None = None
    height: int | None = None
    duration_ms: int | None = None


@dataclass(frozen=True)
class ClipRecord:
    id: str
    guild_id: int
    canonical_name: str
    display_name: str
    content_text: str | None
    source_guild_id: int
    source_channel_id: int
    source_message_id: int
    source_author_id: int
    source_created_at: int | None
    source_is_nsfw: bool
    source_is_private: bool
    source_was_forwarded: bool
    created_by_user_id: int
    created_at: int
    updated_by_user_id: int
    updated_at: int
    use_count: int
    last_used_at: int | None
    deleted_at: int | None
    deleted_by_user_id: int | None
    delete_reason: str | None
    aliases: tuple[str, ...] = ()
    attachments: tuple[ClipAttachmentRecord, ...] = ()

    @property
    def total_bytes(self) -> int:
        return sum(a.byte_size for a in self.attachments)


@dataclass(frozen=True)
class ClipSearchHit:
    clip_id: str
    canonical_name: str
    display_name: str
    matched_name: str
    is_alias: bool
    content_preview: str
    attachment_count: int
    has_video: bool
    has_image: bool
    source_is_nsfw: bool
    use_count: int
    created_at: int


@dataclass(frozen=True)
class GuildClipStats:
    guild_id: int
    active_clips: int
    soft_deleted_clips: int
    logical_bytes: int
    unique_blob_bytes: int
    total_uses: int
    settings: GuildClipSettings


@dataclass(frozen=True)
class ClipAuditRecord:
    id: int
    guild_id: int
    clip_id: str | None
    actor_user_id: int
    action: str
    metadata: dict[str, object]
    created_at: int


class ClipStorage(Database):
    """SQLite mixin for shared guild clips, aliases, media blobs, and audit logs."""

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
            guild_id=int(row[0]),
            storage_quota_bytes=int(row[1]),
            max_clips=int(row[2]),
            max_file_bytes=int(row[3]),
            max_clip_bytes=int(row[4]),
            allow_private_source=bool(row[5]),
            allow_nsfw_clips=bool(row[6]),
            creator_can_delete=bool(row[7]),
            mod_role_ids=roles,
            user_cooldown_secs=int(row[9]),
            channel_burst_limit=int(row[10]),
            mod_log_channel_id=None if row[11] is None else int(row[11]),
            updated_at=int(row[12]),
        )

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
        mod_log_channel_id: int | object | None = _UNSET,
        now: int | None = None,
    ) -> GuildClipSettings:
        ts = int(time.time()) if now is None else now
        current = self.get_clip_settings(guild_id)
        updated = GuildClipSettings(
            guild_id=guild_id,
            storage_quota_bytes=(
                current.storage_quota_bytes
                if storage_quota_bytes is None
                else storage_quota_bytes
            ),
            max_clips=current.max_clips if max_clips is None else max_clips,
            max_file_bytes=(
                current.max_file_bytes if max_file_bytes is None else max_file_bytes
            ),
            max_clip_bytes=(
                current.max_clip_bytes if max_clip_bytes is None else max_clip_bytes
            ),
            allow_private_source=(
                current.allow_private_source
                if allow_private_source is None
                else allow_private_source
            ),
            allow_nsfw_clips=(
                current.allow_nsfw_clips
                if allow_nsfw_clips is None
                else allow_nsfw_clips
            ),
            creator_can_delete=(
                current.creator_can_delete
                if creator_can_delete is None
                else creator_can_delete
            ),
            mod_role_ids=(
                current.mod_role_ids if mod_role_ids is None else mod_role_ids
            ),
            user_cooldown_secs=(
                current.user_cooldown_secs
                if user_cooldown_secs is None
                else user_cooldown_secs
            ),
            channel_burst_limit=(
                current.channel_burst_limit
                if channel_burst_limit is None
                else channel_burst_limit
            ),
            mod_log_channel_id=(
                current.mod_log_channel_id
                if mod_log_channel_id is _UNSET
                else (
                    None if mod_log_channel_id is None else int(mod_log_channel_id)  # type: ignore[arg-type]
                )
            ),
            updated_at=ts,
        )
        with self.db:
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
            byte_size=int(row[3]),
            width=None if row[4] is None else int(row[4]),
            height=None if row[5] is None else int(row[5]),
            duration_ms=None if row[6] is None else int(row[6]),
            ref_count=int(row[7]),
            is_banned=bool(row[8]),
            ban_reason=None if row[9] is None else str(row[9]),
            created_at=int(row[10]),
            updated_at=int(row[11]),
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
            active_clips=int(active_row[0]) if active_row else 0,
            soft_deleted_clips=int(deleted_row[0]) if deleted_row else 0,
            logical_bytes=int(logical_row[0]) if logical_row else 0,
            unique_blob_bytes=int(unique_row[0]) if unique_row else 0,
            total_uses=int(active_row[1]) if active_row else 0,
            settings=settings,
        )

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
            (clip_id, int(row[0]), names_text, str(row[2] or "")),
        ).close()

    def _load_clip_by_row(self, row: sqlite3.Row | tuple[object, ...]) -> ClipRecord:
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
                position=int(a[2]),
                blob_sha256=str(a[3]),
                storage_key=str(a[4]),
                mime_type=str(a[5]),
                byte_size=int(a[6]),
                original_filename=str(a[7]),
                description=None if a[8] is None else str(a[8]),
                is_spoiler=bool(a[9]),
                source_kind=str(a[10]),
                width=None if a[11] is None else int(a[11]),
                height=None if a[12] is None else int(a[12]),
                duration_ms=None if a[13] is None else int(a[13]),
            )
            for a in att_rows
        )
        return ClipRecord(
            id=clip_id,
            guild_id=int(row[1]),  # type: ignore[arg-type]
            canonical_name=str(row[2]),
            display_name=str(row[3]),
            content_text=None if row[4] is None else str(row[4]),
            source_guild_id=int(row[5]),  # type: ignore[arg-type]
            source_channel_id=int(row[6]),  # type: ignore[arg-type]
            source_message_id=int(row[7]),  # type: ignore[arg-type]
            source_author_id=int(row[8]),  # type: ignore[arg-type]
            source_created_at=None if row[9] is None else int(row[9]),  # type: ignore[arg-type]
            source_is_nsfw=bool(row[10]),
            source_is_private=bool(row[11]),
            source_was_forwarded=bool(row[12]),
            created_by_user_id=int(row[13]),  # type: ignore[arg-type]
            created_at=int(row[14]),  # type: ignore[arg-type]
            updated_by_user_id=int(row[15]),  # type: ignore[arg-type]
            updated_at=int(row[16]),  # type: ignore[arg-type]
            use_count=int(row[17]),  # type: ignore[arg-type]
            last_used_at=None if row[18] is None else int(row[18]),  # type: ignore[arg-type]
            deleted_at=None if row[19] is None else int(row[19]),  # type: ignore[arg-type]
            deleted_by_user_id=None if row[20] is None else int(row[20]),  # type: ignore[arg-type]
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

        parsed_aliases: list[tuple[str, str]] = []
        seen_names = {normalized}
        for raw_alias in extra_aliases or []:
            if not raw_alias.strip():
                continue
            a_norm, a_disp = normalize_clip_name(raw_alias)
            if a_norm in seen_names:
                continue
            seen_names.add(a_norm)
            parsed_aliases.append((a_norm, a_disp))
        if len(parsed_aliases) > MAX_ALIASES_PER_CLIP:
            raise ClipNameError(
                f"A clip can have at most {MAX_ALIASES_PER_CLIP} aliases."
            )

        ts = int(time.time()) if now is None else now
        settings = self.get_clip_settings(guild_id)
        incoming_bytes = sum(a.byte_size for a in attachments)
        if incoming_bytes > settings.max_clip_bytes:
            raise ClipQuotaError(
                f"Clip media total ({incoming_bytes // (1024 * 1024)} MiB) exceeds "
                f"per-clip limit ({settings.max_clip_bytes // (1024 * 1024)} MiB)."
            )

        with self.db:
            for att in attachments:
                banned, reason = self.is_blob_banned(att.sha256)
                if banned:
                    suffix = f" ({reason})" if reason else ""
                    raise BannedMediaError(
                        f"This media file is blocked from being clipped{suffix}."
                    )

            existing_name_row = self.db.execute(
                """
                SELECT clip_id, is_canonical
                FROM clip_names
                WHERE guild_id = ? AND normalized_name = ? AND deleted_at IS NULL
                """,
                (guild_id, normalized),
            ).fetchone()

            if existing_name_row is not None and not overwrite:
                raise ClipConflictError(
                    f"A clip or alias named `{normalized}` already exists. "
                    "Choose another name or pass `--overwrite`."
                )

            replacing_clip_id: str | None = None
            old_clip_bytes = 0
            if existing_name_row is not None:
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
                old_clip_bytes = int(old_bytes_row[0]) if old_bytes_row else 0

            # Quota & max clips check
            count_row = self.db.execute(
                "SELECT COUNT(*) FROM clips WHERE guild_id = ? AND deleted_at IS NULL",
                (guild_id,),
            ).fetchone()
            active_count = int(count_row[0]) if count_row else 0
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
            current_bytes = int(used_row[0]) if used_row else 0
            projected_bytes = current_bytes - old_clip_bytes + incoming_bytes
            if projected_bytes > settings.storage_quota_bytes:
                avail_mib = max(
                    0.0,
                    (settings.storage_quota_bytes - (current_bytes - old_clip_bytes))
                    / (1024 * 1024),
                )
                raise ClipQuotaError(
                    "Server clip storage quota exceeded "
                    f"({avail_mib:.1f} MiB remaining)."
                )

            # Check alias collisions before mutating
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

            # Upsert new blobs (with ref_count increment)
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

            if replacing_clip_id is not None:
                clip_id = replacing_clip_id
                prev_att_rows = self.db.execute(
                    "SELECT blob_sha256 FROM clip_attachments WHERE clip_id = ?",
                    (clip_id,),
                ).fetchall()
                self.db.execute(
                    "DELETE FROM clip_attachments WHERE clip_id = ?", (clip_id,)
                ).close()
                for (old_sha,) in prev_att_rows:
                    self.db.execute(
                        """
                        UPDATE media_blobs
                        SET ref_count = MAX(0, ref_count - 1), updated_at = ?
                        WHERE sha256 = ?
                        """,
                        (ts, str(old_sha)),
                    ).close()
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
                        clean_text,
                        source_channel_id,
                        source_message_id,
                        source_author_id,
                        source_created_at,
                        int(source_is_nsfw),
                        int(source_is_private),
                        int(source_was_forwarded),
                        actor_user_id,
                        ts,
                        clip_id,
                    ),
                ).close()
                action = "overwrite"
            else:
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
                        guild_id,
                        normalized,
                        display,
                        clean_text,
                        source_guild_id,
                        source_channel_id,
                        source_message_id,
                        source_author_id,
                        source_created_at,
                        int(source_is_nsfw),
                        int(source_is_private),
                        int(source_was_forwarded),
                        actor_user_id,
                        ts,
                        actor_user_id,
                        ts,
                    ),
                ).close()
                self.db.execute(
                    """
                    INSERT INTO clip_names (
                        id, guild_id, clip_id, normalized_name, display_name,
                        is_canonical, created_by_user_id, created_at
                    ) VALUES (?, ?, ?, ?, ?, 1, ?, ?)
                    """,
                    (
                        str(uuid.uuid4()),
                        guild_id,
                        clip_id,
                        normalized,
                        display,
                        actor_user_id,
                        ts,
                    ),
                ).close()
                action = "save"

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
                    self.db.execute(
                        """
                        INSERT INTO clip_names (
                            id, guild_id, clip_id, normalized_name, display_name,
                            is_canonical, created_by_user_id, created_at
                        ) VALUES (?, ?, ?, ?, ?, 0, ?, ?)
                        """,
                        (
                            str(uuid.uuid4()),
                            guild_id,
                            clip_id,
                            a_norm,
                            a_disp,
                            actor_user_id,
                            ts,
                        ),
                    ).close()

            self._sync_clip_fts(clip_id)
            self._write_clip_audit(
                guild_id=guild_id,
                clip_id=clip_id,
                actor_user_id=actor_user_id,
                action=action,
                metadata={
                    "name": normalized,
                    "source_channel_id": source_channel_id,
                    "source_message_id": source_message_id,
                    "attachments": len(attachments),
                    "total_bytes": incoming_bytes,
                    "nsfw": source_is_nsfw,
                },
                now=ts,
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

        def _row_to_hit(
            r: tuple[object, ...],
            *,
            matched_name: str | None = None,
            is_alias: bool = False,
        ) -> ClipSearchHit:
            cid = str(r[0])
            canonical = str(r[1])
            display = str(r[2])
            text = str(r[3] or "").strip().replace("\n", " ")
            preview = text[:80] + ("…" if len(text) > 80 else "") if text else ""
            att_count = int(r[4])  # type: ignore[arg-type]
            has_video = bool(r[5])
            has_image = bool(r[6])
            is_nsfw = bool(r[7])
            uses = int(r[8])  # type: ignore[arg-type]
            created = int(r[9])  # type: ignore[arg-type]
            return ClipSearchHit(
                clip_id=cid,
                canonical_name=canonical,
                display_name=display,
                matched_name=matched_name or display,
                is_alias=is_alias,
                content_preview=preview,
                attachment_count=att_count,
                has_video=has_video,
                has_image=has_image,
                source_is_nsfw=is_nsfw,
                use_count=uses,
                created_at=created,
            )

        base_select = """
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

        if not cleaned:
            order_sql = {
                "popular": (
                    "c.use_count DESC, c.last_used_at DESC, c.canonical_name ASC"
                ),
                "recent": "c.created_at DESC, c.canonical_name ASC",
                "alpha": "c.canonical_name ASC",
            }.get(sort, "c.use_count DESC, c.canonical_name ASC")
            rows = self.db.execute(
                f"""
                {base_select}
                FROM clips c
                WHERE c.guild_id = ? AND c.deleted_at IS NULL {nsfw_filter}
                ORDER BY {order_sql}
                LIMIT ?
                """,
                (guild_id, limit),
            ).fetchall()
            return [_row_to_hit(r) for r in rows]

        needle = unicodedata.normalize("NFKC", cleaned).casefold()
        like_prefix = f"{needle}%"
        like_sub = f"%{needle}%"

        # 1. Exact & prefix matches on canonical names and aliases
        hits: list[ClipSearchHit] = []
        seen_ids: set[str] = set()
        name_rows = self.db.execute(
            f"""
            {base_select}, cn.display_name, cn.is_canonical,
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
                _row_to_hit(
                    r[:10],
                    matched_name=str(r[10]),
                    is_alias=not bool(r[11]),
                )
            )
            if len(hits) >= limit:
                return hits

        # 2. FTS5 trigram match across names & text content (requires >= 3 chars)
        if len(needle) >= 3:
            fts_rows = self.db.execute(
                f"""
                {base_select}
                FROM clips_fts f
                JOIN clips c ON c.id = f.clip_id
                WHERE f.guild_id = ? AND c.deleted_at IS NULL {nsfw_filter}
                  AND clips_fts MATCH ?
                ORDER BY bm25(clips_fts), c.use_count DESC
                LIMIT ?
                """,
                (guild_id, _fts_quote(needle), limit),
            ).fetchall()
            for r in fts_rows:
                cid = str(r[0])
                if cid in seen_ids:
                    continue
                seen_ids.add(cid)
                hits.append(_row_to_hit(r))
                if len(hits) >= limit:
                    return hits
        else:
            text_rows = self.db.execute(
                f"""
                {base_select}
                FROM clips c
                WHERE c.guild_id = ? AND c.deleted_at IS NULL {nsfw_filter}
                  AND lower(coalesce(c.content_text, '')) LIKE ?
                ORDER BY c.use_count DESC, c.canonical_name ASC
                LIMIT ?
                """,
                (guild_id, like_sub, limit),
            ).fetchall()
            for r in text_rows:
                cid = str(r[0])
                if cid in seen_ids:
                    continue
                seen_ids.add(cid)
                hits.append(_row_to_hit(r))
                if len(hits) >= limit:
                    return hits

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
            self.db.execute(
                """
                INSERT INTO clip_names (
                    id, guild_id, clip_id, normalized_name, display_name,
                    is_canonical, created_by_user_id, created_at
                ) VALUES (?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    guild_id,
                    clip.id,
                    a_norm,
                    a_disp,
                    actor_user_id,
                    ts,
                ),
            ).close()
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
            if keep_old_alias:
                self.db.execute(
                    """
                    UPDATE clip_names
                    SET is_canonical = 0
                    WHERE clip_id = ? AND is_canonical = 1 AND deleted_at IS NULL
                    """,
                    (clip.id,),
                ).close()
            else:
                self.db.execute(
                    """
                    UPDATE clip_names
                    SET deleted_at = ?
                    WHERE clip_id = ? AND is_canonical = 1 AND deleted_at IS NULL
                    """,
                    (ts, clip.id),
                ).close()
            self.db.execute(
                """
                INSERT INTO clip_names (
                    id, guild_id, clip_id, normalized_name, display_name,
                    is_canonical, created_by_user_id, created_at
                ) VALUES (?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    guild_id,
                    clip.id,
                    new_norm,
                    new_disp,
                    actor_user_id,
                    ts,
                ),
            ).close()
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
        content_text: str | object | None = _UNSET,
        source_is_nsfw: bool | None = None,
        now: int | None = None,
    ) -> ClipRecord:
        clip = self.get_clip(guild_id, name)
        if clip is None:
            raise ClipNotFoundError(f"No clip named `{name}` exists.")
        new_text: str | None = (
            clip.content_text
            if content_text is _UNSET
            else (
                str(content_text).strip()
                if content_text is not None and str(content_text).strip()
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
                    "text_updated": content_text is not _UNSET,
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
            self.db.execute(
                """
                INSERT INTO clip_names (
                    id, guild_id, clip_id, normalized_name, display_name,
                    is_canonical, created_by_user_id, created_at
                ) VALUES (?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    guild_id,
                    clip_id,
                    canonical,
                    display,
                    actor_user_id,
                    ts,
                ),
            ).close()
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

        ts = int(time.time()) if now is None else now
        keys_to_delete: list[str] = []
        with self.db:
            self.db.execute(
                "DELETE FROM clips_fts WHERE clip_id = ?", (clip.id,)
            ).close()
            self.db.execute(
                "DELETE FROM clip_names WHERE clip_id = ?", (clip.id,)
            ).close()
            self.db.execute(
                "DELETE FROM clip_attachments WHERE clip_id = ?", (clip.id,)
            ).close()
            self.db.execute("DELETE FROM clips WHERE id = ?", (clip.id,)).close()

            for att in clip.attachments:
                self.db.execute(
                    """
                    UPDATE media_blobs
                    SET ref_count = MAX(0, ref_count - 1), updated_at = ?
                    WHERE sha256 = ?
                    """,
                    (ts, att.blob_sha256),
                ).close()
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
                if blob_row is not None and int(blob_row[1]) == 0:
                    keys_to_delete.append(str(blob_row[0]))
                    if not bool(blob_row[2]):
                        self.db.execute(
                            "DELETE FROM media_blobs WHERE sha256 = ?",
                            (att.blob_sha256,),
                        ).close()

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
                self.db.execute(
                    "DELETE FROM clips_fts WHERE clip_id = ?", (clip_id,)
                ).close()
                self.db.execute(
                    "DELETE FROM clip_names WHERE clip_id = ?", (clip_id,)
                ).close()
                self.db.execute(
                    "DELETE FROM clip_attachments WHERE clip_id = ?", (clip_id,)
                ).close()
                self.db.execute("DELETE FROM clips WHERE id = ?", (clip_id,)).close()
                for (sha,) in att_rows:
                    self.db.execute(
                        """
                        UPDATE media_blobs
                        SET ref_count = MAX(0, ref_count - 1), updated_at = ?
                        WHERE sha256 = ?
                        """,
                        (ts, str(sha)),
                    ).close()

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
                    id=int(r[0]),
                    guild_id=int(r[1]),
                    clip_id=None if r[2] is None else str(r[2]),
                    actor_user_id=int(r[3]),
                    action=str(r[4]),
                    metadata=meta,
                    created_at=int(r[6]),
                )
            )
        return results
