"""Data models, exceptions, constants, and name normalization for clip storage."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

DEFAULT_STORAGE_QUOTA_BYTES = 1024 * 1024 * 1024
DEFAULT_MAX_CLIPS = 1000
DEFAULT_MAX_FILE_BYTES = 20 * 1024 * 1024
DEFAULT_MAX_CLIP_BYTES = 50 * 1024 * 1024
DEFAULT_USER_COOLDOWN_SECS = 3
DEFAULT_CHANNEL_BURST_LIMIT = 3
MAX_ATTACHMENTS_PER_CLIP = 10
MAX_ALIASES_PER_CLIP = 5
MAX_CLIP_NAME_LEN = 32
SOFT_DELETE_RETENTION_DAYS = 30
ORPHAN_BLOB_GRACE_SECS = 3600


def _wordset(block: str) -> frozenset[str]:
    return frozenset(block.split())


RESERVED_CLIP_NAMES: frozenset[str] = _wordset(
    """
    save add create play list ls search find info show alias aliases edit rename
    overwrite delete del rm remove purge restore stats quota settings config
    audit help
    """
)

_WHITESPACE_RE = re.compile(r"\s+")
_DASH_RUN_RE = re.compile(r"-{2,}")


class UnsetType:
    """Sentinel type distinguishing omitted keyword arguments from ``None``."""


UNSET = UnsetType()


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


def fts_quote(query: str) -> str:
    escaped = query.replace('"', '""')
    return f'"{escaped}"'


def as_int(value: object) -> int:
    if isinstance(value, (int, str, bytes, bytearray)):
        return int(value)
    raise TypeError(f"Expected integer-like value, got {type(value).__name__}")


def opt_int(value: object) -> int | None:
    return None if value is None else as_int(value)


@dataclass(frozen=True, slots=True)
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


@dataclass(frozen=True, slots=True)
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


@dataclass(frozen=True, slots=True)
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


@dataclass(frozen=True, slots=True)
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


@dataclass(frozen=True, slots=True)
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


@dataclass(frozen=True, slots=True)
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


@dataclass(frozen=True, slots=True)
class GuildClipStats:
    guild_id: int
    active_clips: int
    soft_deleted_clips: int
    logical_bytes: int
    unique_blob_bytes: int
    total_uses: int
    settings: GuildClipSettings


@dataclass(frozen=True, slots=True)
class ClipAuditRecord:
    id: int
    guild_id: int
    clip_id: str | None
    actor_user_id: int
    action: str
    metadata: dict[str, object]
    created_at: int
