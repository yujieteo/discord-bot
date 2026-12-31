"""Clip payload extraction, permission helpers, rate limiting, and save modal."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, override
from urllib.parse import urlparse

import discord

from friendbot import ui
from friendbot.clips_media import (
    DISCORD_MEDIA_HOSTS,
    GIF_EMBED_HOSTS,
    MediaError,
)
from friendbot.limits import can_post
from friendbot.storage_clips import (
    DEFAULT_MAX_FILE_BYTES,
    MAX_ATTACHMENTS_PER_CLIP,
    ClipRecord,
    ClipStorageError,
    GuildClipSettings,
)

log = logging.getLogger(__name__)

_MESSAGE_LINK_RE = re.compile(
    r"^https?://(?:(?:ptb|canary)\.)?discord(?:app)?\.com/channels/(\d+)/(\d+)/(\d+)/?$"
)
_SNOWFLAKE_RE = re.compile(r"^\d{17,22}$")
_GIF_PAGE_URL_RE = re.compile(
    r"^https?://(?:www\.)?(?:tenor\.com/view/\S+|giphy\.com/gifs/\S+|media\.tenor\.com/\S+|media\d*\.giphy\.com/\S+)$",
    re.IGNORECASE,
)

USER_RECALL_BURST_MAX = 5
USER_RECALL_BURST_WINDOW_S = 30.0
CHANNEL_BURST_WINDOW_S = 10.0
USER_SAVE_MINUTE_MAX = 5
USER_SAVE_DAY_MAX = 30
MAX_CONTENT_LEN = 2000
MAX_EMBED_DESC_LEN = 4096


class ClipPermissionError(Exception):
    """Raised when guild, channel, NSFW, private, or RBAC checks fail."""


class ClipRateLimitError(Exception):
    """Raised when user or channel clip rate limits are exceeded."""

    def __init__(self, retry_after: float, message: str) -> None:
        self.retry_after = max(1.0, retry_after)
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class MessageTarget:
    guild_id: int
    channel_id: int
    message_id: int


@dataclass(frozen=True, slots=True)
class ExtractedMediaSource:
    url: str
    original_filename: str
    source_kind: str
    allowed_hosts: frozenset[str]
    declared_size: int | None = None
    description: str | None = None
    is_spoiler: bool = False


@dataclass(frozen=True, slots=True)
class ExtractedMessagePayload:
    content_text: str | None
    media_sources: tuple[ExtractedMediaSource, ...]
    was_forwarded: bool
    skipped_lottie_stickers: int = 0


class ClipSaveHandler(Protocol):
    async def ingest_and_save_message(
        self,
        *,
        guild: discord.Guild,
        member: discord.abc.User,
        source_message: discord.Message,
        raw_name: str,
        overwrite: bool = False,
        extra_aliases: list[str] | None = None,
        interaction: discord.Interaction | None = None,
    ) -> tuple[ClipRecord, int]: ...

    def format_saved_summary(
        self, clip: ClipRecord, *, dedup_count: int = 0
    ) -> str: ...


def parse_message_target(
    raw: str,
    *,
    current_guild_id: int,
    current_channel_id: int,
) -> MessageTarget | None:
    """Parse a Discord message jump URL or raw snowflake ID."""
    token = raw.strip().strip("<>")
    if not token:
        return None
    link_match = _MESSAGE_LINK_RE.fullmatch(token)
    if link_match is not None:
        return MessageTarget(
            guild_id=int(link_match.group(1)),
            channel_id=int(link_match.group(2)),
            message_id=int(link_match.group(3)),
        )
    if _SNOWFLAKE_RE.fullmatch(token):
        return MessageTarget(
            guild_id=current_guild_id,
            channel_id=current_channel_id,
            message_id=int(token),
        )
    return None


def is_channel_nsfw(channel: object) -> bool:
    """Return True if the channel (or its parent for threads) is age-restricted."""
    if channel is None:
        return False
    is_nsfw_fn = getattr(channel, "is_nsfw", None)
    if callable(is_nsfw_fn) and bool(is_nsfw_fn()):
        return True
    if bool(getattr(channel, "nsfw", False)):
        return True
    parent = getattr(channel, "parent", None)
    if parent is not None and parent is not channel:
        return is_channel_nsfw(parent)
    return False


def is_channel_private(channel: object, guild: object) -> bool:
    """Return True if @everyone lacks VIEW_CHANNEL on the channel/thread."""
    if channel is None or guild is None:
        return False
    ch_type = getattr(channel, "type", None)
    if ch_type == discord.ChannelType.private_thread:
        return True
    target = getattr(channel, "parent", None) or channel
    default_role = getattr(guild, "default_role", None)
    perms_for = getattr(target, "permissions_for", None)
    if default_role is None or not callable(perms_for):
        return False
    perms = perms_for(default_role)
    return not bool(getattr(perms, "view_channel", True))


def user_can_read_channel(channel: object, member: object) -> bool:
    """Verify the invoking user has VIEW_CHANNEL and READ_MESSAGE_HISTORY."""
    if channel is None or member is None:
        return False
    perms_for = getattr(channel, "permissions_for", None)
    if not callable(perms_for):
        return True
    perms = perms_for(member)
    return bool(getattr(perms, "view_channel", False)) and bool(
        getattr(perms, "read_message_history", False)
    )


def is_clip_admin(member: object, guild: object) -> bool:
    if member is None or guild is None:
        return False
    if getattr(guild, "owner_id", None) == getattr(member, "id", None):
        return True
    perms = getattr(member, "guild_permissions", None)
    return bool(
        getattr(perms, "administrator", False) or getattr(perms, "manage_guild", False)
    )


def is_clip_mod(member: object, guild: object, settings: GuildClipSettings) -> bool:
    if is_clip_admin(member, guild):
        return True
    perms = getattr(member, "guild_permissions", None)
    if bool(getattr(perms, "manage_messages", False)):
        return True
    if settings.mod_role_ids:
        role_ids = {getattr(r, "id", 0) for r in getattr(member, "roles", ())}
        if role_ids.intersection(settings.mod_role_ids):
            return True
    return False


def can_modify_clip(
    clip: ClipRecord,
    member: object,
    guild: object,
    settings: GuildClipSettings,
    *,
    for_delete: bool = False,
) -> bool:
    if is_clip_mod(member, guild, settings):
        return True
    is_creator = getattr(member, "id", None) == clip.created_by_user_id
    if not is_creator:
        return False
    return not (for_delete and not settings.creator_can_delete)


def _sticker_media_url(sticker: object) -> tuple[str, str] | None:
    fmt = getattr(sticker, "format", None)
    sticker_id = getattr(sticker, "id", None)
    if sticker_id is None or fmt == discord.StickerFormatType.lottie:
        return None
    if fmt == discord.StickerFormatType.gif:
        return (
            f"https://media.discordapp.net/stickers/{sticker_id}.gif",
            f"sticker_{sticker_id}.gif",
        )
    return (
        f"https://media.discordapp.net/stickers/{sticker_id}.png",
        f"sticker_{sticker_id}.png",
    )


def _unwrap_message_parts(
    message: object,
) -> tuple[str, list[object], list[object], list[object], bool]:
    raw_content = str(getattr(message, "content", "") or "")
    attachments: list[object] = list(getattr(message, "attachments", ()) or ())
    stickers: list[object] = list(getattr(message, "stickers", ()) or ())
    embeds: list[object] = list(getattr(message, "embeds", ()) or ())
    snapshots: list[object] = list(getattr(message, "message_snapshots", ()) or ())
    if not (raw_content.strip() or attachments or stickers or embeds) and snapshots:
        snap = snapshots[0]
        inner = getattr(snap, "message", snap)
        return (
            str(getattr(inner, "content", "") or ""),
            list(getattr(inner, "attachments", ()) or ()),
            list(getattr(inner, "stickers", ()) or ()),
            list(getattr(inner, "embeds", ()) or ()),
            True,
        )
    return raw_content, attachments, stickers, embeds, False


def _extract_attachment_sources(
    attachments: list[object],
    allowed_hosts: frozenset[str],
) -> list[ExtractedMediaSource]:
    sources: list[ExtractedMediaSource] = []
    for att in attachments:
        url = str(getattr(att, "url", "") or "")
        if not url:
            continue
        is_spoiler_fn = getattr(att, "is_spoiler", None)
        spoiler = bool(is_spoiler_fn()) if callable(is_spoiler_fn) else False
        fname = str(getattr(att, "filename", "attachment") or "attachment")
        if fname.startswith("SPOILER_"):
            spoiler = True
        desc = getattr(att, "description", None)
        size = getattr(att, "size", None)
        sources.append(
            ExtractedMediaSource(
                url=url,
                original_filename=fname,
                source_kind="attachment",
                allowed_hosts=allowed_hosts,
                declared_size=int(size) if isinstance(size, int) else None,
                description=str(desc) if desc else None,
                is_spoiler=spoiler,
            )
        )
    return sources


def _extract_sticker_sources(
    stickers: list[object],
    allowed_hosts: frozenset[str],
) -> tuple[list[ExtractedMediaSource], int]:
    sources: list[ExtractedMediaSource] = []
    skipped_lottie = 0
    for sticker in stickers:
        if getattr(sticker, "format", None) == discord.StickerFormatType.lottie:
            skipped_lottie += 1
            continue
        resolved = _sticker_media_url(sticker)
        if resolved is None:
            continue
        url, fname = resolved
        sources.append(
            ExtractedMediaSource(
                url=url,
                original_filename=fname,
                source_kind="sticker",
                allowed_hosts=allowed_hosts,
                description=str(getattr(sticker, "name", "") or "") or None,
            )
        )
    return sources, skipped_lottie


def _gif_embed_candidate_url(embed: object) -> str:
    emb_type = str(getattr(embed, "type", "") or "").lower()
    video = getattr(embed, "video", None)
    thumb = getattr(embed, "thumbnail", None)
    if emb_type == "gifv" and video is not None and getattr(video, "url", None):
        return str(video.url)
    if emb_type in ("gifv", "image") and thumb is not None:
        cand = str(getattr(thumb, "url", "") or "")
        host = (urlparse(cand).hostname or "").lower()
        if host in GIF_EMBED_HOSTS:
            return cand
    return ""


def _extract_gif_embed_sources(embeds: list[object]) -> list[ExtractedMediaSource]:
    sources: list[ExtractedMediaSource] = []
    for emb in embeds:
        candidate_url = _gif_embed_candidate_url(emb)
        if not candidate_url:
            continue
        host = (urlparse(candidate_url).hostname or "").lower()
        if host not in GIF_EMBED_HOSTS:
            continue
        ext = ".mp4" if candidate_url.lower().split("?")[0].endswith(".mp4") else ".gif"
        sources.append(
            ExtractedMediaSource(
                url=candidate_url,
                original_filename=f"clip_gif{ext}",
                source_kind="gif_embed",
                allowed_hosts=GIF_EMBED_HOSTS,
            )
        )
    return sources


def extract_message_payload(
    message: object,
    *,
    discord_media_hosts: frozenset[str] | None = None,
) -> ExtractedMessagePayload:
    """Extract text, attachments, eligible stickers, and Tenor/Giphy gifv embeds."""
    hosts = DISCORD_MEDIA_HOSTS if discord_media_hosts is None else discord_media_hosts
    raw_content, attachments, stickers, embeds, was_forwarded = _unwrap_message_parts(
        message
    )
    sources = _extract_attachment_sources(attachments, hosts)
    sticker_sources, skipped_lottie = _extract_sticker_sources(stickers, hosts)
    sources.extend(sticker_sources)
    gif_sources = _extract_gif_embed_sources(embeds)
    sources.extend(gif_sources)

    cleaned_text: str | None = raw_content.strip() or None
    if (
        gif_sources
        and cleaned_text is not None
        and _GIF_PAGE_URL_RE.fullmatch(cleaned_text)
    ):
        cleaned_text = None

    return ExtractedMessagePayload(
        content_text=cleaned_text,
        media_sources=tuple(sources[:MAX_ATTACHMENTS_PER_CLIP]),
        was_forwarded=was_forwarded,
        skipped_lottie_stickers=skipped_lottie,
    )


def _prune_window_dict[K](buckets: dict[K, list[float]], cutoff: float) -> None:
    for key in list(buckets):
        kept = [t for t in buckets[key] if t >= cutoff]
        if kept:
            buckets[key] = kept
        else:
            buckets.pop(key, None)


class ClipRateLimiter:
    """Multi-tier in-memory window limiter for clip recall and save abuse control."""

    _PRUNE_INTERVAL_S = 300.0
    _MAX_KEYS_BEFORE_PRUNE = 256
    _LAST_RECALL_TTL_S = 3600.0

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._user_last_recall: dict[tuple[int, int], float] = {}
        self._user_recalls: dict[tuple[int, int], list[float]] = {}
        self._channel_recalls: dict[int, list[float]] = {}
        self._user_saves: dict[tuple[int, int], list[float]] = {}
        self._last_prune: float = self._clock()

    def prune(self, now: float | None = None) -> None:
        now_ts = self._clock() if now is None else now
        self._last_prune = now_ts
        recall_cutoff = now_ts - self._LAST_RECALL_TTL_S
        for ukey in [
            k for k, ts in self._user_last_recall.items() if ts < recall_cutoff
        ]:
            self._user_last_recall.pop(ukey, None)

        _prune_window_dict(self._user_recalls, now_ts - USER_RECALL_BURST_WINDOW_S)
        _prune_window_dict(self._channel_recalls, now_ts - CHANNEL_BURST_WINDOW_S)
        _prune_window_dict(self._user_saves, now_ts - 86400.0)

    def _maybe_prune(self, now: float) -> None:
        if (
            now - self._last_prune >= self._PRUNE_INTERVAL_S
            or len(self._user_last_recall) > self._MAX_KEYS_BEFORE_PRUNE
            or len(self._user_recalls) > self._MAX_KEYS_BEFORE_PRUNE
            or len(self._channel_recalls) > self._MAX_KEYS_BEFORE_PRUNE
            or len(self._user_saves) > self._MAX_KEYS_BEFORE_PRUNE
        ):
            self.prune(now)

    def check_and_record_recall(
        self,
        *,
        guild_id: int,
        channel_id: int,
        user_id: int,
        user_cooldown_secs: int,
        channel_burst_limit: int,
    ) -> None:
        now = self._clock()
        self._maybe_prune(now)
        ukey = (guild_id, user_id)

        last = self._user_last_recall.get(ukey)
        if last is not None and user_cooldown_secs > 0:
            elapsed = now - last
            if elapsed < user_cooldown_secs:
                wait = user_cooldown_secs - elapsed
                raise ClipRateLimitError(
                    wait, f"Slow down — try again in {max(1, round(wait))}s."
                )

        recent_u = [
            t
            for t in self._user_recalls.get(ukey, [])
            if t >= now - USER_RECALL_BURST_WINDOW_S
        ]
        if len(recent_u) >= USER_RECALL_BURST_MAX:
            wait = recent_u[0] + USER_RECALL_BURST_WINDOW_S - now
            raise ClipRateLimitError(
                wait, f"Too many clips too fast — wait {max(1, round(wait))}s."
            )

        recent_c = [
            t
            for t in self._channel_recalls.get(channel_id, [])
            if t >= now - CHANNEL_BURST_WINDOW_S
        ]
        if len(recent_c) >= channel_burst_limit:
            wait = recent_c[0] + CHANNEL_BURST_WINDOW_S - now
            raise ClipRateLimitError(
                wait,
                "This channel is cooling down from clips — "
                f"wait {max(1, round(wait))}s.",
            )

        self._user_last_recall[ukey] = now
        recent_u.append(now)
        self._user_recalls[ukey] = recent_u
        recent_c.append(now)
        self._channel_recalls[channel_id] = recent_c

    def check_and_record_save(self, *, guild_id: int, user_id: int) -> None:
        now = self._clock()
        self._maybe_prune(now)
        ukey = (guild_id, user_id)
        day_recent = [t for t in self._user_saves.get(ukey, []) if t >= now - 86400.0]
        min_recent = [t for t in day_recent if t >= now - 60.0]
        if len(min_recent) >= USER_SAVE_MINUTE_MAX:
            wait = min_recent[0] + 60.0 - now
            raise ClipRateLimitError(
                wait,
                f"Save rate limit reached (5/min) — wait {max(1, round(wait))}s.",
            )
        if len(day_recent) >= USER_SAVE_DAY_MAX:
            wait = day_recent[0] + 86400.0 - now
            raise ClipRateLimitError(
                wait, "Daily clip save limit reached (30/day). Try again tomorrow."
            )
        day_recent.append(now)
        self._user_saves[ukey] = day_recent


def format_bytes(n: int) -> str:
    if n >= 1024 * 1024 * 1024:
        return f"{n / (1024 * 1024 * 1024):.2f} GiB"
    if n >= 1024 * 1024:
        return f"{n / (1024 * 1024):.2f} MiB"
    if n >= 1024:
        return f"{n / 1024:.1f} KiB"
    return f"{n} B"


def guild_upload_limit(guild: object, interaction: object = None) -> int:
    if interaction is not None:
        inter_limit = getattr(interaction, "attachment_size_limit", None)
        if isinstance(inter_limit, int) and inter_limit > 0:
            return inter_limit
    guild_limit = getattr(guild, "filesize_limit", None)
    if isinstance(guild_limit, int) and guild_limit > 0:
        return guild_limit
    return DEFAULT_MAX_FILE_BYTES


class SaveClipModal(discord.ui.Modal, title="Save as Clip"):
    """Modal opened by the 'Save as Clip' Message Context Menu."""

    clip_name: discord.ui.TextInput[SaveClipModal] = discord.ui.TextInput(
        label="Clip Name",
        placeholder="e.g. laugh, capy-fall, clutch",
        min_length=1,
        max_length=32,
        required=True,
    )
    aliases_input: discord.ui.TextInput[SaveClipModal] = discord.ui.TextInput(
        label="Aliases (optional, comma-separated)",
        placeholder="e.g. lol, lmao",
        max_length=120,
        required=False,
    )
    overwrite_input: discord.ui.TextInput[SaveClipModal] = discord.ui.TextInput(
        label="Overwrite existing clip? (yes/blank)",
        placeholder="Leave blank to keep existing clips safe",
        max_length=10,
        required=False,
    )

    def __init__(self, cog: ClipSaveHandler, target_message: discord.Message) -> None:
        super().__init__(timeout=300.0)
        self._cog = cog
        self._target_message = target_message

    @override
    async def on_submit(self, interaction: discord.Interaction) -> None:
        if interaction.guild is None:
            await interaction.response.send_message(
                "Clips only work inside a server.", ephemeral=True
            )
            return
        if not can_post(interaction.channel):
            await interaction.response.send_message(
                "Capyslop isn't enabled in this channel.", ephemeral=True
            )
            return
        try:
            await interaction.response.defer(ephemeral=True)
        except discord.HTTPException:
            return

        aliases = [
            part.strip() for part in self.aliases_input.value.split(",") if part.strip()
        ]
        overwrite = self.overwrite_input.value.strip().casefold() in {
            "y",
            "yes",
            "true",
            "1",
        }
        try:
            clip, dedup_count = await self._cog.ingest_and_save_message(
                guild=interaction.guild,
                member=interaction.user,
                source_message=self._target_message,
                raw_name=self.clip_name.value,
                overwrite=overwrite,
                extra_aliases=aliases,
                interaction=interaction,
            )
        except (
            ClipPermissionError,
            ClipRateLimitError,
            ClipStorageError,
            MediaError,
        ) as exc:
            await interaction.followup.send(
                str(exc), ephemeral=True, allowed_mentions=ui.NONE
            )
            return
        except Exception:
            log.exception("Unexpected error saving clip via modal")
            await interaction.followup.send(
                "Failed to save clip due to an unexpected error.",
                ephemeral=True,
                allowed_mentions=ui.NONE,
            )
            return

        summary = self._cog.format_saved_summary(clip, dedup_count=dedup_count)
        await interaction.followup.send(
            summary, ephemeral=True, allowed_mentions=ui.NONE
        )

    @override
    async def on_error(
        self, interaction: discord.Interaction, error: Exception, /
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            message="⚠️ Could not save that clip — try again.",
        )
