"""Shared server clips cog: capture past messages, durable replay, RBAC, and UX."""

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, override
from urllib.parse import urlparse
from weakref import WeakValueDictionary

import discord
from discord.ext import commands

from friendbot import ui
from friendbot.clips_media import (
    DISCORD_MEDIA_HOSTS,
    GIF_EMBED_HOSTS,
    BlobStore,
    MediaDownloader,
    MediaError,
    build_blob_store,
    sanitize_filename,
)
from friendbot.limits import can_post
from friendbot.storage import Store
from friendbot.storage_clips import (
    DEFAULT_MAX_FILE_BYTES,
    MAX_ATTACHMENTS_PER_CLIP,
    ClipRecord,
    ClipStorageError,
    GuildClipSettings,
    NewClipAttachment,
    normalize_clip_name,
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


def is_channel_nsfw(channel: Any) -> bool:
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


def is_channel_private(channel: Any, guild: Any) -> bool:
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


def user_can_read_channel(channel: Any, member: Any) -> bool:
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


def is_clip_admin(member: Any, guild: Any) -> bool:
    if member is None or guild is None:
        return False
    if getattr(guild, "owner_id", None) == getattr(member, "id", None):
        return True
    perms = getattr(member, "guild_permissions", None)
    return bool(
        getattr(perms, "administrator", False) or getattr(perms, "manage_guild", False)
    )


def is_clip_mod(member: Any, guild: Any, settings: GuildClipSettings) -> bool:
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
    member: Any,
    guild: Any,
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


def _sticker_media_url(sticker: Any) -> tuple[str, str] | None:
    fmt = getattr(sticker, "format", None)
    sticker_id = getattr(sticker, "id", None)
    if sticker_id is None:
        return None
    if fmt == discord.StickerFormatType.lottie:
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


def extract_message_payload(message: Any) -> ExtractedMessagePayload:
    """Extract text, attachments, eligible stickers, and Tenor/Giphy gifv embeds."""
    target = message
    was_forwarded = False

    raw_content = str(getattr(target, "content", "") or "")
    attachments = list(getattr(target, "attachments", ()) or ())
    stickers = list(getattr(target, "stickers", ()) or ())
    embeds = list(getattr(target, "embeds", ()) or ())

    # Unwrap Discord forwarded messages (message_snapshots) when outer payload is empty
    snapshots = list(getattr(target, "message_snapshots", ()) or ())
    if not (raw_content.strip() or attachments or stickers or embeds) and snapshots:
        snap = snapshots[0]
        inner = getattr(snap, "message", snap)
        raw_content = str(getattr(inner, "content", "") or "")
        attachments = list(getattr(inner, "attachments", ()) or ())
        stickers = list(getattr(inner, "stickers", ()) or ())
        embeds = list(getattr(inner, "embeds", ()) or ())
        was_forwarded = True

    sources: list[ExtractedMediaSource] = []
    skipped_lottie = 0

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
                allowed_hosts=DISCORD_MEDIA_HOSTS,
                declared_size=int(size) if isinstance(size, int) else None,
                description=str(desc) if desc else None,
                is_spoiler=spoiler,
            )
        )

    for sticker in stickers:
        fmt = getattr(sticker, "format", None)
        if fmt == discord.StickerFormatType.lottie:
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
                allowed_hosts=DISCORD_MEDIA_HOSTS,
                description=str(getattr(sticker, "name", "") or "") or None,
            )
        )

    # Archive allowlisted Tenor / Giphy gifv embeds so they don't rot
    extracted_gif_embed = False
    for emb in embeds:
        emb_type = str(getattr(emb, "type", "") or "").lower()
        video = getattr(emb, "video", None)
        thumb = getattr(emb, "thumbnail", None)
        candidate_url = ""
        if emb_type == "gifv" and video is not None and getattr(video, "url", None):
            candidate_url = str(video.url)
        elif emb_type in ("gifv", "image") and thumb is not None:
            cand = str(getattr(thumb, "url", "") or "")
            host = (urlparse(cand).hostname or "").lower()
            if host in GIF_EMBED_HOSTS:
                candidate_url = cand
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
        extracted_gif_embed = True

    cleaned_text: str | None = raw_content.strip() or None
    if (
        extracted_gif_embed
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

        user_burst_cutoff = now_ts - USER_RECALL_BURST_WINDOW_S
        for ukey in list(self._user_recalls):
            kept = [t for t in self._user_recalls[ukey] if t >= user_burst_cutoff]
            if kept:
                self._user_recalls[ukey] = kept
            else:
                self._user_recalls.pop(ukey, None)

        ch_burst_cutoff = now_ts - CHANNEL_BURST_WINDOW_S
        for cid in list(self._channel_recalls):
            kept = [t for t in self._channel_recalls[cid] if t >= ch_burst_cutoff]
            if kept:
                self._channel_recalls[cid] = kept
            else:
                self._channel_recalls.pop(cid, None)

        save_cutoff = now_ts - 86400.0
        for ukey in list(self._user_saves):
            kept = [t for t in self._user_saves[ukey] if t >= save_cutoff]
            if kept:
                self._user_saves[ukey] = kept
            else:
                self._user_saves.pop(ukey, None)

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


def _fmt_bytes(n: int) -> str:
    if n >= 1024 * 1024 * 1024:
        return f"{n / (1024 * 1024 * 1024):.2f} GiB"
    if n >= 1024 * 1024:
        return f"{n / (1024 * 1024):.2f} MiB"
    if n >= 1024:
        return f"{n / 1024:.1f} KiB"
    return f"{n} B"


def _guild_upload_limit(guild: Any, interaction: Any = None) -> int:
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

    def __init__(self, cog: Clips, target_message: discord.Message) -> None:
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


class Clips(commands.Cog):
    """Save past server messages (text, images, GIFs, videos) and replay durably."""

    def __init__(
        self,
        bot: commands.Bot,
        store: Store,
        *,
        blob_store: BlobStore | None = None,
        downloader: MediaDownloader | None = None,
        rate_limiter: ClipRateLimiter | None = None,
    ) -> None:
        self.bot = bot
        self.store = store
        self.blob_store: BlobStore = (
            blob_store if blob_store is not None else build_blob_store(store.path)
        )
        self.downloader: MediaDownloader = (
            downloader if downloader is not None else MediaDownloader(self.blob_store)
        )
        self.rate_limiter: ClipRateLimiter = (
            rate_limiter if rate_limiter is not None else ClipRateLimiter()
        )
        self._save_locks: WeakValueDictionary[tuple[int, str], asyncio.Lock] = (
            WeakValueDictionary()
        )

    def _lock_for(self, guild_id: int, normalized_name: str) -> asyncio.Lock:
        key = (guild_id, normalized_name)
        lock = self._save_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._save_locks[key] = lock
        return lock

    async def shutdown(self) -> None:
        await self.downloader.close()
        await self.blob_store.close()

    @override
    async def cog_unload(self) -> None:
        await self.shutdown()

    async def sweep_expired_blobs(self, now: int | None = None) -> int:
        """Prune expired soft-deleted clips and delete unreferenced blobs."""
        keys = self.store.prune_expired_clips(now=now)
        for key in keys:
            with contextlib.suppress(Exception):
                await self.blob_store.delete(key)
        return len(keys)

    def _resolve_guild_channel(self, guild: Any, channel_id: int) -> Any:
        getter = getattr(guild, "get_channel_or_thread", None)
        if callable(getter):
            ch = getter(channel_id)
            if ch is not None:
                return ch
        getter2 = getattr(guild, "get_channel", None)
        if callable(getter2):
            return getter2(channel_id)
        return None

    async def _fetch_target_message(
        self,
        *,
        guild: Any,
        member: Any,
        target: MessageTarget,
    ) -> Any:
        if target.guild_id != guild.id:
            raise ClipPermissionError(
                "Cross-server clipping is disabled. "
                "Only messages from this server can be clipped."
            )
        channel = self._resolve_guild_channel(guild, target.channel_id)
        if channel is None:
            fetch_ch: Any = getattr(guild, "fetch_channel", None)
            if fetch_ch is not None:
                try:
                    channel = await fetch_ch(target.channel_id)
                except (discord.NotFound, discord.Forbidden, discord.HTTPException):
                    channel = None
        if channel is None:
            raise ClipPermissionError("Could not find that channel in this server.")
        if getattr(getattr(channel, "guild", None), "id", guild.id) != guild.id:
            raise ClipPermissionError(
                "Cross-server clipping is disabled. "
                "Only messages from this server can be clipped."
            )
        if not user_can_read_channel(channel, member):
            raise ClipPermissionError(
                "You do not have permission to view messages in that channel."
            )
        try:
            return await channel.fetch_message(target.message_id)
        except discord.NotFound as exc:
            raise ClipStorageError("That source message no longer exists.") from exc
        except discord.Forbidden as exc:
            raise ClipPermissionError(
                "I don't have permission to read that channel's message history."
            ) from exc
        except discord.HTTPException as exc:
            raise ClipStorageError(f"Failed to fetch target message ({exc}).") from exc

    async def ingest_and_save_message(
        self,
        *,
        guild: Any,
        member: Any,
        source_message: Any,
        raw_name: str,
        overwrite: bool = False,
        extra_aliases: list[str] | None = None,
        interaction: Any = None,
    ) -> tuple[ClipRecord, int]:
        source_guild = getattr(source_message, "guild", None)
        if source_guild is not None and getattr(source_guild, "id", None) != guild.id:
            raise ClipPermissionError(
                "Cross-server clipping is disabled. "
                "Only messages from this server can be clipped."
            )

        source_channel = getattr(source_message, "channel", None)
        if not user_can_read_channel(source_channel, member):
            raise ClipPermissionError(
                "You do not have permission to view messages in that channel."
            )

        settings = self.store.get_clip_settings(guild.id)
        source_private = is_channel_private(source_channel, guild)
        if source_private and not settings.allow_private_source:
            raise ClipPermissionError(
                "Clipping messages from private channels is disabled in this server "
                "to prevent leaks into public channels."
            )

        source_nsfw = is_channel_nsfw(source_channel)
        if source_nsfw and not settings.allow_nsfw_clips:
            raise ClipPermissionError(
                "Saving clips from age-restricted (NSFW) channels is disabled here."
            )

        normalized, _ = normalize_clip_name(raw_name)
        self.rate_limiter.check_and_record_save(guild_id=guild.id, user_id=member.id)

        lock = self._lock_for(guild.id, normalized)
        async with lock:
            existing = self.store.get_clip(guild.id, normalized)
            if existing is not None:
                if not overwrite:
                    raise ClipStorageError(
                        f"A clip or alias named `{normalized}` already exists. "
                        "Use another name or pass `--overwrite`."
                    )
                if not can_modify_clip(existing, member, guild, settings):
                    raise ClipPermissionError(
                        f"Only `{existing.display_name}`'s creator or a mod "
                        "can overwrite it."
                    )

            payload = extract_message_payload(source_message)
            if payload.content_text is None and not payload.media_sources:
                if payload.skipped_lottie_stickers:
                    raise ClipStorageError(
                        "Lottie animated stickers aren't supported yet — pick "
                        "a message with text, images, GIFs, videos, or PNG stickers."
                    )
                raise ClipStorageError(
                    "That message has no text or supported media to clip."
                )

            effective_file_cap = min(
                settings.max_file_bytes,
                _guild_upload_limit(guild, interaction),
            )
            ingested_attachments: list[NewClipAttachment] = []
            dedup_count = 0
            total_media_bytes = 0

            for src in payload.media_sources:
                if (
                    src.declared_size is not None
                    and src.declared_size > effective_file_cap
                ):
                    raise MediaError(
                        f"`{src.original_filename}` ({_fmt_bytes(src.declared_size)}) "
                        "exceeds this server's "
                        f"{_fmt_bytes(effective_file_cap)} replay cap."
                    )
                blob = await self.downloader.ingest_url(
                    src.url,
                    max_bytes=effective_file_cap,
                    allowed_hosts=src.allowed_hosts,
                )
                total_media_bytes += blob.byte_size
                if total_media_bytes > settings.max_clip_bytes:
                    raise MediaError(
                        "Combined clip media exceeds "
                        f"{_fmt_bytes(settings.max_clip_bytes)}."
                    )
                if blob.deduplicated:
                    dedup_count += 1
                safe_name = sanitize_filename(
                    src.original_filename,
                    blob.mime_type,
                    is_spoiler=src.is_spoiler,
                )
                ingested_attachments.append(
                    NewClipAttachment(
                        sha256=blob.sha256,
                        storage_key=blob.storage_key,
                        mime_type=blob.mime_type,
                        byte_size=blob.byte_size,
                        original_filename=safe_name,
                        source_kind=src.source_kind,
                        description=src.description,
                        is_spoiler=src.is_spoiler,
                        width=blob.width,
                        height=blob.height,
                    )
                )

            created_dt = getattr(source_message, "created_at", None)
            source_ts = int(created_dt.timestamp()) if created_dt is not None else None
            author = getattr(source_message, "author", None)
            source_author_id = int(getattr(author, "id", 0))
            source_channel_id = int(getattr(source_channel, "id", 0))
            source_message_id = int(getattr(source_message, "id", 0))

            clip = self.store.save_clip(
                guild_id=guild.id,
                raw_name=raw_name,
                content_text=payload.content_text,
                attachments=ingested_attachments,
                source_guild_id=guild.id,
                source_channel_id=source_channel_id,
                source_message_id=source_message_id,
                source_author_id=source_author_id,
                source_created_at=source_ts,
                source_is_nsfw=source_nsfw,
                source_is_private=source_private,
                source_was_forwarded=payload.was_forwarded,
                actor_user_id=member.id,
                overwrite=overwrite,
                extra_aliases=extra_aliases,
            )
            return clip, dedup_count

    def format_saved_summary(self, clip: ClipRecord, *, dedup_count: int = 0) -> str:
        bits = [f"📎 Saved clip **`{clip.display_name}`**"]
        details: list[str] = []
        if clip.attachments:
            details.append(
                f"{len(clip.attachments)} file(s), {_fmt_bytes(clip.total_bytes)}"
            )
            if dedup_count:
                details.append(f"{dedup_count} deduped")
        if clip.content_text:
            details.append(f"{len(clip.content_text)} chars")
        if clip.source_is_nsfw:
            details.append("NSFW-only")
        if clip.aliases:
            details.append("aliases: " + ", ".join(f"`{a}`" for a in clip.aliases))
        if details:
            bits.append(f"({', '.join(details)})")
        bits.append(
            f"\nRecall anytime with `?c {clip.canonical_name}` "
            f"or `/c {clip.canonical_name}`."
        )
        return " ".join(bits[:2]) + bits[2]

    async def replay_clip_to_channel(
        self,
        *,
        guild: Any,
        channel: Any,
        member: Any,
        raw_name: str,
        sender: Callable[..., Any],
        interaction: Any = None,
    ) -> ClipRecord:
        settings = self.store.get_clip_settings(guild.id)
        clip = self.store.get_clip(guild.id, raw_name)
        if clip is None:
            suggestions = self.store.autocomplete_clips(
                guild.id,
                raw_name,
                include_nsfw=is_channel_nsfw(channel),
                limit=3,
            )
            if suggestions:
                hint = ", ".join(f"`{s.canonical_name}`" for s in suggestions)
                raise ClipStorageError(
                    f"No clip named `{raw_name}` found. Did you mean {hint}?"
                )
            raise ClipStorageError(
                f"No clip named `{raw_name}` found. Try `?clip list`."
            )

        if clip.source_is_nsfw and not is_channel_nsfw(channel):
            raise ClipPermissionError(
                "This clip came from an age-restricted (NSFW) channel and can only "
                "be replayed inside an NSFW channel."
            )

        if clip.source_is_private and not settings.allow_private_source:
            raise ClipPermissionError(
                "This clip originated in a private channel and cannot be replayed here."
            )
        if (
            clip.source_is_private
            and getattr(channel, "id", None) != clip.source_channel_id
            and not is_channel_private(channel, guild)
        ):
            raise ClipPermissionError(
                "Private-channel clips cannot be replayed into public channels."
            )

        self.rate_limiter.check_and_record_recall(
            guild_id=guild.id,
            channel_id=int(getattr(channel, "id", 0)),
            user_id=int(getattr(member, "id", 0)),
            user_cooldown_secs=settings.user_cooldown_secs,
            channel_burst_limit=settings.channel_burst_limit,
        )

        upload_limit = _guild_upload_limit(guild, interaction)
        files: list[discord.File] = []
        for att in clip.attachments:
            if att.byte_size > upload_limit:
                raise MediaError(
                    f"`{att.original_filename}` ({_fmt_bytes(att.byte_size)}) exceeds "
                    f"this channel's current upload limit ({_fmt_bytes(upload_limit)})."
                )
            data = await self.blob_store.read_bytes(att.storage_key)
            files.append(
                discord.File(
                    io.BytesIO(data),
                    filename=att.original_filename,
                    spoiler=att.is_spoiler,
                    description=att.description,
                )
            )

        send_kwargs: dict[str, Any] = {
            "allowed_mentions": discord.AllowedMentions.none(),
        }
        if files:
            send_kwargs["files"] = files

        if clip.content_text:
            if len(clip.content_text) <= MAX_CONTENT_LEN:
                send_kwargs["content"] = clip.content_text
            else:
                send_kwargs["embed"] = discord.Embed(
                    description=clip.content_text[:MAX_EMBED_DESC_LEN],
                    colour=ui.FRIENDS,
                )

        await sender(**send_kwargs)
        self.store.record_clip_use(guild.id, clip.id)
        return clip

    def build_info_card(self, clip: ClipRecord) -> ui.Card:
        jump = (
            f"https://discord.com/channels/{clip.source_guild_id}/"
            f"{clip.source_channel_id}/{clip.source_message_id}"
        )
        lines = [
            f"📎 **Clip `{clip.display_name}`** (`{clip.canonical_name}`)",
            f"• **Original author:** <@{clip.source_author_id}>",
            f"• **Source:** <#{clip.source_channel_id}> ([jump link]({jump}))",
            f"• **Saved by:** <@{clip.created_by_user_id}> (<t:{clip.created_at}:R>)",
            f"• **Replays:** {clip.use_count}",
        ]
        if clip.aliases:
            lines.append("• **Aliases:** " + ", ".join(f"`{a}`" for a in clip.aliases))
        flags: list[str] = []
        if clip.source_is_nsfw:
            flags.append("🔞 NSFW")
        if clip.source_is_private:
            flags.append("🔒 Private")
        if clip.source_was_forwarded:
            flags.append("↪️ Forwarded")
        if flags:
            lines.append("• **Flags:** " + " · ".join(flags))
        if clip.content_text:
            snippet = clip.content_text.replace("\n", " ")[:160]
            if len(clip.content_text) > 160:
                snippet += "…"
            lines.append(f"• **Text:** {snippet}")
        if clip.attachments:
            att_lines = [
                f"  {a.position + 1}. `{a.original_filename}` ({a.mime_type}, "
                f"{_fmt_bytes(a.byte_size)}, `sha256:{a.blob_sha256[:10]}`)"
                for a in clip.attachments
            ]
            media_hdr = (
                f"• **Media ({len(clip.attachments)}, "
                f"{_fmt_bytes(clip.total_bytes)}):**\n"
            )
            lines.append(media_hdr + "\n".join(att_lines))
        lines.append(f"-# Clip ID: `{clip.id}`")
        return ui.card("\n".join(lines), ui.FRIENDS)

    def build_list_card(
        self,
        *,
        guild_id: int,
        channel: Any,
        query: str = "",
        sort: str = "popular",
    ) -> ui.Card:
        hits = self.store.search_clips(
            guild_id,
            query,
            include_nsfw=is_channel_nsfw(channel),
            sort=sort,
            limit=50,
        )
        header = (
            f"📎 **Clips matching `{query}`** ({len(hits)})"
            if query.strip()
            else f"📎 **Server Clips** ({len(hits)})"
        )
        if not hits:
            msg = (
                f"{header}\nNo clips found. Reply to any message with "
                "`?clip save <name>` or right-click → **Apps → Save as Clip**."
            )
            return ui.card(msg, ui.FRIENDS)

        pages: list[str] = []
        for chunk in ui.chunks(hits, 10):
            lines = [header]
            for h in chunk:
                badges: list[str] = []
                if h.has_video:
                    badges.append("🎬")
                elif h.has_image:
                    badges.append("🖼")
                if h.attachment_count > 1:
                    badges.append(f"x{h.attachment_count}")
                if h.source_is_nsfw:
                    badges.append("🔞")
                badge_str = f" {''.join(badges)}" if badges else ""
                alias_str = f" *(via `{h.matched_name}`)*" if h.is_alias else ""
                preview = f" — {h.content_preview}" if h.content_preview else ""
                lines.append(
                    f"• `?c {h.canonical_name}`{alias_str}{badge_str} "
                    f"· **{h.use_count}** uses{preview}"
                )
            pages.append("\n".join(lines))
        return ui.Card(pages, ui.FRIENDS)

    def build_stats_card(self, guild_id: int) -> ui.Card:
        stats = self.store.get_guild_clip_stats(guild_id)
        pct = (
            (stats.logical_bytes / stats.settings.storage_quota_bytes) * 100.0
            if stats.settings.storage_quota_bytes > 0
            else 0.0
        )
        lines = [
            "📊 **Clip Storage & Usage**",
            f"• **Active clips:** {stats.active_clips} / {stats.settings.max_clips}",
            f"• **Soft-deleted (restorable ≤30d):** {stats.soft_deleted_clips}",
            f"• **Storage used:** {_fmt_bytes(stats.logical_bytes)} / "
            f"{_fmt_bytes(stats.settings.storage_quota_bytes)} ({pct:.1f}%)",
            f"• **Unique deduplicated blobs:** {_fmt_bytes(stats.unique_blob_bytes)}",
            f"• **Total replays:** {stats.total_uses}",
            f"• **Policies:** private source=`{stats.settings.allow_private_source}`, "
            f"nsfw=`{stats.settings.allow_nsfw_clips}`, "
            f"creator_delete=`{stats.settings.creator_can_delete}`, "
            f"cooldown=`{stats.settings.user_cooldown_secs}s`",
        ]
        return ui.card("\n".join(lines), ui.FRIENDS)

    async def open_save_modal_from_context_menu(
        self, interaction: discord.Interaction, message: discord.Message
    ) -> None:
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
        await interaction.response.send_modal(SaveClipModal(self, message))

    # ── Prefix Commands ──────────────────────────────────────────────

    @commands.command(
        name="c",
        brief="Replay a saved server clip.",
        help=(
            "Replay a saved server clip by name or alias: `?c laugh`. "
            "Use `?clip save <name>` (replying to a message) or right-click → "
            "Apps → Save as Clip to save new ones."
        ),
    )
    @commands.guild_only()
    async def recall_short(
        self, ctx: commands.Context[commands.Bot], *, name: str
    ) -> None:
        if ctx.guild is None:
            return
        try:
            await self.replay_clip_to_channel(
                guild=ctx.guild,
                channel=ctx.channel,
                member=ctx.author,
                raw_name=name,
                sender=ctx.send,
            )
        except (
            ClipPermissionError,
            ClipRateLimitError,
            ClipStorageError,
            MediaError,
        ) as exc:
            await ui.show(ctx, ui.card(str(exc), ui.FRIENDS))

    @commands.group(
        name="clip",
        invoke_without_command=True,
        brief="Save, search, manage, and replay shared server clips.",
        help=(
            "Manage shared server clips.\n"
            "- Replay: `?c <name>` or `?clip <name>`\n"
            "- Save: reply with `?clip save <name>` or "
            "`?clip save <name> <link_or_id>`\n"
            "- Manage: `?clip list [query]`, `?clip info <name>`, "
            "`?clip alias add <alias> <target>`, `?clip rename <old> <new>`, "
            "`?clip edit <name> …`, `?clip delete <name>`, `?clip stats`\n"
            "- Tip: Right-click (or long-press) any message → "
            "**Apps → Save as Clip**."
        ),
    )
    @commands.guild_only()
    async def clip_group(
        self, ctx: commands.Context[commands.Bot], *, name: str = ""
    ) -> None:
        if ctx.guild is None:
            return
        cleaned = name.strip()
        if not cleaned:
            await ui.show(ctx, self.build_stats_card(ctx.guild.id))
            return
        await self.recall_short(ctx, name=cleaned)

    @clip_group.command(
        name="save",
        usage="<name> [link_or_id] [--overwrite]",
        help=(
            "Save a past message as a durable clip. Reply to a message with "
            "`?clip save <name>` or pass a message link/ID: "
            "`?clip save <name> <message_link_or_id> [--overwrite]`."
        ),
    )
    @commands.guild_only()
    async def clip_save(
        self, ctx: commands.Context[commands.Bot], name: str, *, rest: str = ""
    ) -> None:
        if ctx.guild is None:
            return
        tokens = rest.split()
        overwrite = False
        target_token = ""
        for tok in tokens:
            if tok.casefold() in {"--overwrite", "--force", "-f"}:
                overwrite = True
            elif not target_token:
                target_token = tok

        target: MessageTarget | None = None
        if target_token:
            target = parse_message_target(
                target_token,
                current_guild_id=ctx.guild.id,
                current_channel_id=ctx.channel.id,
            )
            if target is None:
                await ui.show(
                    ctx,
                    ui.card(
                        "Invalid message link or ID. Reply to a message with "
                        "`?clip save <name>`, or pass a valid Discord message link/ID.",
                        ui.FRIENDS,
                    ),
                )
                return
        elif (
            ctx.message.reference is not None
            and ctx.message.reference.message_id is not None
        ):
            ref = ctx.message.reference
            ref_msg_id = ref.message_id
            assert ref_msg_id is not None
            target = MessageTarget(
                guild_id=ref.guild_id or ctx.guild.id,
                channel_id=ref.channel_id,
                message_id=ref_msg_id,
            )
        else:
            await ui.show(
                ctx,
                ui.card(
                    "Reply to the message you want to clip with `?clip save <name>`, "
                    "pass a message link/ID (`?clip save <name> <link>`), "
                    "or right-click the message → **Apps → Save as Clip**.",
                    ui.FRIENDS,
                ),
            )
            return

        try:
            source_msg = await self._fetch_target_message(
                guild=ctx.guild, member=ctx.author, target=target
            )
            clip, dedup = await self.ingest_and_save_message(
                guild=ctx.guild,
                member=ctx.author,
                source_message=source_msg,
                raw_name=name,
                overwrite=overwrite,
            )
        except (
            ClipPermissionError,
            ClipRateLimitError,
            ClipStorageError,
            MediaError,
        ) as exc:
            await ui.show(ctx, ui.card(str(exc), ui.FRIENDS))
            return

        await ui.show(
            ctx, ui.card(self.format_saved_summary(clip, dedup_count=dedup), ui.FRIENDS)
        )

    @clip_group.command(
        name="list",
        aliases=["search", "ls", "find"],
        help="List or search saved server clips: `?clip list [query]`.",
    )
    @commands.guild_only()
    async def clip_list(
        self, ctx: commands.Context[commands.Bot], *, query: str = ""
    ) -> None:
        if ctx.guild is None:
            return
        await ui.show(
            ctx,
            self.build_list_card(
                guild_id=ctx.guild.id, channel=ctx.channel, query=query
            ),
        )

    @clip_group.command(
        name="info",
        aliases=["show"],
        help="Show provenance, attachments, aliases, and usage stats for a clip.",
    )
    @commands.guild_only()
    async def clip_info(
        self, ctx: commands.Context[commands.Bot], *, name: str
    ) -> None:
        if ctx.guild is None:
            return
        clip = self.store.get_clip(ctx.guild.id, name)
        if clip is None:
            await ui.show(ctx, ui.card(f"No clip named `{name}` exists.", ui.FRIENDS))
            return
        if clip.source_is_nsfw and not is_channel_nsfw(ctx.channel):
            await ui.show(
                ctx,
                ui.card(
                    "That clip is marked NSFW — view its info in an "
                    "age-restricted channel.",
                    ui.FRIENDS,
                ),
            )
            return
        await ui.show(ctx, self.build_info_card(clip))

    @clip_group.command(
        name="alias",
        usage="<add|remove> <alias> [target]",
        help=(
            "Add or remove a clip alias: `?clip alias add <alias> <target>`, "
            "`?clip alias remove <alias>`, or `?clip alias <alias> <target>`."
        ),
    )
    @commands.guild_only()
    async def clip_alias(
        self, ctx: commands.Context[commands.Bot], action_or_alias: str, *args: str
    ) -> None:
        if ctx.guild is None:
            return
        settings = self.store.get_clip_settings(ctx.guild.id)
        low = action_or_alias.casefold()
        try:
            if low in {"remove", "rm", "del", "delete"}:
                if not args:
                    raise ClipStorageError("Usage: `?clip alias remove <alias>`")
                alias_name = args[0]
                existing = self.store.get_clip(ctx.guild.id, alias_name)
                if existing is not None and not can_modify_clip(
                    existing, ctx.author, ctx.guild, settings
                ):
                    raise ClipPermissionError(
                        "Only the clip creator or a moderator can remove aliases."
                    )
                clip, removed = self.store.remove_clip_alias(
                    ctx.guild.id, alias_name, actor_user_id=ctx.author.id
                )
                msg = f"Removed alias `{removed}` from clip `{clip.display_name}`."
            else:
                if low == "add":
                    if len(args) < 2:
                        raise ClipStorageError(
                            "Usage: `?clip alias add <alias> <target_clip>`"
                        )
                    alias_name, target_name = args[0], args[1]
                else:
                    if not args:
                        raise ClipStorageError(
                            "Usage: `?clip alias <alias> <target_clip>`"
                        )
                    alias_name, target_name = action_or_alias, args[0]

                existing = self.store.get_clip(ctx.guild.id, target_name)
                if existing is not None and not can_modify_clip(
                    existing, ctx.author, ctx.guild, settings
                ):
                    raise ClipPermissionError(
                        "Only the clip creator or a moderator can add aliases."
                    )
                clip, added = self.store.add_clip_alias(
                    ctx.guild.id, target_name, alias_name, actor_user_id=ctx.author.id
                )
                msg = f"Added alias `{added}` → `{clip.display_name}`."
        except (ClipPermissionError, ClipStorageError) as exc:
            await ui.show(ctx, ui.card(str(exc), ui.FRIENDS))
            return
        await ui.show(ctx, ui.card(msg, ui.FRIENDS))

    @clip_group.command(
        name="rename",
        help="Rename a clip: `?clip rename <old_name> <new_name> [--keep-alias]`.",
    )
    @commands.guild_only()
    async def clip_rename(
        self,
        ctx: commands.Context[commands.Bot],
        old_name: str,
        new_name: str,
        *,
        flags: str = "",
    ) -> None:
        if ctx.guild is None:
            return
        settings = self.store.get_clip_settings(ctx.guild.id)
        existing = self.store.get_clip(ctx.guild.id, old_name)
        if existing is None:
            await ui.show(
                ctx, ui.card(f"No clip named `{old_name}` exists.", ui.FRIENDS)
            )
            return
        if not can_modify_clip(existing, ctx.author, ctx.guild, settings):
            await ui.show(
                ctx,
                ui.card(
                    "Only the clip creator or a moderator can rename this clip.",
                    ui.FRIENDS,
                ),
            )
            return
        keep_old = "--keep-alias" in flags.casefold().split()
        try:
            updated = self.store.rename_clip(
                ctx.guild.id,
                old_name,
                new_name,
                actor_user_id=ctx.author.id,
                keep_old_alias=keep_old,
            )
        except ClipStorageError as exc:
            await ui.show(ctx, ui.card(str(exc), ui.FRIENDS))
            return
        suffix = f" (kept `{existing.canonical_name}` as an alias)" if keep_old else ""
        await ui.show(
            ctx,
            ui.card(
                f"Renamed `{existing.display_name}` → "
                f"**`{updated.display_name}`**{suffix}.",
                ui.FRIENDS,
            ),
        )

    @clip_group.command(
        name="edit",
        usage="<name> <--nsfw on|off | --caption text>",
        help=(
            "Edit a clip's caption or NSFW flag: "
            "`?clip edit <name> --nsfw on|off` or `?clip edit <name> --caption <text>`."
        ),
    )
    @commands.guild_only()
    async def clip_edit(
        self, ctx: commands.Context[commands.Bot], name: str, *, spec: str
    ) -> None:
        if ctx.guild is None:
            return
        settings = self.store.get_clip_settings(ctx.guild.id)
        existing = self.store.get_clip(ctx.guild.id, name)
        if existing is None:
            await ui.show(ctx, ui.card(f"No clip named `{name}` exists.", ui.FRIENDS))
            return
        if not can_modify_clip(existing, ctx.author, ctx.guild, settings):
            await ui.show(
                ctx,
                ui.card(
                    "Only the clip creator or a moderator can edit this clip.",
                    ui.FRIENDS,
                ),
            )
            return

        stripped = spec.strip()
        if stripped.lower().startswith("--nsfw "):
            val = stripped[7:].strip().casefold()
            if val not in {"on", "off", "true", "false"}:
                await ui.show(
                    ctx, ui.card("Use `--nsfw on` or `--nsfw off`.", ui.FRIENDS)
                )
                return
            want_nsfw = val in {"on", "true"}
            if (
                not want_nsfw
                and existing.source_is_nsfw
                and not is_clip_mod(ctx.author, ctx.guild, settings)
            ):
                await ui.show(
                    ctx,
                    ui.card(
                        "Only a moderator can clear the NSFW flag on a clip.",
                        ui.FRIENDS,
                    ),
                )
                return
            updated = self.store.edit_clip_metadata(
                ctx.guild.id,
                name,
                actor_user_id=ctx.author.id,
                source_is_nsfw=want_nsfw,
            )
            await ui.show(
                ctx,
                ui.card(
                    f"Updated `{updated.display_name}` NSFW flag to "
                    f"`{updated.source_is_nsfw}`.",
                    ui.FRIENDS,
                ),
            )
            return

        if stripped.lower().startswith("--caption"):
            caption = stripped[9:].strip()
            try:
                updated = self.store.edit_clip_metadata(
                    ctx.guild.id,
                    name,
                    actor_user_id=ctx.author.id,
                    content_text=caption or None,
                )
            except ClipStorageError as exc:
                await ui.show(ctx, ui.card(str(exc), ui.FRIENDS))
                return
            await ui.show(
                ctx,
                ui.card(f"Updated caption for `{updated.display_name}`.", ui.FRIENDS),
            )
            return

        await ui.show(
            ctx,
            ui.card(
                "Usage: `?clip edit <name> --nsfw on|off` or "
                "`?clip edit <name> --caption <text>`.",
                ui.FRIENDS,
            ),
        )

    @clip_group.command(
        name="delete",
        aliases=["del", "rm", "remove"],
        help="Soft-delete a clip (creator or mod; restorable by mods for 30 days).",
    )
    @commands.guild_only()
    async def clip_delete(
        self, ctx: commands.Context[commands.Bot], name: str, *, reason: str = ""
    ) -> None:
        if ctx.guild is None:
            return
        settings = self.store.get_clip_settings(ctx.guild.id)
        existing = self.store.get_clip(ctx.guild.id, name)
        if existing is None:
            await ui.show(ctx, ui.card(f"No clip named `{name}` exists.", ui.FRIENDS))
            return
        if not can_modify_clip(
            existing, ctx.author, ctx.guild, settings, for_delete=True
        ):
            await ui.show(
                ctx,
                ui.card("You don't have permission to delete this clip.", ui.FRIENDS),
            )
            return
        deleted = self.store.soft_delete_clip(
            ctx.guild.id, name, actor_user_id=ctx.author.id, reason=reason.strip()
        )
        await ui.show(
            ctx,
            ui.card(
                f"🗑️ Deleted clip `{deleted.display_name}` "
                f"(mods can restore within 30 days via `?clip restore {deleted.id}`).",
                ui.FRIENDS,
            ),
        )

    @clip_group.command(
        name="restore",
        usage="<name_or_id>",
        help="Restore a soft-deleted clip within 30 days (moderators only).",
    )
    @commands.guild_only()
    async def clip_restore(
        self, ctx: commands.Context[commands.Bot], *, identifier: str
    ) -> None:
        if ctx.guild is None:
            return
        settings = self.store.get_clip_settings(ctx.guild.id)
        if not is_clip_mod(ctx.author, ctx.guild, settings):
            await ui.show(
                ctx,
                ui.card("Only moderators can restore deleted clips.", ui.FRIENDS),
            )
            return
        try:
            restored = self.store.restore_clip(
                ctx.guild.id, identifier, actor_user_id=ctx.author.id
            )
        except ClipStorageError as exc:
            await ui.show(ctx, ui.card(str(exc), ui.FRIENDS))
            return
        await ui.show(
            ctx,
            ui.card(f"♻️ Restored clip **`{restored.display_name}`**.", ui.FRIENDS),
        )

    @clip_group.command(
        name="purge",
        usage="<name_or_id> [--ban-media]",
        help=(
            "Permanently purge a clip and unreferenced media immediately "
            "(moderators only; pass `--ban-media` to block the media hash)."
        ),
    )
    @commands.guild_only()
    async def clip_purge(
        self, ctx: commands.Context[commands.Bot], identifier: str, *, rest: str = ""
    ) -> None:
        if ctx.guild is None:
            return
        settings = self.store.get_clip_settings(ctx.guild.id)
        if not is_clip_mod(ctx.author, ctx.guild, settings):
            await ui.show(
                ctx, ui.card("Only moderators can hard-purge clips.", ui.FRIENDS)
            )
            return
        tokens = rest.split()
        ban_media = any(t.casefold() == "--ban-media" for t in tokens)
        if ban_media and not is_clip_admin(ctx.author, ctx.guild):
            await ui.show(
                ctx,
                ui.card(
                    "Only server admins can ban media hashes (`--ban-media`).",
                    ui.FRIENDS,
                ),
            )
            return
        reason = " ".join(t for t in tokens if t.casefold() != "--ban-media").strip()
        try:
            purged, keys = self.store.hard_purge_clip(
                ctx.guild.id,
                identifier,
                actor_user_id=ctx.author.id,
                reason=reason,
                ban_media=ban_media,
            )
        except ClipStorageError as exc:
            await ui.show(ctx, ui.card(str(exc), ui.FRIENDS))
            return
        for key in keys:
            with contextlib.suppress(Exception):
                await self.blob_store.delete(key)
        extra = " + media hash banned" if ban_media else ""
        await ui.show(
            ctx,
            ui.card(
                f"🔥 Hard-purged clip `{purged.display_name}` "
                f"({len(keys)} blob(s) deleted{extra}).",
                ui.FRIENDS,
            ),
        )

    @clip_group.command(
        name="stats",
        aliases=["quota"],
        help="Show this server's clip count, storage quota usage, and policies.",
    )
    @commands.guild_only()
    async def clip_stats(self, ctx: commands.Context[commands.Bot]) -> None:
        if ctx.guild is None:
            return
        await ui.show(ctx, self.build_stats_card(ctx.guild.id))

    @clip_group.command(
        name="settings",
        aliases=["config"],
        help=(
            "Configure clip policies (admins only): "
            "`?clip settings allow_private on|off`, `allow_nsfw on|off`, "
            "`creator_delete on|off`, `cooldown <secs>`, "
            "`quota_mb <MiB>`, `max_clips <n>`."
        ),
    )
    @commands.guild_only()
    async def clip_settings(
        self,
        ctx: commands.Context[commands.Bot],
        key: str = "",
        value: str = "",
    ) -> None:
        if ctx.guild is None:
            return
        if not is_clip_admin(ctx.author, ctx.guild):
            await ui.show(
                ctx,
                ui.card("Only server admins can change clip settings.", ui.FRIENDS),
            )
            return
        if not key:
            await ui.show(ctx, self.build_stats_card(ctx.guild.id))
            return
        k = key.strip().casefold()
        v = value.strip().casefold()
        kwargs: dict[str, Any] = {}
        if k in {"allow_private", "allow_private_source"} and v in {"on", "off"}:
            kwargs["allow_private_source"] = v == "on"
        elif k in {"allow_nsfw", "allow_nsfw_clips"} and v in {"on", "off"}:
            kwargs["allow_nsfw_clips"] = v == "on"
        elif k in {"creator_delete", "creator_can_delete"} and v in {"on", "off"}:
            kwargs["creator_can_delete"] = v == "on"
        elif k in {"cooldown", "user_cooldown_secs"} and v.isdigit():
            secs = int(v)
            if not (0 <= secs <= 120):
                await ui.show(
                    ctx, ui.card("Cooldown must be between 0 and 120s.", ui.FRIENDS)
                )
                return
            kwargs["user_cooldown_secs"] = secs
        elif k in {"quota_mb", "quota"} and v.isdigit():
            mb = int(v)
            if not (50 <= mb <= 10240):
                await ui.show(
                    ctx,
                    ui.card("Quota must be between 50 MiB and 10240 MiB.", ui.FRIENDS),
                )
                return
            kwargs["storage_quota_bytes"] = mb * 1024 * 1024
        elif k == "max_clips" and v.isdigit():
            mc = int(v)
            if not (10 <= mc <= 10000):
                await ui.show(
                    ctx, ui.card("max_clips must be between 10 and 10000.", ui.FRIENDS)
                )
                return
            kwargs["max_clips"] = mc
        else:
            await ui.show(
                ctx,
                ui.card(
                    "Unknown setting or value. Supported keys: `allow_private on|off`, "
                    "`allow_nsfw on|off`, `creator_delete on|off`, `cooldown <0-120>`, "
                    "`quota_mb <50-10240>`, `max_clips <10-10000>`.",
                    ui.FRIENDS,
                ),
            )
            return

        self.store.update_clip_settings(
            ctx.guild.id, actor_user_id=ctx.author.id, **kwargs
        )
        await ui.show(ctx, self.build_stats_card(ctx.guild.id))
