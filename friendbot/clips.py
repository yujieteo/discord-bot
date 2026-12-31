"""Shared server clips cog: capture past messages, durable replay, RBAC, and UX."""

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import override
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
from friendbot.clips_payload import (
    CHANNEL_BURST_WINDOW_S,
    MAX_CONTENT_LEN,
    MAX_EMBED_DESC_LEN,
    USER_RECALL_BURST_MAX,
    USER_RECALL_BURST_WINDOW_S,
    USER_SAVE_DAY_MAX,
    USER_SAVE_MINUTE_MAX,
    ClipPermissionError,
    ClipRateLimiter,
    ClipRateLimitError,
    ClipSaveHandler,
    ExtractedMediaSource,
    ExtractedMessagePayload,
    MessageTarget,
    SaveClipModal,
    can_modify_clip,
    extract_message_payload,
    format_bytes,
    guild_upload_limit,
    is_channel_nsfw,
    is_channel_private,
    is_clip_admin,
    is_clip_mod,
    parse_message_target,
    user_can_read_channel,
)
from friendbot.limits import can_post
from friendbot.storage import Store
from friendbot.storage_clips import (
    ClipRecord,
    ClipStorageError,
    GuildClipSettings,
    NewClipAttachment,
    normalize_clip_name,
)

log = logging.getLogger(__name__)

_fmt_bytes = format_bytes
_guild_upload_limit = guild_upload_limit

__all__ = [
    "CHANNEL_BURST_WINDOW_S",
    "DISCORD_MEDIA_HOSTS",
    "GIF_EMBED_HOSTS",
    "MAX_CONTENT_LEN",
    "MAX_EMBED_DESC_LEN",
    "USER_RECALL_BURST_MAX",
    "USER_RECALL_BURST_WINDOW_S",
    "USER_SAVE_DAY_MAX",
    "USER_SAVE_MINUTE_MAX",
    "ClipPermissionError",
    "ClipRateLimitError",
    "ClipRateLimiter",
    "ClipSaveHandler",
    "Clips",
    "ExtractedMediaSource",
    "ExtractedMessagePayload",
    "MessageTarget",
    "SaveClipModal",
    "can_modify_clip",
    "extract_message_payload",
    "format_bytes",
    "guild_upload_limit",
    "is_channel_nsfw",
    "is_channel_private",
    "is_clip_admin",
    "is_clip_mod",
    "parse_message_target",
    "user_can_read_channel",
]

_CLIP_ACTION_ERRORS = (
    ClipPermissionError,
    ClipRateLimitError,
    ClipStorageError,
    MediaError,
)


def _int_attr(obj: object, attr: str, default: int = 0) -> int:
    val = getattr(obj, attr, default)
    return int(val) if isinstance(val, int) else default


def _parse_save_args(
    ctx: commands.Context[commands.Bot], guild_id: int, rest: str
) -> tuple[MessageTarget | None, bool, str | None]:
    overwrite = False
    target_token = ""
    for tok in rest.split():
        if tok.casefold() in {"--overwrite", "--force", "-f"}:
            overwrite = True
        elif not target_token:
            target_token = tok

    if target_token:
        target = parse_message_target(
            target_token,
            current_guild_id=guild_id,
            current_channel_id=ctx.channel.id,
        )
        if target is None:
            return (
                None,
                overwrite,
                "Invalid message link or ID. Reply to a message with "
                "`?clip save <name>`, or pass a valid Discord message link/ID.",
            )
        return target, overwrite, None

    ref = ctx.message.reference
    if ref is not None and ref.message_id is not None:
        return (
            MessageTarget(
                guild_id=ref.guild_id or guild_id,
                channel_id=ref.channel_id,
                message_id=ref.message_id,
            ),
            overwrite,
            None,
        )
    return (
        None,
        overwrite,
        "Reply to the message you want to clip with `?clip save <name>`, "
        "pass a message link/ID (`?clip save <name> <link>`), "
        "or right-click the message → **Apps → Save as Clip**.",
    )


_INT_SETTINGS: dict[str, tuple[str, int, int, int, str]] = {
    "cooldown": (
        "user_cooldown_secs",
        0,
        120,
        1,
        "Cooldown must be between 0 and 120s.",
    ),
    "user_cooldown_secs": (
        "user_cooldown_secs",
        0,
        120,
        1,
        "Cooldown must be between 0 and 120s.",
    ),
    "quota_mb": (
        "storage_quota_bytes",
        50,
        10240,
        1024 * 1024,
        "Quota must be between 50 MiB and 10240 MiB.",
    ),
    "quota": (
        "storage_quota_bytes",
        50,
        10240,
        1024 * 1024,
        "Quota must be between 50 MiB and 10240 MiB.",
    ),
    "max_clips": (
        "max_clips",
        10,
        10000,
        1,
        "max_clips must be between 10 and 10000.",
    ),
}

_BOOL_SETTINGS: dict[str, str] = {
    "allow_private": "allow_private_source",
    "allow_private_source": "allow_private_source",
    "allow_nsfw": "allow_nsfw_clips",
    "allow_nsfw_clips": "allow_nsfw_clips",
    "creator_delete": "creator_can_delete",
    "creator_can_delete": "creator_can_delete",
}


@dataclass(frozen=True, slots=True)
class _SettingPatch:
    allow_private_source: bool | None = None
    allow_nsfw_clips: bool | None = None
    creator_can_delete: bool | None = None
    user_cooldown_secs: int | None = None
    storage_quota_bytes: int | None = None
    max_clips: int | None = None


def _parse_setting_update(key: str, value: str) -> tuple[_SettingPatch | None, str]:
    k = key.strip().casefold()
    v = value.strip().casefold()
    if k in _BOOL_SETTINGS and v in {"on", "off"}:
        flag = v == "on"
        field = _BOOL_SETTINGS[k]
        return (
            _SettingPatch(
                allow_private_source=flag if field == "allow_private_source" else None,
                allow_nsfw_clips=flag if field == "allow_nsfw_clips" else None,
                creator_can_delete=flag if field == "creator_can_delete" else None,
            ),
            "",
        )
    if k in _INT_SETTINGS and v.isdigit():
        field, lo, hi, scale, err = _INT_SETTINGS[k]
        num = int(v)
        if lo <= num <= hi:
            scaled = num * scale
            return (
                _SettingPatch(
                    user_cooldown_secs=(
                        scaled if field == "user_cooldown_secs" else None
                    ),
                    storage_quota_bytes=(
                        scaled if field == "storage_quota_bytes" else None
                    ),
                    max_clips=scaled if field == "max_clips" else None,
                ),
                "",
            )
        return None, err
    return (
        None,
        "Unknown setting or value. Supported keys: `allow_private on|off`, "
        "`allow_nsfw on|off`, `creator_delete on|off`, `cooldown <0-120>`, "
        "`quota_mb <50-10240>`, `max_clips <10-10000>`.",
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

    def _resolve_guild_channel(self, guild: object, channel_id: int) -> object | None:
        for attr in ("get_channel_or_thread", "get_channel"):
            getter = getattr(guild, attr, None)
            if callable(getter):
                ch = getter(channel_id)
                if ch is not None:
                    return ch
        return None

    async def _fetch_guild_channel(self, guild: object, channel_id: int) -> object:
        channel = self._resolve_guild_channel(guild, channel_id)
        if channel is None:
            fetch_ch = getattr(guild, "fetch_channel", None)
            if callable(fetch_ch):
                try:
                    fetched = fetch_ch(channel_id)
                    channel = await fetched if isinstance(fetched, Awaitable) else None
                except (discord.NotFound, discord.Forbidden, discord.HTTPException):
                    channel = None
        if channel is None:
            raise ClipPermissionError("Could not find that channel in this server.")
        return channel

    async def _fetch_target_message(
        self,
        *,
        guild: object,
        member: object,
        target: MessageTarget,
    ) -> object:
        guild_id = _int_attr(guild, "id")
        if target.guild_id != guild_id:
            raise ClipPermissionError(
                "Cross-server clipping is disabled. "
                "Only messages from this server can be clipped."
            )
        channel = await self._fetch_guild_channel(guild, target.channel_id)
        if getattr(getattr(channel, "guild", None), "id", guild_id) != guild_id:
            raise ClipPermissionError(
                "Cross-server clipping is disabled. "
                "Only messages from this server can be clipped."
            )
        if not user_can_read_channel(channel, member):
            raise ClipPermissionError(
                "You do not have permission to view messages in that channel."
            )
        fetch_msg = getattr(channel, "fetch_message", None)
        if not callable(fetch_msg):
            raise ClipPermissionError(
                "That channel does not support fetching messages."
            )
        try:
            fetched = fetch_msg(target.message_id)
            if not isinstance(fetched, Awaitable):
                raise ClipPermissionError(
                    "That channel does not support fetching messages."
                )
            return await fetched
        except discord.NotFound as exc:
            raise ClipStorageError("That source message no longer exists.") from exc
        except discord.Forbidden as exc:
            raise ClipPermissionError(
                "I don't have permission to read that channel's message history."
            ) from exc
        except discord.HTTPException as exc:
            raise ClipStorageError(f"Failed to fetch target message ({exc}).") from exc

    def _validate_source_access(
        self,
        *,
        guild: object,
        member: object,
        source_message: object,
    ) -> tuple[GuildClipSettings, object, bool, bool]:
        guild_id = _int_attr(guild, "id")
        source_guild = getattr(source_message, "guild", None)
        if source_guild is not None and getattr(source_guild, "id", None) != guild_id:
            raise ClipPermissionError(
                "Cross-server clipping is disabled. "
                "Only messages from this server can be clipped."
            )
        source_channel = getattr(source_message, "channel", None)
        if not user_can_read_channel(source_channel, member):
            raise ClipPermissionError(
                "You do not have permission to view messages in that channel."
            )
        settings = self.store.get_clip_settings(guild_id)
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
        return settings, source_channel, source_private, source_nsfw

    async def _ingest_media_sources(
        self,
        sources: tuple[ExtractedMediaSource, ...],
        *,
        effective_file_cap: int,
        max_clip_bytes: int,
    ) -> tuple[list[NewClipAttachment], int]:
        ingested: list[NewClipAttachment] = []
        dedup_count = 0
        total_media_bytes = 0
        for src in sources:
            if src.declared_size is not None and src.declared_size > effective_file_cap:
                raise MediaError(
                    f"`{src.original_filename}` ({format_bytes(src.declared_size)}) "
                    "exceeds this server's "
                    f"{format_bytes(effective_file_cap)} replay cap."
                )
            blob = await self.downloader.ingest_url(
                src.url,
                max_bytes=effective_file_cap,
                allowed_hosts=src.allowed_hosts,
            )
            total_media_bytes += blob.byte_size
            if total_media_bytes > max_clip_bytes:
                raise MediaError(
                    f"Combined clip media exceeds {format_bytes(max_clip_bytes)}."
                )
            if blob.deduplicated:
                dedup_count += 1
            safe_name = sanitize_filename(
                src.original_filename,
                blob.mime_type,
                is_spoiler=src.is_spoiler,
            )
            ingested.append(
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
        return ingested, dedup_count

    async def ingest_and_save_message(
        self,
        *,
        guild: object,
        member: object,
        source_message: object,
        raw_name: str,
        overwrite: bool = False,
        extra_aliases: list[str] | None = None,
        interaction: object = None,
    ) -> tuple[ClipRecord, int]:
        guild_id = _int_attr(guild, "id")
        member_id = _int_attr(member, "id")
        settings, source_channel, source_private, source_nsfw = (
            self._validate_source_access(
                guild=guild, member=member, source_message=source_message
            )
        )
        normalized, _ = normalize_clip_name(raw_name)
        self.rate_limiter.check_and_record_save(guild_id=guild_id, user_id=member_id)

        async with self._lock_for(guild_id, normalized):
            existing = self.store.get_clip(guild_id, normalized)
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
            payload = extract_message_payload(
                source_message, discord_media_hosts=DISCORD_MEDIA_HOSTS
            )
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
                settings.max_file_bytes, guild_upload_limit(guild, interaction)
            )
            ingested, dedup_count = await self._ingest_media_sources(
                payload.media_sources,
                effective_file_cap=effective_file_cap,
                max_clip_bytes=settings.max_clip_bytes,
            )
            created_dt = getattr(source_message, "created_at", None)
            source_ts = int(created_dt.timestamp()) if created_dt is not None else None
            clip = self.store.save_clip(
                guild_id=guild_id,
                raw_name=raw_name,
                content_text=payload.content_text,
                attachments=ingested,
                source_guild_id=guild_id,
                source_channel_id=_int_attr(source_channel, "id"),
                source_message_id=_int_attr(source_message, "id"),
                source_author_id=_int_attr(
                    getattr(source_message, "author", None), "id"
                ),
                source_created_at=source_ts,
                source_is_nsfw=source_nsfw,
                source_is_private=source_private,
                source_was_forwarded=payload.was_forwarded,
                actor_user_id=member_id,
                overwrite=overwrite,
                extra_aliases=extra_aliases,
            )
            return clip, dedup_count

    def format_saved_summary(self, clip: ClipRecord, *, dedup_count: int = 0) -> str:
        bits = [f"📎 Saved clip **`{clip.display_name}`**"]
        details: list[str] = []
        if clip.attachments:
            details.append(
                f"{len(clip.attachments)} file(s), {format_bytes(clip.total_bytes)}"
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

    def _check_replay_policy(
        self,
        clip: ClipRecord,
        *,
        guild: object,
        channel: object,
        settings: GuildClipSettings,
    ) -> None:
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

    async def replay_clip_to_channel(
        self,
        *,
        guild: object,
        channel: object,
        member: object,
        raw_name: str,
        sender: Callable[..., Awaitable[object]],
        interaction: object = None,
    ) -> ClipRecord:
        guild_id = _int_attr(guild, "id")
        settings = self.store.get_clip_settings(guild_id)
        clip = self.store.get_clip(guild_id, raw_name)
        if clip is None:
            suggestions = self.store.autocomplete_clips(
                guild_id, raw_name, include_nsfw=is_channel_nsfw(channel), limit=3
            )
            if suggestions:
                hint = ", ".join(f"`{s.canonical_name}`" for s in suggestions)
                raise ClipStorageError(
                    f"No clip named `{raw_name}` found. Did you mean {hint}?"
                )
            raise ClipStorageError(
                f"No clip named `{raw_name}` found. Try `?clip list`."
            )
        self._check_replay_policy(clip, guild=guild, channel=channel, settings=settings)
        self.rate_limiter.check_and_record_recall(
            guild_id=guild_id,
            channel_id=_int_attr(channel, "id"),
            user_id=_int_attr(member, "id"),
            user_cooldown_secs=settings.user_cooldown_secs,
            channel_burst_limit=settings.channel_burst_limit,
        )
        upload_limit = guild_upload_limit(guild, interaction)
        files: list[discord.File] = []
        for att in clip.attachments:
            if att.byte_size > upload_limit:
                raise MediaError(
                    f"`{att.original_filename}` ({format_bytes(att.byte_size)}) "
                    "exceeds this channel's current upload limit "
                    f"({format_bytes(upload_limit)})."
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
        send_kwargs: dict[str, object] = {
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
        self.store.record_clip_use(guild_id, clip.id)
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
        flags = [
            label
            for active, label in (
                (clip.source_is_nsfw, "🔞 NSFW"),
                (clip.source_is_private, "🔒 Private"),
                (clip.source_was_forwarded, "↪️ Forwarded"),
            )
            if active
        ]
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
                f"{format_bytes(a.byte_size)}, `sha256:{a.blob_sha256[:10]}`)"
                for a in clip.attachments
            ]
            media_hdr = (
                f"• **Media ({len(clip.attachments)}, "
                f"{format_bytes(clip.total_bytes)}):**\n"
            )
            lines.append(media_hdr + "\n".join(att_lines))
        lines.append(f"-# Clip ID: `{clip.id}`")
        return ui.card("\n".join(lines), ui.FRIENDS)

    def build_list_card(
        self,
        *,
        guild_id: int,
        channel: object,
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
            f"• **Storage used:** {format_bytes(stats.logical_bytes)} / "
            f"{format_bytes(stats.settings.storage_quota_bytes)} ({pct:.1f}%)",
            f"• **Unique deduplicated blobs:** {format_bytes(stats.unique_blob_bytes)}",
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
        except _CLIP_ACTION_ERRORS as exc:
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
        target, overwrite, err = _parse_save_args(ctx, ctx.guild.id, rest)
        if target is None:
            await ui.show(ctx, ui.card(err or "Invalid target.", ui.FRIENDS))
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
        except _CLIP_ACTION_ERRORS as exc:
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

    def _run_alias_action(
        self,
        guild: discord.Guild,
        author: discord.abc.User,
        settings: GuildClipSettings,
        action_or_alias: str,
        args: tuple[str, ...],
    ) -> str:
        low = action_or_alias.casefold()
        if low in {"remove", "rm", "del", "delete"}:
            if not args:
                raise ClipStorageError("Usage: `?clip alias remove <alias>`")
            existing = self.store.get_clip(guild.id, args[0])
            if existing is not None and not can_modify_clip(
                existing, author, guild, settings
            ):
                raise ClipPermissionError(
                    "Only the clip creator or a moderator can remove aliases."
                )
            clip, removed = self.store.remove_clip_alias(
                guild.id, args[0], actor_user_id=author.id
            )
            return f"Removed alias `{removed}` from clip `{clip.display_name}`."
        if low == "add":
            if len(args) < 2:
                raise ClipStorageError("Usage: `?clip alias add <alias> <target_clip>`")
            alias_name, target_name = args[0], args[1]
        else:
            if not args:
                raise ClipStorageError("Usage: `?clip alias <alias> <target_clip>`")
            alias_name, target_name = action_or_alias, args[0]
        existing = self.store.get_clip(guild.id, target_name)
        if existing is not None and not can_modify_clip(
            existing, author, guild, settings
        ):
            raise ClipPermissionError(
                "Only the clip creator or a moderator can add aliases."
            )
        clip, added = self.store.add_clip_alias(
            guild.id, target_name, alias_name, actor_user_id=author.id
        )
        return f"Added alias `{added}` → `{clip.display_name}`."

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
        try:
            msg = self._run_alias_action(
                ctx.guild, ctx.author, settings, action_or_alias, args
            )
        except (ClipPermissionError, ClipStorageError) as exc:
            msg = str(exc)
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

    def _apply_clip_edit(
        self,
        guild: discord.Guild,
        author: discord.abc.User,
        settings: GuildClipSettings,
        existing: ClipRecord,
        name: str,
        spec: str,
    ) -> str:
        stripped = spec.strip()
        if stripped.lower().startswith("--nsfw "):
            val = stripped[7:].strip().casefold()
            if val not in {"on", "off", "true", "false"}:
                return "Use `--nsfw on` or `--nsfw off`."
            want_nsfw = val in {"on", "true"}
            if (
                not want_nsfw
                and existing.source_is_nsfw
                and not is_clip_mod(author, guild, settings)
            ):
                return "Only a moderator can clear the NSFW flag on a clip."
            updated = self.store.edit_clip_metadata(
                guild.id, name, actor_user_id=author.id, source_is_nsfw=want_nsfw
            )
            return (
                f"Updated `{updated.display_name}` NSFW flag to "
                f"`{updated.source_is_nsfw}`."
            )
        if stripped.lower().startswith("--caption"):
            caption = stripped[9:].strip()
            updated = self.store.edit_clip_metadata(
                guild.id, name, actor_user_id=author.id, content_text=caption or None
            )
            return f"Updated caption for `{updated.display_name}`."
        return (
            "Usage: `?clip edit <name> --nsfw on|off` or "
            "`?clip edit <name> --caption <text>`."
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
        try:
            msg = self._apply_clip_edit(
                ctx.guild, ctx.author, settings, existing, name, spec
            )
        except ClipStorageError as exc:
            msg = str(exc)
        await ui.show(ctx, ui.card(msg, ui.FRIENDS))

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
        patch, err = _parse_setting_update(key, value)
        if patch is None:
            await ui.show(ctx, ui.card(err, ui.FRIENDS))
            return
        self.store.update_clip_settings(
            ctx.guild.id,
            actor_user_id=ctx.author.id,
            allow_private_source=patch.allow_private_source,
            allow_nsfw_clips=patch.allow_nsfw_clips,
            creator_can_delete=patch.creator_can_delete,
            user_cooldown_secs=patch.user_cooldown_secs,
            storage_quota_bytes=patch.storage_quota_bytes,
            max_clips=patch.max_clips,
        )
        await ui.show(ctx, self.build_stats_card(ctx.guild.id))
