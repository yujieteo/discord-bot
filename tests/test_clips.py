"""Comprehensive automated verification suite for capybot shared clips."""

from __future__ import annotations

import asyncio
import datetime
import hashlib
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import discord
from aiohttp import web

from friendbot.app import FriendBot
from friendbot.clips import (
    ClipPermissionError,
    ClipRateLimiter,
    ClipRateLimitError,
    Clips,
    extract_message_payload,
    parse_message_target,
)
from friendbot.clips_media import (
    LocalBlobStore,
    MediaDownloader,
    MediaTooLargeError,
    S3BlobStore,
    SSRFBlockedError,
    SSRFValidatingResolver,
    UnsupportedMediaError,
    blob_storage_key,
    is_public_ip,
    sanitize_filename,
    sniff_media_header,
    validate_media_url,
)
from friendbot.storage import Store
from friendbot.storage_clips import (
    BannedMediaError,
    ClipConflictError,
    ClipNameError,
    ClipQuotaError,
    NewClipAttachment,
    normalize_clip_name,
)


def _make_png(width: int = 16, height: int = 16, extra: bytes = b"") -> bytes:
    ihdr_body = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    ihdr = struct.pack(">I", len(ihdr_body)) + b"IHDR" + ihdr_body + b"\x00\x00\x00\x00"
    iend = struct.pack(">I", 0) + b"IEND" + b"\xaeB`\x82"
    return b"\x89PNG\r\n\x1a\n" + ihdr + extra + iend


def _make_mp4(payload: bytes = b"moov-fake-video-data") -> bytes:
    ftyp = struct.pack(">I", 20) + b"ftypisom\x00\x00\x02\x00isom"
    return ftyp + payload


def _make_gif(width: int = 32, height: int = 32) -> bytes:
    return b"GIF89a" + struct.pack("<HH", width, height) + b"\x80\x00\x00\x00\x00\x00;"


def _fake_member(
    user_id: int,
    *,
    admin: bool = False,
    manage_guild: bool = False,
    manage_messages: bool = False,
    role_ids: tuple[int, ...] = (),
) -> SimpleNamespace:
    return SimpleNamespace(
        id=user_id,
        name=f"user{user_id}",
        guild_permissions=SimpleNamespace(
            administrator=admin,
            manage_guild=manage_guild,
            manage_messages=manage_messages,
        ),
        roles=[SimpleNamespace(id=rid) for rid in role_ids],
    )


def _fake_guild(
    guild_id: int,
    *,
    owner_id: int = 9999,
    filesize_limit: int = 20 * 1024 * 1024,
) -> SimpleNamespace:
    default_role = SimpleNamespace(id=guild_id)
    channels: dict[int, Any] = {}

    def get_channel_or_thread(cid: int) -> Any:
        return channels.get(cid)

    return SimpleNamespace(
        id=guild_id,
        owner_id=owner_id,
        filesize_limit=filesize_limit,
        default_role=default_role,
        _channels=channels,
        get_channel_or_thread=get_channel_or_thread,
        get_channel=get_channel_or_thread,
    )


def _fake_channel(
    channel_id: int,
    guild: Any,
    *,
    nsfw: bool = False,
    private: bool = False,
    denied_readers: frozenset[int] = frozenset(),
    messages: dict[int, Any] | None = None,
) -> SimpleNamespace:
    msg_map = dict(messages or {})

    def permissions_for(target: Any) -> SimpleNamespace:
        tid = getattr(target, "id", 0)
        if tid == guild.default_role.id:
            return SimpleNamespace(
                view_channel=not private,
                read_message_history=not private,
            )
        can_read = tid not in denied_readers
        return SimpleNamespace(
            view_channel=can_read,
            read_message_history=can_read,
        )

    async def fetch_message(msg_id: int) -> Any:
        if msg_id not in msg_map:
            resp = SimpleNamespace(status=404, reason="Not Found")
            raise discord.NotFound(resp, "Unknown Message")  # type: ignore[arg-type]
        return msg_map[msg_id]

    ch = SimpleNamespace(
        id=channel_id,
        guild=guild,
        nsfw=nsfw,
        type=discord.ChannelType.text,
        parent=None,
        is_nsfw=lambda: nsfw,
        permissions_for=permissions_for,
        fetch_message=fetch_message,
        _messages=msg_map,
    )
    guild._channels[channel_id] = ch
    return ch


def _fake_message(
    msg_id: int,
    channel: Any,
    *,
    author_id: int = 100,
    content: str = "",
    attachments: list[Any] | None = None,
    stickers: list[Any] | None = None,
    embeds: list[Any] | None = None,
    message_snapshots: list[Any] | None = None,
) -> SimpleNamespace:
    msg = SimpleNamespace(
        id=msg_id,
        guild=channel.guild,
        channel=channel,
        author=SimpleNamespace(id=author_id),
        content=content,
        attachments=list(attachments or []),
        stickers=list(stickers or []),
        embeds=list(embeds or []),
        message_snapshots=list(message_snapshots or []),
        created_at=datetime.datetime(2026, 12, 1, 12, 0, tzinfo=datetime.UTC),
    )
    channel._messages[msg_id] = msg
    return msg


class ClipNameAndParsingTests(unittest.TestCase):
    def test_unicode_nfkc_bidi_and_casefold_normalization(self) -> None:
        n1, d1 = normalize_clip_name("  \uff23lip\u200b\u202e   Name  ")
        n2, _ = normalize_clip_name("clip name")
        assert n1 == "clip-name"
        assert d1 == "Clip-Name"
        assert n1 == n2

    def test_reserved_and_invalid_names_rejected(self) -> None:
        for bad in ("", "   ", "save", "DELETE", "list", "purge", "a" * 33, "bad/name"):
            with self.assertRaises(ClipNameError):
                normalize_clip_name(bad)

    def test_parse_message_target_links_and_snowflakes(self) -> None:
        t1 = parse_message_target(
            "<https://ptb.discord.com/channels/111/222/333>",
            current_guild_id=111,
            current_channel_id=999,
        )
        assert t1 is not None
        assert (t1.guild_id, t1.channel_id, t1.message_id) == (111, 222, 333)

        t2 = parse_message_target(
            "1234567890123456789",
            current_guild_id=111,
            current_channel_id=444,
        )
        assert t2 is not None
        assert (t2.guild_id, t2.channel_id, t2.message_id) == (
            111,
            444,
            1234567890123456789,
        )
        assert (
            parse_message_target("not-a-link", current_guild_id=1, current_channel_id=2)
            is None
        )

    def test_sanitize_filename_blocks_traversal_and_preserves_spoiler(self) -> None:
        assert sanitize_filename("../../evil.html", "image/png") == "evil.png"
        assert sanitize_filename("SPOILER_clip.mp4", "video/mp4") == "SPOILER_clip.mp4"
        assert (
            sanitize_filename("secret.gif", "image/gif", is_spoiler=True)
            == "SPOILER_secret.gif"
        )


class MediaMagicAndSSRFTests(unittest.IsolatedAsyncioTestCase):
    def test_magic_byte_validation_and_pixel_bomb_guard(self) -> None:
        png = sniff_media_header(_make_png(64, 48))
        assert png.mime_type == "image/png"
        assert (png.width, png.height) == (64, 48)

        assert sniff_media_header(_make_gif(120, 80)).mime_type == "image/gif"
        assert sniff_media_header(_make_mp4()).mime_type == "video/mp4"
        assert (
            sniff_media_header(b"\x1a\x45\xdf\xa3\x00\x00webm" + b"\x00" * 20).mime_type
            == "video/webm"
        )
        assert sniff_media_header(b"OggS" + b"\x00" * 16).mime_type == "audio/ogg"

        for bad_payload in (
            b"<!DOCTYPE html><html><body>xss</body></html>",
            b"<svg xmlns='http://www.w3.org/2000/svg'></svg>",
            b"\x7fELF" + b"\x00" * 32,
            b"PK\x03\x04" + b"\x00" * 32,
            b"%PDF-1.7\n" + b"\x00" * 32,
            _make_png(25_000, 25_000),  # 625 MP pixel bomb
        ):
            with self.assertRaises(UnsupportedMediaError):
                sniff_media_header(bad_payload)

    def test_ssrf_ip_and_url_allowlists(self) -> None:
        for private_ip in (
            "127.0.0.1",
            "10.0.0.5",
            "172.16.4.1",
            "192.168.1.1",
            "169.254.169.254",
            "100.64.0.1",
            "::1",
            "fe80::1",
            "fc00::1",
            "::ffff:127.0.0.1",
        ):
            assert not is_public_ip(private_ip), private_ip

        assert is_public_ip("1.1.1.1")
        assert is_public_ip("162.159.135.232")

        assert validate_media_url(
            "https://cdn.discordapp.com/attachments/1/2/cat.png"
        ).startswith("https://cdn.discordapp.com/")

        for bad_url in (
            "http://cdn.discordapp.com/attachments/1/2/cat.png",
            "https://cdn.discordapp.com:8443/attachments/1/2/cat.png",
            "https://user:pass@cdn.discordapp.com/attachments/1/2/cat.png",
            "https://cdn.discordapp.com.evil.com/cat.png",
            "https://169.254.169.254/latest/meta-data/",
            "https://example.com/cat.png",
        ):
            with self.assertRaises(SSRFBlockedError):
                validate_media_url(bad_url)

    async def test_ssrf_resolver_blocks_localhost_resolution(self) -> None:
        resolver = SSRFValidatingResolver(allow_private_ips=False)
        with self.assertRaises(SSRFBlockedError):
            await resolver.resolve("localhost", 443)

    async def test_streaming_downloader_oversize_redirect_spoof_and_dedup(self) -> None:
        png_bytes = _make_png(32, 32, extra=b"valid-png-body")
        state = {"expired": False}

        async def handle_png(_req: web.Request) -> web.StreamResponse:
            if state["expired"]:
                return web.Response(status=404, text="Expired")
            return web.Response(body=png_bytes, content_type="image/png")

        async def handle_spoof_html(_req: web.Request) -> web.StreamResponse:
            return web.Response(
                body=b"<html><body>not a png</body></html>",
                content_type="image/png",
            )

        async def handle_redirect(_req: web.Request) -> web.StreamResponse:
            raise web.HTTPFound("http://127.0.0.1:80/secret")

        async def handle_oversize(_req: web.Request) -> web.StreamResponse:
            resp = web.StreamResponse(status=200)
            await resp.prepare(_req)
            for _ in range(10):
                await resp.write(b"\x89PNG\r\n\x1a\n" + b"A" * 8192)
            await resp.write_eof()
            return resp

        app = web.Application()
        app.router.add_get("/ok.png", handle_png)
        app.router.add_get("/evil.png", handle_spoof_html)
        app.router.add_get("/redir.png", handle_redirect)
        app.router.add_get("/huge.png", handle_oversize)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

        try:
            with tempfile.TemporaryDirectory() as tmp:
                store = LocalBlobStore(Path(tmp))
                dl = MediaDownloader(
                    store,
                    allowed_hosts=frozenset({"127.0.0.1"}),
                    allow_private_ips_for_tests=True,
                    allow_http_for_tests=True,
                )
                try:
                    # 1. Valid ingestion + SHA-256 dedup
                    b1 = await dl.ingest_url(
                        f"http://127.0.0.1:{port}/ok.png", max_bytes=1024 * 1024
                    )
                    assert not b1.deduplicated
                    assert b1.sha256 == hashlib.sha256(png_bytes).hexdigest()
                    b2 = await dl.ingest_url(
                        f"http://127.0.0.1:{port}/ok.png", max_bytes=1024 * 1024
                    )
                    assert b2.deduplicated
                    assert b2.storage_key == b1.storage_key

                    # 2. Durable read even after upstream CDN expires (404)
                    state["expired"] = True
                    assert await store.read_bytes(b1.storage_key) == png_bytes

                    # 3. Magic-byte spoof rejected (HTML disguised as .png)
                    with self.assertRaises(UnsupportedMediaError):
                        await dl.ingest_url(
                            f"http://127.0.0.1:{port}/evil.png", max_bytes=1024 * 1024
                        )

                    # 4. Redirect blocked
                    with self.assertRaises(SSRFBlockedError):
                        await dl.ingest_url(
                            f"http://127.0.0.1:{port}/redir.png", max_bytes=1024 * 1024
                        )

                    # 5. Streaming oversize aborted without buffering full body
                    with self.assertRaises(MediaTooLargeError):
                        await dl.ingest_url(
                            f"http://127.0.0.1:{port}/huge.png", max_bytes=16 * 1024
                        )
                finally:
                    await dl.close()
        finally:
            await runner.cleanup()


class S3BlobStoreMockTests(unittest.IsolatedAsyncioTestCase):
    async def test_s3_blob_store_sigv4_put_dedup_get_cache_and_delete(self) -> None:
        objects: dict[str, bytes] = {}
        get_hits = 0

        async def handle_s3(req: web.Request) -> web.Response:
            nonlocal get_hits
            auth = req.headers.get("Authorization", "")
            assert auth.startswith("AWS4-HMAC-SHA256 Credential=testkey/")
            assert "x-amz-content-sha256" in req.headers
            key = req.match_info["key"]
            if req.method == "HEAD":
                return web.Response(status=200 if key in objects else 404)
            if req.method == "PUT":
                if req.headers.get("If-None-Match") == "*" and key in objects:
                    return web.Response(status=412)
                objects[key] = await req.read()
                return web.Response(status=200)
            if req.method == "GET":
                if key not in objects:
                    return web.Response(status=404)
                get_hits += 1
                return web.Response(body=objects[key])
            if req.method == "DELETE":
                objects.pop(key, None)
                return web.Response(status=204)
            return web.Response(status=405)

        app = web.Application()
        app.router.add_route("*", "/clips-bucket/{key:.+}", handle_s3)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

        try:
            s3 = S3BlobStore(
                endpoint=f"http://127.0.0.1:{port}",
                bucket="clips-bucket",
                access_key="testkey",
                secret_key="testsecret",
                region="auto",
            )
            payload = _make_mp4(b"s3-clip-video-bytes")
            digest = hashlib.sha256(payload).hexdigest()
            key = blob_storage_key(digest)
            try:
                with tempfile.NamedTemporaryFile() as tmp:
                    tmp.write(payload)
                    tmp.flush()
                    assert await s3.put_file_if_absent(
                        key, Path(tmp.name), digest, "video/mp4"
                    )
                    # Second put deduplicated cleanly
                    assert not await s3.put_file_if_absent(
                        key, Path(tmp.name), digest, "video/mp4"
                    )
                assert await s3.exists(key)
                # First read hits hot cache populated on PUT; evict and verify GET
                s3._cache.clear()
                s3._cache_bytes = 0
                assert await s3.read_bytes(key) == payload
                assert await s3.read_bytes(key) == payload
                assert get_hits == 1
                await s3.delete(key)
                assert not await s3.exists(key)
            finally:
                await s3.close()
        finally:
            await runner.cleanup()


class ClipStorageLifecycleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = Store(":memory:")

    def tearDown(self) -> None:
        self.store.close()

    def _att(
        self, raw: bytes, name: str = "pic.png", mime: str = "image/png"
    ) -> NewClipAttachment:
        digest = hashlib.sha256(raw).hexdigest()
        return NewClipAttachment(
            sha256=digest,
            storage_key=blob_storage_key(digest),
            mime_type=mime,
            byte_size=len(raw),
            original_filename=name,
            source_kind="attachment",
        )

    def test_dedup_refcount_soft_delete_restore_hard_purge_and_ban(self) -> None:
        img = _make_png(10, 10, extra=b"shared-meme")
        att = self._att(img)

        c1 = self.store.save_clip(
            guild_id=1,
            raw_name="MemeOne",
            content_text="classic moment",
            attachments=[att],
            source_guild_id=1,
            source_channel_id=10,
            source_message_id=100,
            source_author_id=200,
            source_created_at=1000,
            source_is_nsfw=False,
            source_is_private=False,
            source_was_forwarded=False,
            actor_user_id=300,
            extra_aliases=["m1"],
            now=1000,
        )
        c2 = self.store.save_clip(
            guild_id=2,
            raw_name="MemeTwo",
            content_text="other guild copy",
            attachments=[att],
            source_guild_id=2,
            source_channel_id=20,
            source_message_id=200,
            source_author_id=201,
            source_created_at=1001,
            source_is_nsfw=False,
            source_is_private=False,
            source_was_forwarded=False,
            actor_user_id=301,
            now=1001,
        )
        blob = self.store.get_blob(att.sha256)
        assert blob is not None and blob.ref_count == 2

        # Alias resolves to canonical clip
        by_alias = self.store.get_clip(1, "m1")
        assert by_alias is not None and by_alias.id == c1.id

        # Soft-delete frees name immediately while keeping blob ref for restore
        self.store.soft_delete_clip(1, "memeone", actor_user_id=300, now=1100)
        assert self.store.get_clip(1, "memeone") is None
        assert self.store.get_clip(1, "m1") is None
        blob_after_sd = self.store.get_blob(att.sha256)
        assert blob_after_sd is not None and blob_after_sd.ref_count == 2

        # Mod restores clip
        restored = self.store.restore_clip(1, c1.id, actor_user_id=999, now=1200)
        assert restored.canonical_name == "memeone"

        # Hard-purge guild 1 clip: ref_count drops 2 -> 1, blob NOT deleted yet
        _, keys1 = self.store.hard_purge_clip(1, "memeone", actor_user_id=999, now=1300)
        assert keys1 == []
        blob_after_p1 = self.store.get_blob(att.sha256)
        assert blob_after_p1 is not None and blob_after_p1.ref_count == 1

        # Hard-purge guild 2 clip with ban_media: ref_count -> 0 & hash banned
        _, keys2 = self.store.hard_purge_clip(
            2, c2.id, actor_user_id=999, ban_media=True, reason="ToS", now=1400
        )
        assert keys2 == [att.storage_key]
        with self.assertRaises(BannedMediaError):
            self.store.save_clip(
                guild_id=1,
                raw_name="reupload",
                content_text=None,
                attachments=[att],
                source_guild_id=1,
                source_channel_id=10,
                source_message_id=101,
                source_author_id=200,
                source_created_at=1500,
                source_is_nsfw=False,
                source_is_private=False,
                source_was_forwarded=False,
                actor_user_id=300,
                now=1500,
            )

    def test_fts5_trigram_search_nsfw_filtering_and_gc_pruning(self) -> None:
        img = _make_png(12, 12, extra=b"gc-target")
        att = self._att(img)
        self.store.save_clip(
            guild_id=1,
            raw_name="capy-splash",
            content_text="unbelievable poolside backflip",
            attachments=[att],
            source_guild_id=1,
            source_channel_id=10,
            source_message_id=1,
            source_author_id=2,
            source_created_at=100,
            source_is_nsfw=False,
            source_is_private=False,
            source_was_forwarded=False,
            actor_user_id=2,
            now=100,
        )
        self.store.save_clip(
            guild_id=1,
            raw_name="spicy-splash",
            content_text="after dark poolside joke",
            attachments=[],
            source_guild_id=1,
            source_channel_id=11,
            source_message_id=2,
            source_author_id=2,
            source_created_at=101,
            source_is_nsfw=True,
            source_is_private=False,
            source_was_forwarded=False,
            actor_user_id=2,
            now=101,
        )

        # SFW autocomplete & FTS5 trigram substring match exclude NSFW clip
        sfw_hits = self.store.autocomplete_clips(1, "splash", include_nsfw=False)
        assert [h.canonical_name for h in sfw_hits] == ["capy-splash"]
        nsfw_hits = self.store.autocomplete_clips(1, "splash", include_nsfw=True)
        assert {h.canonical_name for h in nsfw_hits} == {"capy-splash", "spicy-splash"}
        fts_hits = self.store.search_clips(1, "backflip", include_nsfw=False)
        assert [h.canonical_name for h in fts_hits] == ["capy-splash"]

        # Soft-delete + expire past 30 days + orphan grace sweeps blob key
        self.store.soft_delete_clip(1, "capy-splash", actor_user_id=2, now=200)
        # Before 30 days: nothing pruned
        assert self.store.prune_expired_clips(now=200 + 10 * 86400) == []
        # At 31 days: clip pruned, ref_count -> 0 (still within 1h orphan grace)
        t_expire = 200 + 31 * 86400
        assert self.store.prune_expired_clips(now=t_expire) == []
        # After 1h orphan grace: blob key returned for deletion
        swept = self.store.prune_expired_clips(now=t_expire + 3700)
        assert swept == [att.storage_key]

    def test_quota_and_conflict_enforcement(self) -> None:
        self.store.update_clip_settings(
            1,
            actor_user_id=1,
            storage_quota_bytes=100,
            max_clips=2,
            now=100,
        )
        big = self._att(b"\x89PNG\r\n\x1a\n" + b"x" * 120)
        with self.assertRaises(ClipQuotaError):
            self.store.save_clip(
                guild_id=1,
                raw_name="too-big",
                content_text=None,
                attachments=[big],
                source_guild_id=1,
                source_channel_id=10,
                source_message_id=1,
                source_author_id=2,
                source_created_at=100,
                source_is_nsfw=False,
                source_is_private=False,
                source_was_forwarded=False,
                actor_user_id=2,
                now=100,
            )
        self.store.save_clip(
            guild_id=1,
            raw_name="one",
            content_text="hi",
            attachments=[],
            source_guild_id=1,
            source_channel_id=10,
            source_message_id=2,
            source_author_id=2,
            source_created_at=100,
            source_is_nsfw=False,
            source_is_private=False,
            source_was_forwarded=False,
            actor_user_id=2,
            now=100,
        )
        with self.assertRaises(ClipConflictError):
            self.store.save_clip(
                guild_id=1,
                raw_name="ONE",
                content_text="dup",
                attachments=[],
                source_guild_id=1,
                source_channel_id=10,
                source_message_id=3,
                source_author_id=2,
                source_created_at=101,
                source_is_nsfw=False,
                source_is_private=False,
                source_was_forwarded=False,
                actor_user_id=2,
                now=101,
            )


class ClipsCogSecurityAndUXTests(unittest.IsolatedAsyncioTestCase):
    async def test_end_to_end_durability_mentions_nitro_multi_attachment_and_boundaries(
        self,
    ) -> None:
        png_bytes = _make_png(40, 40, extra=b"durable-img")
        mp4_bytes = _make_mp4(b"durable-mp4-stream")
        cdn_state = {"alive": True}

        async def serve_file(req: web.Request) -> web.Response:
            if not cdn_state["alive"]:
                return web.Response(status=404, text="CDN Expired")
            name = req.match_info["name"]
            if name.endswith(".mp4"):
                return web.Response(body=mp4_bytes, content_type="video/mp4")
            return web.Response(body=png_bytes, content_type="image/png")

        app = web.Application()
        app.router.add_get("/cdn/{name}", serve_file)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

        try:
            with tempfile.TemporaryDirectory() as tmp:
                store = Store(":memory:")
                blobs = LocalBlobStore(Path(tmp))
                dl = MediaDownloader(
                    blobs,
                    allowed_hosts=frozenset({"127.0.0.1"}),
                    allow_private_ips_for_tests=True,
                    allow_http_for_tests=True,
                )
                now_val = [1000.0]
                limiter = ClipRateLimiter(clock=lambda: now_val[0])
                cog = Clips(
                    MagicMock(),
                    store,
                    blob_store=blobs,
                    downloader=dl,
                    rate_limiter=limiter,
                )
                try:
                    guild_a = _fake_guild(1000)
                    guild_b = _fake_guild(2000)
                    public_ch = _fake_channel(101, guild_a)
                    nsfw_ch = _fake_channel(102, guild_a, nsfw=True)
                    private_ch = _fake_channel(
                        103, guild_a, private=True, denied_readers=frozenset({50})
                    )
                    other_ch = _fake_channel(201, guild_b)

                    member = _fake_member(50)
                    creator = _fake_member(51)
                    mod = _fake_member(52, manage_messages=True)

                    # 1. Cross-guild message rejected
                    foreign_msg = _fake_message(9001, other_ch, content="secret")
                    with self.assertRaises(ClipPermissionError):
                        await cog.ingest_and_save_message(
                            guild=guild_a,
                            member=creator,
                            source_message=foreign_msg,
                            raw_name="leak",
                        )

                    # 2. Private channel blocked by default & reader permission enforced
                    priv_msg = _fake_message(9002, private_ch, content="staff only")
                    with self.assertRaises(ClipPermissionError):
                        await cog.ingest_and_save_message(
                            guild=guild_a,
                            member=member,
                            source_message=priv_msg,
                            raw_name="staff",
                        )
                    with self.assertRaises(ClipPermissionError):
                        await cog.ingest_and_save_message(
                            guild=guild_a,
                            member=mod,
                            source_message=priv_msg,
                            raw_name="staff",
                        )

                    # 3. Nitro 3,200-char text + mentions + multi-attachment
                    # Override allowed_hosts on extracted source for local test server
                    nitro_text = "@everyone @here <@123> <@&456> " + ("capybara " * 360)
                    atts = [
                        SimpleNamespace(
                            url=f"http://127.0.0.1:{port}/cdn/pic.png",
                            filename="SPOILER_pic.png",
                            size=len(png_bytes),
                            description="alt pic",
                            is_spoiler=lambda: True,
                        ),
                        SimpleNamespace(
                            url=f"http://127.0.0.1:{port}/cdn/vid.mp4",
                            filename="clip.mp4",
                            size=len(mp4_bytes),
                            description="video clip",
                            is_spoiler=lambda: False,
                        ),
                    ]
                    orig_msg = _fake_message(
                        9003,
                        public_ch,
                        author_id=777,
                        content=nitro_text,
                        attachments=atts,
                    )
                    # Patch DISCORD_MEDIA_HOSTS for local test server ingestion
                    import friendbot.clips as clips_mod

                    orig_hosts = clips_mod.DISCORD_MEDIA_HOSTS
                    clips_mod.DISCORD_MEDIA_HOSTS = frozenset({"127.0.0.1"})
                    try:
                        saved, _ = await cog.ingest_and_save_message(
                            guild=guild_a,
                            member=creator,
                            source_message=orig_msg,
                            raw_name="EpicMoment",
                        )
                    finally:
                        clips_mod.DISCORD_MEDIA_HOSTS = orig_hosts

                    assert len(saved.attachments) == 2

                    # 4. Simulate >24h CDN expiry AND source message deletion
                    cdn_state["alive"] = False
                    public_ch._messages.pop(9003, None)

                    sent_calls: list[dict[str, Any]] = []

                    async def fake_send(**kwargs: Any) -> None:
                        sent_calls.append(kwargs)

                    await cog.replay_clip_to_channel(
                        guild=guild_a,
                        channel=public_ch,
                        member=member,
                        raw_name="epicmoment",
                        sender=fake_send,
                    )
                    assert len(sent_calls) == 1
                    payload = sent_calls[0]
                    # Mention suppression strictly enforced on outbound Discord JSON
                    am = payload["allowed_mentions"]
                    assert am.to_dict() == discord.AllowedMentions.none().to_dict()
                    assert (
                        not am.everyone
                        and not am.users
                        and not am.roles
                        and not am.replied_user
                    )
                    # Nitro >2000 chars in embed description, media in files[]
                    assert "content" not in payload
                    assert isinstance(payload["embed"], discord.Embed)
                    assert payload["embed"].description is not None
                    assert "@everyone" in payload["embed"].description
                    files: list[discord.File] = payload["files"]
                    assert len(files) == 2
                    assert files[0].filename == "SPOILER_pic.png"
                    assert files[0].spoiler is True
                    assert files[0].description == "alt pic"
                    assert files[0].fp.read() == png_bytes
                    assert files[1].filename == "clip.mp4"
                    assert files[1].fp.read() == mp4_bytes

                    # 5. NSFW boundary: clip from #nsfw cannot replay in #general
                    nsfw_msg = _fake_message(9004, nsfw_ch, content="nsfw joke")
                    await cog.ingest_and_save_message(
                        guild=guild_a,
                        member=creator,
                        source_message=nsfw_msg,
                        raw_name="spicy",
                    )
                    now_val[0] += 10.0
                    with self.assertRaises(ClipPermissionError):
                        await cog.replay_clip_to_channel(
                            guild=guild_a,
                            channel=public_ch,
                            member=member,
                            raw_name="spicy",
                            sender=fake_send,
                        )
                    # Allowed inside NSFW channel
                    await cog.replay_clip_to_channel(
                        guild=guild_a,
                        channel=nsfw_ch,
                        member=member,
                        raw_name="spicy",
                        sender=fake_send,
                    )
                    assert len(sent_calls) == 2

                    # 6. Rate limits: immediate repeat recall triggers user cooldown
                    with self.assertRaises(ClipRateLimitError):
                        await cog.replay_clip_to_channel(
                            guild=guild_a,
                            channel=nsfw_ch,
                            member=member,
                            raw_name="spicy",
                            sender=fake_send,
                        )

                    # 7. Overwrite RBAC: non-creator blocked, mod allowed
                    replacement = _fake_message(9005, public_ch, content="updated")
                    with self.assertRaises(ClipPermissionError):
                        await cog.ingest_and_save_message(
                            guild=guild_a,
                            member=member,
                            source_message=replacement,
                            raw_name="epicmoment",
                            overwrite=True,
                        )
                    overwritten, _ = await cog.ingest_and_save_message(
                        guild=guild_a,
                        member=mod,
                        source_message=replacement,
                        raw_name="epicmoment",
                        overwrite=True,
                    )
                    assert overwritten.content_text == "updated"
                    assert len(overwritten.attachments) == 0

                    # 8. Concurrent save race: exactly 1 succeeds, 1 raises conflict
                    race_msg = _fake_message(9006, public_ch, content="race")
                    results = await asyncio.gather(
                        cog.ingest_and_save_message(
                            guild=guild_a,
                            member=creator,
                            source_message=race_msg,
                            raw_name="raced",
                        ),
                        cog.ingest_and_save_message(
                            guild=guild_a,
                            member=mod,
                            source_message=race_msg,
                            raw_name="raced",
                        ),
                        return_exceptions=True,
                    )
                    successes = [r for r in results if not isinstance(r, Exception)]
                    failures = [r for r in results if isinstance(r, Exception)]
                    assert len(successes) == 1
                    assert len(failures) == 1
                finally:
                    await cog.shutdown()
                    store.close()
        finally:
            await runner.cleanup()

    def test_payload_extraction_forwarded_gif_embed_and_stickers(self) -> None:
        guild = _fake_guild(1)
        ch = _fake_channel(10, guild)

        # Forwarded message snapshot unwrapped
        fwd = _fake_message(
            1,
            ch,
            content="",
            message_snapshots=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="forwarded gem",
                        attachments=[],
                        stickers=[],
                        embeds=[],
                    )
                )
            ],
        )
        p_fwd = extract_message_payload(fwd)
        assert p_fwd.was_forwarded is True
        assert p_fwd.content_text == "forwarded gem"

        # Tenor gifv embed archived & bare Tenor URL stripped from text
        tenor_msg = _fake_message(
            2,
            ch,
            content="https://tenor.com/view/capybara-ok-i-pull-up-gif-12345",
            embeds=[
                SimpleNamespace(
                    type="gifv",
                    video=SimpleNamespace(
                        url="https://media.tenor.com/abc123/capy.mp4"
                    ),
                    thumbnail=None,
                )
            ],
        )
        p_tenor = extract_message_payload(tenor_msg)
        assert p_tenor.content_text is None
        assert len(p_tenor.media_sources) == 1
        assert p_tenor.media_sources[0].source_kind == "gif_embed"
        assert p_tenor.media_sources[0].url == "https://media.tenor.com/abc123/capy.mp4"

        # Stickers: PNG archived, Lottie skipped and counted
        sticker_msg = _fake_message(
            3,
            ch,
            stickers=[
                SimpleNamespace(
                    id=555, name="wave", format=discord.StickerFormatType.png
                ),
                SimpleNamespace(
                    id=666, name="anim", format=discord.StickerFormatType.lottie
                ),
            ],
        )
        p_stick = extract_message_payload(sticker_msg)
        assert len(p_stick.media_sources) == 1
        assert p_stick.media_sources[0].source_kind == "sticker"
        assert p_stick.skipped_lottie_stickers == 1

    async def test_bot_setup_registers_prefix_slash_and_context_menu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "bot.db")
            bot = FriendBot(store)
            await bot.setup_hook()
            try:
                prefix_names = {c.name for c in bot.commands}
                assert {"c", "clip"} <= prefix_names

                app_cmds = bot.tree.get_commands()
                slash_names = {
                    c.name
                    for c in app_cmds
                    if isinstance(
                        c, (discord.app_commands.Command, discord.app_commands.Group)
                    )
                }
                assert {"c", "clip"} <= slash_names

                ctx_menus = {
                    c.name
                    for c in app_cmds
                    if isinstance(c, discord.app_commands.ContextMenu)
                }
                assert "Save as Clip" in ctx_menus
            finally:
                await bot.close()


if __name__ == "__main__":
    unittest.main()
