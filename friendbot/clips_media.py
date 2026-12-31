"""Media validation, SSRF-safe ingestion, and content-addressed blob stores."""

from __future__ import annotations

import asyncio
import collections
import contextlib
import datetime
import hashlib
import hmac
import ipaddress
import os
import re
import shutil
import socket
import struct
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from urllib.parse import quote, urlparse

import aiohttp
from aiohttp.abc import AbstractResolver, ResolveResult

DISCORD_MEDIA_HOSTS: frozenset[str] = frozenset(
    {
        "cdn.discordapp.com",
        "media.discordapp.net",
    }
)
GIF_EMBED_HOSTS: frozenset[str] = frozenset(
    {
        "media.tenor.com",
        "c.tenor.com",
        "media.giphy.com",
        "i.giphy.com",
        "media0.giphy.com",
        "media1.giphy.com",
        "media2.giphy.com",
        "media3.giphy.com",
        "media4.giphy.com",
    }
)
ALL_ALLOWED_MEDIA_HOSTS: frozenset[str] = DISCORD_MEDIA_HOSTS | GIF_EMBED_HOSTS

MAX_IMAGE_PIXELS = 40_000_000  # 40 MP decompression-bomb guard
MAX_IMAGE_DIM = 16_384
STREAM_CHUNK_BYTES = 64 * 1024
SNIFF_HEADER_BYTES = 64 * 1024
HOT_CACHE_MAX_ITEM_BYTES = 5 * 1024 * 1024  # 5 MiB
HOT_CACHE_MAX_TOTAL_BYTES = 64 * 1024 * 1024  # 64 MiB in-memory LRU for S3
DEFAULT_DOWNLOAD_CONCURRENCY = 4

_CGNAT_NET = ipaddress.IPv4Network("100.64.0.0/10")
_BLOB_KEY_RE = re.compile(r"^blobs/[0-9a-f]{2}/[0-9a-f]{2}/[0-9a-f]{64}$")
_SAFE_FILENAME_CHAR_RE = re.compile(r"[^A-Za-z0-9._-]+")

_MIME_DEFAULT_EXT: dict[str, str] = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/gif": ".gif",
    "image/webp": ".webp",
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/webm": ".webm",
    "audio/mpeg": ".mp3",
    "audio/ogg": ".ogg",
    "audio/wav": ".wav",
    "audio/mp4": ".m4a",
    "audio/flac": ".flac",
}
_MIME_ALLOWED_EXTS: dict[str, frozenset[str]] = {
    "image/png": frozenset({".png", ".apng"}),
    "image/jpeg": frozenset({".jpg", ".jpeg"}),
    "image/gif": frozenset({".gif"}),
    "image/webp": frozenset({".webp"}),
    "video/mp4": frozenset({".mp4", ".m4v"}),
    "video/quicktime": frozenset({".mov", ".mp4"}),
    "video/webm": frozenset({".webm"}),
    "audio/mpeg": frozenset({".mp3"}),
    "audio/ogg": frozenset({".ogg", ".opus"}),
    "audio/wav": frozenset({".wav"}),
    "audio/mp4": frozenset({".m4a", ".mp4"}),
    "audio/flac": frozenset({".flac"}),
}

_MP4_VIDEO_BRANDS: frozenset[bytes] = frozenset(
    {
        b"isom",
        b"iso2",
        b"iso3",
        b"iso4",
        b"iso5",
        b"iso6",
        b"mp41",
        b"mp42",
        b"avc1",
        b"M4V ",
        b"M4VH",
        b"M4VP",
        b"dash",
        b"msnv",
        b"f4v ",
        b"3gp4",
        b"3gp5",
        b"3gp6",
        b"3g2a",
    }
)
_MP4_AUDIO_BRANDS: frozenset[bytes] = frozenset({b"M4A ", b"M4B "})


class MediaError(Exception):
    """Base error for media validation, downloading, and storage."""


class SSRFBlockedError(MediaError):
    """Raised when an outbound media URL violates host, scheme, or IP rules."""


class MediaTooLargeError(MediaError):
    """Raised when a media stream exceeds the allowed file size cap."""


class UnsupportedMediaError(MediaError):
    """Raised when magic-byte sniffing or dimension checks reject a file."""


class MediaDownloadError(MediaError):
    """Raised when an upstream media download fails."""


@dataclass(frozen=True, slots=True)
class SniffedMedia:
    mime_type: str
    width: int | None = None
    height: int | None = None


@dataclass(frozen=True, slots=True)
class IngestedBlob:
    sha256: str
    storage_key: str
    mime_type: str
    byte_size: int
    width: int | None = None
    height: int | None = None
    deduplicated: bool = False


def blob_storage_key(sha256_hex: str) -> str:
    h = sha256_hex.lower()
    if len(h) != 64 or any(c not in "0123456789abcdef" for c in h):
        raise MediaError("Invalid SHA-256 hex digest.")
    return f"blobs/{h[:2]}/{h[2:4]}/{h}"


def _check_image_dims(width: int, height: int) -> None:
    if width <= 0 or height <= 0:
        raise UnsupportedMediaError("Image has invalid dimensions.")
    if width > MAX_IMAGE_DIM or height > MAX_IMAGE_DIM:
        raise UnsupportedMediaError(
            f"Image dimensions ({width}x{height}) exceed safety limit."
        )
    if width * height > MAX_IMAGE_PIXELS:
        raise UnsupportedMediaError(
            f"Image resolution ({width}x{height}) exceeds 40 MP safety limit."
        )


def _jpeg_dimensions(data: bytes) -> tuple[int, int] | None:
    idx = 2
    n = len(data)
    while idx + 4 <= n:
        if data[idx] != 0xFF:
            idx += 1
            continue
        while idx < n and data[idx] == 0xFF:
            idx += 1
        if idx >= n:
            break
        marker = data[idx]
        idx += 1
        if marker in (0xD8, 0xD9, 0x01) or 0xD0 <= marker <= 0xD7:
            continue
        if idx + 2 > n:
            break
        seg_len = struct.unpack(">H", data[idx : idx + 2])[0]
        if seg_len < 2 or idx + seg_len > n:
            break
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB):
            if idx + 7 <= n:
                height, width = struct.unpack(">HH", data[idx + 3 : idx + 7])
                return width, height
            break
        idx += seg_len
    return None


def _webp_dimensions(data: bytes) -> tuple[int, int] | None:
    if len(data) < 30:
        return None
    chunk_type = data[12:16]
    if chunk_type == b"VP8X" and len(data) >= 30:
        w = 1 + int.from_bytes(data[24:27], "little")
        h = 1 + int.from_bytes(data[27:30], "little")
        return w, h
    if chunk_type == b"VP8 " and len(data) >= 30 and data[23:26] == b"\x9d\x01\x2a":
        w, h = struct.unpack("<HH", data[26:30])
        return w & 0x3FFF, h & 0x3FFF
    if chunk_type == b"VP8L" and len(data) >= 25 and data[20] == 0x2F:
        bits = struct.unpack("<I", data[21:25])[0]
        w = (bits & 0x3FFF) + 1
        h = ((bits >> 14) & 0x3FFF) + 1
        return w, h
    return None


def sniff_media_header(data: bytes) -> SniffedMedia:
    """Validate media bytes by magic header and image bounds (never trusts filename)."""
    if len(data) < 12:
        raise UnsupportedMediaError("File is too small to be valid media.")

    # Reject text/markup/script/executable/archive signatures explicitly
    leading = data[:256].lstrip()
    low_lead = leading[:64].lower()
    if low_lead.startswith((b"<svg", b"<!doctype", b"<html", b"<?xml", b"<script")):
        raise UnsupportedMediaError("HTML/SVG/XML files are not allowed in clips.")
    if data[:4] in (b"\x7fELF", b"%PDF", b"PK\x03\x04", b"Rar!", b"\xfe\xed\xfa\xce"):
        raise UnsupportedMediaError("Executable, archive, or PDF files are blocked.")
    if data[:2] in (b"MZ", b"#!"):
        raise UnsupportedMediaError("Executable or script files are blocked.")

    # PNG / APNG
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24 and data[12:16] == b"IHDR":
        w, h = struct.unpack(">II", data[16:24])
        _check_image_dims(w, h)
        return SniffedMedia(mime_type="image/png", width=w, height=h)

    # GIF87a / GIF89a
    if data[:6] in (b"GIF87a", b"GIF89a") and len(data) >= 10:
        w, h = struct.unpack("<HH", data[6:10])
        _check_image_dims(w, h)
        return SniffedMedia(mime_type="image/gif", width=w, height=h)

    # JPEG
    if data[:3] == b"\xff\xd8\xff":
        dims = _jpeg_dimensions(data)
        if dims is not None:
            _check_image_dims(dims[0], dims[1])
            return SniffedMedia(mime_type="image/jpeg", width=dims[0], height=dims[1])
        return SniffedMedia(mime_type="image/jpeg")

    # WebP
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        dims = _webp_dimensions(data)
        if dims is not None:
            _check_image_dims(dims[0], dims[1])
            return SniffedMedia(mime_type="image/webp", width=dims[0], height=dims[1])
        return SniffedMedia(mime_type="image/webp")

    # WAV
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return SniffedMedia(mime_type="audio/wav")

    # ISO-BMFF (MP4 / MOV / M4A)
    if len(data) >= 12 and data[4:8] == b"ftyp":
        major = data[8:12]
        if major == b"qt  ":
            return SniffedMedia(mime_type="video/quicktime")
        if major in _MP4_AUDIO_BRANDS:
            return SniffedMedia(mime_type="audio/mp4")
        if major in _MP4_VIDEO_BRANDS:
            return SniffedMedia(mime_type="video/mp4")
        # Check compatible brands list within ftyp box
        box_size = min(len(data), struct.unpack(">I", data[0:4])[0])
        compat = data[16:box_size]
        for off in range(0, len(compat) - 3, 4):
            brand = compat[off : off + 4]
            if brand in _MP4_VIDEO_BRANDS:
                return SniffedMedia(mime_type="video/mp4")
            if brand == b"qt  ":
                return SniffedMedia(mime_type="video/quicktime")
            if brand in _MP4_AUDIO_BRANDS:
                return SniffedMedia(mime_type="audio/mp4")
        raise UnsupportedMediaError("Unsupported ISO media container brand.")

    # WebM / Matroska EBML
    if data[:4] == b"\x1a\x45\xdf\xa3" and b"webm" in data[:128].lower():
        return SniffedMedia(mime_type="video/webm")

    # OGG / Opus
    if data[:4] == b"OggS":
        return SniffedMedia(mime_type="audio/ogg")

    # FLAC
    if data[:4] == b"fLaC":
        return SniffedMedia(mime_type="audio/flac")

    # MP3 (ID3 tag or MPEG frame sync)
    if data[:3] == b"ID3" or (data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
        return SniffedMedia(mime_type="audio/mpeg")

    raise UnsupportedMediaError(
        "Unsupported file type. Only PNG, JPG, GIF, WebP, MP4, MOV, WebM, "
        "MP3, OGG, WAV, M4A, and FLAC media are allowed."
    )


def sanitize_filename(
    raw_name: str,
    mime_type: str,
    *,
    is_spoiler: bool = False,
) -> str:
    """Produce a safe basename matching the sniffed MIME type and spoiler flag."""
    leaf = raw_name.replace("\\", "/").split("/")[-1]
    leaf = leaf.replace("\x00", "").strip()
    spoiler = is_spoiler or leaf.startswith("SPOILER_")
    if leaf.startswith("SPOILER_"):
        leaf = leaf[len("SPOILER_") :]

    stem, dot, ext = leaf.rpartition(".")
    if not dot or not stem:
        stem, ext_lower = leaf or "clip", ""
    else:
        ext_lower = f".{ext.lower()}"

    clean_stem = _SAFE_FILENAME_CHAR_RE.sub("_", stem).strip("._-") or "clip"
    allowed_exts = _MIME_ALLOWED_EXTS.get(mime_type, frozenset())
    safe_ext = (
        ext_lower
        if ext_lower in allowed_exts
        else _MIME_DEFAULT_EXT.get(mime_type, ".bin")
    )

    prefix = "SPOILER_" if spoiler else ""
    max_stem = max(1, 100 - len(prefix) - len(safe_ext))
    return f"{prefix}{clean_stem[:max_stem]}{safe_ext}"


def is_public_ip(ip_str: str) -> bool:
    """Return True only for globally routable unicast IPs (blocks private/local)."""
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    if isinstance(addr, ipaddress.IPv4Address) and addr in _CGNAT_NET:
        return False
    return bool(
        addr.is_global
        and not addr.is_private
        and not addr.is_loopback
        and not addr.is_link_local
        and not addr.is_multicast
        and not addr.is_reserved
        and not addr.is_unspecified
    )


def validate_media_url(
    url: str,
    *,
    allowed_hosts: frozenset[str] = ALL_ALLOWED_MEDIA_HOSTS,
    allow_http_for_tests: bool = False,
) -> str:
    """Validate URL scheme, port, credentials, and exact host allowlist."""
    parsed = urlparse(url.strip())
    allowed_schemes = {"https", "http"} if allow_http_for_tests else {"https"}
    if parsed.scheme.lower() not in allowed_schemes:
        raise SSRFBlockedError("Only HTTPS media URLs are permitted.")
    if parsed.username is not None or parsed.password is not None:
        raise SSRFBlockedError("Credentials in media URLs are forbidden.")
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host or host not in allowed_hosts:
        raise SSRFBlockedError(f"Media host `{host or 'unknown'}` is not allowlisted.")
    if not allow_http_for_tests and parsed.port not in (None, 443):
        raise SSRFBlockedError("Non-443 ports are forbidden for media downloads.")
    return parsed.geturl()


class SSRFValidatingResolver(AbstractResolver):
    """aiohttp DNS resolver pinning public IPs to block SSRF & DNS rebinding."""

    def __init__(self, *, allow_private_ips: bool = False) -> None:
        self._allow_private_ips = allow_private_ips

    async def resolve(
        self,
        host: str,
        port: int = 0,
        family: socket.AddressFamily = socket.AF_UNSPEC,
    ) -> list[ResolveResult]:
        loop = asyncio.get_running_loop()
        infos = await loop.getaddrinfo(
            host,
            port,
            type=socket.SOCK_STREAM,
            family=family,
        )
        results: list[ResolveResult] = []
        for fam, _socktype, proto, _canon, sockaddr in infos:
            ip_str = str(sockaddr[0])
            if not self._allow_private_ips and not is_public_ip(ip_str):
                raise SSRFBlockedError(
                    f"Blocked non-public resolved IP for host `{host}`."
                )
            results.append(
                ResolveResult(
                    hostname=host,
                    host=ip_str,
                    port=int(sockaddr[1]),
                    family=fam,
                    proto=proto,
                    flags=socket.AI_NUMERICHOST,
                )
            )
        if not results:
            raise MediaDownloadError(f"DNS lookup returned no addresses for `{host}`.")
        return results

    async def close(self) -> None:
        return None


class BlobStore(Protocol):
    async def exists(self, storage_key: str) -> bool: ...

    async def put_file_if_absent(
        self, storage_key: str, source_path: Path, sha256_hex: str, mime_type: str
    ) -> bool:
        """Store file atomically if absent; return True if written, False if deduped."""
        ...

    async def read_bytes(self, storage_key: str) -> bytes: ...

    async def delete(self, storage_key: str) -> None: ...

    async def close(self) -> None: ...


def _validate_storage_key(storage_key: str) -> str:
    if not _BLOB_KEY_RE.fullmatch(storage_key):
        raise MediaError("Invalid content-addressed blob key.")
    return storage_key


class LocalBlobStore:
    """Content-addressed local filesystem blob store (beside writable bot.db)."""

    def __init__(self, root: Path, *, cleanup_on_close: bool = False) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._cleanup_on_close = cleanup_on_close

    def path_for(self, storage_key: str) -> Path:
        key = _validate_storage_key(storage_key)
        dest = (self.root / key).resolve()
        if not dest.is_relative_to(self.root):
            raise MediaError("Blob path escaped storage root.")
        return dest

    async def exists(self, storage_key: str) -> bool:
        return self.path_for(storage_key).is_file()

    async def put_file_if_absent(
        self, storage_key: str, source_path: Path, sha256_hex: str, mime_type: str
    ) -> bool:
        del sha256_hex, mime_type
        dest = self.path_for(storage_key)
        if dest.is_file():
            return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.parent / f".tmp.{uuid.uuid4().hex}"
        try:
            with source_path.open("rb") as src, tmp.open("wb") as out:
                while chunk := src.read(STREAM_CHUNK_BYTES):
                    out.write(chunk)
            with contextlib.suppress(OSError):
                os.chmod(tmp, 0o600)
            os.replace(tmp, dest)
            return True
        finally:
            if tmp.exists():
                with contextlib.suppress(OSError):
                    tmp.unlink()

    async def read_bytes(self, storage_key: str) -> bytes:
        path = self.path_for(storage_key)
        if not path.is_file():
            raise FileNotFoundError(f"Missing clip blob: {storage_key}")
        return await asyncio.to_thread(path.read_bytes)

    async def delete(self, storage_key: str) -> None:
        path = self.path_for(storage_key)
        with contextlib.suppress(FileNotFoundError):
            path.unlink()

    async def close(self) -> None:
        if self._cleanup_on_close:
            shutil.rmtree(self.root, ignore_errors=True)


def _hmac_sha256(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def _sigv4_headers(
    *,
    method: str,
    endpoint_url: str,
    bucket: str,
    key: str,
    region: str,
    access_key: str,
    secret_key: str,
    payload_sha256: str,
    extra_headers: dict[str, str] | None = None,
    now: datetime.datetime | None = None,
) -> tuple[str, dict[str, str]]:
    parsed = urlparse(endpoint_url.rstrip("/"))
    host = parsed.netloc
    base_path = parsed.path.rstrip("/")
    canonical_uri = quote(f"{base_path}/{bucket}/{key.lstrip('/')}", safe="/-_.~")
    url = f"{parsed.scheme}://{host}{canonical_uri}"

    dt = now or datetime.datetime.now(datetime.UTC)
    amz_date = dt.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = dt.strftime("%Y%m%d")

    headers_lower: dict[str, str] = {
        "host": host,
        "x-amz-content-sha256": payload_sha256,
        "x-amz-date": amz_date,
    }
    for k, v in (extra_headers or {}).items():
        headers_lower[k.lower()] = v.strip()

    sorted_keys = sorted(headers_lower)
    canonical_headers = "".join(f"{k}:{headers_lower[k]}\n" for k in sorted_keys)
    signed_headers = ";".join(sorted_keys)
    canonical_request = "\n".join(
        [
            method.upper(),
            canonical_uri,
            "",
            canonical_headers,
            signed_headers,
            payload_sha256,
        ]
    )
    scope = f"{date_stamp}/{region}/s3/aws4_request"
    string_to_sign = "\n".join(
        [
            "AWS4-HMAC-SHA256",
            amz_date,
            scope,
            hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
        ]
    )
    k_date = _hmac_sha256(f"AWS4{secret_key}".encode(), date_stamp)
    k_region = _hmac_sha256(k_date, region)
    k_service = _hmac_sha256(k_region, "s3")
    k_signing = _hmac_sha256(k_service, "aws4_request")
    signature = hmac.new(
        k_signing, string_to_sign.encode("utf-8"), hashlib.sha256
    ).hexdigest()

    out_headers = dict(headers_lower)
    out_headers.pop("host", None)
    out_headers["authorization"] = (
        f"AWS4-HMAC-SHA256 Credential={access_key}/{scope}, "
        f"SignedHeaders={signed_headers}, Signature={signature}"
    )
    return url, out_headers


class S3BlobStore:
    """Zero-dependency S3/R2/MinIO blob store using SigV4 + hot LRU cache."""

    def __init__(
        self,
        *,
        endpoint: str,
        bucket: str,
        access_key: str,
        secret_key: str,
        region: str = "auto",
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.bucket = bucket
        self.access_key = access_key
        self.secret_key = secret_key
        self.region = region
        self._session: aiohttp.ClientSession | None = None
        self._cache: collections.OrderedDict[str, bytes] = collections.OrderedDict()
        self._cache_bytes = 0

    def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(connect=5.0, total=60.0)
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self._session

    def _cache_put(self, key: str, data: bytes) -> None:
        if len(data) > HOT_CACHE_MAX_ITEM_BYTES:
            return
        old = self._cache.pop(key, None)
        if old is not None:
            self._cache_bytes -= len(old)
        while self._cache and self._cache_bytes + len(data) > HOT_CACHE_MAX_TOTAL_BYTES:
            _, evicted = self._cache.popitem(last=False)
            self._cache_bytes -= len(evicted)
        self._cache[key] = data
        self._cache_bytes += len(data)

    async def exists(self, storage_key: str) -> bool:
        key = _validate_storage_key(storage_key)
        empty_hash = hashlib.sha256(b"").hexdigest()
        url, headers = _sigv4_headers(
            method="HEAD",
            endpoint_url=self.endpoint,
            bucket=self.bucket,
            key=key,
            region=self.region,
            access_key=self.access_key,
            secret_key=self.secret_key,
            payload_sha256=empty_hash,
        )
        async with self._get_session().head(url, headers=headers) as resp:
            return resp.status == 200

    async def put_file_if_absent(
        self, storage_key: str, source_path: Path, sha256_hex: str, mime_type: str
    ) -> bool:
        key = _validate_storage_key(storage_key)
        if await self.exists(key):
            return False
        data = await asyncio.to_thread(source_path.read_bytes)
        url, headers = _sigv4_headers(
            method="PUT",
            endpoint_url=self.endpoint,
            bucket=self.bucket,
            key=key,
            region=self.region,
            access_key=self.access_key,
            secret_key=self.secret_key,
            payload_sha256=sha256_hex,
            extra_headers={
                "content-type": mime_type,
                "if-none-match": "*",
            },
        )
        async with self._get_session().put(url, headers=headers, data=data) as resp:
            if resp.status == 412:
                return False
            if resp.status not in (200, 201, 204):
                body = await resp.text()
                raise MediaError(f"S3 PUT failed ({resp.status}): {body[:200]}")
        self._cache_put(key, data)
        return True

    async def read_bytes(self, storage_key: str) -> bytes:
        key = _validate_storage_key(storage_key)
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached
        empty_hash = hashlib.sha256(b"").hexdigest()
        url, headers = _sigv4_headers(
            method="GET",
            endpoint_url=self.endpoint,
            bucket=self.bucket,
            key=key,
            region=self.region,
            access_key=self.access_key,
            secret_key=self.secret_key,
            payload_sha256=empty_hash,
        )
        async with self._get_session().get(url, headers=headers) as resp:
            if resp.status == 404:
                raise FileNotFoundError(f"Missing S3 clip blob: {key}")
            if resp.status != 200:
                raise MediaError(f"S3 GET failed ({resp.status}) for {key}")
            data = await resp.read()
        self._cache_put(key, data)
        return data

    async def delete(self, storage_key: str) -> None:
        key = _validate_storage_key(storage_key)
        old = self._cache.pop(key, None)
        if old is not None:
            self._cache_bytes -= len(old)
        empty_hash = hashlib.sha256(b"").hexdigest()
        url, headers = _sigv4_headers(
            method="DELETE",
            endpoint_url=self.endpoint,
            bucket=self.bucket,
            key=key,
            region=self.region,
            access_key=self.access_key,
            secret_key=self.secret_key,
            payload_sha256=empty_hash,
        )
        async with self._get_session().delete(url, headers=headers) as resp:
            if resp.status not in (200, 204, 404):
                raise MediaError(f"S3 DELETE failed ({resp.status}) for {key}")

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
            self._session = None


def build_blob_store(db_path: Path | None) -> BlobStore:
    """Select S3/R2 when configured via env vars, else local store beside bot.db."""
    endpoint = os.environ.get("CLIPS_S3_ENDPOINT", "").strip()
    bucket = os.environ.get("CLIPS_S3_BUCKET", "").strip()
    if endpoint and bucket:
        access_key = os.environ.get("CLIPS_S3_ACCESS_KEY_ID", "").strip()
        secret_key = os.environ.get("CLIPS_S3_SECRET_ACCESS_KEY", "").strip()
        region = os.environ.get("CLIPS_S3_REGION", "auto").strip() or "auto"
        return S3BlobStore(
            endpoint=endpoint,
            bucket=bucket,
            access_key=access_key,
            secret_key=secret_key,
            region=region,
        )
    override = os.environ.get("DISCORD_BOT_CLIPS_DIR", "").strip()
    if override:
        return LocalBlobStore(Path(override).expanduser())
    if db_path is not None:
        return LocalBlobStore(db_path.parent / "clips_blobs")
    return LocalBlobStore(
        Path(tempfile.mkdtemp(prefix="capybot-clips-")), cleanup_on_close=True
    )


class MediaDownloader:
    """SSRF-hardened streaming media downloader with SHA-256 & magic-byte checks."""

    def __init__(
        self,
        blob_store: BlobStore,
        *,
        allowed_hosts: frozenset[str] = ALL_ALLOWED_MEDIA_HOSTS,
        allow_private_ips_for_tests: bool = False,
        allow_http_for_tests: bool = False,
        max_concurrency: int = DEFAULT_DOWNLOAD_CONCURRENCY,
    ) -> None:
        self.blob_store = blob_store
        self.allowed_hosts = allowed_hosts
        self._allow_private_ips = allow_private_ips_for_tests
        self._allow_http = allow_http_for_tests
        self._sem = asyncio.Semaphore(max(1, max_concurrency))
        self._session: aiohttp.ClientSession | None = None

    def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            connector = aiohttp.TCPConnector(
                resolver=SSRFValidatingResolver(
                    allow_private_ips=self._allow_private_ips
                ),
                limit=16,
            )
            timeout = aiohttp.ClientTimeout(connect=5.0, total=30.0)
            self._session = aiohttp.ClientSession(
                connector=connector,
                timeout=timeout,
            )
        return self._session

    async def ingest_url(
        self,
        url: str,
        *,
        max_bytes: int,
        allowed_hosts: frozenset[str] | None = None,
    ) -> IngestedBlob:
        """Stream-validate, hash, and store a media URL into ``blob_store``."""
        hosts = self.allowed_hosts if allowed_hosts is None else allowed_hosts
        safe_url = validate_media_url(
            url,
            allowed_hosts=hosts,
            allow_http_for_tests=self._allow_http,
        )

        async with self._sem:
            session = self._get_session()
            tmp_fd, tmp_name = tempfile.mkstemp(prefix="capy-clip-ingest-")
            tmp_path = Path(tmp_name)
            try:
                os.close(tmp_fd)
                async with session.get(safe_url, allow_redirects=False) as resp:
                    if 300 <= resp.status < 400:
                        raise SSRFBlockedError(
                            "Redirects are blocked for media downloads."
                        )
                    if resp.status != 200:
                        raise MediaDownloadError(
                            f"Upstream media fetch returned HTTP {resp.status}."
                        )
                    declared_len = resp.content_length
                    if declared_len is not None and declared_len > max_bytes:
                        raise MediaTooLargeError(
                            f"File exceeds the {max_bytes // (1024 * 1024)} MiB limit."
                        )

                    hasher = hashlib.sha256()
                    header_buf = bytearray()
                    total = 0
                    with tmp_path.open("wb") as out:
                        async for chunk in resp.content.iter_chunked(
                            STREAM_CHUNK_BYTES
                        ):
                            total += len(chunk)
                            if total > max_bytes:
                                raise MediaTooLargeError(
                                    "File exceeded the "
                                    f"{max_bytes // (1024 * 1024)} MiB limit "
                                    "while streaming."
                                )
                            if len(header_buf) < SNIFF_HEADER_BYTES:
                                take = SNIFF_HEADER_BYTES - len(header_buf)
                                header_buf.extend(chunk[:take])
                            hasher.update(chunk)
                            out.write(chunk)

                if total <= 0:
                    raise UnsupportedMediaError("Downloaded media file was empty.")
                sniffed = sniff_media_header(bytes(header_buf))
                digest = hasher.hexdigest()
                key = blob_storage_key(digest)
                newly_written = await self.blob_store.put_file_if_absent(
                    key, tmp_path, digest, sniffed.mime_type
                )
                return IngestedBlob(
                    sha256=digest,
                    storage_key=key,
                    mime_type=sniffed.mime_type,
                    byte_size=total,
                    width=sniffed.width,
                    height=sniffed.height,
                    deduplicated=not newly_written,
                )
            except (aiohttp.ClientError, TimeoutError) as exc:
                if isinstance(exc.__cause__, SSRFBlockedError):
                    raise exc.__cause__ from exc
                raise MediaDownloadError(f"Failed to download media: {exc}") from exc
            finally:
                with contextlib.suppress(OSError):
                    tmp_path.unlink()

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
            self._session = None
