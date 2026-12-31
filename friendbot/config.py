from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

DEFAULT_BOT_PREFIX = "?"
DEFAULT_BOT_OWNER = "capyblud"
DEFAULT_DB_PATH = "~/.local/share/discord-bot/bot.db"
DEFAULT_LLM_URL = "http://127.0.0.1:8080"
DEFAULT_KOKORO_ASSETS = "~/.local/share/kokoro"
DEFAULT_IMAGE_MODELS = "~/.local/share/discord-bot/models"
DEFAULT_IMAGE_PORT = "18234"
DEFAULT_IMAGE_SIZE = 256
DEFAULT_IMAGE_STEPS = 1
DEFAULT_IMAGE_SUPER_SIZE = 384
DEFAULT_IMAGE_SUPER_STEPS = 2

_TRUTHY: frozenset[str] = frozenset({"1", "true", "yes", "on"})
_FALSY: frozenset[str] = frozenset({"0", "false", "no", "off"})
_WILDCARD_TOKENS: frozenset[str] = frozenset({"*", "all"})
_DISABLE_TOKENS: frozenset[str] = frozenset({"none", "off", "false", "0"})
_REPLACE_PREFIXES: tuple[str, ...] = ("=", "only:", "replace:")


def env_flag(name: str, *, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().casefold()
    if not raw:
        return default
    if raw in _TRUTHY:
        return True
    if raw in _FALSY:
        return False
    return default


def env_int(
    name: str,
    default: int,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        value = default
    else:
        try:
            value = int(raw)
        except ValueError:
            value = default
    if minimum is not None:
        value = max(minimum, value)
    if maximum is not None:
        value = min(maximum, value)
    return value


def bot_prefix() -> str:
    return os.environ.get("BOT_PREFIX", "").strip() or DEFAULT_BOT_PREFIX


def bot_owner_name() -> str:
    return os.environ.get("BOT_OWNER_NAME", "").strip() or DEFAULT_BOT_OWNER


def db_path() -> Path:
    raw = os.environ.get("DISCORD_BOT_DB", "").strip() or DEFAULT_DB_PATH
    return Path(raw).expanduser()


def _parse_id_csv(raw: str) -> frozenset[int]:
    ids: set[int] = set()
    for part in raw.split(","):
        cleaned = part.strip()
        if cleaned.isdigit():
            ids.add(int(cleaned))
    return frozenset(ids)


def allowed_channels_map(
    defaults: Mapping[int, frozenset[int]],
) -> dict[int, frozenset[int]]:
    raw = os.environ.get("ALLOWED_CHANNELS")
    if raw is None or not raw.strip():
        return dict(defaults)
    cleaned = raw.strip()
    low = cleaned.casefold()
    if low in {"none", "off", "*", "all"}:
        return {}
    merged: dict[int, set[int]] = {}
    for entry in cleaned.replace("\n", ";").split(";"):
        chunk = entry.strip()
        if not chunk or ":" not in chunk:
            continue
        guild_raw, chans_raw = chunk.split(":", 1)
        guild_text = guild_raw.strip()
        if not guild_text.isdigit():
            continue
        chan_ids = _parse_id_csv(chans_raw)
        if not chan_ids:
            continue
        merged.setdefault(int(guild_text), set()).update(chan_ids)
    return {gid: frozenset(cids) for gid, cids in merged.items()}


def managed_channels(defaults: Mapping[int, frozenset[int]]) -> frozenset[int]:
    base = set().union(*allowed_channels_map(defaults).values())
    extra = _parse_id_csv(os.environ.get("MANAGED_CHANNEL_IDS", ""))
    return frozenset(base | extra)


def super_guilds_config(defaults: frozenset[int]) -> tuple[bool, frozenset[int]]:
    raw = os.environ.get("SUPER_GUILD_IDS", "").strip()
    if not raw:
        return False, defaults
    low = raw.casefold()
    if low in {"none", "off"}:
        return False, frozenset()
    if low in _WILDCARD_TOKENS:
        return True, frozenset()
    replace_defaults = False
    body = raw
    for prefix in _REPLACE_PREFIXES:
        if low.startswith(prefix):
            replace_defaults = True
            body = raw[len(prefix) :].strip()
            break
    tokens = [part.strip() for part in body.split(",") if part.strip()]
    if any(token.casefold() in _WILDCARD_TOKENS for token in tokens):
        return True, frozenset()
    parsed = {int(token) for token in tokens if token.isdigit()}
    if replace_defaults:
        return False, frozenset(parsed)
    return False, frozenset(set(defaults) | parsed)


def tester_identity(default_id: int, default_username: str) -> tuple[int | None, str]:
    id_set = "PURGE_TESTER_USER_ID" in os.environ
    name_set = "PURGE_TESTER_USERNAME" in os.environ
    if not id_set and not name_set:
        return default_id, default_username.casefold()
    if id_set:
        raw_id = os.environ["PURGE_TESTER_USER_ID"].strip()
        if raw_id.casefold() in _DISABLE_TOKENS or not raw_id:
            uid: int | None = None
        elif raw_id.isdigit() and int(raw_id) > 0:
            uid = int(raw_id)
        else:
            uid = None
        raw_name = os.environ.get("PURGE_TESTER_USERNAME", "").strip()
        uname = (
            ""
            if not raw_name or raw_name.casefold() in _DISABLE_TOKENS
            else raw_name.casefold()
        )
        return uid, uname
    raw_name = os.environ["PURGE_TESTER_USERNAME"].strip()
    if not raw_name or raw_name.casefold() in _DISABLE_TOKENS:
        return None, ""
    return default_id, raw_name.casefold()


def llm_url() -> str:
    if "LLM_URL" not in os.environ:
        return DEFAULT_LLM_URL
    return os.environ["LLM_URL"].strip().rstrip("/")


def llm_api_key() -> str:
    return os.environ.get("LLM_API_KEY", "").strip()


def llm_model() -> str:
    return os.environ.get("LLM_MODEL", "").strip()


def llm_fallback_gemini() -> bool:
    return env_flag("LLM_FALLBACK_GEMINI", default=False)


def ffmpeg_bin() -> str:
    return (
        os.environ.get("KOKORO_FFMPEG", "").strip()
        or os.environ.get("FFMPEG_BIN", "").strip()
        or "ffmpeg"
    )


def ytdlp_bin() -> str:
    return os.environ.get("YTDLP_BIN", "").strip() or "yt-dlp"


def default_worker_threads(
    env_var: str,
    *,
    cap: int = 4,
    default: int | None = None,
) -> int:
    fallback = (
        default if default is not None else max(1, min(cap, (os.cpu_count() or 2) // 2))
    )
    return env_int(env_var, fallback, minimum=1, maximum=8)


def kokoro_enabled() -> bool:
    return env_flag("KOKORO_ENABLED", default=True)


def kokoro_assets() -> Path:
    raw = os.environ.get("KOKORO_ASSETS", "").strip() or DEFAULT_KOKORO_ASSETS
    return Path(raw).expanduser()


def kokoro_threads() -> int:
    default_count = min(2, max(1, os.cpu_count() or 2))
    return default_worker_threads("KOKORO_THREADS", cap=2, default=default_count)


def voice_fallback_gemini() -> bool:
    return env_flag("VOICE_FALLBACK_GEMINI", default=False)


def image_backend() -> str:
    raw = os.environ.get("IMAGE_BACKEND", "").strip().casefold()
    if raw in {"", "auto"}:
        return "auto"
    if raw == "local":
        return "local"
    if raw == "gemini":
        return "gemini"
    if raw in {"off", "disabled", "none", "0", "false"}:
        return "off"
    return "auto"


def image_url() -> str:
    return os.environ.get("IMAGE_URL", "").strip().rstrip("/")


def image_port() -> str:
    return os.environ.get("IMAGE_PORT", "").strip() or DEFAULT_IMAGE_PORT


def image_models_dir() -> Path:
    raw = os.environ.get("IMAGE_MODELS", "").strip() or DEFAULT_IMAGE_MODELS
    return Path(raw).expanduser()


def image_server_bin() -> str:
    return os.environ.get("IMAGE_SERVER_BIN", "").strip()


def image_threads() -> int | None:
    raw = os.environ.get("IMAGE_THREADS", "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return max(1, min(32, value))


def image_size() -> int:
    return env_int("IMAGE_SIZE", DEFAULT_IMAGE_SIZE, minimum=64, maximum=1024)


def image_steps() -> int:
    return env_int("IMAGE_STEPS", DEFAULT_IMAGE_STEPS, minimum=1, maximum=50)


def image_super_size() -> int:
    return env_int(
        "IMAGE_SUPER_SIZE", DEFAULT_IMAGE_SUPER_SIZE, minimum=64, maximum=1024
    )


def image_super_steps() -> int:
    return env_int(
        "IMAGE_SUPER_STEPS", DEFAULT_IMAGE_SUPER_STEPS, minimum=1, maximum=50
    )
