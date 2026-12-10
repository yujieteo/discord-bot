"""Cryptographic passcode-keyed save vault & optimistic concurrency for Adventure.

Passcodes are never persisted in plaintext. Each save slot is indexed by an
HMAC-SHA256 lookup digest keyed with an out-of-DB server pepper and verified
with per-slot salted ``hashlib.scrypt`` + ``hmac.compare_digest``.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import random
import re
import secrets
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from friendbot.adventure_engine import (
    AdventureState,
    EndingState,
    current_scene_title,
    deserialize_state,
    serialize_state,
)
from friendbot.storage_database import Database

MIN_PASSCODE_LEN = 4
MAX_PASSCODE_LEN = 64
SCRYPT_N = 1 << 14
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_LEN = 32
SALT_BYTES = 16
DEFAULT_PEPPER_PATH = Path("~/.config/discord-bot/adventure-pepper")

RATE_WINDOW_SECONDS = 300.0
RATE_MAX_FAILURES = 5
RATE_BASE_LOCKOUT = 30.0
RATE_MAX_LOCKOUT = 300.0

_SEP_RE = re.compile(r"[\s\-_]+")

PASSCODE_WORDS: tuple[str, ...] = (
    "ALDER",
    "AMBER",
    "ASHEN",
    "ASPEN",
    "BARK",
    "BASIN",
    "BELL",
    "BIRCH",
    "BLOOM",
    "BRAMBLE",
    "BRIAR",
    "BROOK",
    "CAIRN",
    "CAPY",
    "CEDAR",
    "CHIME",
    "CINDER",
    "CLAY",
    "CLOVER",
    "COPPER",
    "COVE",
    "CREEK",
    "CREST",
    "CROWN",
    "DAWN",
    "DELTA",
    "DEW",
    "DRIFT",
    "DUSK",
    "ECHO",
    "ELDER",
    "EMBER",
    "FEN",
    "FERN",
    "FLINT",
    "FOG",
    "FORD",
    "FORK",
    "FROST",
    "GALE",
    "GLADE",
    "GLEN",
    "GLINT",
    "GROVE",
    "HARBOR",
    "HEARTH",
    "HEATH",
    "HERON",
    "HOLLOW",
    "IVY",
    "JADE",
    "KILN",
    "LAGOON",
    "LANTERN",
    "LARCH",
    "LEDGE",
    "LILY",
    "LOAM",
    "LOCK",
    "MARSH",
    "MEADOW",
    "MILL",
    "MIRE",
    "MIST",
    "MOON",
    "MOSS",
    "NAVE",
    "NECTAR",
    "OAK",
    "OAR",
    "OTTER",
    "PEARL",
    "PEAT",
    "PEBBLE",
    "PIER",
    "PINE",
    "PLUME",
    "POND",
    "QUARTZ",
    "QUAY",
    "RAIN",
    "REED",
    "RELIC",
    "RIDGE",
    "RILL",
    "RIPPLE",
    "RIVER",
    "ROBIN",
    "RUNE",
    "RUSH",
    "SAGE",
    "SEDGE",
    "SHALE",
    "SHOAL",
    "SHORE",
    "SILVER",
    "SLATE",
    "SLUICE",
    "SMOKE",
    "SPARK",
    "SPIRE",
    "SPORE",
    "SPRING",
    "SPRUCE",
    "STALK",
    "STAR",
    "STONE",
    "STREAM",
    "TARN",
    "THORN",
    "TIDE",
    "TIMBER",
    "TOLL",
    "TORCH",
    "VALE",
    "VAULT",
    "VERDANT",
    "VINE",
    "WARD",
    "WATER",
    "WEIR",
    "WHEEL",
    "WICK",
    "WILLOW",
    "WIND",
    "WIRE",
    "WOOD",
    "WREN",
)


class AdventureStoreError(Exception):
    """Base error for save-vault operations."""


class PasscodeFormatError(AdventureStoreError):
    """Raised when a user-supplied passcode is empty, too short, or too long."""


class DuplicatePasscodeError(AdventureStoreError):
    """Raised when attempting to create or fork a save under an existing passcode."""


class InvalidPasscodeError(AdventureStoreError):
    """Raised when a passcode does not match any save slot."""


class RateLimitedError(AdventureStoreError):
    """Raised when a user has exceeded failed passcode attempts."""

    def __init__(self, retry_after: float) -> None:
        self.retry_after = max(1.0, retry_after)
        super().__init__(f"Too many attempts; wait {int(self.retry_after)}s.")


class StaleSaveError(AdventureStoreError):
    """Raised when optimistic version or active lease_gen no longer matches."""


@dataclass(frozen=True)
class AdventureSaveRecord:
    """Loaded metadata + deserialized state for one passcode-bound save slot."""

    slot_id: str
    guild_id: int
    version: int
    lease_gen: int
    owner_user_id: int
    scene_title: str
    turn: int
    ended: bool
    state: AdventureState
    created_at: int
    updated_at: int


def normalize_passcode(raw: str) -> str:
    """Normalize a passcode for canonical hashing without losing meaningful chars."""
    cleaned = _SEP_RE.sub("-", raw.strip()).strip("-").lower()
    if len(cleaned) < MIN_PASSCODE_LEN:
        raise PasscodeFormatError(
            f"Passcode must be at least {MIN_PASSCODE_LEN} characters."
        )
    if len(cleaned) > MAX_PASSCODE_LEN:
        raise PasscodeFormatError(
            f"Passcode must be at most {MAX_PASSCODE_LEN} characters."
        )
    return cleaned


def generate_passcode(rng: random.Random | None = None) -> str:
    """Mint a memorable high-entropy passcode like ``REED-4821-MOSS-BELL``."""
    picker = rng if rng is not None else secrets.SystemRandom()
    w1, w2, w3 = picker.sample(PASSCODE_WORDS, 3)
    digits = picker.randrange(1000, 10000)
    return f"{w1}-{digits}-{w2}-{w3}"


def _slot_lookup_id(pepper: bytes, guild_id: int, canonical: str) -> str:
    msg = f"{guild_id}:{canonical}".encode()
    return hmac.new(pepper, msg, hashlib.sha256).hexdigest()


def _scrypt_hash(canonical: str, salt: bytes) -> bytes:
    return hashlib.scrypt(
        canonical.encode(),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=SCRYPT_LEN,
    )


class PasscodeRateLimiter:
    """Per-user sliding-window failure tracker with exponential lockout."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._failures: dict[tuple[int, int], list[float]] = {}
        self._locked_until: dict[tuple[int, int], float] = {}

    def check(self, guild_id: int, user_id: int) -> None:
        key = (guild_id, user_id)
        now = self._clock()
        until = self._locked_until.get(key, 0.0)
        if now < until:
            raise RateLimitedError(until - now)

    def record_failure(self, guild_id: int, user_id: int) -> None:
        key = (guild_id, user_id)
        now = self._clock()
        cutoff = now - RATE_WINDOW_SECONDS
        recent = [t for t in self._failures.get(key, []) if t >= cutoff]
        recent.append(now)
        self._failures[key] = recent
        if len(recent) >= RATE_MAX_FAILURES:
            excess = len(recent) - RATE_MAX_FAILURES
            lockout = min(RATE_MAX_LOCKOUT, RATE_BASE_LOCKOUT * (2**excess))
            self._locked_until[key] = now + lockout

    def record_success(self, guild_id: int, user_id: int) -> None:
        key = (guild_id, user_id)
        self._failures.pop(key, None)
        self._locked_until.pop(key, None)


class AdventureStorage(Database):
    """SQLite mixin storing passcode-authenticated adventure saves."""

    _adventure_pepper_cache: bytes | None = None

    def _resolve_adventure_pepper(self, override: bytes | None = None) -> bytes:
        if override is not None:
            return override
        env = os.environ.get("ADVENTURE_PEPPER", "").strip()
        if env:
            return hashlib.sha256(env.encode()).digest()
        if self._adventure_pepper_cache is not None:
            return self._adventure_pepper_cache
        if self.path is None:
            self._adventure_pepper_cache = secrets.token_bytes(32)
            return self._adventure_pepper_cache
        # Prefer an admin-provisioned read-only config pepper if present;
        # otherwise persist next to the writable SQLite database (e.g. under
        # systemd ProtectHome=tmpfs where only ~/.local/share/discord-bot is
        # bind-mounted writable).
        config_pepper = DEFAULT_PEPPER_PATH.expanduser()
        if not os.environ.get("DISCORD_BOT_DB") and config_pepper.is_file():
            raw = config_pepper.read_bytes()
            if len(raw) >= 16:
                self._adventure_pepper_cache = raw
                return raw
        pepper_file = self.path.with_suffix(".adventure-pepper")
        if pepper_file.is_file():
            raw = pepper_file.read_bytes()
            if len(raw) >= 16:
                self._adventure_pepper_cache = raw
                return raw
        pepper_file.parent.mkdir(parents=True, exist_ok=True)
        generated = secrets.token_bytes(32)
        fd = os.open(pepper_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, generated)
        finally:
            os.close(fd)
        self._adventure_pepper_cache = generated
        return generated

    def create_adventure_save(
        self,
        *,
        guild_id: int,
        user_id: int,
        passcode: str,
        state: AdventureState,
        pepper: bytes | None = None,
        now: int | None = None,
    ) -> AdventureSaveRecord:
        """Create a brand-new passcode-bound save slot (rejects collisions)."""
        canonical = normalize_passcode(passcode)
        key = self._resolve_adventure_pepper(pepper)
        slot_id = _slot_lookup_id(key, guild_id, canonical)
        salt = secrets.token_bytes(SALT_BYTES)
        digest = _scrypt_hash(canonical, salt)
        ts = int(time.time()) if now is None else now
        title = current_scene_title(state)
        ended = 1 if isinstance(state.phase, EndingState) else 0
        payload = serialize_state(state)

        try:
            with self.db:
                self.db.execute(
                    """
                    INSERT INTO adventure_saves (
                        slot_id, guild_id, passcode_salt, passcode_hash,
                        version, lease_gen, owner_user_id, scene_title,
                        turn, ended, state_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, 1, 1, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        slot_id,
                        guild_id,
                        salt,
                        digest,
                        user_id,
                        title,
                        state.turn,
                        ended,
                        payload,
                        ts,
                        ts,
                    ),
                ).close()
        except sqlite3.IntegrityError as exc:
            raise DuplicatePasscodeError(
                "A save already uses that passcode — pick another or load it."
            ) from exc

        return AdventureSaveRecord(
            slot_id=slot_id,
            guild_id=guild_id,
            version=1,
            lease_gen=1,
            owner_user_id=user_id,
            scene_title=title,
            turn=state.turn,
            ended=bool(ended),
            state=state,
            created_at=ts,
            updated_at=ts,
        )

    def load_adventure_save(
        self,
        *,
        guild_id: int,
        user_id: int,
        passcode: str,
        rate_limiter: PasscodeRateLimiter | None = None,
        pepper: bytes | None = None,
        now: int | None = None,
    ) -> AdventureSaveRecord:
        """Verify passcode, acquire exclusive lease_gen, and return the save."""
        if rate_limiter is not None:
            rate_limiter.check(guild_id, user_id)

        try:
            canonical = normalize_passcode(passcode)
        except PasscodeFormatError as exc:
            if rate_limiter is not None:
                rate_limiter.record_failure(guild_id, user_id)
            raise InvalidPasscodeError("No save matched that passcode.") from exc

        key = self._resolve_adventure_pepper(pepper)
        slot_id = _slot_lookup_id(key, guild_id, canonical)
        row = self.db.execute(
            """
            SELECT slot_id, guild_id, passcode_salt, passcode_hash, version,
                   lease_gen, owner_user_id, scene_title, turn, ended,
                   state_json, created_at, updated_at
            FROM adventure_saves
            WHERE slot_id = ? AND guild_id = ?
            """,
            (slot_id, guild_id),
        ).fetchone()

        if row is None:
            if rate_limiter is not None:
                rate_limiter.record_failure(guild_id, user_id)
            raise InvalidPasscodeError("No save matched that passcode.")

        stored_salt = bytes(row[2])
        stored_hash = bytes(row[3])
        computed = _scrypt_hash(canonical, stored_salt)
        if not hmac.compare_digest(computed, stored_hash):
            if rate_limiter is not None:
                rate_limiter.record_failure(guild_id, user_id)
            raise InvalidPasscodeError("No save matched that passcode.")

        if rate_limiter is not None:
            rate_limiter.record_success(guild_id, user_id)

        ts = int(time.time()) if now is None else now
        new_lease = int(row[5]) + 1
        with self.db:
            self.db.execute(
                """
                UPDATE adventure_saves
                SET lease_gen = ?, owner_user_id = ?, updated_at = ?
                WHERE slot_id = ?
                """,
                (new_lease, user_id, ts, slot_id),
            ).close()

        state = deserialize_state(str(row[10]))
        return AdventureSaveRecord(
            slot_id=str(row[0]),
            guild_id=int(row[1]),
            version=int(row[4]),
            lease_gen=new_lease,
            owner_user_id=user_id,
            scene_title=str(row[7]),
            turn=int(row[8]),
            ended=bool(row[9]),
            state=state,
            created_at=int(row[11]),
            updated_at=ts,
        )

    def commit_adventure_save(
        self,
        *,
        slot_id: str,
        expected_version: int,
        expected_lease: int,
        state: AdventureState,
        now: int | None = None,
    ) -> AdventureSaveRecord:
        """Atomically persist a committed turn using optimistic locking."""
        ts = int(time.time()) if now is None else now
        title = current_scene_title(state)
        ended = 1 if isinstance(state.phase, EndingState) else 0
        payload = serialize_state(state)

        with self.db:
            cur = self.db.execute(
                """
                UPDATE adventure_saves
                SET version = version + 1,
                    scene_title = ?,
                    turn = ?,
                    ended = ?,
                    state_json = ?,
                    updated_at = ?
                WHERE slot_id = ? AND version = ? AND lease_gen = ?
                """,
                (
                    title,
                    state.turn,
                    ended,
                    payload,
                    ts,
                    slot_id,
                    expected_version,
                    expected_lease,
                ),
            )
            updated = cur.rowcount
            cur.close()

        if updated != 1:
            raise StaleSaveError(
                "This save was updated or opened elsewhere. Reload your passcode."
            )

        row = self.db.execute(
            """
            SELECT guild_id, version, lease_gen, owner_user_id, created_at
            FROM adventure_saves
            WHERE slot_id = ?
            """,
            (slot_id,),
        ).fetchone()
        assert row is not None
        return AdventureSaveRecord(
            slot_id=slot_id,
            guild_id=int(row[0]),
            version=int(row[1]),
            lease_gen=int(row[2]),
            owner_user_id=int(row[3]),
            scene_title=title,
            turn=state.turn,
            ended=bool(ended),
            state=state,
            created_at=int(row[4]),
            updated_at=ts,
        )

    def fork_adventure_save(
        self,
        *,
        guild_id: int,
        user_id: int,
        new_passcode: str,
        state: AdventureState,
        pepper: bytes | None = None,
        now: int | None = None,
    ) -> AdventureSaveRecord:
        """Clone ``state`` into an independent save slot under ``new_passcode``."""
        return self.create_adventure_save(
            guild_id=guild_id,
            user_id=user_id,
            passcode=new_passcode,
            state=state,
            pepper=pepper,
            now=now,
        )
