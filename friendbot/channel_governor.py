"""Computer-architecture-grounded Call Governor & Write-Combining Auto-Delete Engine.

Maps five hardware microarchitecture mechanisms directly onto Discord's real
bottlenecks (per-channel 5 req/5s delete buckets, 100-msg bulk-delete burst
route, 10k/10m invalid-request ban ceiling, single-slot T1000 GPU LLM, and
single-writer SQLite WAL):

1. **L1d-Resident Hierarchical GCRA Scoreboard (`capy_gcra_*`)**:
   32-byte cache-line-packed slots (2/line, 8-way bounded probe) evaluate
   per-(channel, user) and per-channel cost-weighted virtual arrival times
   atomically in one C11 call (all-or-nothing commit; zero heap allocations).
2. **MSHR In-Flight Request Coalescing & L1 Dedup Cache**:
   Merges duplicate in-flight invocations and suppresses rapid identical calls
   for idempotent commands, plus interrupt-coalesces rejection notices so
   rate-limited spam never adds channel clutter.
3. **N-Way Associative Channel Window + Direct-Mapped Singleton Slots**:
   Bounds unleased live bot messages per channel to `max_live_messages` and
   evicts superseded singleton cards (`?menu`, `?help`, `?capy`, `?queue`, ...)
   immediately into the delete pipeline.
4. **Hazard-Pointer Lease Pinning & Snooped Cache Coherence**:
   Interactive views hold leases that park messages off the timing wheel until
   `on_timeout()`; `on_message_delete` / `on_bulk_message_delete` cancel entries
   in O(1) to eliminate wasted 404 DELETE calls.
5. **Hashed Timing Wheel + Write-Combining Bulk-Delete Buffer + SQLite WAL**:
   One background loop drives a 512-slot flat timing wheel backed by batched
   SQLite WAL tombstones (crash-safe across restarts). Due snowflakes are
   coalesced over `coalesce_window_s`, bitfield-partitioned (`(id>>22)+epoch`)
   into `<14d` bulk-delete batches (<=100 msgs / 1 REST call) vs `>=14d` single
   deletes, and permission-filtered to avoid 403 invalid-request budget burn.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import time
from array import array
from collections import OrderedDict, deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import discord

from friendbot import fast
from friendbot.limits import ALLOWED_CHANNELS
from friendbot.storage_tidy import (
    GC_KIND_BOT,
    GC_KIND_ERROR_NOTICE,
    GC_KIND_USER_TRIGGER,
    ChannelTidyPolicy,
)

if TYPE_CHECKING:
    from friendbot.storage import Store

log = logging.getLogger(__name__)

# Discord protocol constants
DISCORD_EPOCH_MS = 1420070400000
BULK_MAX_AGE_MS = 14 * 86400 * 1000 - 60_000  # 14d minus 60s skew guard
MAX_BULK_BATCH = 100
NOTICE_COALESCE_SECONDS = 15.0
SINGLE_DELETE_PACING_S = 0.05
DEFAULT_MAX_LEASE_S = 3600
CAN_MANAGE_TTL_NS = 300_000_000_000
CAN_MANAGE_MAX_ENTRIES = 2048

# Execution-port cost weights (mirroring CPU issue-port latencies)
COST_FREE = 0
COST_CHEAP = 1
COST_MEDIA = 2
COST_LLM = 4
COST_HEAVY = 6

_FREE_COMMANDS: frozenset[str] = frozenset(
    {
        "stop",
        "skip",
        "pause",
        "resume",
        "leave",
        "dc",
        "disconnect",
        "purge",
        "tidy",
        "autotts",
    }
)
_MEDIA_COMMANDS: frozenset[str] = frozenset(
    {
        "tts",
        "say",
        "speak",
        "sing",
        "choir",
        "translate",
        "play",
        "p",
        "karaoke",
        "kar",
        "parody",
        "search",
        "s",
        "math",
        "tex",
        "latex",
        "typst",
        "art",
        "paint",
        "intro",
    }
)
_LLM_COMMANDS: frozenset[str] = frozenset(
    {
        "ask",
        "court",
        "review",
        "skit",
        "party",
        "gameshow",
        "adventure",
        "adv",
        "quip",
        "wyr",
        "givecapy",
        "remix",
        "execute",
        "oracle",
    }
)
_HEAVY_COMMANDS: frozenset[str] = frozenset(
    {
        "draw",
        "super",
        "superask",
        "superdraw",
        "supercourt",
        "superreview",
        "supergivecapy",
        "superremix",
        "supergameshow",
    }
)

# Commands safe to suppress when repeated identically within `dedup_window_s`
IDEMPOTENT_COMMANDS: frozenset[str] = frozenset(
    {
        "help",
        "menu",
        "about",
        "capy",
        "status",
        "queue",
        "q",
        "voice",
        "filters",
        "museum",
        "stage",
        "search",
        "s",
        "math",
        "tex",
        "latex",
        "typst",
        "clips",
        "tidy",
    }
)

# Direct-mapped singleton channel slots: a new card evicts the prior card immediately
SINGLETON_SLOT_COMMANDS: frozenset[str] = frozenset(
    {
        "help",
        "menu",
        "about",
        "capy",
        "queue",
        "q",
        "voice",
        "filters",
        "tidy",
    }
)

# All configured bot channels from limits.py default to call-governor enabled
# (auto-delete TTLs and channel live-window eviction default to 0 / disabled)
DEFAULT_MANAGED_CHANNELS: frozenset[int] = frozenset().union(*ALLOWED_CHANNELS.values())

_WS_RE = re.compile(r"\s+")

AdmissionReason = Literal[
    "ok",
    "free_bypass",
    "owner_bypass",
    "unmanaged",
    "mshr_in_flight",
    "dedup_cache",
    "gcra_user",
    "gcra_channel",
]


def command_cost(name: str) -> int:
    key = name.strip().casefold().split()[0] if name.strip() else ""
    if key in _FREE_COMMANDS:
        return COST_FREE
    if key in _HEAVY_COMMANDS:
        return COST_HEAVY
    if key in _LLM_COMMANDS:
        return COST_LLM
    if key in _MEDIA_COMMANDS:
        return COST_MEDIA
    return COST_CHEAP


def normalize_call_args(raw: str) -> str:
    return _WS_RE.sub(" ", raw.strip().casefold())[:160]


# ---------------------------------------------------------------------------
# Pure-Python reference mirrors (exact equivalence to C11 libcapyfast kernels)
# ---------------------------------------------------------------------------


def _py_gcra_eval_one(
    cur_tat: int,
    now_ns: int,
    cost: int,
    emission_ns: int,
    burst_cap_ns: int,
) -> tuple[bool, int, int]:
    c = cost if cost > 0 else 1
    inc = c * emission_ns
    base = cur_tat if cur_tat > now_ns else now_ns
    new_tat = base + inc
    cap = burst_cap_ns if burst_cap_ns >= inc else inc
    limit = now_ns + cap
    if new_tat > limit:
        return False, cur_tat, new_tat - limit
    return True, new_tat, 0


class PyGcraTable:
    """Pure-Python reference mirror of `capy_gcra_*` for CAPYSLOP_FAST=0."""

    __slots__ = ("_cap", "_slots")

    def __init__(self, capacity_pow2: int = 1024) -> None:
        self._cap = max(64, capacity_pow2)
        self._slots: dict[tuple[int, int], tuple[int, int]] = {}

    def close(self) -> None:
        self._slots.clear()

    def reset(self) -> None:
        self._slots.clear()

    def check_pair(
        self,
        channel_id: int,
        user_id: int,
        now_ns: int,
        cost: int,
        u_emission_ns: int,
        u_burst_cap_ns: int,
        c_emission_ns: int,
        c_burst_cap_ns: int,
    ) -> tuple[int, int]:
        if cost <= 0:
            return 0, 0
        ch_lo = 0x8000000000000000
        u_key = (channel_id, user_id)
        c_key = (channel_id, ch_lo)
        u_cur = self._slots[u_key][0] if u_key in self._slots else now_ns
        c_cur = self._slots[c_key][0] if c_key in self._slots else now_ns

        if u_emission_ns <= 0:
            u_ok, u_new, u_retry = True, u_cur, 0
        else:
            u_ok, u_new, u_retry = _py_gcra_eval_one(
                u_cur, now_ns, cost, u_emission_ns, u_burst_cap_ns
            )
        if c_emission_ns <= 0:
            c_ok, c_new, c_retry = True, c_cur, 0
        else:
            c_ok, c_new, c_retry = _py_gcra_eval_one(
                c_cur, now_ns, cost, c_emission_ns, c_burst_cap_ns
            )

        if not u_ok and (c_ok or u_retry >= c_retry):
            return 1, u_retry
        if not c_ok:
            return 2, c_retry

        if u_emission_ns > 0:
            self._slots[u_key] = (u_new, now_ns)
        if c_emission_ns > 0:
            self._slots[c_key] = (c_new, now_ns)
        if len(self._slots) > self._cap:
            expired = [k for k, (tat, _) in self._slots.items() if tat <= now_ns]
            for k in expired[: len(self._slots) - self._cap]:
                del self._slots[k]
        return 0, 0

    def eval_batch(
        self,
        channel_ids: Sequence[int],
        user_ids: Sequence[int],
        now_ns: Sequence[int],
        costs: Sequence[int],
        u_emission_ns: int,
        u_burst_cap_ns: int,
        c_emission_ns: int,
        c_burst_cap_ns: int,
    ) -> tuple[int, bytearray, array[int]]:
        n = len(channel_ids)
        verdicts = bytearray(n)
        retries = array("q", [0]) * n
        admitted = 0
        for i in range(n):
            rc, retry = self.check_pair(
                channel_ids[i],
                user_ids[i],
                now_ns[i],
                costs[i],
                u_emission_ns,
                u_burst_cap_ns,
                c_emission_ns,
                c_burst_cap_ns,
            )
            verdicts[i] = rc
            retries[i] = retry
            if rc == 0:
                admitted += 1
        return admitted, verdicts, retries


def py_wc_plan_deletes(
    channel_ids: Sequence[int],
    msg_ids: Sequence[int],
    flags: Sequence[int],
    now_ms: int,
    max_batch: int = MAX_BULK_BATCH,
) -> tuple[list[tuple[int, int, list[int]]], tuple[int, ...]]:
    """Pure-Python reference mirror of `capy_wc_plan_deletes`."""
    n = len(msg_ids)
    if n == 0:
        return [], (0, 0, 0, 0, 0, 0, 0, 0)
    mb = max(2, min(100, max_batch))
    skipped_leased = 0
    skipped_perms = 0
    retained: list[tuple[int, int, int]] = []
    for i in range(n):
        fl = int(flags[i])
        if fl & fast.WC_FLAG_LEASED:
            skipped_leased += 1
            continue
        if (fl & fast.WC_FLAG_USER_MSG) and not (fl & fast.WC_FLAG_CAN_MANAGE):
            skipped_perms += 1
            continue
        retained.append((int(channel_ids[i]), int(msg_ids[i]), fl))

    retained.sort(key=lambda item: (item[0], item[1]))
    deduped = 0
    uniq: list[tuple[int, int, int]] = []
    for ch, mid, fl in retained:
        if uniq and uniq[-1][0] == ch and uniq[-1][1] == mid:
            prev_ch, prev_mid, prev_fl = uniq[-1]
            uniq[-1] = (prev_ch, prev_mid, prev_fl | fl)
            deduped += 1
        else:
            uniq.append((ch, mid, fl))

    ops: list[tuple[int, int, list[int]]] = []
    bulk_batches = 0
    bulk_msgs = 0
    single_deletes = 0
    too_old = 0

    i = 0
    u = len(uniq)
    while i < u:
        ch = uniq[i][0]
        j = i
        while j < u and uniq[j][0] == ch:
            j += 1
        bulk_list: list[int] = []
        single_list: list[int] = []
        for k in range(i, j):
            _, mid, fl = uniq[k]
            created_ms = (mid >> 22) + DISCORD_EPOCH_MS
            age_ok = (
                (now_ms - created_ms) < BULK_MAX_AGE_MS
                if now_ms >= created_ms
                else True
            )
            if (fl & fast.WC_FLAG_CAN_MANAGE) and age_ok:
                bulk_list.append(mid)
            else:
                if (fl & fast.WC_FLAG_CAN_MANAGE) and not age_ok:
                    too_old += 1
                single_list.append(mid)

        if len(bulk_list) >= 2:
            pos = 0
            nb = len(bulk_list)
            while pos < nb:
                rem = nb - pos
                if rem == 1:
                    single_list.append(bulk_list[pos])
                    break
                chunk = mb if rem > mb else rem
                if rem == mb + 1 and mb > 2:
                    chunk = mb - 1
                ops.append((ch, 1, bulk_list[pos : pos + chunk]))
                bulk_batches += 1
                bulk_msgs += chunk
                pos += chunk
        elif len(bulk_list) == 1:
            single_list.append(bulk_list[0])

        for mid in single_list:
            ops.append((ch, 0, [mid]))
            single_deletes += 1

        i = j

    stats = (
        len(ops),
        bulk_batches,
        bulk_msgs,
        single_deletes,
        deduped,
        skipped_perms,
        skipped_leased,
        too_old,
    )
    return ops, stats


def plan_deletes(
    channel_ids: array[int],
    msg_ids: array[int],
    flags: array[int],
    now_ms: int,
    max_batch: int = MAX_BULK_BATCH,
) -> tuple[list[tuple[int, int, list[int]]], tuple[int, ...]]:
    """Plan write-combined REST delete ops (C11 fast path with Python fallback)."""
    native = fast.wc_plan_deletes(channel_ids, msg_ids, flags, now_ms, max_batch)
    if native is not None:
        return native
    return py_wc_plan_deletes(channel_ids, msg_ids, flags, now_ms, max_batch)


class PyTimingWheel:
    """Pure-Python reference mirror of `capy_wheel_*` (512-slot hashed wheel)."""

    __slots__ = ("_cur_sec", "_entries", "_slots")

    def __init__(self, capacity_pow2: int = 4096, start_sec: int = 0) -> None:
        del capacity_pow2
        self._cur_sec = start_sec
        # msg_id -> [channel_id, expire_sec, flags, slot]
        self._entries: dict[int, list[int]] = {}
        self._slots: list[set[int]] = [set() for _ in range(512)]

    def close(self) -> None:
        self._entries.clear()
        for s in self._slots:
            s.clear()

    def __len__(self) -> int:
        return len(self._entries)

    def _unlink(self, msg_id: int, entry: list[int]) -> None:
        slot = entry[3]
        if slot >= 0:
            self._slots[slot].discard(msg_id)
            entry[3] = -1

    def _link(self, msg_id: int, entry: list[int]) -> None:
        if entry[2] & fast.WC_FLAG_LEASED:
            entry[3] = -1
            return
        eff = entry[1] if entry[1] >= self._cur_sec else self._cur_sec
        slot = eff & 511
        self._slots[slot].add(msg_id)
        entry[3] = slot

    def enqueue(self, channel_id: int, msg_id: int, expire_sec: int, flags: int) -> int:
        existing = self._entries.get(msg_id)
        if existing is not None:
            self._unlink(msg_id, existing)
            existing[0] = channel_id
            existing[1] = expire_sec
            existing[2] = flags
            self._link(msg_id, existing)
            return 0
        entry = [channel_id, expire_sec, flags, -1]
        self._entries[msg_id] = entry
        self._link(msg_id, entry)
        return 1

    def cancel(self, msg_id: int) -> bool:
        entry = self._entries.pop(msg_id, None)
        if entry is None:
            return False
        self._unlink(msg_id, entry)
        return True

    def set_lease(self, msg_id: int, *, leased: bool, new_expire_sec: int = 0) -> bool:
        entry = self._entries.get(msg_id)
        if entry is None:
            return False
        self._unlink(msg_id, entry)
        if leased:
            entry[2] |= fast.WC_FLAG_LEASED
        else:
            entry[2] &= ~fast.WC_FLAG_LEASED
            if new_expire_sec > 0:
                entry[1] = new_expire_sec
        self._link(msg_id, entry)
        return True

    def advance(
        self, now_sec: int, max_out: int = 2048
    ) -> tuple[array[int], array[int], array[int]]:
        out_ch = array("Q")
        out_mid = array("Q")
        out_fl = array("B")
        if now_sec < self._cur_sec or max_out <= 0:
            return out_ch, out_mid, out_fl

        def _drain_slot(slot: int) -> bool:
            bucket = self._slots[slot]
            if not bucket:
                return False
            due = [mid for mid in list(bucket) if self._entries[mid][1] <= now_sec]
            for mid in due:
                if len(out_mid) >= max_out:
                    return True
                entry = self._entries.pop(mid)
                bucket.discard(mid)
                out_ch.append(entry[0])
                out_mid.append(mid)
                out_fl.append(entry[2])
            return False

        if now_sec - self._cur_sec >= 512:
            hit_cap = False
            for s in range(512):
                if _drain_slot(s):
                    hit_cap = True
                    break
            if not hit_cap:
                self._cur_sec = now_sec
            return out_ch, out_mid, out_fl

        for t in range(self._cur_sec, now_sec + 1):
            if _drain_slot(t & 511):
                self._cur_sec = t
                return out_ch, out_mid, out_fl
        self._cur_sec = now_sec
        return out_ch, out_mid, out_fl


def make_gcra_table(capacity_pow2: int = 1024) -> fast.NativeGcraTable | PyGcraTable:
    if fast.is_available():
        return fast.NativeGcraTable(capacity_pow2)
    return PyGcraTable(capacity_pow2)


def make_timing_wheel(
    capacity_pow2: int = 4096, start_sec: int = 0
) -> fast.NativeTimingWheel | PyTimingWheel:
    if fast.is_available():
        return fast.NativeTimingWheel(capacity_pow2, start_sec)
    return PyTimingWheel(capacity_pow2, start_sec)


# ---------------------------------------------------------------------------
# Telemetry & Admission Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AdmissionDecision:
    allowed: bool
    reason: AdmissionReason
    retry_after_s: float = 0.0
    cost: int = 0
    should_notify: bool = False
    mshr_key: tuple[int, int, str, str] | None = None
    slot_key: str | None = None


@dataclass(slots=True)
class GovernorStats:
    calls_total: int = 0
    calls_admitted: int = 0
    calls_gcra_user_rejected: int = 0
    calls_gcra_channel_rejected: int = 0
    calls_mshr_coalesced: int = 0
    calls_dedup_suppressed: int = 0
    notices_sent: int = 0
    notices_coalesced_suppressed: int = 0
    msgs_tracked_bot: int = 0
    msgs_tracked_user: int = 0
    msgs_evicted_window: int = 0
    msgs_evicted_slot: int = 0
    msgs_snooped_external_delete: int = 0
    msgs_deleted_bulk: int = 0
    msgs_deleted_single: int = 0
    msgs_skipped_leased: int = 0
    msgs_skipped_perms: int = 0
    msgs_too_old_for_bulk: int = 0
    perm_demotions: int = 0
    rest_delete_calls_actual: int = 0
    rest_delete_calls_naive: int = 0
    wal_commits: int = 0
    wal_replayed: int = 0
    gcra_eval_ns_total: int = 0
    wc_plan_ns_total: int = 0

    @property
    def call_reduction_pct(self) -> float:
        if self.calls_total <= 0:
            return 0.0
        blocked = self.calls_total - self.calls_admitted
        return round(100.0 * blocked / self.calls_total, 1)

    @property
    def rest_reduction_ratio(self) -> float:
        if self.rest_delete_calls_actual <= 0:
            return 1.0
        return round(self.rest_delete_calls_naive / self.rest_delete_calls_actual, 2)


# ---------------------------------------------------------------------------
# Unified ChannelGovernor
# ---------------------------------------------------------------------------


class ChannelGovernor:
    """Controls command call admission and write-combined channel auto-deletion."""

    def __init__(
        self,
        bot: Any,
        store: Store | None = None,
        *,
        default_managed_channels: frozenset[int] = DEFAULT_MANAGED_CHANNELS,
        gcra_capacity: int = 1024,
        wheel_capacity: int = 4096,
        max_lease_s: int = DEFAULT_MAX_LEASE_S,
        clock_wall: Any = time.time,
        clock_mono_ns: Any = time.monotonic_ns,
    ) -> None:
        self.bot = bot
        self.store = store
        self.default_managed_channels = default_managed_channels
        self._max_lease_s = max(0, int(max_lease_s))
        self._clock_wall = clock_wall
        self._clock_mono_ns = clock_mono_ns

        self.gcra = make_gcra_table(gcra_capacity)
        self.wheel = make_timing_wheel(wheel_capacity, int(clock_wall()))
        self.stats = GovernorStats()

        # Policy cache: channel_id -> ChannelTidyPolicy
        self._policies: dict[int, ChannelTidyPolicy] = {}
        self._policies_loaded = False

        # MSHR (in-flight canonical requests) & L1 idempotent response dedup cache
        # Key: (channel_id, scope_user_id_or_0, cmd_name, norm_args)
        self._mshr_inflight: dict[tuple[int, int, str, str], float] = {}
        self._dedup_recent: dict[tuple[int, int, str, str], float] = {}

        # Interrupt-coalesced backpressure notice table: (channel_id, user_id) -> mono_s
        self._last_notice_s: dict[tuple[int, int], float] = {}

        # Channel live-window ring & direct-mapped singleton slots
        self._live_ring: dict[int, deque[int]] = {}
        self._singleton_slots: dict[tuple[int, str], int] = {}
        self._msg_meta: dict[
            int, tuple[int, int, int]
        ] = {}  # mid -> (ch_id, guild_id, kind)
        self._leased_ids: set[int] = set()
        self._lease_deadlines: dict[int, int] = {}

        # Channel manage_messages capability cache (TTL + LRU bounded)
        self._can_manage_cache: OrderedDict[int, tuple[bool, int]] = OrderedDict()

        # Write-combining staging buffer (coalesces over coalesce_window_s)
        self._wc_channels: array[int] = array("Q")
        self._wc_msgs: array[int] = array("Q")
        self._wc_flags: array[int] = array("B")
        self._wc_oldest_mono_ns: int = 0

        # Write-back WAL dirty sets (coalesced over 5s or >=64 dirty rows)
        self._wal_dirty_upserts: dict[
            int, tuple[int, int, int, int, int, int, int]
        ] = {}
        self._wal_dirty_deletes: set[int] = set()
        self._wal_last_flush_ns: int = int(clock_mono_ns())

        # Background single-task sweeper
        self._sweeper_task: asyncio.Task[None] | None = None
        self._flush_lock = asyncio.Lock()
        self._closed = False

    # -- Policy & capability resolution ------------------------------------

    def _ensure_policies_loaded(self) -> None:
        if self._policies_loaded or self.store is None:
            return
        self._policies_loaded = True
        try:
            for pol in self.store.list_channel_tidy_policies():
                self._policies[pol.channel_id] = pol
        except Exception:
            log.warning("Could not load channel_tidy_policy rows", exc_info=True)

    def policy_for(self, channel_id: int, guild_id: int = 0) -> ChannelTidyPolicy:
        self._ensure_policies_loaded()
        cached = self._policies.get(channel_id)
        if cached is not None:
            return cached
        enabled = channel_id in self.default_managed_channels
        return ChannelTidyPolicy(
            channel_id=channel_id, guild_id=guild_id, enabled=enabled
        )

    def set_policy(self, policy: ChannelTidyPolicy) -> None:
        self._ensure_policies_loaded()
        self._policies[policy.channel_id] = policy
        if self.store is not None:
            self.store.upsert_channel_tidy_policy(policy)

    def is_channel_managed(self, channel: Any) -> bool:
        ch_id = getattr(channel, "id", None)
        if not isinstance(ch_id, int):
            return False
        guild = getattr(channel, "guild", None)
        if guild is None:
            return False
        return self.policy_for(ch_id, getattr(guild, "id", 0)).enabled

    def _get_cached_can_manage(self, channel_id: int) -> bool | None:
        entry = self._can_manage_cache.get(channel_id)
        if entry is None:
            return None
        val, ts_ns = entry
        if (int(self._clock_mono_ns()) - ts_ns) > CAN_MANAGE_TTL_NS:
            self._can_manage_cache.pop(channel_id, None)
            return None
        self._can_manage_cache.move_to_end(channel_id)
        return val

    def channel_can_manage(self, channel: Any) -> bool:
        ch_id = getattr(channel, "id", None)
        if not isinstance(ch_id, int):
            return False
        cached = self._get_cached_can_manage(ch_id)
        if cached is not None:
            return cached
        guild = getattr(channel, "guild", None)
        me = getattr(guild, "me", None) if guild is not None else None
        if me is not None and hasattr(channel, "permissions_for"):
            try:
                perms = channel.permissions_for(me)
                val = bool(getattr(perms, "manage_messages", False))
                self.set_channel_can_manage(ch_id, val)
                return val
            except Exception:
                log.debug(
                    "Failed to check manage_messages permission for channel %s",
                    ch_id,
                    exc_info=True,
                )
                return False
        return False

    def set_channel_can_manage(self, channel_id: int, can_manage: bool) -> None:
        self._can_manage_cache[channel_id] = (
            bool(can_manage),
            int(self._clock_mono_ns()),
        )
        self._can_manage_cache.move_to_end(channel_id)
        while len(self._can_manage_cache) > CAN_MANAGE_MAX_ENTRIES:
            self._can_manage_cache.popitem(last=False)

    def _is_owner(self, user_id: int) -> bool:
        owner_id = getattr(self.bot, "owner_id", None)
        if isinstance(owner_id, int) and owner_id == user_id:
            return True
        owner_ids = getattr(self.bot, "owner_ids", None)
        return bool(isinstance(owner_ids, set | frozenset) and user_id in owner_ids)

    # -- Stage 1-3: Front-end Admission Pipeline ---------------------------

    def admit_call(
        self,
        *,
        channel: Any,
        user_id: int,
        command_name: str,
        raw_args: str = "",
        bypass_owner: bool = True,
    ) -> AdmissionDecision:
        """Evaluate MSHR coalescing, idempotent dedup, and hierarchical GCRA."""
        ch_id = getattr(channel, "id", None)
        guild = getattr(channel, "guild", None)
        if not isinstance(ch_id, int) or guild is None:
            return AdmissionDecision(allowed=True, reason="unmanaged")

        policy = self.policy_for(ch_id, getattr(guild, "id", 0))
        if not policy.enabled:
            return AdmissionDecision(allowed=True, reason="unmanaged")

        cmd = command_name.strip().casefold()
        cost = command_cost(cmd)
        slot_key = cmd if cmd in SINGLETON_SLOT_COMMANDS else None
        self.stats.calls_total += 1

        if cost == COST_FREE:
            self.stats.calls_admitted += 1
            return AdmissionDecision(
                allowed=True, reason="free_bypass", cost=0, slot_key=slot_key
            )
        if bypass_owner and self._is_owner(user_id):
            self.stats.calls_admitted += 1
            return AdmissionDecision(
                allowed=True, reason="owner_bypass", cost=cost, slot_key=slot_key
            )

        now_ns = int(self._clock_mono_ns())
        now_s = now_ns / 1_000_000_000.0
        norm_args = normalize_call_args(raw_args)
        is_idemp = cmd in IDEMPOTENT_COMMANDS
        # Idempotent read-only commands coalesce channel-wide (scope user = 0);
        # personal commands coalesce per (channel, user).
        mshr_key = (ch_id, 0 if is_idemp else user_id, cmd, norm_args)

        # Prune stale MSHR (> 60s safety guard) and expired dedup entries lazily
        inflight_ts = self._mshr_inflight.get(mshr_key)
        if inflight_ts is not None and (now_s - inflight_ts) < 60.0:
            self.stats.calls_mshr_coalesced += 1
            return AdmissionDecision(
                allowed=False,
                reason="mshr_in_flight",
                retry_after_s=1.0,
                cost=cost,
                should_notify=self._should_emit_notice(ch_id, user_id, now_s),
            )

        if is_idemp and policy.dedup_window_s > 0.0:
            last_done = self._dedup_recent.get(mshr_key)
            if last_done is not None:
                rem = policy.dedup_window_s - (now_s - last_done)
                if rem > 0.0:
                    self.stats.calls_dedup_suppressed += 1
                    return AdmissionDecision(
                        allowed=False,
                        reason="dedup_cache",
                        retry_after_s=rem,
                        cost=cost,
                        should_notify=self._should_emit_notice(ch_id, user_id, now_s),
                    )
                del self._dedup_recent[mshr_key]

        # Stage 3: Hierarchical Dual-Stage GCRA (C11 L1d-packed table)
        u_em_ns = policy.user_emission_ms * 1_000_000
        u_burst_ns = u_em_ns * policy.user_burst_units
        c_em_ns = policy.channel_emission_ms * 1_000_000
        c_burst_ns = c_em_ns * policy.channel_burst_units

        t0 = time.perf_counter_ns()
        rc, retry_ns = self.gcra.check_pair(
            ch_id,
            user_id,
            now_ns,
            cost,
            u_em_ns,
            u_burst_ns,
            c_em_ns,
            c_burst_ns,
        )
        self.stats.gcra_eval_ns_total += time.perf_counter_ns() - t0

        if rc != 0:
            if rc == 1:
                self.stats.calls_gcra_user_rejected += 1
                reason: AdmissionReason = "gcra_user"
            else:
                self.stats.calls_gcra_channel_rejected += 1
                reason = "gcra_channel"
            return AdmissionDecision(
                allowed=False,
                reason=reason,
                retry_after_s=max(0.1, retry_ns / 1_000_000_000.0),
                cost=cost,
                should_notify=self._should_emit_notice(ch_id, user_id, now_s),
            )

        self.stats.calls_admitted += 1
        self._mshr_inflight[mshr_key] = now_s
        return AdmissionDecision(
            allowed=True,
            reason="ok",
            cost=cost,
            mshr_key=mshr_key,
            slot_key=slot_key,
        )

    def finish_call(
        self,
        mshr_key: tuple[int, int, str, str] | None,
        *,
        succeeded: bool = True,
    ) -> None:
        if mshr_key is None:
            return
        self._mshr_inflight.pop(mshr_key, None)
        if succeeded and mshr_key[2] in IDEMPOTENT_COMMANDS:
            now_s = self._clock_mono_ns() / 1_000_000_000.0
            self._dedup_recent[mshr_key] = now_s
            if len(self._dedup_recent) > 512:
                # Bound memory strictly: evict oldest quarter
                cutoff = now_s - 60.0
                stale = [k for k, ts in self._dedup_recent.items() if ts < cutoff]
                for k in stale:
                    del self._dedup_recent[k]

    def _should_emit_notice(self, channel_id: int, user_id: int, now_s: float) -> bool:
        key = (channel_id, user_id)
        last = self._last_notice_s.get(key)
        if last is not None and (now_s - last) < NOTICE_COALESCE_SECONDS:
            self.stats.notices_coalesced_suppressed += 1
            return False
        self._last_notice_s[key] = now_s
        self.stats.notices_sent += 1
        if len(self._last_notice_s) > 1024:
            cutoff = now_s - NOTICE_COALESCE_SECONDS * 2
            for k in [k for k, ts in self._last_notice_s.items() if ts < cutoff]:
                del self._last_notice_s[k]
        return True

    # -- Tracking, Window Eviction, Hazard-Pointer Leases & Snooping -------

    def _record_wal_upsert(
        self,
        msg_id: int,
        channel_id: int,
        guild_id: int,
        kind: int,
        expire_sec: int,
        leased: bool,
        created_sec: int,
    ) -> None:
        self._wal_dirty_deletes.discard(msg_id)
        self._wal_dirty_upserts[msg_id] = (
            msg_id,
            channel_id,
            guild_id,
            kind,
            expire_sec,
            1 if leased else 0,
            created_sec,
        )

    def _record_wal_delete(self, msg_id: int) -> None:
        self._wal_dirty_upserts.pop(msg_id, None)
        self._wal_dirty_deletes.add(msg_id)

    def track_bot_message(
        self,
        message: Any,
        *,
        ttl_s: int | None = None,
        leased: bool = False,
        slot_key: str | None = None,
        is_error: bool = False,
    ) -> bool:
        """Schedule a bot message for auto-deletion with optional lease & slot."""
        msg_id = getattr(message, "id", None)
        channel = getattr(message, "channel", None)
        ch_id = getattr(channel, "id", None)
        guild = getattr(channel, "guild", None)
        if not isinstance(msg_id, int) or not isinstance(ch_id, int) or guild is None:
            return False
        if bool(getattr(message, "pinned", False)):
            return False

        guild_id = int(getattr(guild, "id", 0))
        policy = self.policy_for(ch_id, guild_id)
        if not policy.enabled:
            return False

        effective_ttl = (
            ttl_s
            if ttl_s is not None
            else (
                policy.error_delete_after_s if is_error else policy.delete_bot_after_s
            )
        )
        if effective_ttl <= 0:
            return False

        already_tracked = msg_id in self._msg_meta
        now_sec = int(self._clock_wall())
        expire_sec = now_sec + max(0, effective_ttl)
        can_manage = self.channel_can_manage(channel)
        flags = (fast.WC_FLAG_CAN_MANAGE if can_manage else 0) | (
            fast.WC_FLAG_LEASED if leased else 0
        )
        kind = GC_KIND_ERROR_NOTICE if is_error else GC_KIND_BOT

        self.wheel.enqueue(ch_id, msg_id, expire_sec, flags)
        self._msg_meta[msg_id] = (ch_id, guild_id, kind)
        self._record_wal_upsert(
            msg_id, ch_id, guild_id, kind, expire_sec, leased, now_sec
        )
        if not already_tracked:
            self.stats.msgs_tracked_bot += 1

        if leased:
            self._leased_ids.add(msg_id)
            if self._max_lease_s > 0:
                self._lease_deadlines[msg_id] = now_sec + self._max_lease_s
        else:
            self._leased_ids.discard(msg_id)
            self._lease_deadlines.pop(msg_id, None)

        # Direct-mapped singleton slot replacement (e.g. ?menu replaces old ?menu)
        if slot_key is not None and not is_error:
            skey = (ch_id, slot_key)
            prev_mid = self._singleton_slots.get(skey)
            self._singleton_slots[skey] = msg_id
            if prev_mid is not None and prev_mid != msg_id:
                self._evict_now(prev_mid, reason="slot")

        # N-way channel live-window eviction
        if not already_tracked and not is_error and policy.max_live_messages > 0:
            ring = self._live_ring.setdefault(ch_id, deque())
            ring.append(msg_id)
            self._enforce_channel_window(ch_id, policy.max_live_messages)

        return True

    def track_user_message(
        self,
        message: Any,
        *,
        ttl_s: int | None = None,
        immediate: bool = False,
    ) -> bool:
        """Schedule a user invocation message for coalesced deletion."""
        msg_id = getattr(message, "id", None)
        channel = getattr(message, "channel", None)
        ch_id = getattr(channel, "id", None)
        guild = getattr(channel, "guild", None)
        if not isinstance(msg_id, int) or not isinstance(ch_id, int) or guild is None:
            return False
        if bool(getattr(message, "pinned", False)):
            return False

        guild_id = int(getattr(guild, "id", 0))
        policy = self.policy_for(ch_id, guild_id)
        if not policy.enabled:
            return False
        if not self.channel_can_manage(channel):
            self.stats.msgs_skipped_perms += 1
            return False

        if ttl_s is None and policy.delete_user_after_s <= 0:
            return False
        delay = (
            0
            if immediate
            else (policy.delete_user_after_s if ttl_s is None else max(0, ttl_s))
        )
        if not immediate and delay <= 0:
            return False

        now_sec = int(self._clock_wall())
        expire_sec = now_sec + delay
        flags = fast.WC_FLAG_USER_MSG | fast.WC_FLAG_CAN_MANAGE
        self.wheel.enqueue(ch_id, msg_id, expire_sec, flags)
        self._msg_meta[msg_id] = (ch_id, guild_id, GC_KIND_USER_TRIGGER)
        self._record_wal_upsert(
            msg_id, ch_id, guild_id, GC_KIND_USER_TRIGGER, expire_sec, False, now_sec
        )
        self.stats.msgs_tracked_user += 1
        return True

    def _evict_now(self, msg_id: int, *, reason: Literal["window", "slot"]) -> bool:
        if msg_id in self._leased_ids:
            return False
        meta = self._msg_meta.get(msg_id)
        if meta is None:
            return False
        ch_id, guild_id, kind = meta
        now_sec = int(self._clock_wall())
        can_manage = bool(self._get_cached_can_manage(ch_id))
        flags = (fast.WC_FLAG_USER_MSG if kind == GC_KIND_USER_TRIGGER else 0) | (
            fast.WC_FLAG_CAN_MANAGE if can_manage else 0
        )
        self.wheel.enqueue(ch_id, msg_id, now_sec, flags)
        self._record_wal_upsert(msg_id, ch_id, guild_id, kind, now_sec, False, now_sec)
        if reason == "slot":
            self.stats.msgs_evicted_slot += 1
        else:
            self.stats.msgs_evicted_window += 1
        return True

    def _enforce_channel_window(self, channel_id: int, max_live: int) -> None:
        ring = self._live_ring.get(channel_id)
        if ring is None:
            return
        # Count unleased live tracked messages in the ring
        unleased = [
            mid for mid in ring if mid in self._msg_meta and mid not in self._leased_ids
        ]
        excess = len(unleased) - max_live
        if excess <= 0:
            return
        to_evict = set(unleased[:excess])
        new_ring: deque[int] = deque()
        for mid in ring:
            if mid in to_evict:
                self._evict_now(mid, reason="window")
            elif mid in self._msg_meta:
                new_ring.append(mid)
        self._live_ring[channel_id] = new_ring

    def acquire_lease(self, msg_id: int) -> bool:
        """Pin a live interactive message off the timing wheel (hazard pointer)."""
        self._leased_ids.add(msg_id)
        now_sec = int(self._clock_wall())
        if self._max_lease_s > 0:
            self._lease_deadlines[msg_id] = now_sec + self._max_lease_s
        ok = self.wheel.set_lease(msg_id, leased=True, new_expire_sec=0)
        meta = self._msg_meta.get(msg_id)
        if meta is not None:
            ch_id, guild_id, kind = meta
            wal_exp = now_sec + (self._max_lease_s or DEFAULT_MAX_LEASE_S)
            self._record_wal_upsert(
                msg_id, ch_id, guild_id, kind, wal_exp, True, now_sec
            )
        return ok

    def release_lease(self, msg_id: int, *, ttl_s: int | None = None) -> bool:
        """Unpin an interactive message after on_timeout(), starting its TTL."""
        self._leased_ids.discard(msg_id)
        self._lease_deadlines.pop(msg_id, None)
        meta = self._msg_meta.get(msg_id)
        if meta is None:
            return False
        ch_id, guild_id, kind = meta
        policy = self.policy_for(ch_id, guild_id)
        delay = policy.delete_bot_after_s if ttl_s is None else max(0, ttl_s)
        if ttl_s is None and delay <= 0:
            self.wheel.cancel(msg_id)
            self._msg_meta.pop(msg_id, None)
            self._record_wal_delete(msg_id)
            return True
        now_sec = int(self._clock_wall())
        new_exp = now_sec + delay
        ok = self.wheel.set_lease(msg_id, leased=False, new_expire_sec=new_exp)
        self._record_wal_upsert(msg_id, ch_id, guild_id, kind, new_exp, False, now_sec)
        if policy.max_live_messages > 0:
            self._enforce_channel_window(ch_id, policy.max_live_messages)
        return ok

    def _expire_stale_leases(self, now_sec: int) -> int:
        if not self._lease_deadlines:
            return 0
        expired = [
            mid
            for mid, deadline in self._lease_deadlines.items()
            if now_sec >= deadline
        ]
        for mid in expired:
            self.release_lease(mid)
        return len(expired)

    def snoop_external_delete(self, msg_id: int) -> bool:
        """O(1) coherence invalidation on external Discord message deletion."""
        removed = self.wheel.cancel(msg_id)
        self._leased_ids.discard(msg_id)
        self._lease_deadlines.pop(msg_id, None)
        meta = self._msg_meta.pop(msg_id, None)
        if removed or meta is not None:
            self._record_wal_delete(msg_id)
            self.stats.msgs_snooped_external_delete += 1
            return True
        return False

    def snoop_bulk_delete(self, msg_ids: Iterable[int]) -> int:
        count = 0
        for mid in msg_ids:
            if self.snoop_external_delete(mid):
                count += 1
        return count

    # -- Crash-safe WAL Replay & Write-Combining Sweeper -------------------

    def replay_persisted_gc(self) -> int:
        """Reload pending tombstones from SQLite WAL after a bot restart."""
        if self.store is None:
            return 0
        rows = self.store.gc_load_pending()
        now_sec = int(self._clock_wall())
        count = 0
        for row in rows:
            # On restart, any previously leased interactive view is dead -> release it
            # with a modest grace window if not already expired.
            ch = (
                self.bot.get_channel(row.channel_id)
                if hasattr(self.bot, "get_channel")
                else None
            )
            can_manage = self.channel_can_manage(ch) if ch is not None else True
            expire_sec = (
                row.expire_at if not row.leased else min(row.expire_at, now_sec + 30)
            )
            flags = (
                fast.WC_FLAG_USER_MSG if row.kind == GC_KIND_USER_TRIGGER else 0
            ) | (fast.WC_FLAG_CAN_MANAGE if can_manage else 0)
            self.wheel.enqueue(row.channel_id, row.message_id, expire_sec, flags)
            self._msg_meta[row.message_id] = (row.channel_id, row.guild_id, row.kind)
            count += 1
        self.stats.wal_replayed += count
        return count

    def flush_wal(self, *, force: bool = True) -> None:
        if self.store is None:
            return
        dirty_n = len(self._wal_dirty_upserts) + len(self._wal_dirty_deletes)
        if dirty_n == 0:
            return
        now_ns = int(self._clock_mono_ns())
        if (
            not force
            and dirty_n < 64
            and (now_ns - self._wal_last_flush_ns) < 5_000_000_000
        ):
            return
        upserts = list(self._wal_dirty_upserts.values())
        deletes = list(self._wal_dirty_deletes)
        self._wal_dirty_upserts.clear()
        self._wal_dirty_deletes.clear()
        self._wal_last_flush_ns = now_ns
        try:
            self.store.gc_batch_commit(upserts, deletes)
            self.stats.wal_commits += 1
        except Exception:
            log.warning("Failed to commit channel_gc_queue WAL batch", exc_info=True)

    def _stage_due_from_wheel(self) -> int:
        now_sec = int(self._clock_wall())
        chs, mids, fls = self.wheel.advance(now_sec, max_out=2048)
        n = len(mids)
        if n == 0:
            return 0
        if not self._wc_msgs:
            self._wc_oldest_mono_ns = int(self._clock_mono_ns())
        self._wc_channels.extend(chs)
        self._wc_msgs.extend(mids)
        self._wc_flags.extend(fls)
        return n

    def _effective_coalesce_ns(self) -> int:
        if not self._wc_channels:
            return 2_500_000_000
        # Use the minimum coalesce window among channels currently staged
        min_s = 2.5
        seen: set[int] = set()
        for ch_id in self._wc_channels:
            if ch_id not in seen:
                seen.add(ch_id)
                w = self.policy_for(ch_id).coalesce_window_s
                if w < min_s:
                    min_s = w
        return int(min_s * 1_000_000_000)

    async def sweep_once(self, *, force: bool = False) -> int:
        """Advance wheel, coalesce due messages in WC buffer, and execute REST ops."""
        async with self._flush_lock:
            self._expire_stale_leases(int(self._clock_wall()))
            self._stage_due_from_wheel()
            if not self._wc_msgs:
                self.flush_wal(force=force)
                return 0

            now_mono_ns = int(self._clock_mono_ns())
            age_ns = now_mono_ns - self._wc_oldest_mono_ns
            ready = (
                force
                or len(self._wc_msgs) >= MAX_BULK_BATCH
                or age_ns >= self._effective_coalesce_ns()
            )
            if not ready:
                self.flush_wal(force=False)
                return 0

            # Refresh permission bits & filter any externally-snooped deletions
            staged_ch = array("Q")
            staged_mid = array("Q")
            staged_fl = array("B")
            for i in range(len(self._wc_msgs)):
                mid = int(self._wc_msgs[i])
                ch_id = int(self._wc_channels[i])
                fl = int(self._wc_flags[i])
                if mid not in self._msg_meta:
                    continue
                if mid in self._leased_ids:
                    fl |= fast.WC_FLAG_LEASED
                cached_perm = self._get_cached_can_manage(ch_id)
                if cached_perm is not None:
                    if cached_perm:
                        fl |= fast.WC_FLAG_CAN_MANAGE
                    else:
                        fl &= ~fast.WC_FLAG_CAN_MANAGE
                staged_ch.append(ch_id)
                staged_mid.append(mid)
                staged_fl.append(fl)

            self._wc_channels = array("Q")
            self._wc_msgs = array("Q")
            self._wc_flags = array("B")
            self._wc_oldest_mono_ns = 0

            if not staged_mid:
                self.flush_wal(force=force)
                return 0

            now_ms = int(self._clock_wall() * 1000)
            t0 = time.perf_counter_ns()
            ops, stats = plan_deletes(
                staged_ch, staged_mid, staged_fl, now_ms, MAX_BULK_BATCH
            )
            self.stats.wc_plan_ns_total += time.perf_counter_ns() - t0
            self.stats.msgs_skipped_perms += stats[5]
            self.stats.msgs_skipped_leased += stats[6]
            self.stats.msgs_too_old_for_bulk += stats[7]

            deleted_total = 0
            for ch_id, kind, mids in ops:
                deleted_total += await self._execute_delete_op(ch_id, kind, mids)

            # Retire processed message IDs from metadata & WAL
            for mid in staged_mid:
                mid_int = int(mid)
                if mid_int not in self._leased_ids:
                    self._msg_meta.pop(mid_int, None)
                    self._record_wal_delete(mid_int)

            self.flush_wal(force=force)
            return deleted_total

    async def _resolve_channel(self, channel_id: int) -> Any:
        get_ch = getattr(self.bot, "get_channel", None)
        if callable(get_ch):
            ch = get_ch(channel_id)
            if ch is not None:
                return ch
        return None

    async def _execute_delete_op(
        self, channel_id: int, kind: int, msg_ids: list[int]
    ) -> int:
        channel = await self._resolve_channel(channel_id)
        if channel is None:
            return 0

        if kind == 1 and len(msg_ids) >= 2 and hasattr(channel, "delete_messages"):
            self.stats.rest_delete_calls_actual += 1
            self.stats.rest_delete_calls_naive += len(msg_ids)
            objs = [discord.Object(id=m) for m in msg_ids]
            try:
                await channel.delete_messages(objs, reason="Capyslop auto-tidy")
                self.stats.msgs_deleted_bulk += len(msg_ids)
                return len(msg_ids)
            except discord.Forbidden:
                self.set_channel_can_manage(channel_id, False)
                self.stats.perm_demotions += 1
                # Fall back to deleting only our own bot messages individually
                bot_only = [
                    m
                    for m in msg_ids
                    if self._msg_meta.get(m, (0, 0, GC_KIND_BOT))[2]
                    != GC_KIND_USER_TRIGGER
                ]
                return await self._delete_singles(channel, bot_only)
            except discord.HTTPException:
                return await self._delete_singles(channel, msg_ids)

        return await self._delete_singles(channel, msg_ids)

    async def _delete_singles(self, channel: Any, msg_ids: list[int]) -> int:
        deleted = 0
        for mid in msg_ids:
            self.stats.rest_delete_calls_actual += 1
            self.stats.rest_delete_calls_naive += 1
            try:
                if hasattr(channel, "get_partial_message"):
                    await channel.get_partial_message(mid).delete()
                elif hasattr(channel, "delete_message"):
                    await channel.delete_message(mid)
                else:
                    continue
                deleted += 1
                self.stats.msgs_deleted_single += 1
            except discord.NotFound:
                continue
            except discord.Forbidden:
                ch_id = getattr(channel, "id", None)
                if isinstance(ch_id, int):
                    self.set_channel_can_manage(ch_id, False)
                    self.stats.perm_demotions += 1
                continue
            except discord.HTTPException:
                continue
            if len(msg_ids) > 1 and SINGLE_DELETE_PACING_S > 0:
                await asyncio.sleep(SINGLE_DELETE_PACING_S)
        return deleted

    # -- Lifecycle (single background sweeper task for the whole bot) ------

    def start(self) -> None:
        if self._closed:
            return
        if self._sweeper_task is None or self._sweeper_task.done():
            self._sweeper_task = asyncio.create_task(
                self._sweeper_loop(), name="capyslop-channel-governor"
            )

    async def _sweeper_loop(self) -> None:
        try:
            while not self._closed:
                await asyncio.sleep(1.0)
                try:
                    await self.sweep_once(force=False)
                except Exception:
                    log.warning("ChannelGovernor sweep_once failed", exc_info=True)
        except asyncio.CancelledError:
            return

    async def shutdown(self) -> None:
        self._closed = True
        task = self._sweeper_task
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._sweeper_task = None
        self.flush_wal()
        self.gcra.close()
        self.wheel.close()

    # -- Backpressure & Telemetry Formatting -------------------------------

    @staticmethod
    def rejection_message(decision: AdmissionDecision) -> str:
        wait = max(1, round(decision.retry_after_s))
        if decision.reason == "mshr_in_flight":
            return "Already running that exact command — wait a moment."
        if decision.reason == "dedup_cache":
            return f"That was just shown a moment ago — try again in {wait}s."
        if decision.reason == "gcra_channel":
            return f"Channel is busy — try again in {wait}s."
        return f"Slow down — try again in {wait}s."

    def status_summary(self, channel_id: int, guild_id: int = 0) -> str:
        pol = self.policy_for(channel_id, guild_id)
        st = self.stats
        state = "ON" if pol.enabled else "OFF"
        bot_ttl = f"{pol.delete_bot_after_s}s" if pol.delete_bot_after_s > 0 else "off"
        user_ttl = (
            f"{pol.delete_user_after_s}s" if pol.delete_user_after_s > 0 else "off"
        )
        err_ttl = (
            f"{pol.error_delete_after_s}s" if pol.error_delete_after_s > 0 else "off"
        )
        win_lbl = str(pol.max_live_messages) if pol.max_live_messages > 0 else "off"
        return "\n".join(
            [
                f"## 🧹 Channel Governor (`{state}`)",
                f"- **Auto-delete TTLs**: bot `{bot_ttl}` · "
                f"user calls `{user_ttl}` · "
                f"errors `{err_ttl}`",
                f"- **Channel window**: max `{win_lbl}` unleased "
                f"bot msgs · WC coalesce `{pol.coalesce_window_s:.1f}s`",
                f"- **GCRA budgets**: user `{pol.user_burst_units}` units @ "
                f"`{pol.user_emission_ms}ms`/u · channel `{pol.channel_burst_units}` "
                f"units @ `{pol.channel_emission_ms}ms`/u · "
                f"dedup `{pol.dedup_window_s:.1f}s`",
                f"- **Call reduction**: `{st.calls_admitted}/{st.calls_total}` "
                f"admitted (`{st.call_reduction_pct:.1f}%` shed: "
                f"`{st.calls_mshr_coalesced}` MSHR, "
                f"`{st.calls_dedup_suppressed}` dedup, "
                f"`{st.calls_gcra_user_rejected}` user-GCRA, "
                f"`{st.calls_gcra_channel_rejected}` ch-GCRA; "
                f"`{st.notices_coalesced_suppressed}` spam notices suppressed)",
                f"- **Delete coalescing**: `{st.msgs_deleted_bulk}` bulk + "
                f"`{st.msgs_deleted_single}` single via "
                f"`{st.rest_delete_calls_actual}` REST calls vs "
                f"`{st.rest_delete_calls_naive}` naive "
                f"(**{st.rest_reduction_ratio:.2f}x** REST reduction; "
                f"`{st.msgs_evicted_window}` window + `{st.msgs_evicted_slot}` "
                f"slot evicted; `{st.msgs_snooped_external_delete}` 404s avoided)",
                f"- **Kernel**: `{fast.isa_info()}` · wheel `{len(self.wheel)}` · "
                f"leased `{len(self._leased_ids)}` · WAL commits `{st.wal_commits}`",
            ]
        )
