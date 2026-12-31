"""Unified speculative execution governor, priority resource gates, and span telemetry.

Designed for capyslop's real single-host constraints:
- 1-slot local GPU LLM (`llama-cpp` on a 4 GiB T1000 GPU)
- Single-pipe CPU `Kokoro` TTS worker and ~4 GB CPU `sd-server`
- OS-sandboxed CPU/RAM-capped XeLaTeX/Typst compilers
- Single-writer SQLite (`bot.db`) and rate-limited / expiring external APIs

Design invariants:
1. FOREGROUND strictly dominates SPECULATIVE on every gated resource.
   Speculative work is idle-gated (shed immediately if foreground is active or waiting)
   and preempted (cancelled immediately) when foreground arrives on preemptible slots.
2. No side effects before commit: speculative coroutines must be pure/read-only and
   safe to discard at any instant.
3. Monotonic epoch fencing: every speculative job is tagged with `(scope, epoch)` and
   squashed automatically if its scope advances before completion or consumption.
4. End-to-end cancellation: subprocess helpers run children in their own session
   (`start_new_session=True`) and kill the entire process group on cancel or timeout.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import logging
import os
import signal
import time
from collections import OrderedDict, deque
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

DEFAULT_MAX_ENTRIES = 256
DEFAULT_MAX_BYTES = 48 * 1024 * 1024
DEFAULT_SPAN_CAPACITY = 2048
DEFAULT_EWMA_ALPHA = 0.15
DEFAULT_BREAKER_MIN_SAMPLES = 8
DEFAULT_BREAKER_MIN_HIT_RATE = 0.25
DEFAULT_BREAKER_MAX_ERRORS = 5
DEFAULT_BREAKER_COOLDOWN_S = 30.0
DEFAULT_BREAKER_MAX_COOLDOWN_S = 300.0


class Priority(IntEnum):
    """Scheduling priority: lower numeric value means higher priority."""

    FOREGROUND = 0
    SPECULATIVE = 1


class SpeculationShed(Exception):
    """Raised internally when speculative work is shed due to foreground contention."""


_CURRENT_PRIORITY: contextvars.ContextVar[Priority] = contextvars.ContextVar(
    "capyslop_priority", default=Priority.FOREGROUND
)
_HELD_GATES: contextvars.ContextVar[frozenset[tuple[str, Priority]]] = (
    contextvars.ContextVar("capyslop_held_gates", default=frozenset())
)


def current_priority() -> Priority:
    """Return the active scheduling priority for the current asyncio task."""
    return _CURRENT_PRIORITY.get()


def is_speculative_context() -> bool:
    """Return True when executing inside a speculative task."""
    return _CURRENT_PRIORITY.get() is Priority.SPECULATIVE


@dataclass(frozen=True, slots=True)
class StageSpan:
    feature: str
    stage: str
    priority: str
    duration_ms: float
    outcome: str
    ts_ns: int
    metadata: dict[str, Any] = field(default_factory=dict)


class SpanRecorder:
    """Bounded in-memory + optional JSONL recorder for perf_counter_ns stage spans."""

    def __init__(
        self,
        *,
        capacity: int = DEFAULT_SPAN_CAPACITY,
        jsonl_path: Path | None = None,
    ) -> None:
        self._spans: deque[StageSpan] = deque(maxlen=max(1, capacity))
        if jsonl_path is None:
            env_path = os.environ.get("CAPYSLOP_SPAN_LOG", "").strip()
            jsonl_path = Path(env_path).expanduser() if env_path else None
        self._jsonl_path: Path | None = jsonl_path

    def record(
        self,
        feature: str,
        stage: str,
        duration_ms: float,
        *,
        priority: Priority = Priority.FOREGROUND,
        outcome: str = "ok",
        metadata: dict[str, Any] | None = None,
    ) -> StageSpan:
        span = StageSpan(
            feature=feature,
            stage=stage,
            priority="fg" if priority is Priority.FOREGROUND else "spec",
            duration_ms=round(max(0.0, duration_ms), 3),
            outcome=outcome,
            ts_ns=time.perf_counter_ns(),
            metadata=dict(metadata) if metadata else {},
        )
        self._spans.append(span)
        if self._jsonl_path is not None:
            self._append_jsonl(span)
        return span

    def _append_jsonl(self, span: StageSpan) -> None:
        path = self._jsonl_path
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(
                {
                    "feature": span.feature,
                    "stage": span.stage,
                    "priority": span.priority,
                    "duration_ms": span.duration_ms,
                    "outcome": span.outcome,
                    "ts_ns": span.ts_ns,
                    "metadata": span.metadata,
                },
                separators=(",", ":"),
            )
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError:
            log.debug("Could not write stage span to %s", path, exc_info=True)

    @contextlib.contextmanager
    def span(
        self,
        feature: str,
        stage: str,
        *,
        priority: Priority = Priority.FOREGROUND,
        metadata: dict[str, Any] | None = None,
    ):
        t0 = time.perf_counter_ns()
        outcome = "ok"
        try:
            yield
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        except SpeculationShed:
            outcome = "shed"
            raise
        except BaseException:
            outcome = "error"
            raise
        finally:
            elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            self.record(
                feature,
                stage,
                elapsed_ms,
                priority=priority,
                outcome=outcome,
                metadata=metadata,
            )

    def recent(self, limit: int = 200) -> list[StageSpan]:
        if limit <= 0:
            return []
        items = list(self._spans)
        return items[-limit:]

    def summary(self) -> dict[str, dict[str, float | int]]:
        """Aggregate p50/p95/p99/count per `feature.stage[priority]`."""
        buckets: dict[str, list[float]] = {}
        for sp in self._spans:
            key = f"{sp.feature}.{sp.stage}[{sp.priority}]"
            buckets.setdefault(key, []).append(sp.duration_ms)
        out: dict[str, dict[str, float | int]] = {}
        for key, vals in sorted(buckets.items()):
            vals.sort()
            out[key] = {
                "count": len(vals),
                "p50_ms": round(_percentile(vals, 0.50), 3),
                "p95_ms": round(_percentile(vals, 0.95), 3),
                "p99_ms": round(_percentile(vals, 0.99), 3),
                "max_ms": round(vals[-1], 3),
            }
        return out

    def clear(self) -> None:
        self._spans.clear()


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = q * (len(sorted_vals) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


async def kill_process_group(
    proc: asyncio.subprocess.Process,
    *,
    grace_s: float = 0.0,
) -> None:
    """Terminate a subprocess and its entire process group safely without leaking."""
    if proc.returncode is not None:
        return
    if grace_s > 0.0:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(proc.pid, signal.SIGTERM)
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError, OSError):
                proc.terminate()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(proc.wait(), timeout=grace_s)
            return
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(proc.pid, signal.SIGKILL)
    if proc.returncode is None:
        with contextlib.suppress(ProcessLookupError, OSError):
            proc.kill()
    with contextlib.suppress(BaseException):
        await proc.wait()


async def communicate_cancel_safe(
    proc: asyncio.subprocess.Process,
    *,
    input_bytes: bytes | None = None,
    timeout_s: float | None = None,
) -> tuple[bytes, bytes]:
    """`proc.communicate()` that kills the whole process group on cancel or timeout."""
    try:
        if timeout_s is not None:
            return await asyncio.wait_for(
                proc.communicate(input_bytes), timeout=timeout_s
            )
        return await proc.communicate(input_bytes)
    except BaseException:
        await kill_process_group(proc)
        raise


@dataclass(slots=True)
class GateStats:
    fg_acquired: int = 0
    spec_acquired: int = 0
    spec_shed: int = 0
    preemptions: int = 0
    max_fg_wait_ms: float = 0.0
    total_fg_wait_ms: float = 0.0


class PriorityResourceGate:
    """Bounded resource slot gate where FOREGROUND strictly dominates SPECULATIVE.

    - Speculative callers are shed immediately whenever foreground is active or waiting,
      or when speculative active count reaches `max_speculative`.
    - Foreground callers jump ahead of any speculative waiters and, when
      `preempt_speculative=True`, immediately cancel an active speculative holder so
      single-slot workers (`llama-cpp`, `Kokoro`, `sd-server`) never head-of-line
      block.
    """

    def __init__(
        self,
        name: str,
        *,
        capacity: int = 1,
        max_speculative: int | None = None,
        preempt_speculative: bool = True,
    ) -> None:
        self.name = name
        self.capacity = max(1, capacity)
        if max_speculative is None:
            self.max_speculative = (
                1 if self.capacity == 1 else max(1, self.capacity - 1)
            )
        else:
            self.max_speculative = max(0, min(self.capacity, max_speculative))
        self.preempt_speculative = preempt_speculative
        self._active_fg: int = 0
        self._active_spec: set[asyncio.Task[Any]] = set()
        self._fg_waiters: deque[asyncio.Future[None]] = deque()
        self.stats = GateStats()

    @property
    def active_foreground(self) -> int:
        return self._active_fg

    @property
    def active_speculative(self) -> int:
        return len(self._active_spec)

    @property
    def foreground_waiting(self) -> int:
        return sum(1 for fut in self._fg_waiters if not fut.done())

    @property
    def total_active(self) -> int:
        return self._active_fg + len(self._active_spec)

    def can_admit_speculative(self) -> bool:
        if self.max_speculative <= 0:
            return False
        if self._active_fg > 0 or self.foreground_waiting > 0:
            return False
        if len(self._active_spec) >= self.max_speculative:
            return False
        return self.total_active < self.capacity

    def _wake_next_foreground(self) -> None:
        while self._fg_waiters and self.total_active < self.capacity:
            fut = self._fg_waiters.popleft()
            if not fut.done():
                self._active_fg += 1
                fut.set_result(None)
                return

    def _preempt_one_speculative(self) -> bool:
        if not self.preempt_speculative or not self._active_spec:
            return False
        for task in list(self._active_spec):
            if not task.done():
                task.cancel()
                self.stats.preemptions += 1
                return True
        return False

    @contextlib.asynccontextmanager
    async def acquire(
        self,
        priority: Priority = Priority.FOREGROUND,
        *,
        spans: SpanRecorder | None = None,
        feature: str = "",
    ) -> AsyncIterator[None]:
        held = _HELD_GATES.get()
        if (self.name, priority) in held:
            yield
            return

        if priority is Priority.SPECULATIVE:
            if not self.can_admit_speculative():
                self.stats.spec_shed += 1
                raise SpeculationShed(
                    f"Speculative work shed on resource {self.name!r}"
                )
            current = asyncio.current_task()
            if current is None:
                self.stats.spec_shed += 1
                raise SpeculationShed("No running asyncio task for speculative gate")
            self._active_spec.add(current)
            self.stats.spec_acquired += 1
            tok = _HELD_GATES.set(held | {(self.name, Priority.SPECULATIVE)})
            try:
                yield
            finally:
                _HELD_GATES.reset(tok)
                self._active_spec.discard(current)
                self._wake_next_foreground()
            return

        t0 = time.perf_counter_ns()
        acquired = False
        if self.total_active < self.capacity and not self._fg_waiters:
            self._active_fg += 1
            acquired = True
        else:
            if self.total_active >= self.capacity:
                self._preempt_one_speculative()
            fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            self._fg_waiters.append(fut)
            try:
                await fut
                acquired = True
            except BaseException:
                if fut.done() and not fut.cancelled():
                    self._active_fg = max(0, self._active_fg - 1)
                    self._wake_next_foreground()
                else:
                    with contextlib.suppress(ValueError):
                        self._fg_waiters.remove(fut)
                raise

        wait_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        self.stats.fg_acquired += 1
        self.stats.total_fg_wait_ms += wait_ms
        if wait_ms > self.stats.max_fg_wait_ms:
            self.stats.max_fg_wait_ms = wait_ms
        if spans is not None and feature:
            spans.record(
                feature,
                "queue_wait",
                wait_ms,
                priority=Priority.FOREGROUND,
                metadata={"resource": self.name},
            )
        tok = _HELD_GATES.set(held | {(self.name, Priority.FOREGROUND)})
        try:
            yield
        finally:
            _HELD_GATES.reset(tok)
            if acquired:
                self._active_fg = max(0, self._active_fg - 1)
                self._wake_next_foreground()


@dataclass(slots=True)
class TriggerStats:
    submitted: int = 0
    coalesced: int = 0
    admitted: int = 0
    shed_contention: int = 0
    shed_breaker: int = 0
    shed_disabled: int = 0
    completed: int = 0
    hits: int = 0
    misses: int = 0
    cancelled: int = 0
    stale_squashed: int = 0
    errors: int = 0
    evicted: int = 0
    ewma_hit_rate: float = 0.75
    consecutive_errors: int = 0
    breaker_open_until: float = 0.0
    breaker_cooldown_s: float = DEFAULT_BREAKER_COOLDOWN_S
    breaker_half_open_probe: bool = False
    latency_saved_ms_total: float = 0.0
    wasted_compute_ms_total: float = 0.0
    max_cancel_latency_ms: float = 0.0

    def resolved_count(self) -> int:
        return self.hits + self.misses

    def hit_rate(self) -> float:
        total = self.resolved_count()
        return (self.hits / total) if total > 0 else 0.0

    def record_hit(self, saved_ms: float) -> None:
        self.hits += 1
        self.consecutive_errors = 0
        self.latency_saved_ms_total += max(0.0, saved_ms)
        self.ewma_hit_rate = (
            1.0 - DEFAULT_EWMA_ALPHA
        ) * self.ewma_hit_rate + DEFAULT_EWMA_ALPHA * 1.0
        if self.breaker_half_open_probe:
            self.breaker_half_open_probe = False
            self.breaker_open_until = 0.0
            self.breaker_cooldown_s = DEFAULT_BREAKER_COOLDOWN_S

    def record_miss(self, wasted_ms: float, *, now: float) -> None:
        self.misses += 1
        self.wasted_compute_ms_total += max(0.0, wasted_ms)
        self.ewma_hit_rate = (1.0 - DEFAULT_EWMA_ALPHA) * self.ewma_hit_rate
        if self.breaker_half_open_probe:
            self._trip_breaker(now)
            return
        if (
            self.resolved_count() >= DEFAULT_BREAKER_MIN_SAMPLES
            and self.ewma_hit_rate < DEFAULT_BREAKER_MIN_HIT_RATE
        ):
            self._trip_breaker(now)

    def record_error(self, wasted_ms: float, *, now: float) -> None:
        self.errors += 1
        self.consecutive_errors += 1
        self.wasted_compute_ms_total += max(0.0, wasted_ms)
        if (
            self.breaker_half_open_probe
            or self.consecutive_errors >= DEFAULT_BREAKER_MAX_ERRORS
        ):
            self._trip_breaker(now)

    def _trip_breaker(self, now: float) -> None:
        self.breaker_half_open_probe = False
        self.breaker_open_until = now + self.breaker_cooldown_s
        self.breaker_cooldown_s = min(
            DEFAULT_BREAKER_MAX_COOLDOWN_S, self.breaker_cooldown_s * 2.0
        )

    def allow_admission(self, now: float) -> bool:
        if self.breaker_open_until <= 0.0:
            return True
        if now < self.breaker_open_until:
            return False
        if not self.breaker_half_open_probe:
            self.breaker_half_open_probe = True
            return True
        return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "submitted": self.submitted,
            "coalesced": self.coalesced,
            "admitted": self.admitted,
            "shed_contention": self.shed_contention,
            "shed_breaker": self.shed_breaker,
            "shed_disabled": self.shed_disabled,
            "completed": self.completed,
            "hits": self.hits,
            "misses": self.misses,
            "cancelled": self.cancelled,
            "stale_squashed": self.stale_squashed,
            "errors": self.errors,
            "evicted": self.evicted,
            "hit_rate": round(self.hit_rate(), 4),
            "ewma_hit_rate": round(self.ewma_hit_rate, 4),
            "latency_saved_ms_total": round(self.latency_saved_ms_total, 2),
            "wasted_compute_ms_total": round(self.wasted_compute_ms_total, 2),
            "max_cancel_latency_ms": round(self.max_cancel_latency_ms, 2),
        }


def estimate_payload_bytes(value: Any) -> int:
    """Fast bounded size estimate for LRU memory accounting."""
    if value is None:
        return 64
    if isinstance(value, (bytes, bytearray, memoryview)):
        return len(value)
    if isinstance(value, str):
        return len(value.encode("utf-8", errors="ignore"))
    if isinstance(value, (tuple, list)):
        return 64 + sum(estimate_payload_bytes(v) for v in value[:16])
    pages = getattr(value, "pages", None)
    if isinstance(pages, (tuple, list)):
        return 256 + sum(estimate_payload_bytes(p) for p in pages[:16])
    return 1024


@dataclass(slots=True)
class _InFlightEntry:
    trigger: str
    scope: str
    key: str
    epoch: int
    task: asyncio.Task[Any]
    started_ns: int
    ttl_s: float
    size_fn: Callable[[Any], int] | None


@dataclass(slots=True)
class _CacheEntry:
    trigger: str
    scope: str
    key: str
    epoch: int
    value: Any
    size_bytes: int
    compute_ms: float
    expires_at: float
    consumed: bool = False


@dataclass(frozen=True, slots=True)
class SpeculativeHandle[T]:
    """Lightweight handle returned by `SpeculativeGovernor.submit`."""

    trigger: str
    scope: str
    key: str
    epoch: int


def _env_speculation_enabled() -> bool:
    raw = os.environ.get("CAPYSLOP_SPECULATE", "1").strip().casefold()
    return raw not in {"0", "false", "no", "off"}


_DEFAULT_GATE_SPECS: tuple[tuple[str, int, int, bool], ...] = (
    ("llama_cpp", 1, 1, True),
    ("kokoro", 1, 1, True),
    ("sd_server", 1, 1, True),
    ("math_compiler", 2, 1, True),
    ("yt_dlp", 2, 1, False),
    ("adventure_art", 5, 4, False),
    ("gemini", 2, 1, False),
    ("search_http", 4, 2, False),
)


def default_resource_gates() -> dict[str, PriorityResourceGate]:
    """Host-accurate resource gates reflecting capyslop's real desktop limits."""
    return {
        name: PriorityResourceGate(
            name, capacity=cap, max_speculative=max_spec, preempt_speculative=preempt
        )
        for name, cap, max_spec, preempt in _DEFAULT_GATE_SPECS
    }


class SpeculativeGovernor:
    """Shared admission-controlled speculative execution & prefetch runtime."""

    def __init__(
        self,
        *,
        enabled: bool | None = None,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        max_bytes: int = DEFAULT_MAX_BYTES,
        gates: dict[str, PriorityResourceGate] | None = None,
        spans: SpanRecorder | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.enabled: bool = (
            _env_speculation_enabled() if enabled is None else bool(enabled)
        )
        self.max_entries = max(1, max_entries)
        self.max_bytes = max(1024, max_bytes)
        self._gates: dict[str, PriorityResourceGate] = (
            dict(gates) if gates is not None else default_resource_gates()
        )
        self.spans: SpanRecorder = spans if spans is not None else SpanRecorder()
        self._clock = clock

        self._epochs: dict[str, int] = {}
        self._inflight: dict[str, _InFlightEntry] = {}
        self._cache: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._cache_bytes: int = 0
        self._stats: dict[str, TriggerStats] = {}

    def gate(self, name: str) -> PriorityResourceGate:
        g = self._gates.get(name)
        if g is None:
            g = PriorityResourceGate(name, capacity=2, max_speculative=1)
            self._gates[name] = g
        return g

    @contextlib.asynccontextmanager
    async def foreground(
        self, resource: str, *, feature: str = ""
    ) -> AsyncIterator[None]:
        async with self.gate(resource).acquire(
            Priority.FOREGROUND, spans=self.spans, feature=feature
        ):
            yield

    @contextlib.asynccontextmanager
    async def gate_current(
        self, resource: str, *, feature: str = ""
    ) -> AsyncIterator[None]:
        """Acquire `resource` using the current task's ContextVar priority."""
        async with self.gate(resource).acquire(
            current_priority(), spans=self.spans, feature=feature
        ):
            yield

    def trigger_stats(self, trigger: str) -> TriggerStats:
        st = self._stats.get(trigger)
        if st is None:
            st = TriggerStats()
            self._stats[trigger] = st
        return st

    def current_epoch(self, scope: str) -> int:
        return self._epochs.get(scope, 0)

    def bump_epoch(self, scope: str) -> int:
        """Advance scope epoch, cancelling older in-flight jobs and squashing cache."""
        nxt = self._epochs.get(scope, 0) + 1
        self._epochs[scope] = nxt
        self.cancel_scope(scope)
        return nxt

    def _account_evicted(self, entry: _CacheEntry, now: float) -> None:
        self._cache_bytes = max(0, self._cache_bytes - entry.size_bytes)
        st = self.trigger_stats(entry.trigger)
        st.evicted += 1
        if not entry.consumed:
            st.record_miss(entry.compute_ms, now=now)

    def _evict_expired(self) -> None:
        now = self._clock()
        expired = [k for k, e in self._cache.items() if e.expires_at <= now]
        for key in expired:
            entry = self._cache.pop(key, None)
            if entry is not None:
                self._account_evicted(entry, now)

    def _put_cache(self, entry: _CacheEntry) -> None:
        self._evict_expired()
        old = self._cache.pop(entry.key, None)
        if old is not None:
            self._cache_bytes = max(0, self._cache_bytes - old.size_bytes)
        if entry.size_bytes > self.max_bytes:
            self.trigger_stats(entry.trigger).evicted += 1
            return
        now = self._clock()
        while self._cache and (
            len(self._cache) >= self.max_entries
            or self._cache_bytes + entry.size_bytes > self.max_bytes
        ):
            _, victim = self._cache.popitem(last=False)
            self._account_evicted(victim, now)
        self._cache[entry.key] = entry
        self._cache_bytes += entry.size_bytes

    def _drop_cache_key(self, key: str, *, count_miss: bool) -> bool:
        entry = self._cache.pop(key, None)
        if entry is None:
            return False
        self._cache_bytes = max(0, self._cache_bytes - entry.size_bytes)
        if count_miss and not entry.consumed:
            self.trigger_stats(entry.trigger).record_miss(
                entry.compute_ms, now=self._clock()
            )
        return True

    def _resolve_submit_epoch(
        self, scope: str, epoch: int | None, st: TriggerStats
    ) -> int | None:
        if epoch is None:
            return self.current_epoch(scope)
        cur = self._epochs.get(scope, 0)
        if epoch > cur:
            self._epochs[scope] = epoch
        elif epoch < cur:
            st.stale_squashed += 1
            return None
        return epoch

    def _try_coalesce_submit[T](
        self, handle: SpeculativeHandle[T], now: float, st: TriggerStats
    ) -> SpeculativeHandle[T] | None:
        cached = self._cache.get(handle.key)
        if (
            cached is not None
            and cached.scope == handle.scope
            and cached.epoch == handle.epoch
            and cached.expires_at > now
        ):
            self._cache.move_to_end(handle.key)
            st.coalesced += 1
            return handle

        inflight = self._inflight.get(handle.key)
        if inflight is not None and not inflight.task.done():
            if inflight.scope == handle.scope and inflight.epoch == handle.epoch:
                st.coalesced += 1
                return handle
            inflight.task.cancel()
            self._inflight.pop(handle.key, None)
        return None

    def _record_spec_span(
        self, trigger: str, scope: str, duration_ms: float, outcome: str
    ) -> None:
        self.spans.record(
            trigger,
            "compute",
            duration_ms,
            priority=Priority.SPECULATIVE,
            outcome=outcome,
            metadata={"scope": scope},
        )

    def _store_speculative_result[T](
        self,
        handle: SpeculativeHandle[T],
        result: T,
        compute_ms: float,
        ttl_s: float,
        size_bytes: int,
        st: TriggerStats,
    ) -> T | None:
        self._record_spec_span(handle.trigger, handle.scope, compute_ms, "ok")
        if self.current_epoch(handle.scope) != handle.epoch:
            st.stale_squashed += 1
            st.record_miss(compute_ms, now=self._clock())
            return None
        st.completed += 1
        self._put_cache(
            _CacheEntry(
                trigger=handle.trigger,
                scope=handle.scope,
                key=handle.key,
                epoch=handle.epoch,
                value=result,
                size_bytes=max(0, size_bytes),
                compute_ms=compute_ms,
                expires_at=self._clock() + max(0.01, ttl_s),
            )
        )
        return result

    async def _run_speculative_task[T](
        self,
        handle: SpeculativeHandle[T],
        coro_factory: Callable[[], Awaitable[T]],
        resource: str | None,
        ttl_s: float,
        size_fn: Callable[[T], int] | None,
        delay_s: float,
        st: TriggerStats,
    ) -> T | None:
        t_run_0 = time.perf_counter_ns()
        prio_tok = _CURRENT_PRIORITY.set(Priority.SPECULATIVE)
        try:
            if delay_s > 0.0:
                await asyncio.sleep(delay_s)
                if self.current_epoch(handle.scope) != handle.epoch:
                    st.stale_squashed += 1
                    return None
            if resource is not None:
                async with self.gate(resource).acquire(
                    Priority.SPECULATIVE, spans=self.spans, feature=handle.trigger
                ):
                    result = await coro_factory()
            else:
                result = await coro_factory()
            compute_ms = (time.perf_counter_ns() - t_run_0) / 1_000_000.0
            sz = (
                size_fn(result)
                if size_fn is not None
                else estimate_payload_bytes(result)
            )
            return self._store_speculative_result(
                handle, result, compute_ms, ttl_s, sz, st
            )
        except SpeculationShed:
            st.shed_contention += 1
            return None
        except asyncio.CancelledError:
            cancel_ms = (time.perf_counter_ns() - t_run_0) / 1_000_000.0
            st.cancelled += 1
            st.max_cancel_latency_ms = max(st.max_cancel_latency_ms, cancel_ms)
            st.wasted_compute_ms_total += cancel_ms
            self._record_spec_span(handle.trigger, handle.scope, cancel_ms, "cancelled")
            raise
        except Exception:
            err_ms = (time.perf_counter_ns() - t_run_0) / 1_000_000.0
            st.record_error(err_ms, now=self._clock())
            self._record_spec_span(handle.trigger, handle.scope, err_ms, "error")
            log.debug(
                "Speculative task %s (%s) failed",
                handle.trigger,
                handle.key,
                exc_info=True,
            )
            return None
        finally:
            _CURRENT_PRIORITY.reset(prio_tok)
            cur = self._inflight.get(handle.key)
            if cur is not None and cur.task is asyncio.current_task():
                self._inflight.pop(handle.key, None)

    def submit[T](
        self,
        trigger: str,
        key: str,
        coro_factory: Callable[[], Awaitable[T]],
        *,
        scope: str,
        epoch: int | None = None,
        resource: str | None = None,
        ttl_s: float = 120.0,
        size_fn: Callable[[Any], int] | None = None,
        delay_s: float = 0.0,
    ) -> SpeculativeHandle[T] | None:
        """Schedule a side-effect-free speculative job under admission control."""
        st = self.trigger_stats(trigger)
        st.submitted += 1
        if not self.enabled:
            st.shed_disabled += 1
            return None

        now = self._clock()
        self._evict_expired()
        active_epoch = self._resolve_submit_epoch(scope, epoch, st)
        if active_epoch is None:
            return None

        handle: SpeculativeHandle[T] = SpeculativeHandle(
            trigger, scope, key, active_epoch
        )
        coalesced = self._try_coalesce_submit(handle, now, st)
        if coalesced is not None:
            return coalesced

        if not st.allow_admission(now):
            st.shed_breaker += 1
            return None
        if resource is not None and not self.gate(resource).can_admit_speculative():
            st.shed_contention += 1
            self.gate(resource).stats.spec_shed += 1
            return None

        st.admitted += 1
        started_ns = time.perf_counter_ns()
        task = asyncio.create_task(
            self._run_speculative_task(
                handle, coro_factory, resource, ttl_s, size_fn, delay_s, st
            ),
            name=f"spec:{trigger}:{key[:48]}",
        )
        self._inflight[key] = _InFlightEntry(
            trigger=trigger,
            scope=scope,
            key=key,
            epoch=active_epoch,
            task=task,
            started_ns=started_ns,
            ttl_s=ttl_s,
            size_fn=size_fn,
        )
        return handle

    def _is_entry_stale(
        self,
        entry_scope: str,
        entry_epoch: int,
        scope: str | None,
        expected_epoch: int | None,
    ) -> bool:
        return (
            (scope is not None and entry_scope != scope)
            or (expected_epoch is not None and entry_epoch != expected_epoch)
            or self.current_epoch(entry_scope) != entry_epoch
        )

    def peek_cached(
        self,
        key: str,
        *,
        scope: str | None = None,
        expected_epoch: int | None = None,
    ) -> Any | None:
        """Non-blocking cache check (does not consume or await)."""
        self._evict_expired()
        entry = self._cache.get(key)
        if entry is None or self._is_entry_stale(
            entry.scope, entry.epoch, scope, expected_epoch
        ):
            return None
        return entry.value

    def _take_cache_hit(
        self,
        entry: _CacheEntry,
        keep_in_cache: bool,
        saved_ms: float,
        dispatch_ms: float,
        outcome: str,
    ) -> object:
        entry.consumed = True
        if not keep_in_cache:
            self._drop_cache_key(entry.key, count_miss=False)
        else:
            self._cache.move_to_end(entry.key)
        self.trigger_stats(entry.trigger).record_hit(saved_ms)
        self.spans.record(
            entry.trigger,
            "dispatch",
            dispatch_ms,
            priority=Priority.FOREGROUND,
            outcome=outcome,
            metadata={"saved_ms": round(saved_ms, 2)},
        )
        return entry.value

    def _consume_cached(
        self,
        key: str,
        scope: str | None,
        expected_epoch: int | None,
        keep_in_cache: bool,
    ) -> tuple[bool, object]:
        entry = self._cache.get(key)
        if entry is None:
            return False, None
        if self._is_entry_stale(entry.scope, entry.epoch, scope, expected_epoch):
            self.trigger_stats(entry.trigger).stale_squashed += 1
            self._drop_cache_key(key, count_miss=False)
            return True, None
        val = self._take_cache_hit(
            entry, keep_in_cache, entry.compute_ms, 0.0, "spec_hit_cached"
        )
        return True, val

    def _finalize_inflight_consume(
        self,
        key: str,
        inflight: _InFlightEntry,
        val: object,
        expected_epoch: int | None,
        keep_in_cache: bool,
        t_consume_0: int,
    ) -> object:
        if self._is_entry_stale(inflight.scope, inflight.epoch, None, expected_epoch):
            self.trigger_stats(inflight.trigger).stale_squashed += 1
            self._drop_cache_key(key, count_miss=False)
            return None

        elapsed_before_ms = max(0.0, (t_consume_0 - inflight.started_ns) / 1_000_000.0)
        cached = self._cache.get(key)
        if cached is not None:
            saved_ms = min(elapsed_before_ms, cached.compute_ms)
            dispatch_ms = (time.perf_counter_ns() - t_consume_0) / 1_000_000.0
            return self._take_cache_hit(
                cached, keep_in_cache, saved_ms, dispatch_ms, "spec_hit_inflight"
            )
        if val is None:
            return None
        self.trigger_stats(inflight.trigger).record_hit(elapsed_before_ms)
        return val

    async def consume(
        self,
        key: str,
        *,
        scope: str | None = None,
        expected_epoch: int | None = None,
        timeout_s: float | None = None,
        wait_if_inflight: bool = True,
        keep_in_cache: bool = False,
    ) -> Any | None:
        """Consume a prefetched result if fresh and epoch-valid; return None on miss."""
        self._evict_expired()
        t_consume_0 = time.perf_counter_ns()

        found_cached, cached_value = self._consume_cached(
            key, scope, expected_epoch, keep_in_cache
        )
        if found_cached:
            return cached_value

        inflight = self._inflight.get(key)
        if inflight is None or not wait_if_inflight:
            return None
        if self._is_entry_stale(inflight.scope, inflight.epoch, scope, expected_epoch):
            self.trigger_stats(inflight.trigger).stale_squashed += 1
            if not inflight.task.done():
                inflight.task.cancel()
            self._inflight.pop(key, None)
            return None

        done, _ = await asyncio.wait({inflight.task}, timeout=timeout_s)
        if (
            not done
            or inflight.task.cancelled()
            or inflight.task.exception() is not None
        ):
            return None
        return self._finalize_inflight_consume(
            key,
            inflight,
            inflight.task.result(),
            expected_epoch,
            keep_in_cache,
            t_consume_0,
        )

    def cancel_scope(
        self,
        scope: str,
        *,
        keep_key: str | None = None,
    ) -> int:
        """Cancel all in-flight tasks and drop unconsumed cache entries in `scope`."""
        cancelled = 0
        for key, inf in list(self._inflight.items()):
            if inf.scope != scope or key == keep_key:
                continue
            self._inflight.pop(key, None)
            if not inf.task.done():
                inf.task.cancel()
                cancelled += 1
        for key, entry in list(self._cache.items()):
            if entry.scope != scope or key == keep_key:
                continue
            self._drop_cache_key(key, count_miss=True)
        return cancelled

    def invalidate_key(self, key: str, *, count_miss: bool = False) -> bool:
        removed = False
        inf = self._inflight.pop(key, None)
        if inf is not None:
            removed = True
            if not inf.task.done():
                inf.task.cancel()
        if self._drop_cache_key(key, count_miss=count_miss):
            removed = True
        return removed

    async def shutdown(self) -> None:
        """Cancel and await every in-flight speculative task; clear bounded cache."""
        tasks = [inf.task for inf in self._inflight.values() if not inf.task.done()]
        self._inflight.clear()
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._cache.clear()
        self._cache_bytes = 0

    @property
    def inflight_count(self) -> int:
        return sum(1 for inf in self._inflight.values() if not inf.task.done())

    @property
    def cache_entries(self) -> int:
        return len(self._cache)

    @property
    def cache_bytes(self) -> int:
        return self._cache_bytes

    def snapshot(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "inflight": self.inflight_count,
            "cache_entries": len(self._cache),
            "cache_bytes": self._cache_bytes,
            "max_bytes": self.max_bytes,
            "triggers": {k: v.to_dict() for k, v in sorted(self._stats.items())},
            "gates": {
                name: {
                    "capacity": g.capacity,
                    "max_speculative": g.max_speculative,
                    "active_fg": g.active_foreground,
                    "active_spec": g.active_speculative,
                    "fg_acquired": g.stats.fg_acquired,
                    "spec_acquired": g.stats.spec_acquired,
                    "spec_shed": g.stats.spec_shed,
                    "preemptions": g.stats.preemptions,
                    "max_fg_wait_ms": round(g.stats.max_fg_wait_ms, 2),
                }
                for name, g in sorted(self._gates.items())
            },
            "spans": self.spans.summary(),
        }


_DEFAULT_GOVERNOR: SpeculativeGovernor = SpeculativeGovernor()


def default_governor() -> SpeculativeGovernor:
    """Return the process-wide shared speculative governor."""
    return _DEFAULT_GOVERNOR


def set_default_governor(governor: SpeculativeGovernor) -> None:
    """Replace the process-wide default governor (primarily for tests/benchmarks)."""
    global _DEFAULT_GOVERNOR
    _DEFAULT_GOVERNOR = governor
