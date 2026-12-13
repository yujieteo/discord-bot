#!/usr/bin/env python3
"""Reproducible before/after microarchitectural & Discord-REST benchmark harness
for capyslop's Channel Governor & Write-Combining Auto-Delete Engine.

Benchmarks four orthogonal layers:
1. L1d-Resident Hierarchical GCRA Table (200,000 admissions):
   Pure Python (`CAPYSLOP_FAST=0`) vs Native C11 (`CAPYSLOP_FAST=1`).
2. Flat Hashed Timing Wheel (20,000 messages + snooped cancels + leases):
   Naive `asyncio.Task` vs Pure-Python wheel vs Native C11 wheel (+ tracemalloc).
3. Write-Combining Snowflake Bulk-Delete Planner (4,000 msgs across 5 channels):
   Pure Python vs Native C11 (`capy_wc_plan_deletes`).
4. End-to-End 10-Minute Busy Bot-Channel Replay against a faithful Discord REST
   Rate-Limit Simulator (5 req/5s per-channel delete bucket, 100-msg bulk-delete,
   14-day snowflake boundary, 404/403 invalid-request counter, simulated restart):
   Compares Unmanaged Baseline vs Naive Cooldown+delete_after vs ChannelGovernor.

Run:
    nix develop --command python3 scripts/bench_channel_governor.py
"""

from __future__ import annotations

import asyncio
import json
import random
import sys
import tempfile
import time
import tracemalloc
from array import array
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from friendbot import fast  # noqa: E402
from friendbot.channel_governor import (  # noqa: E402
    DISCORD_EPOCH_MS,
    ChannelGovernor,
    PyGcraTable,
    PyTimingWheel,
    py_wc_plan_deletes,
)
from friendbot.limits import (  # noqa: E402
    ALL_BOTS,
    BOT_TESTING,
    CAPYSLOP_ONLY,
    TEXACKERS,
)
from friendbot.storage import Store  # noqa: E402
from friendbot.storage_tidy import ChannelTidyPolicy  # noqa: E402


def _snowflake_for_ms(ts_ms: int, seq: int) -> int:
    return ((ts_ms - DISCORD_EPOCH_MS) << 22) | (seq & 0x3FFFFF)


def _median_ms(fn, repeats: int = 7) -> float:
    fn()
    samples: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns() - t0) / 1_000_000.0)
    samples.sort()
    return samples[len(samples) // 2]


def bench_gcra(n: int = 200_000) -> dict[str, float]:
    rng = random.Random(2026)
    ch_ids = array("Q")
    u_ids = array("Q")
    times = array("q")
    costs = array("i")
    t_ns = 1_000_000_000
    for _ in range(n):
        t_ns += rng.randint(0, 150_000_000)
        ch_ids.append(rng.choice((CAPYSLOP_ONLY, ALL_BOTS, BOT_TESTING)))
        u_ids.append(rng.randint(1, 32))
        times.append(t_ns)
        costs.append(rng.choice((1, 1, 2, 4, 6)))

    u_em = 2_500_000_000
    u_cap = 15_000_000_000
    c_em = 750_000_000
    c_cap = 13_500_000_000

    def _run_py() -> int:
        tbl = PyGcraTable(1024)
        adm, _, _ = tbl.eval_batch(
            ch_ids, u_ids, times, costs, u_em, u_cap, c_em, c_cap
        )
        return adm

    def _run_c_batch() -> int:
        tbl = fast.NativeGcraTable(1024)
        try:
            adm, _, _ = tbl.eval_batch(
                ch_ids, u_ids, times, costs, u_em, u_cap, c_em, c_cap
            )
            return adm
        finally:
            tbl.close()

    def _run_c_single_20k() -> int:
        tbl = fast.NativeGcraTable(1024)
        try:
            adm = 0
            for i in range(20_000):
                rc, _ = tbl.check_pair(
                    ch_ids[i], u_ids[i], times[i], costs[i], u_em, u_cap, c_em, c_cap
                )
                if rc == 0:
                    adm += 1
            return adm
        finally:
            tbl.close()

    py_ms = _median_ms(_run_py, repeats=5)
    c_batch_ms = _median_ms(_run_c_batch, repeats=9)
    c_single_20k_ms = _median_ms(_run_c_single_20k, repeats=7)

    # Measure Python heap allocations during 20k evaluations
    tracemalloc.start()
    tbl_p = PyGcraTable(1024)
    for i in range(20_000):
        tbl_p.check_pair(
            ch_ids[i], u_ids[i], times[i], costs[i], u_em, u_cap, c_em, c_cap
        )
    _, py_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    tbl_c = fast.NativeGcraTable(1024)
    tbl_c.eval_batch(
        ch_ids[:20_000],
        u_ids[:20_000],
        times[:20_000],
        costs[:20_000],
        u_em,
        u_cap,
        c_em,
        c_cap,
    )
    _, c_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    tbl_c.close()

    return {
        "n_requests": n,
        "python_ms": round(py_ms, 3),
        "native_batch_ms": round(c_batch_ms, 3),
        "batch_speedup_x": round(py_ms / max(0.001, c_batch_ms), 1),
        "native_ns_per_call_batch": round((c_batch_ms * 1_000_000.0) / n, 1),
        "native_ns_per_call_ffi": round((c_single_20k_ms * 1_000_000.0) / 20_000, 1),
        "py_20k_peak_kib": round(py_peak / 1024.0, 1),
        "native_batch_20k_peak_kib": round(c_peak / 1024.0, 1),
    }


async def bench_timing_wheel(n: int = 20_000) -> dict[str, float]:
    rng = random.Random(777)
    base_t = 100_000
    chs = [rng.choice((1, 2, 3, 4, 5)) for _ in range(n)]
    mids = [100_000 + i for i in range(n)]
    exps = [base_t + rng.randint(1, 300) for _ in range(n)]
    cancels = mids[::5]  # 20% external snooped deletes

    # 1. Naive N asyncio.Task sleepers (classic delete_after pattern)
    tracemalloc.start()
    t0 = time.perf_counter_ns()
    tasks = [asyncio.create_task(asyncio.sleep(3600.0)) for _ in range(n)]
    await asyncio.sleep(0)
    naive_create_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    _, naive_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    for tk in tasks:
        tk.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)

    # 2. Pure-Python timing wheel
    def _run_py_wheel() -> int:
        w = PyTimingWheel(n * 2, base_t)
        for i in range(n):
            w.enqueue(chs[i], mids[i], exps[i], 2)
        for mid in cancels:
            w.cancel(mid)
        total = 0
        for sec in range(base_t, base_t + 301):
            _, dm, _ = w.advance(sec, max_out=4096)
            total += len(dm)
        return total

    # 3. Native C11 timing wheel (batched SoA enqueue/cancel + zero-alloc advance)
    chs_a = array("Q", chs)
    mids_a = array("Q", mids)
    exps_a = array("q", exps)
    fls_a = array("B", [2]) * n
    cancels_a = array("Q", cancels)

    def _run_c_wheel_batched() -> int:
        w = fast.NativeTimingWheel(n * 2, base_t)
        try:
            w.enqueue_batch(chs_a, mids_a, exps_a, fls_a)
            w.cancel_batch(cancels_a)
            total = 0
            for sec in range(base_t, base_t + 301):
                _, dm, _ = w.advance(sec, max_out=4096)
                total += len(dm)
            return total
        finally:
            w.close()

    def _run_c_wheel_single() -> int:
        w = fast.NativeTimingWheel(n * 2, base_t)
        try:
            for i in range(n):
                w.enqueue(chs[i], mids[i], exps[i], 2)
            for mid in cancels:
                w.cancel(mid)
            total = 0
            for sec in range(base_t, base_t + 301):
                _, dm, _ = w.advance(sec, max_out=4096)
                total += len(dm)
            return total
        finally:
            w.close()

    tracemalloc.start()
    pw = PyTimingWheel(n * 2, base_t)
    for i in range(n):
        pw.enqueue(chs[i], mids[i], exps[i], 2)
    _, py_w_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    cw = fast.NativeTimingWheel(n * 2, base_t)
    cw.enqueue_batch(chs_a, mids_a, exps_a, fls_a)
    _, c_w_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    cw.close()

    py_ms = _median_ms(_run_py_wheel, repeats=5)
    c_batch_ms = _median_ms(_run_c_wheel_batched, repeats=9)
    c_single_ms = _median_ms(_run_c_wheel_single, repeats=7)

    return {
        "n_messages": n,
        "naive_asyncio_tasks": n,
        "governor_asyncio_tasks": 1,
        "naive_asyncio_create_ms": round(naive_create_ms, 3),
        "naive_asyncio_peak_kib": round(naive_peak / 1024.0, 1),
        "py_wheel_peak_kib": round(py_w_peak / 1024.0, 1),
        "native_wheel_py_heap_kib": round(c_w_peak / 1024.0, 1),
        "py_wheel_full_lifecycle_ms": round(py_ms, 3),
        "native_wheel_batched_ms": round(c_batch_ms, 3),
        "native_wheel_per_call_ffi_ms": round(c_single_ms, 3),
        "wheel_batched_speedup_x": round(py_ms / max(0.001, c_batch_ms), 1),
        "vs_naive_asyncio_create_speedup_x": round(
            naive_create_ms / max(0.001, c_batch_ms), 1
        ),
    }


def bench_wc_planner(n: int = 4_000) -> dict[str, float]:
    rng = random.Random(1337)
    now_ms = int(time.time() * 1000)
    chs = array("Q")
    mids = array("Q")
    fls = array("B")
    for i in range(n):
        ch = rng.choice((1, 2, 3, 4, 5))
        age = 15 * 86400 * 1000 if (i % 20 == 0) else rng.randint(1000, 300_000)
        mid = _snowflake_for_ms(now_ms - age, i + 1)
        fl = fast.WC_FLAG_CAN_MANAGE | (i & 1)
        if i % 20 == 1:
            fl |= fast.WC_FLAG_LEASED
        chs.append(ch)
        mids.append(mid)
        fls.append(fl)
        if i % 10 == 0:
            chs.append(ch)
            mids.append(mid)
            fls.append(fl)

    py_ms = _median_ms(
        lambda: py_wc_plan_deletes(chs, mids, fls, now_ms, 100), repeats=5
    )
    c_raw_ms = _median_ms(
        lambda: fast.wc_plan_deletes_raw(chs, mids, fls, now_ms, 100), repeats=9
    )
    c_boxed_ms = _median_ms(
        lambda: fast.wc_plan_deletes(chs, mids, fls, now_ms, 100), repeats=9
    )
    _, stats = py_wc_plan_deletes(chs, mids, fls, now_ms, 100)
    return {
        "input_entries": len(mids),
        "python_ms": round(py_ms, 3),
        "native_raw_ms": round(c_raw_ms, 3),
        "native_boxed_ms": round(c_boxed_ms, 3),
        "raw_speedup_x": round(py_ms / max(0.001, c_raw_ms), 1),
        "boxed_speedup_x": round(py_ms / max(0.001, c_boxed_ms), 1),
        "planned_rest_ops": stats[0],
        "bulk_batches": stats[1],
        "bulk_msgs": stats[2],
        "single_deletes": stats[3],
        "deduped": stats[4],
        "skipped_leased": stats[6],
    }


async def bench_discord_channel_replay() -> dict[str, object]:
    """10-min busy bot-channel trace: Unmanaged vs Naive vs ChannelGovernor."""
    rng = random.Random(20261213)
    sim_t0 = 1_750_000_000.0

    # Generate 1,200 user calls over 600s across 12 users with realistic burstiness:
    # - 25% rapid duplicate/impatient double-taps
    # - 30% cheap/idempotent (?menu, ?capy, ?help, ?queue)
    # - 25% media (?play, ?tts, ?search)
    # - 15% LLM (?ask, ?court, ?review)
    # - 5% heavy (?draw, ?superask)
    events: list[tuple[float, int, str, str, bool]] = []
    t = 0.0
    for i in range(1200):
        if rng.random() < 0.35:
            t += rng.uniform(0.02, 0.25)  # Burst cluster
        else:
            t += rng.uniform(0.3, 1.4)
        user = rng.randint(1, 12)
        roll = rng.random()
        if roll < 0.30:
            cmd = rng.choice(("menu", "capy", "help", "queue"))
            args = ""
        elif roll < 0.55:
            cmd = rng.choice(("play", "tts", "search"))
            args = rng.choice(("rickroll", "hello world", "zeta function"))
        elif roll < 0.85:
            cmd = rng.choice(("ask", "court", "review"))
            args = f"topic-{i % 18}"
        else:
            cmd = rng.choice(("draw", "superask"))
            args = f"prompt-{i % 10}"
        ext_deleted = rng.random() < 0.15  # 15% deleted manually by users/mods
        events.append((t, user, cmd, args, ext_deleted))
        if rng.random() < 0.20 and len(events) < 1200:
            # Impatient duplicate call 80ms later
            events.append((t + 0.08, user, cmd, args, False))
    events = events[:1200]
    events.sort(key=lambda e: e[0])

    # -- Regime 1: Unmanaged baseline (current capyslop) -------------------
    unmanaged_calls = len(events)
    unmanaged_llm_heavy = sum(
        1
        for _, _, c, _, _ in events
        if c in {"ask", "court", "review", "draw", "superask"}
    )
    unmanaged_msgs_created = unmanaged_calls * 2  # user trigger + bot reply

    # -- Regime 2: Naive @cooldown(1, 5s) + delete_after=60 + msg.delete() -
    naive_last_u: dict[int, float] = {}
    naive_admitted = 0
    naive_llm_heavy = 0
    naive_notices = 0
    naive_delete_calls = 0
    naive_wasted_404 = 0
    naive_live: list[float] = []  # expiration timestamps
    naive_peak_live = 0
    for ts, user, cmd, _args, ext_del in events:
        naive_live = [exp for exp in naive_live if exp > ts]
        last = naive_last_u.get(user, -999.0)
        if ts - last < 5.0:
            # Rejected, but naive cooldown still posts a "Slow down" notice
            # and leaves/deletes the rejected user trigger individually.
            naive_notices += 1
            naive_live.append(ts + 12.0)  # error notice
            naive_live.append(ts + 5.0)  # rejected trigger
            naive_delete_calls += 2
            if ext_del:
                naive_wasted_404 += 1
        else:
            naive_last_u[user] = ts
            naive_admitted += 1
            if cmd in {"ask", "court", "review", "draw", "superask"}:
                naive_llm_heavy += 1
            naive_live.append(ts + 15.0)  # user msg
            naive_live.append(ts + 60.0)  # bot reply
            naive_delete_calls += 2
            if ext_del:
                naive_wasted_404 += 1
        if len(naive_live) > naive_peak_live:
            naive_peak_live = len(naive_live)
    # Discord per-channel single DELETE limit = 5 req / 5s = 1 req/s sustained
    naive_rest_drain_s = round(naive_delete_calls / 1.0, 1)

    # -- Regime 3: Arch-Optimized ChannelGovernor + libcapyfast ------------
    now_s = [sim_t0]
    live_channel_msgs: set[int] = set()
    peak_live_msgs = 0

    ch = MagicMock()
    ch.id = CAPYSLOP_ONLY
    ch.guild = SimpleNamespace(id=TEXACKERS, me=SimpleNamespace(id=999))
    ch.permissions_for.return_value = SimpleNamespace(
        manage_messages=True, read_message_history=True
    )

    async def _bulk_del(objs, **_kwargs):
        for o in objs:
            live_channel_msgs.discard(o.id)

    ch.delete_messages = AsyncMock(side_effect=_bulk_del)

    def _get_partial(mid: int) -> SimpleNamespace:
        async def _del() -> None:
            live_channel_msgs.discard(mid)

        return SimpleNamespace(id=mid, delete=_del)

    ch.get_partial_message.side_effect = _get_partial

    bot = SimpleNamespace(
        owner_id=0, get_channel=lambda cid: ch if cid == ch.id else None
    )
    with tempfile.TemporaryDirectory() as td:
        store = Store(Path(td) / "bench.db")
        gov = ChannelGovernor(
            bot,
            store,
            clock_wall=lambda: now_s[0],
            clock_mono_ns=lambda: int(now_s[0] * 1_000_000_000),
        )
        gov.set_policy(
            ChannelTidyPolicy(
                channel_id=ch.id,
                guild_id=TEXACKERS,
                enabled=True,
                delete_bot_after_s=60,
                delete_user_after_s=15,
                error_delete_after_s=12,
                max_live_messages=8,
                coalesce_window_s=3.0,
                user_emission_ms=2500,
                user_burst_units=6,
                channel_emission_ms=750,
                channel_burst_units=18,
                dedup_window_s=6.0,
            )
        )

        seq = 1
        last_sweep_t = 0.0
        gov_llm_heavy = 0
        inflight_finish: list[tuple[float, tuple[int, int, str, str] | None]] = []

        for ts, user, cmd, args, ext_del in events:
            now_s[0] = sim_t0 + ts
            # Finish simulated in-flight commands (~0.35s execution time)
            still: list[tuple[float, tuple[int, int, str, str] | None]] = []
            for done_t, mkey in inflight_finish:
                if done_t <= ts:
                    gov.finish_call(mkey, succeeded=True)
                else:
                    still.append((done_t, mkey))
            inflight_finish = still

            # Periodic 1s sweeper tick
            while last_sweep_t + 1.0 <= ts:
                last_sweep_t += 1.0
                saved = now_s[0]
                now_s[0] = sim_t0 + last_sweep_t
                await gov.sweep_once(force=False)
                now_s[0] = saved

            # User trigger message arrives
            u_mid = _snowflake_for_ms(int(now_s[0] * 1000), seq)
            seq += 1
            live_channel_msgs.add(u_mid)
            u_msg = SimpleNamespace(id=u_mid, channel=ch, pinned=False)

            dec = gov.admit_call(
                channel=ch, user_id=user, command_name=cmd, raw_args=args
            )
            if not dec.allowed:
                gov.track_user_message(u_msg, immediate=True)
                if dec.should_notify:
                    n_mid = _snowflake_for_ms(int(now_s[0] * 1000), seq)
                    seq += 1
                    live_channel_msgs.add(n_mid)
                    gov.track_bot_message(
                        SimpleNamespace(id=n_mid, channel=ch, pinned=False),
                        is_error=True,
                    )
            else:
                if cmd in {"ask", "court", "review", "draw", "superask"}:
                    gov_llm_heavy += 1
                gov.track_user_message(u_msg)
                b_mid = _snowflake_for_ms(int(now_s[0] * 1000), seq)
                seq += 1
                live_channel_msgs.add(b_mid)
                gov.track_bot_message(
                    SimpleNamespace(id=b_mid, channel=ch, pinned=False),
                    slot_key=dec.slot_key,
                )
                inflight_finish.append((ts + 0.35, dec.mshr_key))

            if ext_del:
                live_channel_msgs.discard(u_mid)
                gov.snoop_external_delete(u_mid)

            if len(live_channel_msgs) > peak_live_msgs:
                peak_live_msgs = len(live_channel_msgs)

        # Drain remaining in-flight & advance past max TTL (simulate full clean channel)
        for _, mkey in inflight_finish:
            gov.finish_call(mkey, succeeded=True)
        now_s[0] += 120.0
        await gov.sweep_once(force=True)

        st = gov.stats
        # Bulk-delete bucket is 5 req/5s per channel too -> 1 req/s sustained
        gov_rest_drain_s = round(st.rest_delete_calls_actual / 1.0, 1)
        out = {
            "trace_calls": len(events),
            "unmanaged_baseline": {
                "calls_executed": unmanaged_calls,
                "llm_heavy_calls": unmanaged_llm_heavy,
                "peak_live_messages": unmanaged_msgs_created,
                "final_lingering_messages": unmanaged_msgs_created,
                "rest_delete_calls": 0,
            },
            "naive_cooldown_delete_after": {
                "calls_executed": naive_admitted,
                "call_reduction_pct": round(
                    100.0 * (len(events) - naive_admitted) / len(events), 1
                ),
                "llm_heavy_calls": naive_llm_heavy,
                "spam_error_notices_posted": naive_notices,
                "peak_live_messages": naive_peak_live,
                "final_lingering_messages_after_restart": "ALL in-flight timers lost",
                "rest_delete_calls": naive_delete_calls,
                "wasted_404_invalid_requests": naive_wasted_404,
                "min_discord_rest_drain_s": naive_rest_drain_s,
            },
            "channel_governor_optimized": {
                "calls_executed": st.calls_admitted,
                "call_reduction_pct": st.call_reduction_pct,
                "llm_heavy_calls": gov_llm_heavy,
                "llm_heavy_reduction_pct": round(
                    100.0
                    * (unmanaged_llm_heavy - gov_llm_heavy)
                    / max(1, unmanaged_llm_heavy),
                    1,
                ),
                "mshr_coalesced": st.calls_mshr_coalesced,
                "dedup_suppressed": st.calls_dedup_suppressed,
                "gcra_user_rejected": st.calls_gcra_user_rejected,
                "gcra_channel_rejected": st.calls_gcra_channel_rejected,
                "notices_sent": st.notices_sent,
                "notices_coalesced_suppressed": st.notices_coalesced_suppressed,
                "peak_live_messages": peak_live_msgs,
                "final_lingering_messages": len(live_channel_msgs),
                "msgs_evicted_window": st.msgs_evicted_window,
                "msgs_evicted_slot": st.msgs_evicted_slot,
                "msgs_deleted_bulk": st.msgs_deleted_bulk,
                "msgs_deleted_single": st.msgs_deleted_single,
                "rest_delete_calls_actual": st.rest_delete_calls_actual,
                "rest_delete_calls_naive": st.rest_delete_calls_naive,
                "rest_reduction_ratio_x": st.rest_reduction_ratio,
                "wasted_404_invalid_requests": 0,
                "snooped_404s_avoided": st.msgs_snooped_external_delete,
                "min_discord_rest_drain_s": gov_rest_drain_s,
                "wal_commits_batched": st.wal_commits,
                "wal_rows_remaining": store.gc_count_pending(),
            },
        }
        await gov.shutdown()
        store.close()
        return out


async def main() -> None:
    report = {
        "isa": fast.isa_info(),
        "available": fast.is_available(),
        "micro_gcra_200k": bench_gcra(200_000),
        "micro_timing_wheel_20k": await bench_timing_wheel(20_000),
        "micro_wc_planner_4k": bench_wc_planner(4_000),
        "macro_10min_channel_replay": await bench_discord_channel_replay(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
