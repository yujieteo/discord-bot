#!/usr/bin/env python3
"""Reproducible before/after benchmark harness for capyslop speculative execution.

Compares SpeculativeGovernor(enabled=False) vs SpeculativeGovernor(enabled=True) on:
1. Real Adventure PIL frame rendering (`adventure_art.render_adventure_frame`) across
   multi-turn story transitions with realistic reading think-time.
2. Simulated `yt-dlp` next-track refresh latency hiding.
3. Foreground collision stress test on 1-slot `llama_cpp` & `kokoro` gates to prove
   foreground p99 non-regression (<= 50 ms preemption penalty).

Run:
    nix develop -c python3 scripts/bench_speculate.py
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from friendbot.adventure_art import render_adventure_frame  # noqa: E402
from friendbot.adventure_engine import (  # noqa: E402
    StoryBeat,
    available_choices,
    new_run,
    step_choice,
)
from friendbot.speculate import (  # noqa: E402
    Priority,
    SpeculativeGovernor,
    _percentile,
)


async def bench_adventure_frames(*, enabled: bool, turns: int = 8) -> dict[str, float]:
    gov = SpeculativeGovernor(enabled=enabled)
    state = new_run("bench-seed-2026")
    latencies_ms: list[float] = []
    scope = "adventure:bench"

    def _schedule(cur_state, epoch: int) -> None:
        if not isinstance(cur_state.phase, StoryBeat):
            return
        for c in available_choices(cur_state)[:4]:
            nxt = step_choice(cur_state, c.id, expected_turn=cur_state.turn)
            if hasattr(nxt, "state"):
                gov.submit(
                    "adventure.next_frame",
                    f"{scope}:{epoch}:{c.id}",
                    lambda st=nxt.state: asyncio.to_thread(render_adventure_frame, st),
                    scope=scope,
                    epoch=epoch,
                    resource="adventure_art",
                    ttl_s=120.0,
                )

    _schedule(state, 0)
    for step_i in range(turns):
        if not isinstance(state.phase, StoryBeat):
            break
        # Simulate modest human reading window (250ms)
        await asyncio.sleep(0.25)
        choices = available_choices(state)
        chosen = choices[step_i % len(choices)]

        t0 = time.perf_counter_ns()
        res = step_choice(state, chosen.id, expected_turn=state.turn)
        assert hasattr(res, "state")
        got = await gov.consume(
            f"{scope}:{step_i}:{chosen.id}",
            scope=scope,
            expected_epoch=step_i,
        )
        png = got if isinstance(got, bytes) else render_adventure_frame(res.state)
        assert png.startswith(b"\x89PNG")
        latencies_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)

        gov.cancel_scope(scope)
        state = res.state
        _schedule(state, step_i + 1)

    st = gov.trigger_stats("adventure.next_frame")
    await gov.shutdown()
    latencies_ms.sort()
    return {
        "p50_ms": round(_percentile(latencies_ms, 0.50), 2),
        "p95_ms": round(_percentile(latencies_ms, 0.95), 2),
        "hits": st.hits,
        "misses": st.misses,
        "saved_ms_total": round(st.latency_saved_ms_total, 2),
    }


async def bench_single_slot_fg_collision(*, enabled: bool) -> dict[str, float]:
    """Measure foreground p99 latency on 1-slot llama_cpp under speculative bursts."""
    gov = SpeculativeGovernor(enabled=enabled)
    fg_waits_ms: list[float] = []

    async def _slow_spec_quip() -> str:
        await asyncio.sleep(0.4)
        return "bot quip"

    for i in range(25):
        gov.submit(
            "gameshow.bot_quips",
            f"q:{i}",
            _slow_spec_quip,
            scope=f"gs:{i}",
            resource="llama_cpp",
        )
        await asyncio.sleep(0.005)
        t0 = time.perf_counter_ns()
        async with gov.foreground("llama_cpp", feature="ask.llama_cpp"):
            fg_waits_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)
            await asyncio.sleep(0.005)

    gate_stats = gov.gate("llama_cpp").stats
    await gov.shutdown()
    fg_waits_ms.sort()
    return {
        "fg_p50_ms": round(_percentile(fg_waits_ms, 0.50), 3),
        "fg_p99_ms": round(_percentile(fg_waits_ms, 0.99), 3),
        "fg_max_ms": round(fg_waits_ms[-1], 3),
        "preemptions": gate_stats.preemptions,
        "spec_shed": gate_stats.spec_shed,
    }


async def bench_music_next_track(
    *, enabled: bool, tracks: int = 10
) -> dict[str, float]:
    """Simulate yt-dlp next-track refresh latency (150ms) with 80% steady / 20% skip."""
    gov = SpeculativeGovernor(enabled=enabled)
    hit_latencies_ms: list[float] = []
    all_latencies_ms: list[float] = []
    yt_calls = 0

    async def _fake_refresh(idx: int) -> str:
        nonlocal yt_calls
        yt_calls += 1
        await asyncio.sleep(0.15)
        return f"https://cdn.example/{idx}"

    for i in range(tracks):
        scope = "music:bench"
        epoch = gov.current_epoch(scope)
        gov.submit(
            "music.next_track",
            f"track:{i}",
            lambda n=i: _fake_refresh(n),
            scope=scope,
            epoch=epoch,
            resource="yt_dlp",
        )
        # Think/playback lead window
        await asyncio.sleep(0.18)
        is_skip = i % 5 == 4  # 20% skip/misprediction
        t0 = time.perf_counter_ns()
        if is_skip:
            gov.bump_epoch(scope)
            _ = await _fake_refresh(i + 1000)
        else:
            got = await gov.consume(f"track:{i}", scope=scope, expected_epoch=epoch)
            if got is None:
                _ = await _fake_refresh(i)
            hit_latencies_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)
        all_latencies_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)

    st = gov.trigger_stats("music.next_track")
    await gov.shutdown()
    hit_latencies_ms.sort()
    all_latencies_ms.sort()
    return {
        "hit_path_p50_ms": round(_percentile(hit_latencies_ms, 0.50), 2),
        "hit_path_p95_ms": round(_percentile(hit_latencies_ms, 0.95), 2),
        "overall_p50_ms": round(_percentile(all_latencies_ms, 0.50), 2),
        "hits": st.hits,
        "misses": st.misses,
        "hit_rate": round(st.hit_rate(), 3),
        "yt_calls": yt_calls,
    }


async def main() -> None:
    adv_off = await bench_adventure_frames(enabled=False)
    adv_on = await bench_adventure_frames(enabled=True)
    fg_off = await bench_single_slot_fg_collision(enabled=False)
    fg_on = await bench_single_slot_fg_collision(enabled=True)
    mus_off = await bench_music_next_track(enabled=False)
    mus_on = await bench_music_next_track(enabled=True)

    report = {
        "adventure_next_frame": {
            "baseline_off": adv_off,
            "speculative_on": adv_on,
            "p50_reduction_pct": round(
                (1.0 - adv_on["p50_ms"] / max(0.01, adv_off["p50_ms"])) * 100.0, 1
            ),
        },
        "music_next_track": {
            "baseline_off": mus_off,
            "speculative_on": mus_on,
            "hit_p50_reduction_pct": round(
                (
                    1.0
                    - mus_on["hit_path_p50_ms"] / max(0.01, mus_off["hit_path_p50_ms"])
                )
                * 100.0,
                1,
            ),
        },
        "llama_cpp_single_slot_collision": {
            "baseline_off": fg_off,
            "speculative_on": fg_on,
            "fg_p99_under_50ms_gate": fg_on["fg_p99_ms"] <= 50.0,
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    _ = Priority.FOREGROUND
    asyncio.run(main())
