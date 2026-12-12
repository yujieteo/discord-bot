"""Equivalence, race-oracle, preemption, and zero-leak tests for SpeculativeGovernor."""

from __future__ import annotations

import asyncio
import json
import random
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import psutil

from friendbot import adventure as adventure_mod
from friendbot import music as music_mod
from friendbot import search as search_mod
from friendbot.adventure_engine import (
    StoryBeat,
    available_choices,
    new_run,
)
from friendbot.karaoke_search import SpeculativePrefetcher
from friendbot.speculate import (
    Priority,
    PriorityResourceGate,
    SpanRecorder,
    SpeculationShed,
    SpeculativeGovernor,
    communicate_cancel_safe,
    default_governor,
    set_default_governor,
)
from friendbot.storage import Store


class FakeClock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, delta: float) -> None:
        self.now += delta


class PriorityGateTests(unittest.IsolatedAsyncioTestCase):
    async def test_foreground_preempts_single_slot_speculative_under_50ms(self) -> None:
        gate = PriorityResourceGate(
            "llama_cpp", capacity=1, max_speculative=1, preempt_speculative=True
        )
        spec_entered = asyncio.Event()
        spec_cancelled = asyncio.Event()

        async def _spec_worker() -> None:
            try:
                async with gate.acquire(Priority.SPECULATIVE):
                    spec_entered.set()
                    await asyncio.sleep(10.0)
            except asyncio.CancelledError:
                spec_cancelled.set()
                raise

        spec_task = asyncio.create_task(_spec_worker())
        await asyncio.wait_for(spec_entered.wait(), timeout=1.0)

        t0 = time.perf_counter()
        async with gate.acquire(Priority.FOREGROUND):
            fg_wait_ms = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(gate.active_foreground, 1)
            self.assertEqual(gate.active_speculative, 0)

        await asyncio.wait_for(spec_cancelled.wait(), timeout=1.0)
        with self.assertRaises(asyncio.CancelledError):
            await spec_task

        self.assertLess(fg_wait_ms, 50.0)
        self.assertEqual(gate.stats.preemptions, 1)
        self.assertEqual(gate.total_active, 0)

    async def test_speculative_shed_immediately_when_foreground_active(self) -> None:
        gate = PriorityResourceGate(
            "kokoro", capacity=1, max_speculative=1, preempt_speculative=True
        )
        async with gate.acquire(Priority.FOREGROUND):
            with self.assertRaises(SpeculationShed):
                async with gate.acquire(Priority.SPECULATIVE):
                    self.fail("Speculative task must not enter while foreground active")
        self.assertEqual(gate.stats.spec_shed, 1)
        self.assertEqual(gate.stats.spec_acquired, 0)

    async def test_reentrant_gate_same_task_does_not_deadlock(self) -> None:
        gov = SpeculativeGovernor(enabled=True)
        ran = False

        async def _nested() -> str:
            nonlocal ran
            async with gov.gate_current("llama_cpp", feature="test"):
                ran = True
                return "ok"

        h = gov.submit(
            "test.reentrant",
            "k1",
            _nested,
            scope="s1",
            resource="llama_cpp",
        )
        assert h is not None
        res = await gov.consume(h.key, scope=h.scope, expected_epoch=h.epoch)
        self.assertTrue(ran)
        self.assertEqual(res, "ok")
        await gov.shutdown()


class SubprocessCancelSafetyTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancel_kills_entire_process_group_with_zero_orphans(self) -> None:
        # Spawn a python parent that spawns a sleeping child in the same process group
        pid_file = Path(tempfile.mkstemp(prefix="capy-pg-test-")[1])
        try:
            script = (
                "import os, subprocess, sys, time\n"
                "child = subprocess.Popen(\n"
                "    [sys.executable, '-c', 'import time; time.sleep(60)']\n"
                ")\n"
                f"open({str(pid_file)!r}, 'w').write(\n"
                "    f'{os.getpid()},{child.pid}'\n"
                ")\n"
                "time.sleep(60)\n"
            )
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-c",
                script,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
            task = asyncio.create_task(communicate_cancel_safe(proc, timeout_s=30.0))

            # Wait for both parent & grandchild PIDs to be written
            deadline = time.monotonic() + 5.0
            pids: tuple[int, int] | None = None
            while time.monotonic() < deadline:
                raw = pid_file.read_text(encoding="utf-8").strip()
                if "," in raw:
                    a, b = raw.split(",", 1)
                    pids = (int(a), int(b))
                    break
                await asyncio.sleep(0.02)
            assert pids is not None, "Test subprocess did not write PIDs in time"
            parent_pid, child_pid = pids

            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

            # Allow OS brief reap time and verify NEITHER parent nor grandchild is alive
            await asyncio.sleep(0.05)
            for pid in (parent_pid, child_pid):
                self.assertFalse(
                    psutil.pid_exists(pid),
                    f"Orphan process {pid} survived cancellation!",
                )
        finally:
            pid_file.unlink(missing_ok=True)


class GovernorInvariantsTests(unittest.IsolatedAsyncioTestCase):
    async def test_epoch_fencing_squashes_stale_completion(self) -> None:
        gov = SpeculativeGovernor(enabled=True)
        gate_ev = asyncio.Event()
        started = asyncio.Event()

        async def _slow() -> str:
            started.set()
            try:
                await gate_ev.wait()
            except asyncio.CancelledError:
                raise
            return "stale-value"

        h = gov.submit("t.epoch", "k1", _slow, scope="room:1", epoch=1)
        assert h is not None
        await asyncio.wait_for(started.wait(), timeout=1.0)

        # Advance epoch before slow task finishes
        new_epoch = gov.bump_epoch("room:1")
        self.assertEqual(new_epoch, 2)
        gate_ev.set()
        await asyncio.sleep(0.02)

        got = await gov.consume("k1", scope="room:1", expected_epoch=1)
        self.assertIsNone(got)
        self.assertEqual(gov.cache_entries, 0)
        await gov.shutdown()

    async def test_cross_scope_isolation_in_karaoke_prefetcher(self) -> None:
        gov = SpeculativeGovernor(enabled=True)
        prefetcher = SpeculativePrefetcher(governor=gov, resource=None)

        async def _fetch(val: str) -> str:
            await asyncio.sleep(0.03)
            return val

        prefetcher.prefetch("yt:A:song", lambda: _fetch("track-A"), scope="picker:A")
        prefetcher.prefetch("yt:B:song", lambda: _fetch("track-B"), scope="picker:B")

        # Guild A cancels its picker; Guild B MUST remain unaffected!
        cancelled = prefetcher.cancel_scope("picker:A")
        self.assertEqual(cancelled, 1)

        res_a = await prefetcher.consume("yt:A:song", scope="picker:A")
        res_b = await prefetcher.consume("yt:B:song", scope="picker:B")
        self.assertIsNone(res_a)
        self.assertEqual(res_b, "track-B")
        await gov.shutdown()

    async def test_single_flight_coalescing_and_bounded_memory_ttl(self) -> None:
        clock = FakeClock(100.0)
        gov = SpeculativeGovernor(
            enabled=True, max_entries=3, max_bytes=2048, clock=clock
        )
        calls = 0

        async def _make(payload: bytes) -> bytes:
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.01)
            return payload

        h1 = gov.submit(
            "t.dedupe", "k1", lambda: _make(b"x" * 900), scope="s", ttl_s=10
        )
        h2 = gov.submit(
            "t.dedupe", "k1", lambda: _make(b"x" * 900), scope="s", ttl_s=10
        )
        self.assertEqual(h1, h2)
        val = await gov.consume("k1", scope="s", keep_in_cache=True)
        self.assertEqual(val, b"x" * 900)
        self.assertEqual(calls, 1)
        self.assertEqual(gov.trigger_stats("t.dedupe").coalesced, 1)

        # Insert two more 900-byte entries -> max_bytes=2048 forces LRU eviction
        for key in ("k2", "k3"):
            gov.submit("t.dedupe", key, lambda: _make(b"y" * 900), scope="s", ttl_s=10)
            await gov.consume(key, scope="s", keep_in_cache=True)
        self.assertLessEqual(gov.cache_bytes, 2048)
        self.assertLessEqual(gov.cache_entries, 2)

        # Advance clock past TTL -> entries expire automatically
        clock.advance(15.0)
        self.assertIsNone(gov.peek_cached("k3", scope="s"))
        self.assertEqual(gov.cache_entries, 0)
        self.assertEqual(gov.cache_bytes, 0)
        await gov.shutdown()

    async def test_adaptive_circuit_breaker_opens_and_recovers_on_half_open_hit(
        self,
    ) -> None:
        clock = FakeClock(500.0)
        gov = SpeculativeGovernor(enabled=True, clock=clock)

        async def _val(i: int) -> str:
            return f"v-{i}"

        # Drive 10 misses (TTL expire without consume) so EWMA drops below 0.25
        for i in range(10):
            gov.submit("t.noisy", f"m-{i}", lambda n=i: _val(n), scope="s", ttl_s=1.0)
            await asyncio.sleep(0.005)
            clock.advance(2.0)
            gov.peek_cached(f"m-{i}")

        st = gov.trigger_stats("t.noisy")
        self.assertGreater(st.breaker_open_until, clock.now)

        # Next submission while open is shed immediately
        shed = gov.submit("t.noisy", "blocked", lambda: _val(99), scope="s")
        self.assertIsNone(shed)
        self.assertGreaterEqual(st.shed_breaker, 1)

        # Advance past cooldown -> 1 half-open probe allowed; hit closes breaker
        clock.advance(60.0)
        probe = gov.submit("t.noisy", "probe", lambda: _val(100), scope="s", ttl_s=30.0)
        self.assertIsNotNone(probe)
        assert probe is not None
        got = await gov.consume(probe.key, scope=probe.scope)
        self.assertEqual(got, "v-100")
        self.assertEqual(st.breaker_open_until, 0.0)
        await gov.shutdown()

    async def test_burst_100_cancellations_leaves_zero_leaked_tasks(self) -> None:
        gov = SpeculativeGovernor(enabled=True)

        async def _hang() -> bytes:
            await asyncio.sleep(30.0)
            return b"never"

        for i in range(100):
            gov.submit("t.burst", f"b-{i}", _hang, scope=f"scope-{i % 5}")

        for s in range(5):
            gov.cancel_scope(f"scope-{s}")

        await gov.shutdown()
        await asyncio.sleep(0.02)

        leaked = [
            t
            for t in asyncio.all_tasks()
            if t.get_name().startswith("spec:t.burst:") and not t.done()
        ]
        self.assertEqual(len(leaked), 0)
        self.assertEqual(gov.inflight_count, 0)
        self.assertEqual(gov.cache_entries, 0)
        self.assertEqual(gov.cache_bytes, 0)

    async def test_span_recorder_percentiles_and_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "spans.jsonl"
            rec = SpanRecorder(capacity=32, jsonl_path=log_path)
            for ms in (10.0, 20.0, 30.0, 40.0, 100.0):
                rec.record("feat", "compute", ms, priority=Priority.FOREGROUND)
            with rec.span("feat", "dispatch", priority=Priority.SPECULATIVE):
                await asyncio.sleep(0.002)

            summary = rec.summary()
            self.assertIn("feat.compute[fg]", summary)
            self.assertEqual(summary["feat.compute[fg]"]["count"], 5)
            self.assertEqual(summary["feat.compute[fg]"]["p50_ms"], 30.0)
            self.assertGreaterEqual(summary["feat.compute[fg]"]["p95_ms"], 40.0)

            lines = log_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 6)
            parsed = json.loads(lines[0])
            self.assertEqual(parsed["feature"], "feat")
            self.assertEqual(parsed["stage"], "compute")


class EquivalenceOracleTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._orig_gov = default_governor()

    def tearDown(self) -> None:
        set_default_governor(self._orig_gov)

    async def _run_adventure_sequence(
        self, *, spec_enabled: bool
    ) -> tuple[list[bytes], dict[str, Any], int]:
        gov = SpeculativeGovernor(enabled=spec_enabled)
        set_default_governor(gov)
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "bot.db"
            store = Store(db_path)
            try:
                cog = adventure_mod.Adventure(store, random.Random(42), pepper=b"test")
                state0 = new_run("fixed-seed-0001")
                rec = store.create_adventure_save(
                    guild_id=101,
                    user_id=202,
                    passcode="reed-moss-bell",
                    state=state0,
                    pepper=b"test",
                )
                view = adventure_mod.AdventurePlayView(cog, rec)
                await cog._register_leased_view(view)
                cog._schedule_next_frames(view)

                # Verify zero DB version mutations during speculative pre-render
                await asyncio.sleep(0.05)
                version_before = store.db.execute(
                    "SELECT version, turn FROM adventure_saves WHERE slot_id = ?",
                    (rec.slot_id,),
                ).fetchone()
                assert version_before is not None
                self.assertEqual(int(version_before[0]), rec.version)
                self.assertEqual(int(version_before[1]), 0)
                await asyncio.sleep(0.08)

                frames: list[bytes] = []
                for step_i in range(3):
                    if not isinstance(view.state.phase, StoryBeat):
                        break
                    choices = available_choices(view.state)
                    choice = choices[step_i % len(choices)]
                    inter = MagicMock()
                    inter.user = MagicMock(id=202)
                    inter.channel = MagicMock(guild=MagicMock(id=101), id=999)
                    inter.response = MagicMock()
                    inter.response.is_done.return_value = False

                    captured: list[bytes] = []

                    async def _edit_msg(
                        _buf: list[bytes] = captured, **kwargs: Any
                    ) -> None:
                        for f in kwargs.get("attachments", ()):
                            f.fp.seek(0)
                            _buf.append(f.fp.read())

                    inter.response.edit_message = AsyncMock(side_effect=_edit_msg)
                    ok = await cog.handle_story_choice(
                        inter,
                        view,
                        choice.id,
                        expected_turn=view.state.turn,
                        expected_lease=view.lease_gen,
                    )
                    self.assertTrue(ok)
                    self.assertEqual(len(captured), 1)
                    frames.append(captured[0])
                    await asyncio.sleep(0.08)

                final_row = store.db.execute(
                    "SELECT version, turn, scene_title, state_json "
                    "FROM adventure_saves WHERE slot_id = ?",
                    (rec.slot_id,),
                ).fetchone()
                assert final_row is not None
                db_snapshot = {
                    "version": int(final_row[0]),
                    "turn": int(final_row[1]),
                    "scene_title": str(final_row[2]),
                    "state_json": str(final_row[3]),
                }
                hits = gov.trigger_stats("adventure.next_frame").hits
                await cog.cog_unload()
                await gov.shutdown()
                return frames, db_snapshot, hits
            finally:
                store.close()

    async def test_adventure_speculation_on_vs_off_bit_for_bit_identical(self) -> None:
        frames_off, db_off, hits_off = await self._run_adventure_sequence(
            spec_enabled=False
        )
        frames_on, db_on, hits_on = await self._run_adventure_sequence(
            spec_enabled=True
        )
        self.assertEqual(hits_off, 0)
        self.assertGreaterEqual(hits_on, 2)
        self.assertEqual(db_on, db_off)
        self.assertEqual(len(frames_on), len(frames_off))
        for f_on, f_off in zip(frames_on, frames_off, strict=True):
            self.assertEqual(f_on, f_off)

    async def test_search_card_speculation_on_vs_off_equivalence(self) -> None:
        async def _run(spec_enabled: bool) -> tuple[bytes, int, int]:
            gov = SpeculativeGovernor(enabled=spec_enabled)
            set_default_governor(gov)
            compile_calls = 0

            async def _fake_render(formulas: list[str], **_kwargs: Any) -> bytes:
                nonlocal compile_calls
                compile_calls += 1
                await asyncio.sleep(0.02)
                return ("PNG:" + "|".join(formulas)).encode("utf-8")

            with patch.object(search_mod, "render_typst_png", side_effect=_fake_render):
                card = search_mod.SearchCard(
                    pages=["Page 1", "Page 2"],
                    colour=0x123456,
                    page_math=[["\\int_0^1 x^2 dx"], ["\\sum_{n=1}^\\infty 1/n^2"]],
                )
                # Speculation must NOT alter visible image state before user clicks
                self.assertEqual(card.image, "")
                await asyncio.sleep(0.06)
                self.assertEqual(card.image, "")

                captured: list[bytes] = []
                inter = MagicMock()
                inter.user = MagicMock(id=7)
                inter.channel = MagicMock(guild=None, id=1)
                inter.response = MagicMock()
                inter.response.defer = AsyncMock()

                async def _edit_orig(**kwargs: Any) -> None:
                    for f in kwargs.get("attachments", ()):
                        f.fp.seek(0)
                        captured.append(f.fp.read())

                inter.edit_original_response = AsyncMock(side_effect=_edit_orig)
                await card.render_current_math(inter)
                await card.on_timeout()
                hits = gov.trigger_stats("search.page_math").hits
                await gov.shutdown()
                return captured[0], compile_calls, hits

        png_off, calls_off, hits_off = await _run(spec_enabled=False)
        png_on, calls_on, hits_on = await _run(spec_enabled=True)
        self.assertEqual(png_on, png_off)
        self.assertEqual(hits_off, 0)
        self.assertEqual(hits_on, 1)
        self.assertEqual(calls_off, 1)
        # Page 0 compiled speculatively once (and possibly page 1 started after click),
        # never compiling page 0 twice!
        self.assertGreaterEqual(calls_on, 1)

    async def test_music_epoch_fence_squashes_stale_prefetch_on_skip_or_clear(
        self,
    ) -> None:
        gov = SpeculativeGovernor(enabled=True)
        set_default_governor(gov)
        tts = MagicMock()
        tts.arbiter = None
        hub = MagicMock()
        cog = music_mod.Music(tts, hub)
        guild = MagicMock(id=555)
        state = cog._state(guild.id)

        old_track = music_mod.Track(
            title="Track Old",
            webpage_url="https://example.com/old",
            stream_url="",
            duration=120,
            requester="alice",
            fetched_at=0.0,
        )
        state.queue.append(old_track)

        gate_ev = asyncio.Event()
        entered = asyncio.Event()

        async def _slow_refresh(track: music_mod.Track) -> music_mod.Track:
            entered.set()
            await gate_ev.wait()
            return music_mod.Track(
                title=track.title,
                webpage_url=track.webpage_url,
                stream_url="https://cdn.example.com/refreshed-old",
                duration=track.duration,
                requester=track.requester,
                fetched_at=time.monotonic(),
            )

        with patch.object(music_mod, "refresh_track", side_effect=_slow_refresh):
            cog._schedule_prefetch(state, current_duration=10)
            await asyncio.wait_for(entered.wait(), timeout=1.0)
            # User clears the queue while refresh_track is in flight!
            cog.clear_queue_only(guild)
            gate_ev.set()
            await asyncio.sleep(0.03)

        # Stale refresh MUST NOT clobber state.prefetched
        self.assertIsNone(state.prefetched)
        await gov.shutdown()


if __name__ == "__main__":
    unittest.main()
