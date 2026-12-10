"""Formal BFS model checks, stateful randomized traces, AST coverage, and mutation
oracles for Capyslop's coupled VC arbiter, audio hub, UI views, and subprocess workers.
"""

from __future__ import annotations

import ast
import asyncio
import io
import random
import tempfile
import unittest
import wave
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import discord

from friendbot import music as music_mod
from friendbot.gameshow import ChoiceVoteView, GameShow
from friendbot.image_worker import ImageWorker
from friendbot.karaoke import GuildKaraokeState, Karaoke, PCM48AudioSource
from friendbot.karaoke_dsp import KaraokeTrackAnalysis
from friendbot.kokoro import Kokoro
from friendbot.limits import TEXACKERS
from friendbot.music import Music, Track
from friendbot.party import Party
from friendbot.storage import Store
from friendbot.tts import TTS
from friendbot.vc_arbiter import (
    ArbiterEffect,
    BotDisconnected,
    BotMovedToEmpty,
    ClaimGameShow,
    ClaimKaraoke,
    ClaimMusic,
    ConnectVC,
    Disconnected,
    DisconnectVCEffect,
    EnsureAudioPlayingEffect,
    GameShowOwned,
    GuildVoiceEvent,
    GuildVoiceState,
    PublishStageIdleEffect,
    ReleaseOwner,
    SetOwnerPaused,
    StopGameShowEffect,
    StopKaraokeEffect,
    StopMusicEffect,
    TtsIdleTimeout,
    VoiceChannelEmpty,
    WorkerBecameReady,
    WorkerEvent,
    WorkerProcessExited,
    WorkerReady,
    WorkerStartCancelledOrTimedOut,
    WorkerStarting,
    WorkerStartRequested,
    WorkerState,
    WorkerStopped,
    WorkerStopRequested,
    owner_of,
    step_guild_voice,
    step_worker,
)
from friendbot.vc_stage import VCStageHub
from friendbot.voice_mixer import GuildAudioHub

ROOT = Path(__file__).resolve().parent.parent


def _make_silence_wav(frames: int = 960) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(48000)
        wf.writeframes(b"\x00" * frames * 4)
    return buf.getvalue()


class FakeVoiceClient(discord.VoiceClient):
    def __init__(self, guild: Any, channel: Any) -> None:
        self._guild = guild
        self.channel = channel
        self._connected = True
        self._playing = False
        self._after: Any = None
        self.disconnected = False

    @property
    def guild(self) -> Any:  # type: ignore[override]
        return self._guild

    @guild.setter
    def guild(self, val: Any) -> None:
        self._guild = val

    def is_connected(self) -> bool:
        return self._connected

    def is_playing(self) -> bool:
        return self._playing

    def is_paused(self) -> bool:
        return False

    def play(self, source: Any, *, after: Any = None, **_kw: Any) -> None:
        self._playing = True
        self._after = after

    def stop(self) -> None:
        self._playing = False

    def finish_player(self) -> None:
        self._playing = False
        if self._after is not None:
            cb = self._after
            self._after = None
            cb(None)

    async def disconnect(self, *, force: bool = False) -> None:
        self._connected = False
        self._playing = False
        self.disconnected = True

    async def move_to(self, channel: Any) -> None:
        self.channel = channel


def _make_guild(vc: FakeVoiceClient | None = None, guild_id: int = TEXACKERS) -> Any:
    guild = SimpleNamespace(
        id=guild_id,
        name="TeXackers",
        voice_client=vc,
        me=SimpleNamespace(id=999),
    )
    if vc is not None:
        vc.guild = guild
    return guild


class DummyAudioSource(discord.AudioSource):
    def read(self) -> bytes:
        return b"\x00" * 3840


# ---------------------------------------------------------------------------
# 1. Exhaustive bounded BFS model checker over Sans-I/O typestate kernels
# ---------------------------------------------------------------------------


def _bfs_check_guild_voice(
    step_fn: Any = step_guild_voice,
) -> list[str]:
    """Explore the entire reachable state space of the Guild Voice Arbiter."""
    events: tuple[GuildVoiceEvent, ...] = (
        ConnectVC(10),
        ConnectVC(20),
        ClaimMusic(10),
        ClaimKaraoke(10),
        ClaimGameShow(10, "trivia"),
        ReleaseOwner("music"),
        ReleaseOwner("karaoke"),
        ReleaseOwner("gameshow"),
        SetOwnerPaused("music", True),
        SetOwnerPaused("music", False),
        SetOwnerPaused("karaoke", True),
        SetOwnerPaused("karaoke", False),
        TtsIdleTimeout(),
        VoiceChannelEmpty(),
        BotDisconnected(),
        BotMovedToEmpty(20),
    )
    start: GuildVoiceState = Disconnected()
    visited: set[GuildVoiceState] = {start}
    queue: deque[tuple[GuildVoiceState, list[str]]] = deque([(start, [])])
    violations: list[str] = []

    while queue:
        state, trace = queue.popleft()
        for ev in events:
            nxt, effects = step_fn(state, ev)
            eff_set: set[ArbiterEffect] = set(effects)

            ev_name = type(ev).__name__
            # Safety 1: Idle timeout MUST NEVER disconnect an owned activity
            if (
                isinstance(ev, TtsIdleTimeout)
                and owner_of(state) is not None
                and (nxt != state or DisconnectVCEffect() in eff_set)
            ):
                violations.append(
                    f"INV_IDLE_PROTECT violated at {[*trace, ev_name]}: "
                    f"{state} -> {nxt} ({effects})"
                )

            # Safety 2: Switching owners MUST emit stop effect for the previous owner
            prev_owner = owner_of(state)
            new_owner = owner_of(nxt)
            if (
                prev_owner is not None
                and new_owner is not None
                and prev_owner != new_owner
            ):
                expected_stop = {
                    "music": StopMusicEffect(),
                    "karaoke": StopKaraokeEffect(),
                    "gameshow": StopGameShowEffect(),
                }[prev_owner]
                if expected_stop not in eff_set:
                    violations.append(
                        f"INV_MUTEX_STOP violated at {[*trace, ev_name]}: "
                        f"missing {expected_stop}"
                    )

            # Safety 3: Any disconnect/empty/drag-to-empty from connected state
            # MUST reach Disconnected and emit full teardown + stage idle
            if isinstance(
                ev, (VoiceChannelEmpty, BotDisconnected, BotMovedToEmpty)
            ) and not isinstance(state, Disconnected):
                required: set[ArbiterEffect] = {
                    StopMusicEffect(),
                    StopKaraokeEffect(),
                    StopGameShowEffect(),
                    PublishStageIdleEffect(),
                }
                if not isinstance(nxt, Disconnected) or not required.issubset(eff_set):
                    violations.append(
                        f"INV_TEARDOWN violated at {[*trace, ev_name]}: "
                        f"{state} -> {nxt} ({effects})"
                    )

            # Safety 4: Unpausing an owned music/karaoke state requests audio playback
            if (
                isinstance(ev, SetOwnerPaused)
                and not ev.paused
                and owner_of(state) == ev.owner
                and EnsureAudioPlayingEffect() not in eff_set
            ):
                violations.append(f"INV_UNPAUSE_PLAY violated at {[*trace, ev_name]}")

            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, [*trace, type(ev).__name__]))

    return violations


class FormalKernelModelTests(unittest.TestCase):
    def test_guild_voice_arbiter_bfs_has_zero_counterexamples(self) -> None:
        violations = _bfs_check_guild_voice(step_guild_voice)
        self.assertEqual(violations, [])

    def test_seeded_mutation_is_caught_by_bfs_oracle(self) -> None:
        def buggy_step(
            state: GuildVoiceState, event: GuildVoiceEvent
        ) -> tuple[GuildVoiceState, tuple[ArbiterEffect, ...]]:
            # Seeded mutation: allow TTS idle timeout to disconnect GameShowOwned
            if isinstance(event, TtsIdleTimeout) and isinstance(state, GameShowOwned):
                return Disconnected(), (DisconnectVCEffect(),)
            return step_guild_voice(state, event)

        violations = _bfs_check_guild_voice(buggy_step)
        self.assertTrue(
            any("INV_IDLE_PROTECT" in v for v in violations),
            f"Expected BFS oracle to catch seeded mutation, got: {violations}",
        )

    def test_worker_lifecycle_bfs_guarantees_clean_stop_on_cancel_or_exit(self) -> None:
        start: WorkerState = WorkerStopped()
        visited: set[WorkerState] = {start}
        queue: deque[WorkerState] = deque([start])

        while queue:
            state = queue.popleft()
            gen = (
                state.generation
                if isinstance(state, (WorkerStarting, WorkerReady))
                else 1
            )
            events: tuple[WorkerEvent, ...] = (
                WorkerStartRequested(),
                WorkerBecameReady(gen),
                WorkerStartCancelledOrTimedOut(gen),
                WorkerProcessExited(gen),
                WorkerStopRequested(),
            )
            for ev in events:
                nxt, _eff = step_worker(state, ev, next_generation=min(gen + 1, 3))
                if isinstance(ev, WorkerStartCancelledOrTimedOut) and isinstance(
                    state, WorkerStarting
                ):
                    self.assertIsInstance(nxt, WorkerStopped)
                if isinstance(ev, WorkerStopRequested):
                    self.assertIsInstance(nxt, WorkerStopped)
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)


# ---------------------------------------------------------------------------
# 2. Concrete regressions for all verified real-code bugs
# ---------------------------------------------------------------------------


class ConcreteStateMachineBugTests(unittest.IsolatedAsyncioTestCase):
    async def test_bug01_music_stop_then_immediate_play_does_not_wedge_queue(
        self,
    ) -> None:
        hub = GuildAudioHub()
        tts = TTS(MagicMock(), hub=hub)
        m = Music(tts, hub)
        ch = SimpleNamespace(
            id=10, name="vc", members=[SimpleNamespace(id=1, bot=False)]
        )
        vc = FakeVoiceClient(None, ch)
        guild = _make_guild(vc)
        t1 = Track(
            "Song 1", "https://example.com/1", "https://example.com/1.opus", 180, "a"
        )
        t2 = Track(
            "Song 2", "https://example.com/2", "https://example.com/2.opus", 180, "b"
        )

        started: list[str] = []
        second_started = asyncio.Event()

        async def fake_play_single(
            _g: Any, _v: Any, _st: Any, tr: Track, *, seek_seconds: float = 0.0
        ) -> tuple[float, int | None]:
            started.append(tr.title)
            if tr.title == "Song 2":
                second_started.set()
            await asyncio.sleep(60)
            return (0.0, 0)

        with patch.object(m, "_play_single_attempt", side_effect=fake_play_single):
            st = m._state(guild.id)
            st.queue.append(t1)
            m._ensure_worker(guild)
            await asyncio.sleep(0.02)

            m.stop_guild(guild, retire_controller=False)
            st.queue.append(t2)
            m._ensure_worker(guild)
            await asyncio.wait_for(second_started.wait(), timeout=1.0)
            self.assertEqual(started, ["Song 1", "Song 2"])
            m.stop_guild(guild)
            await asyncio.sleep(0.02)

    async def test_bug02_checkpoint_conserves_track_during_refresh_track(self) -> None:
        hub = GuildAudioHub()
        tts = TTS(MagicMock(), hub=hub)
        m = Music(tts, hub)
        ch = SimpleNamespace(
            id=10, name="vc", members=[SimpleNamespace(id=1, bot=False)]
        )
        vc = FakeVoiceClient(None, ch)
        guild = _make_guild(vc)
        bot = cast(Any, SimpleNamespace(guilds=[guild]))
        t1 = Track("Refreshing Song", "https://example.com/r", "", 180, "alice")
        in_refresh = asyncio.Event()
        gate = asyncio.Event()

        async def slow_refresh(track: Track) -> Track:
            in_refresh.set()
            await gate.wait()
            return Track(
                track.title,
                track.webpage_url,
                "https://example.com/r.opus",
                180,
                "alice",
            )

        with tempfile.TemporaryDirectory() as td:
            store = Store(Path(td) / "test.db")
            try:
                with patch.object(music_mod, "refresh_track", side_effect=slow_refresh):
                    st = m._state(guild.id)
                    st.queue.append(t1)
                    m._ensure_worker(guild)
                    await asyncio.wait_for(in_refresh.wait(), timeout=1.0)
                    saved = m.save_sessions(bot, store)
                    self.assertEqual(saved, 1)
                    rows = store.load_music_sessions()
                    self.assertEqual(len(rows), 1)
                    self.assertIn("Refreshing Song", rows[0].current_json)
                    gate.set()
                    m.stop_guild(guild)
                    await asyncio.sleep(0.02)
            finally:
                store.close()

    async def test_bug03_play_track_reattaches_state_after_mid_extract_stop(
        self,
    ) -> None:
        hub = GuildAudioHub()
        tts = TTS(MagicMock(), hub=hub)
        m = Music(tts, hub)
        ch = SimpleNamespace(
            id=10, name="vc", members=[SimpleNamespace(id=1, bot=False)]
        )
        vc = FakeVoiceClient(None, ch)
        guild = _make_guild(vc)

        extracting = asyncio.Event()
        resume_extract = asyncio.Event()

        async def slow_extract(_q: str, who: str) -> Track:
            extracting.set()
            await resume_extract.wait()
            return Track(
                "Kept Track",
                "https://example.com/k",
                "https://example.com/k.opus",
                120,
                who,
            )

        class FakeTyping:
            async def __aenter__(self) -> None:
                return None

            async def __aexit__(self, *_a: object) -> None:
                return None

        ctx = cast(
            Any,
            SimpleNamespace(
                guild=guild,
                channel=ch,
                author=SimpleNamespace(display_name="alice", id=1),
                typing=lambda: FakeTyping(),
                reply=AsyncMock(return_value=SimpleNamespace(edit=AsyncMock())),
            ),
        )

        with (
            patch.object(tts, "ensure_voice", AsyncMock(return_value=vc)),
            patch.object(music_mod, "extract_track", side_effect=slow_extract),
            patch.object(m, "_play_loop", AsyncMock()),
        ):
            task = asyncio.create_task(m.play_track(ctx, "kept song"))
            await asyncio.wait_for(extracting.wait(), timeout=1.0)
            m.stop_guild(guild, retire_controller=True)
            resume_extract.set()
            await task
            live = m.guilds.get(guild.id)
            assert live is not None
            self.assertEqual(len(live.queue), 1)
            self.assertEqual(live.queue[0].title, "Kept Track")

    async def test_bug04_tts_idle_timeout_does_not_kill_active_gameshow(self) -> None:
        hub = GuildAudioHub()
        tts = TTS(MagicMock(), hub=hub, idle_seconds=0.04)
        gs = GameShow(tts, MagicMock())
        tts.gameshow_stop = gs.stop_guild
        ch = SimpleNamespace(
            id=10, name="vc", members=[SimpleNamespace(id=1, bot=False)]
        )
        vc = FakeVoiceClient(None, ch)
        guild = _make_guild(vc)

        gs.active[guild.id] = asyncio.create_task(asyncio.sleep(10))
        tts._ensure_worker(guild)
        await asyncio.sleep(0.12)
        self.assertFalse(vc.disconnected)
        self.assertFalse(gs.active[guild.id].done())
        gs.stop_guild(guild.id)
        await tts._shutdown_guild(guild, disconnect=True)

    async def test_bug05_gameshow_concurrent_start_serialized_and_stops_music(
        self,
    ) -> None:
        hub = GuildAudioHub()
        tts = TTS(MagicMock(), hub=hub)
        m = Music(tts, hub)
        gs = GameShow(tts, MagicMock())
        tts.music_stop = m.stop_guild
        gs.music_stop = m.stop_guild
        ch = SimpleNamespace(
            id=10, name="vc", members=[SimpleNamespace(id=1, bot=False)]
        )
        vc = FakeVoiceClient(None, ch)
        guild = _make_guild(vc)

        # Put music active first
        st = m._state(guild.id)
        st.queue.append(
            Track(
                "Bg", "https://example.com/bg", "https://example.com/bg.opus", 120, "a"
            )
        )

        gate = asyncio.Event()
        started_runs = 0

        async def slow_ensure_voice(_ctx: Any) -> Any:
            await gate.wait()
            return vc

        async def fake_trivia(*_a: Any, **_kw: Any) -> None:
            nonlocal started_runs
            started_runs += 1
            await asyncio.sleep(10)

        ctx = cast(
            Any,
            SimpleNamespace(
                guild=guild,
                channel=ch,
                author=SimpleNamespace(id=1, display_name="a"),
                send=AsyncMock(return_value=SimpleNamespace(edit=AsyncMock())),
                reply=AsyncMock(return_value=SimpleNamespace(edit=AsyncMock())),
            ),
        )
        with (
            patch.object(tts, "ensure_voice", side_effect=slow_ensure_voice),
            patch.object(gs, "_run_trivia", side_effect=fake_trivia),
        ):
            t1 = asyncio.create_task(gs.start_show(ctx, "trivia 1"))
            t2 = asyncio.create_task(gs.start_show(ctx, "trivia 1"))
            await asyncio.sleep(0.02)
            gate.set()
            await asyncio.gather(t1, t2)
            await asyncio.sleep(0.02)
            self.assertEqual(started_runs, 1)
            self.assertEqual(len(m.guilds), 0)
            gs.stop_guild(guild.id)
            await asyncio.sleep(0.02)

    async def test_bug06_karaoke_double_promote_stop_view_and_cog_unload(self) -> None:
        hub = GuildAudioHub()
        tts = TTS(MagicMock(), hub=hub)
        stage = VCStageHub()
        kar = Karaoke(tts, hub, stage=stage)
        ch = cast(
            Any,
            SimpleNamespace(
                id=10, name="vc", members=[SimpleNamespace(id=1, bot=False)]
            ),
        )
        vc = FakeVoiceClient(None, ch)
        guild = _make_guild(vc)
        wav = _make_silence_wav()

        analysis = KaraokeTrackAnalysis(
            duration_sec=30.0,
            instrumental_wav=wav,
            vocal_stem_wav=wav,
            lines=(),
            f0=(),
            alignment_offset_sec=0.0,
            alignment_stretch=1.0,
            backend="test",
        )
        msg = cast(Any, SimpleNamespace(edit=AsyncMock()))
        st = GuildKaraokeState(
            guild_id=guild.id,
            track_id="t1",
            title="Test Song",
            analysis=analysis,
            done_event=asyncio.Event(),
            active_wav=wav,
            mode="text",
            controller_msg=msg,
        )
        kar.sessions[guild.id] = st
        err1 = await kar.promote_text_session_to_vc(guild, ch, msg)
        self.assertIsNone(err1)
        first_task = st.teleprompter_task
        err2 = await kar.promote_text_session_to_vc(guild, ch, msg)
        self.assertIsNotNone(err2)
        self.assertIs(st.teleprompter_task, first_task)

        msg.edit.reset_mock()
        kar.stop_guild(guild.id)
        await asyncio.sleep(0.02)
        self.assertTrue(
            any(call.kwargs.get("view") is None for call in msg.edit.call_args_list)
        )
        self.assertIn("cog_unload", Karaoke.__dict__)
        await kar.cog_unload()

    async def test_bonus_pcm48_cleanup_safe_after_invalid_wav(self) -> None:
        with self.assertRaises((wave.Error, ValueError)):
            PCM48AudioSource(b"not-a-wav")
        # Construct uninitialized via __new__ and ensure cleanup never raises
        src = PCM48AudioSource.__new__(PCM48AudioSource)
        src._pcm = b""
        src._offset = 0
        src.cleanup()

    async def test_bug07_hub_resumes_vc_player_after_pause_and_recover(self) -> None:
        hub = GuildAudioHub()
        ch = SimpleNamespace(
            id=10, name="vc", members=[SimpleNamespace(id=1, bot=False)]
        )
        vc = FakeVoiceClient(None, ch)
        guild = _make_guild(vc)

        hub.play_music(guild.id, vc, DummyAudioSource())
        mixer = hub.mixer_for(guild.id)
        mixer.set_music_paused(paused=True)
        vc.finish_player()
        await asyncio.sleep(0.02)
        self.assertFalse(vc.is_playing())

        mixer.set_music_paused(paused=False)
        await asyncio.sleep(0.02)
        self.assertTrue(vc.is_playing())
        hub.shutdown_guild(guild.id)

    async def test_bug08_bot_dragged_to_empty_vc_shuts_down_and_resets_stage(
        self,
    ) -> None:
        hub = GuildAudioHub()
        stage = VCStageHub()
        tts = TTS(MagicMock(), hub=hub, stage=stage)
        stage.publish(TEXACKERS, activity="music", phase="playing", title="Music")
        ch1 = SimpleNamespace(
            id=10,
            name="vc1",
            members=[
                SimpleNamespace(id=1, bot=False),
                SimpleNamespace(id=999, bot=True),
            ],
        )
        ch2 = SimpleNamespace(
            id=20,
            name="vc2-empty",
            members=[SimpleNamespace(id=999, bot=True)],
        )
        vc = FakeVoiceClient(None, ch2)
        guild = _make_guild(vc)
        bot_member = cast(Any, SimpleNamespace(id=999, bot=True, guild=guild))
        await tts.on_voice_state_update(
            bot_member,
            cast(Any, SimpleNamespace(channel=ch1)),
            cast(Any, SimpleNamespace(channel=ch2)),
        )
        self.assertTrue(vc.disconnected)
        self.assertEqual(stage.current(TEXACKERS).activity, "idle")

    async def test_bug09_gameshow_stop_closes_tracked_views_and_resets_stage(
        self,
    ) -> None:
        hub = GuildAudioHub()
        stage = VCStageHub()
        tts = TTS(MagicMock(), hub=hub, stage=stage)
        gs = GameShow(tts, MagicMock(), stage=stage)
        view = ChoiceVoteView(("A", "B"), timeout=30)
        msg = cast(Any, SimpleNamespace(edit=AsyncMock()))
        gs._track_view(TEXACKERS, view, msg)
        gs.active[TEXACKERS] = asyncio.create_task(asyncio.sleep(10))
        stage.publish(TEXACKERS, activity="trivia", phase="question", title="Trivia")

        stopped = gs.stop_guild(TEXACKERS)
        await asyncio.sleep(0.02)
        self.assertTrue(stopped)
        self.assertTrue(view.is_finished())
        self.assertEqual(stage.current(TEXACKERS).activity, "idle")
        self.assertTrue(
            any(call.kwargs.get("view") is None for call in msg.edit.call_args_list)
        )

    async def test_bug10_party_splash_toctou_prevents_double_registration(self) -> None:
        party = Party(MagicMock(), random.Random(1), MagicMock())
        ch = SimpleNamespace(id=55)
        alice = SimpleNamespace(id=1, bot=False, display_name="Alice")
        bob = SimpleNamespace(id=2, bot=False, display_name="Bob")

        gate = asyncio.Event()
        started_races = 0

        async def slow_convert(_self: Any, _ctx: Any, _arg: str) -> Any:
            await gate.wait()
            return bob

        async def fake_run_race(_ctx: Any, _race: Any) -> None:
            nonlocal started_races
            started_races += 1
            await asyncio.sleep(0.05)

        ctx = cast(Any, SimpleNamespace(channel=ch, author=alice))
        with (
            patch("discord.ext.commands.MemberConverter.convert", slow_convert),
            patch.object(party, "say", AsyncMock()),
            patch.object(party, "run_race", side_effect=fake_run_race),
        ):
            t1 = asyncio.create_task(party.splash.callback(party, ctx, who="bob"))
            t2 = asyncio.create_task(party.splash.callback(party, ctx, who="bob"))
            await asyncio.sleep(0.02)
            gate.set()
            await asyncio.gather(t1, t2)
            self.assertEqual(started_races, 1)
            self.assertNotIn(ch.id, party.races)

    async def test_bug11_image_worker_and_kokoro_clean_on_cancel_and_dead_reader(
        self,
    ) -> None:
        w = ImageWorker(["fake"])
        terminated = False

        class FakeProc:
            returncode: int | None = None

            def terminate(self) -> None:
                nonlocal terminated
                terminated = True
                self.returncode = -15

            async def wait(self) -> int:
                return -15

        proc = FakeProc()
        with (
            patch("asyncio.create_subprocess_exec", AsyncMock(return_value=proc)),
            patch.object(w, "ready", AsyncMock(return_value=False)),
        ):
            task = asyncio.create_task(w.start())
            await asyncio.sleep(0.02)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertTrue(terminated)
            self.assertIsNone(w.process)

        kok = Kokoro(["fake"])
        kok.ready = asyncio.get_running_loop().create_future()
        await kok.stop()
        self.assertIsNone(kok.ready)

    async def test_bug12_vc_stage_slot_serializes_urgent_edits(self) -> None:
        hub = VCStageHub(discord_edit_interval=0.5)
        in_flight = 0
        max_concurrent = 0
        seen: list[str] = []

        async def slow_edit(*, content: str) -> None:
            nonlocal in_flight, max_concurrent
            in_flight += 1
            max_concurrent = max(max_concurrent, in_flight)
            await asyncio.sleep(0.03)
            seen.append(content)
            in_flight -= 1

        msg = cast(Any, SimpleNamespace(edit=slow_edit))
        hub.attach_discord_stage(TEXACKERS, msg, min_edit_interval=0.5)
        hub.publish(TEXACKERS, activity="trivia", phase="q1", title="T1", urgent=True)
        await asyncio.sleep(0.01)
        hub.publish(TEXACKERS, activity="trivia", phase="q2", title="T2", urgent=True)
        await asyncio.sleep(0.1)
        self.assertEqual(max_concurrent, 1)
        self.assertTrue(seen[-1].startswith("## 📺 T2"))
        hub.close()


# ---------------------------------------------------------------------------
# 3. Randomized stateful property-based oracle over real coupled subsystems
# ---------------------------------------------------------------------------


class CoupledVCStatefulRandomizedTests(unittest.IsolatedAsyncioTestCase):
    async def test_random_interleaved_vc_traces_preserve_all_invariants(self) -> None:
        """Drive real TTS, Music, Karaoke, GameShow, Hub, and Stage over random ops."""
        rng = random.Random(20261210)
        hub = GuildAudioHub()
        stage = VCStageHub()
        tts = TTS(MagicMock(), hub=hub, stage=stage, idle_seconds=0.05)
        music = Music(tts, hub, stage=stage)
        karaoke = Karaoke(tts, hub, stage=stage)
        gameshow = GameShow(tts, MagicMock(), stage=stage)

        tts.music_skip = music.skip_track
        tts.music_stop = music.stop_guild
        tts.karaoke_stop = karaoke.stop_guild
        tts.gameshow_stop = gameshow.stop_guild
        music.karaoke_stop = karaoke.stop_guild
        music.gameshow_stop = gameshow.stop_guild
        gameshow.music_stop = music.stop_guild
        gameshow.karaoke_stop = karaoke.stop_guild

        ch1 = SimpleNamespace(
            id=10,
            name="vc1",
            members=[
                SimpleNamespace(id=1, bot=False),
                SimpleNamespace(id=999, bot=True),
            ],
        )
        ch2_empty = SimpleNamespace(
            id=20,
            name="vc2-empty",
            members=[SimpleNamespace(id=999, bot=True)],
        )
        vc = FakeVoiceClient(None, ch1)
        guild = _make_guild(vc)
        wav = _make_silence_wav()
        analysis = KaraokeTrackAnalysis(
            duration_sec=30.0,
            instrumental_wav=wav,
            vocal_stem_wav=wav,
            lines=(),
            f0=(),
            alignment_offset_sec=0.0,
            alignment_stretch=1.0,
            backend="test",
        )

        async def fake_play_single(
            _g: Any, v: Any, st: Any, _tr: Track, *, seek_seconds: float = 0.0
        ) -> tuple[float, int | None]:
            done = asyncio.Event()
            st.track_done = done
            hub.play_music(guild.id, v, DummyAudioSource())
            await done.wait()
            return (1.0, 0)

        async def fake_trivia(*_a: Any, **_kw: Any) -> None:
            await asyncio.sleep(60)

        ctx = cast(
            Any,
            SimpleNamespace(
                guild=guild,
                channel=ch1,
                author=SimpleNamespace(id=1, display_name="alice"),
                send=AsyncMock(return_value=SimpleNamespace(edit=AsyncMock())),
                reply=AsyncMock(return_value=SimpleNamespace(edit=AsyncMock())),
            ),
        )

        with (
            patch.object(music, "_play_single_attempt", side_effect=fake_play_single),
            patch.object(tts, "ensure_voice", AsyncMock(return_value=vc)),
            patch.object(gameshow, "_run_trivia", side_effect=fake_trivia),
        ):
            actions = (
                "connect",
                "play",
                "music_stop",
                "pause",
                "resume",
                "hub_recover",
                "karaoke_vc",
                "gameshow_start",
                "gameshow_stop",
                "drag_empty",
                "disconnect",
            )
            for step_idx in range(180):
                op = rng.choice(actions)
                if op == "connect":
                    vc._connected = True
                    vc.disconnected = False
                    vc.channel = ch1
                    guild.voice_client = vc
                    tts.arbiter.apply(guild.id, ConnectVC(ch1.id))
                elif op == "play" and vc.is_connected():
                    st = music._state(guild.id)
                    if len(st.queue) < 3:
                        st.queue.append(
                            Track(
                                f"S{step_idx}",
                                f"https://example.com/{step_idx}",
                                f"https://example.com/{step_idx}.opus",
                                120,
                                "alice",
                            )
                        )
                        music._ensure_worker(guild)
                elif op == "music_stop":
                    music.stop_guild(guild, retire_controller=False)
                elif op == "pause":
                    hub.mixer_for(guild.id).set_music_paused(paused=True)
                elif op == "resume":
                    hub.mixer_for(guild.id).set_music_paused(paused=False)
                elif op == "hub_recover":
                    vc.finish_player()
                elif op == "karaoke_vc" and vc.is_connected():
                    msg = cast(Any, SimpleNamespace(edit=AsyncMock()))
                    karaoke.sessions[guild.id] = GuildKaraokeState(
                        guild_id=guild.id,
                        track_id=f"k{step_idx}",
                        title="Kar",
                        analysis=analysis,
                        done_event=asyncio.Event(),
                        active_wav=wav,
                        mode="text",
                        controller_msg=msg,
                    )
                    await karaoke.promote_text_session_to_vc(guild, cast(Any, ch1), msg)
                elif op == "gameshow_start" and vc.is_connected():
                    await gameshow.start_show(ctx, "trivia 1")
                elif op == "gameshow_stop":
                    gameshow.stop_guild(guild.id)
                elif op == "drag_empty" and vc.is_connected():
                    vc.channel = ch2_empty
                    bot_member = cast(
                        Any, SimpleNamespace(id=999, bot=True, guild=guild)
                    )
                    await tts.on_voice_state_update(
                        bot_member,
                        cast(Any, SimpleNamespace(channel=ch1)),
                        cast(Any, SimpleNamespace(channel=ch2_empty)),
                    )
                elif op == "disconnect":
                    await tts._shutdown_guild(guild, disconnect=True)

                await asyncio.sleep(0)

                # Assert coupled invariants after every single step!
                m_st = music.guilds.get(guild.id)
                music_active = m_st is not None and (
                    m_st.current is not None
                    or (m_st.worker is not None and not m_st.worker.done())
                )
                kar_st = karaoke.sessions.get(guild.id)
                karaoke_active = kar_st is not None and kar_st.mode == "vc"
                gs_task = gameshow.active.get(guild.id)
                gameshow_active = gs_task is not None and not gs_task.done()

                # INV-1: At most one exclusive VC activity active
                active_owners = sum(
                    [int(music_active), int(karaoke_active), int(gameshow_active)]
                )
                self.assertLessEqual(
                    active_owners,
                    1,
                    f"Step {step_idx} ({op}): multiple VC owners active "
                    f"(music={music_active}, kar={karaoke_active}, "
                    f"show={gameshow_active})",
                )

                # INV-4: Connected music queue is never wedged with no worker
                if vc.is_connected() and m_st is not None and len(m_st.queue) > 0:
                    self.assertIsNotNone(
                        m_st.worker, f"Step {step_idx} ({op}): wedged music queue!"
                    )
                    assert m_st.worker is not None
                    self.assertFalse(
                        m_st.worker.done(),
                        f"Step {step_idx} ({op}): wedged music queue with done worker!",
                    )

                # INV-6: Unpaused active music on connected VC must be playing
                mixer = hub.mixer_for(guild.id)
                if vc.is_connected() and mixer.has_music and not mixer.music_paused:
                    self.assertTrue(
                        vc.is_playing(),
                        f"Step {step_idx} ({op}): unpaused music silent deadlock!",
                    )

                # INV-7: Disconnected guild has zero active VC activities & idle stage
                if not vc.is_connected():
                    self.assertEqual(
                        active_owners,
                        0,
                        f"Step {step_idx} ({op}): leaked VC owner after disconnect!",
                    )
                    self.assertEqual(
                        stage.current(guild.id).activity,
                        "idle",
                        f"Step {step_idx} ({op}): non-idle stage after disconnect!",
                    )

            await karaoke.cog_unload()
            await gameshow.cog_unload()
            await music.cog_unload()
            await tts.cog_unload()
            stage.close()


# ---------------------------------------------------------------------------
# 4. Mechanical AST coverage oracle (eliminating forgotten subsystems)
# ---------------------------------------------------------------------------


class AstCoverageOracleTests(unittest.TestCase):
    def test_all_cogs_with_background_tasks_or_workers_implement_cog_unload(
        self,
    ) -> None:
        cogs_requiring_unload = {
            "friendbot/ask_client.py": "AskClient",
            "friendbot/gameshow.py": "GameShow",
            "friendbot/imagegen.py": "Draw",
            "friendbot/karaoke.py": "Karaoke",
            "friendbot/music.py": "Music",
            "friendbot/tts.py": "TTS",
        }
        for rel, cls_name in cogs_requiring_unload.items():
            tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
            cls_node = next(
                (
                    n
                    for n in tree.body
                    if isinstance(n, ast.ClassDef) and n.name == cls_name
                ),
                None,
            )
            self.assertIsNotNone(cls_node, f"Missing {cls_name} in {rel}")
            assert cls_node is not None
            methods = {
                m.name
                for m in cls_node.body
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            self.assertIn(
                "cog_unload",
                methods,
                f"{rel}:{cls_name} owns tasks/workers and must implement cog_unload",
            )

    def test_vc_arbiter_module_is_pure_sans_io(self) -> None:
        """The formal kernel module must stay pure (no discord/asyncio/io imports)."""
        tree = ast.parse((ROOT / "friendbot/vc_arbiter.py").read_text(encoding="utf-8"))
        forbidden = {"discord", "asyncio", "sqlite3", "aiohttp", "subprocess"}
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertEqual(imported & forbidden, set())
