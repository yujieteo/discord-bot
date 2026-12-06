from __future__ import annotations

import asyncio
import json
import random
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp

from friendbot import bot_players, gameshow, music, quip_engine
from friendbot.vc_stage import StageWebServer, VCStageHub, render_discord_stage
from friendbot.voice_mixer import GuildAudioHub


def _fake_interaction(user_id: int, name: str = "Player") -> SimpleNamespace:
    resp = SimpleNamespace(
        send_message=AsyncMock(),
        edit_message=AsyncMock(),
        send_modal=AsyncMock(),
    )
    return SimpleNamespace(
        user=SimpleNamespace(id=user_id, display_name=name),
        channel=SimpleNamespace(id=123),
        response=resp,
    )


class TestBotCalibrationAndBlindness(unittest.IsolatedAsyncioTestCase):
    def test_trivia_persona_calibration_500_questions(self) -> None:
        rng = random.Random(20261206)
        topics = [
            "Which ancient empire built Machu Picchu?",
            "What planet has the fastest rotation in our solar system?",
            "Who painted The Starry Night?",
            "Which sport uses a shuttlecock in the Olympic games?",
            "What is the chemical symbol for tungsten?",
            "Which river flows through Cairo?",
            "What unusual fruit grows on a cacao tree?",
            "Which video game character debuted in 1981?",
            "What musical instrument has 88 keys?",
            "Which mammal is capable of true sustained flight?",
        ]
        accuracies: dict[str, float] = {}
        for bot in bot_players.BOT_ROSTER:
            correct = 0
            n_trials = 500
            for i in range(n_trials):
                q = topics[i % len(topics)]
                ans_idx = i % 4
                pick = bot_players.choose_trivia_answer(
                    bot, q, ans_idx, rng=rng
                )
                self.assertIn(pick, (0, 1, 2, 3))
                if pick == ans_idx:
                    correct += 1
            emp = correct / n_trials
            accuracies[bot.name] = emp
            self.assertLessEqual(
                abs(emp - bot.trivia_accuracy),
                0.05,
                f"{bot.name} empirical={emp:.3f} vs target={bot.trivia_accuracy:.3f}",
            )
            self.assertLess(emp, 0.98)

        # Distinct calibrated tiers preserved
        self.assertGreater(accuracies["Pip"], accuracies["Karen"])
        self.assertGreater(accuracies["Karen"], accuracies["Pebble"])

    async def test_quiplash_bot_voting_blind_symmetric_and_anti_self_vote(
        self,
    ) -> None:
        grandpa = bot_players.BOTS_BY_ID[-1]
        pip = bot_players.BOTS_BY_ID[-2]
        human_id = 4242

        # 1. Competing bot author is strictly blocked from voting
        own_matchup = quip_engine.DuelMatchup(
            matchup_id=0,
            prompt="Worst pizza topping:",
            author_a=grandpa.bot_id,
            author_b=human_id,
            eligible_human_voters=frozenset(),
            ai_judge_fallback=False,
        )
        blocked = await bot_players.vote_duel_blind(
            grandpa, own_matchup, "Wet socks", "Cursed soup"
        )
        self.assertIsNone(blocked)

        # 2. Blind scorer NEVER sees author IDs, names, or bot/human labels,
        #    and swapping answers reverses the pick symmetrically!
        seen_inputs: list[tuple[str, list[str]]] = []

        async def funny_scorer(prompt: str, options: list[str]) -> int:
            seen_inputs.append((prompt, list(options)))
            return 0 if "FUNNY_WIN" in options[0] else 1

        matchup = quip_engine.DuelMatchup(
            matchup_id=1,
            prompt="Worst thing to find in your shoe:",
            author_a=human_id,
            author_b=pip.bot_id,
            eligible_human_voters=frozenset(),
            ai_judge_fallback=False,
        )
        rng = random.Random(99)
        pick_human = await bot_players.vote_duel_blind(
            grandpa,
            matchup,
            "FUNNY_WIN duck",
            "plain rock",
            rng=rng,
            blind_scorer=funny_scorer,
        )
        self.assertEqual(pick_human, human_id)

        pick_bot = await bot_players.vote_duel_blind(
            grandpa,
            matchup,
            "plain rock",
            "FUNNY_WIN duck",
            rng=rng,
            blind_scorer=funny_scorer,
        )
        self.assertEqual(pick_bot, pip.bot_id)

        for prompt_seen, opts_seen in seen_inputs:
            joined = prompt_seen + " " + " ".join(opts_seen)
            self.assertNotIn("Grandpa", joined)
            self.assertNotIn("Pip", joined)
            self.assertNotIn(str(human_id), joined)
            self.assertNotIn("bot", joined.casefold())

        # 3. Across 1,000 trials with a slot-0-biased scorer, random slot flipping
        #    eliminates positional/bot-vs-human bias (~50/50)
        async def slot0_biased(_prompt: str, _options: list[str]) -> int:
            return 0

        human_votes = 0
        trials = 1000
        for _ in range(trials):
            chosen = await bot_players.vote_duel_blind(
                grandpa,
                matchup,
                "Ans A",
                "Ans B",
                rng=rng,
                blind_scorer=slot0_biased,
            )
            if chosen == human_id:
                human_votes += 1
        frac = human_votes / trials
        self.assertGreaterEqual(frac, 0.45)
        self.assertLessEqual(frac, 0.55)

        # 4. Last Lash blind ballot NEVER self-votes
        ballot = await bot_players.vote_last_lash_blind(
            grandpa,
            "Final prompt:",
            {
                grandpa.bot_id: "Grandpa answer",
                pip.bot_id: "Pip answer",
                human_id: "Human answer",
                555: "Friend answer",
            },
            ask=None,
            rng=rng,
        )
        self.assertNotIn(grandpa.bot_id, ballot)
        self.assertEqual(len(ballot), 3)
        self.assertEqual(len(set(ballot)), 3)

    async def test_bot_speculative_handoff_under_100ms_and_fallback_on_slow(
        self,
    ) -> None:
        # Fast pre-completed bot tasks hand off in < 100ms
        async def fast_ans(val: str) -> str:
            await asyncio.sleep(0.005)
            return val

        tasks = [asyncio.create_task(fast_ans(f"joke-{i}")) for i in range(3)]
        await asyncio.sleep(0.02)  # simulates human typing window
        t0 = time.perf_counter()
        results = await bot_players.gather_with_deadline(
            tasks, timeout=1.0, fallback_fn=lambda i: f"fb-{i}"
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        self.assertEqual(results, ["joke-0", "joke-1", "joke-2"])
        self.assertLess(elapsed_ms, 100.0)

        # Hung bot task falls back cleanly at deadline without blocking
        async def hung() -> str:
            await asyncio.sleep(10.0)
            return "late"

        slow_tasks = [asyncio.create_task(hung())]
        t1 = time.perf_counter()
        fb_res = await bot_players.gather_with_deadline(
            slow_tasks, timeout=0.04, fallback_fn=lambda _i: "fallback-joke"
        )
        elapsed_fb = (time.perf_counter() - t1) * 1000
        self.assertEqual(fb_res, ["fallback-joke"])
        self.assertLess(elapsed_fb, 150.0)

    def test_parse_bot_count_and_default_autofill(self) -> None:
        self.assertEqual(gameshow.parse_bot_count("bots=2 space"), (2, "space"))
        self.assertEqual(gameshow.parse_bot_count("bot=99"), (5, ""))
        self.assertEqual(gameshow.parse_bot_count("bots=0"), (0, ""))
        self.assertEqual(gameshow.parse_bot_count("history"), (None, "history"))

        # Solo Quiplash auto-fills 2 bots -> 3 total contestants for 1v1 matchups
        solo_bots = bot_players.default_auto_fill_bots(1, rng=random.Random(1))
        self.assertEqual(len(solo_bots), 2)
        # Explicit bots=0 overrides auto-fill
        self.assertEqual(
            bot_players.default_auto_fill_bots(1, requested_bots=0), []
        )


class TestVCStageWebSocketAndSpoilerLock(unittest.IsolatedAsyncioTestCase):
    async def test_live_websocket_stage_broadcasts_all_vc_activities_under_50ms(
        self,
    ) -> None:
        hub = VCStageHub()
        server = StageWebServer(hub, host="127.0.0.1", port=0)
        await server.start()
        try:
            self.assertIsNotNone(server.base_url)
            guild_id = 777123
            base = server.base_url
            assert base is not None

            async with aiohttp.ClientSession() as session:
                # HTML stage page & JSON API respond 200
                async with session.get(f"{base}/stage/{guild_id}") as resp:
                    self.assertEqual(resp.status, 200)
                    html = await resp.text()
                    self.assertIn(str(guild_id), html)
                    self.assertIn("/ws/", html)

                async with session.get(f"{base}/api/stage/{guild_id}") as resp:
                    self.assertEqual(resp.status, 200)
                    data = await resp.json()
                    self.assertEqual(data["activity"], "idle")
                    self.assertEqual(data["seq"], 0)

                # Connect live WebSocket and test all 4 VC activities
                async with session.ws_connect(f"{base}/ws/{guild_id}") as ws:
                    initial = json.loads(await ws.receive_str(timeout=1.0))
                    self.assertEqual(initial["seq"], 0)

                    events = [
                        (
                            "music",
                            "playing",
                            "Music Player",
                            {"track": "Capy Lo-Fi", "elapsed": 12.5, "duration": 180},
                        ),
                        (
                            "trivia",
                            "question",
                            "Trivia — Round 1/3",
                            {
                                "question": "Capital of Peru?",
                                "choices": ["Lima", "A", "B", "C"],
                            },
                        ),
                        (
                            "wyr",
                            "results",
                            "WYR Split",
                            {
                                "opt_a": "Fly",
                                "opt_b": "Nap",
                                "count_a": 1,
                                "count_b": 3,
                            },
                        ),
                        (
                            "quip",
                            "voting",
                            "Matchup 1/3",
                            {
                                "prompt": "Worst candle smell:",
                                "revealed": [
                                    {"tag": "🅰️", "text": "Wet dog"},
                                    {"tag": "🅱️", "text": "Hot printer"},
                                ],
                            },
                        ),
                    ]
                    prev_seq = initial["seq"]
                    for act, phase, title, payload in events:
                        t0 = time.perf_counter()
                        hub.publish(
                            guild_id,
                            activity=act,  # type: ignore[arg-type]
                            phase=phase,
                            title=title,
                            payload=payload,
                        )
                        raw = await ws.receive_str(timeout=1.0)
                        latency_ms = (time.perf_counter() - t0) * 1000
                        msg = json.loads(raw)
                        self.assertLess(
                            latency_ms,
                            50.0,
                            f"WebSocket broadcast latency {latency_ms:.1f}ms >= 50ms",
                        )
                        self.assertGreater(msg["seq"], prev_seq)
                        self.assertEqual(msg["activity"], act)
                        self.assertEqual(msg["phase"], phase)
                        self.assertEqual(msg["payload"], payload)
                        prev_seq = msg["seq"]
        finally:
            await server.stop()
            hub.close()

    async def test_discord_stage_coalesces_rapid_edits_and_music_publishes(
        self,
    ) -> None:
        hub = VCStageHub(discord_edit_interval=0.06)
        edits: list[str] = []

        class FakeStageMsg:
            async def edit(self, *, content: str = "", **_kw: object) -> None:
                edits.append(content)

        hub.attach_discord_stage(99, FakeStageMsg())  # type: ignore[arg-type]
        for i in range(6):
            hub.publish(
                99,
                activity="music",
                phase="playing",
                title=f"Track {i}",
                payload={"track": f"Track {i}", "elapsed": float(i), "duration": 100},
            )
        await asyncio.sleep(0.14)
        hub.close()
        # Rapid burst coalesced to far fewer edits than 6, and ends on latest
        self.assertGreaterEqual(len(edits), 1)
        self.assertLessEqual(len(edits), 3)
        self.assertIn("Track 5", edits[-1])

        # Verify Music cog publishes live stage snapshots cleanly
        audio_hub = GuildAudioHub()
        m_cog = music.Music(MagicMock(), audio_hub, stage=hub)
        state = m_cog._state(500)
        state.current = music.Track(
            title="Hot Spring Beats",
            stream_url="http://example.invalid/audio",
            webpage_url="http://example.invalid/watch",
            duration=210,
            requester="Alice",
        )
        m_cog._publish_stage(500)
        snap = hub.current(500)
        self.assertEqual(snap.activity, "music")
        self.assertEqual(snap.phase, "playing")
        self.assertEqual(snap.payload["track"], "Hot Spring Beats")
        rendered = render_discord_stage(snap)
        self.assertIn("Hot Spring Beats", rendered)

    async def test_quiplash_reveal_never_spoilers_websocket_or_discord_stage(
        self,
    ) -> None:
        timeline: list[tuple[str, str]] = []
        hub = VCStageHub(discord_edit_interval=0.0)
        guild_id = 888

        class FakeStageMsg:
            async def edit(self, *, content: str = "", **_kw: object) -> None:
                timeline.append(("discord_stage_edit", content))

        hub.attach_discord_stage(guild_id, FakeStageMsg(), min_edit_interval=0.0)  # type: ignore[arg-type]
        ws_queue = hub.subscribe(guild_id)
        _ = await ws_queue.get()  # drain initial idle snapshot

        async def drain_ws() -> None:
            try:
                while True:
                    snap = await ws_queue.get()
                    timeline.append(("ws_stage", snap.to_json()))
            except asyncio.CancelledError:
                pass

        drainer = asyncio.create_task(drain_ws())

        class FakeTTS:
            async def prepare_speech(self, _text: str, **_kw: object) -> bytes:
                await asyncio.sleep(0.005)
                return b"pcm"

            async def speak_now(self, _guild: object, text: str, **_kw: object) -> None:
                timeline.append(("tts_start", text))
                await asyncio.sleep(0.025)
                timeline.append(("tts_end", text))

            async def play_sfx(self, _guild: object, _pcm: bytes) -> None:
                timeline.append(("sfx", "drumroll"))

        class FakeChatMsg:
            async def edit(self, *, content: str = "", **_kw: object) -> None:
                timeline.append(("chat_edit", content))

        async def fake_send(content: str, **_kw: object) -> FakeChatMsg:
            timeline.append(("chat_send", content))
            return FakeChatMsg()

        cog = gameshow.GameShow(FakeTTS(), MagicMock(), rng=random.Random(1), stage=hub)  # type: ignore[arg-type]
        ctx = SimpleNamespace(send=fake_send)
        guild = SimpleNamespace(id=guild_id)
        pending: list[asyncio.Task[object]] = []

        ans_a = "SECRET_JOKE_ALPHA"
        ans_b = "SECRET_JOKE_BETA"
        stage_items = [
            {"tag": "🅰️", "text": ans_a},
            {"tag": "🅱️", "text": ans_b},
        ]

        try:
            hub.publish(
                guild_id,
                activity="quip",
                phase="revealing",
                title="Matchup 1/3",
                payload={"prompt": "Worst slogan:", "revealed": []},
                urgent=True,
            )
            await asyncio.sleep(0.01)

            def _on_beat(beat_idx: int) -> None:
                hub.publish(
                    guild_id,
                    activity="quip",
                    phase="revealing",
                    title="Matchup 1/3",
                    payload={
                        "prompt": "Worst slogan:",
                        "revealed": stage_items[: beat_idx + 1],
                    },
                    urgent=True,
                )

            await cog._reveal_beats(
                ctx,  # type: ignore[arg-type]
                guild,  # type: ignore[arg-type]
                header_lines=["## Matchup 1/3", "**Worst slogan:**"],
                beats=[
                    (f"Answer A: {ans_a}", f"🅰️ **{ans_a}**"),
                    (f"Answer B: {ans_b}", f"🅱️ **{ans_b}**"),
                ],
                use_super=False,
                pending=pending,
                on_beat_reveal=_on_beat,
            )
            await asyncio.sleep(0.02)
        finally:
            drainer.cancel()
            await asyncio.gather(drainer, return_exceptions=True)
            await cog._cancel_pending(pending)
            hub.close()

        tts_a_start = next(
            i for i, (k, v) in enumerate(timeline) if k == "tts_start" and ans_a in v
        )
        tts_b_start = next(
            i for i, (k, v) in enumerate(timeline) if k == "tts_start" and ans_b in v
        )

        # Verify across EVERY surface (chat, WebSocket stage, Discord stage):
        # - ans_a NEVER appears before tts_a_start
        # - ans_b NEVER appears before tts_b_start
        # - author names NEVER appear during reveal
        for idx, (kind, payload) in enumerate(timeline):
            if kind in ("chat_send", "chat_edit", "ws_stage", "discord_stage_edit"):
                if idx < tts_a_start:
                    self.assertNotIn(ans_a, payload, f"Early leak on {kind}")
                if idx < tts_b_start:
                    self.assertNotIn(ans_b, payload, f"Early leak on {kind}")
                self.assertNotIn("Alice", payload)
                self.assertNotIn("Grandpa", payload)

        # Both answers reach WebSocket & Discord stage after their TTS beat
        ws_after_a = [
            p
            for i, (k, p) in enumerate(timeline)
            if k == "ws_stage" and i > tts_a_start
        ]
        ws_after_b = [
            p
            for i, (k, p) in enumerate(timeline)
            if k == "ws_stage" and i > tts_b_start
        ]
        ds_after_b = [
            p
            for i, (k, p) in enumerate(timeline)
            if k == "discord_stage_edit" and i > tts_b_start
        ]
        self.assertTrue(any(ans_a in p for p in ws_after_a))
        self.assertTrue(any(ans_b in p for p in ws_after_b))
        self.assertTrue(any(ans_b in p for p in ds_after_b))

    async def test_quip_lobby_add_and_clear_bots_publishes_stage(self) -> None:
        with patch.object(gameshow, "can_post", return_value=True):
            updates: list[dict[int, str]] = []
            lobby = gameshow.QuipLobbyView(
                host_id=1,
                host_name="Alice",
                vc_human_ids={1, 2},
                rounds=3,
                timeout=30.0,
                on_update=lambda m: updates.append(dict(m)),
            )
            await lobby.add_bot_btn.callback(_fake_interaction(1, "Alice"))  # type: ignore[arg-type]
            self.assertEqual(len(lobby.bots), 1)
            self.assertEqual(len(lobby.all_players()), 2)
            self.assertEqual(len(updates), 1)

            await lobby.clear_bots_btn.callback(_fake_interaction(1, "Alice"))  # type: ignore[arg-type]
            self.assertEqual(len(lobby.bots), 0)
            self.assertEqual(len(lobby.all_players()), 1)
            self.assertEqual(len(updates), 2)
