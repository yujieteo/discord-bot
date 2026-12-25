"""Comprehensive unit, combinatorial, stateful-trace, Discord v10 layout,
and async integration tests for cooperative Priorities (standalone + VC GameShow).
"""

from __future__ import annotations

import asyncio
import itertools
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import discord

from friendbot import bot_players, priorities_engine, priorities_ui
from friendbot.gameshow import (
    GameShow,
    gameshow_lobby_card,
    parse_gameshow_args,
)
from friendbot.phases import PrioritiesPhase
from friendbot.priorities import Priorities, parse_priorities_args
from friendbot.storage import Store
from friendbot.vc_stage import VCStageHub, render_discord_stage


class PrioritiesEngineTests(unittest.TestCase):
    def test_letter_board_multiset_and_duplicates(self) -> None:
        board = priorities_engine.LetterBoard()
        self.assertEqual(board.filled_slots, 0)
        self.assertFalse(board.complete)

        # Filling all 3 I slots marks True 3 times, then 4th I is duplicate (False).
        for expected in (True, True, True, False):
            board, filled = board.add("I")
            self.assertEqual(filled, expected)
        self.assertEqual(board.filled_slots, 3)
        self.assertEqual(board.count_of("I"), 4)
        self.assertNotIn("I", board.missing_letters())

        # Fill remaining letters of PRIORITIES: P, R, R, O, T, E, S
        for ch in ("P", "R", "R", "O", "T", "E", "S"):
            board, filled = board.add(ch)
            self.assertTrue(filled)
        self.assertTrue(board.complete)
        self.assertEqual(board.filled_slots, 10)
        self.assertEqual(board.missing_letters(), [])
        self.assertIn("PRIORITIES", priorities_engine.format_missing_spoken(board))

    def test_exhaustive_s5_rencontres_distribution(self) -> None:
        """All 120 permutations of S5 must match analytical rencontres numbers."""
        rng = random.Random(42)
        state = priorities_engine.create_game([1, 2], human_ids={1, 2}, rng=rng)
        state = priorities_engine.start_next_round(state, rng)
        assert state.ranker_id is not None and state.captain_id is not None
        truth = (0, 1, 2, 3, 4)
        state = priorities_engine.submit_ranker_order(state, state.ranker_id, truth)
        captain_id = state.captain_id
        assert captain_id is not None

        match_hist: Counter[int] = Counter()
        for perm in itertools.permutations(range(5)):
            _, out = priorities_engine.lock_team_guess(state, captain_id, perm)
            self.assertEqual(out.matches + out.misses, 5)
            # Every dealt card index flips exactly once.
            self.assertEqual(
                sorted(r.ranker_card_idx for r in out.reveals), [0, 1, 2, 3, 4]
            )
            match_hist[out.matches] += 1

        self.assertEqual(
            dict(sorted(match_hist.items())),
            {0: 44, 1: 45, 2: 20, 3: 10, 5: 1},
        )
        self.assertEqual(match_hist[4], 0)

    def test_simultaneous_completion_tie_awards_players(self) -> None:
        """If both piles complete PRIORITIES on the same round, Players win."""
        rng = random.Random(7)
        state = priorities_engine.create_game([1, 2], human_ids={1, 2}, rng=rng)
        # Give both sides 9/10 letters (both missing only 'P' and 'S' respectively).
        p_board = priorities_engine.LetterBoard()
        c_board = priorities_engine.LetterBoard()
        for ch in "RIORITIES":
            p_board, _ = p_board.add(ch)
        for ch in "PRIORITIE":
            c_board, _ = c_board.add(ch)

        cards = (
            priorities_engine.DealtCard("Hawaiian pizza", "food", "P"),
            priorities_engine.DealtCard("Hippies", "culture", "S"),
            priorities_engine.DealtCard("The Bible", "culture", "I"),
            priorities_engine.DealtCard("Capybaras", "absurd", "R"),
            priorities_engine.DealtCard("Mosquitoes", "annoyance", "O"),
        )
        state = priorities_engine.PrioritiesState(
            phase=PrioritiesPhase.DISCUSSING,
            round_num=5,
            players=(1, 2),
            human_ids=frozenset({1, 2}),
            ranker_cursor=1,
            captain_cursor=1,
            ranker_id=1,
            captain_id=2,
            cards=cards,
            ranker_order=(0, 1, 2, 3, 4),
            team_draft=(),
            players_board=p_board,
            capy_board=c_board,
            letter_shoe=state.letter_shoe,
            used_cards=(),
            last_outcome=None,
            winner=None,
            rounds_completed=4,
        )
        # Match pos 0 ('P' -> players complete) and miss pos 1 ('S' -> capy complete).
        next_state, out = priorities_engine.lock_team_guess(state, 2, (0, 2, 1, 3, 4))
        self.assertTrue(out.players_board.complete)
        self.assertTrue(out.capy_board.complete)
        self.assertEqual(out.winner, "players")
        self.assertEqual(next_state.winner, "players")
        self.assertEqual(next_state.phase, PrioritiesPhase.ENDED)

    def test_dealer_10k_audit_uniqueness_stratification_and_letter_ratios(self) -> None:
        rng = random.Random(12345)
        shoe: tuple[str, ...] = ()
        used: tuple[str, ...] = ()
        letter_counts: Counter[str] = Counter()

        for _ in range(10_000):
            cards, shoe, used = priorities_engine.deal_hand(
                rng, letter_shoe=shoe, used_cards=used
            )
            self.assertEqual(len(cards), 5)
            texts = [c.text.casefold() for c in cards]
            self.assertEqual(len(set(texts)), 5, "Duplicate card inside hand")
            cats = {c.category for c in cards}
            self.assertEqual(
                len(cats), 5, f"Expected 5 distinct categories, got {cats}"
            )
            for c in cards:
                letter_counts[c.letter] += 1

        total = sum(letter_counts.values())
        self.assertEqual(total, 50_000)
        # Verify exact PRIORITIES letter-back proportions within 0.5%.
        for ch, need in priorities_engine.PRIORITIES_NEEDED.items():
            expected_frac = need / 10.0
            actual_frac = letter_counts[ch] / total
            self.assertAlmostEqual(
                actual_frac,
                expected_frac,
                delta=0.005,
                msg=f"Letter {ch} drift: {actual_frac:.4f} vs {expected_frac:.4f}",
            )

    def test_simulated_pacing_typical_games_finish_tightly(self) -> None:
        """At ~2-3/5 accuracy per round, games finish in a lively 4..10 rounds."""
        rng = random.Random(999)
        lengths: list[int] = []
        for _ in range(400):
            state = priorities_engine.create_game(
                [1, 2, 3], human_ids={1, 2, 3}, rng=rng
            )
            while state.phase != PrioritiesPhase.ENDED and state.rounds_completed < 25:
                state = priorities_engine.start_next_round(state, rng)
                assert state.ranker_id is not None and state.captain_id is not None
                truth = list(range(5))
                rng.shuffle(truth)
                state = priorities_engine.submit_ranker_order(
                    state, state.ranker_id, truth
                )
                captain_id = state.captain_id
                assert captain_id is not None
                # Realistic ~2-3 exact hits: either 3 hits (1 swap) or 2 hits (3-cycle).
                guess = list(truth)
                if rng.random() < 0.55:
                    i, j = rng.sample(range(5), 2)
                    guess[i], guess[j] = guess[j], guess[i]
                else:
                    a, b, c = rng.sample(range(5), 3)
                    guess[a], guess[b], guess[c] = guess[b], guess[c], guess[a]
                state, _ = priorities_engine.lock_team_guess(state, captain_id, guess)
            self.assertIsNotNone(state.winner)
            lengths.append(state.rounds_completed)
        avg_len = sum(lengths) / len(lengths)
        self.assertGreaterEqual(avg_len, 4.0)
        self.assertLessEqual(avg_len, 9.5)


class PrioritiesStateMachineAndSecrecyTests(unittest.TestCase):
    def test_permissions_and_randomized_stateful_traces(self) -> None:
        rng = random.Random(2026)
        for _ in range(150):
            n_humans = rng.randint(2, 5)
            humans = list(range(1, n_humans + 1))
            bots = [-1] if rng.random() < 0.4 else []
            roster = humans + bots
            state = priorities_engine.create_game(
                roster, human_ids=humans, rng=rng, start_in_lobby=True
            )
            for _step in range(35):
                # Secrecy invariant on public_view at every state:
                pub = priorities_engine.public_view(state)
                if state.phase in (
                    PrioritiesPhase.LOBBY,
                    PrioritiesPhase.RANKING,
                    PrioritiesPhase.DISCUSSING,
                ):
                    self.assertIsNone(pub.last_outcome)
                    self.assertIsNone(pub.winner)

                if state.phase == PrioritiesPhase.ENDED:
                    break
                if state.phase in (PrioritiesPhase.LOBBY, PrioritiesPhase.REVEALING):
                    state = priorities_engine.start_next_round(state, rng)
                    continue
                if state.phase == PrioritiesPhase.RANKING:
                    assert state.ranker_id is not None
                    # Wrong user cannot submit secret order.
                    wrong_uid = next(u for u in roster if u != state.ranker_id)
                    with self.assertRaises(PermissionError):
                        priorities_engine.submit_ranker_order(
                            state, wrong_uid, (0, 1, 2, 3, 4)
                        )
                    if rng.random() < 0.2:
                        state = priorities_engine.reassign_ranker(state)
                        continue
                    order = list(range(5))
                    rng.shuffle(order)
                    state = priorities_engine.submit_ranker_order(
                        state, state.ranker_id, order
                    )
                    continue
                if state.phase == PrioritiesPhase.DISCUSSING:
                    assert state.ranker_id is not None and state.captain_id is not None
                    # Ranker can never take over or edit the team board.
                    with self.assertRaises(PermissionError):
                        priorities_engine.take_over_captain(state, state.ranker_id)
                    with self.assertRaises(PermissionError):
                        priorities_engine.update_team_draft(
                            state, state.ranker_id, (0,)
                        )
                    with self.assertRaises(PermissionError):
                        priorities_engine.lock_team_guess(
                            state, state.ranker_id, (0, 1, 2, 3, 4)
                        )
                    action = rng.choice(("draft", "takeover", "lock", "cancel"))
                    if action == "takeover":
                        other_humans = [u for u in humans if u != state.ranker_id]
                        if other_humans:
                            state = priorities_engine.take_over_captain(
                                state, rng.choice(other_humans)
                            )
                    elif action == "draft":
                        k = rng.randint(0, 5)
                        draft = tuple(rng.sample(range(5), k))
                        state = priorities_engine.update_team_draft(
                            state, state.captain_id, draft
                        )
                    elif action == "lock":
                        guess = list(range(5))
                        rng.shuffle(guess)
                        state, out = priorities_engine.lock_team_guess(
                            state, state.captain_id, guess
                        )
                        self.assertEqual(out.matches + out.misses, 5)
                    else:
                        state = priorities_engine.cancel_game(state)


class PrioritiesDiscordViewLimitsTests(unittest.IsolatedAsyncioTestCase):
    async def test_all_views_obey_discord_v10_limits_and_secrecy(self) -> None:
        rng = random.Random(11)
        state = priorities_engine.create_game(
            [10, 20, 30], human_ids={10, 20, 30}, rng=rng
        )
        state = priorities_engine.start_next_round(state, rng)
        names = {10: "Alice", 20: "Bob", 30: "Cara"}

        lobby = priorities_ui.PrioritiesLobbyView(
            host_id=10, host_name="Alice", initial_humans=names
        )
        priorities_ui.assert_view_v10_limits(lobby)

        open_view = priorities_ui.RankerOpenView(
            state=state,
            names=names,
            host_id=10,
            on_secret_locked=lambda _r, _u, _o: True,
            on_skip_ranker=lambda _r: True,
        )
        priorities_ui.assert_view_v10_limits(open_view)
        priorities_ui.check_phase_is_public_safe(state, open_view.render_text())

        long_cards = tuple("A very long card description " * 4 for _ in range(5))
        picker = priorities_ui.SecretRankPickerView(
            round_num=1,
            ranker_id=10,
            card_texts=long_cards,
            on_submit=lambda _r, _u, _o: True,
        )
        priorities_ui.assert_view_v10_limits(picker)
        picker.picks = [0, 2, 4, 1, 3]
        picker._rebuild()
        priorities_ui.assert_view_v10_limits(picker)

        assert state.ranker_id is not None
        state = priorities_engine.submit_ranker_order(
            state, state.ranker_id, (4, 3, 2, 1, 0)
        )
        draft_view = priorities_ui.TeamDraftView(
            state=state,
            names=names,
            on_draft_change=lambda _r, _u, _d: state,
            on_take_over=lambda _r, _u: state,
            on_lock=lambda _r, _u, _g: True,
        )
        priorities_ui.assert_view_v10_limits(draft_view)
        priorities_ui.check_phase_is_public_safe(state, draft_view.render_text())
        draft_view.draft = [1, 3, 0, 2, 4]
        draft_view._rebuild()
        priorities_ui.assert_view_v10_limits(draft_view)


class PrioritiesIntegrationTests(unittest.IsolatedAsyncioTestCase):
    def test_arg_parsers_and_lobby_card(self) -> None:
        self.assertEqual(parse_gameshow_args("priorities"), ("priorities", 3, ""))
        self.assertEqual(
            parse_gameshow_args("prio bots=2"), ("priorities", 3, "bots=2")
        )
        self.assertEqual(
            parse_gameshow_args("priority host=deadpan"),
            ("priorities", 3, "host=deadpan"),
        )
        self.assertEqual(parse_priorities_args(""), ("lobby", None))
        self.assertEqual(parse_priorities_args("solo"), ("solo", 1))
        self.assertEqual(parse_priorities_args("bots=3"), ("lobby", 3))
        self.assertEqual(parse_priorities_args("stop"), ("stop", None))
        card = gameshow_lobby_card()
        self.assertIn("Priorities", card.text)

    async def test_bot_ranker_fallback_produces_valid_permutation(self) -> None:
        bot = bot_players.BOT_ROSTER[0]
        cards = [c.text for c in priorities_engine.CARD_BANK[:5]]
        order, quip = await bot_players.rank_priorities_cards(
            bot, cards, ask=None, rng=random.Random(5)
        )
        self.assertTrue(priorities_engine.is_valid_permutation(order))
        self.assertTrue(bool(quip))

    async def test_standalone_solo_round_and_stop_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "test.db")
            try:

                async def fast_sleep(_s: float) -> None:
                    await asyncio.sleep(0)

                cog = Priorities(
                    store,
                    rng=random.Random(7),
                    ask=None,
                    sleep=fast_sleep,
                    lobby_seconds=0.05,
                    rank_seconds=0.05,
                    discuss_seconds=0.05,
                    reveal_beat_seconds=0.0,
                    round_gap_seconds=0.0,
                )
                sent_messages: list[str] = []

                async def fake_send(content: str = "", **_kwargs: object) -> MagicMock:
                    sent_messages.append(content)
                    msg = MagicMock(spec=discord.Message)
                    msg.edit = AsyncMock()
                    return msg

                ctx = MagicMock()
                ctx.channel = SimpleNamespace(id=555)
                ctx.author = SimpleNamespace(id=101, display_name="Alex")
                ctx.send = AsyncMock(side_effect=fake_send)
                ctx.reply = AsyncMock(side_effect=fake_send)

                await cog.priorities.callback(cog, ctx, args="solo")  # type: ignore[arg-type]
                session = cog.sessions.get(555)
                self.assertIsNotNone(session)
                assert session is not None and session.task is not None
                await asyncio.wait_for(session.task, timeout=5.0)
                # Session cleaned up automatically once finished!
                self.assertNotIn(555, cog.sessions)
                self.assertTrue(
                    any("PRIORITIES" in m.upper() for m in sent_messages),
                    "Expected reveal / win banner in standalone messages",
                )
            finally:
                store.close()

    async def test_gameshow_priorities_vc_tts_stage_and_cleanup(self) -> None:
        stage = VCStageHub(discord_edit_interval=0.0)
        tts = MagicMock()
        tts.ensure_voice = AsyncMock(
            return_value=SimpleNamespace(channel=SimpleNamespace(id=777))
        )
        tts.play_sfx = AsyncMock()
        tts.prepare_speech = AsyncMock(return_value=b"\x00\x01" * 64)
        tts.speak_now = AsyncMock()
        tts.start_background_pcm = MagicMock(return_value=lambda: None)
        tts.arbiter = None
        tts.register_activity_check = MagicMock()
        tts.super_default_for = MagicMock(return_value=False)

        ask = MagicMock()
        ask.lock = asyncio.Lock()
        ask.request = AsyncMock(return_value="Capy loves stealing letters!")
        ask.request_gemini = AsyncMock(return_value=None)

        gs = GameShow(tts, ask, random.Random(3), stage=stage)
        # Keep test instantaneous by auto-locking immediately in _wait_with_music.
        gs._wait_with_music = AsyncMock()  # type: ignore[method-assign]

        sent: list[str] = []

        async def fake_send(content: str = "", **_kwargs: object) -> MagicMock:
            sent.append(content)
            msg = MagicMock(spec=discord.Message)
            msg.edit = AsyncMock()
            return msg

        member = SimpleNamespace(id=42, display_name="Square", bot=False)
        vc_chan = SimpleNamespace(id=777, members=[member])
        guild = SimpleNamespace(
            id=888,
            voice_client=SimpleNamespace(channel=vc_chan),
        )
        ctx = MagicMock()
        ctx.guild = guild
        ctx.author = member
        ctx.send = AsyncMock(side_effect=fake_send)
        ctx.reply = AsyncMock(side_effect=fake_send)

        # Patch beat delay to 0 so test finishes quickly.
        import friendbot.gameshow as gs_mod

        orig_beat = gs_mod.PRIORITIES_REVEAL_BEAT_SECONDS
        gs_mod.PRIORITIES_REVEAL_BEAT_SECONDS = 0.0
        try:
            await gs._run_priorities(ctx, guild, use_super=False, bot_count=1)  # type: ignore[arg-type]
        finally:
            gs_mod.PRIORITIES_REVEAL_BEAT_SECONDS = orig_beat

        # Verify TTS narration happened (intro, cards, discussion, recap, finale)
        self.assertGreaterEqual(tts.speak_now.await_count, 4)
        spoken_texts = [call.args[1] for call in tts.speak_now.await_args_list]
        self.assertTrue(
            any("Priorities" in t for t in spoken_texts),
            f"Expected Priorities intro in TTS: {spoken_texts}",
        )
        self.assertTrue(
            any("five cards are" in t for t in spoken_texts),
            f"Expected spoken 5-card deal in TTS: {spoken_texts}",
        )
        # Verify SFX fired (intro, tick-tock, chimes/buzzers, finale)
        self.assertGreaterEqual(tts.play_sfx.await_count, 7)
        # Verify VCStage rendered priorities cleanly without crashing
        snap = stage.current(888)
        self.assertEqual(snap.activity, "priorities")
        rendered_stage = render_discord_stage(snap)
        self.assertIn("PRIORITIES", rendered_stage.upper())


if __name__ == "__main__":
    unittest.main()
