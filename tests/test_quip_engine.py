from __future__ import annotations

import asyncio
import random
import statistics
import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from friendbot import gameshow, quip_engine, quip_text
from friendbot.quip_engine import (
    BASE_DUEL_POOL,
    LAST_LASH_MAX_SCORE,
    LAST_LASH_SWEEP_BONUS,
    QUIPLASH_SWEEP_BONUS,
    build_callback_prompt,
    can_skip_early,
    is_jinx,
    player_prompt_assignments,
    round_spec,
    schedule_round_matchups,
    score_duel,
    score_last_lash,
    select_fresh_prompts,
    skip_votes_needed,
)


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


def _simulate_3round_game(n: int, rng: random.Random) -> dict[str, float | bool]:
    players = list(range(1, n + 1))
    skills = {u: rng.gauss(0.0, 0.75) for u in players}
    scores: dict[int, int] = dict.fromkeys(players, 0)
    prev_pairs: set[frozenset[int]] = set()
    audience = [900, 901] if n == 2 else []
    prompts = [f"P{i}" for i in range(max(4, n))]

    for r in (1, 2):
        spec = round_spec(r, 3)
        matchups = schedule_round_matchups(
            players, prompts, audience=audience, previous_pairs=prev_pairs, rng=rng
        )
        prev_pairs.update(frozenset(m.authors) for m in matchups)
        for m in matchups:
            q_a = skills[m.author_a] + rng.gauss(0.0, 1.0)
            q_b = skills[m.author_b] + rng.gauss(0.0, 1.0)
            votes: dict[int, int] = {}
            for voter in m.eligible_human_voters:
                pref = (q_a - q_b) + rng.gauss(0.0, 0.8)
                votes[voter] = m.author_a if pref >= 0 else m.author_b
            out = score_duel(
                m,
                f"ans-{m.author_a}-{r}-{m.matchup_id}",
                f"ans-{m.author_b}-{r}-{m.matchup_id}",
                votes,
                multiplier=spec.multiplier,
            )
            scores[m.author_a] += out.points_a
            scores[m.author_b] += out.points_b

    pre_final = sorted(scores.items(), key=lambda kv: -kv[1])
    leader_pre = pre_final[0][0]
    max_swing = LAST_LASH_MAX_SCORE + LAST_LASH_SWEEP_BONUS
    second_reachable = (pre_final[0][1] - pre_final[1][1]) < max_swing
    third_reachable = (
        (pre_final[0][1] - pre_final[2][1]) < max_swing if n >= 3 else True
    )

    qualities = {u: skills[u] + rng.gauss(0.0, 1.1) for u in players}
    answers = {u: f"final-{u}" for u in players}
    ballots: dict[int, list[int]] = {}
    voters = list(players) + audience
    for v in voters:
        eligible = [u for u in players if u != v]
        ranked = sorted(
            eligible,
            key=lambda u: qualities[u] + rng.gauss(0.0, 0.8),
            reverse=True,
        )
        ballots[v] = ranked[:3]
    ll = score_last_lash("Final!", answers, ballots)
    for u, pts in ll.points_by_author.items():
        scores[u] += pts

    post_final = sorted(scores.items(), key=lambda kv: -kv[1])
    return {
        "winning_score": float(post_final[0][1]),
        "second_reachable": second_reachable,
        "third_reachable": third_reachable,
        "leader_changed": post_final[0][0] != leader_pre,
    }


class TestQuipEngineInvariants(unittest.TestCase):
    def test_pairing_invariants_exhaustive_n_1_to_12(self) -> None:
        for n in range(1, 13):
            with self.subTest(n=n):
                rng = random.Random(1000 + n)
                players = list(range(1, n + 1))
                prompts = [f"Prompt #{i}" for i in range(max(4, n + 2))]
                matchups = schedule_round_matchups(players, prompts, rng=rng)

                # Zero self-matchups & authors cannot vote in own matchup
                for m in matchups:
                    self.assertNotEqual(m.author_a, m.author_b)
                    self.assertFalse(m.can_vote(m.author_a))
                    self.assertFalse(m.can_vote(m.author_b))

                # Exact prompt-load balance (+/- 0)
                assignments = player_prompt_assignments(matchups)
                expected_load = 1 if n <= 2 else 2
                self.assertEqual(set(assignments), set(players))
                for uid in players:
                    self.assertEqual(len(assignments[uid]), expected_load)

                # Zero repeated opponent pairs within a round for N >= 2
                if n >= 2:
                    pairs = [frozenset((m.author_a, m.author_b)) for m in matchups]
                    self.assertEqual(len(pairs), len(set(pairs)))

                # Valid non-empty voter sets (or explicit AI judge for N <= 2)
                for m in matchups:
                    self.assertNotIn(m.author_a, m.eligible_human_voters)
                    self.assertNotIn(m.author_b, m.eligible_human_voters)
                    if n >= 3:
                        self.assertEqual(len(m.eligible_human_voters), n - 2)
                        self.assertFalse(m.ai_judge_fallback)
                    else:
                        self.assertEqual(len(m.eligible_human_voters), 0)
                        self.assertTrue(m.ai_judge_fallback)

    def test_pairing_includes_audience_and_avoids_cross_round_rematches(self) -> None:
        rng = random.Random(42)
        players = [1, 2, 3, 4, 5, 6]
        audience = [99, 100]
        r1 = schedule_round_matchups(
            players, [f"P{i}" for i in range(6)], audience=audience, rng=rng
        )
        for m in r1:
            self.assertIn(99, m.eligible_human_voters)
            self.assertIn(100, m.eligible_human_voters)
            self.assertEqual(
                len(m.eligible_human_voters), (len(players) - 2) + len(audience)
            )

        prev_pairs = {frozenset(m.authors) for m in r1}
        r2 = schedule_round_matchups(
            players,
            [f"Q{i}" for i in range(6)],
            audience=audience,
            previous_pairs=prev_pairs,
            rng=rng,
        )
        r2_pairs = {frozenset(m.authors) for m in r2}
        self.assertTrue(prev_pairs.isdisjoint(r2_pairs))

    def test_small_n_with_audience_disables_ai_judge_fallback(self) -> None:
        rng = random.Random(7)
        for n in (1, 2):
            matchups = schedule_round_matchups(
                list(range(1, n + 1)), ["P1", "P2"], audience=[50], rng=rng
            )
            for m in matchups:
                self.assertEqual(m.eligible_human_voters, frozenset({50}))
                self.assertFalse(m.ai_judge_fallback)

    def test_duel_scoring_vote_share_quiplash_tie_jinx_and_self_vote_block(
        self,
    ) -> None:
        matchup = quip_engine.DuelMatchup(
            matchup_id=0,
            prompt="Worst pizza topping:",
            author_a=1,
            author_b=2,
            eligible_human_voters=frozenset({3, 4, 5}),
            ai_judge_fallback=False,
        )

        # Self-vote & opponent-vote by competing authors are strictly ignored
        out = score_duel(
            matchup,
            "Wet socks",
            "Loose gravel",
            votes={1: 1, 2: 2, 3: 1, 4: 1, 5: 2},
            multiplier=1,
        )
        self.assertEqual((out.votes_a, out.votes_b), (2, 1))
        self.assertEqual(out.kind, "win")
        self.assertEqual((out.points_a, out.points_b), (667, 333))
        self.assertEqual(out.points_a + out.points_b, BASE_DUEL_POOL)

        # Unanimous Quiplash sweep with >= 2 voters triggers bonus
        sweep = score_duel(
            matchup,
            "Wet socks",
            "Loose gravel",
            votes={3: 2, 4: 2, 5: 2},
            multiplier=2,
        )
        self.assertEqual(sweep.kind, "quiplash")
        self.assertEqual(sweep.sweep_bonus, QUIPLASH_SWEEP_BONUS * 2)
        self.assertEqual(
            sweep.points_b, BASE_DUEL_POOL * 2 + QUIPLASH_SWEEP_BONUS * 2
        )
        self.assertEqual(sweep.points_a, 0)

        # Single-voter win does NOT falsely trigger sweep bonus
        one_voter = score_duel(
            matchup, "Wet socks", "Loose gravel", votes={3: 1}, multiplier=1
        )
        self.assertEqual(one_voter.kind, "win")
        self.assertEqual(one_voter.sweep_bonus, 0)
        self.assertEqual(one_voter.points_a, BASE_DUEL_POOL)

        # Tie splits pool evenly with zero positional bias
        tie = score_duel(
            matchup, "Wet socks", "Loose gravel", votes={3: 1, 4: 2}, multiplier=2
        )
        self.assertEqual(tie.kind, "tie")
        self.assertEqual(tie.points_a, BASE_DUEL_POOL)
        self.assertEqual(tie.points_b, BASE_DUEL_POOL)
        self.assertEqual(tie.winner_ids, (1, 2))

        # Jinx yields 0 / 0
        self.assertTrue(is_jinx("  Wet Socks!! ", "wet   socks"))
        jinx = score_duel(
            matchup, "  Wet Socks!! ", "wet   socks", votes={3: 1, 4: 1}, multiplier=2
        )
        self.assertEqual(jinx.kind, "jinx")
        self.assertEqual((jinx.points_a, jinx.points_b), (0, 0))

        # Pinch-hit AFK author earns 0 even when Capy's sub wins
        pinch = score_duel(
            matchup,
            "Capy joke",
            "Human joke",
            votes={3: 1, 4: 1},
            multiplier=1,
            pinch_hit_authors={1},
        )
        self.assertEqual(pinch.points_a, 0)

    def test_last_lash_ranked_medals_sweep_jinx_and_self_vote_block(self) -> None:
        answers = {
            1: "Mega duck",
            2: "Turbo soup",
            3: "Turbo soup!",  # Jinx with 2
            4: "Tax fraud goose",
            5: "Cursed orange",
        }
        ballots = {
            1: [1, 4, 5],  # self-vote 1->1 filtered out
            2: [4, 1, 5],
            3: [4, 5, 1],
            4: [4, 1, 5],  # self-vote 4->4 filtered out
            5: [4, 1],
        }
        outcome = score_last_lash("Final prompt:", answers, ballots)
        self.assertEqual(outcome.points_by_author[2], 0)
        self.assertEqual(outcome.points_by_author[3], 0)
        self.assertEqual(len(outcome.jinx_answers), 1)

        entry_4 = next(e for e in outcome.entries if e.author_id == 4)
        self.assertTrue(entry_4.is_gold_sweep)
        self.assertEqual(entry_4.points, LAST_LASH_MAX_SCORE + LAST_LASH_SWEEP_BONUS)
        self.assertEqual(outcome.winner_ids, (4,))

    def test_skip_quorum_blocks_single_player_grief(self) -> None:
        self.assertEqual(skip_votes_needed(2), 2)
        self.assertEqual(skip_votes_needed(3), 2)
        self.assertEqual(skip_votes_needed(4), 3)
        self.assertEqual(skip_votes_needed(5), 3)

        skip_votes: set[int] = set()
        accepted, advance = can_skip_early(
            user_id=2,
            host_id=1,
            joined_players={1, 2, 3, 4},
            finished_players={1},
            skip_votes=skip_votes,
        )
        self.assertFalse(accepted)
        self.assertFalse(advance)

        # One finished non-host player CANNOT cut off others
        accepted, advance = can_skip_early(
            user_id=2,
            host_id=1,
            joined_players={1, 2, 3, 4},
            finished_players={2},
            skip_votes=skip_votes,
        )
        self.assertTrue(accepted)
        self.assertFalse(advance)

        # Two of four still below strict majority
        accepted, advance = can_skip_early(
            user_id=3,
            host_id=1,
            joined_players={1, 2, 3, 4},
            finished_players={2, 3},
            skip_votes=skip_votes,
        )
        self.assertTrue(accepted)
        self.assertFalse(advance)

        # Third vote reaches strict majority (3/4) -> advances
        accepted, advance = can_skip_early(
            user_id=4,
            host_id=1,
            joined_players={1, 2, 3, 4},
            finished_players={2, 3, 4},
            skip_votes=skip_votes,
        )
        self.assertTrue(accepted)
        self.assertTrue(advance)

    def test_prompt_history_dedup_and_callback_prompt(self) -> None:
        rng = random.Random(123)
        recent: deque[str] = deque(maxlen=50)
        pool = [f"Prompt {i}" for i in range(12)]
        r1 = select_fresh_prompts(pool, 6, recent, rng)
        r2 = select_fresh_prompts(pool, 6, recent, rng)
        self.assertEqual(len(set(r1)), 6)
        self.assertEqual(len(set(r2)), 6)
        self.assertTrue(set(r1).isdisjoint(set(r2)))

        cb = build_callback_prompt(
            ["a goose with a law degree"],
            quip_text.LAST_LASH_CALLBACK_TEMPLATES,
            quip_text.LAST_LASH_FALLBACK_PROMPTS,
            rng,
        )
        self.assertIn("a goose with a law degree", cb)

    def test_monte_carlo_10000_games_invariants(self) -> None:
        rng = random.Random(20261206)

        # (a) 10,000 simulated ties -> exact zero positional bias
        tie_diff_sum = 0
        for i in range(10_000):
            half_voters = rng.randint(1, 4)
            voters = set(range(10, 10 + 2 * half_voters))
            matchup = quip_engine.DuelMatchup(
                matchup_id=i,
                prompt="Tie test",
                author_a=1,
                author_b=2,
                eligible_human_voters=frozenset(voters),
                ai_judge_fallback=False,
            )
            votes = {
                v: (1 if idx < half_voters else 2)
                for idx, v in enumerate(voters)
            }
            mult = rng.choice((1, 2))
            out = score_duel(matchup, "Joke A", "Joke B", votes, multiplier=mult)
            self.assertEqual(out.kind, "tie")
            self.assertEqual(out.points_a, out.points_b)
            tie_diff_sum += out.points_a - out.points_b
        self.assertEqual(tie_diff_sum, 0)

        # (b) 10,010 full 3-round games across N = 2..8
        per_n = 1430
        mean_winners: dict[int, float] = {}
        for n in range(2, 9):
            results = [_simulate_3round_game(n, rng) for _ in range(per_n)]
            second_rate = sum(1 for r in results if r["second_reachable"]) / per_n
            third_rate = sum(1 for r in results if r["third_reachable"]) / per_n
            lead_change = sum(1 for r in results if r["leader_changed"]) / per_n
            mean_winners[n] = statistics.mean(
                float(r["winning_score"]) for r in results
            )

            self.assertGreaterEqual(
                second_rate, 0.80, f"N={n} 2nd-place reachability={second_rate:.3f}"
            )
            if n >= 3:
                self.assertGreaterEqual(
                    third_rate, 0.50, f"N={n} 3rd-place reachability={third_rate:.3f}"
                )
                self.assertGreaterEqual(lead_change, 0.15)
                self.assertLessEqual(lead_change, 0.85)

        # (c) Scale invariance across N = 3..8
        means_3_to_8 = [mean_winners[n] for n in range(3, 9)]
        self.assertLess(
            max(means_3_to_8) / min(means_3_to_8),
            1.25,
            f"Winning scores drifted across N=3..8: {mean_winners}",
        )


class TestQuipAsyncTimelineAndViews(unittest.IsolatedAsyncioTestCase):
    async def test_submit_view_blocks_single_player_cutoff_and_auto_advances(
        self,
    ) -> None:
        with patch.object(gameshow, "can_post", return_value=True):
            assignments = {
                1: [(0, "P0"), (1, "P1")],
                2: [(0, "P0"), (2, "P2")],
                3: [(1, "P1"), (2, "P2")],
            }
            view = gameshow.QuipSubmitView(
                assignments=assignments,
                host_id=1,
                header="## Round 1",
                seconds=45.0,
                timeout=60.0,
            )
            fake_msg = SimpleNamespace(edit=AsyncMock())
            view.message = fake_msg  # type: ignore[assignment]

            # Player 2 finishes both prompts & clicks Skip -> MUST NOT advance
            await view.record_answer(0, 2, "Bob", "Bob A")
            await view.record_answer(2, 2, "Bob", "Bob B")
            self.assertFalse(view.early_done.is_set())

            inter_bob = _fake_interaction(2, "Bob")
            await view._skip_timer(inter_bob)  # type: ignore[arg-type]
            self.assertFalse(view.early_done.is_set())
            self.assertIn("1/2", inter_bob.response.send_message.call_args.args[0])

            # Remaining players finish -> auto-advances immediately
            await view.record_answer(0, 1, "Alice", "Alice A")
            await view.record_answer(1, 1, "Alice", "Alice B")
            await view.record_answer(1, 3, "Cara", "Cara A")
            self.assertFalse(view.early_done.is_set())
            await view.record_answer(2, 3, "Cara", "Cara B")
            self.assertTrue(view.early_done.is_set())

            # Public card never leaks any secret answer text
            for call in fake_msg.edit.call_args_list:
                content = call.kwargs.get("content", "")
                self.assertNotIn("Bob A", content)
                self.assertNotIn("Alice A", content)

    async def test_vote_views_block_competing_authors_and_close_immediately(
        self,
    ) -> None:
        with patch.object(gameshow, "can_post", return_value=True):
            matchup = quip_engine.DuelMatchup(
                matchup_id=0,
                prompt="Best snack:",
                author_a=1,
                author_b=2,
                eligible_human_voters=frozenset({3, 4}),
                ai_judge_fallback=False,
            )
            vote_view = gameshow.QuipVoteView(
                matchup,
                ("Crispy orange", "Warm soup"),
                expected_voters=frozenset({3, 4}),
                base_content="## Matchup",
                timeout=30.0,
            )
            vote_view.message = SimpleNamespace(edit=AsyncMock())  # type: ignore[assignment]
            btn_a, btn_b = vote_view.children[0], vote_view.children[1]

            await btn_a.callback(_fake_interaction(1, "Alice"))  # type: ignore[arg-type]
            await btn_a.callback(_fake_interaction(2, "Bob"))  # type: ignore[arg-type]
            self.assertEqual(vote_view.votes, {})
            self.assertFalse(vote_view.all_voted.is_set())

            await btn_a.callback(_fake_interaction(3, "Cara"))  # type: ignore[arg-type]
            self.assertFalse(vote_view.all_voted.is_set())
            await btn_b.callback(_fake_interaction(4, "Dan"))  # type: ignore[arg-type]
            self.assertTrue(vote_view.all_voted.is_set())
            self.assertEqual(vote_view.votes, {3: 1, 4: 2})

            # Last Lash ranked medal voting
            ll_view = gameshow.QuipLastLashVoteView(
                order=[1, 2, 3],
                answers={1: "Ans 1", 2: "Ans 2", 3: "Ans 3"},
                expected_voters=frozenset({1, 2, 3}),
                base_content="## Last Lash",
                timeout=30.0,
            )
            ll_view.message = SimpleNamespace(edit=AsyncMock())  # type: ignore[assignment]
            ll_btns = ll_view.children[:3]

            # Self-vote blocked
            await ll_btns[0].callback(_fake_interaction(1, "Alice"))  # type: ignore[arg-type]
            self.assertFalse(ll_view.ballots.get(1))

            # Complete all 3 ballots -> all_voted fires immediately
            await ll_btns[1].callback(_fake_interaction(1, "Alice"))  # type: ignore[arg-type]
            await ll_btns[2].callback(_fake_interaction(1, "Alice"))  # type: ignore[arg-type]
            await ll_btns[0].callback(_fake_interaction(2, "Bob"))  # type: ignore[arg-type]
            await ll_btns[2].callback(_fake_interaction(2, "Bob"))  # type: ignore[arg-type]
            self.assertFalse(ll_view.all_voted.is_set())
            await ll_btns[0].callback(_fake_interaction(3, "Cara"))  # type: ignore[arg-type]
            await ll_btns[1].callback(_fake_interaction(3, "Cara"))  # type: ignore[arg-type]
            self.assertTrue(ll_view.all_voted.is_set())

    async def test_beat_locked_reveal_never_precedes_tts_or_leaks_authors(
        self,
    ) -> None:
        timeline: list[tuple[str, str]] = []

        class FakeTTS:
            async def prepare_speech(self, text: str, **_kw: object) -> bytes:
                await asyncio.sleep(0.01)
                return b"pcm-bytes"

            async def speak_now(self, _guild: object, text: str, **_kw: object) -> None:
                timeline.append(("tts_start", text))
                await asyncio.sleep(0.02)
                timeline.append(("tts_end", text))

            async def play_sfx(self, _guild: object, _pcm: bytes) -> None:
                timeline.append(("sfx", "drumroll"))

        class FakeMsg:
            async def edit(self, *, content: str = "", **_kw: object) -> None:
                timeline.append(("edit", content))

        async def fake_send(content: str, **_kw: object) -> FakeMsg:
            timeline.append(("send", content))
            return FakeMsg()

        ask = MagicMock()
        cog = gameshow.GameShow(FakeTTS(), ask, rng=random.Random(1))  # type: ignore[arg-type]
        ctx = SimpleNamespace(send=fake_send)
        guild = SimpleNamespace(id=1)
        pending: list[asyncio.Task[object]] = []

        try:
            _, shown = await cog._reveal_beats(
                ctx,  # type: ignore[arg-type]
                guild,  # type: ignore[arg-type]
                header_lines=["## ⚔️ Matchup 1/3", "**Worst superpower:**"],
                beats=[
                    ("Answer A: Infinite soggy socks", "🅰️ **Infinite soggy socks**"),
                    ("Answer B: Magnetic knees", "🅱️ **Magnetic knees**"),
                ],
                use_super=False,
                pending=pending,
            )
        finally:
            await cog._cancel_pending(pending)

        send_idx = next(i for i, (k, _) in enumerate(timeline) if k == "send")
        tts_a_start = next(
            i
            for i, (k, v) in enumerate(timeline)
            if k == "tts_start" and "Infinite soggy socks" in v
        )
        edit_a_idx = next(
            i
            for i, (k, v) in enumerate(timeline)
            if k == "edit" and "Infinite soggy socks" in v
        )
        tts_a_end = next(
            i
            for i, (k, v) in enumerate(timeline)
            if k == "tts_end" and "Infinite soggy socks" in v
        )
        tts_b_start = next(
            i
            for i, (k, v) in enumerate(timeline)
            if k == "tts_start" and "Magnetic knees" in v
        )
        edit_b_idx = next(
            i
            for i, (k, v) in enumerate(timeline)
            if k == "edit" and "Magnetic knees" in v
        )

        # Initial send never spoils either punchline
        self.assertNotIn("Infinite soggy socks", timeline[send_idx][1])
        self.assertNotIn("Magnetic knees", timeline[send_idx][1])

        # Answer A appears strictly AFTER TTS A starts and BEFORE TTS B starts
        self.assertLess(tts_a_start, edit_a_idx)
        self.assertLess(edit_a_idx, tts_a_end)
        self.assertLess(tts_a_end, tts_b_start)
        self.assertNotIn("Magnetic knees", timeline[edit_a_idx][1])

        # Answer B appears strictly AFTER TTS B starts
        self.assertLess(tts_b_start, edit_b_idx)

        self.assertIn("Infinite soggy socks", shown)
        self.assertIn("Magnetic knees", shown)
