"""Conservation, fuzzing, Monte Carlo balance, and Discord UI tests for `?samsara`."""

from __future__ import annotations

import asyncio
import random
import statistics
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import discord

from friendbot import help as help_mod
from friendbot import samsara_engine as se
from friendbot import samsara_text as st
from friendbot.limits import CAPYSLOP_ONLY, TEXACKERS
from friendbot.samsara import NameCapyModal, Samsara, SamsaraMissionView
from friendbot.storage import Store


def _assert_conservation(tc: unittest.TestCase, world: se.SamsaraWorld) -> None:
    tc.assertEqual(len(world.agents), se.POPULATION)
    counts = world.tier_counts()
    expected = tuple(t.capacity for t in se.TIERS)
    tc.assertEqual(counts, expected)
    seen_names: set[str] = set()
    by_owner: dict[int, int] = {}
    for idx, agent in enumerate(world.agents):
        tc.assertEqual(agent.capy_id, idx)
        tc.assertGreaterEqual(agent.karma, 0.0)
        tc.assertLessEqual(agent.karma, 100.0)
        if agent.name is not None or agent.owner_id is not None:
            tc.assertIsNotNone(agent.name)
            tc.assertIsNotNone(agent.owner_id)
            assert agent.name is not None and agent.owner_id is not None
            key = agent.name.casefold()
            tc.assertNotIn(key, seen_names)
            seen_names.add(key)
            by_owner[agent.owner_id] = by_owner.get(agent.owner_id, 0) + 1
    for count in by_owner.values():
        tc.assertLessEqual(count, se.MAX_USER_NAMED)


class SamsaraEngineInvariantTests(unittest.TestCase):
    def test_hierarchy_tree_sums_to_6767(self) -> None:
        self.assertEqual(sum(t.capacity for t in se.TIERS), 6767)
        self.assertEqual([t.capacity for t in se.TIERS], [1, 6, 7, 67, 76, 676, 5934])

    def test_reverse_seniority_fills_empty_seats_from_unranked_first(self) -> None:
        rng = random.Random(1234)
        world = se.new_world(1, 1_700_000_000, rng)
        # Boost one specific unranked capybara to maximum buoyancy and give
        # every ranked capybara modest karma so our star is unmistakably #1.
        for a in world.agents:
            a.karma = 40.0
        star = world.agents[6000]
        self.assertEqual(star.tier, 6)
        star.karma = 99.5
        star.name = "Gorb"
        star.owner_id = 42
        # Force the current Messiah to be heavy so the 0.67 throne vacates.
        world.messiah().karma = 5.0

        # Ensure star itself is not among the 676 escaped by retrying a seed if needed.
        for seed in range(100):
            w_copy = se.SamsaraWorld.from_blob(world.to_blob())
            r = random.Random(seed)
            rep = se.step_epoch(w_copy, r)
            if w_copy.agents[6000].name == "Gorb":
                self.assertEqual(w_copy.agents[6000].tier, 0)
                self.assertEqual(w_copy.messiah().capy_id, 6000)
                self.assertTrue(
                    any(
                        ev.kind == "supreme_command" and ev.capy_id == 6000
                        for ev in rep.events
                    )
                )
                _assert_conservation(self, w_copy)
                return
        self.fail("Expected high-buoyancy unranked star to survive in at least 1 seed")

    def test_named_capybaras_always_attend_owner_missions_and_have_unnamed(
        self,
    ) -> None:
        rng = random.Random(77)
        now = 1_700_000_000
        world = se.new_world(1, now, rng)
        # Bind 10 capybaras to user 99.
        owned_ids: set[int] = set()
        for idx in range(10):
            cid = 1000 + idx
            out = se.name_capybara(world, 99, cid, f"Pious{idx}")
            self.assertTrue(out.ok)
            owned_ids.add(cid)

        res = se.run_mission(world, 99, now, rng)
        self.assertIsInstance(res, se.MissionResult)
        assert isinstance(res, se.MissionResult)
        self.assertEqual(res.own_named_count, 10)
        self.assertGreaterEqual(res.unnamed_count, 1)
        self.assertGreaterEqual(res.size, 11)
        self.assertLessEqual(res.size, se.MAX_MISSION_SIZE)
        self.assertGreaterEqual(len(res.candidates), 1)
        self.assertLess(res.clarity_mult, 1.0)

        # Cooldown strictly blocks within 67 seconds.
        blocked = se.run_mission(world, 99, now + 66, rng)
        self.assertIsInstance(blocked, se.CooldownBlocked)
        assert isinstance(blocked, se.CooldownBlocked)
        self.assertEqual(blocked.retry_after, 1)

        # Exactly at +67 seconds succeeds.
        ok2 = se.run_mission(world, 99, now + 67, rng)
        self.assertIsInstance(ok2, se.MissionResult)

    def test_max_user_named_cap_releases_oldest_cleanly(self) -> None:
        rng = random.Random(99)
        world = se.new_world(1, 1_700_000_000, rng)
        for i in range(se.MAX_USER_NAMED):
            out = se.name_capybara(world, 7, 2000 + i, f"Flock{i}")
            self.assertTrue(out.ok)
            self.assertIsNone(out.released_name)
        extra = se.name_capybara(world, 7, 3000, "OverflowStar")
        self.assertTrue(extra.ok)
        self.assertIsNotNone(extra.released_name)
        self.assertEqual(len(world.owned_by(7)), se.MAX_USER_NAMED)
        _assert_conservation(self, world)

    def test_10000_randomized_fuzz_actions_and_restart_replay_equivalence(
        self,
    ) -> None:
        rng = random.Random(676767)
        now = 1_700_000_000
        world = se.new_world(5, now, rng)
        name_seq = 0
        actions = 10_500

        for step in range(actions):
            now += rng.choice((1, 5, 17, 67, 180, 900))
            uid = rng.randint(1, 20)
            op = rng.random()
            if op < 0.72:
                res = se.run_mission(world, uid, now, rng)
                if isinstance(res, se.MissionResult):
                    self.assertGreaterEqual(res.size, se.MIN_MISSION_SIZE)
                    self.assertLessEqual(res.size, se.MAX_MISSION_SIZE)
                    self.assertGreaterEqual(res.unnamed_count, 1)
                    self.assertGreaterEqual(res.hcs, 1)
                    if res.candidates and rng.random() < 0.35:
                        cand = rng.choice(res.candidates)
                        name_seq += 1
                        se.name_capybara(world, uid, cand.capy_id, f"Cap{name_seq}")
            elif op < 0.85:
                owned = world.owned_by(uid)
                if owned:
                    se.release_capybara(world, uid, rng.choice(owned).capy_id)
            else:
                se.reconcile_epochs(world, now, rng)

            # Periodically verify conservation and bit-for-bit restart replay.
            if step % 1500 == 0:
                _assert_conservation(self, world)
                snap = world.to_blob()
                restored = se.SamsaraWorld.from_blob(snap)
                r1 = random.Random(step + 1)
                r2 = random.Random(step + 1)
                out1 = se.run_mission(world, 999, now + 67, r1)
                out2 = se.run_mission(restored, 999, now + 67, r2)
                self.assertEqual(out1, out2)
                self.assertEqual(world.to_blob(), restored.to_blob())

        _assert_conservation(self, world)

    def test_30_day_monte_carlo_balance_oracle(self) -> None:
        """Verify anti-spam balance, strategic edge, and lively Messiah turnover."""
        rng = random.Random(6767)
        now = 1_700_000_000
        world = se.new_world(1, now, rng)
        epochs = int(30 * 24 * 60 / 67)
        hcs_by_user: dict[int, list[int]] = {1: [], 2: [], 3: [], 4: []}
        messiah_epochs: dict[int, int] = {1: 0, 2: 0, 3: 0, 4: 0}
        messiah_changes = 0
        named_messiahs = 0
        raw_sizes: list[int] = []
        seq = 0

        for ep_idx in range(epochs):
            ep_start = now + ep_idx * se.EPOCH_SECONDS
            reports = se.reconcile_epochs(world, ep_start, rng)
            for rep in reports:
                if (
                    rep.previous_messiah is not None
                    and rep.previous_messiah[0] != rep.new_messiah[0]
                ):
                    messiah_changes += 1
                    if rep.new_messiah[1] is not None:
                        named_messiahs += 1

            m = world.messiah()
            if m.owner_id in messiah_epochs:
                messiah_epochs[m.owner_id] += 1

            hour = (ep_idx * 67 // 60) % 24
            calls: list[tuple[int, int]] = []
            if rng.random() < 0.18:
                calls.append((ep_start + rng.randint(10, 3900), 1))
            if hour in (20, 21):
                for k in range(6):
                    calls.append((ep_start + 100 + k * 500, 2))
            if hour in (18, 19, 20, 21):
                for k in range(25):
                    calls.append((ep_start + 10 + k * 70, 3))
            if hour in (10, 14, 19, 22):
                for k in range(3):
                    calls.append((ep_start + 100 + k * 1000, 4))
            calls.sort()

            for t, uid in calls:
                res = se.run_mission(world, uid, t, rng)
                if isinstance(res, se.CooldownBlocked):
                    continue
                hcs_by_user[uid].append(res.hcs)
                if uid in (1, 4):
                    raw_sizes.append(res.size)
                if not res.candidates:
                    continue
                if uid == 1 and res.own_named_count < 5:
                    seq += 1
                    se.name_capybara(
                        world, uid, rng.choice(res.candidates).capy_id, f"C{seq}"
                    )
                elif uid == 2 and res.own_named_count < 9:
                    seq += 1
                    c = min(res.candidates, key=lambda x: x.tier)
                    se.name_capybara(world, uid, c.capy_id, f"B{seq}")
                elif uid == 3:
                    seq += 1
                    se.name_capybara(world, uid, res.candidates[0].capy_id, f"G{seq}")
                elif uid == 4 and res.own_named_count < 7:
                    stars = [
                        c
                        for c in res.candidates
                        if c.tier <= 2 or (c.tier == 6 and c.karma >= 62.0)
                    ]
                    if stars:
                        seq += 1
                        best = max(
                            stars,
                            key=lambda x: (
                                1000 - x.tier * 100 if x.tier <= 2 else x.karma
                            ),
                        )
                        se.name_capybara(world, uid, best.capy_id, f"S{seq}")

        # (a) 67s Blind Grinder must NOT beat Strategic Namer on mean or peak HCS.
        self.assertGreater(
            statistics.mean(hcs_by_user[4]), statistics.mean(hcs_by_user[3])
        )
        self.assertGreater(max(hcs_by_user[4]), max(hcs_by_user[3]))
        # (b) Strategic Namer earns more Messiah epochs than Bursty.
        self.assertGreater(messiah_epochs[4], messiah_epochs[2])
        # (c) Lively Messiah turnover (1.5-12/day) and named ascensions.
        self.assertGreaterEqual(messiah_changes / 30.0, 1.5)
        self.assertLessEqual(messiah_changes / 30.0, 12.0)
        self.assertGreaterEqual(named_messiahs, 3)
        # (d) Dramatic heavy-tailed mission sizes.
        raw_sizes.sort()
        self.assertLessEqual(raw_sizes[len(raw_sizes) // 2], 80)
        self.assertGreaterEqual(raw_sizes[-1], 500)


class SamsaraCogAndUiTests(unittest.IsolatedAsyncioTestCase):
    async def test_cog_mission_naming_modal_leaderboard_and_decree(self) -> None:
        store = Store(":memory:")
        self.addCleanup(store.close)
        clock_now = [1_700_000_000]
        bot = MagicMock()
        guild = SimpleNamespace(
            id=TEXACKERS,
            name="Texackers",
            get_member=lambda uid: SimpleNamespace(display_name=f"User{uid}"),
        )
        channel = SimpleNamespace(id=CAPYSLOP_ONLY, guild=guild, send=AsyncMock())
        bot.get_guild = MagicMock(return_value=guild)
        bot.get_channel = MagicMock(return_value=channel)

        cog = Samsara(bot, store, random.Random(67), clock=lambda: clock_now[0])
        user = SimpleNamespace(id=101, display_name="Alice")

        view, reports = await cog._dispatch_mission(
            guild=guild, channel_id=CAPYSLOP_ONLY, user=user
        )
        self.assertEqual(reports, ())
        self.assertIsInstance(view, SamsaraMissionView)
        assert isinstance(view, SamsaraMissionView)
        self.assertGreaterEqual(len(view.result.candidates), 1)

        # Verify Discord hard API limits on candidate options & modal.
        for cand in view.result.candidates:
            label, desc = st.format_candidate_option(cand)
            self.assertLessEqual(len(label), 100)
            self.assertLessEqual(len(desc), 100)
        modal = NameCapyModal(view, view.result.candidates[0])
        self.assertLessEqual(len(modal.title), 45)
        self.assertLessEqual(len(modal.name_input.label), 45)

        # Wrong user cannot name.
        wrong_inter = MagicMock()
        wrong_inter.user = SimpleNamespace(id=999, display_name="Mallory")
        wrong_inter.response = SimpleNamespace(
            send_message=AsyncMock(), edit_message=AsyncMock()
        )
        await view.handle_name_submit(
            wrong_inter, view.result.candidates[0].capy_id, "Stolen"
        )
        wrong_inter.response.send_message.assert_awaited_once()
        self.assertFalse(view.offer.resolved)

        # Caller names candidate cleanly.
        ok_inter = MagicMock()
        ok_inter.user = user
        ok_inter.response = SimpleNamespace(
            send_message=AsyncMock(), edit_message=AsyncMock()
        )
        target_cid = view.result.candidates[0].capy_id
        await view.handle_name_submit(ok_inter, target_cid, "Saint Gorb")
        ok_inter.response.edit_message.assert_awaited_once()
        self.assertTrue(view.offer.resolved)
        self.assertIn("Saint Gorb", view.naming_note)

        # Double-submit on the same mission is rejected.
        dup = await cog.commit_naming(
            guild_id=TEXACKERS,
            user_id=101,
            mission_id=view.offer.mission_id,
            capy_id=target_cid,
            raw_name="Saint Gorb II",
        )
        self.assertFalse(dup.ok)

        # Cooldown blocks immediate second mission.
        clock_now[0] += 10
        cd_view, _ = await cog._dispatch_mission(
            guild=guild, channel_id=CAPYSLOP_ONLY, user=user
        )
        self.assertNotIsInstance(cd_view, SamsaraMissionView)

        # Inspection cards render cleanly and within 4,000 chars.
        for mode in ("board", "tree", "flock", "chronicle"):
            body, _ = await cog._render_inspection_text(
                guild, TEXACKERS, 101, "Alice", mode
            )
            self.assertGreater(len(body), 20)
            self.assertLessEqual(len(body), 4000)

        # Advance by 67 minutes and verify the wave reconciles silently without posting.
        prev_epoch = cog._load_or_init_world(TEXACKERS, clock_now[0]).epoch
        clock_now[0] += se.EPOCH_SECONDS
        fake_text_ch = MagicMock(spec=discord.TextChannel)
        fake_text_ch.id = CAPYSLOP_ONLY
        fake_text_ch.guild = guild
        fake_text_ch.send = AsyncMock()
        bot.get_channel = MagicMock(return_value=fake_text_ch)

        reconciled = await cog.poll_nirvana_waves()
        self.assertEqual(reconciled, 1)
        fake_text_ch.send.assert_not_awaited()
        rec = store.load_samsara_guild(TEXACKERS)
        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertEqual(rec.epoch, prev_epoch + 1)

        # Retired from live help topics and recorded in RETIRED_COMMANDS.
        from friendbot import app as app_mod

        self.assertNotIn("samsara", help_mod.TOPICS["🎲 Games"])
        self.assertIn("samsara", app_mod.RETIRED_COMMANDS)
        await asyncio.sleep(0)
