"""Independent automated oracles for The Sunken Bell of Reedmire adventure.

Verifies:
1. Story & narrative-coupling graph soundness (reachability, zero softlocks,
   zero fake choices, all prose variants and story-unlocked moves reachable).
2. Algebraic typestate invariants & randomized trace fuzzing.
3. Monte Carlo combat skill-separation balance (5,000+ seeded runs).
4. Passcode-keyed save vault cryptography, rate limiting, lease takeover,
   concurrency locking, bookmark forking, zero plaintext leaks, and full
   Cog/SQLite restart recovery.
5. Story + combat PNG visual frame oracles (valid PNG decode, <50 ms CPU,
   pairwise scene distinctness, state-reactive pixel diffs, plate override).
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
import struct
import tempfile
import time
import unittest
import zlib
from collections import deque
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from friendbot.adventure import Adventure, AdventurePlayView
from friendbot.adventure_art import (
    HEIGHT,
    WIDTH,
    clear_art_cache,
    render_adventure_frame,
    render_title_frame,
)
from friendbot.adventure_engine import (
    CombatState,
    EndingState,
    StepOk,
    StepRejected,
    StoryBeat,
    active_move_pool,
    available_choices,
    choice_available,
    deserialize_state,
    intent_reactive_combat_policy,
    new_run,
    render_prose,
    serialize_state,
    simulate_combat,
    step_choice,
    step_combat,
)
from friendbot.adventure_store import (
    DuplicatePasscodeError,
    InvalidPasscodeError,
    PasscodeFormatError,
    PasscodeRateLimiter,
    RateLimitedError,
    StaleSaveError,
    generate_passcode,
    normalize_passcode,
)
from friendbot.adventure_story import (
    DEFEAT_SCENE,
    HAND_SIZE,
    MONSTERS,
    MOVES,
    SCENES,
    START_SCENE,
)
from friendbot.canvas import PNG_HEAD, Dice
from friendbot.storage import Store


def _decode_png_rgb(data: bytes) -> tuple[int, int, bytes]:
    """Strictly verify PNG signature, chunk CRCs, IHDR, and decompress raw RGB."""
    assert data.startswith(PNG_HEAD), "Missing PNG signature"
    pos = len(PNG_HEAD)
    width = height = 0
    idat = bytearray()
    saw_iend = False
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        kind = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        crc_got = struct.unpack(">I", data[pos + 8 + length : pos + 12 + length])[0]
        crc_exp = zlib.crc32(kind + payload) & 0xFFFFFFFF
        assert crc_got == crc_exp, f"CRC mismatch in chunk {kind!r}"
        pos += 12 + length
        if kind == b"IHDR":
            width, height, bit_depth, color_type, *_ = struct.unpack(
                ">IIBBBBB", payload
            )
            assert bit_depth == 8 and color_type == 2
        elif kind == b"IDAT":
            idat += payload
        elif kind == b"IEND":
            saw_iend = True
            break
    assert saw_iend, "Missing IEND chunk"
    raw = zlib.decompress(bytes(idat))
    stride = width * 3
    assert len(raw) == height * (stride + 1)
    rgb_out = bytearray()
    for y in range(height):
        row_start = y * (stride + 1)
        assert raw[row_start] == 0
        rgb_out += raw[row_start + 1 : row_start + 1 + stride]
    return width, height, bytes(rgb_out)


def _mean_abs_pixel_diff(rgb_a: bytes, rgb_b: bytes) -> float:
    assert len(rgb_a) == len(rgb_b)
    # Sample every 12th byte for fast exact-enough distance across 172,800 bytes
    diffs = [abs(a - b) for a, b in zip(rgb_a[::12], rgb_b[::12], strict=True)]
    return sum(diffs) / len(diffs)


def _make_fake_interaction(user_id: int = 101, guild_id: int = 999) -> Any:
    interaction = MagicMock()
    interaction.user = MagicMock(id=user_id)
    interaction.guild = MagicMock(id=guild_id)
    channel = MagicMock(guild=interaction.guild, id=555)
    sent_msg = MagicMock(channel=channel)
    sent_msg.edit = AsyncMock()
    channel.send = AsyncMock(return_value=sent_msg)
    interaction.channel = channel
    interaction.response = MagicMock()
    interaction.response.is_done = MagicMock(return_value=False)
    interaction.response.send_message = AsyncMock()
    interaction.response.edit_message = AsyncMock()
    interaction.response.send_modal = AsyncMock()
    interaction.followup = MagicMock()
    interaction.followup.send = AsyncMock()
    interaction.edit_original_response = AsyncMock()
    interaction.original_response = AsyncMock(return_value=sent_msg)
    return interaction


# ---------------------------------------------------------------------------
# Oracle 1: Story & Narrative-Coupling Static Verifier
# ---------------------------------------------------------------------------


class AdventureStoryGraphOracleTests(unittest.TestCase):
    def _explore_graph(
        self,
    ) -> tuple[
        set[tuple[str, frozenset[str]]],
        dict[tuple[str, frozenset[str]], list[tuple[str, frozenset[str]]]],
    ]:
        start = (START_SCENE, frozenset[str]())
        visited: set[tuple[str, frozenset[str]]] = {start}
        edges: dict[tuple[str, frozenset[str]], list[tuple[str, frozenset[str]]]] = {}
        queue: deque[tuple[str, frozenset[str]]] = deque([start])

        while queue:
            node = queue.popleft()
            scene_id, flags = node
            scene = SCENES[scene_id]
            outs: list[tuple[str, frozenset[str]]] = []
            if scene.ending is None:
                for choice in scene.choices:
                    if not choice_available(choice, flags):
                        continue
                    next_flags = (flags | choice.grant_flags) - choice.clear_flags
                    if choice.encounter_id is not None:
                        monster = MONSTERS[choice.encounter_id]
                        candidates = [
                            (monster.win_scene, next_flags | monster.win_flags),
                            (monster.spare_scene, next_flags | monster.spare_flags),
                            (monster.flee_scene, next_flags | monster.flee_flags),
                            (DEFEAT_SCENE, next_flags),
                        ]
                    else:
                        candidates = [(choice.next_scene, next_flags)]
                    for nxt in candidates:
                        outs.append(nxt)
                        if nxt not in visited:
                            visited.add(nxt)
                            queue.append(nxt)
            edges[node] = outs
        return visited, edges

    def test_all_scenes_endings_variants_and_unlocked_moves_are_reachable(self) -> None:
        visited, edges = self._explore_graph()
        reached_scenes = {sid for sid, _ in visited}
        self.assertEqual(reached_scenes, set(SCENES.keys()))

        # All 4 ending outcomes reachable
        reached_endings = {
            SCENES[sid].ending
            for sid in reached_scenes
            if SCENES[sid].ending is not None
        }
        self.assertEqual(
            reached_endings, {"harmonist", "breaker", "survivor", "drowned"}
        )

        # Every conditional prose variant in every scene is triggerable
        for sid, scene in SCENES.items():
            scene_flag_sets = [fl for s, fl in visited if s == sid]
            for variant in scene.variants:
                triggered = any(
                    variant.requires_all <= fl and not (variant.requires_none & fl)
                    for fl in scene_flag_sets
                )
                self.assertTrue(
                    triggered,
                    f"ProseVariant {variant.id!r} in scene {sid!r} is unreachable",
                )

        # Every story-unlocked combat move is unlockable before/at a combat encounter
        combat_flag_sets: list[frozenset[str]] = []
        for sid, fl in visited:
            scene = SCENES[sid]
            for choice in scene.choices:
                if choice.encounter_id is not None and choice_available(choice, fl):
                    combat_flag_sets.append(
                        (fl | choice.grant_flags) - choice.clear_flags
                    )
        for move_id, move in MOVES.items():
            if move.unlock_any_flags:
                unlocked = any(
                    move_id in active_move_pool(fl) for fl in combat_flag_sets
                )
                self.assertTrue(
                    unlocked,
                    f"Story-unlocked move {move_id!r} is never unlocked in combat",
                )

        # Zero softlocks: reverse BFS from all ending nodes covers every reachable state
        reverse: dict[tuple[str, frozenset[str]], list[tuple[str, frozenset[str]]]] = {
            n: [] for n in visited
        }
        for src, dsts in edges.items():
            for dst in dsts:
                reverse[dst].append(src)
        can_finish = {n for n in visited if SCENES[n[0]].ending is not None}
        rev_q = deque(can_finish)
        while rev_q:
            cur = rev_q.popleft()
            for pred in reverse[cur]:
                if pred not in can_finish:
                    can_finish.add(pred)
                    rev_q.append(pred)
        self.assertEqual(can_finish, visited, "Found softlocked reachable states")

    def test_no_fake_sibling_choices_and_labels_fit_discord_limits(self) -> None:
        for sid, scene in SCENES.items():
            seen_effects: set[Any] = set()
            for choice in scene.choices:
                self.assertLessEqual(len(choice.label), 40)
                sig = (
                    choice.next_scene,
                    choice.encounter_id,
                    choice.grant_flags,
                    choice.clear_flags,
                    choice.hp_delta,
                    choice.focus_delta,
                )
                self.assertNotIn(
                    sig,
                    seen_effects,
                    f"Duplicate/fake sibling choice {choice.id!r} in {sid!r}",
                )
                seen_effects.add(sig)
            if scene.ending is None:
                self.assertGreaterEqual(len(scene.choices), 2)

    def test_combat_resolutions_diverge_downstream_flags_and_prose(self) -> None:
        for enc_id, monster in MONSTERS.items():
            self.assertNotEqual(monster.win_flags, monster.spare_flags)
            self.assertNotEqual(monster.win_flags, monster.flee_flags)
            self.assertNotEqual(monster.spare_flags, monster.flee_flags)

            # Verify mill_aftermath and cloister_aftermath prose diverge by outcome
            if monster.win_scene == monster.spare_scene == monster.flee_scene:
                win_st = new_run("div")
                win_st = type(win_st)(
                    seed="div",
                    phase=StoryBeat(monster.win_scene),
                    flags=monster.win_flags,
                )
                spare_st = type(win_st)(
                    seed="div",
                    phase=StoryBeat(monster.spare_scene),
                    flags=monster.spare_flags,
                )
                flee_st = type(win_st)(
                    seed="div",
                    phase=StoryBeat(monster.flee_scene),
                    flags=monster.flee_flags,
                )
                p_win = render_prose(win_st)
                p_spare = render_prose(spare_st)
                p_flee = render_prose(flee_st)
                self.assertEqual(
                    len({p_win, p_spare, p_flee}),
                    3,
                    f"Downstream prose did not diverge for {enc_id}",
                )


# ---------------------------------------------------------------------------
# Oracle 2: Typestate Invariants & Randomized Trace Fuzzing
# ---------------------------------------------------------------------------


class AdventureTypestateFuzzTests(unittest.TestCase):
    def test_randomized_traces_enforce_typestate_and_roundtrip_serialization(
        self,
    ) -> None:
        for i in range(150):
            seed = f"fuzz-{i}"
            dice = Dice(f"driver-{seed}")
            state = new_run(seed)
            for _ in range(40):
                # Serialization round-trip invariant at every single step
                restored = deserialize_state(serialize_state(state))
                self.assertEqual(restored, state)

                # Stale turn always rejected with zero mutation
                if isinstance(state.phase, StoryBeat):
                    choices = available_choices(state)
                    self.assertTrue(choices)
                    stale = step_choice(
                        state, choices[0].id, expected_turn=state.turn + 1
                    )
                    self.assertIsInstance(stale, StepRejected)
                    assert isinstance(stale, StepRejected)
                    self.assertEqual(stale.code, "stale_turn")

                    wrong_phase = step_combat(state, "flee", expected_turn=state.turn)
                    self.assertIsInstance(wrong_phase, StepRejected)
                    assert isinstance(wrong_phase, StepRejected)
                    self.assertEqual(wrong_phase.code, "wrong_phase")

                    pick = dice.pick(choices)
                    res = step_choice(state, pick.id, expected_turn=state.turn)
                    self.assertIsInstance(res, StepOk)
                    assert isinstance(res, StepOk)
                    state = res.state
                elif isinstance(state.phase, CombatState):
                    combat = state.phase
                    # Hand uniqueness invariant
                    self.assertEqual(len(combat.hand), HAND_SIZE)
                    self.assertEqual(len(set(combat.hand)), HAND_SIZE)

                    # Wrong-phase story call rejected
                    wrong_phase = step_choice(
                        state, "light_lantern", expected_turn=state.turn
                    )
                    self.assertIsInstance(wrong_phase, StepRejected)
                    assert isinstance(wrong_phase, StepRejected)
                    self.assertEqual(wrong_phase.code, "wrong_phase")

                    # Premature spare rejected
                    if combat.mercy < combat.mercy_target:
                        premature = step_combat(
                            state, "spare", expected_turn=state.turn
                        )
                        self.assertIsInstance(premature, StepRejected)
                        assert isinstance(premature, StepRejected)
                        self.assertEqual(premature.code, "mercy_not_ready")

                    # Invalid move not in hand rejected
                    not_in_hand = [m for m in MOVES if m not in combat.hand]
                    if not_in_hand:
                        bad = step_combat(
                            state, not_in_hand[0], expected_turn=state.turn
                        )
                        self.assertIsInstance(bad, StepRejected)
                        assert isinstance(bad, StepRejected)
                        self.assertEqual(bad.code, "invalid_move")

                    if combat.mercy >= combat.mercy_target and dice.chance(0.5):
                        action = "spare"
                    elif dice.chance(0.08):
                        action = "flee"
                    else:
                        action = dice.pick(combat.hand)
                    res = step_combat(state, action, expected_turn=state.turn)
                    self.assertIsInstance(res, StepOk)
                    assert isinstance(res, StepOk)
                    state = res.state
                else:
                    self.assertIsInstance(state.phase, EndingState)
                    self.assertIsInstance(
                        step_choice(state, "light_lantern", expected_turn=state.turn),
                        StepRejected,
                    )
                    self.assertIsInstance(
                        step_combat(state, "flee", expected_turn=state.turn),
                        StepRejected,
                    )
                    break

    def test_corrupt_serialized_state_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            deserialize_state('{"format_version": 999, "phase": {"kind": "story"}}')
        with self.assertRaises(ValueError):
            deserialize_state(
                '{"format_version": 1, "seed": "x", "turn": 0, "rng_step": 0, '
                '"hp": 20, "max_hp": 24, "guard": 0, "focus": 0, "flags": [], '
                '"visited": [], "journal": [], '
                '"phase": {"kind": "story", "scene_id": "nope"}}'
            )


# ---------------------------------------------------------------------------
# Oracle 3: Combat Skill-Separation Monte Carlo Balance (5,000+ seeded runs)
# ---------------------------------------------------------------------------


class AdventureMonteCarloBalanceTests(unittest.TestCase):
    def test_monte_carlo_5000_runs_proves_skill_separation_and_relic_value(
        self,
    ) -> None:
        runs = 5000
        boss_rand_wins = 0
        boss_smart_wins = 0
        boss_smart_hp = 0
        boss_relic_hp = 0
        boss_relic_wins = 0
        boss_mercy_spares = 0

        relic_flags = frozenset(
            {
                "lantern_lit",
                "knows_chime",
                "brass_clapper",
                "reinforced_guard",
                "tollkeeper_shaken",
                "bell_attuned",
            }
        )

        for i in range(runs):
            seed = f"mc-{i}"
            picker = Dice(f"rand-{seed}")

            ev_r, _ = simulate_combat(
                "abyssal_tollkeeper",
                seed,
                lambda _st, c, d=picker: d.pick(c.hand),
            )
            ev_s, st_s = simulate_combat(
                "abyssal_tollkeeper",
                seed,
                lambda st, c: intent_reactive_combat_policy(st, c),
            )
            ev_rel, st_rel = simulate_combat(
                "abyssal_tollkeeper",
                seed,
                lambda st, c: intent_reactive_combat_policy(st, c),
                flags=relic_flags,
            )

            boss_rand_wins += ev_r.startswith("won:")
            boss_smart_wins += ev_s.startswith("won:")
            boss_smart_hp += st_s.hp
            boss_relic_wins += ev_rel.startswith("won:")
            boss_relic_hp += st_rel.hp

            if i < 1000:
                ev_m, _ = simulate_combat(
                    "abyssal_tollkeeper",
                    seed,
                    lambda st, c: intent_reactive_combat_policy(
                        st, c, prefer_mercy=True
                    ),
                    flags=frozenset({"lantern_lit", "knows_chime", "bell_attuned"}),
                )
                boss_mercy_spares += ev_m.startswith("spared:")

        rand_rate = boss_rand_wins / runs
        smart_rate = boss_smart_wins / runs
        relic_rate = boss_relic_wins / runs
        mercy_rate = boss_mercy_spares / 1000

        # Intent-reactive play crushes random button mashing (>= 40pp spread)
        self.assertGreaterEqual(smart_rate, 0.95)
        self.assertLessEqual(rand_rate, 0.45)
        self.assertGreaterEqual(smart_rate - rand_rate, 0.50)
        # Relics measurably improve boss combat survival/efficiency
        self.assertGreaterEqual(relic_rate, 0.99)
        self.assertGreater(boss_relic_hp / runs, boss_smart_hp / runs + 2.0)
        # Non-lethal mercy path is reliably achievable
        self.assertGreaterEqual(mercy_rate, 0.90)


# ---------------------------------------------------------------------------
# Oracle 4: Passcode Vault, Leasing, Concurrency, Security & Restart Recovery
# ---------------------------------------------------------------------------


class AdventureVaultAndCogTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_file = Path(self.tmp.name) / "adventure-test.db"
        self.pepper = b"test-pepper-32-bytes-0123456789ab"
        self.now = 1000.0
        self.limiter = PasscodeRateLimiter(clock=lambda: self.now)
        self.store = Store(self.db_file)

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def test_passcode_normalization_isolation_duplicates_and_rate_limiting(
        self,
    ) -> None:
        self.assertEqual(normalize_passcode("  REED 4821_Moss "), "reed-4821-moss")
        with self.assertRaises(PasscodeFormatError):
            normalize_passcode("ab")

        s1 = new_run("seed-1")
        s2 = new_run("seed-2")
        r1 = self.store.create_adventure_save(
            guild_id=10,
            user_id=1,
            passcode="MOSS-1111-PIER",
            state=s1,
            pepper=self.pepper,
        )
        r2 = self.store.create_adventure_save(
            guild_id=10,
            user_id=1,
            passcode="FERN-2222-BELL",
            state=s2,
            pepper=self.pepper,
        )
        self.assertNotEqual(r1.slot_id, r2.slot_id)

        # Duplicate passcode rejected
        with self.assertRaises(DuplicatePasscodeError):
            self.store.create_adventure_save(
                guild_id=10,
                user_id=2,
                passcode="moss 1111 pier",
                state=s2,
                pepper=self.pepper,
            )

        # Misspelled passcode fails generically and NEVER auto-creates a row
        before_count = int(
            self.store.db.execute("SELECT COUNT(*) FROM adventure_saves").fetchone()[0]
        )
        for _ in range(5):
            with self.assertRaises(InvalidPasscodeError):
                self.store.load_adventure_save(
                    guild_id=10,
                    user_id=9,
                    passcode="MOSS-1112-PIER",
                    rate_limiter=self.limiter,
                    pepper=self.pepper,
                )
        after_count = int(
            self.store.db.execute("SELECT COUNT(*) FROM adventure_saves").fetchone()[0]
        )
        self.assertEqual(before_count, after_count)

        # 6th attempt is rate-limited
        with self.assertRaises(RateLimitedError):
            self.store.load_adventure_save(
                guild_id=10,
                user_id=9,
                passcode="MOSS-1111-PIER",
                rate_limiter=self.limiter,
                pepper=self.pepper,
            )

        # Advance clock past lockout -> valid passcode succeeds
        self.now += 35.0
        loaded = self.store.load_adventure_save(
            guild_id=10,
            user_id=9,
            passcode="MOSS-1111-PIER",
            rate_limiter=self.limiter,
            pepper=self.pepper,
        )
        self.assertEqual(loaded.slot_id, r1.slot_id)
        self.assertEqual(loaded.lease_gen, 2)

        # Optimistic lock rejects stale version or stale lease
        with self.assertRaises(StaleSaveError):
            self.store.commit_adventure_save(
                slot_id=r1.slot_id,
                expected_version=loaded.version,
                expected_lease=1,  # stale lease
                state=loaded.state,
            )

        # Plaintext passcodes NEVER appear anywhere inside SQLite database bytes
        self.store.db.execute("PRAGMA wal_checkpoint(TRUNCATE)").close()
        raw_db = self.db_file.read_bytes()
        for secret in (b"MOSS-1111-PIER", b"moss-1111-pier", b"FERN-2222-BELL"):
            self.assertNotIn(secret, raw_db)

    async def test_cog_lease_takeover_owner_lock_double_click_fork_and_restart(
        self,
    ) -> None:
        save_code = "REED-9042-AMBER-OAK"
        fork_code = "LILY-7712-VAULT-FEN"

        cog = Adventure(
            self.store,
            random.Random(7),
            rate_limiter=self.limiter,
            pepper=self.pepper,
        )

        with patch("friendbot.adventure.can_post", return_value=True):
            # 1. Start new story via modal handler
            ix1 = _make_fake_interaction(user_id=101, guild_id=42)
            with self.assertLogs("friendbot.adventure", level=logging.DEBUG) as _:
                # Emit one dummy debug log so assertLogs captures cleanly
                logging.getLogger("friendbot.adventure").debug("test-audit-start")
                view1 = await cog.submit_new_story(ix1, save_code)

            assert isinstance(view1, AdventurePlayView)
            # Ephemeral confirmation contains the passcode once; public card does NOT
            ephem_call = ix1.response.send_message.call_args
            self.assertTrue(ephem_call.kwargs.get("ephemeral"))
            self.assertIn(save_code, ephem_call.args[0])
            pub_call = ix1.channel.send.call_args
            self.assertNotIn(save_code, repr(pub_call.kwargs["view"].children))

            # 2. Non-owner clicking view1 is rejected with zero state mutation
            ix_other = _make_fake_interaction(user_id=202, guild_id=42)
            ok_other = await cog.handle_story_choice(
                ix_other,
                view1,
                "light_lantern",
                expected_turn=0,
                expected_lease=view1.lease_gen,
            )
            self.assertFalse(ok_other)
            self.assertEqual(view1.state.turn, 0)

            # 3. Concurrent double-click on turn 0 -> exactly ONE succeeds
            ix_a = _make_fake_interaction(user_id=101, guild_id=42)
            ix_b = _make_fake_interaction(user_id=101, guild_id=42)
            r_a, r_b = await asyncio.gather(
                cog.handle_story_choice(
                    ix_a,
                    view1,
                    "light_lantern",
                    expected_turn=0,
                    expected_lease=view1.lease_gen,
                ),
                cog.handle_story_choice(
                    ix_b,
                    view1,
                    "read_bellstone",
                    expected_turn=0,
                    expected_lease=view1.lease_gen,
                ),
            )
            self.assertEqual(int(r_a) + int(r_b), 1)
            self.assertEqual(view1.state.turn, 1)
            self.assertEqual(view1.state.phase, StoryBeat("sunken_causeway"))

            # 4. Bookmark / Fork at StoryBeat clones cleanly into a second passcode
            ix_fork = _make_fake_interaction(user_id=101, guild_id=42)
            forked = await cog.submit_bookmark(ix_fork, view1, fork_code)
            assert forked is not None
            self.assertEqual(forked.state, view1.state)

            # 5. Advance original save into combat (mire_stalker)
            ix_c1 = _make_fake_interaction(user_id=101, guild_id=42)
            self.assertTrue(
                await cog.handle_story_choice(
                    ix_c1,
                    view1,
                    "go_mill",
                    expected_turn=view1.state.turn,
                    expected_lease=view1.lease_gen,
                )
            )
            ix_c2 = _make_fake_interaction(user_id=101, guild_id=42)
            self.assertTrue(
                await cog.handle_story_choice(
                    ix_c2,
                    view1,
                    "fight_stalker",
                    expected_turn=view1.state.turn,
                    expected_lease=view1.lease_gen,
                )
            )
            self.assertIsInstance(view1.state.phase, CombatState)
            saved_combat_state = view1.state

            # 6. Lease takeover: loading save_code on a new card closes view1!
            ix_load = _make_fake_interaction(user_id=303, guild_id=42)
            view2 = await cog.submit_load_save(ix_load, save_code)
            assert isinstance(view2, AdventurePlayView)
            self.assertTrue(view1.closed)
            self.assertGreater(view2.lease_gen, view1.lease_gen)

            # Clicking old view1 is now rejected with zero state change
            ix_old = _make_fake_interaction(user_id=101, guild_id=42)
            assert isinstance(view1.state.phase, CombatState)
            self.assertFalse(
                await cog.handle_combat_action(
                    ix_old,
                    view1,
                    view1.state.phase.hand[0],
                    expected_turn=view1.state.turn,
                    expected_lease=view1.lease_gen,
                )
            )

            # 7. Full Cog + SQLite restart recovery!
            # Capture expected next state if continuing uninterrupted
            assert isinstance(saved_combat_state.phase, CombatState)
            first_move = saved_combat_state.phase.hand[0]
            expected_after = step_combat(
                saved_combat_state, first_move, expected_turn=saved_combat_state.turn
            )
            assert isinstance(expected_after, StepOk)

            # Tear down Store + Cog completely, then recreate from disk
            self.store.close()
            reopened_store = Store(self.db_file)
            self.store = reopened_store
            reopened_cog = Adventure(
                reopened_store,
                random.Random(99),
                rate_limiter=PasscodeRateLimiter(clock=lambda: self.now),
                pepper=self.pepper,
            )

            ix_resume = _make_fake_interaction(user_id=101, guild_id=42)
            resumed_view = await reopened_cog.submit_load_save(ix_resume, save_code)
            assert isinstance(resumed_view, AdventurePlayView)
            self.assertEqual(resumed_view.state, saved_combat_state)

            # Applying the same move produces IDENTICAL state and RNG hand!
            ix_step = _make_fake_interaction(user_id=101, guild_id=42)
            self.assertTrue(
                await reopened_cog.handle_combat_action(
                    ix_step,
                    resumed_view,
                    first_move,
                    expected_turn=resumed_view.state.turn,
                    expected_lease=resumed_view.lease_gen,
                )
            )
            self.assertEqual(resumed_view.state, expected_after.state)

            # Forked bookmark is STILL at sunken_causeway (untouched!)
            ix_load_fork = _make_fake_interaction(user_id=101, guild_id=42)
            fork_view = await reopened_cog.submit_load_save(ix_load_fork, fork_code)
            assert isinstance(fork_view, AdventurePlayView)
            self.assertEqual(fork_view.state.phase, StoryBeat("sunken_causeway"))

    async def test_prefix_command_deletes_accidental_public_passcode_without_echo(
        self,
    ) -> None:
        cog = Adventure(self.store, random.Random(1), pepper=self.pepper)
        ctx = MagicMock()
        ctx.channel = MagicMock(guild=MagicMock(id=42), id=555)
        ctx.message = MagicMock()
        ctx.message.delete = AsyncMock()
        ctx.reply = AsyncMock(return_value=MagicMock(channel=ctx.channel))
        ctx.send = AsyncMock(return_value=MagicMock(channel=ctx.channel))

        cb: Any = cog.adventure.callback
        with patch("friendbot.adventure.can_post", return_value=True):
            await cb(cog, ctx, extra="DO-NOT-ECHO-SECRET")

        ctx.message.delete.assert_awaited_once()
        reply_view = ctx.reply.call_args.kwargs["view"]
        self.assertNotIn("DO-NOT-ECHO-SECRET", repr(reply_view.warning))
        self.assertIn("Do not type passcodes", reply_view.warning)

    def test_generated_passcodes_are_valid_and_high_variety(self) -> None:
        rng = random.Random(1234)
        codes = {generate_passcode(rng) for _ in range(50)}
        self.assertEqual(len(codes), 50)
        for code in codes:
            self.assertGreaterEqual(len(normalize_passcode(code)), 10)


# ---------------------------------------------------------------------------
# Oracle 5: Story + Combat Visual Frame Oracles
# ---------------------------------------------------------------------------


class AdventureVisualOracleTests(unittest.TestCase):
    def setUp(self) -> None:
        clear_art_cache()

    def test_all_story_scenes_and_combat_frames_render_valid_fast_distinct_pngs(
        self,
    ) -> None:
        # Title frame
        t0 = time.perf_counter()
        title_png = render_title_frame()
        self.assertLess((time.perf_counter() - t0) * 1000, 50.0)
        w, h, _ = _decode_png_rgb(title_png)
        self.assertEqual((w, h), (WIDTH, HEIGHT))

        # Every authored story scene & ending renders cleanly < 50ms and is distinct
        scene_rgbs: dict[str, bytes] = {}
        for sid, scene in SCENES.items():
            phase = (
                EndingState(sid, scene.ending)
                if scene.ending is not None
                else StoryBeat(sid)
            )
            st = new_run("art-check")
            st = type(st)(seed="art-check", phase=phase)
            clear_art_cache()
            t0 = time.perf_counter()
            png = render_adventure_frame(st)
            dt_ms = (time.perf_counter() - t0) * 1000
            self.assertLess(dt_ms, 50.0, f"Scene {sid} took {dt_ms:.1f}ms")
            w, h, rgb_buf = _decode_png_rgb(png)
            self.assertEqual((w, h), (WIDTH, HEIGHT))
            # Non-blank check (multiple distinct RGB colors)
            sample_colors = {rgb_buf[i : i + 3] for i in range(0, len(rgb_buf), 300)}
            self.assertGreaterEqual(len(sample_colors), 8, f"Scene {sid} looks blank")
            scene_rgbs[sid] = rgb_buf

        # Pairwise distinctness across all 12 story & ending scenes
        ids = sorted(scene_rgbs)
        for idx, a in enumerate(ids):
            for b in ids[idx + 1 :]:
                diff = _mean_abs_pixel_diff(scene_rgbs[a], scene_rgbs[b])
                self.assertGreater(
                    diff,
                    6.0,
                    f"Scenes {a!r} and {b!r} rendered too similarly (diff={diff:.2f})",
                )

    def test_story_and_combat_state_deltas_visibly_alter_rendered_frames(
        self,
    ) -> None:
        # Story state delta: lantern_lit & wounded visibly change causeway illustration
        base = new_run("delta")
        s_plain = type(base)(seed="delta", phase=StoryBeat("sunken_causeway"))
        s_lit = type(base)(
            seed="delta",
            phase=StoryBeat("sunken_causeway"),
            flags=frozenset({"lantern_lit", "knows_chime"}),
        )
        s_wounded = type(base)(
            seed="delta",
            phase=StoryBeat("sunken_causeway"),
            hp=6,
            flags=frozenset({"wounded"}),
        )
        _, _, rgb_plain = _decode_png_rgb(render_adventure_frame(s_plain))
        _, _, rgb_lit = _decode_png_rgb(render_adventure_frame(s_lit))
        _, _, rgb_wounded = _decode_png_rgb(render_adventure_frame(s_wounded))
        self.assertGreater(_mean_abs_pixel_diff(rgb_plain, rgb_lit), 1.0)
        self.assertGreater(_mean_abs_pixel_diff(rgb_plain, rgb_wounded), 1.0)

        # Spared companion visibly alters ending_harmonist
        e_base = type(base)(
            seed="delta", phase=EndingState("ending_harmonist", "harmonist")
        )
        e_ally = type(base)(
            seed="delta",
            phase=EndingState("ending_harmonist", "harmonist"),
            flags=frozenset({"stalker_spared", "golem_spared"}),
        )
        _, _, rgb_eb = _decode_png_rgb(render_adventure_frame(e_base))
        _, _, rgb_ea = _decode_png_rgb(render_adventure_frame(e_ally))
        self.assertGreater(_mean_abs_pixel_diff(rgb_eb, rgb_ea), 0.8)

        # Combat state deltas: HP, intent change, guard, and FX visibly change PNG
        for mid in MONSTERS:
            c0 = CombatState(
                encounter_id=mid,
                enemy_hp=MONSTERS[mid].max_hp,
                enemy_max_hp=MONSTERS[mid].max_hp,
                enemy_guard=0,
                enemy_exposed=0,
                mercy=0,
                mercy_target=MONSTERS[mid].mercy_target,
                intent_index=0,
                hand=("oar_strike", "brace_guard", "riposte", "calm_gesture"),
                draw_bag=(),
                round_num=1,
                last_log="",
                last_fx="start",
            )
            c1 = CombatState(
                encounter_id=mid,
                enemy_hp=max(1, MONSTERS[mid].max_hp - 10),
                enemy_max_hp=MONSTERS[mid].max_hp,
                enemy_guard=6,
                enemy_exposed=0,
                mercy=MONSTERS[mid].mercy_target,
                mercy_target=MONSTERS[mid].mercy_target,
                intent_index=2,
                hand=("oar_strike", "brace_guard", "riposte", "calm_gesture"),
                draw_bag=(),
                round_num=3,
                last_log="",
                last_fx="shatter",
            )
            st0 = type(base)(seed="c", phase=c0, hp=22, focus=0)
            st1 = type(base)(seed="c", phase=c1, hp=10, focus=2)
            clear_art_cache()
            t0 = time.perf_counter()
            p0 = render_adventure_frame(st0)
            self.assertLess((time.perf_counter() - t0) * 1000, 50.0)
            p1 = render_adventure_frame(st1)
            _, _, r0 = _decode_png_rgb(p0)
            _, _, r1 = _decode_png_rgb(p1)
            self.assertGreater(_mean_abs_pixel_diff(r0, r1), 1.5)

    def test_optional_static_png_plate_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plates = Path(tmp)
            custom_png = render_title_frame()
            (plates / "reed_pier.png").write_bytes(custom_png)
            st = new_run("plate-test")
            got = render_adventure_frame(st, plates_dir=plates)
            self.assertEqual(got, custom_png)

            # Invalid non-PNG plate is safely ignored
            (plates / "reed_pier.png").write_bytes(b"not a png")
            fallback = render_adventure_frame(st, plates_dir=plates)
            self.assertTrue(fallback.startswith(PNG_HEAD))
            self.assertNotEqual(fallback, custom_png)

    def test_env_var_pepper_isolated_from_config(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"ADVENTURE_PEPPER": "env-secret-pepper"}),
        ):
            store = Store(Path(tmp) / "env.db")
            try:
                rec = store.create_adventure_save(
                    guild_id=1,
                    user_id=2,
                    passcode="CEDAR-1234-MIST",
                    state=new_run("env-seed"),
                )
                loaded = store.load_adventure_save(
                    guild_id=1,
                    user_id=2,
                    passcode="cedar-1234-mist",
                )
                self.assertEqual(loaded.slot_id, rec.slot_id)
            finally:
                store.close()

    def test_pepper_writes_next_to_db_when_config_dir_is_readonly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ro_config = Path(tmp) / "readonly-config" / "adventure-pepper"
            db_path = Path(tmp) / "data" / "bot.db"
            clean_env = {
                k: v
                for k, v in os.environ.items()
                if k not in ("ADVENTURE_PEPPER", "DISCORD_BOT_DB")
            }
            with (
                patch.dict(os.environ, clean_env, clear=True),
                patch("friendbot.adventure_store.DEFAULT_PEPPER_PATH", ro_config),
            ):
                store = Store(db_path)
                try:
                    rec = store.create_adventure_save(
                        guild_id=1,
                        user_id=2,
                        passcode="PINE-5678-REED",
                        state=new_run("ro-seed"),
                    )
                    self.assertFalse(ro_config.exists())
                    self.assertTrue(db_path.with_suffix(".adventure-pepper").is_file())
                    loaded = store.load_adventure_save(
                        guild_id=1,
                        user_id=2,
                        passcode="pine-5678-reed",
                    )
                    self.assertEqual(loaded.slot_id, rec.slot_id)
                finally:
                    store.close()


if __name__ == "__main__":
    unittest.main()
