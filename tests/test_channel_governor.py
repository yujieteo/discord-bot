"""Differential oracles, invariant tests, and integration tests for ChannelGovernor."""

from __future__ import annotations

import os
import random
import tempfile
import time
import unittest
from array import array
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

from friendbot import app, fast, slash, ui
from friendbot.channel_governor import (
    DISCORD_EPOCH_MS,
    ChannelGovernor,
    PyGcraTable,
    PyTimingWheel,
    command_cost,
    plan_deletes,
    py_wc_plan_deletes,
)
from friendbot.limits import CAPYSLOP_ONLY, TEXACKERS
from friendbot.storage import Store
from friendbot.storage_tidy import ChannelTidyPolicy
from friendbot.tidy import Tidy


def _snowflake_for_ms(ts_ms: int, seq: int = 1) -> int:
    return ((ts_ms - DISCORD_EPOCH_MS) << 22) | (seq & 0x3FFFFF)


def _fake_channel(
    channel_id: int = CAPYSLOP_ONLY,
    guild_id: int = TEXACKERS,
    *,
    manage_messages: bool = True,
) -> MagicMock:
    guild = SimpleNamespace(id=guild_id, me=SimpleNamespace(id=999))
    ch = MagicMock()
    ch.id = channel_id
    ch.guild = guild
    ch.permissions_for.return_value = SimpleNamespace(
        manage_messages=manage_messages,
        read_message_history=True,
    )
    ch.delete_messages = AsyncMock()
    partial_deletes: dict[int, AsyncMock] = {}

    def _get_partial(mid: int) -> SimpleNamespace:
        fn = partial_deletes.setdefault(mid, AsyncMock())
        return SimpleNamespace(id=mid, delete=fn)

    ch.get_partial_message.side_effect = _get_partial
    ch._partial_deletes = partial_deletes
    return ch


def _fake_msg(
    msg_id: int,
    channel: MagicMock,
    *,
    author_id: int = 42,
    bot: bool = False,
    pinned: bool = False,
    content: str = "",
) -> SimpleNamespace:
    return SimpleNamespace(
        id=msg_id,
        channel=channel,
        guild=channel.guild,
        author=SimpleNamespace(id=author_id, bot=bot),
        pinned=pinned,
        content=content,
    )


class DifferentialKernelOracleTests(unittest.TestCase):
    """Bit-for-bit equivalence: C11 libcapyfast vs pure-Python reference."""

    def test_gcra_table_bit_exact_differential(self) -> None:
        self.assertTrue(fast.is_available())
        rng = random.Random(20261213)
        n = 5000
        ch_ids = array("Q")
        u_ids = array("Q")
        times = array("q")
        costs = array("i")
        t_ns = 10_000_000_000
        for _ in range(n):
            t_ns += rng.randint(0, 600_000_000)
            ch_ids.append(rng.choice((101, 102, 103)))
            u_ids.append(rng.randint(1, 24))
            times.append(t_ns)
            costs.append(rng.choice((1, 1, 2, 4, 6)))

        u_em = 2_000_000_000
        u_cap = 10_000_000_000
        c_em = 500_000_000
        c_cap = 8_000_000_000

        c_tbl = fast.NativeGcraTable(1024)
        p_tbl = PyGcraTable(1024)
        try:
            c_adm, c_ver, c_ret = c_tbl.eval_batch(
                ch_ids, u_ids, times, costs, u_em, u_cap, c_em, c_cap
            )
            p_adm, p_ver, p_ret = p_tbl.eval_batch(
                ch_ids, u_ids, times, costs, u_em, u_cap, c_em, c_cap
            )
            self.assertEqual(c_adm, p_adm)
            self.assertEqual(c_ver, p_ver)
            self.assertEqual(list(c_ret), list(p_ret))
            # Verify meaningful rejection rate occurred under bursty traffic
            self.assertGreater(c_adm, 0)
            self.assertLess(c_adm, n)
        finally:
            c_tbl.close()

    def test_gcra_atomic_channel_rejection_preserves_user_bucket(self) -> None:
        tbl = fast.NativeGcraTable(128)
        try:
            now = 1_000_000_000
            # Exhaust channel bucket via user 1 (channel cap = 2 units)
            rc1, _ = tbl.check_pair(
                10,
                1,
                now,
                2,
                1_000_000_000,
                6_000_000_000,
                1_000_000_000,
                2_000_000_000,
            )
            self.assertEqual(rc1, 0)
            # User 2 is idle but channel is full -> rejected by channel (rc == 2)
            rc2, retry2 = tbl.check_pair(
                10,
                2,
                now,
                1,
                1_000_000_000,
                1_000_000_000,
                1_000_000_000,
                2_000_000_000,
            )
            self.assertEqual(rc2, 2)
            self.assertEqual(retry2, 1_000_000_000)
            # 1s later channel frees 1 unit -> user 2 still has full burst
            rc3, _ = tbl.check_pair(
                10,
                2,
                now + 1_000_000_000,
                1,
                1_000_000_000,
                1_000_000_000,
                1_000_000_000,
                2_000_000_000,
            )
            self.assertEqual(rc3, 0)
        finally:
            tbl.close()

    def test_wc_plan_deletes_bit_exact_and_101_split(self) -> None:
        self.assertTrue(fast.is_available())
        rng = random.Random(42)
        now_ms = int(time.time() * 1000)

        chs = array("Q")
        mids = array("Q")
        fls = array("B")

        # Channel 1: exact 101 recent manage msgs -> 99 + 2 bulk (0 singles)
        for i in range(101):
            chs.append(1)
            mids.append(_snowflake_for_ms(now_ms - 5000 - i, i))
            fls.append(fast.WC_FLAG_CAN_MANAGE | (i & 1))

        # Mix of duplicates, old (>=14d), leased, and no-manage user/bot msgs
        for i in range(400):
            ch = rng.choice((2, 3, 4, 5))
            age_ms = rng.choice(
                (
                    10_000,
                    60_000,
                    14 * 86400 * 1000 - 120_000,  # just inside 14d
                    14 * 86400 * 1000 - 10_000,  # inside 60s skew guard -> single
                    15 * 86400 * 1000,  # >14d -> single
                )
            )
            mid = _snowflake_for_ms(now_ms - age_ms, i + 500)
            fl = rng.choice(
                (
                    0,
                    fast.WC_FLAG_USER_MSG,
                    fast.WC_FLAG_CAN_MANAGE,
                    fast.WC_FLAG_USER_MSG | fast.WC_FLAG_CAN_MANAGE,
                    fast.WC_FLAG_CAN_MANAGE | fast.WC_FLAG_LEASED,
                )
            )
            chs.append(ch)
            mids.append(mid)
            fls.append(fl)
            if i % 9 == 0:
                # Duplicate entry
                chs.append(ch)
                mids.append(mid)
                fls.append(fl)

        with patch.dict(os.environ, {"CAPYSLOP_FAST": "1"}):
            c_ops, c_stats = plan_deletes(chs, mids, fls, now_ms, 100)
        py_ops, py_stats = py_wc_plan_deletes(chs, mids, fls, now_ms, 100)

        self.assertEqual(c_ops, py_ops)
        self.assertEqual(c_stats, py_stats)

        # Verify channel 1 produced exactly two bulk batches: 99 and 2
        ch1_ops = [op for op in c_ops if op[0] == 1]
        self.assertEqual(len(ch1_ops), 2)
        self.assertEqual([op[1] for op in ch1_ops], [1, 1])
        self.assertEqual([len(op[2]) for op in ch1_ops], [99, 2])

    def test_timing_wheel_bit_exact_differential(self) -> None:
        self.assertTrue(fast.is_available())
        rng = random.Random(999)
        t = 10_000
        cw = fast.NativeTimingWheel(128, t)
        pw = PyTimingWheel(128, t)
        active: list[int] = []
        next_mid = 1000
        try:
            for step in range(2500):
                op = rng.randrange(10)
                if op < 5:
                    # Enqueue new or upsert
                    mid = (
                        next_mid
                        if (not active or rng.random() < 0.85)
                        else rng.choice(active)
                    )
                    if mid == next_mid:
                        next_mid += 1
                        active.append(mid)
                    ch = rng.choice((1, 2, 3))
                    exp = t + rng.randint(-5, 900)
                    fl = rng.choice((2, 3, 6))
                    self.assertEqual(
                        cw.enqueue(ch, mid, exp, fl), pw.enqueue(ch, mid, exp, fl)
                    )
                elif op == 5 and active:
                    mid = rng.choice(active)
                    self.assertEqual(cw.cancel(mid), pw.cancel(mid))
                elif op == 6 and active:
                    mid = rng.choice(active)
                    leased = rng.choice((True, False))
                    new_exp = t + rng.randint(1, 200) if not leased else 0
                    self.assertEqual(
                        cw.set_lease(mid, leased=leased, new_expire_sec=new_exp),
                        pw.set_lease(mid, leased=leased, new_expire_sec=new_exp),
                    )
                else:
                    # Advance time (occasionally big jump > 512s)
                    t += rng.choice((0, 1, 2, 5, 25, 600))
                    c_ch, c_m, c_f = cw.advance(t, max_out=512)
                    p_ch, p_m, p_f = pw.advance(t, max_out=512)
                    c_set = sorted(zip(c_ch, c_m, c_f, strict=True))
                    p_set = sorted(zip(p_ch, p_m, p_f, strict=True))
                    self.assertEqual(c_set, p_set)
                    self.assertEqual(len(cw), len(pw))
                if step % 200 == 0:
                    self.assertEqual(len(cw), len(pw))
        finally:
            cw.close()


class ChannelGovernorBehaviorTests(unittest.IsolatedAsyncioTestCase):
    async def test_mshr_dedup_gcra_and_coalesced_notices(self) -> None:
        now_s = [1000.0]
        ch = _fake_channel(CAPYSLOP_ONLY, TEXACKERS)
        bot = SimpleNamespace(
            owner_id=1, get_channel=lambda cid: ch if cid == ch.id else None
        )
        gov = ChannelGovernor(
            bot,
            clock_wall=lambda: now_s[0],
            clock_mono_ns=lambda: int(now_s[0] * 1_000_000_000),
        )
        try:
            # 1. MSHR coalesces duplicate in-flight call
            d1 = gov.admit_call(
                channel=ch, user_id=42, command_name="ask", raw_args="hello"
            )
            self.assertTrue(d1.allowed)
            self.assertEqual(d1.cost, command_cost("ask"))

            d2 = gov.admit_call(
                channel=ch, user_id=42, command_name="ask", raw_args="  HELLO "
            )
            self.assertFalse(d2.allowed)
            self.assertEqual(d2.reason, "mshr_in_flight")
            self.assertTrue(d2.should_notify)

            # Rapid repeat notices are interrupt-coalesced (no spam notices!)
            for _ in range(10):
                dn = gov.admit_call(
                    channel=ch, user_id=42, command_name="ask", raw_args="hello"
                )
                self.assertFalse(dn.allowed)
                self.assertFalse(dn.should_notify)
            self.assertEqual(gov.stats.notices_sent, 1)
            self.assertEqual(gov.stats.notices_coalesced_suppressed, 10)
            gov.finish_call(d1.mshr_key, succeeded=True)

            # 2. Idempotent command suppressed by L1 dedup cache within dedup_window_s
            dm1 = gov.admit_call(channel=ch, user_id=77, command_name="capy")
            self.assertTrue(dm1.allowed)
            gov.finish_call(dm1.mshr_key, succeeded=True)

            dm2 = gov.admit_call(channel=ch, user_id=88, command_name="capy")
            self.assertFalse(dm2.allowed)
            self.assertEqual(dm2.reason, "dedup_cache")

            # 3. Free control commands (?stop, ?skip, ?purge, ?tidy) NEVER blocked
            df = gov.admit_call(channel=ch, user_id=42, command_name="stop")
            self.assertTrue(df.allowed)
            self.assertEqual(df.reason, "free_bypass")
        finally:
            await gov.shutdown()

    async def test_window_eviction_singleton_slots_leases_and_snooping(self) -> None:
        now_s = [1_750_000_000.0]
        ch = _fake_channel(CAPYSLOP_ONLY, TEXACKERS, manage_messages=True)
        bot = SimpleNamespace(
            owner_id=1, get_channel=lambda cid: ch if cid == ch.id else None
        )
        gov = ChannelGovernor(
            bot,
            clock_wall=lambda: now_s[0],
            clock_mono_ns=lambda: int(now_s[0] * 1_000_000_000),
        )
        gov.set_policy(
            ChannelTidyPolicy(
                channel_id=ch.id,
                guild_id=TEXACKERS,
                enabled=True,
                delete_bot_after_s=120,
                delete_user_after_s=10,
                max_live_messages=3,
                coalesce_window_s=2.0,
            )
        )
        try:
            base_ms = int(now_s[0] * 1000)

            # Leased interactive message must NOT be evicted or deleted while leased
            leased_id = _snowflake_for_ms(base_ms, 1)
            gov.track_bot_message(_fake_msg(leased_id, ch), leased=True)

            # Post 5 bot msgs -> oldest 2 evicted immediately to keep <= 3 unleased
            mids = [_snowflake_for_ms(base_ms, i + 2) for i in range(5)]
            for mid in mids:
                gov.track_bot_message(_fake_msg(mid, ch))
            self.assertEqual(gov.stats.msgs_evicted_window, 2)

            # Singleton slot (?menu) replaces prior ?menu immediately
            menu1 = _snowflake_for_ms(base_ms, 20)
            menu2 = _snowflake_for_ms(base_ms, 21)
            gov.track_bot_message(_fake_msg(menu1, ch), slot_key="menu")
            gov.track_bot_message(_fake_msg(menu2, ch), slot_key="menu")
            self.assertGreaterEqual(gov.stats.msgs_evicted_slot, 1)

            # External delete snoop removes mids[0] before flush -> 0 wasted 404s
            self.assertTrue(gov.snoop_external_delete(mids[0]))

            # Flush due evictions -> bulk-deleted in 1 REST call; leased_id untouched
            deleted = await gov.sweep_once(force=True)
            self.assertGreaterEqual(deleted, 2)
            ch.delete_messages.assert_awaited_once()
            deleted_ids = {obj.id for obj in ch.delete_messages.call_args.args[0]}
            self.assertNotIn(leased_id, deleted_ids)
            self.assertNotIn(mids[0], deleted_ids)

            # Even 200s later, leased_id is still protected
            now_s[0] += 200.0
            await gov.sweep_once(force=True)
            all_deleted = {
                obj.id
                for call in ch.delete_messages.call_args_list
                for obj in call.args[0]
            }
            self.assertNotIn(leased_id, all_deleted)

            # Release lease (simulating Card.on_timeout) -> deleted after TTL!
            gov.release_lease(leased_id, ttl_s=10)
            now_s[0] += 15.0
            await gov.sweep_once(force=True)
            # Single message left -> deleted via single-delete path
            self.assertIn(leased_id, ch._partial_deletes)
            ch._partial_deletes[leased_id].assert_awaited_once()
        finally:
            await gov.shutdown()

    async def test_wal_crash_recovery_replays_and_bulk_deletes(self) -> None:
        now_s = [1_750_000_000.0]
        ch = _fake_channel(CAPYSLOP_ONLY, TEXACKERS, manage_messages=True)
        bot = SimpleNamespace(
            owner_id=1, get_channel=lambda cid: ch if cid == ch.id else None
        )

        with tempfile.TemporaryDirectory() as td:
            db_file = Path(td) / "bot.db"
            store1 = Store(db_file)
            gov1 = ChannelGovernor(
                bot,
                store1,
                clock_wall=lambda: now_s[0],
                clock_mono_ns=lambda: int(now_s[0] * 1_000_000_000),
            )
            base_ms = int(now_s[0] * 1000)
            for i in range(25):
                mid = _snowflake_for_ms(base_ms, i + 100)
                gov1.track_bot_message(_fake_msg(mid, ch), ttl_s=30)
            await gov1.shutdown()
            store1.close()

            # Simulate bot restart 60s later
            now_s[0] += 60.0
            store2 = Store(db_file)
            self.assertEqual(store2.gc_count_pending(), 25)
            gov2 = ChannelGovernor(
                bot,
                store2,
                clock_wall=lambda: now_s[0],
                clock_mono_ns=lambda: int(now_s[0] * 1_000_000_000),
            )
            try:
                replayed = gov2.replay_persisted_gc()
                self.assertEqual(replayed, 25)
                deleted = await gov2.sweep_once(force=True)
                self.assertEqual(deleted, 25)
                # All 25 deleted in ONE single bulk-delete REST call!
                self.assertEqual(gov2.stats.rest_delete_calls_actual, 1)
                self.assertEqual(gov2.stats.rest_delete_calls_naive, 25)
                self.assertEqual(gov2.stats.rest_reduction_ratio, 25.0)
                self.assertEqual(store2.gc_count_pending(), 0)
            finally:
                await gov2.shutdown()
                store2.close()

    async def test_no_manage_messages_skips_user_msgs_and_deletes_bot_msgs(
        self,
    ) -> None:
        now_s = [1_750_000_000.0]
        ch = _fake_channel(CAPYSLOP_ONLY, TEXACKERS, manage_messages=False)
        bot = SimpleNamespace(
            owner_id=1, get_channel=lambda cid: ch if cid == ch.id else None
        )
        gov = ChannelGovernor(
            bot,
            clock_wall=lambda: now_s[0],
            clock_mono_ns=lambda: int(now_s[0] * 1_000_000_000),
        )
        gov.set_policy(
            ChannelTidyPolicy(
                channel_id=ch.id,
                guild_id=TEXACKERS,
                enabled=True,
                delete_bot_after_s=180,
                delete_user_after_s=15,
            )
        )
        try:
            base_ms = int(now_s[0] * 1000)
            u_mid = _snowflake_for_ms(base_ms, 1)
            b_mid = _snowflake_for_ms(base_ms, 2)
            self.assertFalse(gov.track_user_message(_fake_msg(u_mid, ch)))
            self.assertTrue(gov.track_bot_message(_fake_msg(b_mid, ch), ttl_s=5))
            now_s[0] += 10.0
            deleted = await gov.sweep_once(force=True)
            self.assertEqual(deleted, 1)
            ch.delete_messages.assert_not_awaited()
            self.assertIn(b_mid, ch._partial_deletes)
            self.assertNotIn(u_mid, ch._partial_deletes)
        finally:
            await gov.shutdown()

    async def test_slash_rejected_call_is_ephemeral_zero_clutter(self) -> None:
        ch = _fake_channel(CAPYSLOP_ONLY, TEXACKERS)
        bot = MagicMock()
        bot.owner_id = 1
        bot.governor = ChannelGovernor(bot)
        bot.governor.set_policy(
            ChannelTidyPolicy(
                channel_id=ch.id,
                guild_id=TEXACKERS,
                enabled=True,
                user_emission_ms=5000,
                user_burst_units=1,
            )
        )
        cog = slash.Slash(
            bot,
            hub=MagicMock(),
            ask=MagicMock(),
            draw=MagicMock(),
            tts=MagicMock(),
            music=MagicMock(),
            gameshow=MagicMock(),
            wordle=MagicMock(),
        )
        try:
            # First call admitted (in-flight or consumes burst)
            d = bot.governor.admit_call(
                channel=ch, user_id=55, command_name="ask", raw_args="x"
            )
            self.assertTrue(d.allowed)
            bot.governor.finish_call(d.mshr_key, succeeded=True)

            # Second immediate call rejected via ephemeral response -> 0 public messages
            ix = MagicMock()
            ix.guild = ch.guild
            ix.channel = ch
            ix.user = SimpleNamespace(id=55)
            ix.command = SimpleNamespace(name="ask")
            ix.namespace = SimpleNamespace(question="y")
            ix.response.send_message = AsyncMock()
            ix.response.defer = AsyncMock()
            runner = AsyncMock()

            await cog._run(ix, runner)
            runner.assert_not_awaited()
            ix.response.defer.assert_not_awaited()
            ix.response.send_message.assert_awaited_once()
            self.assertTrue(ix.response.send_message.call_args.kwargs.get("ephemeral"))
        finally:
            await bot.governor.shutdown()

    async def test_tidy_cog_and_ui_card_lease_lifecycle(self) -> None:
        now_s = [1_750_000_000.0]
        with tempfile.TemporaryDirectory() as td:
            store = Store(Path(td) / "bot.db")
            ch = _fake_channel(CAPYSLOP_ONLY, TEXACKERS)
            bot = app.FriendBot(store)
            # Replace governor with deterministic clock for this test
            await bot.governor.shutdown()
            bot.governor = ChannelGovernor(
                bot,
                store,
                clock_wall=lambda: now_s[0],
                clock_mono_ns=lambda: int(now_s[0] * 1_000_000_000),
            )
            tidy_cog = Tidy(bot, bot.governor)
            try:
                sent_msg = _fake_msg(_snowflake_for_ms(int(now_s[0] * 1000), 9), ch)
                sent_msg.edit = AsyncMock()
                ctx = MagicMock()
                ctx.bot = bot
                ctx.guild = ch.guild
                ctx.channel = ch
                ctx.author = SimpleNamespace(
                    id=77,
                    guild_permissions=SimpleNamespace(
                        manage_messages=True, administrator=False
                    ),
                )
                ctx.reply = AsyncMock(return_value=sent_msg)
                ctx.send = AsyncMock(return_value=sent_msg)

                await tidy_cog.tidy.callback(tidy_cog, ctx, spec="ttl 90 12")
                pol = store.get_channel_tidy_policy(ch.id)
                self.assertIsNotNone(pol)
                assert pol is not None
                self.assertEqual(pol.delete_bot_after_s, 90)
                self.assertEqual(pol.delete_user_after_s, 12)

                # Interactive Card acquires lease on ui.show and releases on on_timeout
                card = ui.card("hello", ui.CAPY, actions=[ui.Action("Refresh", "capy")])
                await ui.show(ctx, card, reply=False)
                self.assertIn(sent_msg.id, bot.governor._leased_ids)
                await card.on_timeout()
                self.assertNotIn(sent_msg.id, bot.governor._leased_ids)
            finally:
                await bot.governor.shutdown()
                store.close()

    async def test_auto_delete_disabled_by_default(self) -> None:
        now_s = [1_750_000_000.0]
        ch = _fake_channel(CAPYSLOP_ONLY, TEXACKERS, manage_messages=True)
        bot = SimpleNamespace(
            owner_id=1, get_channel=lambda cid: ch if cid == ch.id else None
        )
        gov = ChannelGovernor(
            bot,
            clock_wall=lambda: now_s[0],
            clock_mono_ns=lambda: int(now_s[0] * 1_000_000_000),
        )
        try:
            pol = gov.policy_for(ch.id, TEXACKERS)
            self.assertTrue(pol.enabled)
            self.assertEqual(pol.delete_bot_after_s, 0)
            self.assertEqual(pol.delete_user_after_s, 0)
            self.assertEqual(pol.error_delete_after_s, 0)
            self.assertEqual(pol.max_live_messages, 0)

            base_ms = int(now_s[0] * 1000)
            m1 = _fake_msg(_snowflake_for_ms(base_ms, 1), ch, bot=True)
            m2 = _fake_msg(_snowflake_for_ms(base_ms, 2), ch, bot=True)
            m_err = _fake_msg(_snowflake_for_ms(base_ms, 3), ch, bot=True)
            u1 = _fake_msg(_snowflake_for_ms(base_ms, 4), ch, bot=False)
            u2 = _fake_msg(_snowflake_for_ms(base_ms, 5), ch, bot=False)

            self.assertFalse(gov.track_bot_message(m1, slot_key="menu"))
            self.assertFalse(gov.track_bot_message(m2, leased=True, slot_key="menu"))
            self.assertFalse(gov.track_bot_message(m_err, is_error=True))
            self.assertFalse(gov.track_user_message(u1))
            self.assertFalse(gov.track_user_message(u2, immediate=True))
            self.assertEqual(len(gov.wheel), 0)

            now_s[0] += 3600.0
            deleted = await gov.sweep_once(force=True)
            self.assertEqual(deleted, 0)
            ch.delete_messages.assert_not_awaited()
            self.assertEqual(ch._partial_deletes, {})

            # If a leased message existed before auto-delete was turned off,
            # releasing its lease cancels deletion rather than deleting at 0s.
            gov.set_policy(
                ChannelTidyPolicy(
                    channel_id=ch.id,
                    guild_id=TEXACKERS,
                    enabled=True,
                    delete_bot_after_s=60,
                )
            )
            leased_msg = _fake_msg(_snowflake_for_ms(base_ms, 6), ch, bot=True)
            self.assertTrue(gov.track_bot_message(leased_msg, leased=True))
            gov.set_policy(
                ChannelTidyPolicy(
                    channel_id=ch.id,
                    guild_id=TEXACKERS,
                    enabled=True,
                    delete_bot_after_s=0,
                )
            )
            self.assertTrue(gov.release_lease(leased_msg.id))
            now_s[0] += 3600.0
            self.assertEqual(await gov.sweep_once(force=True), 0)
            self.assertEqual(ch._partial_deletes, {})
        finally:
            await gov.shutdown()

    async def test_non_card_view_not_leased_and_max_lease_safety_expiry(self) -> None:
        import discord

        now_s = [1_750_000_000.0]
        ch = _fake_channel(CAPYSLOP_ONLY, TEXACKERS, manage_messages=True)
        with tempfile.TemporaryDirectory() as td:
            store = Store(Path(td) / "lease_safety.db")
            bot = app.FriendBot(store)
            bot.governor = ChannelGovernor(
                bot,
                store,
                max_lease_s=120,
                clock_wall=lambda: now_s[0],
                clock_mono_ns=lambda: int(now_s[0] * 1_000_000_000),
            )
            bot.get_channel = lambda cid: ch if cid == ch.id else None  # type: ignore[method-assign]
            try:
                bot.governor.set_policy(
                    ChannelTidyPolicy(
                        channel_id=ch.id,
                        guild_id=TEXACKERS,
                        enabled=True,
                        delete_bot_after_s=30,
                    )
                )
                base_ms = int(now_s[0] * 1000)
                plain_msg = _fake_msg(_snowflake_for_ms(base_ms, 10), ch, bot=True)
                card_msg = _fake_msg(_snowflake_for_ms(base_ms, 11), ch, bot=True)
                msgs = [plain_msg, card_msg]
                ctx: Any = SimpleNamespace(
                    channel=ch,
                    guild=ch.guild,
                    author=SimpleNamespace(id=42),
                    send=AsyncMock(side_effect=msgs),
                    reply=AsyncMock(side_effect=msgs),
                )
                bot._attach_ctx_tracking(ctx)

                # Non-ui.Card discord.ui.View must NOT acquire a governor lease
                plain_view = discord.ui.View(timeout=60.0)
                await ctx.send("game board", view=plain_view)
                self.assertNotIn(plain_msg.id, bot.governor._leased_ids)
                plain_view.stop()

                # ui.Card with timeout acquires a lease
                card = ui.card("hello", ui.CAPY, actions=[ui.Action("Refresh", "capy")])
                await ctx.send(view=card)
                self.assertIn(card_msg.id, bot.governor._leased_ids)

                # Even if on_timeout never runs, max_lease_s expires the lease safely
                now_s[0] += 121.0
                await bot.governor.sweep_once(force=True)
                self.assertNotIn(card_msg.id, bot.governor._leased_ids)
                # After normal delete_bot_after_s elapses, the message is swept
                now_s[0] += 35.0
                deleted = await bot.governor.sweep_once(force=True)
                self.assertGreaterEqual(deleted, 1)

                # _can_manage_cache respects TTL expiration
                self.assertTrue(bot.governor.channel_can_manage(ch))
                ch.permissions_for.return_value = SimpleNamespace(
                    manage_messages=False, read_message_history=True
                )
                # Still cached before TTL expires
                self.assertTrue(bot.governor.channel_can_manage(ch))
                # Expired after 301s -> re-checks permissions
                now_s[0] += 301.0
                self.assertFalse(bot.governor.channel_can_manage(ch))
            finally:
                await bot.governor.shutdown()
                store.close()


if __name__ == "__main__":
    unittest.main()
