"""Offline splash race tests: python -m unittest discover -s tests -p test_splash_timing.py."""

import asyncio
import random
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from friendbot import party


class SplashTimingTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.game = party.Party(None, random.Random(0), None)
        self.game.say = AsyncMock()
        self.game.end_race = AsyncMock()
        self.ctx = SimpleNamespace(channel=SimpleNamespace(id=5), author=SimpleNamespace(id=1))

    def race(self):
        loop = asyncio.get_running_loop()
        race = party.Race((1, 2), {1: "Ada", 2: "Ben"}, loop.create_future(), loop.create_future())
        self.game.races[self.ctx.channel.id] = race
        race.ready.set_result(True)
        return race

    def fake_ui(self, show):
        return patch.multiple(
            party.ui, card=lambda body, *args, **kw: body, show=show,
        )

    async def test_hit_while_signal_send_pending_keeps_winner_without_time(self):
        race = self.race()
        signal_visible = asyncio.Event()
        send_ack = asyncio.Event()

        async def show(*args, **kwargs):
            signal_visible.set()
            await send_ack.wait()

        with self.fake_ui(show), patch.object(party, "close", new_callable=AsyncMock):
            task = asyncio.create_task(self.game.signal(self.ctx, race))
            await asyncio.wait_for(signal_visible.wait(), 1)
            await self.game.take_splash(self.ctx, "hit")
            self.ctx.author.id = 2
            await self.game.take_splash(self.ctx, "hit")  # A later hit must not replace the winner.
            send_ack.set()
            await task
        self.game.end_race.assert_awaited_once_with(
            self.ctx, race, 1, "🏆 **Ada splashes first**. Ben is still dry."
        )

    async def test_normal_hit_uses_acceptance_time_not_waiter_wake_time(self):
        race = self.race()
        waiting = asyncio.Event()
        clock = SimpleNamespace(monotonic=lambda: 6.0)
        original_first_hit = self.game.first_hit

        async def first_hit(*args):
            waiting.set()
            winner = await original_first_hit(*args)
            clock.monotonic = lambda: 9.0
            return winner

        with (
            self.fake_ui(AsyncMock()),
            patch.object(party, "time", clock),
            patch.object(party, "close", new_callable=AsyncMock),
            patch.object(self.game, "first_hit", side_effect=first_hit),
        ):
            task = asyncio.create_task(self.game.signal(self.ctx, race))
            await asyncio.wait_for(waiting.wait(), 1)
            clock.monotonic = lambda: 6.25
            await self.game.take_splash(self.ctx, "hit")
            await task
        self.game.end_race.assert_awaited_once_with(
            self.ctx, race, 1, "🏆 **Ada splashes first** in 0.25 s. Ben is still dry."
        )

    async def test_no_hit_still_reports_miss(self):
        race = self.race()
        with (
            self.fake_ui(AsyncMock()),
            patch.object(party, "close", new_callable=AsyncMock),
            patch.object(party, "HIT_SECONDS", 0.001),
        ):
            await self.game.signal(self.ctx, race)
        self.game.end_race.assert_not_awaited()
        self.game.say.assert_awaited_once_with(self.ctx, party.text.SPLASH_SLEEP)

    async def test_early_hit_still_loses(self):
        race = self.race()

        async def hit_on_wait_prompt(*args):
            await self.game.take_splash(self.ctx, "hit")

        self.game.say.side_effect = hit_on_wait_prompt
        with (
            self.fake_ui(AsyncMock()),
            patch.object(party, "close", new_callable=AsyncMock),
            patch.object(self.game, "signal", new_callable=AsyncMock) as signal,
        ):
            await self.game.run_race(self.ctx, race)
        signal.assert_not_awaited()
        self.game.end_race.assert_awaited_once_with(
            self.ctx, race, 2, "💦 Ada jumps too early and slips. **Ben wins.**"
        )
