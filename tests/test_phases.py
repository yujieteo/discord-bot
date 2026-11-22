import asyncio
import unittest

from friendbot.phases import CasePhase, SplashPhase, case_phase, splash_phase


class CasePhaseTests(unittest.IsolatedAsyncioTestCase):
    async def test_case_moves_from_defence_to_jury_to_closed(self) -> None:
        defence: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        assert case_phase(defence, closed=False) is CasePhase.DEFENCE
        defence.set_result("I was asleep.")
        assert case_phase(defence, closed=False) is CasePhase.JURY
        assert case_phase(defence, closed=True) is CasePhase.CLOSED

    async def test_unanswered_case_is_closed(self) -> None:
        defence: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        _ = defence.cancel()
        assert case_phase(defence, closed=False) is CasePhase.CLOSED


class SplashPhaseTests(unittest.IsolatedAsyncioTestCase):
    async def test_race_moves_from_readying_to_racing_to_finished(self) -> None:
        loop = asyncio.get_running_loop()
        ready: asyncio.Future[bool] = loop.create_future()
        hit: asyncio.Future[int] = loop.create_future()
        assert splash_phase(ready, hit) is SplashPhase.READYING
        ready.set_result(True)
        assert splash_phase(ready, hit) is SplashPhase.RACING
        hit.set_result(1)
        assert splash_phase(ready, hit) is SplashPhase.FINISHED

    async def test_friend_who_never_gets_ready_is_a_no_show(self) -> None:
        loop = asyncio.get_running_loop()
        ready: asyncio.Future[bool] = loop.create_future()
        hit: asyncio.Future[int] = loop.create_future()
        _ = ready.cancel()
        assert splash_phase(ready, hit) is SplashPhase.NO_SHOW
