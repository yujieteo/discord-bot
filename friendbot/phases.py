import asyncio
from enum import StrEnum


class QuipPhase(StrEnum):
    ANSWERS = "answers"
    VOTES = "votes"
    DONE = "done"


class CasePhase(StrEnum):
    DEFENCE = "defence"
    JURY = "jury"
    CLOSED = "closed"


class SplashPhase(StrEnum):
    READYING = "readying"
    NO_SHOW = "no show"
    RACING = "racing"
    FINISHED = "finished"


def case_phase(defence: asyncio.Future[str], *, closed: bool) -> CasePhase:
    if closed or defence.cancelled():
        return CasePhase.CLOSED
    phase = CasePhase.JURY if defence.done() else CasePhase.DEFENCE
    assert phase is not CasePhase.JURY or defence.result(), "the jury heard a defence"
    assert not closed, "an open case is not closed"
    return phase


def splash_phase(ready: asyncio.Future[bool], hit: asyncio.Future[int]) -> SplashPhase:
    if hit.done():
        return SplashPhase.FINISHED
    if not ready.done():
        return SplashPhase.READYING
    phase = SplashPhase.NO_SHOW if ready.cancelled() else SplashPhase.RACING
    assert not hit.done(), "a race in progress has no hit yet"
    assert ready.done(), "a race past readying has a settled ready"
    return phase
