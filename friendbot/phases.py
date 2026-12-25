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


class HanabiPhase(StrEnum):
    LOBBY = "lobby"
    PLAYING = "playing"
    ENDED = "ended"


class PrioritiesPhase(StrEnum):
    LOBBY = "lobby"
    RANKING = "ranking"
    DISCUSSING = "discussing"
    REVEALING = "revealing"
    ENDED = "ended"


def case_phase(defence: asyncio.Future[str], *, closed: bool) -> CasePhase:
    if closed or defence.cancelled():
        return CasePhase.CLOSED
    return CasePhase.JURY if defence.done() else CasePhase.DEFENCE


def splash_phase(ready: asyncio.Future[bool], hit: asyncio.Future[int]) -> SplashPhase:
    if hit.done():
        return SplashPhase.FINISHED
    if not ready.done():
        return SplashPhase.READYING
    return SplashPhase.NO_SHOW if ready.cancelled() else SplashPhase.RACING
