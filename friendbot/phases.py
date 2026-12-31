from enum import StrEnum


class PrioritiesPhase(StrEnum):
    LOBBY = "lobby"
    RANKING = "ranking"
    DISCUSSING = "discussing"
    REVEALING = "revealing"
    ENDED = "ended"
