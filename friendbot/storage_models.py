from dataclasses import dataclass

from friendbot.caprules import level as level_of_xp


@dataclass(frozen=True, slots=True)
class Award:
    name: str
    sender: int
    given_on: str


@dataclass(frozen=True, slots=True)
class CapyState:
    hp: int
    wish: str
    xp: int
    wake: int | None

    @property
    def level(self) -> int:
        return level_of_xp(self.xp)


@dataclass(frozen=True, slots=True)
class CapyEvent:
    user_id: int
    kind: str
    text: str
    hp: int
    score: int | None = None


@dataclass(frozen=True, slots=True)
class MuseumGift:
    user_id: int
    text: str
    score: int
    hp: int
    at: int


@dataclass(frozen=True, slots=True)
class Dream:
    wake: int
    at: int
    text: str


@dataclass(frozen=True, slots=True)
class AuraTitle:
    user_id: int
    title: str
    score: int
    description: str
    at: int
