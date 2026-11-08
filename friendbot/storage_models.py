from dataclasses import dataclass

from friendbot.caprules import level as level_of_xp


@dataclass(frozen=True)
class Award:
    name: str
    sender: int
    given_on: str


@dataclass(frozen=True)
class Friend:
    gifts: list[str]
    faints: int
    favourite: str | None


@dataclass(frozen=True)
class CapyState:
    hp: int
    wish: str
    xp: int
    wake: int | None

    @property
    def level(self) -> int:
        number = level_of_xp(self.xp)
        assert number >= 1, "levels start at one"
        assert number == level_of_xp(self.xp), "level depends only on xp"
        return number


@dataclass(frozen=True)
class CapyEvent:
    user_id: int
    kind: str
    text: str
    hp: int
    score: int | None = None


@dataclass(frozen=True)
class MuseumGift:
    user_id: int
    text: str
    score: int
    hp: int
    at: int


@dataclass(frozen=True)
class Dream:
    wake: int
    at: int
    text: str


@dataclass(frozen=True)
class AuraTitle:
    user_id: int
    title: str
    score: int
    description: str
    at: int
