from dataclasses import dataclass
from typing import Literal

Kind = Literal["hit", "wrong", "repeat", "defeated"]


@dataclass(frozen=True)
class Chain:
    hp: int
    next_number: int
    last_user: int | None


def apply_count(chain: Chain, user: int, number: int) -> tuple[Chain, Kind, int]:
    if user == chain.last_user:
        return Chain(chain.hp, 1, None), "repeat", 0
    if number != chain.next_number:
        return Chain(chain.hp, 1, None), "wrong", 0
    damage = min(number, chain.hp)
    hp = chain.hp - damage
    kind: Kind = "defeated" if hp == 0 else "hit"
    return Chain(hp, number + 1, user), kind, damage
