import random

from friendbot.duels import (
    Attack,
    attack_line,
    rivalry_line,
    simulate_fight,
    split_lines,
)
from friendbot.storage import Rivalry


def test_fight_rules_over_many_seeds() -> None:
    for seed in range(200):
        fight = simulate_fight(random.Random(seed))
        hp = [100, 100]
        for index, attack in enumerate(fight.attacks):
            assert 0 <= attack.damage <= 20
            if index:
                assert attack.attacker != fight.attacks[index - 1].attacker
            target = 1 - attack.attacker
            hp[target] -= attack.damage
            assert attack.hp_after == max(0, hp[target])
        assert fight.attacks[-1].hp_after == 0
        assert all(a.hp_after > 0 for a in fight.attacks[:-1])
        assert fight.winner == fight.attacks[-1].attacker


def test_fight_is_reproducible() -> None:
    assert simulate_fight(random.Random(5)) == simulate_fight(random.Random(5))


def test_first_attacker_is_random() -> None:
    firsts = {simulate_fight(random.Random(s)).attacks[0].attacker for s in range(50)}
    assert firsts == {0, 1}


def test_attack_lines() -> None:
    names = ("Sam", "Alex")
    assert (
        attack_line(Attack(0, 14, 86), names)
        == "Sam hits Alex for 14 damage. Alex has 86 HP."
    )
    assert attack_line(Attack(1, 0, 86), names) == "Alex misses Sam. Sam has 86 HP."


def test_rivalry_line() -> None:
    line = rivalry_line("Sam", "Alex", Rivalry(2, 3, 1, last_won=True))
    assert line == "Rivalry: Sam 3 - 1 Alex. Latest: Sam won."


def test_split_lines_respects_limit() -> None:
    lines = ["x" * 99] * 50
    chunks = split_lines(lines, 2000)
    assert len(chunks) == 3
    assert all(len(c) <= 2000 for c in chunks)
    assert "\n".join(chunks) == "\n".join(lines)
    assert split_lines(["a", "b"]) == ["a\nb"]
