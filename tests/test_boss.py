from friendbot.bossrules import Chain, apply_count


def run(chain: Chain, counts: list[tuple[int, int]]) -> tuple[Chain, list[str], int]:
    kinds: list[str] = []
    total = 0
    for user, number in counts:
        chain, kind, damage = apply_count(chain, user, number)
        kinds.append(kind)
        total += damage
    return chain, kinds, total


def test_spec_example_deals_six_damage() -> None:
    chain, kinds, total = run(Chain(100, 1, None), [(1, 1), (2, 2), (1, 3)])
    assert kinds == ["hit", "hit", "hit"]
    assert total == 6
    assert chain == Chain(94, 4, 1)


def test_wrong_number_resets_and_keeps_damage() -> None:
    chain, kinds, total = run(Chain(100, 1, None), [(1, 1), (2, 2), (1, 9)])
    assert kinds == ["hit", "hit", "wrong"]
    assert total == 3
    assert chain == Chain(97, 1, None)


def test_same_friend_twice_breaks_chain() -> None:
    chain, kinds, total = run(Chain(100, 1, None), [(1, 1), (1, 2)])
    assert kinds == ["hit", "repeat"]
    assert total == 1
    assert chain == Chain(99, 1, None)


def test_anyone_can_restart_at_one_after_break() -> None:
    chain, kinds, _ = run(Chain(100, 1, None), [(1, 1), (1, 2), (1, 1), (2, 2)])
    assert kinds == ["hit", "repeat", "hit", "hit"]
    assert chain.next_number == 3


def test_defeat_caps_damage_at_remaining_hp() -> None:
    chain, kinds, total = run(Chain(4, 1, None), [(1, 1), (2, 2), (1, 3)])
    assert kinds == ["hit", "hit", "defeated"]
    assert total == 4
    assert chain.hp == 0
