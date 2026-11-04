import asyncio
import random

from friendbot.duels import (
    Attack,
    Fight,
    attack_line,
    build_frames,
    hp_after,
    play_frames,
    render_frame,
    rivalry_line,
    simulate_fight,
)
from friendbot.storage import Rivalry

NAMES = ("Sam", "Alex")
FIGHT = Fight(
    [Attack(0, 14, 86), Attack(1, 0, 100), Attack(0, 20, 66), Attack(1, 20, 80)],
    1,
)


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
    assert attack_line(Attack(0, 14, 86), NAMES) == "⚔️ Sam hits Alex for 14 damage."
    assert attack_line(Attack(1, 0, 86), NAMES) == "💨 Alex misses Sam."


def test_rivalry_line() -> None:
    line = rivalry_line("Sam", "Alex", Rivalry(2, 3, 1, last_won=True))
    assert line == "Rivalry: Sam 3 - 1 Alex."


def test_hp_after() -> None:
    assert hp_after(FIGHT, 0) == (100, 100)
    assert hp_after(FIGHT, 1) == (100, 86)
    assert hp_after(FIGHT, 3) == (100, 66)
    assert hp_after(FIGHT, 4) == (80, 66)


def test_first_frame_shows_full_bars() -> None:
    frame = render_frame(FIGHT, NAMES, 0)
    assert frame.splitlines() == [
        "Sam ❤️ ██████████ 100/100",
        "Alex ❤️ ██████████ 100/100",
        "⚔️ The duel begins!",
    ]


def test_middle_frame_bolds_latest_and_keeps_two_before() -> None:
    lines = render_frame(FIGHT, NAMES, 3).splitlines()
    assert lines[2:] == [
        "⚔️ Sam hits Alex for 14 damage.",
        "💨 Alex misses Sam.",
        "**⚔️ Sam hits Alex for 20 damage.**",
    ]
    assert len(render_frame(FIGHT, NAMES, 4).splitlines()) <= 7


def test_final_frame_has_winner_and_rivalry() -> None:
    frame = render_frame(FIGHT, NAMES, 4, "Rivalry: Alex 1 - 0 Sam.")
    lines = frame.splitlines()
    assert lines[0] == "Sam ❤️ ████████░░ 80/100"
    assert lines[1].startswith("Alex ❤️")
    assert lines[-2:] == ["🏆 **Alex wins!**", "Rivalry: Alex 1 - 0 Sam."]


def test_loser_at_zero_hp_gets_skull() -> None:
    fight = simulate_fight(random.Random(3))
    names = ("Sam", "Alex")
    lines = render_frame(fight, names, len(fight.attacks)).splitlines()
    loser = lines[1 - fight.winner]
    assert loser.startswith("💀 ")
    assert loser.endswith("░░░░░░░░░░ 0/100")


def test_frames_count_and_size() -> None:
    for seed in range(50):
        fight = simulate_fight(random.Random(seed))
        frames = build_frames(fight, NAMES, "Rivalry: Sam 1 - 0 Alex.")
        assert len(frames) == len(fight.attacks) + 1
        assert all(len(f) < 400 for f in frames)
        assert "Rivalry" in frames[-1]
        assert "Rivalry" not in "".join(frames[:-1])


def test_play_frames_posts_once_then_edits_with_delay() -> None:
    events: list[tuple[str, str | float]] = []

    async def post(text: str) -> None:
        events.append(("post", text))

    async def edit(text: str) -> None:
        events.append(("edit", text))

    async def sleep(seconds: float) -> None:
        events.append(("sleep", seconds))

    asyncio.run(play_frames(["a", "b", "c"], post, edit, sleep, 1.5))
    assert events == [
        ("post", "a"),
        ("sleep", 1.5),
        ("edit", "b"),
        ("sleep", 1.5),
        ("edit", "c"),
    ]
