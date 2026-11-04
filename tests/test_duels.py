import asyncio
import random

from friendbot.ask import DEADPAN, Ask, LlmError
from friendbot.duels import (
    LOSER_PROMPT,
    LOSER_TEMPERATURE,
    POISON_DAMAGE,
    POISON_TURNS,
    Attack,
    Fight,
    LoserLine,
    attack_line,
    build_frames,
    hp_after,
    play_frames,
    render_frame,
    rivalry_line,
    simulate_fight,
)
from friendbot.messages import LOSER_LINES
from friendbot.storage import Rivalry

NAMES = ("Sam", "Alex")
FIGHT = Fight(
    [Attack(0, 14, 86), Attack(1, 0, 100), Attack(0, 20, 66), Attack(1, 20, 80)],
    1,
)


def check_fight(fight: Fight) -> None:
    hp = [100, 100]
    poisoned = [0, 0]
    turn = fight.attacks[0].attacker
    for attack in fight.attacks:
        target = 1 - attack.attacker
        if attack.tick:
            assert target == turn
            assert attack.damage == POISON_DAMAGE
            assert poisoned[target] > 0
            poisoned[target] -= 1
        else:
            assert attack.attacker == turn
            assert 0 <= attack.damage <= 40
            if attack.damage == 0:
                assert not attack.crit
                assert not attack.poison
            if attack.crit:
                assert attack.damage % 2 == 0
            else:
                assert attack.damage <= 20
            if attack.poison:
                poisoned[target] = POISON_TURNS
            turn = target
        hp[target] = max(0, hp[target] - attack.damage)
        assert attack.hp_after == hp[target]
    assert fight.attacks[-1].hp_after == 0
    assert all(a.hp_after > 0 for a in fight.attacks[:-1])
    assert fight.winner == fight.attacks[-1].attacker


def test_fight_rules_over_many_seeds() -> None:
    for seed in range(500):
        check_fight(simulate_fight(random.Random(seed)))


def test_crit_poison_and_ticks_happen() -> None:
    attacks = [
        a for seed in range(500) for a in simulate_fight(random.Random(seed)).attacks
    ]
    hits = [a for a in attacks if not a.tick and a.damage]
    assert 0.08 < sum(a.crit for a in hits) / len(hits) < 0.12
    assert 0.08 < sum(a.poison for a in hits) / len(hits) < 0.12
    assert any(a.tick for a in attacks)


def test_poison_tick_can_end_fight() -> None:
    ends = [simulate_fight(random.Random(s)).attacks[-1] for s in range(3000)]
    assert any(a.tick for a in ends)


def test_each_side_wins_half() -> None:
    fights = 20_000
    wins = sum(simulate_fight(random.Random(seed)).winner for seed in range(fights))
    assert abs(wins / fights - 0.5) <= 0.015


def test_fight_is_reproducible() -> None:
    assert simulate_fight(random.Random(5)) == simulate_fight(random.Random(5))


def test_first_attacker_is_random() -> None:
    firsts = {simulate_fight(random.Random(s)).attacks[0].attacker for s in range(50)}
    assert firsts == {0, 1}


def test_attack_lines() -> None:
    assert attack_line(Attack(0, 14, 86), NAMES) == "⚔️ Sam hits Alex for 14 damage."
    assert attack_line(Attack(1, 0, 86), NAMES) == "💨 Alex misses Sam."


def test_crit_poison_and_tick_lines() -> None:
    crit = Attack(0, 28, 72, crit=True, poison=True)
    assert attack_line(crit, NAMES) == (
        "💥 CRIT! Sam hits Alex for 28 damage. 🧪 Sam poisons Alex."
    )
    tick = Attack(0, 3, 69, tick=True)
    assert attack_line(tick, NAMES) == "🧪 Poison hits Alex for 3 damage."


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


class FakeAsk(Ask):
    def __init__(self, replies: list[str | None]) -> None:
        super().__init__("http://127.0.0.1:1")
        self.replies = replies
        self.calls: list[tuple[int, float | None, int]] = []

    async def request(
        self,
        chat: list[dict[str, str]],
        max_tokens: int = 120,
        temperature: float | None = None,
    ) -> str:
        self.calls.append((max_tokens, temperature, len(chat)))
        reply = self.replies.pop(0)
        if reply is None:
            msg = "down"
            raise LlmError(msg)
        return reply


def test_loser_line_uses_model_first_sentence() -> None:
    ask = FakeAsk(["Alex is now a cloud of soup. More text here."])
    line = asyncio.run(LoserLine(ask, random.Random(1))("Alex"))
    assert line == "🦫 alex is now a cloud of soup."
    assert ask.calls == [(60, LOSER_TEMPERATURE, 2)]
    assert DEADPAN in LOSER_PROMPT


def test_loser_line_falls_back_when_model_is_down() -> None:
    line = asyncio.run(LoserLine(FakeAsk([None]), random.Random(1))("Alex"))
    fixed = {"🦫 " + t.format(name="Alex") for t in LOSER_LINES}
    assert line in fixed
