import asyncio
import random
import statistics
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import pytest

from friendbot import caprules, messages
from friendbot import capy as capy_module
from friendbot.ask import Ask, LlmError, build_messages
from friendbot.capgames import Fetch, Guess, Riddle, pick_game
from friendbot.capy import (
    Capy,
    GiftJudgement,
    parse_gift,
    pick_wish,
    snapshot,
    status_prompt,
)
from friendbot.storage import CapyEvent, Store

if TYPE_CHECKING:
    from discord.ext import commands

PERIOD = caprules.DECAY_SECONDS


def test_decay_drains_full_hp_in_12_steps() -> None:
    for number in (1, 110):
        top = caprules.max_hp(number)
        hp, since = caprules.decay(top, 0, 11 * PERIOD, number)
        assert hp > 1
        assert since == 11 * PERIOD
        assert caprules.decay(top, 0, 12 * PERIOD, number) == (1, 12 * PERIOD)
    assert caprules.decay(100, 0, PERIOD - 1, 1) == (100, 0)
    assert caprules.decay(100, 0, PERIOD, 1) == (75, PERIOD)


def test_decay_never_below_one() -> None:
    assert caprules.decay(3, 0, 1000 * PERIOD, 110) == (1, 1000 * PERIOD)


def test_hp_clamp() -> None:
    assert caprules.clamp_hp(0, 300) == 1
    assert caprules.clamp_hp(301, 300) == 300
    assert caprules.clamp_hp(150, 300) == 150


def draws(
    score: int, *, food: bool = False, n: int = 20000, number: int = 1
) -> list[int]:
    rng = random.Random(7)
    return [
        caprules.gift_hp(score, food=food, wish=False, number=number, rng=rng)
        for _ in range(n)
    ]


def test_gift_hp_stays_in_bounds() -> None:
    for score in range(11):
        values = draws(score, food=True, n=3000) + draws(score, n=3000)
        assert min(values) >= caprules.GIFT_MIN
        assert max(values) <= caprules.GIFT_MAX
    assert caprules.gift_bounds(1) == (-300, 50)
    assert caprules.gift_bounds(110) == (-200_000, 33_333)


def share(values: list[int], test: Callable[[int], bool]) -> float:
    return sum(map(test, values)) / len(values)


def test_gift_is_volatile_with_small_mean() -> None:
    for score in range(11):
        values = draws(score, n=200_000)
        assert 0 < sum(values) / len(values) < 10
        assert share(values, lambda v: v < 0) >= 0.35
    values = draws(caprules.NEUTRAL_SCORE, n=200_000)
    assert abs(sum(values) / len(values) - 5) <= 1.5
    assert share(values, lambda v: v < 0) >= 0.45
    assert statistics.pstdev(values) >= 40
    assert share(values, lambda v: v >= 40) >= 0.10
    assert share(values, lambda v: v <= -100) >= 0.05
    assert 0 < share(values, lambda v: v <= -200) < 0.03


def test_gift_scales_with_level() -> None:
    low = draws(caprules.NEUTRAL_SCORE, n=2000, number=1)
    high = draws(caprules.NEUTRAL_SCORE, n=2000, number=110)
    factor = caprules.max_hp(110) / caprules.max_hp(1)
    assert all(h == round(v * factor) for v, h in zip(low, high, strict=True))
    assert min(high) >= -200_000
    assert max(high) <= 33_333


def test_score_and_food_shift_gift() -> None:
    def mean(values: list[int]) -> float:
        return sum(values) / len(values)

    assert mean(draws(0)) < mean(draws(5)) < mean(draws(10))
    assert any(v < 0 for v in draws(0))
    assert mean(draws(5, food=True)) > mean(draws(5))


def test_wish_doubles_positive_gift_before_clamp() -> None:
    def gift(score: int, seed: int, *, wish: bool) -> int:
        rng = random.Random(seed)
        return caprules.gift_hp(score, food=False, wish=wish, number=1, rng=rng)

    win = next(s for s in range(1000) if gift(6, s, wish=False) > 0)
    plain = gift(6, win, wish=False)
    assert gift(6, win, wish=True) == min(2 * plain, caprules.GIFT_MAX)
    seed = next(s for s in range(1000) if gift(0, s, wish=False) < 0)
    assert gift(0, seed, wish=True) == gift(0, seed, wish=False)


def test_gift_hp_is_seedable() -> None:
    assert draws(7, n=50) == draws(7, n=50)


def test_play_rewards_scale_with_level() -> None:
    assert caprules.play_hp(won=True, number=1) == 10
    assert caprules.play_hp(won=False, number=1) == -3
    assert caprules.play_hp(won=True, number=110) == 6667
    assert caprules.play_hp(won=False, number=110) == -2000


def test_level_curve_and_max_hp() -> None:
    assert caprules.level(0) == 1
    assert caprules.level(-5) == 1
    assert caprules.max_hp(1) == 300
    assert caprules.max_hp(2) == 300
    two = caprules.LEVEL_HP[1]
    assert caprules.level(two - 1) == 1
    assert caprules.level(two) >= 2
    assert caprules.max_hp(99) == 67_296
    assert caprules.level(67_296) == 99
    assert caprules.level(67_295) == 98
    assert caprules.max_hp(110) == 200_000
    assert caprules.level(199_999) == 109
    assert caprules.level(200_000) == 110
    assert caprules.level(10**12) == caprules.MAX_LEVEL == 110
    assert caprules.max_hp(500) == 200_000


def test_level_name() -> None:
    assert caprules.level_name(1) == "Chill Capy"
    assert caprules.level_name(2) == "Fluffy Capy"
    assert caprules.level_name(3) == "Fluffy Chill Capy"
    assert caprules.level_name(5) == "Chonky Chill Capy"
    names = {caprules.level_name(n) for n in range(1, 1024)}
    assert len(names) == 1023


def test_mood_from_hp_and_recent_events() -> None:
    assert caprules.mood(10, [], 1) == "miserable"
    assert caprules.mood(100, [], 1) == "okay"
    assert caprules.mood(100, [20, 15], 1) == "happy"
    assert caprules.mood(100, [-3, -3], 1) == "grumpy"
    assert caprules.mood(300, [50], 1) == "ecstatic"
    assert caprules.mood(1, [-10], 1) == "miserable"
    assert caprules.mood(66_667, [], 110) == "okay"


def test_parse_gift() -> None:
    parsed = parse_gift(
        "<think>x</think>**SCORE:** 8\nFOOD: yes\nWISH: No\nREACTION: Nom. Splish. Wow."
    )
    assert parsed == GiftJudgement(8, food=True, wish=False, reaction="Nom. Splish.")
    assert parse_gift("SCORE: 11\nFOOD: NO\nWISH: NO\nREACTION: x.") is None
    assert parse_gift("I like it.") is None
    assert parse_gift("SCORE: 3\nFOOD: NO\nREACTION: x.") is None


def test_pick_wish_changes_wish() -> None:
    rng = random.Random(0)
    for wish in messages.WISHES:
        assert pick_wish(rng, wish) != wish


def test_store_capy_state_decays_and_logs() -> None:
    store = Store(":memory:")
    state = store.capy_state(1, 0)
    assert state.hp == caprules.START_HP
    assert state.wish == messages.WISHES[0]
    assert store.capy_state(1, 3 * PERIOD).hp == 25
    assert store.capy_state(1, 3 * PERIOD + 10).hp == 25
    assert store.capy_event(1, CapyEvent(5, "gift", "melon", 40), 0) == 65
    store.capy_event(1, CapyEvent(6, "gift", "rock", -10), 0)
    store.capy_event(1, CapyEvent(5, "gift", "cake", 20), 0)
    store.capy_event(1, CapyEvent(6, "play", "won", 10), 0)
    assert store.capy_state(2, 0).hp == caprules.START_HP
    assert store.capy_eaten(1) == 60
    assert store.capy_top(1, 5) == [(5, 60), (6, -10)]
    assert [e.text for e in store.capy_recent(1, 2)] == ["won", "cake"]
    best = store.capy_extreme_gift(1, best=True)
    worst = store.capy_extreme_gift(1, best=False)
    assert best is not None
    assert best.text == "melon"
    assert worst is not None
    assert worst.text == "rock"
    assert store.capy_extreme_gift(2, best=True) is None
    store.capy_event(1, CapyEvent(5, "gift", "feast", 300_000), 0)
    assert store.capy_state(1, 0).hp == 200_000


def test_status_prompt_reflects_state() -> None:
    store = Store(":memory:")
    store.capy_state(1, 0)
    store.capy_event(1, CapyEvent(5, "gift", "a rock", -10), 0)
    store.capy_event(1, CapyEvent(5, "gift", "a melon", 40), 0)
    text = status_prompt(snapshot(store, 1, 200 * PERIOD))
    assert f"level {caprules.level(40)}." in text
    assert "You have 1 of 300 HP" in text
    assert "very hungry" in text
    assert messages.WISHES[0] in text
    assert '"a melon"' in text
    assert '"a rock"' in text
    system = build_messages([(False, "hi")], text)[0]["content"]
    assert system.endswith(text)


def test_games() -> None:
    fetch = Fetch()
    assert fetch.answer("Fetch!").won
    assert not fetch.answer("nope").won
    riddle = Riddle("What gets wet when it dries?", ("towel",))
    assert riddle.answer("a towel.").won
    assert not riddle.answer("water").won
    guess = Guess(7)
    first = guess.answer("3")
    assert not first.done
    assert "higher" in first.text
    assert "lower" in guess.answer("9").text
    last = guess.answer("8")
    assert last.done
    assert not last.won
    assert Guess(4).answer("4").won
    kinds = {type(pick_game(random.Random(seed))) for seed in range(30)}
    assert kinds == {Fetch, Riddle, Guess}


class StubAsk(Ask):
    def __init__(self, replies: list[str | Exception]) -> None:
        super().__init__("http://stub")
        self.replies = replies

    async def request(
        self,
        chat: list[dict[str, str]],
        max_tokens: int = 120,
        temperature: float | None = None,
    ) -> str:
        del chat, max_tokens, temperature
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def stub_capy(replies: list[str | Exception]) -> Capy:
    bot = cast("commands.Bot", object())
    return Capy(bot, Store(":memory:"), random.Random(1), StubAsk(replies))


async def no_polish(text: str, _: object) -> str:
    return text


def test_judge_retries_once_then_neutral(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(capy_module, "polish", no_polish)
    good = "SCORE: 9\nFOOD: YES\nWISH: YES\nREACTION: Nom nom."
    judged = asyncio.run(stub_capy(["bad", good]).judge("melon", "a melon"))
    assert judged == GiftJudgement(9, food=True, wish=True, reaction="Nom nom.")
    neutral = asyncio.run(stub_capy(["bad", "worse"]).judge("melon", "x"))
    assert neutral.score == caprules.NEUTRAL_SCORE
    assert not neutral.wish
    asleep = asyncio.run(stub_capy([LlmError("down")]).judge("melon", "x"))
    assert asleep.reaction == messages.CAPY_JUDGE_ASLEEP


def test_apply_gift_wish_and_level_up() -> None:
    capy = stub_capy([])
    capy.store.capy_state(1, 0)
    capy.store.capy_event(1, CapyEvent(2, "gift", "cake", 66_000), 0)
    judgement = GiftJudgement(10, food=True, wish=True, reaction="Nom.")
    need = caprules.LEVEL_HP[99] - 66_000
    number = caprules.level(66_000)

    def change(seed: int) -> int:
        rng = random.Random(seed)
        return caprules.gift_hp(10, food=True, wish=True, number=number, rng=rng)

    seed = next(s for s in range(1000) if change(s) >= need)
    capy.rng = random.Random(seed)
    text = capy.apply_gift(1, 2, "a watermelon", judgement)
    assert "🌟" in text
    assert "level 100" in text
    assert f"/{caprules.max_hp(100)} HP" in text
    assert capy.store.capy_state(1, 0).wish != messages.WISHES[0]
