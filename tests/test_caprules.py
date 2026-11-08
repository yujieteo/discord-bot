import random
import statistics
from collections.abc import Callable

from friendbot import caprules
from friendbot.capy import (
    snapshot,
)
from friendbot.storage import CapyEvent, Store

PERIOD = caprules.DECAY_SECONDS


def test_decay_stops_at_the_hunger_floor_of_20_percent() -> None:
    for number in (1, 15, 99, 110):
        top = caprules.max_hp(number)
        floor = -(-top // 5)
        assert caprules.hunger_floor(number) == floor
        hp, since = caprules.decay(top, 0, 5 * PERIOD, number)
        want = max(floor, top - 5 * caprules.decay_hp(number))
        assert (hp, since) == (want, 5 * PERIOD)
        assert caprules.decay(top, 0, 100 * PERIOD, number) == (floor, 100 * PERIOD)
    assert caprules.decay(100, 0, PERIOD - 1, 15) == (100, 0)
    assert caprules.decay(100, 0, PERIOD, 15) == (60, PERIOD)


def test_decay_never_raises_hp_already_below_the_floor() -> None:
    assert caprules.decay(10, 0, 50 * PERIOD, 15) == (10, 50 * PERIOD)
    assert caprules.decay(1, 0, PERIOD, 15) == (1, PERIOD)
    assert caprules.hunger_floor(15) == 60


def test_loss_cap_rounds_down_and_gains_keep_the_old_range() -> None:
    assert caprules.loss_cap(15) == 30
    assert caprules.loss_cap(99) == 6_729
    assert caprules.loss_cap(110) == 20_000
    rng = random.Random(5)
    for number in (1, 15, 99, 110):
        values = [
            caprules.gift_hp(n % 11, food=False, wish=False, number=number, rng=rng)
            for n in range(5000)
        ]
        assert min(values) >= -caprules.loss_cap(number)
        assert max(values) <= caprules.scale(caprules.GIFT_MAX, number)


def draws(score: int, *, food: bool = False, n: int = 20000) -> list[int]:
    rng = random.Random(7)
    return [
        caprules.gift_hp(score, food=food, wish=False, number=1, rng=rng)
        for _ in range(n)
    ]


def test_gift_hp_stays_in_bounds() -> None:
    for score in range(11):
        values = draws(score, food=True, n=3000) + draws(score, n=3000)
        assert min(values) >= caprules.GIFT_MIN
        assert max(values) <= caprules.GIFT_MAX


def share(values: list[int], test: Callable[[int], bool]) -> float:
    return sum(map(test, values)) / len(values)


def test_gift_is_volatile_and_losses_are_capped() -> None:
    for score in range(11):
        values = draws(score, n=200_000)
        assert share(values, lambda v: v < 0) >= 0.45
        assert min(values) >= -caprules.loss_cap(1)
    values = draws(caprules.NEUTRAL_SCORE, n=200_000)
    assert 0.5 <= share(values, lambda v: v < 0) <= 0.57
    assert statistics.pstdev(values) >= 15
    assert share(values, lambda v: v >= 40) >= 0.15
    assert share(values, lambda v: v <= -30) >= 0.11


def test_max_hp_grows_with_level() -> None:
    assert caprules.max_hp(1) == caprules.max_hp(15) == 300
    assert caprules.max_hp(99) == 67_296
    assert caprules.max_hp(110) == caprules.max_hp(500) == 200_000
    assert caprules.scale(100, 110) == 66_667
    store = Store(":memory:")
    _ = store.capy_state(1, 0)
    _ = store.capy_event(1, CapyEvent(5, "gift", "feast", 10_000), 0, 200_000)
    assert store.capy_state(1, 0).level == caprules.MAX_LEVEL
    assert store.capy_state(1, 0).hp == 300
    _ = store.capy_event(1, CapyEvent(5, "gift", "feast", 500_000), 0)
    assert store.capy_state(1, 0).hp == 200_000
    assert snapshot(store, 1, 0).max_hp == 200_000


def test_gift_scales_with_max_hp() -> None:
    def gift(number: int) -> int:
        rng = random.Random(3)
        return caprules.gift_hp(7, food=False, wish=False, number=number, rng=rng)

    assert gift(110) == caprules.scale(gift(1), 110)
    low, high = caprules.GIFT_MIN, caprules.GIFT_MAX
    assert caprules.scale(low, 110) <= gift(110) <= caprules.scale(high, 110)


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


def test_play_rewards() -> None:
    assert caprules.play_hp(won=True, number=1) == 10
    assert caprules.play_hp(won=False, number=1) == -3
    assert caprules.play_hp(won=True, number=110) == 6_667
    assert caprules.play_hp(won=False, number=110) == -2_000


def test_osrs_xp_table() -> None:
    assert caprules.osrs_xp(1) == 0
    assert caprules.osrs_xp(2) == 83
    assert caprules.osrs_xp(30) == 13_363
    assert caprules.osrs_xp(50) == 101_333
    assert caprules.osrs_xp(99) == 13_034_431
    assert caprules.OSRS_TOP_XP == 38_737_661


def test_scaled_level_curve() -> None:
    assert caprules.LEVEL_XP[0] == 0
    assert caprules.LEVEL_XP[98] == 67_296
    assert caprules.LEVEL_XP[-1] == 200_000
    assert caprules.level(0) == 1
    assert caprules.level(-5) == 1
    assert caprules.level(67_296) == 99
    assert caprules.level(67_295) == 98
    assert caprules.level(199_999) == 109
    assert caprules.level(200_000) == 110
    assert caprules.level(10**12) == caprules.MAX_LEVEL == 110
    assert caprules.next_level_xp(110) is None
    assert caprules.next_level_xp(15) == caprules.LEVEL_XP[15]


def test_new_capy_starts_at_level_15() -> None:
    assert caprules.START_XP == 13
    assert caprules.level(caprules.START_XP) == 15
    state = Store(":memory:").capy_state(1, 0)
    assert (state.level, state.xp, state.hp) == (15, 13, 100)


def test_gift_xp_is_the_score() -> None:
    assert [caprules.gift_xp(s) for s in (0, 5, 10)] == [0, 5, 10]
    assert caprules.gift_xp(11) == 10


def test_level_name() -> None:
    assert caprules.level_name(1) == "Chill Capy"
    assert caprules.level_name(2) == "Fluffy Capy"
    assert caprules.level_name(3) == "Fluffy Chill Capy"
    assert caprules.level_name(5) == "Chonky Chill Capy"
    names = {caprules.level_name(n) for n in range(1, 1024)}
    assert len(names) == 1023
