import asyncio
import random
import sqlite3
import statistics
import time
from collections.abc import Callable
from pathlib import Path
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


def test_decay_drains_full_hp_to_0_in_6_steps() -> None:
    for number in (1, 15, 99, 110):
        top = caprules.max_hp(number)
        hp, since = caprules.decay(top, 0, 5 * PERIOD, number)
        assert hp > 0
        assert since == 5 * PERIOD
        assert caprules.decay(top, 0, 6 * PERIOD, number) == (0, 6 * PERIOD)
        assert caprules.decay(top, 0, 9 * PERIOD, number) == (0, 6 * PERIOD)
    assert caprules.decay(100, 0, PERIOD - 1, 15) == (100, 0)
    assert caprules.decay(100, 0, PERIOD, 15) == (50, PERIOD)


def test_decay_stops_at_the_step_that_reaches_0() -> None:
    assert caprules.decay(3, 0, 1000 * PERIOD, 15) == (0, PERIOD)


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


def test_gift_is_volatile_with_small_mean() -> None:
    for score in range(11):
        values = draws(score, n=200_000)
        assert -12 < sum(values) / len(values) < 0
        assert share(values, lambda v: v < 0) >= 0.45
    values = draws(caprules.NEUTRAL_SCORE, n=200_000)
    assert abs(sum(values) / len(values) + 5.5) <= 1.5
    assert 0.5 <= share(values, lambda v: v < 0) <= 0.57
    assert statistics.pstdev(values) >= 40
    assert share(values, lambda v: v >= 40) >= 0.15
    assert 0.11 <= share(values, lambda v: v <= -100) <= 0.13
    assert 0.004 < share(values, lambda v: v <= -200) < 0.012


def test_max_hp_grows_with_level() -> None:
    assert caprules.max_hp(1) == caprules.max_hp(15) == 300
    assert caprules.max_hp(99) == 67_296
    assert caprules.max_hp(110) == caprules.max_hp(500) == 200_000
    assert caprules.scale(100, 110) == 66_667
    store = Store(":memory:")
    store.capy_state(1, 0)
    store.capy_event(1, CapyEvent(5, "gift", "feast", 10_000), 0, 200_000)
    assert store.capy_state(1, 0).level == caprules.MAX_LEVEL
    assert store.capy_state(1, 0).hp == 300
    store.capy_event(1, CapyEvent(5, "gift", "feast", 500_000), 0)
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


def test_mood_from_hp_and_recent_events() -> None:
    assert caprules.mood(10, [], 1) == "miserable"
    assert caprules.mood(100, [], 1) == "okay"
    assert caprules.mood(100, [20, 15], 1) == "happy"
    assert caprules.mood(100, [-3, -3], 1) == "grumpy"
    assert caprules.mood(300, [50], 1) == "ecstatic"
    assert caprules.mood(1, [-10], 1) == "miserable"
    assert caprules.mood(200, [50], 110) == "miserable"
    assert caprules.mood(100_000, [], 110) == "happy"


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
    assert store.capy_state(1, PERIOD).hp == 50
    assert store.capy_state(1, PERIOD + 10).hp == 50
    assert store.capy_event(1, CapyEvent(5, "gift", "melon", 40), 0) == 90
    store.capy_event(1, CapyEvent(6, "gift", "rock", -10), 0)
    store.capy_event(1, CapyEvent(5, "gift", "cake", 20), 0)
    store.capy_event(1, CapyEvent(6, "play", "won", 10), 0)
    assert store.capy_state(2, 0).hp == caprules.START_HP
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
    assert store.capy_state(1, 0).hp == 300


def test_gift_to_zero_hp_faints_and_counts_a_kill() -> None:
    store = Store(":memory:")
    store.capy_state(1, 0)
    assert store.capy_event(1, CapyEvent(6, "play", "lost", -500), 0) == 1
    assert store.capy_kills_for(6, 1) == 0
    assert store.capy_event(1, CapyEvent(5, "gift", "rock", -50), 0, 3) == 0
    state = store.capy_state(1, 10)
    assert (state.hp, state.wake, state.xp) == (0, caprules.HOUR, 16)
    assert store.capy_kills_for(5, 1) == 1
    assert store.capy_kills_for(5, None) == 1
    assert store.capy_kills_for(5, 2) == 0
    assert store.capy_top_killers(1, 5) == [(5, 1)]


def test_capy_wakes_after_1_hour_at_100_hp(tmp_path: Path) -> None:
    path = tmp_path / "bot.db"
    store = Store(path)
    store.capy_state(1, 0)
    store.capy_event(1, CapyEvent(5, "gift", "rock", -500), 0, 4)
    assert Store(path).capy_state(1, caprules.HOUR - 1).hp == 0
    state = Store(path).capy_state(1, caprules.HOUR)
    assert (state.hp, state.wake, state.xp) == (100, None, caprules.START_XP + 4)
    assert Store(path).capy_state(1, caprules.HOUR + PERIOD).hp == 50
    store.capy_event(1, CapyEvent(6, "gift", "stone", -500), 2 * caprules.HOUR)
    assert store.capy_top_killers(1, 5) == [(5, 1), (6, 1)]


def test_capy_wakes_at_scaled_hp() -> None:
    store = Store(":memory:")
    store.capy_state(1, 0)
    store.capy_event(1, CapyEvent(5, "gift", "rock", -500), 0, 200_000)
    assert store.capy_state(1, caprules.HOUR).hp == 66_667


def test_old_capy_table_gets_new_columns(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.execute(
        "CREATE TABLE capy (guild_id INTEGER PRIMARY KEY, hp INTEGER NOT NULL,"
        " since INTEGER NOT NULL, wish TEXT NOT NULL)"
    )
    old.execute("INSERT INTO capy VALUES (1, 80, 0, 'a watermelon')")
    old.commit()
    old.close()
    state = Store(path).capy_state(1, 0)
    assert (state.hp, state.xp, state.wake) == (80, caprules.START_XP, None)


def test_status_prompt_reflects_state() -> None:
    store = Store(":memory:")
    store.capy_state(1, 0)
    store.capy_event(1, CapyEvent(5, "gift", "a rock", -10), 0)
    store.capy_event(1, CapyEvent(5, "gift", "a melon", 40), 0)
    text = status_prompt(snapshot(store, 1, 2 * PERIOD))
    assert "level 15." in text
    assert "You have 30 of 300 HP" in text
    assert "very hungry" in text
    assert capy_module.GRUDGE_PROMPT not in text
    assert capy_module.GRUDGE_PROMPT in status_prompt(
        snapshot(store, 1, 2 * PERIOD), grudge=True
    )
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
    assert judged == GiftJudgement(9, food=True, wish=True, reaction="nom nom.")
    neutral = asyncio.run(stub_capy(["bad", "worse"]).judge("melon", "x"))
    assert neutral.score == caprules.NEUTRAL_SCORE
    assert not neutral.wish
    asleep = asyncio.run(stub_capy([LlmError("down")]).judge("melon", "x"))
    assert asleep.reaction == messages.CAPY_JUDGE_ASLEEP


def test_apply_gift_wish_and_level_up() -> None:
    capy = stub_capy([])
    now = int(time.time())
    capy.store.capy_state(1, now)
    need = caprules.LEVEL_XP[15] - caprules.START_XP
    capy.store.capy_event(1, CapyEvent(2, "gift", "cake", 0), now, need - 1)
    judgement = GiftJudgement(1, food=True, wish=True, reaction="Nom.")
    text = capy.apply_gift(1, 2, "a watermelon", judgement, 10).frames[-1]
    assert "🌟" in text
    assert "+1 XP" in text
    assert "level 16" in text
    assert "/300 HP" in text
    state = capy.store.capy_state(1, now)
    assert state.wish != messages.WISHES[0]
    assert state.xp == caprules.LEVEL_XP[15]


def test_deep_loss_adds_a_deadpan_line() -> None:
    capy = stub_capy([])
    now = int(time.time())
    capy.store.capy_state(1, now)
    capy.store.capy_event(1, CapyEvent(2, "gift", "cake", 200), now)
    seed = next(
        s
        for s in range(1000)
        if -200
        < caprules.gift_hp(0, food=False, wish=False, number=15, rng=random.Random(s))
        <= -caprules.DEEP_HP
    )
    capy.rng = random.Random(seed)
    rock = GiftJudgement(0, food=False, wish=False, reaction="no.")
    text = capy.apply_gift(1, 7, "a rock", rock, 10).frames[-1]
    assert any(messages.deep_loss(t) in text for t in messages.DEEP_LOSS_LINES)


def test_apply_gift_faint_and_asleep() -> None:
    capy = stub_capy([])
    now = int(time.time())
    capy.store.capy_state(1, now)
    capy.store.capy_event(1, CapyEvent(2, "gift", "rock", -99), now)
    seed = next(
        s
        for s in range(1000)
        if caprules.gift_hp(0, food=False, wish=False, number=15, rng=random.Random(s))
        < 0
    )
    capy.rng = random.Random(seed)
    rock = GiftJudgement(0, food=False, wish=False, reaction="No.")
    text = capy.apply_gift(1, 7, "a rock", rock, 10).frames[-1]
    assert "💀" in text
    assert "<@7>" in text
    assert "capy kills of <@7>: 1." in text
    melon = GiftJudgement(9, food=True, wish=False, reaction="Nom.")
    asleep = capy.apply_gift(1, 8, "a melon", melon, 10).frames
    assert asleep == [messages.capy_asleep(60)]
    assert capy.store.capy_combo(1).user == 7
    assert capy.dream_reply_frames(1) is not None
    assert capy.store.capy_kills_for(8, 1) == 0
    assert capy.store.capy_state(1, now).xp == caprules.START_XP


def test_combo_steps_and_stays_at_x3() -> None:
    combo = caprules.NO_COMBO
    steps: list[int] = []
    for user, now in ((1, 0), (2, 60), (3, 180), (1, 300), (2, 420)):
        combo = caprules.next_combo(combo, user, now)
        steps.append(combo.step)
    assert steps == [0, 1, 2, 3, 3]
    assert [caprules.COMBO_MULTIPLIERS[s] for s in steps] == [1, 1.5, 2, 3, 3]


def test_combo_resets_on_same_friend_and_timeout() -> None:
    combo = caprules.Combo(2, 100, 5)
    assert caprules.next_combo(combo, 5, 110) == caprules.Combo(0, 110, 5)
    late = 100 + caprules.COMBO_SECONDS + 1
    assert caprules.next_combo(combo, 6, late) == caprules.Combo(0, late, 6)
    edge = 100 + caprules.COMBO_SECONDS
    assert caprules.next_combo(combo, 6, edge).step == 3


def test_combo_multiplies_gain_and_loss() -> None:
    assert caprules.combo_hp(40, 0) == 40
    assert caprules.combo_hp(40, 1) == 60
    assert caprules.combo_hp(-40, 2) == -80
    assert caprules.combo_hp(-40, 3) == -120
    assert caprules.gift_range(1, 3) == (-900, 150)


def test_near_miss_frames_never_equal_a_different_result() -> None:
    high, kill = 150, -60
    assert caprules.near_misses(10, high, kill) == [149, -59]
    assert caprules.near_misses(high, high, kill) == [-59]
    assert caprules.near_misses(149, high, kill) == [-59]
    assert caprules.near_misses(-59, high, kill) == [149]
    assert caprules.near_misses(-100, high, kill) == [149]
    assert caprules.near_misses(10, high, None) == [149]
    rng = random.Random(4)
    near = 0
    for _ in range(4000):
        change = rng.randint(-200, high)
        spins = caprules.spin_numbers(change, -200, high, kill, rng)
        assert caprules.SPIN_MIN <= len(spins) <= caprules.SPIN_MAX
        assert all(-200 <= v <= high for v in spins)
        if spins[-1] in caprules.near_misses(change, high, kill):
            near += 1
    assert 0.2 < near / 4000 < 0.3


def test_gift_reveal_spins_then_shows_result_with_combo(tmp_path: Path) -> None:
    capy = stub_capy([])
    capy.store = Store(tmp_path / "capy.db")
    now = int(time.time())
    capy.store.capy_state(1, now)
    melon = GiftJudgement(5, food=False, wish=False, reaction="Nom.")
    first = capy.apply_gift(1, 2, "a melon", melon, 10).frames
    assert caprules.SPIN_MIN <= len(first) - 1 <= caprules.SPIN_MAX
    assert all(f.startswith("🎰") for f in first[:-1])
    assert "Combo" not in first[-1]
    second = capy.apply_gift(1, 3, "a melon", melon, 10).frames[-1]
    assert messages.combo_line(messages.COMBO_SHOUTS[0], 1.5) in second
    assert Store(tmp_path / "capy.db").capy_combo(1) == caprules.Combo(1, now, 3)
    sent: list[str] = []

    async def record(text: str) -> None:
        sent.append(text)

    async def no_sleep(_: float) -> None:
        return None

    frames = capy.apply_gift(1, 3, "a melon", melon, 10).frames
    asyncio.run(capy_module.play_frames(frames, record, record, no_sleep))
    assert sent == frames
    assert capy.store.capy_combo(1).step == 0
