import asyncio
import random
import sqlite3
import statistics
import time
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast, override
from unittest.mock import AsyncMock

import pytest

from friendbot import caprules, menus, messages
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
    assert store.capy_state(1, PERIOD).hp == 60
    assert store.capy_state(1, PERIOD + 10).hp == 60
    assert store.capy_event(1, CapyEvent(5, "gift", "melon", 40), 0) == 100
    _ = store.capy_event(1, CapyEvent(6, "gift", "rock", -10), 0)
    _ = store.capy_event(1, CapyEvent(5, "gift", "cake", 20), 0)
    _ = store.capy_event(1, CapyEvent(6, "play", "won", 10), 0)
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
    _ = store.capy_event(1, CapyEvent(5, "gift", "feast", 300_000), 0)
    assert store.capy_state(1, 0).hp == 300


def test_faint_counts_a_kill_and_sleeps_60_seconds_then_wakes_at_full_hp(
    tmp_path: Path,
) -> None:
    path = tmp_path / "bot.db"
    store = Store(path)
    _ = store.capy_state(1, 0)
    assert store.capy_event(1, CapyEvent(6, "play", "lost", -500), 0) == 1
    assert store.capy_kills_for(6, 1) == 0
    rock = CapyEvent(5, "gift", "rock", -50)
    assert store.capy_event(1, rock, 0, 3, faint=True) == 0
    state = Store(path).capy_state(1, 10)
    assert (state.hp, state.wake, state.xp) == (0, caprules.FAINT_SECONDS, 16)
    assert Store(path).capy_state(1, 59).wake == 60
    woke = Store(path).capy_state(1, 60)
    assert (woke.hp, woke.wake) == (300, None)
    assert Store(path).capy_state(1, 60 + PERIOD).hp == 250
    assert store.capy_kills_for(5, 1) == 1
    assert store.capy_kills_for(5, None) == 1
    assert store.capy_kills_for(5, 2) == 0
    assert store.capy_top_killers(1, 5) == [(5, 1)]


def test_wake_hp_scales_with_level() -> None:
    store = Store(":memory:")
    _ = store.capy_state(1, 0)
    _ = store.capy_event(1, CapyEvent(5, "gift", "rock", -5), 0, 200_000, faint=True)
    assert store.capy_state(1, caprules.FAINT_SECONDS).hp == 200_000


def test_old_capy_table_gets_new_columns(tmp_path: Path) -> None:
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.execute(
        "CREATE TABLE capy (guild_id INTEGER PRIMARY KEY, hp INTEGER NOT NULL,"
        " since INTEGER NOT NULL, wish TEXT NOT NULL)"
    ).close()
    old.execute("INSERT INTO capy VALUES (1, 80, 0, 'a watermelon')").close()
    old.commit()
    old.close()
    state = Store(path).capy_state(1, 0)
    assert (state.hp, state.xp, state.wake) == (80, caprules.START_XP, None)


def test_status_prompt_reflects_state() -> None:
    store = Store(":memory:")
    _ = store.capy_state(1, 0)
    _ = store.capy_event(1, CapyEvent(5, "gift", "a melon", 40), 0)
    _ = store.capy_event(1, CapyEvent(5, "gift", "a rock", -110), 0)
    text = status_prompt(snapshot(store, 1, 2 * PERIOD))
    assert "level 15." in text
    assert "You have 30 of 300 HP" in text
    assert "very hungry" in text
    assert messages.WISHES[0] in text
    assert '"a melon"' in text
    assert '"a rock"' in text
    prompts = build_messages([(False, "hi")], text)
    assert text not in prompts[0]["content"]
    assert "very hungry" in prompts[1]["content"]
    assert "Complain" not in prompts[1]["content"]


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

    @override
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


class Rigged(random.Random):
    def __init__(self, roll: float) -> None:
        super().__init__(1)
        self.roll = roll

    @override
    def random(self) -> float:
        return self.roll


def rigged(roll: float) -> random.Random:
    return Rigged(roll)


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
    asleep = asyncio.run(stub_capy([LlmError("down")]).judge("a Melon!!", "x"))
    assert asleep.reaction in {
        line.format(gift='"a melon"') for line in messages.JUDGE_ASLEEP
    }


def test_apply_gift_wish_and_level_up() -> None:
    capy = stub_capy([])
    now = int(time.time())
    _ = capy.store.capy_state(1, now)
    need = caprules.LEVEL_XP[15] - caprules.START_XP
    _ = capy.store.capy_event(1, CapyEvent(2, "gift", "cake", 0), now, need - 1)
    judgement = GiftJudgement(1, food=True, wish=True, reaction="Nom.")
    text = capy.apply_gift(1, 2, "a watermelon", judgement).frames[-1]
    assert "🌟" in text
    assert "+1 XP" in text
    assert "level 16" in text
    assert "/300 HP" in text
    state = capy.store.capy_state(1, now)
    assert state.wish != messages.WISHES[0]
    assert state.xp == caprules.LEVEL_XP[15]


def test_apply_gift_faint_and_asleep() -> None:
    capy = stub_capy([])
    now = int(time.time())
    _ = capy.store.capy_state(1, now)
    rock = GiftJudgement(0, food=False, wish=False, reaction="No.")
    capy.rng = rigged(0.0)
    text = capy.apply_gift(1, 7, "a rock", rock).frames[-1]
    assert "💀" in text
    assert "<@7>" in text
    assert "capy kills of <@7>: 1." in text
    melon = GiftJudgement(9, food=True, wish=False, reaction="Nom.")
    asleep = capy.apply_gift(1, 8, "a melon", melon).frames
    assert asleep == [messages.capy_asleep(1)]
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


def test_combo_multiplies_gains_only() -> None:
    assert caprules.combo_hp(40, 0) == 40
    assert caprules.combo_hp(40, 1) == 60
    assert caprules.combo_hp(-40, 2) == -40
    assert caprules.combo_hp(-40, 3) == -40
    assert caprules.combo_hp(0, 3) == 0


def test_gift_reply_is_one_reaction_first_message_with_combo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def gain(*_: object, **__: object) -> int:
        return 20

    monkeypatch.setattr(capy_module, "gift_hp", gain)
    capy = stub_capy([])
    capy.store = Store(tmp_path / "capy.db")
    now = int(time.time())
    _ = capy.store.capy_state(1, now)
    melon = GiftJudgement(5, food=False, wish=False, reaction="Nom.")
    first = capy.apply_gift(1, 2, "a melon", melon).frames
    assert len(first) == 1
    assert first[0].startswith("🎁 Nom.\n**")
    assert "🎰" not in first[0]
    assert "Combo" not in first[0]
    second = capy.apply_gift(1, 3, "a melon", melon).frames[-1]
    assert messages.combo_line(messages.COMBO_SHOUTS[0], 1.5) in second
    assert Store(tmp_path / "capy.db").capy_combo(1) == caprules.Combo(1, now, 3)
    sent: list[str] = []

    async def record(text: str) -> None:
        sent.append(text)

    async def no_sleep(_: float) -> None:
        return None

    frames = capy.apply_gift(1, 3, "a melon", melon).frames
    asyncio.run(capy_module.play_frames(frames, record, record, no_sleep))
    assert sent == frames
    assert capy.store.capy_combo(1).step == 0


def test_gift_card_uses_member_history_and_offers_next_actions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capy = stub_capy([])
    now = int(time.time())
    _ = capy.store.capy_event(1, CapyEvent(7, "gift", "a tiny boat", 1, 5), now)
    _ = capy.store.capy_event(2, CapyEvent(7, "gift", "another server", 1, 5), now)
    wish = AsyncMock(return_value="a boat inspired by Sam")
    reply = AsyncMock()
    monkeypatch.setattr(capy.voice, "next_wish", wish)
    monkeypatch.setattr(capy, "reply_dream", AsyncMock(return_value=False))
    monkeypatch.setattr(
        capy,
        "judge",
        AsyncMock(
            return_value=GiftJudgement(5, food=False, wish=True, reaction="Boat.")
        ),
    )
    monkeypatch.setattr(capy, "reply_frames", reply)

    def gain(*_: object, **__: object) -> int:
        return 20

    monkeypatch.setattr(capy_module, "gift_hp", gain)

    @asynccontextmanager
    async def typing() -> AsyncGenerator[None]:
        yield

    ctx = SimpleNamespace(
        guild=SimpleNamespace(id=1),
        author=SimpleNamespace(id=7, display_name="Sam"),
        channel=SimpleNamespace(id=10),
        typing=typing,
    )
    asyncio.run(cast("Any", Capy.givecapy.callback)(capy, ctx, gift="a melon"))
    assert wish.await_args is not None
    assert reply.await_args is not None
    assert wish.await_args.kwargs == {"name": "Sam", "gift": "a tiny boat"}
    assert reply.await_args.args[3] == [menus.GIVE, menus.WANTS, menus.MUSEUM]
    assert messages.COMBO_INVITE not in reply.await_args.args[1][0]
    assert messages.SCENE_INVITE not in reply.await_args.args[1][0]


def test_faint_does_not_invite_a_combo(monkeypatch: pytest.MonkeyPatch) -> None:
    capy = stub_capy([])

    def loss(*_: object, **__: object) -> int:
        return -20

    def faint(*_: object, **__: object) -> bool:
        return True

    monkeypatch.setattr(capy_module, "gift_hp", loss)
    monkeypatch.setattr(capy_module, "faint_rolled", faint)
    result = capy.apply_gift(
        1, 7, "a rock", GiftJudgement(1, food=False, wish=False, reaction="Rock.")
    )
    assert result.fainted
    assert messages.COMBO_INVITE not in " ".join(result.frames)
    assert messages.SCENE_INVITE not in " ".join(result.frames)
