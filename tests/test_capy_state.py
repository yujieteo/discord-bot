import random
import sqlite3
from pathlib import Path

from friendbot import caprules, messages
from friendbot.ask import build_messages
from friendbot.capgames import Fetch, Guess, Riddle, pick_game
from friendbot.capy import (
    GiftJudgement,
    parse_gift,
    pick_wish,
    snapshot,
    status_prompt,
)
from friendbot.storage import CapyEvent, Store

PERIOD = caprules.DECAY_SECONDS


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
