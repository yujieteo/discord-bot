import asyncio
import random
import sqlite3
import time
from pathlib import Path
from typing import TYPE_CHECKING, cast, override

import discord
import pytest

from friendbot import caprules, messages
from friendbot import capy as capy_module
from friendbot.ask import Ask
from friendbot.capy import Capy, GiftJudgement, fallback_reaction
from friendbot.storage import CapyEvent, Store
from tests.said import said

if TYPE_CHECKING:
    from discord.ext import commands

HOUR = caprules.HOUR
PERIOD = caprules.DECAY_SECONDS
ROCK = GiftJudgement(0, food=False, wish=False, reaction="no.")
MELON = GiftJudgement(9, food=True, wish=False, reaction="nom.")


class Rolls(random.Random):
    def __init__(self, roll: float) -> None:
        super().__init__(2)
        self.roll = roll

    @override
    def random(self) -> float:
        return self.roll


def capy_with(store: Store, rng: random.Random) -> Capy:
    bot = cast("commands.Bot", object())
    return Capy(bot, store, rng, Ask("http://stub"))


def fixed_gift(monkeypatch: pytest.MonkeyPatch, change: int) -> None:
    def fixed(*_: object, **__: object) -> int:
        return change

    monkeypatch.setattr(capy_module, "gift_hp", fixed)


def test_ordinary_damage_alone_never_faints() -> None:
    capy = capy_with(Store(":memory:"), Rolls(0.5))
    now = int(time.time())
    _ = capy.store.capy_state(1, now)
    for user in range(200):
        result = capy.apply_gift(1, user, "a rock", ROCK)
        assert not result.fainted
    state = capy.store.capy_state(1, now)
    assert state.wake is None
    assert state.hp >= caprules.MIN_HP


def test_loss_is_capped_at_ten_percent_and_combo_leaves_it_alone() -> None:
    capy = capy_with(Store(":memory:"), Rolls(0.5))
    now = int(time.time())
    _ = capy.store.capy_state(1, now)
    capy.store.capy_set_combo(1, caprules.Combo(2, now, 99))
    seen: list[int] = []
    for user in range(30):
        result = capy.apply_gift(1, user, "a rock", ROCK)
        seen.append(result.change)
        _ = capy.store.capy_event(1, CapyEvent(1, "play", "won", 300), now)
    assert min(seen) >= -caprules.loss_cap(15)
    assert min(seen) < 0


def test_rare_roll_needs_a_negative_gift_and_a_one_percent_roll() -> None:
    assert caprules.faint_rolled(-1, 0.0099)
    assert not caprules.faint_rolled(-1, 0.01)
    assert not caprules.faint_rolled(0, 0.0)
    assert not caprules.faint_rolled(25, 0.0)


def test_negative_gift_at_one_hp_can_faint_and_wakes_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixed_gift(monkeypatch, -12)
    store = Store(":memory:")
    now = int(time.time())
    _ = store.capy_state(1, now)
    _ = store.capy_event(1, CapyEvent(2, "play", "lost", -500), now)
    assert store.capy_state(1, now).hp == 1
    capy = capy_with(store, Rolls(0.0))
    ugly = GiftJudgement(0, food=False, wish=False, reaction="oh no.")
    result = capy.apply_gift(1, 7, "a rock", ugly)
    assert result.fainted
    assert "capy kills of <@7>: 1" in result.frames[-1]
    assert "60 seconds" in result.frames[-1]
    assert store.capy_state(1, now + 59).wake == now + 60
    woke = store.capy_state(1, now + 60)
    assert (woke.hp, woke.wake) == (300, None)


def test_positive_gift_never_triggers_the_roll(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixed_gift(monkeypatch, 25)
    capy = capy_with(Store(":memory:"), Rolls(0.0))
    now = int(time.time())
    _ = capy.store.capy_state(1, now)
    result = capy.apply_gift(1, 7, "a melon", MELON)
    assert result.change > 0
    assert not result.fainted


def test_six_hour_guard_is_per_server_and_survives_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixed_gift(monkeypatch, -12)
    path = tmp_path / "bot.db"
    store = Store(path)
    _ = store.capy_state(1, 1000)
    _ = store.capy_event(1, CapyEvent(5, "gift", "rock", -5), 1000, faint=True)
    for restart in (store, Store(path)):
        assert not restart.capy_may_faint(1, 1000 + 6 * HOUR - 1)
        assert restart.capy_may_faint(1, 1000 + 6 * HOUR)
        assert restart.capy_may_faint(2, 1001)
    now = int(time.time())
    capy = capy_with(Store(path), Rolls(0.0))
    _ = capy.store.capy_event(
        1, CapyEvent(5, "gift", "rock", -5), now - HOUR, faint=True
    )
    capy = capy_with(Store(path), Rolls(0.0))
    assert not capy.apply_gift(1, 7, "a rock", ROCK).fainted


def test_guard_blocks_the_roll_when_awake(monkeypatch: pytest.MonkeyPatch) -> None:
    fixed_gift(monkeypatch, -12)
    store = Store(":memory:")
    now = int(time.time())
    _ = store.capy_state(1, now - 1000)
    _ = store.capy_event(1, CapyEvent(5, "gift", "rock", -5), now - 1000, faint=True)
    capy = capy_with(store, Rolls(0.0))
    assert capy.store.capy_state(1, now).wake is None
    for user in range(40):
        assert not capy.apply_gift(1, user, "a rock", ROCK).fainted
    assert store.capy_kills_for(5, 1) == 1


def test_hunger_stops_at_the_floor_without_a_faint_or_a_plea(
    tmp_path: Path,
) -> None:
    path = tmp_path / "bot.db"
    _ = Store(path).capy_state(1, 0)
    week = 7 * 24 * HOUR
    state = Store(path).capy_state(1, week)
    assert (state.hp, state.wake) == (caprules.hunger_floor(15), None)
    assert not caprules.hungry(state.hp, caprules.max_hp(15))
    assert caprules.next_beg(state.hp, 300, caprules.Beg(None, 0), week) is None
    assert Store(path).capy_news(1, 0, week) == []
    assert Store(path).capy_state(1, week + HOUR).hp == state.hp


def old_sleep_database(path: Path) -> None:
    db = sqlite3.connect(path)
    db.executescript(
        "CREATE TABLE capy (guild_id INTEGER PRIMARY KEY, hp INTEGER NOT NULL,"
        " since INTEGER NOT NULL, wish TEXT NOT NULL, xp INTEGER NOT NULL DEFAULT 13,"
        " fainted INTEGER);"
        "CREATE TABLE capy_faints (id INTEGER PRIMARY KEY AUTOINCREMENT,"
        " guild_id INTEGER NOT NULL, user_id INTEGER, fainted INTEGER NOT NULL,"
        " channel_id INTEGER, sue_at INTEGER, told INTEGER NOT NULL DEFAULT 0,"
        " sued INTEGER NOT NULL DEFAULT 0);"
        "CREATE TABLE capy_kills (guild_id INTEGER NOT NULL, user_id INTEGER NOT NULL,"
        " n INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (guild_id, user_id));"
        "CREATE TABLE capy_grudge (guild_id INTEGER NOT NULL, user_id INTEGER NOT NULL,"
        " ends INTEGER, PRIMARY KEY (guild_id, user_id));"
        "INSERT INTO capy_kills VALUES (1, 5, 3);"
        "INSERT INTO capy_grudge VALUES (1, 5, 99);"
    ).close()
    stamp = int(time.time())
    db.execute("INSERT INTO capy VALUES (1, 0, 0, 'a melon', 13, ?)", (stamp,)).close()
    db.execute(
        "INSERT INTO capy_faints (guild_id, user_id, fainted) VALUES (1, 5, ?)",
        (stamp,),
    ).close()
    db.commit()
    db.close()


def test_old_sleep_is_cleared_once_and_history_is_kept(tmp_path: Path) -> None:
    path = tmp_path / "bot.db"
    old_sleep_database(path)
    store = Store(path)
    now = int(time.time())
    state = store.capy_state(1, now)
    assert state.hp == 300
    assert state.wake is None
    assert store.capy_kills_for(5, 1) == 3
    assert not store.capy_may_faint(1, now)
    _ = store.capy_event(1, CapyEvent(6, "gift", "rock", -5), now, faint=True)
    again = Store(path)
    assert again.capy_state(1, now + 10).wake == now + caprules.FAINT_SECONDS
    assert again.db.execute("SELECT COUNT(*) FROM capy_grudge").fetchone()[0] == 1


def test_sleep_is_not_extended_by_restart_and_catch_up_wakes_at_full(
    tmp_path: Path,
) -> None:
    path = tmp_path / "bot.db"
    store = Store(path)
    _ = store.capy_state(1, 0)
    _ = store.capy_event(1, CapyEvent(5, "gift", "rock", -5), 100, faint=True)
    for _ in range(3):
        assert Store(path).capy_state(1, 130).wake == 160
    assert Store(path).capy_state(1, 160).hp == 300
    late = Store(path).capy_state(1, 160 + 100 * HOUR)
    assert (late.hp, late.wake) == (caprules.hunger_floor(15), None)


class FakeChannel(discord.abc.Messageable):
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        super().__init__()
        self.sent: list[str] = []

        async def send(content: str | None = None, **kw: object) -> None:
            self.sent.append(said(content, kw.get("view")))

        monkeypatch.setattr(self, "send", send)

    @override
    async def _get_channel(self) -> "discord.abc.MessageableChannel":
        raise NotImplementedError


class FakeBot:
    def __init__(self, channel: FakeChannel) -> None:
        super().__init__()
        self.channel = channel

    def get_channel(self, _: int) -> FakeChannel:
        return self.channel


def test_no_hunger_faint_lines_or_grudge_posts_remain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = Store(":memory:")
    _ = store.capy_state(1, 0)
    store.capy_set_channel(1, 10)
    channel = FakeChannel(monkeypatch)
    bot = cast("commands.Bot", FakeBot(channel))
    capy = Capy(bot, store, random.Random(1), Ask("http://stub"))
    asyncio.run(capy.send_begs(48 * HOUR))
    assert channel.sent == []
    assert not hasattr(capy, "send_faint_lines")
    assert not hasattr(store, "capy_has_grudge")


def test_gift_reactions_come_first_without_slot_numbers() -> None:
    reaction = "the spoon looks at capy. capy looks at the spoon."
    text = messages.gift_result(reaction, -7, 93, 300, 4)
    lines = text.split("\n")
    assert lines[0] == f"🎁 {reaction}"
    assert "93/300 HP" in lines[1]
    assert "🎰" not in text


def test_fallback_reactions_name_the_gift_and_stay_safe() -> None:
    rng = random.Random(3)
    seen = {fallback_reaction("a Spoon!! <@123> [x](http://y)", rng) for _ in range(40)}
    assert len(seen) == len(messages.JUDGE_ASLEEP)
    for line in seen:
        assert line == line.lower()
        assert "spoon" in line
        assert not any(ch in line for ch in "<>[]@*_`")
