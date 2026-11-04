import asyncio
import random
import sqlite3
import time
from pathlib import Path
from typing import TYPE_CHECKING, cast

import discord
import pytest

from friendbot import caprules, messages
from friendbot.ask import Ask
from friendbot.capy import Capy, GiftJudgement
from friendbot.storage import CapyEvent, Store
from tests.said import said

if TYPE_CHECKING:
    from discord.ext import commands

HOUR = caprules.HOUR
DAY = caprules.GRUDGE_SECONDS
PERIOD = caprules.DECAY_SECONDS
ROCK = GiftJudgement(0, food=False, wish=False, reaction="No.")


class FakeChannel(discord.abc.Messageable):
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.sent: list[str] = []

        async def send(content: str | None = None, **kw: object) -> None:
            self.sent.append(said(content, kw.get("view")))

        monkeypatch.setattr(self, "send", send)

    async def _get_channel(self) -> discord.abc.MessageableChannel:
        raise NotImplementedError


class FakeGuild:
    def __init__(self, members: set[int]) -> None:
        self.members = members

    def get_member(self, user: int) -> int | None:
        return user if user in self.members else None


class FakeBot:
    def __init__(self, channel: FakeChannel, members: set[int]) -> None:
        self.channel = channel
        self.guild = FakeGuild(members)

    def get_channel(self, _: int) -> FakeChannel:
        return self.channel

    def get_guild(self, _: int) -> FakeGuild:
        return self.guild


def fake_capy(channel: FakeChannel, store: Store, members: set[int]) -> Capy:
    bot = cast("commands.Bot", FakeBot(channel, members))
    return Capy(bot, store, random.Random(1), Ask("http://stub"))


def kill(store: Store, user: int, now: int, sue_at: int) -> None:
    store.capy_event(1, CapyEvent(user, "gift", "rock", -500), now)
    store.capy_record_kill(1, user, 10, now, sue_at)


def fed_store(*feeders: int, now: int = 0) -> Store:
    store = Store(":memory:")
    store.capy_state(1, now)
    store.capy_set_channel(1, 10)
    for user in feeders:
        store.capy_event(1, CapyEvent(user, "gift", "melon", 0), now)
    return store


def test_grudge_lasts_a_day_and_a_gift_does_not_end_it() -> None:
    store = fed_store()
    kill(store, 5, 0, 10 * HOUR)
    kill(store, 6, HOUR, 10 * HOUR)
    assert store.capy_has_grudge(1, 5, 0)
    assert store.capy_has_grudge(1, 6, HOUR)
    assert not store.capy_has_grudge(2, 5, 0)
    store.capy_event(1, CapyEvent(5, "gift", "melon", 50), 2 * HOUR)
    assert store.capy_has_grudge(1, 5, 2 * HOUR)
    assert store.capy_has_grudge(1, 5, DAY - 1)
    assert not store.capy_has_grudge(1, 5, DAY)
    assert store.capy_has_grudge(1, 6, DAY)
    kill(store, 5, DAY, 10 * HOUR)
    assert store.capy_has_grudge(1, 5, 2 * DAY - 1)
    assert not store.capy_has_grudge(1, 5, 2 * DAY)


def test_old_grudge_rows_get_an_end_time(tmp_path: Path) -> None:
    path = tmp_path / "bot.db"
    db = sqlite3.connect(path)
    db.executescript(
        "CREATE TABLE capy_grudge (guild_id INTEGER NOT NULL,"
        " user_id INTEGER NOT NULL, PRIMARY KEY (guild_id, user_id));"
        "CREATE TABLE capy_faints (id INTEGER PRIMARY KEY AUTOINCREMENT,"
        " guild_id INTEGER NOT NULL, user_id INTEGER, fainted INTEGER NOT NULL,"
        " channel_id INTEGER, sue_at INTEGER, told INTEGER NOT NULL DEFAULT 0,"
        " sued INTEGER NOT NULL DEFAULT 0);"
        "INSERT INTO capy_grudge VALUES (1, 5), (1, 6);"
        "INSERT INTO capy_faints (guild_id, user_id, fainted) VALUES (1, 5, 100);"
    )
    db.commit()
    db.close()
    now = int(time.time())
    store = Store(path)
    assert store.capy_has_grudge(1, 5, 100 + DAY - 1)
    assert not store.capy_has_grudge(1, 5, 100 + DAY)
    assert store.capy_has_grudge(1, 6, now + DAY - 5)
    assert not store.capy_has_grudge(1, 6, now + DAY + 5)
    assert Store(path).capy_has_grudge(1, 5, 100 + DAY - 1)


def test_gift_reply_to_a_killer_adds_a_guilt_line() -> None:
    store = fed_store(now=int(time.time()))
    capy = fake_capy(cast("FakeChannel", None), store, set())
    seed = next(
        s
        for s in range(1000)
        if -30
        <= caprules.gift_hp(0, food=False, wish=False, number=15, rng=random.Random(s))
        < 0
    )
    guilt = {messages.grudge_line(line) for line in messages.GRUDGE_LINES}
    capy.rng = random.Random(seed)
    text = capy.apply_gift(1, 7, "a rock", ROCK, 10).frames[-1]
    assert not guilt & set(text.split("\n"))
    store.capy_record_kill(1, 7, 10, int(time.time()), HOUR)
    capy.rng = random.Random(seed)
    text = capy.apply_gift(1, 7, "a rock", ROCK, 10).frames[-1]
    assert guilt & set(text.split("\n"))
    melon = GiftJudgement(10, food=True, wish=True, reaction="Yes.")
    text = capy.apply_gift(1, 7, "a melon", melon, 10).frames[-1]
    assert "+" in text
    assert guilt & set(text.split("\n"))


def test_gift_kill_records_a_grudge_and_a_sue_time() -> None:
    now = int(time.time())
    store = fed_store(now=now)
    store.capy_event(1, CapyEvent(2, "gift", "rock", -99), now)
    capy = fake_capy(cast("FakeChannel", None), store, set())
    capy.rng = random.Random(3)
    while store.capy_state(1, now).wake is None:
        capy.apply_gift(1, 7, "a rock", ROCK, 10)
    assert store.capy_has_grudge(1, 7, now)
    assert store.capy_faints(1, now + caprules.SUE_MIN - 1, sue=True) == []
    [faint] = store.capy_faints(1, now + caprules.SUE_MAX + 5, sue=True)
    assert (faint.user_id, faint.channel_id) == (7, 10)


def test_wake_line_names_the_killer_once(monkeypatch: pytest.MonkeyPatch) -> None:
    store = fed_store()
    kill(store, 5, 0, 10 * HOUR)
    channel = FakeChannel(monkeypatch)
    capy = fake_capy(channel, store, set())
    asyncio.run(capy.send_faint_lines(HOUR - 1))
    assert channel.sent == []
    asyncio.run(capy.send_faint_lines(HOUR))
    asyncio.run(capy.send_faint_lines(HOUR + 300))
    assert channel.sent == [messages.capy_wake_sad("<@5>")]


def test_retirement_stops_automatic_sue_suggestions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = fed_store(6)
    kill(store, 5, 0, HOUR + PERIOD)
    channel = FakeChannel(monkeypatch)
    capy = fake_capy(channel, store, {6})
    asyncio.run(capy.send_faint_lines(HOUR + PERIOD))
    asyncio.run(capy.send_faint_lines(DAY))
    assert channel.sent == [messages.capy_wake_sad("<@5>"), messages.CAPY_NEGLECT]


def test_neglect_faint_posts_once_and_gives_no_kill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "bot.db"
    store = Store(path)
    store.capy_state(1, 0)
    store.capy_set_channel(1, 10)
    state = Store(path).capy_state(1, 2 * PERIOD)
    assert (state.hp, state.wake) == (0, 2 * PERIOD + HOUR)
    channel = FakeChannel(monkeypatch)
    asyncio.run(fake_capy(channel, Store(path), set()).send_faint_lines(3 * PERIOD))
    asyncio.run(fake_capy(channel, Store(path), set()).send_faint_lines(4 * PERIOD))
    assert channel.sent == [messages.CAPY_NEGLECT]
    assert Store(path).capy_top_killers(1, 5) == []
    assert Store(path).capy_faints(1, 10**10, sue=True) == []


def test_long_offline_neglect_posts_one_line(monkeypatch: pytest.MonkeyPatch) -> None:
    store = fed_store()
    late = 48 * HOUR + 30 * 60
    state = store.capy_state(1, late)
    assert state.wake is not None
    assert late < state.wake <= late + HOUR
    channel = FakeChannel(monkeypatch)
    asyncio.run(fake_capy(channel, store, set()).send_faint_lines(late))
    assert channel.sent == [messages.CAPY_NEGLECT]
