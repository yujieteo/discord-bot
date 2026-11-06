import asyncio
import random
from itertools import pairwise
from typing import TYPE_CHECKING, cast, override

import discord
import pytest

from friendbot import caprules, messages
from friendbot.ask import Ask
from friendbot.caprules import HOUR, Beg, next_beg
from friendbot.capy import Capy
from friendbot.storage import CapyEvent, Store
from tests.said import said

if TYPE_CHECKING:
    from discord.ext import commands

TOP = 300
LOW = 59


def test_beg_backoff_is_1_2_4_8_then_8_hours() -> None:
    beg = Beg(None, 0)
    now = 1000
    times: list[int] = []
    while len(times) < 7:
        due = next_beg(LOW, TOP, beg, now)
        if due is not None:
            times.append(now)
            beg = due
        now += 60
    gaps = [(b - a) // HOUR for a, b in pairwise(times)]
    assert times[0] == 1000
    assert gaps == [1, 2, 4, 8, 8, 8]


def test_no_beg_at_or_above_20_percent() -> None:
    assert next_beg(60, TOP, Beg(None, 0), 0) is None
    assert next_beg(TOP, TOP, Beg(0, 3), 100 * HOUR) is None
    assert next_beg(LOW, TOP, Beg(0, 0), HOUR - 1) is None
    assert next_beg(LOW, TOP, Beg(0, 0), HOUR) == Beg(HOUR, 1)


def test_store_beg_state_and_reset_above_20_percent() -> None:
    store = Store(":memory:")
    _ = store.capy_state(1, 0)
    assert store.capy_begs() == []
    store.capy_set_channel(1, 10)
    store.capy_set_channel(1, 11)
    assert store.capy_begs() == [(1, 11, Beg(None, 0))]
    store.capy_set_beg(1, Beg(500, 2))
    _ = store.capy_event(1, CapyEvent(5, "gift", "rock", -50), 0)
    assert store.capy_begs() == [(1, 11, Beg(500, 2))]
    _ = store.capy_event(1, CapyEvent(5, "gift", "melon", 20), 0)
    assert store.capy_begs() == [(1, 11, Beg(None, 0))]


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
    def __init__(self, channel: FakeChannel | None) -> None:
        super().__init__()
        self.channel = channel

    def get_channel(self, _: int) -> FakeChannel | None:
        return self.channel


def fake_capy(channel: FakeChannel | None, store: Store) -> Capy:
    bot = cast("commands.Bot", FakeBot(channel))
    return Capy(bot, store, random.Random(1), Ask("http://stub"))


def hungry_store() -> Store:
    store = Store(":memory:")
    _ = store.capy_state(1, 0)
    store.capy_set_channel(1, 10)
    _ = store.capy_event(1, CapyEvent(5, "gift", "rock", -50), 0)
    return store


def test_send_begs_once_and_survives_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = hungry_store()
    start = caprules.DECAY_SECONDS
    channel = FakeChannel(monkeypatch)
    asyncio.run(fake_capy(channel, store).send_begs(start))
    asyncio.run(fake_capy(channel, store).send_begs(start + 300))
    assert len(channel.sent) == 1
    assert channel.sent[0].split("\n")[0][2:] in messages.BEGS
    assert "50/300 HP" in channel.sent[0]


def test_no_beg_while_fainted(monkeypatch: pytest.MonkeyPatch) -> None:
    store = hungry_store()
    _ = store.capy_event(1, CapyEvent(5, "gift", "rock", -500), 0, faint=True)
    channel = FakeChannel(monkeypatch)
    asyncio.run(fake_capy(channel, store).send_begs(caprules.FAINT_SECONDS - 1))
    assert channel.sent == []
    assert store.capy_begs() == [(1, 10, Beg(None, 0))]


def test_send_begs_skips_missing_channel() -> None:
    store = hungry_store()
    start = caprules.DECAY_SECONDS
    asyncio.run(fake_capy(None, store).send_begs(start))
    assert store.capy_begs() == [(1, 10, Beg(start, 0))]
