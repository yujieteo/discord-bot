import asyncio
import random
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast, override
from unittest.mock import AsyncMock

import pytest

from friendbot import caprules, menus, messages
from friendbot import capy as capy_module
from friendbot.ask import Ask, LlmError
from friendbot.capy import (
    Capy,
    GiftJudgement,
)
from friendbot.storage import CapyEvent, Store

if TYPE_CHECKING:
    from discord.ext import commands

PERIOD = caprules.DECAY_SECONDS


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


def gift_context(user: int = 7, name: str = "Sam") -> SimpleNamespace:
    @asynccontextmanager
    async def typing() -> AsyncGenerator[None]:
        yield

    return SimpleNamespace(
        guild=SimpleNamespace(id=1),
        author=SimpleNamespace(id=user, display_name=name),
        channel=SimpleNamespace(id=10),
        typing=typing,
    )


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

    ctx = gift_context()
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
