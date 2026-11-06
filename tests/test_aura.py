import asyncio
import random
import sqlite3
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast, override
from unittest.mock import AsyncMock, patch

from friendbot import menus, messages, ui
from friendbot.ask import CAPY_ETHOS, Ask, LlmError
from friendbot.aura import (
    MAX_TITLE,
    Aura,
    build_frames,
    clean_title,
    draw_aura,
    fallback_title,
    parse_rating,
    reveal_levels,
)
from friendbot.storage import AuraTitle, CapyEvent, Store

if TYPE_CHECKING:
    import discord


class FakeAsk(Ask):
    def __init__(self, replies: list[str | None]) -> None:
        super().__init__("http://127.0.0.1:1")
        self.replies = replies
        self.prompts: list[str] = []
        self.systems: list[str] = []

    @override
    async def request(
        self,
        chat: list[dict[str, str]],
        max_tokens: int = 120,
        temperature: float | None = None,
    ) -> str:
        self.prompts.append(chat[-1]["content"])
        if chat[0]["role"] == "system":
            self.systems.append(chat[0]["content"])
        del max_tokens, temperature
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if reply is None:
            msg = "down"
            raise LlmError(msg)
        return reply


def rate(base: int, n: int = 50000) -> float:
    rng = random.Random(3)
    return sum(draw_aura(base, rng) >= 9 for _ in range(n)) / n


def test_aura_stays_from_1_to_10() -> None:
    rng = random.Random(1)
    for base in range(1, 11):
        values = {draw_aura(base, rng) for _ in range(3000)}
        assert min(values) >= 1
        assert max(values) <= 10


def test_high_aura_is_rare_at_base_5() -> None:
    assert 0.05 <= rate(5) <= 0.1
    assert rate(1) < 0.001
    assert rate(10) > 0.2


def test_parse_rating() -> None:
    assert parse_rating("7") == 7
    assert parse_rating("<think>2</think> Aura: 9/10") == 9
    assert parse_rating("11") is None
    assert parse_rating("0") is None
    assert parse_rating("big") is None


def test_clean_title() -> None:
    assert clean_title('"Damp Duke of the Pond."\nmore') == "Damp Duke of the Pond"
    assert clean_title("Title: **Holy Baron of Soup**") == "Holy Baron of Soup"
    assert clean_title("x" * (MAX_TITLE + 1)) == ""
    assert clean_title("<@1> Lord") == ""
    assert clean_title("") == ""
    assert len(fallback_title(random.Random(1))) <= MAX_TITLE


def test_meter_fills_step_by_step_to_the_score() -> None:
    assert reveal_levels(9) == [0, 3, 5, 7, 9]
    assert reveal_levels(1) == [0, 1]
    frames = build_frames("Alex", 9, "A line.", "Damp Duke of the Pond")
    assert len(frames) == 6
    assert "?/10" in frames[0]
    assert "░" * 10 in frames[0]
    assert "**9/10**" in frames[-1]
    assert "Damp Duke of the Pond" in frames[-1]
    assert "title" not in build_frames("Alex", 4, "A line.", None)[-1]


def friend(uid: int) -> "discord.abc.User":
    return cast("discord.abc.User", SimpleNamespace(id=uid, display_name="Alex"))


def test_high_aura_stores_title_and_model_down_uses_fallbacks() -> None:
    store = Store(":memory:")
    rng = random.Random(1)
    aura = Aura(store, rng, FakeAsk([None]))
    rng.random = lambda: 0.999999
    frames = asyncio.run(aura.measure(1, friend(5), "hugged a duck"))
    assert "**10/10**" in frames[-1]
    assert any(line in frames[-1] for line in messages.AURA_LINES)
    [title] = store.aura_board(1, 5)
    assert (title.user_id, title.score, title.description) == (5, 10, "hugged a duck")
    assert title.title in frames[-1]
    rng.random = lambda: 0.0
    low = asyncio.run(aura.measure(1, friend(6), "sat"))
    assert "**1/10**" in low[-1]
    titles = store.aura_board(1, 5)
    assert len(titles) == 2
    assert titles[0].user_id == 6
    assert titles[0].score == 1
    assert titles[0].title in low[-1]
    assert "sat" in titles[0].title


def test_model_rates_and_names_the_title() -> None:
    store = Store(":memory:")
    rng = random.Random(1)
    rng.random = lambda: 0.999999
    ask = FakeAsk(["9", "Capy saw it.", "Oily Sovereign of the Eternal Lubrication"])
    _ = asyncio.run(Aura(store, rng, ask).measure(1, friend(5), "oiled the throne"))
    assert (
        store.aura_board(1, 5)[0].title == "Oily Sovereign of the Eternal Lubrication"
    )


def test_auraboard_keeps_the_5_newest_per_server() -> None:
    store = Store(":memory:")
    for i in range(7):
        store.add_aura_title(1, AuraTitle(i, f"T{i}", 9, "d", i))
    store.add_aura_title(2, AuraTitle(9, "Other", 10, "d", 9))
    assert [t.title for t in store.aura_board(1, 5)] == ["T6", "T5", "T4", "T3", "T2"]


def test_museum_ranks_by_score_then_hp_then_age() -> None:
    store = Store(":memory:")
    gifts = [("old", 7, 10), ("rock", 9, -20), ("melon", 9, 30), ("tie", 9, 30)]
    for text, score, hp in gifts:
        _ = store.capy_event(1, CapyEvent(2, "gift", text, hp, score), 100)
    _ = store.capy_event(1, CapyEvent(2, "play", "won", 10), 100)
    _ = store.capy_event(2, CapyEvent(2, "gift", "elsewhere", 1, 10), 100)
    museum = store.capy_museum(1, 10)
    assert [g.text for g in museum] == ["melon", "tie", "rock", "old"]
    assert (museum[0].score, museum[0].hp, museum[0].at) == (9, 30, 100)


def test_old_capy_log_migrates_and_old_gifts_stay_out_of_the_museum(
    tmp_path: Path,
) -> None:
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.executescript(
        """
        CREATE TABLE capy_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT, guild_id INTEGER NOT NULL,
            user_id INTEGER NOT NULL, kind TEXT NOT NULL, text TEXT NOT NULL,
            hp INTEGER NOT NULL);
        INSERT INTO capy_log (guild_id, user_id, kind, text, hp)
            VALUES (1, 2, 'gift', 'old melon', 40);
        """
    ).close()
    old.commit()
    old.close()
    store = Store(path)
    assert store.capy_museum(1, 10) == []
    assert store.capy_extreme_gift(1, best=True) is not None
    _ = store.capy_event(1, CapyEvent(2, "gift", "new melon", 5, 3), 100)
    assert [g.text for g in store.capy_museum(1, 10)] == ["new melon"]


def test_every_score_grants_a_title_and_stores_it() -> None:
    store = Store(":memory:")
    for score in range(1, 11):
        ask = FakeAsk(["5", "A calm duck.", "Royal Auditor of Suspicious Ducks"])
        with patch("friendbot.aura.draw_aura", return_value=score):
            frames = asyncio.run(
                Aura(store, random.Random(4), ask).measure(
                    1, friend(score), "gave a duck a receipt"
                )
            )
        assert "Royal Auditor of Suspicious Ducks" in frames[-1]
        assert f"**{score}/10**" in frames[-1]
        assert all(CAPY_ETHOS in system for system in ask.systems)
        assert len(ask.systems) == len(ask.prompts)
        prompt = ask.prompts[-1]
        assert "gave a duck a receipt" in prompt
        assert "specific to a concrete detail" in prompt
        assert "absurd twist" in prompt
        assert "do not invent facts" in prompt.lower()
    stored = store.aura_board(1, 10)
    assert len(stored) == 10
    assert {title.score for title in stored} == set(range(1, 11))


def test_fallback_title_is_specific_and_safe() -> None:
    title = fallback_title(random.Random(1), "hugged a duck <@everyone> **bold**")
    assert "hugged a duck" in title
    assert "@" not in title
    assert "<" not in title
    assert "*" not in title
    assert "_" not in fallback_title(random.Random(1), "a___duck")
    assert len(fallback_title(random.Random(1), "x" * 300)) <= MAX_TITLE
    assert clean_title(fallback_title(random.Random(1), "🎁"))


def test_auraboard_offers_a_title_action() -> None:
    store = Store(":memory:")
    store.add_aura_title(1, AuraTitle(7, "Duck Auditor", 1, "gave a receipt", 1))
    aura = Aura(store, random.Random(1), FakeAsk([None]))
    send = AsyncMock()
    ctx = SimpleNamespace(guild=SimpleNamespace(id=1), send=send)
    asyncio.run(cast("Any", Aura.auraboard.callback)(aura, ctx))
    assert send.await_args is not None
    view = cast("ui.Card", send.await_args.kwargs["view"])
    assert menus.AURA in view.actions
    assert "Duck Auditor" in view.text
    assert send.await_args.kwargs["allowed_mentions"].to_dict() == ui.NONE.to_dict()


def test_aura_result_offers_another_title_and_board() -> None:
    async def no_sleep(_delay: float) -> None:
        return None

    @asynccontextmanager
    async def typing() -> AsyncGenerator[None]:
        yield

    store = Store(":memory:")
    aura = Aura(
        store, random.Random(1), FakeAsk(["5", "Calm duck.", "Duck Auditor"]), no_sleep
    )
    message = SimpleNamespace(edit=AsyncMock())
    ctx = SimpleNamespace(
        guild=SimpleNamespace(id=1),
        typing=typing,
        reply=AsyncMock(return_value=message),
    )
    member = SimpleNamespace(id=7, display_name="Alex", bot=False)
    with patch("friendbot.aura.draw_aura", return_value=1):
        asyncio.run(
            cast("Any", Aura.aura.callback)(
                aura, ctx, member, description="hugged a duck"
            )
        )
    assert message.edit.await_args is not None
    view = cast("ui.Card", message.edit.await_args.kwargs["view"])
    assert menus.AURA in view.actions
    assert menus.AURABOARD in view.actions
    assert "Duck Auditor" in view.text
    assert (
        message.edit.await_args.kwargs["allowed_mentions"].to_dict()
        == ui.NONE.to_dict()
    )
