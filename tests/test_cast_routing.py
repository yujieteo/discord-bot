import asyncio
import random
import time
from contextlib import nullcontext
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast, override
from unittest.mock import AsyncMock, patch

import pytest

from friendbot.ask import RECENT_TURNS, Ask, LlmError, build_messages
from friendbot.engagement import Turn
from friendbot.imagegen import MAX_QUEUE, Draw, request_for
from friendbot.personas import DEFAULT_PERSONA, PERSONAS, persona_of
from friendbot.storage import CapyEvent, Store
from tests.said import said
from tests.test_imagegen import FakePainter

if TYPE_CHECKING:
    import discord
    from discord.ext import commands


def context(text: str, guild: int | None = 1) -> SimpleNamespace:
    author = SimpleNamespace(id=7, bot=False)
    message = SimpleNamespace(
        id=60,
        content=text,
        author=author,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        reference=None,
    )
    return SimpleNamespace(
        guild=None if guild is None else SimpleNamespace(id=guild),
        author=author,
        message=message,
        me=SimpleNamespace(id=8),
        typing=nullcontext,
        reply=AsyncMock(return_value=SimpleNamespace(id=100)),
    )


def as_ctx(ctx: SimpleNamespace) -> "commands.Context[commands.Bot]":
    return cast("commands.Context[commands.Bot]", ctx)


def previous(store: Store, persona: str = "young_male") -> SimpleNamespace:
    turn = Turn(2, 4, 1, "A", fading=False, hook=False, persona=persona)
    store.add_ask_turn(1, 7, 0, 50, turn)
    return SimpleNamespace(id=50, created_at=datetime(2026, 1, 1, tzinfo=UTC))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Karen, hello", "karen"),
        ("can I talk to Mabel?", "young_female"),
        ("Grandpa, what do you think?", DEFAULT_PERSONA),
        ("my friend Karen likes oranges", "young_male"),
        ("don't switch to Karen", "young_male"),
        ("Pip or Karen?", "young_male"),
        ('the message says "Karen, hello"', "young_male"),
    ],
)
def test_explicit_request_overrides_inherited_persona(text: str, expected: str) -> None:
    async def run() -> None:
        store = Store(":memory:")
        parent = previous(store)
        ask = Ask(store=store, rng=random.Random(1))
        with patch("friendbot.ask.parent_of", return_value=parent):
            turn = await ask.plan(as_ctx(context(text)), [(False, text)])
        assert turn is not None
        assert turn.persona == expected
        assert turn.depth == 3
        assert turn.wording == "A"

    asyncio.run(run())


def test_same_message_id_in_another_server_does_not_inherit() -> None:
    async def run() -> None:
        store = Store(":memory:")
        parent = previous(store, "karen")
        ask = Ask(store=store, rng=random.Random(2))
        original = context("hello")
        turn = store.ask_turn(1, 50)
        assert turn is not None
        ask.remember(as_ctx(original), cast("discord.Message", parent), turn)
        with patch("friendbot.ask.parent_of", return_value=parent):
            new = await ask.plan(as_ctx(context("hello", 2)), [(False, "hello")])
        assert new is not None
        assert new.depth == 1
        assert new.persona == Ask(rng=random.Random(2)).rng.choice(sorted(PERSONAS))

    asyncio.run(run())


def test_dms_honor_names_and_use_bounded_continuity_without_saved_context() -> None:
    async def run() -> None:
        ask = Ask(rng=random.Random(2))
        ctx = as_ctx(context("Mabel, hello", None))
        turn = await ask.plan(ctx, [(False, "Mabel, hello")])
        assert turn is not None
        assert turn.persona == "young_female"
        for number in range(RECENT_TURNS + 10):
            ask.remember(ctx, cast("discord.Message", SimpleNamespace(id=number)), turn)
        assert len(ask.recent) == RECENT_TURNS
        parent = SimpleNamespace(id=RECENT_TURNS + 9, created_at=ctx.message.created_at)
        with patch("friendbot.ask.parent_of", return_value=parent):
            continued = await ask.plan(ctx, [(False, "and then?")])
        assert continued is not None
        assert continued.persona == "young_female"
        assert ask.context_for(ctx, "young_female", "remember my gift?") == ("", "")

    asyncio.run(run())


def test_every_text_card_identifies_the_capy_and_speech_excludes_the_label() -> None:
    async def run() -> None:
        speech = SimpleNamespace(submit=AsyncMock())
        ask = Ask(speech=cast("Any", speech))
        for key, persona in PERSONAS.items():
            ctx = context("hello")
            _ = await ask.reply_with_speech(as_ctx(ctx), "hello.", key)
            card = ctx.reply.await_args.kwargs["view"]
            assert said(None, card) == f"-# {persona.label}\nhello."
            assert speech.submit.await_args.args[1] == "hello."
            assert speech.submit.await_args.args[3] == persona.voice

    asyncio.run(run())


@pytest.mark.parametrize("fail", [False, True])
def test_drawing_uses_requested_capy_and_saves_only_successful_continuity(
    *, fail: bool
) -> None:
    async def run() -> None:
        store = Store(":memory:")
        ask = Ask(store=store)
        sent = None if fail else SimpleNamespace(id=100)
        draw = AsyncMock(return_value=sent)
        ask.drawing = draw
        ctx = context("?ask Karen, draw a duck")
        await cast("Any", Ask.ask.callback)(ask, as_ctx(ctx), text="Karen, draw a duck")
        assert draw.await_args is not None
        assert draw.await_args.args[1:] == ("a duck", "karen")
        turn = store.ask_turn(1, 100)
        assert (turn is None) == fail
        if turn is not None:
            assert turn.persona == "karen"
        ctx.reply.assert_not_awaited()

    asyncio.run(run())


class CapturingAsk(Ask):
    def __init__(self, store: Store, *, fail: bool = False) -> None:
        super().__init__(store=store, rng=random.Random(2))
        self.chat: list[dict[str, str]] = []
        self.fail = fail

    @override
    async def request(
        self,
        chat: list[dict[str, str]],
        max_tokens: int = 120,
        temperature: float | None = None,
    ) -> str:
        del max_tokens, temperature
        self.chat = chat
        if self.fail:
            msg = "offline"
            raise LlmError(msg)
        return "the duck has a chair."


def test_callback_is_consumed_only_after_a_successful_reply_is_sent() -> None:
    async def run() -> None:
        store = Store(":memory:")
        _ = store.capy_state(1, 0)
        _ = store.capy_event(
            1, CapyEvent(7, "gift", "a tiny duck", 1, 5), int(time.time())
        )
        text = "Grandpa, remember my tiny duck gift?"
        ctx = context(text)
        for fail in (True, False):
            ask = CapturingAsk(store, fail=fail)
            with patch("friendbot.ask.walk_chain", return_value=[(False, text)]):
                await cast("Any", Ask.ask.callback)(ask, as_ctx(ctx), text=text)
            assert "a tiny duck" in str(ask.chat)
            assert "a tiny duck" not in ask.chat[0]["content"]
        ask = CapturingAsk(store)
        with patch("friendbot.ask.walk_chain", return_value=[(False, text)]):
            reply, turn = await ask.answer(as_ctx(ctx))
        assert reply
        assert turn is not None
        assert turn.callback == ""
        assert "a tiny duck" not in str(ask.chat)

    asyncio.run(run())


def test_failed_discord_send_does_not_consume_callback() -> None:
    async def run() -> None:
        store = Store(":memory:")
        ask = CapturingAsk(store)
        ctx = context("Grandpa, remember my duck gift?")
        _ = store.capy_state(1, 0)
        _ = store.capy_event(1, CapyEvent(7, "gift", "a duck", 1, 5), int(time.time()))
        ctx.reply.side_effect = RuntimeError("Discord unavailable")
        with (
            patch(
                "friendbot.ask.walk_chain", return_value=[(False, ctx.message.content)]
            ),
            pytest.raises(RuntimeError, match="Discord unavailable"),
        ):
            await cast("Any", Ask.ask.callback)(
                ask, as_ctx(ctx), text=ctx.message.content
            )
        assert not ask.recent
        assert store.ask_turn(1, 100) is None
        assert (
            store.db.execute("SELECT count(*) FROM capy_callbacks").fetchone()[0] == 0
        )

    asyncio.run(run())


def test_named_personas_have_grounding_and_no_unrequested_gift_invitations() -> None:
    for key in PERSONAS:
        system = build_messages([(False, "hello")], persona=key)[0]["content"]
        assert persona_of(key).style in system
        assert "Only supplied evidence establishes a past shared event" in system
        assert "Do not ask for gifts" in system
        assert "do not repeat a recent callback" in system


@pytest.mark.parametrize(
    ("text", "expected"), [("a duck", "young_male"), ("a duck, Mabel", "young_female")]
)
def test_direct_draw_inherits_and_records_capybara(text: str, expected: str) -> None:
    async def run() -> None:
        store = Store(":memory:")
        parent = previous(store)
        ask = Ask(store=store)
        painter = FakePainter()
        draw = Draw(painter)
        draw.turn = ask.plan
        draw.record = ask.remember
        ctx = as_ctx(context(text))
        with patch("friendbot.ask.parent_of", return_value=parent):
            await cast("Any", Draw.draw.callback)(draw, ctx, text=text)
        assert painter.prompts == [request_for("a duck", expected)]
        turn = store.ask_turn(1, 100)
        assert turn is not None
        assert turn.persona == expected
        assert turn.depth == 3

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["down", "busy", "blocked"])
def test_posted_drawing_error_keeps_selected_capybara(failure: str) -> None:
    async def run() -> None:
        store = Store(":memory:")
        ask = Ask(store=store, rng=random.Random(2))
        draw = Draw(FakePainter(fail=failure == "down"))
        if failure == "busy":
            draw.queued = MAX_QUEUE
        ask.drawing = draw.skill
        text = "Karen, draw " + ("naked capy" if failure == "blocked" else "a duck")
        ctx = as_ctx(context(text))
        await cast("Any", Ask.ask.callback)(ask, ctx, text=text)
        turn = store.ask_turn(1, 100)
        assert turn is not None
        assert turn.persona == "karen"
        parent = SimpleNamespace(id=100, created_at=ctx.message.created_at)
        with patch("friendbot.ask.parent_of", return_value=parent):
            next_turn = await ask.plan(ctx, [(False, "try again")])
        assert next_turn is not None
        assert next_turn.persona == "karen"
        reply = cast("AsyncMock", ctx.reply)
        assert reply.await_count == 1
        assert reply.await_args is not None
        assert "karen" in said(None, reply.await_args.kwargs["view"])

    asyncio.run(run())


def test_addressed_stop_skips_hooks_suggestions_and_memory() -> None:
    async def run() -> None:
        store = Store(":memory:")
        parent = previous(store, "karen")
        ask = Ask(store=store)
        ctx = as_ctx(context("Karen, please stop"))
        hook = Turn(2, 1, 1, "B", fading=True, hook=True)
        with (
            patch("friendbot.ask.parent_of", return_value=parent),
            patch("friendbot.ask.plan_turn", return_value=hook),
        ):
            turn = await ask.plan(ctx, [(False, "Karen, please stop")])
        assert turn is not None
        assert not turn.hook
        with patch("friendbot.ask.memory_for") as memory:
            assert ask.context_for(ctx, "karen", "Karen, please stop") == ("", "")
        memory.assert_not_called()

    asyncio.run(run())


def test_unknown_legacy_persona_uses_the_safe_default() -> None:
    async def run() -> None:
        store = Store(":memory:")
        parent = previous(store, "removed_legacy_persona")
        ask = Ask(store=store)
        ctx = as_ctx(context("hello"))
        with patch("friendbot.ask.parent_of", return_value=parent):
            turn = await ask.plan(ctx, [(False, "hello")])
        assert turn is not None
        assert turn.persona == DEFAULT_PERSONA
        assert ask.context_for(ctx, turn.persona, "hello") == ("", "")

    asyncio.run(run())
