import asyncio
import contextlib
import random
import time
import unittest
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast, override
from unittest.mock import AsyncMock, MagicMock, patch

import discord
from discord.ext import commands

from friendbot import (
    arcade,
    arcade_text,
    execute,
    game_text,
    minigames,
    party,
    party_text,
    quip_judge,
    quips,
    say,
    tabletop,
    tabletop_text,
    ui,
)
from friendbot.phases import QuipPhase, SplashPhase
from friendbot.storage import Store
from tests.fakes import Place
from tests.test_tabletop import FakeCard
from tests.test_tabletop import FakeContext as NibbleCtx
from tests.test_tabletop import Game as NibbleGame

if TYPE_CHECKING:
    from friendbot.ask import Ask

type Ctx = commands.Context[commands.Bot]
type Handler = Callable[..., Coroutine[Any, Any, None]]


def cmd_callback(cmd: commands.Command[Any, Any, Any]) -> Handler:
    return cast("Handler", cast("object", cmd.callback))


def make_not_found(
    code: int = 10062, text: str = "Unknown Interaction"
) -> discord.NotFound:
    resp = MagicMock()
    resp.status = 404
    resp.reason = "Not Found"
    return discord.NotFound(resp, {"code": code, "message": text})


def make_http_error(
    status: int = 500, text: str = "Server Error"
) -> discord.HTTPException:
    resp = MagicMock()
    resp.status = status
    resp.reason = text
    return discord.HTTPException(resp, text)


async def instant_sleep(_seconds: float) -> None:
    await asyncio.sleep(0)


async def slow_sleep(_seconds: float) -> None:
    await asyncio.sleep(60)


@dataclass
class FakeUser:
    id: int
    display_name: str = "Friend"
    bot: bool = False


@dataclass
class FakeGuild:
    id: int = 1


class BrokenTyping:
    async def __aenter__(self) -> None:
        raise make_http_error(403, "Missing Permissions")

    async def __aexit__(self, *_args: object) -> None:
        return None


@dataclass
class BasicCtx:
    author: FakeUser
    channel: Place = field(default_factory=lambda: Place(10))
    guild: FakeGuild = field(default_factory=FakeGuild)
    message: object = None
    typing_error: bool = False
    send_error: Exception | None = None
    sent: list[object] = field(default_factory=list[object])

    def typing(self) -> Any:
        if self.typing_error:
            return BrokenTyping()
        return contextlib.nullcontext()

    async def send(self, **kwargs: object) -> MagicMock:
        if self.send_error is not None:
            raise self.send_error
        self.sent.append(kwargs.get("view"))
        msg = MagicMock()
        msg.edit = AsyncMock()
        return msg


def as_ctx(fake: BasicCtx) -> Ctx:
    return cast("Ctx", cast("object", fake))


class FakeAsk:
    def __init__(self, replies: list[str]) -> None:
        self.lock = asyncio.Lock()
        self.replies = list(replies)

    async def request(
        self,
        _chat: list[dict[str, str]],
        _tokens: int,
        _temperature: float | None = None,
    ) -> str:
        await asyncio.sleep(0)
        return self.replies.pop(0) if self.replies else ""


class LlmHygieneAndCjkTests(unittest.TestCase):
    def test_strip_think_handles_closed_case_unclosed_and_orphan_tags(self) -> None:
        assert (
            quip_judge.strip_think("<think>secret plan</think>actual joke")
            == "actual joke"
        )
        assert (
            quip_judge.strip_think("<THINK>loud thought</THINK>\nWINNER: 1")
            == "WINNER: 1"
        )
        assert quip_judge.strip_think("<thought>hmm</thought>soup") == "soup"
        assert quip_judge.strip_think("<reasoning>step 1</reasoning>duck") == "duck"
        assert (
            quip_judge.strip_think("truncated thoughts</think>\nfinal answer")
            == "final answer"
        )
        assert quip_judge.strip_think("<think>ran out of tokens mid thought...") == ""
        assert quip_judge.strip_think("good start <think>unclosed tail") == "good start"

    def test_clean_rival_strips_think_meta_and_preserves_cjk(self) -> None:
        raw = (
            "<think>let me think</think>\nSure! Here's my answer:\n「拿着剪贴板的鸭子」"
        )
        assert quip_judge.clean_rival(raw) == "拿着剪贴板的鸭子"
        assert (
            quip_judge.clean_rival("Answer: **a goose with a law degree**")
            == "a goose with a law degree"
        )
        assert quip_judge.clean_rival("1. 温泉里的水豚") == "温泉里的水豚"
        assert quip_judge.clean_rival("<think>unclosed reasoning only") == ""

    def test_parse_ruling_strips_think_and_handles_reversed_order_and_cjk(self) -> None:
        reply = (
            "<think>Option 2 is boring. WINNER: 2</think>\n"
            "REASON: 这个笑话让橘子晃了一下。\n"
            "WINNER: 1"
        )
        ruling = quip_judge.parse_ruling(reply, 2)
        assert ruling is not None
        assert ruling.winner == 0
        assert ruling.reason == "这个笑话让橘子晃了一下。"
        assert "WINNER" not in ruling.reason

        assert quip_judge.parse_ruling("<think>WINNER: 1\nREASON: oops", 2) is None

    def test_clean_answer_preserves_cjk_unicode_and_truncates_safely(self) -> None:
        cjk = "水豚喜欢泡温泉 ♨️ 日本語テスト 한국어"
        assert quip_judge.clean_answer(cjk) == cjk
        # Mentions, control/BiDi chars, and think tags are stripped cleanly
        dirty = "<think>hidden</think>\u202e@everyone <@123> `code` 你好\u200b世界"
        assert quip_judge.clean_answer(dirty) == "everyone 123 code 你好世界"
        # Long CJK string truncates cleanly to MAX_ANSWER characters
        long_cjk = "水豚泡温泉" * 30
        cleaned = quip_judge.clean_answer(long_cjk)
        assert len(cleaned) == quip_judge.MAX_ANSWER
        assert cleaned == long_cjk[: quip_judge.MAX_ANSWER]
        # Combining marks are normalized (NFC) and never split mid-cluster
        nfd = "a" * 98 + "x\u0301\u0302"
        truncated = quip_judge.clean_answer(nfd)
        assert len(truncated) <= quip_judge.MAX_ANSWER
        assert not truncated.endswith("\u0301")
        # Pure invisible ZWJ returns empty string
        assert quip_judge.clean_answer("\u200d\ufe0f   ") == ""

    def test_party_parsers_support_cjk_separators_and_punctuation(self) -> None:
        assert party.parse_options("吃火锅 还是 吃烧烤\uff1f") == ("吃火锅", "吃烧烤")
        assert party.parse_options("ラーメン | うどん") == ("ラーメン", "うどん")
        assert party.parse_options("cats or dogs?") == ("cats", "dogs")
        assert party.parse_options("same or SAME") is None
        assert party.parse_choices("披萨\uff0c拉面、午睡") == ["披萨", "拉面", "午睡"]
        assert party.parse_choices("pizza, soup or nap") == ["pizza", "soup", "nap"]

    def test_execute_short_name_preserves_cjk_and_escapes_cleanly(self) -> None:
        assert execute.short_name("  水豚大王  ") == "水豚大王"
        assert execute.short_name("カピバラ\u202e") == "カピバラ"
        assert execute.short_name("*capy*") == "*capy*"
        long_cjk = "水" * 60
        assert len(execute.short_name(long_cjk)) == execute.text.MAX_NAME


class MinigamesCommandAndCancelTests(unittest.TestCase):
    def test_all_minigames_ignore_bot_commands_and_handle_cancel(self) -> None:
        rng = random.Random(42)
        games: list[minigames.Game] = [
            minigames.Code(rng),
            minigames.Odd(rng),
            minigames.Sum(rng),
            minigames.Next(rng),
            minigames.Dig(rng),
            minigames.Fruits(rng),
            minigames.Mirror(rng),
        ]
        for game in games:
            # Typing a bot command never ends the game or consumes tries
            tries_before = getattr(game, "tries", getattr(game, "digs", None))
            step_cmd = game.answer("?help")
            assert step_cmd.done is False, type(game).__name__
            assert step_cmd.text == game_text.GAME_IGNORED_COMMAND
            step_ws_cmd = game.answer("  ?stop")
            assert step_ws_cmd.done is False, type(game).__name__
            assert getattr(game, "tries", getattr(game, "digs", None)) == tries_before

            # Typing cancel/stop/quit cleanly exits the game
            step_cancel = game.answer("cancel")
            assert step_cancel.done is True, type(game).__name__
            assert step_cancel.won is False
            assert step_cancel.text == game_text.GAME_CANCELLED

    def test_is_game_message_ignores_commands_and_bots(self) -> None:
        assert minigames.is_game_message("123", 1, 1, 10, 10) is True
        assert minigames.is_game_message("?help", 1, 1, 10, 10) is False
        assert minigames.is_game_message("  ?stop", 1, 1, 10, 10) is False
        assert minigames.is_game_message("123", 1, 1, 10, 10, is_bot=True) is False
        assert minigames.is_game_message("123", 2, 1, 10, 10) is False
        assert minigames.is_game_message("123", 1, 1, 20, 10) is False

    def test_fullwidth_cjk_ime_inputs_work_in_code_and_dig(self) -> None:
        code = minigames.Code(random.Random(0))
        fullwidth = "".join(chr(ord(d) + 0xFEE0) for d in code.secret)
        step = code.answer(fullwidth)
        assert step.done is True and step.won is True

        dig = minigames.Dig(random.Random(0))
        col_ch = chr(ord("a") + dig.spot[0])
        row_ch = str(dig.spot[1] + 1)
        fw_place = chr(ord(col_ch) + 0xFEE0) + chr(ord(row_ch) + 0xFEE0)
        step_dig = dig.answer(fw_place)
        assert step_dig.done is True and step_dig.won is True


class QuipsPacingAttributionAndSafetyTests(unittest.IsolatedAsyncioTestCase):
    async def test_solo_round_clearly_attributes_ai_rival_and_skips_human_win(
        self,
    ) -> None:
        store = Store(":memory:")
        ask = FakeAsk(
            [
                "<think>let me be funny</think>\nAnswer: 「一只拿账单的鸭子」",
                "<think>comparing</think>\nWINNER: 1\nREASON: Capy's rival won fair.",
            ]
        )
        cog = quips.Quips(
            store, random.Random(0), cast("Ask", cast("object", ask)), instant_sleep
        )
        said: list[str] = []

        async def fake_say(
            _ctx: Ctx, body: str, _actions: tuple[ui.Action, ...] = ()
        ) -> None:
            said.append(body)

        cog.say = fake_say  # type: ignore[method-assign]
        game = quips.Round("Test prompt", starter=1)
        game.answers[1] = "my human joke"
        game.names[1] = "capy"  # Human intentionally named "capy"
        await cog.add_rival(game)
        assert game.answers[quips.CAPY] == "一只拿账单的鸭子"
        game.order = [quips.CAPY, 1]

        ctx = BasicCtx(FakeUser(1, "capy"))
        await cog.finish(as_ctx(ctx), game)

        assert said, "expected results message"
        results = said[-1]
        assert "🤖 capy (AI rival)" in results
        assert "by capy" in results  # Human row stays distinct without AI badge
        assert "🤖 Capy (AI rival) joined in" in results
        assert store.quip_top(1, 5) == []  # AI rival win does not award human points
        news = store.capy_news(1, 0, int(time.time()) + 10)
        assert news and "(AI rival)" in news[0]
        store.close()

    async def test_voting_advances_early_when_all_players_vote(self) -> None:
        store = Store(":memory:")
        ask = FakeAsk(["<think>reacting</think>Here is my reaction: Classic joke."])
        cog = quips.Quips(
            store, random.Random(0), cast("Ask", cast("object", ask)), slow_sleep
        )
        said: list[str] = []

        async def fake_say(
            _ctx: Ctx, body: str, _actions: tuple[ui.Action, ...] = ()
        ) -> None:
            said.append(body)

        async def fake_show(*_args: object, **_kwargs: object) -> None:
            await asyncio.sleep(0)

        async def fake_close(_view: ui.Card) -> None:
            await asyncio.sleep(0)

        cog.say = fake_say  # type: ignore[method-assign]
        alice = BasicCtx(FakeUser(1, "Alice"))
        bob = BasicCtx(FakeUser(2, "Bob"))

        with (
            patch.object(ui, "show", fake_show),
            patch.object(quips, "close", fake_close),
        ):
            task = asyncio.create_task(cog.start(as_ctx(alice)))
            await asyncio.sleep(0.01)
            await cog.take_answer(as_ctx(alice), "orange soup")
            await cog.take_answer(as_ctx(bob), "duck lawyer")
            await cog.take_go(as_ctx(alice))
            await asyncio.sleep(0.01)

            game = cog.rounds[10]
            assert game.phase == QuipPhase.VOTES
            # Find each player's opponent index (1-based)
            alice_pick = str(game.order.index(2) + 1)
            bob_pick = str(game.order.index(1) + 1)
            await cog.take_vote(as_ctx(alice), alice_pick)
            assert not game.vote_hurry.is_set()
            await cog.take_vote(as_ctx(bob), bob_pick)
            assert game.vote_hurry.is_set()

            # Must finish immediately rather than waiting 60s
            await asyncio.wait_for(task, timeout=1.0)

        assert any("closed answers early" in m for m in said)
        assert any("all players voted" in m for m in said)
        assert 10 not in cog.rounds
        store.close()

    async def test_quip_cancel_and_expired_interaction_safety(self) -> None:
        store = Store(":memory:")
        ask = FakeAsk([])
        cog = quips.Quips(
            store, random.Random(0), cast("Ask", cast("object", ask)), slow_sleep
        )
        alice = BasicCtx(FakeUser(1, "Alice"), typing_error=True)

        # Expired interaction (NotFound 10062) on ui.show must not crash or leak state
        with patch.object(ui, "show", AsyncMock(side_effect=make_not_found())):
            await cog.start(as_ctx(alice))
        assert 10 not in cog.rounds

        # Expired interaction on say.say must not raise
        with patch.object(say, "say", AsyncMock(side_effect=make_not_found())):
            await cog.say(as_ctx(alice), "hello")

        # Cancel ends active round immediately
        said: list[str] = []

        async def fake_say(
            _ctx: Ctx, body: str, _actions: tuple[ui.Action, ...] = ()
        ) -> None:
            said.append(body)

        cog.say = fake_say  # type: ignore[method-assign]
        with (
            patch.object(ui, "show", AsyncMock()),
            patch.object(quips, "close", AsyncMock(side_effect=make_http_error())),
        ):
            task = asyncio.create_task(cog.start(as_ctx(alice)))
            await asyncio.sleep(0.01)
            await cog.take_cancel(as_ctx(alice))
            await asyncio.wait_for(task, timeout=1.0)
        assert any("cancelled the quip round" in m for m in said)
        assert 10 not in cog.rounds
        store.close()


class PartyPacingHygieneAndSafetyTests(unittest.IsolatedAsyncioTestCase):
    async def test_wyr_early_close_strips_think_and_survives_typing_error(self) -> None:
        store = Store(":memory:")
        ask = FakeAsk(
            ["<think>deep thought</think>\nMy reason: Hot springs have no stairs."]
        )
        cog = party.Party(
            store, random.Random(0), cast("Ask", cast("object", ask)), slow_sleep
        )
        said: list[str] = []

        async def fake_say(
            _ctx: Ctx, body: str, _actions: tuple[ui.Action, ...] = ()
        ) -> None:
            said.append(body)

        cog.say = fake_say  # type: ignore[method-assign]
        alice = BasicCtx(FakeUser(1, "水豚"), typing_error=True)

        wyr_cb = cmd_callback(cog.wyr)
        with (
            patch.object(ui, "show", AsyncMock()),
            patch.object(party, "close", AsyncMock()),
        ):
            task = asyncio.create_task(
                wyr_cb(cog, as_ctx(alice), words="吃火锅 还是 吃烧烤\uff1f")
            )
            await asyncio.sleep(0.01)
            await wyr_cb(cog, as_ctx(alice), words="a")
            await wyr_cb(cog, as_ctx(alice), words="go")
            await asyncio.wait_for(task, timeout=1.0)

        assert any("hot springs have no stairs" in m.casefold() for m in said)
        assert all("<think>" not in m for m in said)
        assert all("my reason:" not in m.casefold() for m in said)
        assert 10 not in cog.polls
        store.close()

    async def test_splash_no_silent_drops_and_cancel_works(self) -> None:
        store = Store(":memory:")
        ask = FakeAsk([])
        cog = party.Party(
            store, random.Random(0), cast("Ask", cast("object", ask)), slow_sleep
        )
        said: list[str] = []

        async def fake_say(
            _ctx: Ctx, body: str, _actions: tuple[ui.Action, ...] = ()
        ) -> None:
            said.append(body)

        cog.say = fake_say  # type: ignore[method-assign]
        loop = asyncio.get_running_loop()
        race = party.Race(
            (1, 2),
            {1: "Ada", 2: "Ben"},
            loop.create_future(),
            loop.create_future(),
        )
        cog.races[10] = race

        ada = BasicCtx(FakeUser(1, "Ada"))
        # Challenger pressing ready gets clear feedback instead of silent drop
        await cog.take_splash(as_ctx(ada), "ready")
        assert said[-1] == party_text.splash_waiting_for("Ben")

        # Hitting before opponent readies up gets clear feedback
        await cog.take_splash(as_ctx(ada), "hit")
        assert said[-1] == party_text.splash_not_ready("Ben")

        # Cancelling during readying cleanly cancels race without waiting 60s
        with (
            patch.object(ui, "show", AsyncMock()),
            patch.object(party, "close", AsyncMock()),
        ):
            task = asyncio.create_task(cog.run_race(as_ctx(ada), race))
            await asyncio.sleep(0.01)
            await cog.take_splash_cancel(as_ctx(ada))
            await asyncio.wait_for(task, timeout=1.0)
        assert race.phase is SplashPhase.NO_SHOW
        assert any("cancelled the splash race" in m for m in said)
        store.close()

    async def test_party_handles_expired_interaction_on_show_and_say(self) -> None:
        store = Store(":memory:")
        cog = party.Party(
            store,
            random.Random(0),
            cast("Ask", cast("object", FakeAsk([]))),
            instant_sleep,
        )
        alice = BasicCtx(FakeUser(1, "Alice"))
        wyr_cb = cmd_callback(cog.wyr)
        with patch.object(ui, "show", AsyncMock(side_effect=make_not_found())):
            await wyr_cb(cog, as_ctx(alice), words="cats or dogs")
        assert 10 not in cog.polls
        with patch.object(say, "say", AsyncMock(side_effect=make_not_found())):
            await cog.say(as_ctx(alice), "test")
        store.close()


class ArcadePacingAndSafetyTests(unittest.IsolatedAsyncioTestCase):
    async def test_ducks_early_start_name_pick_and_invalid_feedback(self) -> None:
        store = Store(":memory:")
        cog = arcade.Arcade(store, random.Random(0), slow_sleep)
        said: list[str] = []

        async def fake_say(
            _ctx: Ctx, body: str, _actions: tuple[ui.Action, ...] = ()
        ) -> None:
            said.append(body)

        async def fast_play(_ctx: Ctx, _pages: list[str], _delay: float) -> None:
            await asyncio.sleep(0)

        cog.say = fake_say  # type: ignore[method-assign]
        cog.play = fast_play  # type: ignore[method-assign]
        alice = BasicCtx(FakeUser(1, "Alice"))

        ducks_cb = cmd_callback(cog.ducks)
        with (
            patch.object(ui, "show", AsyncMock()),
            patch.object(arcade, "close", AsyncMock()),
        ):
            task = asyncio.create_task(ducks_cb(cog, as_ctx(alice)))
            await asyncio.sleep(0.01)
            race = cog.races[10]
            # Invalid lane while open gives ducks_invalid, NOT DUCKS_NONE
            await cog.take_pick(as_ctx(alice), "99")
            assert said[-1] == arcade_text.ducks_invalid(arcade.DUCK_LANES)
            # Picking by duck name works
            duck_name = race.names[0]
            await cog.take_pick(as_ctx(alice), duck_name.lower())
            assert said[-1] == arcade_text.ducks_picked("Alice", duck_name)
            # Starting early advances immediately
            await cog.take_pick(as_ctx(alice), "go")
            await asyncio.wait_for(task, timeout=1.0)

        assert any("started the duck race early" in m for m in said)
        assert any("wins the duck race" in m for m in said)
        assert 10 not in cog.races
        store.close()

    async def test_arcade_play_and_ducks_survive_not_found(self) -> None:
        store = Store(":memory:")
        cog = arcade.Arcade(store, random.Random(0), instant_sleep)
        broken = BasicCtx(FakeUser(1, "Alice"), send_error=make_not_found())
        await cog.play(as_ctx(broken), ["frame 1", "frame 2"], 0.0)
        ducks_cb = cmd_callback(cog.ducks)
        with patch.object(ui, "show", AsyncMock(side_effect=make_not_found())):
            await ducks_cb(cog, as_ctx(broken))
        assert 10 not in cog.races
        store.close()


class TabletopCommandIgnoreCancelAndSafetyTests(unittest.IsolatedAsyncioTestCase):
    @override
    def setUp(self) -> None:
        _ = self.enterContext(
            patch.object(tabletop.messages, "SCRAMBLE_WORDS", ("pear",))
        )
        _ = self.enterContext(patch.object(tabletop_text, "NIBBLE_WORDS", ()))

    async def test_nibble_ignores_bot_commands_and_cancels_on_stop(self) -> None:
        fake = NibbleCtx(FakeCard())
        bot, game = fake.bot, NibbleGame()
        with patch.object(tabletop, "NIBBLE_SECONDS", 1.0):
            running = asyncio.create_task(
                game.run_word(cast("Ctx", cast("object", fake)))
            )
            _ = await asyncio.wait_for(bot.listening.wait(), 1)
            # Bot commands starting with ? are completely ignored
            await bot.message("?help", "Alice")
            await bot.message("  ?stop", "Alice")
            await bot.message("?p", "Alice")
            await bot.message("p", "Alice")
            await bot.message("stop", "Bob")
            await asyncio.wait_for(running, 1)

        assert fake.card.views == ["p _ _ _"]
        assert game.said == [
            (tabletop_text.nibble_cancelled("Bob", "pear"), (tabletop.menus.NIBBLE,))
        ]
        assert bot.listeners == []

    async def test_four_busy_stop_and_not_found_safety(self) -> None:
        store = Store(":memory:")
        cog = tabletop.Tabletop(store, random.Random(0))
        said: list[str] = []

        async def fake_say(
            _ctx: Ctx, body: str, _actions: tuple[ui.Action, ...] = ()
        ) -> None:
            said.append(body)

        cog.say = fake_say  # type: ignore[method-assign]
        board = tabletop.Board((1, 2), ("Ada", "Ben"))
        cog.boards[10] = board

        # Active game immediately reports FOUR_BUSY before MemberConverter
        four_cb = cmd_callback(cog.four)
        nibble_cb = cmd_callback(cog.nibble)
        bystander = BasicCtx(FakeUser(3, "Carl"))
        await four_cb(cog, as_ctx(bystander), who="not_a_real_member")
        assert said[-1] == tabletop_text.FOUR_BUSY

        # Bystander cannot stop someone else's board
        await four_cb(cog, as_ctx(bystander), who="stop")
        assert said[-1] == tabletop_text.four_others(("Ada", "Ben"))
        assert 10 in cog.boards

        # Player can stop the board cleanly even when close raises HTTPException
        board.view = ui.card("board", ui.FRIENDS)
        ada = BasicCtx(FakeUser(1, "Ada"))
        with patch.object(tabletop, "close", AsyncMock(side_effect=make_http_error())):
            await four_cb(cog, as_ctx(ada), who="cancel")
        assert 10 not in cog.boards
        assert said[-1] == tabletop_text.four_stopped("Ada")

        # show_board survives NotFound without crashing
        with patch.object(ui, "show", AsyncMock(side_effect=make_not_found())):
            await cog.show_board(as_ctx(ada), board, "turn")

        # nibble survives send NotFound without leaking self.words
        broken = BasicCtx(FakeUser(1, "Ada"), send_error=make_not_found())
        await nibble_cb(cog, as_ctx(broken))
        assert 10 not in cog.words
        store.close()


class ExecuteSafetyTests(unittest.IsolatedAsyncioTestCase):
    async def test_execute_survives_not_found_during_reveal(self) -> None:
        cog = execute.Execute(random.Random(0), instant_sleep)
        ctx = BasicCtx(FakeUser(1, "水豚"))
        with patch.object(ui, "show", AsyncMock(side_effect=make_not_found())):
            await cog.reveal(as_ctx(ctx), ["one", "two", "three"])


if __name__ == "__main__":
    _ = unittest.main()
