import asyncio
import random
import time
import unittest
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import discord
from discord.ext import commands

from friendbot import hanabi
from friendbot import hanabi_text as text
from friendbot.hanabi_engine import (
    Board,
    Rules,
    Seat,
    apply_move,
    clue_preview,
    convention_slot,
    deal,
    false_remembered_colour,
    legal_move,
    memory_move,
    over,
    playable,
    score,
    slot_analysis,
)
from friendbot.phases import HanabiPhase
from tests.fakes import Place

if TYPE_CHECKING:
    from friendbot.storage import Store

type Ctx = commands.Context[commands.Bot]


@dataclass
class FakeUser:
    id: int
    display_name: str = "Ada"
    bot: bool = False


@dataclass
class FakeGuild:
    id: int = 99


@dataclass
class FakeMessage:
    channel: Place = field(default_factory=lambda: Place(1))
    edits: list[object] = field(default_factory=list[object])

    async def edit(self, *, view: object, **_kwargs: object) -> None:
        self.edits.append(view)
        await asyncio.sleep(0)


@dataclass
class FakeContext:
    author: FakeUser
    channel: Place = field(default_factory=lambda: Place(1))
    guild: FakeGuild = field(default_factory=FakeGuild)
    sent: list[object] = field(default_factory=list[object])
    last_message: FakeMessage | None = None

    async def send(self, *, view: object, **_kwargs: object) -> FakeMessage:
        self.sent.append(view)
        msg = FakeMessage(self.channel)
        self.last_message = msg
        await asyncio.sleep(0)
        return msg


@dataclass
class FakeResponse:
    done: bool = False
    sent: list[tuple[object, bool]] = field(default_factory=list[tuple[object, bool]])
    edited: list[object] = field(default_factory=list[object])

    def is_done(self) -> bool:
        return self.done

    async def send_message(
        self, *, view: object, ephemeral: bool = False, **_kwargs: object
    ) -> None:
        self.done = True
        self.sent.append((view, ephemeral))
        await asyncio.sleep(0)

    async def edit_message(self, *, view: object, **_kwargs: object) -> None:
        self.done = True
        self.edited.append(view)
        await asyncio.sleep(0)


@dataclass
class FakeInteraction:
    user: FakeUser
    channel: Place = field(default_factory=lambda: Place(1))
    response: FakeResponse = field(default_factory=FakeResponse)


@dataclass
class FakeStore:
    news: list[tuple[int, int, str]] = field(default_factory=list[tuple[int, int, str]])

    def add_news(self, guild_id: int, when: int, body: str) -> None:
        self.news.append((guild_id, when, body))


def as_ctx(fake: FakeContext) -> Ctx:
    return cast("Ctx", cast("object", fake))


def as_interaction(fake: FakeInteraction) -> discord.Interaction:
    return cast("discord.Interaction", cast("object", fake))


class HanabiEngineTests(unittest.TestCase):
    def _small_board(self) -> Board:
        # Matches engine/src/lib.rs unit tests:
        # seat 0 holds Red 5 (4), Green 1 (10); seat 1 holds Red 2 (1), Green 3 (12)
        # deck has Yellow 5 (9)
        return Board(
            p=0,
            h=[[4, 10], [1, 12]],
            d=[9],
            t=[0, 0, 0, 0, 0],
            k=7,
            f=3,
            last=-1,
        )

    def test_illegal_clues_are_rejected(self) -> None:
        board = self._small_board()
        assert not legal_move(board, ("rank", 5, 1))
        assert not legal_move(board, ("rank", 2, 0))
        assert legal_move(board, ("rank", 2, 1))
        nxt = apply_move(board, ("rank", 2, 1))
        assert nxt.k == 6
        assert nxt.p == 1

    def test_fifth_awards_clue_and_final_draw_grants_full_round(self) -> None:
        board = self._small_board()
        board.t[0] = 4
        b1 = apply_move(board, ("play", 0))
        assert b1.t[0] == 5
        assert b1.k == 8
        assert b1.last == 2
        assert b1.h[0] == [10, 9]
        assert not legal_move(b1, ("discard", 0))
        b2 = apply_move(b1, ("color", 2, 0))
        assert b2.last == 1
        b3 = apply_move(b2, ("discard", 1))
        assert over(b3)
        assert not legal_move(b3, ("play", 0))

    def test_third_missed_play_ends_game_with_zero_score(self) -> None:
        board = self._small_board()
        board.f = 1
        b1 = apply_move(board, ("play", 0))
        assert over(b1)
        assert score(b1) == 0

    def test_conventions_default_number_play_and_remember_colour(self) -> None:
        board = Board(
            p=0,
            h=[[0, 5, 10], [3, 1, 16], [20, 21, 22]],
            d=[2, 6, 7],
            t=[1, 0, 0, 1, 0],
            k=8,
            f=3,
            last=-1,
        )
        default_rules = Rules()
        assert convention_slot(("color", 0, 1), board, default_rules) == 1
        assert convention_slot(("rank", 2, 1), board, default_rules) == -1
        assert convention_slot(("color", 4, 2), board, default_rules) == -1

        num_rules = Rules(number_play=True)
        board_single_two = Board(
            p=0,
            h=[[0, 5, 10], [3, 1, 15], [20, 21, 22]],
            d=[2, 6, 7],
            t=[1, 0, 0, 0, 0],
            k=8,
            f=3,
            last=-1,
        )
        assert convention_slot(("rank", 2, 1), board_single_two, num_rules) == 1
        board_slot0 = Board(
            p=0,
            h=[[0, 5, 10], [1, 3, 15], [20, 21, 22]],
            d=[2, 6, 7],
            t=[1, 0, 0, 0, 0],
            k=8,
            f=3,
            last=-1,
        )
        assert convention_slot(("rank", 2, 1), board_slot0, num_rules) == -1

        rem_rules = Rules(remember_colour=True)
        assert not false_remembered_colour(("color", 0, 1), board, rem_rules)
        assert false_remembered_colour(("color", 4, 2), board, rem_rules)

    def test_tutor_policy_completes_legal_games_across_table_sizes(self) -> None:
        for players in (2, 3, 4, 5):
            rng = random.Random(100 + players)
            seats = tuple(Seat(f"P{i}", i + 1) for i in range(players))
            state = deal(seats, rng, Rules(remember_colour=players >= 4))
            turns = 0
            while not over(state.board):
                advice = memory_move(state)
                state.step(advice.move)
                turns += 1
                assert turns < 200
            assert score(state.board) >= 10

    def test_public_table_never_leaks_hidden_cards(self) -> None:
        rng = random.Random(7)
        seats = (Seat("Alice", 1), Seat("Bob", 2))
        state = deal(seats, rng)
        public = text.render_public_table(state, [])
        assert "Alice" in public and "Bob" in public
        for hand in state.board.h:
            for card in hand:
                assert text.card_badge(card) not in public

        alice_priv = text.render_private_view(state, 0, [])
        for card in state.board.h[1]:
            assert text.card_badge(card) in alice_priv
        assert "Your hand" in alice_priv
        assert "❔" in alice_priv

    def test_clue_preview_and_slot_analysis(self) -> None:
        rng = random.Random(12)
        state = deal((Seat("Ada", 1), Seat("Ben", 2)), rng)
        infos = slot_analysis(state, 0)
        assert len(infos) == 5
        assert all(not info.signalled for info in infos)
        first_card = state.board.h[1][0]
        preview = clue_preview(state, ("color", first_card // 5, 1))
        assert 0 in preview.touched
        assert preview.signal_slot == preview.touched[-1]
        assert preview.signal_playable == playable(
            state.board, state.board.h[1][preview.signal_slot]
        )


class HanabiCogTests(unittest.IsolatedAsyncioTestCase):
    def _make_cog(self, seed: int = 3) -> tuple[hanabi.Hanabi, FakeStore]:
        store = FakeStore()
        cog = hanabi.Hanabi(cast("Store", cast("object", store)), random.Random(seed))
        return cog, store

    async def _start_three_player(
        self, cog: hanabi.Hanabi
    ) -> tuple[hanabi.HanabiSession, FakeUser, FakeUser, FakeUser, FakeContext]:
        ada = FakeUser(1, "Ada")
        ben = FakeUser(2, "Ben")
        chen = FakeUser(3, "Chen")
        ctx = FakeContext(ada)
        await cog.hanabi.callback(cog, as_ctx(ctx), args="")
        session = cog.sessions[1]
        assert isinstance(session.view, hanabi.HanabiLobbyView)
        await session.view._join(as_interaction(FakeInteraction(ben)))
        await session.view._join(as_interaction(FakeInteraction(chen)))
        await session.view._start(as_interaction(FakeInteraction(ada)))
        return session, ada, ben, chen, ctx

    async def test_lobby_opens_by_default_and_plays_privately_in_channel(self) -> None:
        cog, _ = self._make_cog(seed=5)
        session, ada, ben, chen, ctx = await self._start_three_player(cog)

        assert session.phase is HanabiPhase.PLAYING
        assert session.state is not None
        assert isinstance(session.view, hanabi.HanabiPublicView)
        assert session.view.timeout == hanabi.IDLE_SECONDS

        # Public channel card hides all hands
        public_body = session.view.render_body()
        for hand in session.state.board.h:
            for card in hand:
                assert text.card_badge(card) not in public_body

        # Clicking "My view & play" sends an ephemeral private table for Ada
        peek_ada = FakeInteraction(ada)
        await session.view._peek(as_interaction(peek_ada))
        assert len(peek_ada.response.sent) == 1
        ada_view, is_ephemeral = peek_ada.response.sent[0]
        assert is_ephemeral is True
        assert isinstance(ada_view, hanabi.HanabiPrivateView)
        ada_body = ada_view.render_body()
        for card in session.state.board.h[1]:
            assert text.card_badge(card) in ada_body
        for card in session.state.board.h[2]:
            assert text.card_badge(card) in ada_body

        # Non-seated spectator cannot open a private view
        stranger = FakeInteraction(FakeUser(999, "Stranger"))
        await session.view._peek(as_interaction(stranger))
        assert stranger.response.sent[0][1] is True
        assert not isinstance(stranger.response.sent[0][0], hanabi.HanabiPrivateView)

        # Non-acting player (Ben) cannot move on Ada's turn
        ben_ix = FakeInteraction(ben)
        await cog.handle_move(as_interaction(ben_ix), session, 1, ("play", 0))
        assert ben_ix.response.sent
        assert len(session.state.history) == 0

        # Ada acts from her private ephemeral view; turn advances to Ben
        advice = memory_move(session.state)
        ada_ix = FakeInteraction(ada)
        await cog.handle_move(as_interaction(ada_ix), session, 0, advice.move)
        assert len(session.state.history) == 1
        assert session.state.board.p == 1
        assert len(ada_ix.response.edited) == 1
        # Public channel card updated to show Ben's turn
        assert ctx.last_message is not None and len(ctx.last_message.edits) == 1
        assert "Ben" in session.view.render_body()
        assert chen.id == 3

    async def test_text_move_and_stop_and_stale_replacement(self) -> None:
        cog, _ = self._make_cog(seed=9)
        session, ada, ben, _, _ = await self._start_three_player(cog)
        assert session.state is not None

        # Keyboard move works for active player
        await cog.hanabi.callback(cog, as_ctx(FakeContext(ada)), args="play 1")
        assert len(session.state.history) == 1
        assert session.state.board.p == 1

        # While live, a second ?hanabi is blocked
        await cog.hanabi.callback(cog, as_ctx(FakeContext(ada)), args="")
        assert cog.sessions[1] is session

        # Once idle past IDLE_SECONDS, a new ?hanabi closes old view and opens lobby
        old_view = session.view
        session.moved = time.monotonic() - hanabi.IDLE_SECONDS - 10
        await cog.hanabi.callback(cog, as_ctx(FakeContext(ben)), args="")
        assert cog.sessions[1] is not session
        assert old_view is not None and old_view.closed

        # Seated player can stop the lobby
        await cog.hanabi.callback(cog, as_ctx(FakeContext(ben)), args="stop")
        assert 1 not in cog.sessions

    async def test_game_over_records_news_and_clears_session(self) -> None:
        cog, store = self._make_cog(seed=13)
        session, ada, _, _, _ = await self._start_three_player(cog)
        assert session.state is not None
        session.state.board.f = 1
        session.state.board.h[0][0] = 4  # Red 5 while Red stack is 0

        ada_ix = FakeInteraction(ada)
        await cog.handle_move(as_interaction(ada_ix), session, 0, ("play", 0))
        assert 1 not in cog.sessions
        assert session.phase is HanabiPhase.ENDED
        assert isinstance(session.view, hanabi.HanabiEndView)
        assert len(store.news) == 1
        assert "0/25" in store.news[0][2]


if __name__ == "__main__":
    unittest.main()
