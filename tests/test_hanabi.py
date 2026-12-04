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
        # Seat 0 clues seat 1 who holds [Red 4 (3), Red 2 (1), Blue 2 (16)]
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

        # Number play clues: 2 touching single card outside slot 0 signals that slot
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
        # Touching slot 0 does not trigger number play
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

        # Remember colour: false if newest touched card is not next rank of that colour
        rem_rules = Rules(remember_colour=True)
        assert not false_remembered_colour(("color", 0, 1), board, rem_rules)
        # Seat 2's newest White is White 3 (22), while White stack is 0 (needs White 1)
        assert false_remembered_colour(("color", 4, 2), board, rem_rules)

    def test_bots_complete_legal_games_across_table_sizes(self) -> None:
        for players in (2, 3, 4, 5):
            rng = random.Random(100 + players)
            seats = tuple(Seat(f"Bot{i}") for i in range(players))
            state = deal(seats, rng, Rules(remember_colour=players >= 4))
            turns = 0
            while not over(state.board):
                advice = memory_move(state)
                state.step(advice.move)
                turns += 1
                assert turns < 200
            assert score(state.board) >= 10

    def test_multiplayer_public_view_never_leaks_hidden_cards(self) -> None:
        rng = random.Random(7)
        seats = (Seat("Alice", 1), Seat("Bob", 2))
        state = deal(seats, rng)
        public = text.render_public_multiplayer(state, [])
        assert "Alice" in public and "Bob" in public
        # No card faces should appear before any clues are given
        for hand in state.board.h:
            for card in hand:
                assert text.card_badge(card) not in public

        # Private view for Alice shows Bob's hand, not Alice's own cards
        alice_view = text.render_player_view(state, 0, [], solo=False)
        for card in state.board.h[1]:
            assert text.card_badge(card) in alice_view
        assert "Your hand" in alice_view
        assert "❔" in alice_view

    def test_clue_preview_and_slot_analysis(self) -> None:
        rng = random.Random(12)
        state = deal((Seat("You", 1), Seat("Alex")), rng)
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

    async def test_solo_start_move_advances_bots_and_updates_view(self) -> None:
        cog, _ = self._make_cog(seed=5)
        ctx = FakeContext(FakeUser(1, "Ada"))
        await cog.hanabi.callback(cog, as_ctx(ctx), args="")

        session = cog.sessions.get(1)
        assert session is not None
        assert session.phase is HanabiPhase.PLAYING
        assert session.state is not None
        assert session.state.players == 3
        assert isinstance(session.view, hanabi.HanabiPlayView)
        assert session.view.timeout == hanabi.IDLE_SECONDS

        # Non-player cannot act on Ada's solo game
        stranger = FakeInteraction(FakeUser(999, "Stranger"))
        await cog.handle_move_interaction(
            as_interaction(stranger), session, 0, ("play", 0), ephemeral=False
        )
        assert stranger.response.sent
        assert stranger.response.sent[0][1] is True
        assert len(session.state.history) == 0

        # Ada gives a legal clue; bots Alex & Bea take their turns automatically
        advice = memory_move(session.state)
        ada = FakeInteraction(FakeUser(1, "Ada"))
        await cog.handle_move_interaction(
            as_interaction(ada), session, 0, advice.move, ephemeral=False
        )
        assert ada.response.edited
        # Turn returned to seat 0 (or game ended) after 1 human + 2 bot turns
        assert len(session.state.history) == 3
        assert session.state.board.p == 0
        assert len(session.recent) == 3

    async def test_lobby_lifecycle_join_add_bot_start_and_stop(self) -> None:
        cog, _ = self._make_cog(seed=8)
        ada = FakeUser(1, "Ada")
        ben = FakeUser(2, "Ben")
        ctx = FakeContext(ada)

        await cog.hanabi.callback(cog, as_ctx(ctx), args="lobby")
        session = cog.sessions.get(1)
        assert session is not None
        assert session.phase is HanabiPhase.LOBBY
        assert isinstance(session.view, hanabi.HanabiLobbyView)

        # Ben joins
        join_ix = FakeInteraction(ben)
        await session.view._join(as_interaction(join_ix))
        assert len(session.lobby_seats) == 2

        # Host adds a bot
        bot_ix = FakeInteraction(ada)
        await session.view._add_bot(as_interaction(bot_ix))
        assert len(session.lobby_seats) == 3
        assert session.lobby_seats[2].is_bot

        # Host starts multiplayer game (2 humans + 1 bot) -> public card hides hands
        start_ix = FakeInteraction(ada)
        await session.view._start(as_interaction(start_ix))
        assert session.phase is HanabiPhase.PLAYING
        assert isinstance(session.view, hanabi.HanabiPublicView)

        # Seated player can stop the game
        await cog.hanabi.callback(cog, as_ctx(FakeContext(ben)), args="stop")
        assert 1 not in cog.sessions
        assert session.phase is HanabiPhase.ENDED
        assert session.abandoned

    async def test_text_move_and_stale_session_replacement(self) -> None:
        cog, _ = self._make_cog(seed=11)
        ada = FakeUser(1, "Ada")
        ctx = FakeContext(ada)
        await cog.hanabi.callback(cog, as_ctx(ctx), args="2")
        session = cog.sessions[1]
        assert session.state is not None
        assert session.state.players == 2

        # Text move works for current player
        await cog.hanabi.callback(cog, as_ctx(FakeContext(ada)), args="play 1")
        assert len(session.state.history) == 2  # Ada + Alex

        # While live, a second ?hanabi is blocked
        ctx2 = FakeContext(ada)
        await cog.hanabi.callback(cog, as_ctx(ctx2), args="")
        assert cog.sessions[1] is session

        # Once idle past IDLE_SECONDS, a new ?hanabi closes old view and starts fresh
        old_view = session.view
        session.moved = time.monotonic() - hanabi.IDLE_SECONDS - 10
        await cog.hanabi.callback(cog, as_ctx(FakeContext(ada)), args="3")
        assert cog.sessions[1] is not session
        assert old_view is not None and old_view.closed

    async def test_game_over_records_news_and_clears_session(self) -> None:
        cog, store = self._make_cog(seed=13)
        ada = FakeUser(1, "Ada")
        await cog.hanabi.callback(cog, as_ctx(FakeContext(ada)), args="2")
        session = cog.sessions[1]
        assert session.state is not None
        # Force last fuse and unplayable card in slot 0 so playing slot 0 ends game
        session.state.board.f = 1
        session.state.board.h[0][0] = 4  # Red 5 while Red stack is 0
        ix = FakeInteraction(ada)
        await cog.handle_move_interaction(
            as_interaction(ix), session, 0, ("play", 0), ephemeral=False
        )
        assert 1 not in cog.sessions
        assert session.phase is HanabiPhase.ENDED
        assert isinstance(session.view, hanabi.HanabiEndView)
        assert len(store.news) == 1
        assert "0/25" in store.news[0][2]


if __name__ == "__main__":
    unittest.main()
