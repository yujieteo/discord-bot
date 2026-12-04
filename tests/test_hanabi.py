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
    COUNTS,
    Board,
    HanabiState,
    Rules,
    Seat,
    apply_move,
    clue_preview,
    convention_slot,
    deal,
    false_remembered_colour,
    legal_move,
    memory_move,
    move_warning,
    over,
    playable,
    quick_play_slot,
    rank,
    score,
    slot_analysis,
    suit,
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
class FakeChannel:
    id: int = 1
    sent: list[object] = field(default_factory=list[object])

    async def send(self, *, view: object, **_kwargs: object) -> FakeMessage:
        self.sent.append(view)
        await asyncio.sleep(0)
        return FakeMessage(Place(self.id))


@dataclass
class FakeContext:
    author: FakeUser
    channel: FakeChannel = field(default_factory=FakeChannel)
    guild: FakeGuild = field(default_factory=FakeGuild)
    sent: list[object] = field(default_factory=list[object])
    last_message: FakeMessage | None = None

    async def send(self, *, view: object, **_kwargs: object) -> FakeMessage:
        self.sent.append(view)
        msg = FakeMessage(Place(self.channel.id))
        self.last_message = msg
        await asyncio.sleep(0)
        return msg


class _DummyHTTP:
    status = 404
    reason = "Unknown Webhook"


@dataclass
class FakeFollowup:
    sent: list[tuple[object, bool]] = field(default_factory=list[tuple[object, bool]])

    async def send(
        self, *, view: object, ephemeral: bool = False, **_kwargs: object
    ) -> None:
        self.sent.append((view, ephemeral))
        await asyncio.sleep(0)


@dataclass
class FakeResponse:
    done: bool = False
    fail_edit: bool = False
    sent: list[tuple[object, bool]] = field(default_factory=list[tuple[object, bool]])
    edited: list[object] = field(default_factory=list[object])

    def is_done(self) -> bool:
        return self.done

    async def defer(self, *, ephemeral: bool = False) -> None:
        _ = ephemeral
        self.done = True
        await asyncio.sleep(0)

    async def send_message(
        self, *, view: object, ephemeral: bool = False, **_kwargs: object
    ) -> None:
        self.done = True
        self.sent.append((view, ephemeral))
        await asyncio.sleep(0)

    async def edit_message(self, *, view: object, **_kwargs: object) -> None:
        if self.fail_edit:
            raise discord.NotFound(
                cast("discord.http.HTTPClient", cast("object", _DummyHTTP())),
                "Unknown Webhook",
            )
        self.done = True
        self.edited.append(view)
        await asyncio.sleep(0)


@dataclass
class FakeInteraction:
    user: FakeUser
    channel: FakeChannel = field(default_factory=FakeChannel)
    response: FakeResponse = field(default_factory=FakeResponse)
    followup: FakeFollowup = field(default_factory=FakeFollowup)


@dataclass
class FakeStore:
    news: list[tuple[int, int, str]] = field(default_factory=list[tuple[int, int, str]])

    def add_news(self, guild_id: int, when: int, body: str) -> None:
        self.news.append((guild_id, when, body))


def as_ctx(fake: FakeContext) -> Ctx:
    return cast("Ctx", cast("object", fake))


def as_interaction(fake: FakeInteraction) -> discord.Interaction:
    return cast("discord.Interaction", cast("object", fake))


def _sync_discards(board: Board) -> list[int]:
    in_hands = [c for hand in board.h for c in hand]
    return [
        COUNTS[rank(c)]
        - int(rank(c) <= board.t[suit(c)])
        - in_hands.count(c)
        - board.d.count(c)
        for c in range(25)
    ]


class HanabiEngineParityTests(unittest.TestCase):
    def _small_board(self) -> Board:
        # Matches engine/src/lib.rs unit tests:
        # seat 0: Red 5 (4), Green 1 (10); seat 1: Red 2 (1), Green 3 (12); deck: Y5 (9)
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

    def test_signal_feasibility_single_copy_exclusion(self) -> None:
        # Matches hanabi-tutor/tests/signal-feasibility.mjs (endgame & midgame)
        for deck, last in (([], 1), ([12, 13, 14, 16, 17], -1)):
            board = Board(
                p=0,
                h=[[15, 4, 0, 1, 2], [5, 6, 7, 10, 11]],
                d=deck,
                t=[4, 5, 5, 5, 5],
                k=3,
                f=1,
                last=last,
            )
            possible = [
                [[4, 15], [4], [0], [1], [2]],
                [[5], [6], [7], [10], [11]],
            ]
            state = HanabiState(
                seats=(Seat("You", 1), Seat("Alex")),
                board=board,
                possible=[list(map(list, h)) for h in possible],
                literal_possible=[list(map(list, h)) for h in possible],
                discards=_sync_discards(board),
                rules=Rules(),
                last_signal=0,
            )
            infos = slot_analysis(state, 0)
            assert infos[0].play_odds == 0.0
            assert not infos[0].signalled
            assert infos[1].play_odds == 1.0
            assert memory_move(state).move == ("play", 1)
            assert quick_play_slot(state, 0) == (1, "ready")

    def test_remembered_colour_stays_fixed_after_duplicate_scores(self) -> None:
        # Matches hanabi-tutor/tests/remembered-colour.mjs
        board = Board(
            p=0,
            h=[[5, 6, 15, 4], [0, 10, 11, 12], [1, 17, 0, 23], [3, 7, 13, 22]],
            d=[2, 8, 9, 14, 16, 18, 19, 20, 21, 24],
            t=[0, 0, 0, 0, 0],
            k=8,
            f=3,
            last=-1,
        )
        state = HanabiState(
            seats=tuple(Seat(f"P{i}", i + 1) for i in range(4)),
            board=board,
            possible=[[list(range(25)) for _ in hand] for hand in board.h],
            literal_possible=[[list(range(25)) for _ in hand] for hand in board.h],
            discards=_sync_discards(board),
            rules=Rules(remember_colour=True),
        )
        assert not false_remembered_colour(("color", 0, 2), state.board, state.rules)
        state.step(("color", 0, 2))
        assert state.possible[2][2] == [0]
        assert state.last_signal is None
        # Seat 1 plays Red 1; Seat 2's slot 2 stays Red 1 (now already built -> 0% play)
        state.step(("play", 0))
        assert state.possible[2][2] == [0]
        infos = slot_analysis(state, 2)
        assert infos[2].play_odds == 0.0
        assert infos[2].spent
        assert move_warning(state, ("play", 2)) is not None

    def test_conventions_default_number_play_and_move_warnings(self) -> None:
        board = Board(
            p=0,
            h=[[0, 4, 10], [3, 1, 15], [20, 21, 22]],
            d=[2, 6, 7],
            t=[1, 0, 0, 0, 0],
            k=7,
            f=3,
            last=-1,
        )
        default_rules = Rules()
        assert convention_slot(("color", 0, 1), board, default_rules) == 1
        assert convention_slot(("rank", 2, 1), board, default_rules) == -1
        num_rules = Rules(number_play=True)
        assert convention_slot(("rank", 2, 1), board, num_rules) == 1

        state = HanabiState(
            seats=(Seat("Ada", 1), Seat("Ben", 2), Seat("Chen", 3)),
            board=board,
            possible=[
                # slot 0 = Red 1 (spent), slot 1 = Red 5 (last copy), slot 2 = Green 1
                [[0], [4], [10]],
                [[3], [1], [15]],
                [[20], [21], [22]],
            ],
            literal_possible=[
                [[0], [4], [10]],
                [[3], [1], [15]],
                [[20], [21], [22]],
            ],
            discards=_sync_discards(board),
            rules=default_rules,
        )
        # Safe ready play -> no warning
        assert move_warning(state, ("play", 2)) is None
        # Safe spent discard -> no warning
        assert move_warning(state, ("discard", 0)) is None
        # 0%-odds play -> warns
        assert move_warning(state, ("play", 0)) is not None
        # Known 100%-last-copy discard (Red 5) -> warns
        assert move_warning(state, ("discard", 1)) is not None
        # Valid colour play clue to Ben (newest Red is Red 2, playable on Red 1) -> safe
        assert move_warning(state, ("color", 0, 1)) is None
        # Bad colour play clue to Ben if newest Red were Red 4 -> warns
        state.board.h[1] = [1, 3, 15]
        assert move_warning(state, ("color", 0, 1)) is not None

    def test_information_hiding_property_across_randomized_midgames(self) -> None:
        for seed in range(20):
            rng = random.Random(500 + seed)
            players = 2 + (seed % 4)
            seats = tuple(Seat(f"P{i}", i + 1) for i in range(players))
            state = deal(seats, rng)
            steps = rng.randint(0, 12)
            for _ in range(steps):
                if over(state.board):
                    break
                state.step(memory_move(state).move)
            if over(state.board):
                continue
            public = text.render_public_table(state, state.history[-4:])
            # Every card whose exact face is NOT publicly known by its holder
            # must never appear as a revealed badge in the public marks section
            marks_section = public.split("\n\n")[1]
            for s, hand in enumerate(state.board.h):
                for slot, card in enumerate(hand):
                    allowed = state.possible[s][slot]
                    suits = {suit(c) for c in allowed}
                    ranks = {rank(c) for c in allowed}
                    if len(suits) > 1 or len(ranks) > 1:
                        slot_line = marks_section.splitlines()[2 * s + 1]
                        token = slot_line.split()[slot]
                        assert text.card_badge(card) not in token

    def test_clue_preview_and_bot_playouts(self) -> None:
        for players in (2, 3, 4, 5):
            rng = random.Random(100 + players)
            seats = tuple(Seat(f"Bot{i}") for i in range(players))
            state = deal(seats, rng, Rules(remember_colour=players >= 4))
            while not over(state.board):
                state.step(memory_move(state).move)
            assert score(state.board) >= 10
        rng = random.Random(12)
        st = deal((Seat("Ada", 1), Seat("Alex")), rng)
        first_card = st.board.h[1][0]
        preview = clue_preview(st, ("color", first_card // 5, 1))
        assert 0 in preview.touched
        assert preview.signal_slot == preview.touched[-1]
        assert preview.signal_playable == playable(
            st.board, st.board.h[1][preview.signal_slot]
        )


class HanabiCogTests(unittest.IsolatedAsyncioTestCase):
    def _make_cog(self, seed: int = 3) -> tuple[hanabi.Hanabi, FakeStore]:
        store = FakeStore()
        cog = hanabi.Hanabi(cast("Store", cast("object", store)), random.Random(seed))
        return cog, store

    async def test_solo_mode_shortcut_quick_play_and_bot_turns(self) -> None:
        cog, _ = self._make_cog(seed=5)
        ada = FakeUser(1, "Ada")
        ctx = FakeContext(ada)
        await cog.hanabi.callback(cog, as_ctx(ctx), args="solo")

        session = cog.sessions[1]
        assert session.phase is HanabiPhase.PLAYING
        assert session.state is not None
        assert session.state.players == 3
        assert session.state.human_count == 1
        assert isinstance(session.view, hanabi.HanabiPlayView)
        assert not session.view.ephemeral

        # Verify Components V2 payload limits and mobile line widths
        comps = session.view.to_components()
        assert comps
        assert session.view.total_children_count <= 40

        # Non-player cannot act on Ada's solo game
        stranger = FakeInteraction(FakeUser(999, "Stranger"))
        await cog.handle_move_interaction(
            as_interaction(stranger),
            session,
            0,
            ("play", 0),
            expected_turn=0,
            ephemeral=False,
        )
        assert stranger.response.sent and stranger.response.sent[0][1] is True
        assert len(session.state.history) == 0

        # Safe advice move commits in 1 tap (no risk confirmation) and advances bots
        advice = memory_move(session.state)
        ada_ix = FakeInteraction(ada)
        await cog.handle_move_interaction(
            as_interaction(ada_ix),
            session,
            0,
            advice.move,
            expected_turn=0,
            ephemeral=False,
        )
        assert len(ada_ix.response.edited) == 1
        assert len(session.state.history) == 3  # Ada + Alex + Bea
        assert session.state.board.p == 0

    async def test_selective_risk_preview_and_confirm_cancel(self) -> None:
        cog, _ = self._make_cog(seed=7)
        ada = FakeUser(1, "Ada")
        await cog.hanabi.callback(cog, as_ctx(FakeContext(ada)), args="2")
        session = cog.sessions[1]
        assert session.state is not None
        # Playing an unclued slot 0 has risky odds -> triggers preview confirm
        ix = FakeInteraction(ada)
        await cog.handle_move_interaction(
            as_interaction(ix),
            session,
            0,
            ("play", 0),
            expected_turn=0,
            ephemeral=False,
        )
        assert len(session.state.history) == 0
        assert len(ix.response.sent) == 1
        confirm_view, is_ephemeral = ix.response.sent[0]
        assert is_ephemeral is True
        assert isinstance(confirm_view, hanabi.HanabiConfirmView)

        # Cancel leaves game state untouched
        cancel_ix = FakeInteraction(ada)
        await confirm_view._cancel(as_interaction(cancel_ix))
        assert len(session.state.history) == 0

        # Confirming commits the risky move and advances bots
        confirm_ix = FakeInteraction(ada)
        await confirm_view._confirm(as_interaction(confirm_ix))
        assert len(session.state.history) == 2

    async def test_concurrent_double_click_executes_only_once(self) -> None:
        cog, _ = self._make_cog(seed=10)
        ada = FakeUser(1, "Ada")
        await cog.hanabi.callback(cog, as_ctx(FakeContext(ada)), args="2")
        session = cog.sessions[1]
        assert session.state is not None
        advice = memory_move(session.state)

        ix1 = FakeInteraction(ada)
        ix2 = FakeInteraction(ada)
        await asyncio.gather(
            cog.handle_move_interaction(
                as_interaction(ix1),
                session,
                0,
                advice.move,
                expected_turn=0,
                ephemeral=False,
            ),
            cog.handle_move_interaction(
                as_interaction(ix2),
                session,
                0,
                advice.move,
                expected_turn=0,
                ephemeral=False,
            ),
        )
        # Exactly one human move + one bot move executed (2, NOT 4!)
        assert len(session.state.history) == 2
        # Second click saw stale expected_turn and got an ephemeral notice
        assert bool(ix1.response.sent) != bool(ix2.response.sent)

    async def test_multiplayer_lobby_private_view_bump_and_expired_fallback(
        self,
    ) -> None:
        cog, _ = self._make_cog(seed=14)
        ada = FakeUser(1, "Ada")
        ben = FakeUser(2, "Ben")
        ctx = FakeContext(ada)
        await cog.hanabi.callback(cog, as_ctx(ctx), args="")
        session = cog.sessions[1]
        assert isinstance(session.view, hanabi.HanabiLobbyView)

        # Ben joins, Ada adds a bot -> 2 humans + 1 bot multiplayer table
        await session.view._join(as_interaction(FakeInteraction(ben)))
        await session.view._add_bot(as_interaction(FakeInteraction(ada)))
        await session.view._start(as_interaction(FakeInteraction(ada)))

        assert session.phase is HanabiPhase.PLAYING
        assert isinstance(session.view, hanabi.HanabiPublicView)
        assert session.state is not None

        # Ada opens private ephemeral view; clues are sorted next-player-first
        peek = FakeInteraction(ada)
        await session.view._peek(as_interaction(peek))
        priv, is_ephemeral = peek.response.sent[0]
        assert is_ephemeral is True
        assert isinstance(priv, hanabi.HanabiPlayView)
        assert priv.timeout == hanabi.EPHEMERAL_TIMEOUT

        # Expired ephemeral webhook falls back cleanly to send_message without raising
        expired = FakeInteraction(ada, response=FakeResponse(fail_edit=True))
        await priv._refresh_view(as_interaction(expired))
        assert len(expired.response.sent) == 1 and expired.response.sent[0][1] is True

        # Bump closes old public view and reposts fresh one to the channel
        old_pub = session.view
        await cog.bump_public(session, cast("discord.abc.Messageable", ctx.channel))
        assert old_pub.closed
        assert len(ctx.channel.sent) == 1
        assert session.view is not old_pub

    async def test_lobby_solo_button_and_idle_replacement_and_game_over(self) -> None:
        cog, store = self._make_cog(seed=17)
        ada = FakeUser(1, "Ada")
        await cog.hanabi.callback(cog, as_ctx(FakeContext(ada)), args="")
        session = cog.sessions[1]
        assert isinstance(session.view, hanabi.HanabiLobbyView)
        await session.view._start_solo(as_interaction(FakeInteraction(ada)))
        assert session.phase is HanabiPhase.PLAYING
        assert session.state is not None
        assert session.state.players == 3 and session.state.human_count == 1

        # Idle replacement closes old view
        old_view = session.view
        session.moved = time.monotonic() - hanabi.IDLE_SECONDS - 5
        await cog.hanabi.callback(cog, as_ctx(FakeContext(ada)), args="2")
        assert old_view is not None and old_view.closed
        session2 = cog.sessions[1]
        assert session2.state is not None

        # Force last fuse + unplayable card and confirm risky play -> game over + news
        session2.state.board.f = 1
        session2.state.board.h[0][0] = 4
        ix = FakeInteraction(ada)
        await cog.handle_move_interaction(
            as_interaction(ix),
            session2,
            0,
            ("play", 0),
            expected_turn=0,
            ephemeral=False,
            confirmed=True,
        )
        assert 1 not in cog.sessions
        assert session2.phase is HanabiPhase.ENDED
        assert isinstance(session2.view, hanabi.HanabiEndView)
        assert len(store.news) == 1
        assert "0/25" in store.news[0][2]


if __name__ == "__main__":
    unittest.main()
