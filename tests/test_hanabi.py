import asyncio
import hashlib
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
    SlotInfo,
    SlotRisk,
    apply_move,
    clue_preview,
    convention_slot,
    deal,
    distribution,
    false_remembered_colour,
    legal_move,
    legal_moves,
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


class HanabiCharacterizationTests(unittest.TestCase):
    def test_legal_moves_deduplicates_clues_and_respects_clue_bounds(self) -> None:
        board = Board(
            p=0,
            h=[[0, 1], [5, 6, 10]],
            d=[20],
            t=[0, 0, 0, 0, 0],
            k=8,
            f=3,
            last=-1,
        )
        # Full clues: play only, no discards; seat 1 has Yellow 1, Yellow 2, Green 1
        self.assertEqual(
            legal_moves(board),
            [
                ("play", 0),
                ("play", 1),
                ("color", 1, 1),
                ("color", 2, 1),
                ("rank", 1, 1),
                ("rank", 2, 1),
            ],
        )
        # Zero clues: plays and discards, no clues
        board.k = 0
        self.assertEqual(
            legal_moves(board),
            [("play", 0), ("discard", 0), ("play", 1), ("discard", 1)],
        )
        # Game over: no legal moves
        board.f = 0
        self.assertEqual(legal_moves(board), [])

    def test_distribution_exact_and_infeasible_fallbacks(self) -> None:
        pool = [0] * 25
        pool[0] = 1
        pool[1] = 2
        total, prob = distribution([[0, 1], [0]], pool)
        self.assertEqual(total, 2.0)
        self.assertAlmostEqual(prob[0][1], 1.0)
        self.assertAlmostEqual(prob[1][0], 1.0)

        # Infeasible joint assignment falls back to pool-weighted marginals
        zero_total, fallback = distribution([[0], [0]], pool)
        self.assertEqual(zero_total, 0.0)
        self.assertAlmostEqual(fallback[0][0], 1.0)
        self.assertAlmostEqual(fallback[1][0], 1.0)

        # Zero pool weight in slot falls back to uniform over slot_cards
        empty_pool = [0] * 25
        zero_total2, uniform = distribution([[2, 3]], empty_pool)
        self.assertEqual(zero_total2, 0.0)
        self.assertAlmostEqual(uniform[0][2], 0.5)
        self.assertAlmostEqual(uniform[0][3], 0.5)

    def test_memory_move_endgame_and_clue_branches(self) -> None:
        # 1. Finishing-five clue when two suits at 4 and others at 5
        board = Board(
            p=0,
            h=[[4, 0], [9, 5]],
            d=[1],
            t=[4, 4, 5, 5, 5],
            k=2,
            f=3,
            last=-1,
        )
        state = HanabiState(
            seats=(Seat("P0", 1), Seat("P1", 2)),
            board=board,
            possible=[[[4], [0]], [[1, 9], [5]]],
            literal_possible=[[[4], [0]], [[1, 9], [5]]],
            discards=_sync_discards(board),
            rules=Rules(),
        )
        adv = memory_move(state)
        self.assertEqual(adv.move, ("rank", 5, 1))
        self.assertIn("other five", adv.reason)

        # 2. Last turn with spare fuse picks highest play-odds slot (<100% sure)
        board2 = Board(
            p=0,
            h=[[0, 1, 2], [5, 6, 7]],
            d=[],
            t=[0, 0, 0, 0, 0],
            k=0,
            f=2,
            last=1,
        )
        state2 = HanabiState(
            seats=(Seat("P0", 1), Seat("P1", 2)),
            board=board2,
            possible=[[[1, 2], [0, 1], [0, 1, 2]], [[5], [6], [7]]],
            literal_possible=[[[1, 2], [0, 1], [0, 1, 2]], [[5], [6], [7]]],
            discards=_sync_discards(board2),
            rules=Rules(),
        )
        adv2 = memory_move(state2)
        self.assertEqual(adv2.move, ("play", 1))
        self.assertIn("spare fuse", adv2.reason)

        # 3. Last 2 turns with 3 fuses: final scoring clue vs best-odds play
        board3 = Board(
            p=0,
            h=[[5, 2], [0, 6]],
            d=[],
            t=[0, 0, 0, 0, 0],
            k=1,
            f=3,
            last=2,
        )
        state3 = HanabiState(
            seats=(Seat("P0", 1), Seat("P1", 2)),
            board=board3,
            possible=[[[5, 2], [5, 2]], [[0, 6], [0, 6]]],
            literal_possible=[[[5, 2], [5, 2]], [[0, 6], [0, 6]]],
            discards=_sync_discards(board3),
            rules=Rules(),
        )
        adv3 = memory_move(state3)
        self.assertEqual(adv3.move[2], 1)
        self.assertIn("final teammate", adv3.reason)

        # 4. Save clue on oldest unmarked critical card when no play clue exists
        board4 = Board(
            p=0,
            h=[[1, 2], [4, 7]],
            d=[0, 1, 2, 3],
            t=[0, 0, 0, 0, 0],
            k=4,
            f=3,
            last=-1,
        )
        state4 = HanabiState(
            seats=(Seat("P0", 1), Seat("P1", 2)),
            board=board4,
            possible=[[[1, 2], [2, 3]], [list(range(25)), list(range(25))]],
            literal_possible=[[[1, 2], [2, 3]], [list(range(25)), list(range(25))]],
            discards=_sync_discards(board4),
            rules=Rules(),
        )
        adv4 = memory_move(state4)
        self.assertEqual(adv4.move, ("rank", 5, 1))
        self.assertIn("last copy", adv4.reason)

    def test_memory_move_playout_fingerprints_across_rule_variants(self) -> None:
        expected = [
            (2, Rules(), 21, 69, "293d9f588f571d1f"),
            (3, Rules(number_play=True), 18, 64, "8a7c1adbb8cac3b9"),
            (4, Rules(remember_colour=True), 20, 63, "208edf6b63f5fb13"),
            (
                5,
                Rules(number_play=True, remember_colour=True),
                20,
                56,
                "411757cdfbedbb2d",
            ),
            (3, Rules(use_signal=False), 16, 67, "e4afb89a687137c7"),
        ]
        for idx, (players, rules, exp_score, exp_turns, exp_sha) in enumerate(expected):
            rng = random.Random(2026 + idx)
            seats = tuple(Seat(f"Bot{i}") for i in range(players))
            st = deal(seats, rng, rules)
            trace: list[tuple[object, str]] = []
            while not over(st.board):
                adv = memory_move(st)
                trace.append((adv.move, adv.reason))
                st.step(adv.move)
            digest = hashlib.sha256(repr(trace).encode()).hexdigest()[:16]
            self.assertEqual(score(st.board), exp_score)
            self.assertEqual(len(trace), exp_turns)
            self.assertEqual(digest, exp_sha)

    def test_memory_move_golden_multiseed_traces(self) -> None:
        expected = [
            (2, True, 1, 22, 7, 3, 67, "6ffa7a23d4f3e343"),
            (2, True, 2, 24, 3, 3, 67, "c13695abfb993e52"),
            (2, True, 3, 17, 1, 3, 75, "ffa841d6afb5fc26"),
            (2, False, 1, 17, 5, 3, 71, "c7013b04a2bfaeed"),
            (2, False, 2, 16, 3, 3, 75, "94867771e59b3d8d"),
            (2, False, 3, 12, 4, 3, 75, "cfd9d8e3c7899f09"),
            (3, True, 1, 21, 3, 3, 63, "2f30e1add7380f5c"),
            (3, True, 2, 18, 1, 3, 65, "6dc2e7af82d0581e"),
            (3, True, 3, 20, 1, 3, 64, "edfdaed060701fc9"),
            (3, False, 1, 17, 1, 2, 66, "63d09b6dd239fb73"),
            (3, False, 2, 16, 3, 3, 66, "eb57b2e6ce6be849"),
            (3, False, 3, 17, 1, 3, 65, "6cef220f87999c15"),
            (4, True, 1, 22, 5, 3, 61, "19b21c82dc1d4c01"),
            (4, True, 2, 21, 1, 3, 61, "c1aeaeeabb709ee5"),
            (4, True, 3, 20, 5, 3, 62, "db627b069dd8d1e8"),
            (4, False, 1, 15, 1, 2, 69, "feedf7832342aff4"),
            (4, False, 2, 17, 2, 3, 65, "3bcd28d9e2126a14"),
            (4, False, 3, 14, 1, 3, 68, "594c20079e7c4f5a"),
            (5, True, 1, 21, 1, 3, 55, "3f5bd5a30ecf9a6c"),
            (5, True, 2, 20, 2, 3, 56, "00c8ecebbc8f1dc6"),
            (5, True, 3, 18, 4, 3, 56, "8fc4c40b721f9fb4"),
            (5, False, 1, 15, 1, 2, 60, "520618d3b58e9842"),
            (5, False, 2, 16, 2, 2, 60, "285fba6a41675ed6"),
            (5, False, 3, 15, 0, 3, 60, "437701b168a08094"),
        ]
        for (
            players,
            use_signal,
            seed,
            exp_score,
            exp_clues,
            exp_fuses,
            exp_turns,
            exp_sha,
        ) in expected:
            rng = random.Random(players * 1000 + int(use_signal) * 100 + seed)
            seats = tuple(Seat(f"Bot{i}") for i in range(players))
            st = deal(seats, rng, Rules(use_signal=use_signal))
            trace: list[tuple[object, str]] = []
            while not over(st.board):
                adv = memory_move(st)
                trace.append((adv.move, adv.reason))
                st.step(adv.move)
            digest = hashlib.sha256(repr(trace).encode()).hexdigest()[:16]
            self.assertEqual(score(st.board), exp_score)
            self.assertEqual(st.board.k, exp_clues)
            self.assertEqual(st.board.f, exp_fuses)
            self.assertEqual(len(trace), exp_turns)
            self.assertEqual(digest, exp_sha)

    def test_score_clue_candidate_tiebreak_and_5p_endgame_penalty(self) -> None:
        # 1. Rank-over-color tie-break when both clues score identically for the seat.
        board_tie = Board(
            p=0,
            h=[[1, 2, 3, 6], [0, 7, 12, 17]],
            d=[0, 8, 9, 13, 14],
            t=[0, 0, 0, 0, 0],
            k=4,
            f=3,
            last=-1,
        )
        possible_tie = [
            [[1], [2], [3], [6]],
            [[0, 6], [7], [12], [17]],
        ]
        st_tie = HanabiState(
            seats=(Seat("Bot0"), Seat("Bot1")),
            board=board_tie,
            possible=[list(map(list, h)) for h in possible_tie],
            literal_possible=[list(map(list, h)) for h in possible_tie],
            discards=_sync_discards(board_tie),
            rules=Rules(use_signal=False),
        )
        self.assertEqual(memory_move(st_tie).move, ("rank", 1, 1))

        # 2. 5p endgame extra_play penalty (-10) deprioritizes cluing a second ready
        # card to seat 1 (who only has one turn left) in favour of seat 2's first play.
        board_5p = Board(
            p=0,
            h=[
                [1, 2, 3, 6],
                [0, 5, 7, 8],
                [10, 11, 12, 13],
                [5, 16, 17, 18],
                [10, 21, 22, 23],
            ],
            d=[],
            t=[0, 0, 0, 0, 0],
            k=3,
            f=3,
            last=4,
        )
        possible_5p = [
            [[1], [2], [3], [6]],
            [[0], [5, 7], [7], [8]],
            [[10, 11], [11], [12], [13]],
            [[5], [16], [17], [18]],
            [[10], [21], [22], [23]],
        ]
        st_5p = HanabiState(
            seats=tuple(Seat(f"Bot{i}") for i in range(5)),
            board=board_5p,
            possible=[list(map(list, h)) for h in possible_5p],
            literal_possible=[list(map(list, h)) for h in possible_5p],
            discards=_sync_discards(board_5p),
            rules=Rules(remember_colour=True),
        )
        self.assertEqual(memory_move(st_5p).move, ("rank", 1, 2))

    def test_hidden_hand_lines_covers_tags_notes_and_risk_labels(self) -> None:
        safe = SlotRisk(0.0, 0, 0.0, 0.0, "Copy-safe")
        risky = SlotRisk(1.0, 2, 2.0, 0.0, "Last copy!")
        infos = [
            SlotInfo(0, 0, None, (0,), (1, 2), True, False, False, False, 0.5, risky),
            SlotInfo(
                1, None, 1, (0, 1, 2, 3), (1,), False, True, False, False, 1.0, risky
            ),
            SlotInfo(
                2, None, None, (0, 1), (1, 2, 3, 4), False, False, True, True, 0.0, safe
            ),
            SlotInfo(
                3,
                None,
                None,
                (0, 1, 2, 3, 4),
                (2, 3),
                False,
                False,
                False,
                True,
                0.0,
                safe,
            ),
            SlotInfo(4, 2, 5, (2,), (5,), False, False, False, False, 0.0, risky),
        ]
        lines = text._hidden_hand_lines(infos)
        self.assertEqual(
            lines,
            [
                "**Your hand** *(oldest #1 → newest #5)*",
                "`1` 🟥? · **▶ Play now!** · 1/2",
                "`2` ❔1 · **✓ Ready** · ¬W",
                "`3` ❔ · ♻️ Built · R/Y · ¬5 · Copy-safe",
                "`4` ❔ · ♻️ Blocked · 2/3 · Copy-safe",
                "`5` 🟩5 · Last copy!",
            ],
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
