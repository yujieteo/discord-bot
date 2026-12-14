"""Pure-Python port of hanabi-tutor rules, conventions, probability, and bot AI.

Domain encodings used throughout this module:
- ``CardId`` (0..24): encoded as ``suit * 5 + (rank - 1)``, where suit is 0..4
  (Red, Yellow, Green, Blue, White) and rank is 1..5.
- ``CardMask``: 25-bit integer bitmask where bit ``1 << card_id`` marks membership.
- Hand order: slot ``0`` is the oldest card (chop) and slot ``-1`` is the newest.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Literal

from friendbot import fast

SUITS: tuple[str, ...] = ("Red", "Yellow", "Green", "Blue", "White")
SUIT_LETTERS: tuple[str, ...] = ("R", "Y", "G", "B", "W")
COUNTS: tuple[int, ...] = (0, 3, 2, 2, 2, 1)
BOT_NAMES: tuple[str, ...] = ("Alex", "Bea", "Chen", "Dara", "Eli")

COLOUR_MASKS: tuple[CardMask, ...] = tuple(31 << (5 * i) for i in range(5))
RANK_MASKS: tuple[CardMask, ...] = (
    0,
    *(sum(1 << (5 * s + r - 1) for s in range(5)) for r in range(1, 6)),
)

MAX_CLUES = 8
MAX_FUSES = 3
MIN_PLAYERS = 2
MAX_PLAYERS = 5

type CardId = int  # 0..24, encoded as suit * 5 + (rank - 1)
type CardMask = int  # 25-bit bitmask: bit (1 << card_id) marks membership
type SeatIndex = int  # 0..players-1 seat index around the table
type Slot = int  # 0..len(hand)-1 hand index (0 = oldest, -1 = newest)
type ClueKind = Literal["color", "rank"]

type PlayMove = tuple[Literal["play"], Slot]
type DiscardMove = tuple[Literal["discard"], Slot]
type ClueMove = tuple[ClueKind, int, SeatIndex]
type Move = PlayMove | DiscardMove | ClueMove


def suit(card: CardId) -> int:
    return card // 5


def rank(card: CardId) -> int:
    return card % 5 + 1


def card_name(card: CardId) -> str:
    return f"{SUITS[suit(card)]} {rank(card)}"


def mask_for(kind: ClueKind, value: int) -> CardMask:
    return RANK_MASKS[value] if kind == "rank" else COLOUR_MASKS[value]


def bit_index(bit: CardMask) -> int:
    return bit.bit_length() - 1


@dataclass(frozen=True, slots=True)
class Seat:
    name: str
    user_id: int | None = None

    @property
    def is_bot(self) -> bool:
        return self.user_id is None


@dataclass(frozen=True, slots=True)
class Rules:
    use_signal: bool = True
    number_play: bool = False
    remember_colour: bool = False


@dataclass(frozen=True, slots=True)
class Material:
    tops: tuple[int, ...]  # highest still-reachable rank (0..5) per suit
    loss: tuple[int, ...]  # length-25 point ceiling lost if last copy of CardId dies
    ceiling: int  # sum(tops): maximum score still achievable


@dataclass(slots=True)
class Board:
    """Mutable Hanabi table state.

    Card IDs are 0..24 (``suit * 5 + rank - 1``). Each hand is ordered from
    oldest card at index ``0`` to newest card at index ``-1``.
    """

    p: SeatIndex  # active player's seat index (0..len(h)-1)
    h: list[list[CardId]]  # hands per seat, oldest (0) to newest (-1)
    d: list[CardId]  # remaining draw deck, next draw at index 0
    t: list[int]  # tableau stack heights per suit (0..5), indexed by suit 0..4
    k: int = MAX_CLUES  # remaining clue tokens (0..MAX_CLUES)
    f: int = MAX_FUSES  # remaining fuse tokens (0..MAX_FUSES; 0 ends game at score 0)
    # Endgame countdown: -1 while deck is non-empty; set to len(h) when the final
    # card is drawn, then decremented after each subsequent turn until 0 ends the game.
    last: int = -1

    def clone(self) -> Board:
        return Board(
            p=self.p,
            h=[hand.copy() for hand in self.h],
            d=self.d.copy(),
            t=self.t.copy(),
            k=self.k,
            f=self.f,
            last=self.last,
        )


def playable(board: Board, card: CardId) -> bool:
    return 0 <= card < 25 and card % 5 == board.t[card // 5]


def score(board: Board) -> int:
    return 0 if board.f == 0 else sum(board.t)


def over(board: Board) -> bool:
    return board.f == 0 or board.last == 0 or sum(board.t) == 25


def legal_move(board: Board, move: Move) -> bool:
    if over(board):
        return False
    actor = board.p
    if move[0] == "play":
        return 0 <= move[1] < len(board.h[actor])
    if move[0] == "discard":
        return board.k < MAX_CLUES and 0 <= move[1] < len(board.h[actor])
    kind, value, target = move
    if board.k == 0 or target == actor or not (0 <= target < len(board.h)):
        return False
    prop = suit if kind == "color" else rank
    return any(prop(c) == value for c in board.h[target])


def _seat_clue_moves(hand: list[CardId], seat: SeatIndex) -> list[ClueMove]:
    """Enumerate distinct legal clues to ``seat`` in ``("color", "rank")`` order.

    Within each clue kind, values appear in oldest-card-first hand order.
    """
    moves: list[ClueMove] = []
    for kind in ("color", "rank"):
        seen = 0
        for card in hand:
            value = suit(card) if kind == "color" else rank(card)
            bit = 1 << value
            if seen & bit:
                continue
            moves.append((kind, value, seat))
            seen |= bit
    return moves


def legal_moves(board: Board) -> list[Move]:
    if over(board):
        return []
    result: list[Move] = []
    actor = board.p
    for slot in range(len(board.h[actor])):
        result.append(("play", slot))
        if board.k < MAX_CLUES:
            result.append(("discard", slot))
    if board.k == 0:
        return result
    for seat, hand in enumerate(board.h):
        if seat != actor:
            result.extend(_seat_clue_moves(hand, seat))
    return result


def apply_move(board: Board, move: Move) -> Board:
    if not legal_move(board, move):
        raise ValueError(f"Illegal Hanabi move: {move!r}")
    nxt = board.clone()
    initial_last = nxt.last
    actor = nxt.p
    kind = move[0]
    if kind in ("color", "rank"):
        nxt.k -= 1
    else:
        slot = move[1]
        card = nxt.h[actor].pop(slot)
        if kind == "discard":
            nxt.k += 1
        else:
            s = suit(card)
            if playable(nxt, card):
                nxt.t[s] += 1
                if nxt.t[s] == 5:
                    nxt.k = min(MAX_CLUES, nxt.k + 1)
            else:
                nxt.f -= 1
        if nxt.d:
            nxt.h[actor].append(nxt.d.pop(0))
            if not nxt.d:
                nxt.last = len(nxt.h)
    if initial_last != -1:
        nxt.last -= 1
    nxt.p = (nxt.p + 1) % len(nxt.h)
    return nxt


def material(stacks: list[int], remaining: list[int]) -> Material:
    tops: list[int] = []
    for s, top in enumerate(stacks):
        height = top
        while height < 5 and remaining[s * 5 + height] > 0:
            height += 1
        tops.append(height)
    loss = [
        max(0, tops[suit(c)] - rank(c) + 1)
        if n == 1 and rank(c) > stacks[suit(c)]
        else 0
        for c, n in enumerate(remaining)
    ]
    return Material(tops=tuple(tops), loss=tuple(loss), ceiling=sum(tops))


def shared_unseen_copies(
    remaining: list[int],
    hands: list[list[CardId]],
    viewer: SeatIndex,
    holder: SeatIndex,
) -> list[int]:
    copies = remaining.copy()
    for seat, hand in enumerate(hands):
        if seat != viewer and seat != holder:
            for card in hand:
                copies[card] -= 1
    return copies


def remembers_colour(rules: Rules, players: int) -> bool:
    return rules.use_signal and rules.remember_colour and players >= 3


def remembered_colour(
    move: Move, board: Board, rules: Rules
) -> tuple[Slot, CardId] | None:
    if move[0] != "color" or not remembers_colour(rules, len(board.h)):
        return None
    colour, seat = move[1], move[2]
    hand = board.h[seat]
    slot = -1
    for i, card in enumerate(hand):
        if suit(card) == colour:
            slot = i
    if slot < 0:
        return None
    height = board.t[colour]
    expected = colour * 5 + height if height < 5 else -1
    return (slot, expected)


def false_remembered_colour(move: Move, board: Board, rules: Rules) -> bool:
    mark = remembered_colour(move, board, rules)
    if mark is None or move[0] != "color":
        return False
    slot, expected = mark
    return board.h[move[2]][slot] != expected


def convention_slot(move: Move, board: Board, rules: Rules) -> Slot:
    if not rules.use_signal or board.last == 1:
        return -1
    if move[0] == "play" or move[0] == "discard":
        return -1
    kind, value, target = move
    if target != (board.p + 1) % len(board.h):
        return -1
    prop = rank if kind == "rank" else suit
    slots = [i for i, card in enumerate(board.h[target]) if prop(card) == value]
    if (
        rules.number_play
        and kind == "rank"
        and 2 <= value <= 4
        and len(slots) == 1
        and slots[0] > 0
    ):
        return slots[0]
    if kind == "color" and slots:
        return slots[-1]
    return -1


def _fallback_distribution(
    allowed: list[list[CardId]], pool: list[int]
) -> list[list[float]]:
    fallback: list[list[float]] = []
    for slot_cards in allowed:
        row = [0.0] * 25
        weights = [max(0, pool[c]) for c in slot_cards]
        denom = sum(weights)
        if denom > 0:
            for c, w in zip(slot_cards, weights, strict=True):
                row[c] = w / denom
        elif slot_cards:
            uniform = 1.0 / len(slot_cards)
            for c in slot_cards:
                row[c] = uniform
        fallback.append(row)
    return fallback


def _advance_prefix(prev: list[float], mask: int) -> list[float]:
    nxt = prev.copy()
    if not mask:
        return nxt
    for state, ways in enumerate(prev):
        if not ways:
            continue
        bits = mask & ~state
        while bits:
            bit = bits & -bits
            nxt[state | bit] += ways
            bits &= bits - 1
    return nxt


def _accumulate_suffix(
    suffix: list[float],
    pref: list[float],
    mask: int,
    card: int,
    prob: list[list[float]],
) -> list[float]:
    nxt = suffix.copy()
    if not mask:
        return nxt
    for state in range(len(suffix)):
        bits = mask & ~state
        while bits:
            bit = bits & -bits
            ways = suffix[state | bit]
            if ways:
                nxt[state] += ways
                prob[bit_index(bit)][card] += pref[state] * ways
            bits &= bits - 1
    return nxt


def distribution(
    allowed: list[list[CardId]], pool: list[int]
) -> tuple[float, list[list[float]]]:
    hand_len = len(allowed)
    if 0 < hand_len <= 6 and len(pool) == 25:
        direct = fast.hanabi_distribution_py(allowed, pool)
        if direct is not None:
            tot, rows = direct
            if tot <= 0.0:
                return 0.0, _fallback_distribution(allowed, pool)
            return tot, rows
        if fast.is_available():
            allowed_masks: list[int] = []
            for slot_cards in allowed:
                m = 0
                for c in slot_cards:
                    m |= 1 << c
                allowed_masks.append(m)
            native = fast.hanabi_distribution_from_pool(pool, allowed_masks)
            if native is not None:
                tot, rows = native
                if tot <= 0.0:
                    return 0.0, _fallback_distribution(allowed, pool)
                return tot, rows
    size = 1 << hand_len
    full = size - 1
    deck = [card for card, count in enumerate(pool) if count > 0 for _ in range(count)]
    allowed_sets = [set(slot_cards) for slot_cards in allowed]
    masks = [
        sum(1 << i for i, s in enumerate(allowed_sets) if card in s) for card in deck
    ]
    prefix: list[list[float]] = [[0.0] * size]
    prefix[0][0] = 1.0
    for mask in masks:
        prefix.append(_advance_prefix(prefix[-1], mask))
    total = prefix[len(deck)][full]
    if total <= 0.0:
        return 0.0, _fallback_distribution(allowed, pool)
    prob = [[0.0] * 25 for _ in range(hand_len)]
    suffix = [0.0] * size
    suffix[full] = 1.0
    for j in range(len(deck) - 1, -1, -1):
        suffix = _accumulate_suffix(suffix, prefix[j], masks[j], deck[j], prob)
    return total, [[val / total for val in row] for row in prob]


def _visit_orders(counts: list[int], allowed: list[CardMask]) -> list[CardMask]:
    cards = [c for c, n in enumerate(counts) if n > 0]
    hand_len = len(allowed)
    hand = [0] * hand_len
    seen_masks = [0] * hand_len

    def fill(i: int) -> None:
        if i == hand_len:
            for idx, c in enumerate(hand):
                seen_masks[idx] |= 1 << c
            return
        mask = allowed[i]
        for c in cards:
            if counts[c] > 0 and (mask & (1 << c)):
                counts[c] -= 1
                hand[i] = c
                fill(i + 1)
                counts[c] += 1

    fill(0)
    return seen_masks


def end_play_odds(
    available: list[int], masks: list[CardMask], ready: CardMask
) -> list[float]:
    counts = available.copy()
    cards = [c for c, n in enumerate(counts) if n > 0]
    hand_len = len(masks)
    hand = [0] * hand_len
    total = 0
    hits = [0] * hand_len

    def fill(i: int) -> None:
        nonlocal total
        if i == hand_len:
            total += 1
            for idx, c in enumerate(hand):
                if ready & (1 << c):
                    hits[idx] += 1
            return
        mask = masks[i]
        for c in cards:
            if counts[c] > 0 and (mask & (1 << c)):
                counts[c] -= 1
                hand[i] = c
                fill(i + 1)
                counts[c] += 1

    fill(0)
    if total == 0:
        return [0.0] * hand_len
    return [h / total for h in hits]


def _live_mask(copies: list[int]) -> CardMask:
    mask = 0
    for card, count in enumerate(copies):
        if count > 0:
            mask |= 1 << card
    return mask


def _oldest_unmarked(hand_masks: list[CardMask]) -> Slot:
    for i, mask in enumerate(hand_masks):
        if mask == 0:
            continue
        first = bit_index(mask & -mask)
        if (mask & ~COLOUR_MASKS[suit(first)]) and (mask & ~RANK_MASKS[rank(first)]):
            return i
    return -1


def _can_match_slot(
    copies: list[int], own: list[CardMask], slot: Slot, target: CardMask
) -> bool:
    if not (0 <= slot < len(own)):
        return False
    restricted = own[slot] & target
    if not restricted:
        return False
    native = fast.hanabi_can_match_slot(copies, own, slot, target)
    if native is not None:
        return native
    n = len(own)
    union = [0] * (1 << n)
    for subset in range(1, 1 << n):
        low = subset & -subset
        i = bit_index(low)
        mask = union[subset ^ low] | (restricted if i == slot else own[i])
        union[subset] = mask
        need = subset.bit_count()
        cap = 0
        bits = mask
        while bits and cap < need:
            bit = bits & -bits
            cap += copies[bit_index(bit)]
            bits &= bits - 1
        if cap < need:
            return False
    return True


def _format_percent(prob: float) -> str:
    if prob <= 0.0:
        return "0%"
    if prob >= 1.0 - 1e-9:
        return "100%"
    return f"{100.0 * prob:.0f}%" if prob * 100 >= 10 else f"{100.0 * prob:.1f}%"


@dataclass(frozen=True, slots=True)
class SlotRisk:
    prob: float
    max_loss: int
    mean_loss: float
    five_prob: float
    label: str


@dataclass(frozen=True, slots=True)
class SlotInfo:
    slot: Slot
    known_suit: int | None
    known_rank: int | None
    possible_suits: tuple[int, ...]
    possible_ranks: tuple[int, ...]
    signalled: bool
    ready: bool
    spent: bool
    blocked: bool
    play_odds: float
    risk: SlotRisk


@dataclass(frozen=True, slots=True)
class CluePreview:
    move: ClueMove
    touched: tuple[Slot, ...]
    signal_slot: Slot
    signal_playable: bool
    remember_false: bool
    learns: tuple[Slot, ...]
    rules_out: tuple[Slot, ...]
    saves_critical: bool


@dataclass(frozen=True, slots=True)
class Advice:
    move: Move
    reason: str


@dataclass(frozen=True, slots=True)
class TurnRecord:
    turn: int
    seat: SeatIndex
    actor_name: str
    move: Move
    card: CardId | None = None
    scored: bool = False
    missed: bool = False
    touched: tuple[Slot, ...] = ()
    signal_slot: Slot = -1
    target_name: str = ""
    regained_clue: bool = False


@dataclass(slots=True)
class HanabiState:
    """Full game state pairing the table board with per-slot card knowledge."""

    seats: tuple[Seat, ...]  # seat metadata in turn order (0..players-1)
    board: Board  # current table state
    # Per-seat, per-slot candidate CardIds, including convention/remembered deductions.
    possible: list[list[list[CardId]]]
    # Per-seat, per-slot candidate CardIds from literal clue constraints only.
    literal_possible: list[list[list[CardId]]]
    discards: list[int]  # length-25 count of discarded or missed copies per CardId
    rules: Rules = field(default_factory=Rules)  # active convention flags
    last_signal: Slot | None = None  # slot signalled for play by the prior clue
    history: list[TurnRecord] = field(default_factory=list)  # chronological turn log

    @property
    def players(self) -> int:
        return len(self.seats)

    @property
    def human_count(self) -> int:
        return sum(1 for s in self.seats if not s.is_bot)

    def seat_of(self, user_id: int) -> SeatIndex | None:
        for idx, seat in enumerate(self.seats):
            if seat.user_id == user_id:
                return idx
        return None

    def remaining_copies(self) -> list[int]:
        return [
            COUNTS[rank(c)] - self.discards[c] - int(rank(c) <= self.board.t[suit(c)])
            for c in range(25)
        ]

    def material(self) -> Material:
        return material(self.board.t, self.remaining_copies())

    def knowledge_masks(self, *, literal: bool = False) -> list[list[CardMask]]:
        src = self.literal_possible if literal else self.possible
        return [[sum(1 << c for c in slot) for slot in hand] for hand in src]

    def step(self, move: Move) -> TurnRecord:
        if not legal_move(self.board, move):
            raise ValueError("That move is not legal right now.")
        if self.rules.use_signal and false_remembered_colour(
            move, self.board, self.rules
        ):
            raise ValueError(
                "With Colour play clues to anyone on, the newest touched card must "
                "match the next rank of that colour."
            )
        actor = self.board.p
        actor_name = self.seats[actor].name
        before_k = self.board.k
        mark = (
            remembered_colour(move, self.board, self.rules)
            if self.rules.use_signal
            else None
        )
        sig = convention_slot(move, self.board, self.rules)
        advanced = apply_move(self.board, move)

        if len(move) == 3:
            kind, value, target = move
            prop = suit if kind == "color" else rank
            touched: list[int] = []
            for i, card in enumerate(self.board.h[target]):
                matches = prop(card) == value
                if matches:
                    touched.append(i)
                self.literal_possible[target][i] = [
                    v
                    for v in self.literal_possible[target][i]
                    if (prop(v) == value) == matches
                ]
                self.possible[target][i] = [
                    v for v in self.possible[target][i] if (prop(v) == value) == matches
                ]
            if mark is not None:
                self.possible[target][mark[0]] = [mark[1]]
            record = TurnRecord(
                turn=len(self.history) + 1,
                seat=actor,
                actor_name=actor_name,
                move=move,
                touched=tuple(touched),
                signal_slot=sig,
                target_name=self.seats[target].name,
            )
        else:
            card_kind, slot = move
            card = self.board.h[actor][slot]
            was_playable = card_kind == "play" and playable(self.board, card)
            if card_kind == "discard" or not was_playable:
                self.discards[card] += 1
            self.literal_possible[actor].pop(slot)
            self.possible[actor].pop(slot)
            if self.board.d:
                self.literal_possible[actor].append(list(range(25)))
                self.possible[actor].append(list(range(25)))
            record = TurnRecord(
                turn=len(self.history) + 1,
                seat=actor,
                actor_name=actor_name,
                move=move,
                card=card,
                scored=was_playable,
                missed=card_kind == "play" and not was_playable,
                regained_clue=card_kind == "play"
                and was_playable
                and rank(card) == 5
                and before_k < MAX_CLUES,
            )

        self.last_signal = None if sig < 0 else sig
        self.board = advanced
        self.history.append(record)
        return record


def deal(
    seats: tuple[Seat, ...],
    rng: random.Random,
    rules: Rules | None = None,
) -> HanabiState:
    count = len(seats)
    if not (MIN_PLAYERS <= count <= MAX_PLAYERS):
        raise ValueError("Hanabi requires 2 to 5 players.")
    deck = [c for c in range(25) for _ in range(COUNTS[rank(c)])]
    rng.shuffle(deck)
    hand_size = 5 if count < 4 else 4
    total_dealt = hand_size * count
    hands = [deck[i * hand_size : (i + 1) * hand_size] for i in range(count)]
    board = Board(
        p=0,
        h=hands,
        d=deck[total_dealt:],
        t=[0, 0, 0, 0, 0],
        k=MAX_CLUES,
        f=MAX_FUSES,
        last=-1,
    )
    possible = [[list(range(25)) for _ in hand] for hand in hands]
    literal = [[list(range(25)) for _ in hand] for hand in hands]
    return HanabiState(
        seats=seats,
        board=board,
        possible=possible,
        literal_possible=literal,
        discards=[0] * 25,
        rules=rules if rules is not None else Rules(),
    )


def slot_analysis(state: HanabiState, viewer: SeatIndex) -> list[SlotInfo]:
    board = state.board
    remaining = state.remaining_copies()
    stock = material(board.t, remaining)
    pool = shared_unseen_copies(remaining, board.h, viewer, viewer)
    _, prob = distribution(state.possible[viewer], pool)
    infos: list[SlotInfo] = []
    for i, allowed in enumerate(state.possible[viewer]):
        row = prob[i]
        feasible = [c for c in allowed if pool[c] > 0] or allowed
        suits_seen = tuple(sorted({suit(c) for c in feasible}))
        ranks_seen = tuple(sorted({rank(c) for c in feasible}))
        play_odds = sum(w for c, w in enumerate(row) if playable(board, c))
        risk_prob = sum(w for c, w in enumerate(row) if stock.loss[c] > 0)
        max_loss = max((stock.loss[c] for c, w in enumerate(row) if w > 0), default=0)
        mean_loss = sum(w * stock.loss[c] for c, w in enumerate(row))
        five_prob = sum(
            w for c, w in enumerate(row) if rank(c) == 5 and stock.loss[c] > 0
        )
        if risk_prob < 1e-12:
            risk_label = "Copy-safe"
        elif risk_prob >= 1.0 - 1e-12:
            risk_label = "Last copy!"
        else:
            risk_label = f"{_format_percent(risk_prob)} risk"
        signalled = (
            state.rules.use_signal
            and viewer == board.p
            and state.last_signal == i
            and play_odds > 0.0
        )
        ready = play_odds >= 1.0 - 1e-10
        spent = all(rank(c) <= board.t[suit(c)] for c in feasible)
        blocked = all(
            rank(c) <= board.t[suit(c)] or rank(c) > stock.tops[suit(c)]
            for c in feasible
        )
        infos.append(
            SlotInfo(
                slot=i,
                known_suit=suits_seen[0] if len(suits_seen) == 1 else None,
                known_rank=ranks_seen[0] if len(ranks_seen) == 1 else None,
                possible_suits=suits_seen,
                possible_ranks=ranks_seen,
                signalled=signalled,
                ready=ready,
                spent=spent,
                blocked=blocked,
                play_odds=play_odds,
                risk=SlotRisk(
                    prob=risk_prob,
                    max_loss=max_loss,
                    mean_loss=mean_loss,
                    five_prob=five_prob,
                    label=risk_label,
                ),
            )
        )
    return infos


def clue_preview(state: HanabiState, move: ClueMove) -> CluePreview:
    kind, value, target = move
    board = state.board
    hand = board.h[target]
    known = state.literal_possible[target]
    prop = suit if kind == "color" else rank
    touched: list[int] = []
    learns: list[int] = []
    rules_out: list[int] = []
    stock = state.material()
    saves_critical = False
    for i, card in enumerate(hand):
        matches = prop(card) == value
        if matches:
            touched.append(i)
        changed = any((prop(face) == value) != matches for face in known[i])
        if changed:
            if matches:
                learns.append(i)
                if stock.loss[card] > 0:
                    saves_critical = True
            else:
                rules_out.append(i)
    sig = convention_slot(move, board, state.rules)
    sig_ok = sig >= 0 and playable(board, hand[sig])
    bad_remember = state.rules.use_signal and false_remembered_colour(
        move, board, state.rules
    )
    return CluePreview(
        move=move,
        touched=tuple(touched),
        signal_slot=sig,
        signal_playable=sig_ok,
        remember_false=bad_remember,
        learns=tuple(learns),
        rules_out=tuple(rules_out),
        saves_critical=saves_critical,
    )


def _already_ready_mask(
    hand: list[CardId],
    known: list[CardMask],
    common: CardMask,
    ready: CardMask,
) -> CardMask:
    already_ready = 0
    for i, card in enumerate(hand):
        before = known[i] & common
        if before and not (before & ~ready):
            already_ready |= 1 << card
    return already_ready


@dataclass(frozen=True, slots=True)
class TurnContext:
    """Derived per-turn view of HanabiState shared across memory_move helpers."""

    state: HanabiState
    remaining: list[int]  # length-25 unplayed/undiscarded copy counts per CardId
    material: Material  # reachable stack tops, last-copy loss table, score ceiling
    know: list[list[CardMask]]  # per-seat, per-slot 25-bit knowledge masks
    copies: list[int]  # length-25 copy counts unseen by the acting player
    unseen: CardMask  # cards with copies[c] > 0 (unseen by the acting player)
    live: CardMask  # cards with remaining[c] > 0 (still in hands or deck)
    ready: CardMask  # currently playable cards
    spent: CardMask  # already-built or unreachable cards
    end_odds: list[float] | None  # endgame per-slot play odds when board.last >= 1

    @classmethod
    def from_state(cls, state: HanabiState) -> TurnContext:
        board = state.board
        remaining = state.remaining_copies()
        stock = material(board.t, remaining)
        know = state.knowledge_masks()
        copies = shared_unseen_copies(remaining, board.h, board.p, board.p)
        ready, spent = _ready_and_spent_masks(board, stock)
        end_odds = (
            end_play_odds(copies, know[board.p], ready) if board.last >= 1 else None
        )
        return cls(
            state=state,
            remaining=remaining,
            material=stock,
            know=know,
            copies=copies,
            unseen=_live_mask(copies),
            live=_live_mask(remaining),
            ready=ready,
            spent=spent,
            end_odds=end_odds,
        )

    @property
    def board(self) -> Board:
        return self.state.board

    @property
    def rules(self) -> Rules:
        return self.state.rules

    @property
    def own(self) -> list[CardMask]:
        return self.know[self.state.board.p]

    @property
    def loss(self) -> tuple[int, ...]:
        return self.material.loss

    def common_mask(self, seat: SeatIndex) -> CardMask:
        """25-bit mask of cards mutually unseen by the acting player and ``seat``."""
        return _live_mask(
            shared_unseen_copies(self.remaining, self.board.h, self.board.p, seat)
        )


@dataclass(frozen=True, slots=True)
class _SeatClueContext:
    """Per-target-seat state reused across every candidate clue to that seat."""

    offset: int
    known: list[CardMask]
    common: CardMask
    oldest: Slot
    already_ready: CardMask


@dataclass(frozen=True, slots=True)
class _ClueSummary:
    """Tactical effects of a candidate clue used to select its explanation."""

    kind: ClueKind
    new_plays: int
    signal: bool
    memory: bool
    save: bool
    save_five: bool


def _clue_reason(summary: _ClueSummary) -> str:
    if summary.new_plays > 1:
        return "One clue sets up more than one scoring card."
    if summary.signal:
        if summary.kind == "rank":
            return (
                "This number clues a single card outside the oldest slot. "
                "Your next teammate can play it."
            )
        if summary.memory:
            return (
                "The newest card of this colour matches the next rank on "
                "its stack. Your teammate can remember that rank."
            )
        return "Your next teammate can play the newest card of this colour."
    if summary.save or summary.save_five:
        return "Mark the last copy before its holder might discard it."
    return "This clue lets a teammate identify a scoring card."


def _score_clue_candidate(
    ctx: TurnContext,
    candidate: ClueMove,
    target: _SeatClueContext,
) -> tuple[float, str] | None:
    board = ctx.board
    rules = ctx.rules
    loss = ctx.loss
    ready = ctx.ready
    kind, value, seat = candidate
    hand = board.h[seat]
    n = len(board.h)
    mask = mask_for(kind, value)
    newest = -1
    new_plays = 0
    marks = 0
    counted = target.already_ready
    for i, c in enumerate(hand):
        cid = 1 << c
        hit = bool(mask & cid)
        if hit:
            newest = i
        before = target.known[i] & target.common
        after = before & (mask if hit else ~mask)
        if before == after:
            continue
        if hit:
            marks += 1
        if (before & ~ready) and not (after & ~ready) and not (counted & cid):
            counted |= cid
            new_plays += 1
    if newest < 0:
        return None
    memory = kind == "color" and remembers_colour(rules, n)
    signal = memory or convention_slot(candidate, board, rules) >= 0
    focus = hand[newest]
    if signal:
        if not playable(board, focus):
            return None
        if not (counted & (1 << focus)):
            new_plays += 1
    save = (
        kind == "rank"
        and target.oldest >= 0
        and not target.already_ready
        and bool(mask & (1 << hand[target.oldest]))
        and loss[hand[target.oldest]] > 0
    )
    save_five = (
        kind == "rank"
        and value == 5
        and target.offset == 1
        and not target.already_ready
        and any(
            rank(c) == 5 and loss[c] > 0 and (target.known[i] & target.common & ~mask)
            for i, c in enumerate(hand)
        )
    )
    if not new_plays and not save and not save_five:
        return None
    follows = (
        signal
        and rank(focus) < 5
        and any(
            (focus + 1) in cards
            for other_seat, cards in enumerate(board.h)
            if other_seat != board.p
        )
    )
    # In a 5-player endgame (board.last > 0) with remember_colour enabled, each
    # remaining seat gets at most one turn before the game ends. A play-only clue
    # to a seat that already holds a ready card gives them a second play they
    # cannot use in time, so penalize it by 10 to favour cluing another seat.
    extra_play = (
        n == 5
        and remembers_colour(rules, n)
        and board.last > 0
        and target.already_ready != 0
        and new_plays > 0
        and not save
        and not save_five
    )
    priority = (
        20 * new_plays
        + 15 * int(save)
        + 12 * int(save_five)
        + 3 * int(follows)
        + 4 * int(signal and rank(focus) == 5 and board.k < MAX_CLUES)
        + min(marks, 3)
        - target.offset / n
        - 10 * int(extra_play)
    )
    summary = _ClueSummary(
        kind=kind,
        new_plays=new_plays,
        signal=signal,
        memory=memory,
        save=save,
        save_five=save_five,
    )
    return priority, _clue_reason(summary)


def _human_clue(ctx: TurnContext) -> tuple[ClueMove, str] | None:
    board = ctx.board
    best_move: ClueMove | None = None
    # Explicit tie-break order: higher priority first; on equal priority (which
    # only happens within one seat because -offset / n separates seats), prefer
    # "rank" over "color", then keep the first matching card in oldest-first order.
    best_key: tuple[float, bool] = (float("-inf"), False)
    best_reason = ""
    n = len(board.h)
    for offset in range(1, n):
        if board.last >= 0 and offset >= board.last:
            break
        seat = (board.p + offset) % n
        hand = board.h[seat]
        known = ctx.know[seat]
        common = ctx.common_mask(seat)
        target = _SeatClueContext(
            offset=offset,
            known=known,
            common=common,
            oldest=_oldest_unmarked(known),
            already_ready=_already_ready_mask(hand, known, common, ctx.ready),
        )
        for candidate in _seat_clue_moves(hand, seat):
            scored = _score_clue_candidate(ctx, candidate, target)
            if scored is None:
                continue
            key = (scored[0], candidate[0] == "rank")
            if key <= best_key:
                continue
            best_move = candidate
            best_key = key
            best_reason = scored[1]
    if best_move is None:
        return None
    return best_move, best_reason


def _final_scoring_clue(
    ctx: TurnContext, preferred: ClueMove | None
) -> ClueMove | None:
    board = ctx.board
    seat = (board.p + 1) % len(board.h)
    hand = board.h[seat]
    common = ctx.common_mask(seat)
    known = [m & common for m in ctx.know[seat]]

    def certain(mask: CardMask) -> bool:
        return mask != 0 and not (mask & ~ctx.ready)

    if any(certain(m) for m in known):
        return None

    def sets_up_play(move: ClueMove) -> bool:
        if move[2] != seat:
            return False
        requested = convention_slot(move, board, ctx.rules)
        if requested >= 0:
            return playable(board, hand[requested])
        matching = mask_for(move[0], move[1])
        return any(
            certain(mask & (matching if (matching & (1 << hand[i])) else ~matching))
            for i, mask in enumerate(known)
        )

    if preferred is not None and sets_up_play(preferred):
        return preferred
    for move in legal_moves(board):
        if move[0] == "color" or move[0] == "rank":
            clue_move: ClueMove = move
            if sets_up_play(clue_move):
                return clue_move
    return None


def _discard_choice(ctx: TurnContext) -> tuple[Slot, bool]:
    loss = ctx.loss
    copies = ctx.copies
    remaining = ctx.remaining
    best_slot = 0
    lowest_risk = float("inf")
    fewest_needed = float("inf")
    for i, mask in enumerate(ctx.own):
        total = 0
        risk_sum = 0
        needed = 0
        bits = mask & ctx.unseen
        while bits:
            bit = bits & -bits
            c = bit_index(bit)
            count = copies[c]
            total += count
            if loss[c]:
                risk_sum += count * (loss[c] + 1 + (2 if rank(c) == 5 else 0))
            if not (ctx.spent & (1 << c)) and copies[c] == remaining[c]:
                needed += count
            bits &= bits - 1
        if total == 0:
            continue
        risk = risk_sum / total
        need = needed / total
        if risk < lowest_risk or (risk == lowest_risk and need < fewest_needed):
            best_slot = i
            lowest_risk = risk
            fewest_needed = need
    return best_slot, lowest_risk == 0.0


def _play_that_sets_up_next(ctx: TurnContext, slots: list[Slot]) -> Slot:
    board = ctx.board
    nxt = (board.p + 1) % len(board.h)
    common = ctx.common_mask(nxt)
    next_hand = [m & common for m in ctx.know[nxt]]

    def has_sure_play(playable_mask: CardMask) -> bool:
        return any(m != 0 and not (m & ~playable_mask) for m in next_hand)

    own = ctx.own
    if board.last == 2 and not board.d:
        own = _visit_orders(ctx.copies.copy(), own)
    elif has_sure_play(ctx.ready):
        return slots[0]

    for slot in slots:
        possible_cards = own[slot] & ctx.unseen & ctx.ready
        if not possible_cards:
            continue
        bits = possible_cards
        while bits:
            bit = bits & -bits
            card = bit_index(bit)
            after = (ctx.ready & ~(1 << card)) | (
                1 << (card + 1) if rank(card) < 5 else 0
            )
            if not has_sure_play(after):
                break
            bits &= bits - 1
        if not bits:
            return slot
    return slots[0]


def _clue_before_last_draw(ctx: TurnContext, own_play: CardMask) -> ClueMove | None:
    board = ctx.board
    if len(board.d) != 1 or board.k == 0:
        return None
    partner = (board.p + 1) % len(board.h)
    for seat, hand in enumerate(board.h):
        if seat not in (partner, board.p) and any(own_play & (1 << c) for c in hand):
            return None
    visible = ctx.common_mask(partner)
    if any((m & visible) and not (m & visible & ~ctx.ready) for m in ctx.know[partner]):
        return None
    seen_colours: set[int] = set()
    for card in board.h[partner]:
        colour = suit(card)
        if colour in seen_colours:
            continue
        seen_colours.add(colour)
        clue: ClueMove = ("color", colour, partner)
        slot = convention_slot(clue, board, ctx.rules)
        if slot < 0:
            continue
        target_card = board.h[partner][slot]
        if playable(board, target_card) and not (own_play & (1 << target_card)):
            return clue
    return None


def _finishing_five_clue(ctx: TurnContext, sure_slots: list[Slot]) -> ClueMove | None:
    board = ctx.board
    if (
        board.k == 0
        or not board.d
        or not all(top >= 4 for top in board.t)
        or sum(1 for top in board.t if top == 4) != 2
    ):
        return None
    if not any(not (ctx.own[s] & ctx.live & ~ctx.ready) for s in sure_slots):
        return None
    nxt = (board.p + 1) % len(board.h)
    slot = next((i for i, c in enumerate(board.h[nxt]) if rank(c) == 5), -1)
    if slot < 0:
        return None
    before = ctx.know[nxt][slot] & ctx.common_mask(nxt)
    return ("rank", 5, nxt) if (before & ~ctx.ready) else None


def _ready_and_spent_masks(board: Board, stock: Material) -> tuple[CardMask, CardMask]:
    ready = 0
    spent = 0
    for c in range(25):
        if playable(board, c):
            ready |= 1 << c
        if rank(c) <= board.t[suit(c)] or rank(c) > stock.tops[suit(c)]:
            spent |= 1 << c
    return ready, spent


def _signalled_play(ctx: TurnContext) -> Advice | None:
    sig = ctx.state.last_signal
    own = ctx.own
    if not ctx.rules.use_signal or sig is None or not (0 <= sig < len(own)):
        return None
    can_play = (
        ctx.end_odds[sig] > 0.0
        if ctx.end_odds is not None
        else _can_match_slot(ctx.copies, own, sig, ctx.ready)
    )
    if not can_play:
        return None
    return Advice(("play", sig), "The last clue asked you to play this card.")


def _sure_slot_advice(ctx: TurnContext, sure_slots: list[Slot]) -> Advice:
    finish = _finishing_five_clue(ctx, sure_slots)
    if finish is not None:
        return Advice(
            finish,
            "Clue the other five first. Your teammate can score it, and your five "
            "stays ready for your next turn.",
        )
    first = sure_slots[0]
    slot = (
        _play_that_sets_up_next(ctx, sure_slots)
        if len(sure_slots) > 1 and ctx.board.last != 1
        else first
    )
    setup = _clue_before_last_draw(ctx, ctx.own[slot] & ctx.unseen)
    if setup is not None:
        return Advice(
            setup,
            "Let your partner score and draw the last card. Your own scoring play "
            "will still be there.",
        )
    reason = (
        "The clues and visible cards leave only scoring possibilities."
        if slot == first
        else "Several cards can score. This one also gives the next player a "
        "certain play from their clues."
    )
    return Advice(("play", slot), reason)


def _stall_clue(ctx: TurnContext) -> ClueMove | None:
    board = ctx.board
    if not ((board.k >= 3 and board.last != 1) or board.k == MAX_CLUES):
        return None
    n = len(board.h)
    nxt = (board.p + 1) % n
    best_stall: ClueMove = ("rank", rank(board.h[nxt][0]), nxt)
    best_val = -1
    for offset in range(1, n):
        if board.last >= 0 and offset >= board.last:
            break
        seat = (board.p + offset) % n
        for i, c in enumerate(board.h[seat]):
            r = rank(c)
            if not (ctx.know[seat][i] & ctx.live & ~RANK_MASKS[r]):
                continue
            cand: ClueMove = ("rank", r, seat)
            req = convention_slot(cand, board, ctx.rules)
            if req >= 0 and not playable(board, board.h[seat][req]):
                continue
            val = 2 * int(ctx.loss[c] > 0) + int(playable(board, c))
            if val > best_val:
                best_val = val
                best_stall = cand
    if best_val >= 0 or board.k == MAX_CLUES:
        return best_stall
    return None


def memory_move(state: HanabiState) -> Advice:
    """Port of hanabi-tutor's human-convention bot & coaching policy."""
    ctx = TurnContext.from_state(state)
    board = ctx.board
    own = ctx.own
    end = ctx.end_odds

    signalled = _signalled_play(ctx)
    if signalled is not None:
        return signalled

    sure_slots = [
        i
        for i, mask in enumerate(own)
        if (
            end[i] >= 1.0 - 1e-10
            if end is not None
            else bool(mask & ctx.unseen) and not (mask & ctx.unseen & ~ctx.ready)
        )
    ]
    if sure_slots:
        return _sure_slot_advice(ctx, sure_slots)

    if board.last == 1 and board.f >= 2 and end is not None and max(end) > 0.0:
        best_idx = max(range(len(end)), key=lambda i: end[i])
        return Advice(
            ("play", best_idx),
            "Last turn with a spare fuse. Try the slot most likely to score.",
        )

    clue = _human_clue(ctx) if board.k > 0 and board.last != 1 else None
    if board.last == 2 and board.f > board.last and end is not None and max(end) > 0.0:
        scoring_clue = (
            _final_scoring_clue(ctx, clue[0] if clue is not None else None)
            if board.k > 0
            else None
        )
        if scoring_clue is not None:
            return Advice(
                scoring_clue,
                "This clue sets up a scoring play for the final teammate.",
            )
        best_idx = max(range(len(end)), key=lambda i: end[i])
        return Advice(
            ("play", best_idx),
            "Two turns remain and three fuses are left. Try the slot most likely to "
            "score. Even two misses leave the score intact.",
        )

    if clue is not None:
        return Advice(clue[0], clue[1])

    spare = next(
        (
            i
            for i, m in enumerate(own)
            if (m & ctx.unseen) and not (m & ctx.unseen & ~ctx.spent)
        ),
        -1,
    )
    if board.k < MAX_CLUES and spare >= 0:
        return Advice(
            ("discard", spare),
            "Every possible card here is played or blocked. Recover a clue token.",
        )

    discard_slot, safe = _discard_choice(ctx)
    if board.k < MAX_CLUES and safe:
        return Advice(
            ("discard", discard_slot),
            "The remaining copies keep every reachable rank in play.",
        )

    stall = _stall_clue(ctx)
    if stall is not None:
        return Advice(stall, "Use a number clue to keep a card for later.")

    return Advice(
        ("discard", discard_slot),
        "Every slot could hold a last copy. This one looks least costly after "
        "protecting fives and lower ranks.",
    )


def quick_play_slot(state: HanabiState, viewer: SeatIndex) -> tuple[Slot, str] | None:
    """Return a 1-tap safe play slot (signalled or 100%-ready) for the acting seat."""
    if viewer != state.board.p or over(state.board):
        return None
    infos = slot_analysis(state, viewer)
    for info in infos:
        if info.signalled:
            return info.slot, "signalled"
    for info in infos:
        if info.ready:
            return info.slot, "ready"
    return None


def move_warning(state: HanabiState, move: Move) -> str | None:
    """Return a preview warning for risky moves, or None for clean 1-tap commits.

    Uses only information visible to the acting player (never leaks their hidden hand).
    """
    board = state.board
    if not legal_move(board, move):
        return None
    infos = slot_analysis(state, board.p)
    sig = state.last_signal
    has_signal = (
        state.rules.use_signal
        and sig is not None
        and 0 <= sig < len(infos)
        and infos[sig].signalled
    )
    if len(move) == 3:
        if state.rules.use_signal and false_remembered_colour(move, board, state.rules):
            return (
                "The newest touched card does not match the rank this colour clue "
                "promises."
            )
        if has_signal and sig is not None:
            return (
                f"Your last clue signalled **Play #{sig + 1}**. "
                "Giving a clue ignores that signal."
            )
        target_slot = convention_slot(move, board, state.rules)
        if target_slot >= 0 and not playable(board, board.h[move[2]][target_slot]):
            card = board.h[move[2]][target_slot]
            return (
                f"This clue signals **{state.seats[move[2]].name}** to play "
                f"#{target_slot + 1} ({card_name(card)}), which would miss and cost "
                "a fuse."
            )
        return None

    kind, slot = move
    info = infos[slot]
    if kind == "play":
        if has_signal and sig is not None:
            if slot == sig:
                return None
            return (
                f"Your last clue signalled **Play #{sig + 1}**. "
                f"Playing #{slot + 1} instead ignores that signal."
            )
        if info.play_odds >= 1.0 - 1e-10:
            return None
        if board.last == 1 and board.f > 1 and info.play_odds > 0.0:
            return None
        if board.last == 2 and board.f > 2 and info.play_odds > 0.0:
            return None
        if info.play_odds <= 1e-10:
            return (
                f"Slot #{slot + 1} has a **0% chance** to score from your clues — "
                "playing it will cost a fuse."
            )
        return (
            f"Slot #{slot + 1} only has a **{_format_percent(info.play_odds)} chance** "
            "to score from your clues and could cost a fuse."
        )

    # Discard
    if board.last == 1:
        return None
    if has_signal and sig is not None:
        return (
            f"Your last clue signalled **Play #{sig + 1}**. "
            f"Discarding #{slot + 1} ignores that signal."
        )
    if info.risk.prob >= 1.0 - 1e-10:
        pts = "point" if info.risk.max_loss == 1 else "points"
        return (
            f"Every possible card in slot #{slot + 1} is the **last copy** of a "
            f"reachable rank (up to {info.risk.max_loss} {pts} lost)."
        )
    return None
