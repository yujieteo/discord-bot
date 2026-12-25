"""Pure Sans-I/O game engine for cooperative Priorities.

No discord or asyncio imports live here. Both the standalone text-channel cog
(``friendbot/priorities.py``) and the live VC GameShow mode
(``friendbot/gameshow.py``) share these frozen types, deck dealing rules,
letter-back multiset accounting, and phase transitions.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, assert_never

from friendbot.phases import PrioritiesPhase

HAND_SIZE = 5
PRIORITIES_WORD = "PRIORITIES"
PRIORITIES_SLOTS: tuple[str, ...] = tuple(PRIORITIES_WORD)
PRIORITIES_NEEDED: Mapping[str, int] = {
    "P": 1,
    "R": 2,
    "I": 3,
    "O": 1,
    "T": 1,
    "E": 1,
    "S": 1,
}
# Real tabletop deck uses 200 cards in exact PRIORITIES letter proportions.
# A 30-card shoe (3x PRIORITIES) keeps exact proportions per shoe while still
# creating lively draw variance and preventing infinite single-letter droughts.
SHOE_COPIES = 3

Winner = Literal["players", "capy"]
Category = Literal[
    "food",
    "life",
    "culture",
    "pleasure",
    "annoyance",
    "absurd",
    "activity",
]


@dataclass(frozen=True, slots=True)
class CardTemplate:
    text: str
    category: Category


@dataclass(frozen=True, slots=True)
class DealtCard:
    text: str
    category: Category
    letter: str


@dataclass(frozen=True, slots=True)
class LetterBoard:
    """Tracks collected letters toward spelling ``P-R-I-O-R-I-T-I-E-S``."""

    counts: tuple[tuple[str, int], ...] = (
        ("P", 0),
        ("R", 0),
        ("I", 0),
        ("O", 0),
        ("T", 0),
        ("E", 0),
        ("S", 0),
    )

    def as_dict(self) -> dict[str, int]:
        return dict(self.counts)

    def count_of(self, letter: str) -> int:
        key = letter.upper()
        for ch, n in self.counts:
            if ch == key:
                return n
        return 0

    def add(self, letter: str) -> tuple[LetterBoard, bool]:
        """Add one flipped card-back letter.

        Returns ``(updated_board, filled_new_slot)`` where ``filled_new_slot``
        is ``True`` if the letter filled a still-empty slot in ``PRIORITIES``.
        """
        key = letter.upper()
        if key not in PRIORITIES_NEEDED:
            raise ValueError(f"Unknown Priorities letter: {letter!r}")
        cur = self.as_dict()
        before = cur[key]
        cur[key] = before + 1
        filled = before < PRIORITIES_NEEDED[key]
        updated = LetterBoard(
            tuple((ch, cur[ch]) for ch in ("P", "R", "I", "O", "T", "E", "S"))
        )
        return updated, filled

    @property
    def filled_slots(self) -> int:
        cur = self.as_dict()
        return sum(min(cur[ch], need) for ch, need in PRIORITIES_NEEDED.items())

    @property
    def total_slots(self) -> int:
        return len(PRIORITIES_SLOTS)

    @property
    def complete(self) -> bool:
        return self.filled_slots >= self.total_slots

    def missing_letters(self) -> list[str]:
        cur = self.as_dict()
        out: list[str] = []
        used: dict[str, int] = {}
        for ch in PRIORITIES_SLOTS:
            seen = used.get(ch, 0)
            if cur[ch] <= seen:
                out.append(ch)
            used[ch] = seen + 1
        return out

    def slot_states(self) -> tuple[tuple[str, bool], ...]:
        """Return ``(letter, filled)`` for each of the 10 slots of PRIORITIES."""
        cur = self.as_dict()
        used: dict[str, int] = {}
        out: list[tuple[str, bool]] = []
        for ch in PRIORITIES_SLOTS:
            seen = used.get(ch, 0)
            out.append((ch, cur[ch] > seen))
            used[ch] = seen + 1
        return tuple(out)

    def render(self) -> str:
        slots = [f"**{ch}**" if filled else "▫️" for ch, filled in self.slot_states()]
        return f"{' '.join(slots)} `({self.filled_slots}/{self.total_slots})`"


@dataclass(frozen=True, slots=True)
class CardReveal:
    rank: int  # 1 (most loved) .. 5 (most hated)
    ranker_card_idx: int
    team_card_idx: int
    matched: bool
    awarded_to: Winner
    card_text: str
    team_card_text: str
    letter: str
    filled_new_slot: bool


@dataclass(frozen=True, slots=True)
class RoundOutcome:
    round_num: int
    ranker_id: int
    captain_id: int
    cards: tuple[DealtCard, ...]
    ranker_order: tuple[int, ...]
    team_order: tuple[int, ...]
    reveals: tuple[CardReveal, ...]
    matches: int
    misses: int
    players_letters_gained: tuple[str, ...]
    capy_letters_gained: tuple[str, ...]
    players_board: LetterBoard
    capy_board: LetterBoard
    winner: Winner | None
    biggest_miss_card: str | None
    biggest_miss_gap: int


@dataclass(frozen=True, slots=True)
class PrioritiesState:
    phase: PrioritiesPhase
    round_num: int
    players: tuple[int, ...]
    human_ids: frozenset[int]
    ranker_cursor: int
    captain_cursor: int
    ranker_id: int | None
    captain_id: int | None
    cards: tuple[DealtCard, ...]
    ranker_order: tuple[int, ...] | None
    team_draft: tuple[int, ...]
    players_board: LetterBoard
    capy_board: LetterBoard
    letter_shoe: tuple[str, ...]
    used_cards: tuple[str, ...]
    last_outcome: RoundOutcome | None
    winner: Winner | None
    rounds_completed: int


@dataclass(frozen=True, slots=True)
class PublicRoundView:
    """Safe public projection: NEVER exposes secret rankings or hidden letters
    prior to the ``REVEALING`` or ``ENDED`` phases."""

    phase: PrioritiesPhase
    round_num: int
    ranker_id: int | None
    captain_id: int | None
    card_texts: tuple[str, ...]
    team_draft: tuple[int, ...]
    players_board: LetterBoard
    capy_board: LetterBoard
    last_outcome: RoundOutcome | None
    winner: Winner | None


# Curated, cross-domain Priorities card bank (apples-and-oranges tension).
CARD_BANK: tuple[CardTemplate, ...] = (
    # Food & drink
    CardTemplate("Hawaiian pizza", "food"),
    CardTemplate("Coriander / cilantro", "food"),
    CardTemplate("Black licorice", "food"),
    CardTemplate("Cold leftover pizza for breakfast", "food"),
    CardTemplate("Bubble tea", "food"),
    CardTemplate("Durian", "food"),
    CardTemplate("Garlic bread", "food"),
    CardTemplate("Instant ramen at 2am", "food"),
    CardTemplate("Soggy cereal", "food"),
    CardTemplate("Spicy hotpot", "food"),
    CardTemplate("Mint chocolate chip ice cream", "food"),
    CardTemplate("Raw oysters", "food"),
    CardTemplate("Free office cake", "food"),
    CardTemplate("Iced coffee in winter", "food"),
    CardTemplate("Crispy french fries", "food"),
    CardTemplate("Blue cheese", "food"),
    CardTemplate("Burnt toast", "food"),
    CardTemplate("All-you-can-eat buffets", "food"),
    CardTemplate("Matcha lattes", "food"),
    CardTemplate("Pickles on a burger", "food"),
    # Life & relationships
    CardTemplate("Being in a relationship", "life"),
    CardTemplate("Living alone", "life"),
    CardTemplate("Small talk with strangers", "life"),
    CardTemplate("Surprise birthday parties", "life"),
    CardTemplate("Family group chats", "life"),
    CardTemplate("Cancelled plans", "life"),
    CardTemplate("Meeting your partner's parents", "life"),
    CardTemplate("Having kids", "life"),
    CardTemplate("Voice notes over 2 minutes long", "life"),
    CardTemplate("First dates", "life"),
    CardTemplate("Running into an ex", "life"),
    CardTemplate("Deep 3am conversations", "life"),
    CardTemplate("Working from home", "life"),
    CardTemplate("Job interviews", "life"),
    CardTemplate("Public speaking", "life"),
    CardTemplate("Double texting", "life"),
    CardTemplate("Splitting the bill evenly", "life"),
    CardTemplate("Houseplants", "life"),
    CardTemplate("Roommates", "life"),
    CardTemplate("Owning a dog", "life"),
    # Culture, beliefs & big ideas
    CardTemplate("The Bible", "culture"),
    CardTemplate("Hippies", "culture"),
    CardTemplate("Astrology", "culture"),
    CardTemplate("Reality TV", "culture"),
    CardTemplate("True crime podcasts", "culture"),
    CardTemplate("Crypto bros", "culture"),
    CardTemplate("Minimalism", "culture"),
    CardTemplate("Influencers", "culture"),
    CardTemplate("Classical music", "culture"),
    CardTemplate("Anime", "culture"),
    CardTemplate("Board games with 40-page rulebooks", "culture"),
    CardTemplate("ASMR videos", "culture"),
    CardTemplate("Conspiracy theories", "culture"),
    CardTemplate("Modern art", "culture"),
    CardTemplate("Dad jokes", "culture"),
    CardTemplate("Musicals", "culture"),
    CardTemplate("Karaoke", "culture"),
    CardTemplate("Stand-up comedy", "culture"),
    CardTemplate("Halloween", "culture"),
    CardTemplate("New Year's Eve", "culture"),
    # Mundane pleasures & comforts
    CardTemplate("Afternoon naps", "pleasure"),
    CardTemplate("Hot showers", "pleasure"),
    CardTemplate("Freshly washed bedsheets", "pleasure"),
    CardTemplate("Noise-cancelling headphones", "pleasure"),
    CardTemplate("Rainy weekends indoors", "pleasure"),
    CardTemplate("Sleeping in past noon", "pleasure"),
    CardTemplate("Finding forgotten cash in a pocket", "pleasure"),
    CardTemplate("Popping bubble wrap", "pleasure"),
    CardTemplate("Fast Wi-Fi", "pleasure"),
    CardTemplate("Air conditioning", "pleasure"),
    CardTemplate("Scented candles", "pleasure"),
    CardTemplate("Peeling plastic off new gadgets", "pleasure"),
    CardTemplate("Window seats on airplanes", "pleasure"),
    CardTemplate("Exact change", "pleasure"),
    CardTemplate("Empty grocery aisles", "pleasure"),
    CardTemplate("Warm towels out of the dryer", "pleasure"),
    CardTemplate("Long weekends", "pleasure"),
    CardTemplate("Sleeping with a fan on", "pleasure"),
    CardTemplate("Free samples at Costco", "pleasure"),
    CardTemplate("Sneezing", "pleasure"),
    # Everyday annoyances & petty enemies
    CardTemplate("Mosquitoes", "annoyance"),
    CardTemplate("Stepping on a Lego", "annoyance"),
    CardTemplate("Wet socks", "annoyance"),
    CardTemplate("Slow walkers in narrow hallways", "annoyance"),
    CardTemplate("Middle seats on a 10-hour flight", "annoyance"),
    CardTemplate("Paper cuts", "annoyance"),
    CardTemplate("Hiccups", "annoyance"),
    CardTemplate("Uninvited phone calls", "annoyance"),
    CardTemplate("Reply-all emails", "annoyance"),
    CardTemplate("Doing the dishes", "annoyance"),
    CardTemplate("Folding laundry", "annoyance"),
    CardTemplate("Monday mornings", "annoyance"),
    CardTemplate("Traffic jams", "annoyance"),
    CardTemplate("Low phone battery at 3%", "annoyance"),
    CardTemplate("Biting your own cheek", "annoyance"),
    CardTemplate("Loud chewers", "annoyance"),
    CardTemplate("Stubbing your pinky toe", "annoyance"),
    CardTemplate("Paying taxes", "annoyance"),
    CardTemplate("Waiting at the dentist", "annoyance"),
    CardTemplate("Group projects", "annoyance"),
    # Weird, absurd & wildcard
    CardTemplate("Capybaras", "absurd"),
    CardTemplate("Pigeons", "absurd"),
    CardTemplate("Crocs", "absurd"),
    CardTemplate("Mullets", "absurd"),
    CardTemplate("Clowns", "absurd"),
    CardTemplate("Aliens", "absurd"),
    CardTemplate("Time travel", "absurd"),
    CardTemplate("Ghosts", "absurd"),
    CardTemplate("Socks with sandals", "absurd"),
    CardTemplate("Taxidermy", "absurd"),
    CardTemplate("Fanny packs", "absurd"),
    CardTemplate("Fortune cookies", "absurd"),
    CardTemplate("Bunk beds", "absurd"),
    CardTemplate("Bidets", "absurd"),
    CardTemplate("Trampolines", "absurd"),
    CardTemplate("Vending machines", "absurd"),
    CardTemplate("Inflatable tube men", "absurd"),
    CardTemplate("Puns", "absurd"),
    CardTemplate("Mimes", "absurd"),
    CardTemplate("Elevators with mirrors", "absurd"),
    # Activities & places
    CardTemplate("Camping", "activity"),
    CardTemplate("Roller coasters", "activity"),
    CardTemplate("The gym at 6am", "activity"),
    CardTemplate("Road trips", "activity"),
    CardTemplate("Escape rooms", "activity"),
    CardTemplate("IKEA trips", "activity"),
    CardTemplate("The beach", "activity"),
    CardTemplate("Swimming in the ocean", "activity"),
    CardTemplate("Nightclubs", "activity"),
    CardTemplate("Libraries", "activity"),
    CardTemplate("Thrift shopping", "activity"),
    CardTemplate("Hiking uphill", "activity"),
    CardTemplate("Skiing", "activity"),
    CardTemplate("Cooking from scratch", "activity"),
    CardTemplate("Solo travel", "activity"),
    CardTemplate("Museums", "activity"),
    CardTemplate("Cruises", "activity"),
    CardTemplate("Saunas", "activity"),
    CardTemplate("Music festivals", "activity"),
    CardTemplate("Airport lounges", "activity"),
)


def is_valid_permutation(order: Sequence[int], size: int = HAND_SIZE) -> bool:
    return len(order) == size and set(order) == set(range(size))


def make_letter_shoe(
    rng: random.Random, *, copies: int = SHOE_COPIES
) -> tuple[str, ...]:
    """Create a shuffled shoe of card-back letters in exact PRIORITIES ratios."""
    shoe = list(PRIORITIES_SLOTS) * max(1, copies)
    rng.shuffle(shoe)
    return tuple(shoe)


def draw_letters(
    shoe: Sequence[str],
    count: int,
    rng: random.Random,
    *,
    copies: int = SHOE_COPIES,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Draw ``count`` letters from the shoe, reshuffling a fresh shoe as needed."""
    remaining = list(shoe)
    drawn: list[str] = []
    for _ in range(count):
        if not remaining:
            remaining = list(make_letter_shoe(rng, copies=copies))
        drawn.append(remaining.pop())
    return tuple(drawn), tuple(remaining)


def deal_hand(
    rng: random.Random,
    *,
    letter_shoe: Sequence[str] = (),
    used_cards: Iterable[str] = (),
    bank: Sequence[CardTemplate] = CARD_BANK,
    extra_cards: Sequence[CardTemplate] = (),
) -> tuple[tuple[DealtCard, ...], tuple[str, ...], tuple[str, ...]]:
    """Deal 5 cross-category cards with hidden letter backs.

    Stratifies across distinct categories so every hand mixes incompatible
    domains (never 5 annoyances or 5 foods) and avoids recently used cards.
    Returns ``(cards, next_letter_shoe, next_used_cards)``.
    """
    used_list = list(used_cards)
    used_norm = {c.casefold() for c in used_list}

    all_templates: list[CardTemplate] = []
    seen_texts: set[str] = set()
    for tpl in (*extra_cards, *bank):
        norm = tpl.text.strip().casefold()
        if not norm or norm in seen_texts:
            continue
        seen_texts.add(norm)
        all_templates.append(tpl)

    fresh = [t for t in all_templates if t.text.casefold() not in used_norm]
    if len(fresh) < HAND_SIZE:
        # Exhausted deck: reset rolling history except the most recent hand.
        recent_keep = set(c.casefold() for c in used_list[-HAND_SIZE:])
        used_list = [c for c in used_list[-HAND_SIZE:]]
        fresh = [t for t in all_templates if t.text.casefold() not in recent_keep]
        if len(fresh) < HAND_SIZE:
            fresh = list(all_templates)

    by_cat: dict[Category, list[CardTemplate]] = {}
    for tpl in fresh:
        by_cat.setdefault(tpl.category, []).append(tpl)

    categories = list(by_cat)
    rng.shuffle(categories)

    picked: list[CardTemplate] = []
    # Pick 1 card from up to HAND_SIZE distinct categories for maximum contrast.
    for cat in categories:
        if len(picked) >= HAND_SIZE:
            break
        choice = rng.choice(by_cat[cat])
        picked.append(choice)

    if len(picked) < HAND_SIZE:
        chosen_texts = {t.text.casefold() for t in picked}
        leftovers = [t for t in fresh if t.text.casefold() not in chosen_texts]
        rng.shuffle(leftovers)
        picked.extend(leftovers[: HAND_SIZE - len(picked)])

    rng.shuffle(picked)
    letters, next_shoe = draw_letters(letter_shoe, HAND_SIZE, rng)
    dealt = tuple(
        DealtCard(text=tpl.text, category=tpl.category, letter=letter)
        for tpl, letter in zip(picked, letters, strict=True)
    )
    next_used = tuple((*used_list, *(c.text for c in dealt))[-120:])
    return dealt, next_shoe, next_used


def create_game(
    players: Sequence[int],
    *,
    human_ids: Iterable[int],
    rng: random.Random,
    start_in_lobby: bool = False,
) -> PrioritiesState:
    roster = tuple(dict.fromkeys(players))
    if not roster:
        raise ValueError("Priorities requires at least 1 player")
    humans = frozenset(u for u in human_ids if u in roster)
    shoe = make_letter_shoe(rng)
    return PrioritiesState(
        phase=PrioritiesPhase.LOBBY if start_in_lobby else PrioritiesPhase.RANKING,
        round_num=0,
        players=roster,
        human_ids=humans,
        ranker_cursor=0,
        captain_cursor=0,
        ranker_id=None,
        captain_id=None,
        cards=(),
        ranker_order=None,
        team_draft=(),
        players_board=LetterBoard(),
        capy_board=LetterBoard(),
        letter_shoe=shoe,
        used_cards=(),
        last_outcome=None,
        winner=None,
        rounds_completed=0,
    )


def _pick_ranker_and_captain(
    players: Sequence[int],
    human_ids: frozenset[int],
    ranker_cursor: int,
    captain_cursor: int,
) -> tuple[int, int, int, int]:
    """Select rotating Ranker and a human Captain != Ranker when possible."""
    humans = [u for u in players if u in human_ids]
    bots = [u for u in players if u not in human_ids]

    # Solo human + bots: bots take turns as Ranker so the human always guesses!
    if len(humans) == 1 and bots:
        ranker = bots[ranker_cursor % len(bots)]
        captain = humans[0]
        return ranker, captain, ranker_cursor + 1, captain_cursor

    ranker = players[ranker_cursor % len(players)]
    next_ranker_cursor = ranker_cursor + 1

    eligible_captains = [u for u in humans if u != ranker]
    if not eligible_captains:
        eligible_captains = [u for u in players if u != ranker]
    if not eligible_captains:
        # Degenerate 1-player fallback
        return ranker, ranker, next_ranker_cursor, captain_cursor

    captain = eligible_captains[captain_cursor % len(eligible_captains)]
    return ranker, captain, next_ranker_cursor, captain_cursor + 1


def start_next_round(
    state: PrioritiesState,
    rng: random.Random,
    *,
    extra_cards: Sequence[CardTemplate] = (),
    forced_ranker: int | None = None,
) -> PrioritiesState:
    if state.phase == PrioritiesPhase.ENDED:
        raise ValueError("Cannot start a round after game ended")
    if state.phase not in (
        PrioritiesPhase.LOBBY,
        PrioritiesPhase.RANKING,
        PrioritiesPhase.REVEALING,
    ):
        raise ValueError(f"Cannot start round from phase {state.phase}")

    if forced_ranker is not None and forced_ranker in state.players:
        ranker = forced_ranker
        next_rc = state.ranker_cursor + 1
        humans = [u for u in state.players if u in state.human_ids and u != ranker]
        eligible = humans or [u for u in state.players if u != ranker] or [ranker]
        captain = eligible[state.captain_cursor % len(eligible)]
        next_cc = state.captain_cursor + 1
    else:
        ranker, captain, next_rc, next_cc = _pick_ranker_and_captain(
            state.players, state.human_ids, state.ranker_cursor, state.captain_cursor
        )

    cards, next_shoe, next_used = deal_hand(
        rng,
        letter_shoe=state.letter_shoe,
        used_cards=state.used_cards,
        extra_cards=extra_cards,
    )
    return replace(
        state,
        phase=PrioritiesPhase.RANKING,
        round_num=state.round_num + 1,
        ranker_cursor=next_rc,
        captain_cursor=next_cc,
        ranker_id=ranker,
        captain_id=captain,
        cards=cards,
        ranker_order=None,
        team_draft=(),
        letter_shoe=next_shoe,
        used_cards=next_used,
        last_outcome=None,
    )


def reassign_ranker(
    state: PrioritiesState, new_ranker_id: int | None = None
) -> PrioritiesState:
    """Switch the Ranker mid-RANKING phase (e.g. if the Ranker is AFK)."""
    if state.phase != PrioritiesPhase.RANKING:
        raise ValueError(f"Cannot reassign ranker in phase {state.phase}")
    if len(state.players) <= 1:
        return state
    if new_ranker_id is not None and new_ranker_id in state.players:
        ranker = new_ranker_id
        next_rc = state.ranker_cursor + 1
    else:
        others = [u for u in state.players if u != state.ranker_id]
        ranker = others[state.ranker_cursor % len(others)]
        next_rc = state.ranker_cursor + 1
    humans = [u for u in state.players if u in state.human_ids and u != ranker]
    eligible = humans or [u for u in state.players if u != ranker] or [ranker]
    captain = eligible[state.captain_cursor % len(eligible)]
    return replace(
        state,
        ranker_id=ranker,
        captain_id=captain,
        ranker_cursor=next_rc,
        ranker_order=None,
    )


def submit_ranker_order(
    state: PrioritiesState, user_id: int, order: Sequence[int]
) -> PrioritiesState:
    """Lock the Ranker's secret 1..5 card indices and enter DISCUSSING."""
    if state.phase != PrioritiesPhase.RANKING:
        raise ValueError(f"Cannot submit secret ranking in phase {state.phase}")
    if user_id != state.ranker_id:
        raise PermissionError("Only the active Ranker may submit the secret ranking")
    if not is_valid_permutation(order, HAND_SIZE):
        raise ValueError(f"Ranking must be a permutation of 0..{HAND_SIZE - 1}")
    return replace(
        state,
        phase=PrioritiesPhase.DISCUSSING,
        ranker_order=tuple(order),
        team_draft=(),
    )


def take_over_captain(state: PrioritiesState, user_id: int) -> PrioritiesState:
    """Let any non-Ranker teammate take Captain controls during DISCUSSING."""
    if state.phase != PrioritiesPhase.DISCUSSING:
        raise ValueError(f"Cannot take over captain in phase {state.phase}")
    if user_id == state.ranker_id:
        raise PermissionError("The Ranker cannot become the guessing Captain")
    if state.human_ids and user_id not in state.human_ids:
        raise PermissionError("Only a participating human player may take over")
    return replace(state, captain_id=user_id)


def update_team_draft(
    state: PrioritiesState, user_id: int, draft: Sequence[int]
) -> PrioritiesState:
    """Update the live public 1..5 draft slots controlled by the Captain."""
    if state.phase != PrioritiesPhase.DISCUSSING:
        raise ValueError(f"Cannot update team draft in phase {state.phase}")
    if user_id == state.ranker_id and len(state.players) > 1:
        raise PermissionError("The Ranker cannot touch the team's board")
    if user_id != state.captain_id:
        raise PermissionError("Only the Captain can arrange the team board")
    draft_tuple = tuple(draft)
    if len(draft_tuple) > HAND_SIZE or len(set(draft_tuple)) != len(draft_tuple):
        raise ValueError("Draft contains duplicate or excess card indices")
    if any(not (0 <= idx < HAND_SIZE) for idx in draft_tuple):
        raise ValueError("Draft contains out-of-range card index")
    return replace(state, team_draft=draft_tuple)


def lock_team_guess(
    state: PrioritiesState, user_id: int, guess: Sequence[int]
) -> tuple[PrioritiesState, RoundOutcome]:
    """Commit the team's 1..5 guess, split cards into Players vs Capy piles,
    flip hidden letters, and determine if either side spelled ``PRIORITIES``."""
    if state.phase != PrioritiesPhase.DISCUSSING:
        raise ValueError(f"Cannot lock team guess in phase {state.phase}")
    if user_id == state.ranker_id and len(state.players) > 1:
        raise PermissionError("The Ranker cannot submit the team's guess")
    if user_id != state.captain_id:
        raise PermissionError("Only the Captain can lock in the team's guess")
    if (
        state.ranker_order is None
        or state.ranker_id is None
        or state.captain_id is None
    ):
        raise ValueError("Round state is missing ranker order")
    if not is_valid_permutation(guess, HAND_SIZE):
        raise ValueError(f"Team guess must be a permutation of 0..{HAND_SIZE - 1}")

    team_order = tuple(guess)
    ranker_order = state.ranker_order
    players_board = state.players_board
    capy_board = state.capy_board
    reveals: list[CardReveal] = []
    players_gained: list[str] = []
    capy_gained: list[str] = []
    matches = 0
    misses = 0

    for pos in range(HAND_SIZE):
        r_idx = ranker_order[pos]
        t_idx = team_order[pos]
        r_card = state.cards[r_idx]
        t_card = state.cards[t_idx]
        matched = r_idx == t_idx
        if matched:
            matches += 1
            players_board, filled = players_board.add(r_card.letter)
            players_gained.append(r_card.letter)
            awarded: Winner = "players"
        else:
            misses += 1
            capy_board, filled = capy_board.add(r_card.letter)
            capy_gained.append(r_card.letter)
            awarded = "capy"
        reveals.append(
            CardReveal(
                rank=pos + 1,
                ranker_card_idx=r_idx,
                team_card_idx=t_idx,
                matched=matched,
                awarded_to=awarded,
                card_text=r_card.text,
                team_card_text=t_card.text,
                letter=r_card.letter,
                filled_new_slot=filled,
            )
        )

    # Identify the single most shocking discrepancy for host commentary / summary.
    ranker_pos = {card_idx: pos for pos, card_idx in enumerate(ranker_order)}
    team_pos = {card_idx: pos for pos, card_idx in enumerate(team_order)}
    biggest_card: str | None = None
    biggest_gap = 0
    for idx, card in enumerate(state.cards):
        gap = abs(ranker_pos[idx] - team_pos[idx])
        if gap > biggest_gap:
            biggest_gap = gap
            biggest_card = card.text

    # Tabletop tie-breaker convention: if both piles finish PRIORITIES on the
    # same round, the cooperative Players team wins!
    winner: Winner | None = None
    if players_board.complete:
        winner = "players"
    elif capy_board.complete:
        winner = "capy"

    outcome = RoundOutcome(
        round_num=state.round_num,
        ranker_id=state.ranker_id,
        captain_id=state.captain_id,
        cards=state.cards,
        ranker_order=ranker_order,
        team_order=team_order,
        reveals=tuple(reveals),
        matches=matches,
        misses=misses,
        players_letters_gained=tuple(players_gained),
        capy_letters_gained=tuple(capy_gained),
        players_board=players_board,
        capy_board=capy_board,
        winner=winner,
        biggest_miss_card=biggest_card,
        biggest_miss_gap=biggest_gap,
    )
    next_phase = (
        PrioritiesPhase.ENDED if winner is not None else PrioritiesPhase.REVEALING
    )
    next_state = replace(
        state,
        phase=next_phase,
        team_draft=team_order,
        players_board=players_board,
        capy_board=capy_board,
        last_outcome=outcome,
        winner=winner,
        rounds_completed=state.rounds_completed + 1,
    )
    return next_state, outcome


def cancel_game(state: PrioritiesState) -> PrioritiesState:
    return replace(state, phase=PrioritiesPhase.ENDED)


def public_view(state: PrioritiesState) -> PublicRoundView:
    """Return a strictly sanitized public snapshot with zero secret leaks."""
    match state.phase:
        case (
            PrioritiesPhase.LOBBY | PrioritiesPhase.RANKING | PrioritiesPhase.DISCUSSING
        ):
            return PublicRoundView(
                phase=state.phase,
                round_num=state.round_num,
                ranker_id=state.ranker_id,
                captain_id=state.captain_id,
                card_texts=tuple(c.text for c in state.cards),
                team_draft=state.team_draft,
                players_board=state.players_board,
                capy_board=state.capy_board,
                last_outcome=None,
                winner=None,
            )
        case PrioritiesPhase.REVEALING | PrioritiesPhase.ENDED:
            return PublicRoundView(
                phase=state.phase,
                round_num=state.round_num,
                ranker_id=state.ranker_id,
                captain_id=state.captain_id,
                card_texts=tuple(c.text for c in state.cards),
                team_draft=state.team_draft,
                players_board=state.players_board,
                capy_board=state.capy_board,
                last_outcome=state.last_outcome,
                winner=state.winner,
            )
        case _ as unreachable:
            assert_never(unreachable)


def parse_ranking_text(raw: str, size: int = HAND_SIZE) -> tuple[int, ...] | None:
    """Parse a 1-indexed ranking string like ``'3 1 5 2 4'`` or ``'31524'``."""
    tokens = [ch for ch in raw if ch.isdigit()]
    if len(tokens) != size:
        return None
    nums = [int(ch) - 1 for ch in tokens]
    if not is_valid_permutation(nums, size):
        return None
    return tuple(nums)


def format_missing_spoken(board: LetterBoard) -> str:
    """Human-friendly TTS description of remaining letters needed."""
    missing = board.missing_letters()
    if not missing:
        return "nothing — they spelled PRIORITIES!"
    counts = Counter(missing)
    parts: list[str] = []
    for ch in ("P", "R", "I", "O", "T", "E", "S"):
        n = counts.get(ch, 0)
        if n == 1:
            parts.append(ch)
        elif n == 2:
            parts.append(f"two {ch}s")
        elif n > 2:
            parts.append(f"{n} {ch}s")
    if len(parts) == 1:
        return f"just {parts[0]}"
    if len(parts) == 2:
        return f"{parts[0]} and {parts[1]}"
    return ", ".join(parts[:-1]) + f", and {parts[-1]}"
