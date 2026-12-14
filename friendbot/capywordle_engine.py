"""CapyWordle adversarial & classic Wordle engine with human-friendly coaching.

Reuses ``friendbot.wordle_engine`` and native SIMD kernels (``friendbot.fast``)
so adversarial partitioning and human-friendly hint ranking execute in < 1 ms.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from friendbot import fast
from friendbot.wordle_engine import (
    ALL_GREEN,
    ALL_GREEN_INT,
    DEFAULT_DICT,
    PATTERNS,
    WordleBank,
    compute_score,
    compute_score_int,
    filter_candidates,
    filter_hard_allowed,
    hard_compatible,
    int_from_pattern,
    pattern_from_int,
    rank_live_guesses,
)

ADVERSARIAL_MAX_GUESSES = 8
CLASSIC_MAX_GUESSES = 6

# Proven everyday English openers against adversarial & classic Wordle.
# All are common words in nyt-3209 (never obscure Scrabble words like TARSE/SALET).
NORMAL_FRIENDLY_OPENERS: tuple[tuple[str, str], ...] = (
    ("layer", "tests 5 super common letters and splits the pond into tiny groups"),
    ("rated", "packs everyday letters (R, A, T, E, D) that corner a dodging capy fast"),
    ("stare", "checks 5 of the most common letters in English right out of the gate"),
    ("crane", "classic balanced opener with strong consonants and two common vowels"),
    ("slate", "clean everyday starter that knocks out huge chunks of the pond"),
)
HARD_FRIENDLY_OPENERS: tuple[tuple[str, str], ...] = (
    ("clamp", "consonant-heavy opener that dodges nasty Hard Mode rhyme traps"),
    ("shunt", "tests 4 sharp consonants first so you don't get stuck on -A-E endings"),
    ("trail", "tests 5 everyday letters without locking you into a risky ending"),
    ("stone", "balanced opener that keeps plenty of safe Hard Mode follow-ups open"),
    ("crane", "familiar all-rounder with versatile letters for Hard Mode"),
)

type LetterStatus = Literal["green", "yellow", "grey", "untried"]


@dataclass(frozen=True, slots=True)
class GuessTurn:
    word: str
    pattern: str
    remaining_after: int
    author_name: str = ""
    author_id: int = 0


@dataclass(frozen=True, slots=True)
class TrapInfo:
    mask_display: str  # e.g. "_ I G H T"
    fixed_count: int
    matching_count: int
    total_count: int
    varying_letters: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class WordHint:
    word: str
    max_bucket: int
    buckets: int
    in_candidates: bool
    fresh_letters: tuple[str, ...]
    breaks_trap: bool
    reason: str


@dataclass(frozen=True, slots=True)
class CapyHintBundle:
    remaining: int
    hard: bool
    adversarial: bool
    split_letters: tuple[str, ...]
    trap: TrapInfo | None
    suggestions: tuple[WordHint, ...]
    only_word_clue: str
    narrow_pattern: str


@dataclass(slots=True)
class CapyWordleGame:
    dict_id: str = DEFAULT_DICT
    adversarial: bool = True
    hard: bool = False
    secret: str = ""
    candidates: tuple[str, ...] = ()
    history: list[GuessTurn] = field(default_factory=list)
    hints_used: int = 0
    gave_up: bool = False
    started_by: str = ""
    message_id: int | None = None

    @property
    def max_guesses(self) -> int:
        return ADVERSARIAL_MAX_GUESSES if self.adversarial else CLASSIC_MAX_GUESSES

    @property
    def guesses_used(self) -> int:
        return len(self.history)

    @property
    def guesses_left(self) -> int:
        return max(0, self.max_guesses - len(self.history))

    @property
    def won(self) -> bool:
        return bool(self.history and self.history[-1].pattern == ALL_GREEN)

    @property
    def lost(self) -> bool:
        return (not self.won) and (
            self.gave_up or self.guesses_used >= self.max_guesses
        )

    @property
    def over(self) -> bool:
        return self.won or self.lost

    @property
    def last_turn(self) -> GuessTurn | None:
        return self.history[-1] if self.history else None

    def revealed_answer(self) -> str:
        """Return a 100% consistent answer word for post-game reveal."""
        if self.won and self.history:
            return self.history[-1].word
        if not self.adversarial and self.secret:
            return self.secret
        if self.candidates:
            return self.candidates[0]
        return self.secret


def create_game(
    bank: WordleBank,
    *,
    adversarial: bool = True,
    hard: bool = False,
    dict_id: str = DEFAULT_DICT,
    started_by: str = "",
    rng: random.Random | None = None,
) -> CapyWordleGame:
    pool = bank.words_for(dict_id)
    chooser = rng if rng is not None else random.Random()
    secret = "" if adversarial else chooser.choice(pool)
    return CapyWordleGame(
        dict_id=dict_id,
        adversarial=adversarial,
        hard=hard,
        secret=secret,
        candidates=pool,
        started_by=started_by,
    )


def _pattern_tile_counts(pat_int: int) -> tuple[int, int]:
    """Return ``(greens, total_colored)`` for an integer pattern ``0..242``."""
    greens = 0
    colored = 0
    v = pat_int
    for _ in range(5):
        t = v % 3
        if t == 2:
            greens += 1
            colored += 1
        elif t == 1:
            colored += 1
        v //= 3
    return greens, colored


def choose_adversarial_pattern(
    candidates: Sequence[str], guess: str
) -> tuple[str, list[str]]:
    """Choose the honest Absurdle-style adversarial pattern & surviving pool.

    Rules:
    1. If ``candidates`` has only ``guess``, Capy is cornered → ``22222``.
    2. Otherwise exclude ``22222`` and pick the pattern maximizing surviving
       bucket size, breaking ties by fewest greens, then fewest colored tiles,
       then lowest pattern id (deterministic & provably honest).
    """
    n = len(candidates)
    if n == 0:
        return ALL_GREEN, []
    if n == 1:
        pat = compute_score(candidates[0], guess)
        return pat, [candidates[0]]

    counts: Sequence[int] | None = None
    if n >= 32 and len(guess) == 5 and fast.is_available():
        packed = fast.wordle_pack_candidates(candidates)
        hist = fast.wordle_histogram(packed, n, guess)
        if hist is not None:
            counts = hist[0]

    if counts is None:
        arr = [0] * PATTERNS
        for w in candidates:
            arr[compute_score_int(w, guess)] += 1
        counts = arr

    best_pat = -1
    best_key: tuple[int, int, int, int] = (-1, 0, 0, 0)
    for pat_int in range(PATTERNS):
        if pat_int == ALL_GREEN_INT:
            continue
        cnt = int(counts[pat_int])
        if cnt <= 0:
            continue
        greens, colored = _pattern_tile_counts(pat_int)
        key = (cnt, -greens, -colored, -pat_int)
        if key > best_key:
            best_key = key
            best_pat = pat_int

    if best_pat < 0:
        return ALL_GREEN, [guess]

    pat_str = pattern_from_int(best_pat)
    survivors = filter_candidates(candidates, guess, pat_str)
    return pat_str, survivors


def explain_hard_mode_violation(guess: str, history: Sequence[GuessTurn]) -> str | None:
    """Return a clear, human-friendly Hard Mode explanation, or ``None`` if valid."""
    for turn in history:
        if hard_compatible(guess, turn.word, turn.pattern):
            continue
        prev = turn.word
        pat = turn.pattern
        # 1. Check locked green positions first
        for i in range(5):
            if pat[i] == "2" and guess[i] != prev[i]:
                return (
                    f"capy taps the **Hard Mode** sign: spot **{i + 1}** must stay "
                    f"**`{prev[i].upper()}`** 🟩 (from `{prev.upper()}`)."
                )
        # 2. Check missing yellow/green minimum letter counts
        needed: Counter[str] = Counter()
        for i in range(5):
            if pat[i] in ("1", "2"):
                needed[prev[i]] += 1
        have = Counter(guess)
        for ch, req in needed.items():
            if have[ch] < req:
                if req == 1:
                    return (
                        f"capy taps the **Hard Mode** sign: your guess has to include "
                        f"**`{ch.upper()}`** 🟨 (from `{prev.upper()}`)."
                    )
                return (
                    f"capy taps the **Hard Mode** sign: your guess needs at least "
                    f"**{req} `{ch.upper()}`s** (from `{prev.upper()}`)."
                )
    return None


def validate_guess(
    bank: WordleBank, game: CapyWordleGame, raw_guess: str
) -> tuple[str, str | None]:
    word = raw_guess.strip().lower()
    if len(word) != 5 or not (word.isascii() and word.isalpha()):
        return word, "capy blinks slowly: guesses must be a **5-letter English word**."
    if not bank.is_valid_guess(word):
        return (
            word,
            f"capy sniffs `{word.upper()}` and shakes its head — not in the "
            "NYT 5-letter word list.",
        )
    if any(t.word == word for t in game.history):
        return word, f"you already tried **`{word.upper()}`**! try a fresh word."
    if game.hard:
        hard_err = explain_hard_mode_violation(word, game.history)
        if hard_err is not None:
            return word, hard_err
    return word, None


def submit_guess(
    bank: WordleBank,
    game: CapyWordleGame,
    raw_guess: str,
    *,
    author_name: str = "",
    author_id: int = 0,
) -> tuple[GuessTurn | None, str | None]:
    """Validate and apply one guess to ``game``; returns ``(turn, error_msg)``."""
    if game.over:
        return (
            None,
            "this round is already finished — tap **New Game** for another pond!",
        )
    word, err = validate_guess(bank, game, raw_guess)
    if err is not None:
        return None, err

    if game.adversarial:
        pat, survivors = choose_adversarial_pattern(game.candidates, word)
        game.candidates = tuple(survivors)
    else:
        pat = compute_score(game.secret, word)
        game.candidates = tuple(filter_candidates(game.candidates, word, pat))

    turn = GuessTurn(
        word=word,
        pattern=pat,
        remaining_after=len(game.candidates),
        author_name=author_name,
        author_id=author_id,
    )
    game.history.append(turn)
    return turn, None


def compute_keyboard_state(
    history: Sequence[GuessTurn],
) -> dict[str, LetterStatus]:
    """Compute highest-priority status (green > yellow > grey > untried) for A-Z."""
    rank = {"untried": 0, "grey": 1, "yellow": 2, "green": 3}
    state: dict[str, LetterStatus] = {chr(c): "untried" for c in range(97, 123)}
    for turn in history:
        for ch, tile in zip(turn.word, turn.pattern, strict=True):
            status: LetterStatus = (
                "green" if tile == "2" else ("yellow" if tile == "1" else "grey")
            )
            if rank[status] > rank[state[ch]]:
                state[ch] = status
    return state


def detect_word_trap(candidates: Sequence[str]) -> TrapInfo | None:
    """Detect rhyme/letter-family traps like ``_IGHT`` or ``_A_ER`` in candidates."""
    n = len(candidates)
    if n < 3 or n > 45:
        return None
    # Find the most common (3 or 4)-position template shared by >= 3 words (>= 60%)
    best_tpl: tuple[str, ...] | None = None
    best_words: list[str] = []
    # Check 4-fixed templates first, then 3-fixed templates
    for fixed_target in (4, 3):
        templates: dict[tuple[str, ...], list[str]] = {}
        if fixed_target == 4:
            for vary in range(5):
                templates.clear()
                for w in candidates:
                    tpl = tuple("_" if i == vary else w[i] for i in range(5))
                    templates.setdefault(tpl, []).append(w)
                for tpl, grp in templates.items():
                    if len(grp) >= 3 and len(grp) > len(best_words):
                        best_tpl = tpl
                        best_words = grp
        else:
            for v1 in range(5):
                for v2 in range(v1 + 1, 5):
                    templates.clear()
                    for w in candidates:
                        tpl = tuple("_" if i in (v1, v2) else w[i] for i in range(5))
                        templates.setdefault(tpl, []).append(w)
                    for tpl, grp in templates.items():
                        if len(grp) >= 4 and len(grp) > len(best_words):
                            best_tpl = tpl
                            best_words = grp
        if best_tpl is not None and len(best_words) >= max(3, int(n * 0.55)):
            break
        best_tpl = None
        best_words = []

    if best_tpl is None:
        return None
    varying_pos = [i for i, ch in enumerate(best_tpl) if ch == "_"]
    vary_counts: Counter[str] = Counter()
    for w in best_words:
        for pos in varying_pos:
            vary_counts[w[pos]] += 1
    varying_letters = tuple(ch for ch, _ in vary_counts.most_common(8))
    return TrapInfo(
        mask_display=" ".join(ch.upper() if ch != "_" else "_" for ch in best_tpl),
        fixed_count=5 - len(varying_pos),
        matching_count=len(best_words),
        total_count=n,
        varying_letters=varying_letters,
    )


def suggest_splitting_letters(
    candidates: Sequence[str], history: Sequence[GuessTurn], *, limit: int = 4
) -> tuple[str, ...]:
    """Return untried letters closest to a 50/50 split across surviving candidates."""
    n = len(candidates)
    if n <= 1:
        return ()
    kb = compute_keyboard_state(history)
    untried = {ch for ch, st in kb.items() if st == "untried"}
    if not untried:
        return ()
    counts: Counter[str] = Counter()
    for w in candidates:
        for ch in set(w):
            if ch in untried:
                counts[ch] += 1
    if not counts:
        return ()
    half = n * 0.5
    ranked = sorted(
        counts.items(),
        key=lambda kv: (abs(kv[1] - half), -kv[1], kv[0]),
    )
    return tuple(ch for ch, cnt in ranked if 0 < cnt < n)[:limit]


def _narrow_pattern_display(candidates: Sequence[str]) -> str:
    """Show positions where all remaining candidates agree (e.g. ``C _ _ M P``)."""
    if not candidates:
        return ""
    slots: list[str] = []
    for i in range(5):
        chars = {w[i] for w in candidates}
        slots.append(next(iter(chars)).upper() if len(chars) == 1 else "_")
    return " ".join(slots)


def _describe_hint_word(
    word: str,
    *,
    max_bucket: int,
    in_candidates: bool,
    remaining: int,
    untried: set[str],
    trap: TrapInfo | None,
    hard: bool,
    adversarial: bool,
) -> tuple[tuple[str, ...], bool, str]:
    fresh = tuple(dict.fromkeys(ch for ch in word if ch in untried))
    trap_hits: list[str] = []
    if trap is not None:
        tset = set(trap.varying_letters)
        trap_hits = list(dict.fromkeys(ch for ch in word if ch in tset))
    breaks_trap = trap is not None and len(trap_hits) >= 2 and not hard

    parts: list[str] = []
    if breaks_trap and trap is not None:
        hit_s = ", ".join(c.upper() for c in trap_hits)
        parts.append(
            f"breaks the `{trap.mask_display}` trap by testing **{hit_s}** at once"
        )
    elif fresh:
        f_s = ", ".join(c.upper() for c in fresh)
        parts.append(
            f"tests {len(fresh)} fresh letter{'s' if len(fresh) != 1 else ''} ({f_s})"
        )
    elif in_candidates:
        parts.append("uses your known letters in a clean new order")

    if remaining > 2:
        if max_bucket <= 1:
            parts.append("guarantees you corner me on the very next turn!")
        elif adversarial:
            parts.append(
                f"even at my sneakiest, leaves at most **{max_bucket}** word"
                f"{'s' if max_bucket != 1 else ''} alive"
            )
        else:
            parts.append(f"narrows the pond to at most **{max_bucket}** words")

    if in_candidates and remaining <= 20:
        parts.append("and could win right away")
    elif hard:
        parts.append("Hard Mode safe")

    return fresh, breaks_trap, " — ".join(parts) if parts else "solid everyday probe"


def _riddle_for_last_word(word: str) -> str:
    """Gentle structural clue when only 1 word remains (doesn't bluntly spoil!)."""
    vowels = sum(1 for ch in word if ch in "aeiou")
    repeated = len(set(word)) < 5
    repeat_note = (
        " (with a repeated letter!)" if repeated else " (all 5 letters distinct)"
    )
    return (
        f"only **1 word** left in the pond! it starts with **`{word[0].upper()}`**, "
        f"ends with **`{word[-1].upper()}`**, and has **{vowels} vowel"
        f"{'s' if vowels != 1 else ''}**{repeat_note}."
    )


def build_capy_hint(bank: WordleBank, game: CapyWordleGame) -> CapyHintBundle:
    """Build a human-friendly hint bundle using everyday words (no obscure jargon)."""
    cands = game.candidates
    n = len(cands)
    trap = detect_word_trap(cands)
    split_letters = suggest_splitting_letters(cands, game.history)
    narrow = _narrow_pattern_display(cands) if 1 < n <= 12 else ""

    if n == 0 or game.over:
        return CapyHintBundle(
            remaining=n,
            hard=game.hard,
            adversarial=game.adversarial,
            split_letters=(),
            trap=None,
            suggestions=(),
            only_word_clue="",
            narrow_pattern="",
        )

    if n == 1:
        only = cands[0]
        return CapyHintBundle(
            remaining=1,
            hard=game.hard,
            adversarial=game.adversarial,
            split_letters=(),
            trap=None,
            suggestions=(
                WordHint(
                    word=only,
                    max_bucket=1,
                    buckets=1,
                    in_candidates=True,
                    fresh_letters=(),
                    breaks_trap=False,
                    reason="the last word left hiding in the hot spring!",
                ),
            ),
            only_word_clue=_riddle_for_last_word(only),
            narrow_pattern=" ".join(only.upper()),
        )

    # Turn 0: use curated, familiar everyday English openers (fast & recognizable)
    if not game.history:
        openers = HARD_FRIENDLY_OPENERS if game.hard else NORMAL_FRIENDLY_OPENERS
        suggestions: list[WordHint] = []
        for w, desc in openers[:3]:
            # Quick exact worst-case bucket size for the opener
            pat, surv = choose_adversarial_pattern(cands, w)
            _ = pat
            suggestions.append(
                WordHint(
                    word=w,
                    max_bucket=len(surv),
                    buckets=0,
                    in_candidates=True,
                    fresh_letters=tuple(dict.fromkeys(w)),
                    breaks_trap=False,
                    reason=f"{desc} (cuts 3,209 → at most **{len(surv)}**)",
                )
            )
        return CapyHintBundle(
            remaining=n,
            hard=game.hard,
            adversarial=game.adversarial,
            split_letters=("e", "a", "r", "t")
            if not game.hard
            else ("r", "t", "l", "n"),
            trap=None,
            suggestions=tuple(suggestions),
            only_word_clue="",
            narrow_pattern="",
        )

    # Mid-game: rank ONLY everyday words from nyt-3209 (never obscure Scrabble words!)
    everyday_pool = bank.words_for(DEFAULT_DICT)
    hist_pairs = [(t.word, t.pattern) for t in game.history]
    tried_words = {t.word for t in game.history}
    allowed = (
        filter_hard_allowed(everyday_pool, hist_pairs)
        if game.hard
        else list(everyday_pool)
    )
    allowed = [w for w in allowed if w not in tried_words]
    if not allowed:
        allowed = [w for w in cands if w not in tried_words] or list(cands)

    strategy = "greedy" if game.adversarial else "avg"
    ranked = rank_live_guesses(
        cands,
        allowed,
        limit=6,
        strategy=strategy,
        remaining_guesses=max(1, game.guesses_left),
    )

    kb = compute_keyboard_state(game.history)
    untried = {ch for ch, st in kb.items() if st == "untried"}

    # Prefer distinct-letter everyday words first when buckets tie closely
    hints: list[WordHint] = []
    seen_words: set[str] = set()
    for s in ranked:
        if s.guess in seen_words:
            continue
        seen_words.add(s.guess)
        fresh, breaks_trap, reason = _describe_hint_word(
            s.guess,
            max_bucket=s.max_bucket,
            in_candidates=s.in_candidates,
            remaining=n,
            untried=untried,
            trap=trap,
            hard=game.hard,
            adversarial=game.adversarial,
        )
        hints.append(
            WordHint(
                word=s.guess,
                max_bucket=s.max_bucket,
                buckets=s.buckets,
                in_candidates=s.in_candidates,
                fresh_letters=fresh,
                breaks_trap=breaks_trap,
                reason=reason,
            )
        )
        if len(hints) >= 3:
            break

    return CapyHintBundle(
        remaining=n,
        hard=game.hard,
        adversarial=game.adversarial,
        split_letters=split_letters,
        trap=trap,
        suggestions=tuple(hints),
        only_word_clue="",
        narrow_pattern=narrow,
    )


def format_pattern_int(pat: str) -> int:
    return int_from_pattern(pat)
