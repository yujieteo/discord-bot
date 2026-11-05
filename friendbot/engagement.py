import random
from dataclasses import dataclass

SHORT_WORDS = 3
LONG_GAP_SECONDS = 600
DEEP_TURNS = 4
HOOK_ODDS = 0.5

WORDINGS = {
    "A": "Sometimes end by saying what you want next.",
    "B": "Sometimes end by nudging them toward a command, such as ?givecapy.",
}
HOOK = (
    "End your reply with one playful jab that gently pokes fun at the person "
    "about something they just said, so they want to answer back. "
    "It is a jab, not a question. Keep it kind and safe for work, "
    "with no guilt and no pings."
)


@dataclass(frozen=True)
class Turn:
    depth: int
    words: int
    gap: int
    wording: str
    fading: bool
    hook: bool


def fading(depth: int, words: int, gap: int) -> bool:
    assert SHORT_WORDS >= 0, "short word limit must not be negative"
    assert DEEP_TURNS > 0, "deep turn threshold must be positive"
    return words <= SHORT_WORDS or gap > LONG_GAP_SECONDS or depth >= DEEP_TURNS


def first_wording(message_id: int) -> str:
    assert len(WORDINGS) == len("AB"), "one wording per letter"
    wording = "AB"[message_id % 2]
    assert wording in WORDINGS, "wording must be a known key"
    return wording


def plan_turn(
    rng: random.Random,
    *,
    depth: int,
    words: int,
    gap: int | None,
    wording: str,
) -> Turn:
    assert 0 <= HOOK_ODDS <= 1, "hook odds must be a probability"
    assert LONG_GAP_SECONDS > 0, "long gap must be positive"
    is_fading = gap is not None and fading(depth, words, gap)
    hook = is_fading and rng.random() < HOOK_ODDS
    turn = Turn(depth, words, gap or 0, wording, is_fading, hook)
    assert turn.gap >= 0 or gap is not None, "missing gap must become zero"
    assert not turn.hook or turn.fading, "a hook only fires on a fading turn"
    return turn
