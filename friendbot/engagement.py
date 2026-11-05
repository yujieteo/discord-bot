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
    return words <= SHORT_WORDS or gap > LONG_GAP_SECONDS or depth >= DEEP_TURNS


def first_wording(message_id: int) -> str:
    return "AB"[message_id % 2]


def plan_turn(
    rng: random.Random,
    *,
    depth: int,
    words: int,
    gap: int | None,
    wording: str,
) -> Turn:
    is_fading = gap is not None and fading(depth, words, gap)
    hook = is_fading and rng.random() < HOOK_ODDS
    return Turn(depth, words, gap or 0, wording, is_fading, hook)
