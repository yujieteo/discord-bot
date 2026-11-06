import hashlib
import random
from dataclasses import dataclass

SHORT_WORDS = 3
LONG_GAP_SECONDS = 600
HOOK_ODDS = 0.5

WORDINGS = {
    "A": "Sometimes end by saying what you want next.",
    "B": (
        "Only when it fits the conversation, occasionally suggest one existing "
        "command: ?play, ?givecapy, or ?draw. Never pressure them."
    ),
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
    assert depth >= 0, "depth must not be negative"
    return words <= SHORT_WORDS or gap > LONG_GAP_SECONDS


def first_wording(message_id: int) -> str:
    assert len(WORDINGS) == len("AB"), "one wording per letter"
    assert message_id >= 0, "message id must not be negative"
    digest = hashlib.sha256(str(message_id).encode("ascii")).digest()
    wording = "AB"[digest[0] % 2]
    assert wording in WORDINGS, "wording must be a known key"
    return wording


def plan_turn(
    rng: random.Random, *, depth: int, words: int, gap: int | None, wording: str
) -> Turn:
    assert 0 <= HOOK_ODDS <= 1, "hook odds must be a probability"
    assert LONG_GAP_SECONDS > 0, "long gap must be positive"
    elapsed = max(0, gap) if gap is not None else 0
    is_fading = gap is not None and fading(depth, words, elapsed)
    hook = is_fading and rng.random() < HOOK_ODDS
    turn = Turn(depth, words, elapsed, wording, is_fading, hook)
    assert turn.gap >= 0, "gap must not be negative"
    assert not turn.hook or turn.fading, "a hook only fires on a fading turn"
    return turn
