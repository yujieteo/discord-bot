import hashlib
import random
import re
from dataclasses import dataclass

SHORT_WORDS = 3
LONG_GAP_SECONDS = 600
HOOK_ODDS = 0.5

WORDINGS = {
    "A": (
        "If it fits, add a small playful twist or a relevant callback. A reply may end."
    ),
    "B": (
        "Offer one small playful choice only when it fits the current request. "
        "Explain an existing control only if asked how to use the bot. "
        "Do not invite gifts or repeat invitations. A reply may end."
    ),
}
HOOK = (
    "If the conversation is playful and still open, you may add a small twist, "
    "callback or easy choice grounded in the message. Tease the situation or your "
    "own capybara logic, not the person. Skip it for thanks, goodbyes, stop requests, "
    "frustration or serious concerns. A complete reply without a hook is fine. "
    "Keep it kind and safe for work, with no guilt and no pings."
)
CLOSING_TURNS = frozenset(
    {
        "bye",
        "goodbye",
        "good night",
        "goodnight",
        "thanks",
        "thank you",
        "stop",
        "stop it",
        "please stop",
        "leave me alone",
        "go away",
        "no thanks",
        "im done",
        "i'm done",
        "that is all",
        "thanks so much",
        "thank you so much",
        "good night capy",
        "bye capy",
        "goodbye capy",
        "stop please",
        "leave me alone please",
        "that's all",
        "thanks that's all",
        "thank you that's all",
    }
)


def is_closing(text: str) -> bool:
    normal = " ".join(
        re.sub(r"[^\w\s']", " ", text.casefold().replace("\u2019", "'")).split()
    )
    starts = ("please stop ", "stop ", "leave me alone ", "no more jokes")
    closing = normal in CLOSING_TURNS or normal.startswith(starts)
    assert isinstance(closing, bool), "closing is boolean"
    assert not normal or normal == normal.strip(), "text is normalized"
    return closing


def hook_allowed(text: str) -> bool:
    allowed = not is_closing(text)
    assert isinstance(allowed, bool), "hook permission is boolean"
    assert allowed != is_closing(text), "closing turns have no hook"
    return allowed


@dataclass(frozen=True)
class Turn:
    depth: int
    words: int
    gap: int
    wording: str
    fading: bool
    hook: bool
    persona: str = "old_man"
    callback: str = ""


def prompt_wording(turn: Turn | None, text: str) -> str:
    if turn is None or not hook_allowed(text):
        return ""
    assert turn.wording in WORDINGS, "wording is known"
    assert hook_allowed(text), "closing turns have no suggestion"
    return turn.wording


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
