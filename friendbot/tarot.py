import random
from dataclasses import dataclass

from friendbot.discord_md import strip_discord_tokens, truncate_safe

MAX_NAME = 80
MAX_QUESTION = 200
SPREAD = ("Past", "Present", "Future")
REVERSED_ODDS = 0.3
FOOTER = "-# Capy shuffles with wet paws. This is for fun, not for decisions."

MAJORS = (
    ("The Fool", "a happy leap with no map", "a leap you keep putting off"),
    ("The Magician", "you have every tool you need", "a trick that fools only you"),
    ("The High Priestess", "a quiet thing you know", "a feeling you talk over"),
    ("The Empress", "plenty, and time to enjoy it", "care for all but yourself"),
    ("The Emperor", "a firm and useful plan", "rules for the sake of rules"),
    ("The Hierophant", "the old way works here", "the old way does not fit you"),
    ("The Lovers", "a choice made with the heart", "a choice you avoid"),
    ("The Chariot", "you steer and it moves", "two wheels that disagree"),
    ("Strength", "soft hands win", "patience that runs thin"),
    ("The Hermit", "time alone gives the answer", "too long in the cave"),
    ("Wheel of Fortune", "luck turns your way", "luck turns, as it does"),
    ("Justice", "a fair result", "a result you must look at again"),
    ("The Hanged Man", "a pause that shows a new view", "a pause that is only a wait"),
    ("Death", "an ending that makes room", "an ending you hold on to"),
    ("Temperance", "the right mix, slowly", "too much of one thing"),
    ("The Devil", "a habit that holds you", "a habit that lets go"),
    ("The Tower", "a sudden change, and a clear floor", "a wobble before the change"),
    ("The Star", "calm hope after a hard time", "hope that needs a nap"),
    ("The Moon", "things are not what they seem", "the fog starts to lift"),
    ("The Sun", "plain and simple joy", "joy behind a small cloud"),
    ("Judgement", "a call to start again", "a call you let ring"),
    ("The World", "a full circle, well closed", "one last step is still open"),
)
RANKS = (
    ("Ace", "a fresh start", "a start that stalls"),
    ("Two", "a balance", "a wobble"),
    ("Three", "growth with friends", "a crowd with no plan"),
    ("Four", "a steady rest", "a rest that goes on too long"),
    ("Five", "a small fight", "a fight that ends"),
    ("Six", "help that arrives", "help that comes late"),
    ("Seven", "a test of nerve", "a doubt"),
    ("Eight", "fast movement", "a detour"),
    ("Nine", "almost there", "one more worry"),
    ("Ten", "a full load", "a load you can put down"),
    ("Page", "curious news", "news that is mostly noise"),
    ("Knight", "a rush forward", "a rush with no brakes"),
    ("Queen", "calm skill", "skill kept hidden"),
    ("King", "sure command", "a stubborn grip"),
)
SUITS = (
    ("Cups", "feelings"),
    ("Wands", "energy"),
    ("Swords", "thoughts"),
    ("Pentacles", "money and snacks"),
)
READINGS = (
    "capy sees a slow river. it goes the right way. so will this.",
    "the cards say yes, then no, then nap. capy agrees with the last one.",
    "capy turned the cards over twice. they said the same thing. be kind and wait.",
    "the steam hides one card. capy thinks that is the important one.",
    "the cards point at a snack. most cards do. capy trusts them.",
)


@dataclass(frozen=True, slots=True)
class Card:
    name: str
    upright: str
    reverse: str


@dataclass(frozen=True, slots=True)
class Draw:
    place: str
    card: Card
    reversed: bool

    @property
    def title(self) -> str:
        return f"{self.card.name} (reversed)" if self.reversed else self.card.name

    @property
    def meaning(self) -> str:
        return self.card.reverse if self.reversed else self.card.upright


def deck() -> list[Card]:
    cards = [Card(*major) for major in MAJORS]
    cards += [
        Card(f"{rank} of {suit}", f"{up} in {field}", f"{down} in {field}")
        for suit, field in SUITS
        for rank, up, down in RANKS
    ]
    return cards


def spread(rng: random.Random) -> list[Draw]:
    cards = rng.sample(deck(), len(SPREAD))
    return [
        Draw(place, card, rng.random() < REVERSED_ODDS)
        for place, card in zip(SPREAD, cards, strict=True)
    ]


def clean_question(raw: str) -> str:
    stripped = strip_discord_tokens(raw)
    kept = "".join(c for c in stripped if c.isprintable() and c not in "@<>`")
    return truncate_safe(" ".join(kept.split()), MAX_QUESTION, ellipsis="").strip()


def facts(draws: list[Draw]) -> str:
    lines = [f"{d.place}: {d.title}, which means {d.meaning}." for d in draws]
    return " ".join(lines)


def tarot_text(name: str, question: str, draws: list[Draw], reading: str) -> str:
    lines = [f"## 🃏 Tarot for {name[:MAX_NAME]}"]
    if question:
        lines.append(f"> {question}")
    lines += [f"**{d.place}:** {d.title}. *{d.meaning}.*" for d in draws]
    lines += [f"🦫 **Capy reads:** {reading}", FOOTER]
    return "\n".join(lines)
