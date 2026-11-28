import re

from friendbot.personas import persona_of

STYLE = "crayon drawing"


SELF_PORTRAIT = re.compile(r"\byourself\b|\bself[ -]portrait\b|^you$", re.IGNORECASE)


MAX_PROMPT = 200


SKILL = re.compile(
    r"^\s*(?:please\s+)?(?:draw|paint|sketch|doodle)\b[\s:,]*(?P<text>\S.*)$",
    re.IGNORECASE | re.DOTALL,
)


BLOCKED_WORDS = (
    "sex",
    "sexy",
    "sexual",
    "sexually",
    "porn",
    "porno",
    "pornographic",
    "nsfw",
    "nude",
    "nudes",
    "nudity",
    "topless",
    "boob",
    "boobs",
    "tits",
    "titty",
    "titties",
    "nipple",
    "nipples",
    "penis",
    "dick",
    "vagina",
    "pussy",
    "genital",
    "genitals",
    "genitalia",
    "cum",
    "orgasm",
    "erotic",
    "erection",
    "hentai",
    "blowjob",
    "handjob",
    "fetish",
    "bdsm",
    "rape",
    "rapist",
    "gore",
    "gory",
    "decapitate",
    "decapitated",
    "decapitation",
    "behead",
    "beheaded",
    "dismember",
    "dismembered",
    "mutilate",
    "mutilated",
    "mutilation",
    "disembowel",
    "disemboweled",
    "entrails",
    "intestines",
    "viscera",
    "severed",
    "cadaver",
    "gutted",
    "mangled",
)


BLOCKED = re.compile(r"\b(?:" + "|".join(BLOCKED_WORDS) + r")\b")


LEET = str.maketrans("01345$@!", "oieassai")


def blocked(text: str) -> bool:
    return BLOCKED.search(text.lower().translate(LEET)) is not None


def request_for(text: str, persona: str | None = None) -> str:
    chosen = None if persona is None else persona_of(persona)
    style = STYLE if chosen is None else chosen.drawing
    appearance = "" if chosen is None else chosen.appearance
    subject = " ".join(text.split())[:MAX_PROMPT]
    if chosen is not None and SELF_PORTRAIT.search(subject):
        subject = f"{appearance}, {subject}"
    return f"{subject}, {style}"
