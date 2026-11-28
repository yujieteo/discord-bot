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
    "naked",
    "topless",
    "bottomless",
    "boob",
    "boobs",
    "tit",
    "tits",
    "titty",
    "titties",
    "nipple",
    "nipples",
    "penis",
    "dick",
    "cock",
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
    "blood",
    "bloody",
    "bleed",
    "bleeding",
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
    "guts",
    "entrails",
    "intestines",
    "viscera",
    "severed",
    "corpse",
    "corpses",
    "cadaver",
    "gutted",
    "mangled",
    "slaughter",
    "slaughtered",
)


BLOCKED = re.compile(r"\b(?:" + "|".join(BLOCKED_WORDS) + r")\b")


LEET = str.maketrans("01345$@!", "oieassai")


SPELLED = re.compile(r"\b(?:\w[\s.\-_*]+){2,}\w\b")


def squash(match: re.Match[str]) -> str:
    return re.sub(r"[\s.\-_*]", "", match.group())


def blocked(text: str) -> bool:
    plain = text.lower().translate(LEET)
    joined = SPELLED.sub(squash, plain)
    return any(BLOCKED.search(candidate) for candidate in (plain, joined))


def request_for(text: str, persona: str | None = None) -> str:
    chosen = None if persona is None else persona_of(persona)
    style = STYLE if chosen is None else chosen.drawing
    appearance = "" if chosen is None else chosen.appearance
    subject = " ".join(text.split())[:MAX_PROMPT]
    if chosen is not None and SELF_PORTRAIT.search(subject):
        subject = f"{appearance}, {subject}"
    return f"{subject}, {style}"
