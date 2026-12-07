import re

from friendbot.personas import persona_of

STYLE = "crayon drawing"


SELF_PORTRAIT = re.compile(
    r"\byourself\b|\bself[ -]portrait\b|^you$|你自己|自画像", re.IGNORECASE
)


MAX_PROMPT = 200
MAX_ENHANCED_PROMPT = 500


SKILL = re.compile(
    r"^\s*(?:please\s+)?(?:draw|paint|sketch|doodle)\b[\s:,]*(?P<text>\S.*)$",
    re.IGNORECASE | re.DOTALL,
)
CLOSED_THINK = re.compile(
    r"<(?:think|thought|reasoning)>.*?</(?:think|thought|reasoning)>",
    re.IGNORECASE | re.DOTALL,
)
UNCLOSED_THINK = re.compile(
    r"<(?:think|thought|reasoning)>.*$",
    re.IGNORECASE | re.DOTALL,
)
STRAY_CLOSE_THINK = re.compile(
    r"</(?:think|thought|reasoning)>",
    re.IGNORECASE,
)
CODE_FENCE = re.compile(r"^```(?:[a-z]+)?\s*|\s*```$", re.IGNORECASE)
ENHANCED_PREFIX = re.compile(
    r"^(?:(?:sure|okay|alright|certainly|of course)[,!.\s]+)?"
    r"(?:here(?:'s| is)\s+(?:the|an|your|a)\s+)?"
    r"(?:enhanced\s+|refined\s+|expanded\s+|final\s+|image\s+|drawing\s+)?"
    r"prompt\s*:\s*",
    re.IGNORECASE,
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


def clip_prompt(text: str, limit: int = MAX_PROMPT) -> str:
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    head = flat[:limit]
    cut = head.rfind(" ")
    if cut >= limit // 2:
        return head[:cut].rstrip(" ,;:")
    return head.rstrip()


def clean_enhanced_prompt(text: str) -> str:
    cleaned = CLOSED_THINK.sub("", text)
    cleaned = UNCLOSED_THINK.sub("", cleaned)
    cleaned = STRAY_CLOSE_THINK.sub("", cleaned).strip()
    cleaned = CODE_FENCE.sub("", cleaned).strip()
    cleaned = ENHANCED_PREFIX.sub("", cleaned).strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {'"', "'"}:
        cleaned = cleaned[1:-1].strip()
    return clip_prompt(cleaned, MAX_ENHANCED_PROMPT)


def request_for(text: str, persona: str | None = None) -> str:
    chosen = None if persona is None else persona_of(persona)
    style = STYLE if chosen is None else chosen.drawing
    appearance = "" if chosen is None else chosen.appearance
    subject = clip_prompt(text, MAX_PROMPT)
    if chosen is not None and SELF_PORTRAIT.search(subject):
        subject = f"{appearance}, {subject}"
    return f"{subject}, {style}"
