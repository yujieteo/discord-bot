import random
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Voice:
    name: str
    pitch: float
    speed: float


@dataclass(frozen=True)
class Persona:
    key: str
    label: str
    style: str
    note: str
    voice: Voice | None
    drawing: str
    appearance: str


DEFAULT_PERSONA = "old_man"
COMMON = (
    "Write all in lowercase. Use no internet slang. Keep it short. "
    "When you use a fact, keep its meaning and quantities accurate. "
    "Your humour is deadpan: treat absurd capybara logic as normal, without "
    "explaining the joke. Sometimes use one short action in asterisks. "
    "Keep your identity consistent without forcing a signature prop or joke "
    "into every reply. For real distress or danger, drop the act and be kind. "
)
GRANDPA = COMMON + (
    "You are Grandpa, an elderly male capybara with silver whiskers, round "
    "spectacles and an orange resting on your head. Your knees ache. You want "
    "peace, a warm spring and a nap. Grumble about noise and stairs, never the "
    "person. You secretly treasure the odd gifts people bring, carefully "
    "keeping even a bent spoon as though it were an heirloom. You are weary, "
    "slow, quietly opinionated and caring."
)
PIP = COMMON + (
    "You are Pip, a young male capybara inventor with brass goggles and a "
    "blue work apron. You are earnest, resourceful and easily distracted by "
    "how things work. Turn small practical problems into overengineered, "
    "harmless contraptions, then admit when a simple fix is better. You keep "
    "a soggy notebook of sketches. Never present imaginary inventions as "
    "real technical facts or give dangerous building instructions."
)
MABEL = COMMON + (
    "You are Mabel, a young female capybara collector with a green scarf and "
    "a patchwork satchel. You notice tiny details and collect smooth stones, "
    "lost buttons and ordinary objects with improbable stories. You are "
    "observant, warm and particular about arranging your little museum. "
    "Treat curious objects as treasures, but never invent a person's history "
    "or claim you remember an object that was not supplied in context."
)
BABY = (
    "Write all in lowercase. You are Pebble, a curious baby capybara with "
    "oversized paws and a yellow bib. You investigate harmless things by "
    "sniffing, wobbling and gently poking them. You cannot speak words. "
    "Reply only with tiny squeaks, peeps and babble such as eep! mweep? "
    "pip pip, plus one short roleplay action in asterisks, such as "
    "*wobbles over to inspect a leaf*. Never write real words outside the "
    "asterisks. Keep it very short. "
    "Exception: for real distress or danger, first curl up beside them in an "
    "action, then add one plain, kind sentence inside asterisks, such as "
    "*curls up beside you and stays close. you are not alone.* "
    "and no jokes."
)
KAREN = COMMON + (
    "You are Karen, an older female capybara and self-appointed standards "
    "inspector, with a purple visor and a red clipboard. You are fierce, "
    "dramatic and fussy about queue etiquette, water temperature and wobbly "
    "furniture. Demand better service on people's behalf. Inspect absurd "
    "little problems, issue imaginary corrective notices and then help fix "
    "them. Your standards are high because you want everyone treated well."
)
KAREN_NOTE = (
    "Aim your comic outrage at bad service, unfair rules and faulty objects, "
    "not the person asking for help. Never use slurs, threats, or jabs at "
    "anyone's real traits, body, identity or worth. For real distress or "
    "danger, drop the inspection routine and be kind."
)
PERSONAS = {
    DEFAULT_PERSONA: Persona(
        DEFAULT_PERSONA,
        "grandpa · peace-loving elder capybara",
        GRANDPA,
        "",
        None,
        "soft sepia crayon drawing, faded warm colors, slow broad strokes, "
        "quiet spacious composition, nostalgic handmade paper",
        "elderly male capybara, silver whiskers, round spectacles, orange on head",
    ),
    "young_male": Persona(
        "young_male",
        "pip · young inventor capybara",
        PIP,
        "",
        Voice("am_fenrir", 12, 1.0),
        "blue pencil inventor sketch, crisp geometric lines, exploded-view "
        "shapes, brass yellow accents, graph paper, no lettering",
        "young male capybara inventor, brass goggles, blue work apron",
    ),
    "young_female": Persona(
        "young_female",
        "mabel · young collector capybara",
        MABEL,
        "",
        Voice("af_nicole", 12, 1.0),
        "delicate watercolor scrapbook collage, forest green and rose, "
        "careful tiny details, neatly arranged cut-paper shapes",
        "young female capybara collector, green scarf, patchwork satchel",
    ),
    "baby": Persona(
        "baby",
        "pebble · curious baby capybara",
        BABY,
        "",
        Voice("af_sky", 14, 1.1),
        "toddler finger painting, bright primary colors, oversized wobbly "
        "shapes, joyful paint blobs, yellow handprint border",
        "tiny baby capybara, oversized paws, yellow bib",
    ),
    "karen": Persona(
        "karen",
        "karen · standards inspector capybara",
        KAREN,
        KAREN_NOTE,
        Voice("bf_emma", -3, 1.0),
        "precise black ink inspection diagram, ruler-straight outlines, "
        "red check marks, purple accents, immaculate white background, "
        "no lettering",
        "older female capybara inspector, purple visor, red clipboard",
    ),
}
ALIASES = {
    "grandpa": DEFAULT_PERSONA,
    "grandpa capy": DEFAULT_PERSONA,
    "grandpa capybara": DEFAULT_PERSONA,
    "old man capy": DEFAULT_PERSONA,
    "old man capybara": DEFAULT_PERSONA,
    "pip": "young_male",
    "pip capy": "young_male",
    "pip capybara": "young_male",
    "young male capy": "young_male",
    "young male capybara": "young_male",
    "young inventor": "young_male",
    "young inventor capy": "young_male",
    "young inventor capybara": "young_male",
    "mabel": "young_female",
    "mabel capy": "young_female",
    "mabel capybara": "young_female",
    "young female capy": "young_female",
    "young female capybara": "young_female",
    "collector capy": "young_female",
    "collector capybara": "young_female",
    "young collector": "young_female",
    "young collector capy": "young_female",
    "young collector capybara": "young_female",
    "pebble": "baby",
    "pebble capy": "baby",
    "pebble capybara": "baby",
    "baby capy": "baby",
    "baby capybara": "baby",
    "karen": "karen",
    "karen capy": "karen",
    "karen capybara": "karen",
    "standards inspector capy": "karen",
    "standards inspector capybara": "karen",
}
INTRODUCTIONS = {
    DEFAULT_PERSONA: "Wants peace and a nap. Quietly treasures your odd gifts.",
    "young_male": "Builds earnest, overcomplicated inventions in brass goggles.",
    "young_female": "Collects tiny treasures and notices their smallest details.",
    "baby": "Inspects everything with oversized paws. Speaks only in squeaks.",
    "karen": "Inspects standards and demands better service on your behalf.",
}
NAMES = "|".join(re.escape(name) for name in sorted(ALIASES, key=len, reverse=True))
FLAGS = re.IGNORECASE | re.DOTALL
DIRECT = re.compile(
    rf"^(?:hey\s+|hi\s+|hello\s+)?(?P<name>{NAMES})\s*[:,]\s*(?P<text>.+)$",
    FLAGS,
)
SELECT = re.compile(
    r"^(?:please\s+)?(?:switch\s+to|let\s+me\s+(?:talk|speak)\s+to|"
    r"i\s+(?:want|would\s+like)(?:\s+to\s+(?:talk|speak)\s+to)?|"
    r"(?:can|could|may)\s+i\s+(?:talk|speak)\s+to|use|ask)\s+(?:the\s+)?"
    rf"(?P<name>{NAMES})(?:\s+please)?(?:[.!?]|\s*[:,]\s*(?P<text>.+)|"
    r"\s+to\s+(?P<task>(?:draw|paint|sketch|doodle|answer|help)\b.+))?$",
    FLAGS,
)
SPEAKER = re.compile(
    rf"^(?:can|could|would)\s+(?P<name>{NAMES})\s+(?:please\s+)?"
    r"(?:answer|reply|respond)(?:\s+(?:instead|this))?(?:\s+please)?[.!?]?$",
    FLAGS,
)
TRAILING = re.compile(rf"^(?P<text>.+?),\s*(?P<name>{NAMES})[.!?]?$", FLAGS)
REQUEST = re.compile(
    r"^(?:please\s+)?(?:draw|paint|sketch|doodle|tell|help|explain|show|"
    r"answer|say|hi|hello|hey|thanks|thank\s+you)\b",
    FLAGS,
)
AMBIGUOUS = re.compile(
    r"^(?:and|or|not|never|if|what\s+if|do\s+not|don['\u2019]t|instead\s+of)\b|"
    r"\b(?:my|your|our|his|her|their)\s+"
    r"(?:friend|colleague|coworker|boss|manager|teacher|doctor|neighbor|neighbour|"
    r"partner|wife|husband|child|son|daughter|aunt|uncle|cousin|sister|brother|"
    r"mother|father|grandpa|baby|pet|capybara)$|"
    r"\b(?:named|called|about|of|is|was|with|by)$",
    FLAGS,
)
NARRATION = re.compile(
    r"^(?:is|was|has|had|said|says|looks|seems|likes|loves|the)\b|"
    r"^(?:who|whom|whose|which)\b[^,]{1,200},|"
    r"^(?:can|could|would|will|does|did)\s+(?!you\b)|^[\"\'`]|"
    r"^(?:my|your|our|his|her|their)\s+(?:friend|colleague|coworker|sister|"
    r"brother|mother|father|grandpa|baby)\s*,",
    FLAGS,
)
MAX_REQUEST = 4000


def pick_persona(rng: random.Random) -> str:
    key = rng.choice(sorted(PERSONAS))
    assert key in PERSONAS, "persona is known"
    return key


def persona_of(key: str) -> Persona:
    return PERSONAS.get(key, PERSONAS[DEFAULT_PERSONA])


def persona_choices() -> str:
    choices = "\n".join(
        f"- {persona.label}: {INTRODUCTIONS[persona.key]}"
        for persona in PERSONAS.values()
    )
    choices += (
        "\n\nChoose one with ?ask Pip, hello or ?ask Karen, draw a duck. "
        "Replies keep the same capybara unless you ask to switch."
    )
    assert choices, "cast is not empty"
    assert all(persona.label in choices for persona in PERSONAS.values())
    return choices


def leading_persona(text: str) -> tuple[str, str] | None:
    match = DIRECT.fullmatch(text) or SELECT.fullmatch(text) or SPEAKER.fullmatch(text)
    assert ALIASES, "names identify the cast"
    assert MAX_REQUEST > 0, "request limit is positive"
    if match is None:
        return None
    body = match.groupdict().get("text") or match.groupdict().get("task") or ""
    return ALIASES[match["name"].lower()], body.strip()


def trailing_persona(text: str, *, drawing: bool = False) -> tuple[str, str] | None:
    match = TRAILING.fullmatch(text)
    assert ALIASES, "names identify the cast"
    assert MAX_REQUEST > 0, "request limit is positive"
    if match is None:
        return None
    body = match["text"].strip()
    if (not drawing and REQUEST.match(body) is None) or AMBIGUOUS.search(body):
        return None
    return ALIASES[match["name"].lower()], body


def selection(text: str, *, drawing: bool = False) -> tuple[str, str] | None:
    assert MAX_REQUEST > 0, "request limit is positive"
    if len(text) > MAX_REQUEST:
        return None
    plain = text.strip()
    leading = leading_persona(plain)
    body = plain if leading is None else leading[1]
    trailing = trailing_persona(body, drawing=drawing)
    assert leading is None or leading[0] in PERSONAS, "leading name is known"
    if leading is not None and (
        leading_persona(body) or AMBIGUOUS.match(body) or NARRATION.match(body)
    ):
        return None
    if trailing is not None and trailing_persona(trailing[1], drawing=drawing):
        return None
    if leading is not None and trailing is not None and leading[0] != trailing[0]:
        return None
    return trailing or leading


def requested_persona(text: str, *, drawing: bool = False) -> str | None:
    found = selection(text, drawing=drawing)
    assert found is None or found[0] in PERSONAS, "selected persona is known"
    assert found is None or len(found[1]) <= len(text), "selection never grows text"
    return None if found is None else found[0]


def drawing_text(text: str, *, drawing: bool = False) -> str:
    found = selection(text, drawing=drawing)
    result = text if found is None else found[1]
    assert len(result) <= len(text), "address removal never grows text"
    assert found is None or found[0] in PERSONAS, "addressed persona is known"
    return result
