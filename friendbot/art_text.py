import random
from collections.abc import Collection, Sequence

from friendbot.canvas import Dice

MAX_WORDS = 60
MAX_NAME = 80
PLAIN = " '-.,!?"
NUMBER_ODDS = 0.3
MAX_NUMBER = 99
EIGHTH = 0.125
FULL_LIT = 100
SOLVED = "solved"

ART_USAGE = (
    "🖼️ `?art` paints a picture. `?art warm soup` paints your words. "
    "Put a style first to choose it: `?art {style} warm soup`."
)
ART_FOOTER = "-# The same words always paint the same picture: `?art {style} {words}`."
SEAL_FOOTER = "-# One seal per friend. It never changes."
SKY_FOOTER = "-# One sky per night, the same for all. The moon phase is the real one."
MAZE_FOOTER = "-# The same words always build the same maze: `?maze {words}`."
CAPYSONA_FOOTER = "-# One capy per friend. It never changes."
FLAG_FOOTER = "-# The same words always raise the same flag: `?flag {words}`."
FLOWERS_FOOTER = "-# Capy picks new flowers each day."
PALETTE_FOOTER = "-# The same words always mix the same colours: `?palette {words}`."
ART_BUSY = "🖼️ Capy has too many pictures to paint. Try again in a moment."

ADJECTIVES = (
    "warm",
    "slow",
    "round",
    "wet",
    "quiet",
    "tiny",
    "sleepy",
    "golden",
    "lost",
    "polite",
    "second",
    "damp",
    "patient",
    "soft",
    "loud",
    "late",
)
NOUNS = (
    "orange",
    "towel",
    "duck",
    "spoon",
    "melon",
    "puddle",
    "bucket",
    "pebble",
    "kettle",
    "sock",
    "goose",
    "blanket",
    "teapot",
    "cloud",
    "carrot",
    "rock",
)
ART_LINES = (
    "capy painted this with one paw. the other paw held the orange.",
    "capy used every colour it could reach from the hot spring.",
    "capy calls this one finished. capy will not explain it.",
    "capy looked at the words for a long time. then this happened.",
    "the orange helped. the orange has a good eye.",
    "capy made it in one go. capy does not own an eraser.",
    "a duck saw it first. the duck said nothing. high praise.",
    "capy thinks it is about soup. most things are.",
    "capy painted it slowly. the paint dried faster than capy.",
    "it looked different in capy's head. capy likes this one more.",
)
SEAL_LINES = (
    "capy pressed it into warm wax with the bad knee.",
    "the ducks accept this seal on all papers.",
    "capy checked the records. this one is yours.",
    "stamp it on a melon. then the melon is yours too.",
    "capy made one for each friend. this is the roundest.",
)
SKY_LINES = (
    "capy counted the stars twice. the second count was a nap.",
    "the orange looks at the moon. the moon looks back. nobody blinks.",
    "the water is warm. the sky is far. capy likes both where they are.",
    "capy named one star after a duck. the duck does not know.",
    "the steam goes up. capy stays down. this is the right order.",
    "a quiet night. capy heard one frog and trusted it.",
    "capy keeps the sky as it is. capy changed nothing. you are welcome.",
)
MAZE_LINES = (
    "the orange waits. the orange has time.",
    "capy would go around. there is no around.",
    "capy built the walls, then forgot the way.",
    "a duck solved it once. the duck will not say how.",
    "capy walks slowly. every wall gets a look.",
)
FLOWER_LINES = (
    "the tall one is from the duck.",
    "capy did not eat any. capy thought about it.",
    "one of them is lettuce. capy stands by the choice.",
    "they smell of warm water and good plans.",
    "capy carried them the whole way. it was four steps.",
    "keep them near a window. windows like that.",
)
SHOOTING = "🌠 A shooting star. Capy made a wish. It was a melon."
MOONS = (
    ("🌑", "new moon"),
    ("🌒", "waxing crescent"),
    ("🌓", "first quarter"),
    ("🌔", "waxing gibbous"),
    ("🌕", "full moon"),
    ("🌖", "waning gibbous"),
    ("🌗", "last quarter"),
    ("🌘", "waning crescent"),
)


def split_words(raw: str, prefixes: Collection[str]) -> tuple[str | None, str]:
    kept = "".join(c for c in raw.casefold() if c.isalnum() or c in PLAIN)
    words = " ".join(kept.split())
    head, _, rest = words.partition(" ")
    prefix = head if head in prefixes else None
    words = (rest if prefix is not None else words)[:MAX_WORDS].strip()
    assert len(words) <= MAX_WORDS, "words stay short"
    assert "@" not in words, "words cannot mention"
    return prefix, words


def clean_words(raw: str) -> str:
    return split_words(raw, ())[1]


def clean_name(raw: str) -> str:
    kept = "".join(c for c in raw if c.isalnum() or c in PLAIN)
    name = " ".join(kept.split())[:MAX_NAME].strip() or "a friend"
    assert name, "a friend has a name"
    assert "@" not in name, "name cannot mention"
    return name


def title(rng: random.Random) -> str:
    words = f"{rng.choice(ADJECTIVES)} {rng.choice(NOUNS)}"
    if rng.random() < NUMBER_ODDS:
        words += f" {rng.randint(2, MAX_NUMBER)}"
    assert clean_words(words) == words, "a title is clean"
    return words


def line_for(key: str, lines: Sequence[str]) -> str:
    line = Dice(f"line:{key}").pick(lines)
    assert line in lines, "the line comes from the list"
    return line


def star_name(day: str) -> str:
    dice = Dice(f"stars:{day}")
    name = f"The {dice.pick(ADJECTIVES).title()} {dice.pick(NOUNS).title()}"
    assert name.startswith("The "), "a constellation has an article"
    return name


def moon_name(phase: float) -> tuple[str, str]:
    index = int((phase + EIGHTH / 2) / EIGHTH) % len(MOONS)
    assert 0 <= phase < 1, "phase is a part of the month"
    assert 0 <= index < len(MOONS), "the moon has a name"
    return MOONS[index]


def art_text(words: str, style: str, colours: str) -> str:
    lines = [
        f"## 🖼️ {words}",
        f"🎨 **Style:** {style} · **Colours:** {colours}",
        f"🦫 {line_for(f'art:{words}', ART_LINES)}",
        ART_FOOTER.format(style=style, words=words),
    ]
    text = "\n".join(lines)
    assert text.startswith("## 🖼️ "), "art starts with its heading"
    assert text.endswith("`."), "art ends with the command"
    return text


def seal_text(name: str, colours: str, key: str) -> str:
    lines = [
        f"## 🔏 Seal of {clean_name(name)}",
        f"🎨 **Wax:** {colours}",
        f"🦫 {line_for(f'seal:{key}', SEAL_LINES)}",
        SEAL_FOOTER,
    ]
    text = "\n".join(lines)
    assert text.startswith("## 🔏 "), "seal starts with its heading"
    assert text.endswith(SEAL_FOOTER), "seal ends with the footer"
    return text


def sky_text(day: str, phase: float, lit: int, stars: int, *, shooting: bool) -> str:
    mark, name = moon_name(phase)
    lines = [
        f"## 🌙 The sky over the hot spring, {day}",
        f"{mark} **Moon:** {name}, {lit}% lit",
        f"⭐ **Stars:** capy counted {stars}",
        f"✨ **Constellation:** {star_name(day)}",
    ]
    if shooting:
        lines.append(SHOOTING)
    lines += [f"🦫 {line_for(f'sky:{day}', SKY_LINES)}", SKY_FOOTER]
    assert 0 <= lit <= FULL_LIT, "lit part is a percentage"
    assert stars > 0, "the sky has stars"
    return "\n".join(lines)


def maze_text(words: str, steps: int, *, solved: bool) -> str:
    task = (
        f"The way to the orange has {steps} steps."
        if solved
        else "Lead capy to the orange with your eyes."
    )
    lines = [
        f"## 🌀 Maze of {words}",
        f"🦫 {task} {line_for(f'maze:{words}', MAZE_LINES)}",
        MAZE_FOOTER.format(words=words),
    ]
    text = "\n".join(lines)
    assert text.startswith("## 🌀 "), "maze starts with its heading"
    assert steps > 0, "the way has steps"
    return text


def capysona_text(name: str, traits: dict[str, str]) -> str:
    lines = [
        f"## 🦫 The capy of {clean_name(name)}",
        f"📛 **Name:** {traits['name']}",
        f"🎩 **Wears:** {traits['hat']} · **Mood:** {traits['mood']}",
        f"🧣 **Also has:** {traits['extra']}",
        f"🍉 **Favourite snack:** {traits['snack']}",
        f"✨ **Skill:** {traits['skill']}",
        CAPYSONA_FOOTER,
    ]
    text = "\n".join(lines)
    assert text.startswith("## 🦫 "), "capysona starts with its heading"
    assert text.endswith(CAPYSONA_FOOTER), "capysona ends with the footer"
    return text


def flag_text(words: str, nation: str, facts: tuple[str, str, str]) -> str:
    motto, animal, dish = facts
    lines = [
        f"## 🏳️ Flag of {nation}",
        f"📜 **Motto:** {motto}",
        f"🦆 **National animal:** {animal}",
        f"🍲 **National dish:** {dish}",
        FLAG_FOOTER.format(words=words),
    ]
    text = "\n".join(lines)
    assert text.startswith("## 🏳️ "), "flag starts with its heading"
    assert nation in text, "flag names the nation"
    return text


def flowers_text(name: str, giver: str, count: int, key: str) -> str:
    who, sender = clean_name(name), clean_name(giver)
    source = "" if who == sender else f", from {sender}"
    line = line_for(f"flowers:{key}", FLOWER_LINES)
    lines = [
        f"## 💐 Flowers for {who}",
        f"🦫 capy picked {count} flowers for {who}{source}. {line}",
        FLOWERS_FOOTER,
    ]
    text = "\n".join(lines)
    assert text.startswith("## 💐 "), "flowers start with their heading"
    assert count > 0, "the bunch has flowers"
    return text


def palette_text(words: str, codes: str) -> str:
    rows: list[str] = []
    for code in codes.split():
        dice = Dice(f"colour:{code}")
        rows.append(f"`#{code}` {dice.pick(ADJECTIVES)} {dice.pick(NOUNS)}")
    lines = [f"## 🎨 Colours of {words}", *rows, PALETTE_FOOTER.format(words=words)]
    text = "\n".join(lines)
    assert text.startswith("## 🎨 "), "palette starts with its heading"
    assert len(rows) == len(codes.split()), "one row per colour"
    return text
