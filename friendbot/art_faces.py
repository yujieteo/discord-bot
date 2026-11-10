import math
from dataclasses import dataclass

from friendbot.art_palettes import Palette, pick_palette
from friendbot.canvas import Canvas, Colour, Dice, mix, rgb

SIZE = 800
MID = SIZE / 2
TURN = 2 * math.pi
RAYS = 14
NAME_PARTS = 3
FURS = (0x9C6B45, 0xB07D4F, 0x8A5A3C, 0xC08A5A, 0x7A5236, 0xA9744B)
HATS = (
    "an orange",
    "a melon slice",
    "a bucket",
    "a towel",
    "a leaf",
    "a crown",
    "a duck",
)
MOODS = ("calm", "sleepy", "wide awake", "suspicious", "pleased")
EXTRAS = ("nothing", "a scarf", "round glasses", "a flower", "rosy cheeks")
TITLES = (
    "Sir",
    "Madam",
    "Captain",
    "Doctor",
    "Old",
    "Young",
    "Judge",
    "Uncle",
    "Auntie",
)
FIRSTS = (
    "Damp",
    "Soft",
    "Round",
    "Slow",
    "Warm",
    "Quiet",
    "Polite",
    "Sleepy",
    "Golden",
)
LASTS = (
    "Pebble",
    "Kettle",
    "Puddle",
    "Spoon",
    "Towel",
    "Melon",
    "Bucket",
    "Noodle",
    "Sock",
)
SNACKS = (
    "cold watermelon",
    "one perfect orange",
    "lettuce, no notes",
    "corn on the cob",
    "a pumpkin, whole",
    "grass with a view",
    "a carrot from next Tuesday",
    "warm bread it did not pay for",
)
SKILLS = (
    "can nap with eyes open",
    "knows every duck by name",
    "floats without trying",
    "wins staring contests against the moon",
    "finds the warm spot first",
    "balances four oranges, in theory",
    "forgives geese, slowly",
    "can hear a snack open two rooms away",
)
INK = rgb(0x2B2D42)
WHITE = rgb(0xFFFDF2)
ORANGE = rgb(0xF28C28)
LEAF = rgb(0x4F8A4B)
GOLD = rgb(0xF2C14E)
ROSE = rgb(0xE8848B)
EYE_Y = 392.0
EYE_X = 118.0


@dataclass(frozen=True)
class Persona:
    name: str
    fur: Colour
    hat: int
    mood: int
    extra: int
    snack: str
    skill: str
    palette: Palette


def persona(key: str) -> Persona:
    dice = Dice(f"capysona:{key}")
    name = f"{dice.pick(TITLES)} {dice.pick(FIRSTS)} {dice.pick(LASTS)}"
    made = Persona(
        name,
        rgb(dice.pick(FURS)),
        dice.below(len(HATS)),
        dice.below(len(MOODS)),
        dice.below(len(EXTRAS)),
        dice.pick(SNACKS),
        dice.pick(SKILLS),
        pick_palette(dice),
    )
    assert len(made.name.split()) == NAME_PARTS, "a capy has a full name"
    assert 0 <= made.hat < len(HATS), "the hat is known"
    return made


def draw_back(canvas: Canvas, palette: Palette) -> None:
    first, second = palette.colours[0], palette.colours[1]
    assert first != palette.paper, "the sun shows on the paper"
    for n in range(RAYS):
        angle, wide = TURN * n / RAYS, TURN / RAYS / 4
        tips = [
            (MID + 620 * math.cos(angle + side), 430 + 620 * math.sin(angle + side))
            for side in (-wide, wide)
        ]
        canvas.polygon([(MID, 430), *tips], mix(palette.paper, second, 0.35))
    canvas.disc(MID, 430, 320, mix(palette.paper, first, 0.55))


def draw_head(canvas: Canvas, fur: Colour) -> None:
    dark, light = mix(fur, INK, 0.3), mix(fur, WHITE, 0.3)
    assert dark != light, "the face has shading"
    canvas.ellipse(MID, 800, 300, 230, mix(fur, INK, 0.12))
    for side in (-1, 1):
        canvas.disc(MID + side * 170, 268, 46, dark)
        canvas.disc(MID + side * 170, 272, 24, mix(dark, ROSE, 0.45))
    canvas.ellipse(MID, 440, 236, 204, fur)
    canvas.ellipse(MID, 520, 138, 104, light)
    canvas.ellipse(MID, 468, 50, 32, dark)
    for side in (-1, 1):
        canvas.disc(MID + side * 20, 470, 7, INK)
        canvas.line((MID, 500), (MID + side * 34, 552), 6, dark)
        for n in range(3):
            start = (MID + side * 96, 520 + n * 16)
            canvas.line(start, (MID + side * 190, 506 + n * 28), 2.5, dark)
    canvas.line((MID, 500), (MID, 520), 6, dark)


def draw_eyes(canvas: Canvas, mood: int, fur: Colour) -> None:
    assert 0 <= mood < len(MOODS), "the mood is known"
    for side in (-1, 1):
        x = MID + side * EYE_X
        canvas.disc(x, EYE_Y, 21 if MOODS[mood] == "wide awake" else 17, INK)
        canvas.disc(x - 6, EYE_Y - 7, 6, WHITE)
        if MOODS[mood] == "sleepy":
            canvas.rect(x - 26, EYE_Y - 26, x + 26, EYE_Y - 2, fur)
            canvas.line((x - 20, EYE_Y - 2), (x + 20, EYE_Y - 2), 5, INK)
        elif MOODS[mood] == "suspicious":
            lid = [(x - 28, EYE_Y - 28), (x + 28, EYE_Y - 28)]
            canvas.polygon(
                [
                    *lid,
                    (x + 28, EYE_Y - 4 - side * 10),
                    (x - 28, EYE_Y - 4 + side * 10),
                ],
                fur,
            )
            canvas.line(
                (x - 24, EYE_Y - 4 + side * 9), (x + 24, EYE_Y - 4 - side * 9), 6, INK
            )
        elif MOODS[mood] == "pleased":
            canvas.disc(x, EYE_Y + 13, 20, fur)


def draw_extra(canvas: Canvas, extra: int, palette: Palette) -> None:
    colour = palette.colours[2]
    assert 0 <= extra < len(EXTRAS), "the extra is known"
    match EXTRAS[extra]:
        case "a scarf":
            canvas.ellipse(MID, 650, 210, 44, colour)
            canvas.polygon([(470, 650), (540, 650), (560, 780), (500, 780)], colour)
            canvas.rect(500, 740, 560, 752, mix(colour, WHITE, 0.5))
        case "round glasses":
            for side in (-1, 1):
                canvas.ring(MID + side * EYE_X, EYE_Y, 44, 7, INK)
            canvas.line((MID - EYE_X + 44, EYE_Y), (MID + EYE_X - 44, EYE_Y), 7, INK)
        case "a flower":
            for n in range(6):
                angle = TURN * n / 6
                canvas.disc(
                    590 + 26 * math.cos(angle), 300 + 26 * math.sin(angle), 18, colour
                )
            canvas.disc(590, 300, 14, GOLD)
        case "rosy cheeks":
            for side in (-1, 1):
                canvas.ellipse(MID + side * 168, 470, 34, 22, ROSE)
        case _:
            return


def draw_tall_hat(canvas: Canvas, hat: int, colour: Colour) -> None:
    assert 0 <= hat < len(HATS), "the hat is known"
    if HATS[hat] == "a crown":
        tips = [(280 + n * 60, 110 if n % 2 == 0 else 180) for n in range(5)]
        canvas.polygon([(280, 250), *tips, (520, 250)], GOLD)
        for n in range(3):
            canvas.disc(280 + n * 120, 104, 13, colour)
        return
    canvas.ellipse(MID, 196, 78, 58, GOLD)
    canvas.disc(MID + 62, 142, 42, GOLD)
    canvas.polygon([(MID + 96, 136), (MID + 150, 150), (MID + 96, 162)], ORANGE)
    canvas.disc(MID + 72, 132, 6, INK)


def draw_hat(canvas: Canvas, hat: int, palette: Palette) -> None:
    colour = palette.colours[3]
    assert 0 <= hat < len(HATS), "the hat is known"
    match HATS[hat]:
        case "an orange":
            canvas.disc(MID, 196, 62, ORANGE)
            canvas.ellipse(MID - 20, 172, 20, 12, mix(ORANGE, WHITE, 0.4))
            canvas.ellipse(MID + 24, 132, 26, 12, LEAF)
        case "a melon slice":
            canvas.window(0, 0, SIZE, 246)
            canvas.disc(MID, 246, 120, LEAF)
            canvas.disc(MID, 246, 104, rgb(0xF25C5C))
            for n in range(5):
                canvas.ellipse(MID - 64 + n * 32, 206 - (n % 2) * 26, 5, 8, INK)
            canvas.open()
        case "a bucket":
            canvas.polygon([(300, 250), (500, 250), (470, 100), (330, 100)], colour)
            canvas.rect(322, 100, 478, 122, mix(colour, INK, 0.3))
        case "a towel":
            canvas.ellipse(MID, 222, 150, 46, WHITE)
            canvas.rect(260, 150, 540, 222, WHITE)
            canvas.ellipse(MID, 150, 140, 30, WHITE)
            for n in range(3):
                canvas.rect(270, 170 + n * 18, 530, 177 + n * 18, colour)
        case "a leaf":
            canvas.ellipse(MID, 200, 110, 40, LEAF)
            canvas.line((MID - 96, 200), (MID + 96, 200), 4, mix(LEAF, INK, 0.3))
            canvas.line((MID + 96, 200), (MID + 140, 176), 7, mix(LEAF, INK, 0.3))
        case _:
            draw_tall_hat(canvas, hat, colour)


def paint_persona(key: str) -> tuple[bytes, str]:
    who = persona(key)
    canvas = Canvas(SIZE, SIZE, who.palette.paper)
    draw_back(canvas, who.palette)
    draw_head(canvas, who.fur)
    draw_eyes(canvas, who.mood, who.fur)
    draw_extra(canvas, who.extra, who.palette)
    draw_hat(canvas, who.hat, who.palette)
    result = canvas.png()
    assert result, "the portrait is painted"
    return result, who.palette.name
