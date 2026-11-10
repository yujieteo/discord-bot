import math
from dataclasses import dataclass

from friendbot.art_palettes import Palette, pick_palette
from friendbot.canvas import Canvas, Colour, Dice, Point, rgb

WIDE = 900
HIGH = 600
TURN = 2 * math.pi
LAYOUTS = 6
EMBLEMS = 6
STAR_POINTS = 5
SUN_RAYS = 12
FORMS = (
    "Republic",
    "Kingdom",
    "Free Pond",
    "Grand Duchy",
    "Hot Spring",
    "United Puddles",
    "Quiet Island",
    "Very Small Empire",
)
MOTTOS = (
    "Sit first. Decide later.",
    "One orange, shared badly.",
    "We float.",
    "No goose shall pass, unless it asks.",
    "Warm water for all.",
    "Slow and correct.",
    "In snacks we trust.",
    "The towel is sacred.",
    "Nap, then answer.",
    "Ducks welcome. Terms apply.",
)
ANIMALS = (
    "the calm duck",
    "the capybara, of course",
    "a goose under review",
    "the frog who knows",
    "a very round pigeon",
    "the turtle of the east puddle",
    "one polite crab",
)
DISHES = (
    "soup, any soup",
    "cold watermelon",
    "the second orange",
    "bread with opinions",
    "lettuce in three parts",
    "pumpkin, served whole",
    "noodles for the patient",
)
ORANGE = rgb(0xF28C28)
LEAF = rgb(0x4F8A4B)


@dataclass(frozen=True)
class Flag:
    nation: str
    motto: str
    animal: str
    dish: str
    palette: Palette


def flag_dice(words: str) -> Dice:
    dice = Dice(f"flag:{words}")
    assert words, "the nation has a name"
    return dice


def flag_facts(words: str) -> Flag:
    dice = flag_dice(words)
    form = dice.pick(FORMS)
    made = Flag(
        f"the {form} of {words.title()}",
        dice.pick(MOTTOS),
        dice.pick(ANIMALS),
        dice.pick(DISHES),
        pick_palette(dice),
    )
    assert made.nation.startswith("the "), "the nation has an article"
    return made


def star(centre: Point, radius: float) -> list[Point]:
    points = [
        (
            centre[0]
            + (radius if n % 2 == 0 else radius * 0.4) * math.sin(TURN * n / 10),
            centre[1]
            - (radius if n % 2 == 0 else radius * 0.4) * math.cos(TURN * n / 10),
        )
        for n in range(STAR_POINTS * 2)
    ]
    assert len(points) == STAR_POINTS * 2, "a star has inner and outer points"
    return points


def draw_emblem(
    canvas: Canvas, kind: int, at: Point, inks: tuple[Colour, Colour]
) -> None:
    front, back = inks
    x, y = at
    size = HIGH * 0.17
    assert 0 <= kind < EMBLEMS, "the emblem is known"
    match kind:
        case 0:
            canvas.disc(x, y, size, front)
        case 1:
            canvas.ring(x, y, size, size * 0.3, front)
        case 2:
            canvas.polygon(star(at, size * 1.2), front)
        case 3:
            for n in range(SUN_RAYS):
                angle = TURN * n / SUN_RAYS
                tip = (
                    x + size * 1.5 * math.cos(angle),
                    y + size * 1.5 * math.sin(angle),
                )
                canvas.line(at, tip, size * 0.16, front)
            canvas.disc(x, y, size * 0.85, front)
            canvas.disc(x, y, size * 0.5, back)
        case 4:
            canvas.disc(x, y, size, ORANGE)
            canvas.ellipse(
                x + size * 0.35, y - size * 1.0, size * 0.4, size * 0.18, LEAF
            )
        case _:
            return


def draw_field(canvas: Canvas, dice: Dice, layout: int, inks: list[Colour]) -> Point:
    centre = (WIDE / 2, HIGH / 2)
    assert 0 <= layout < LAYOUTS, "the layout is known"
    match layout:
        case 0:
            count = dice.whole(2, 4)
            for n in range(count):
                canvas.rect(
                    0, HIGH * n / count, WIDE, HIGH * (n + 1) / count, inks[n % 3]
                )
        case 1:
            count = dice.whole(2, 3)
            for n in range(count):
                canvas.rect(WIDE * n / count, 0, WIDE * (n + 1) / count, HIGH, inks[n])
        case 2:
            canvas.rect(0, 0, WIDE, HIGH, inks[0])
            canvas.rect(WIDE * 0.28, 0, WIDE * 0.28 + HIGH * 0.2, HIGH, inks[1])
            canvas.rect(0, HIGH * 0.4, WIDE, HIGH * 0.6, inks[1])
            centre = (WIDE * 0.72, HIGH * 0.2)
        case 3:
            canvas.rect(0, 0, WIDE, HIGH / 2, inks[0])
            canvas.rect(0, HIGH / 2, WIDE, HIGH, inks[1])
            canvas.polygon([(0, 0), (WIDE * 0.42, HIGH / 2), (0, HIGH)], inks[2])
            centre = (WIDE * 0.13, HIGH / 2)
        case 4:
            for n in range(6):
                canvas.rect(0, HIGH * n / 6, WIDE, HIGH * (n + 1) / 6, inks[n % 2])
            canvas.rect(0, 0, WIDE * 0.42, HIGH / 2, inks[2])
            centre = (WIDE * 0.21, HIGH / 4)
        case _:
            canvas.rect(0, 0, WIDE, HIGH, inks[1])
            canvas.rect(
                HIGH * 0.09, HIGH * 0.09, WIDE - HIGH * 0.09, HIGH * 0.91, inks[0]
            )
    return centre


def paint_flag(words: str) -> tuple[bytes, str]:
    facts = flag_facts(words)
    dice = flag_dice(words)
    for _ in range(5):
        _ = dice.bits()
    palette = facts.palette
    inks = dice.shuffled([*palette.colours, palette.ink, palette.paper])
    canvas = Canvas(WIDE, HIGH, inks[0])
    layout = dice.below(LAYOUTS)
    centre = draw_field(canvas, dice, layout, inks)
    draw_emblem(canvas, dice.below(EMBLEMS), centre, (inks[3], inks[4]))
    result = canvas.png()
    assert result, "the flag is painted"
    return result, palette.name
