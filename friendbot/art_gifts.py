import colorsys
import math

from friendbot.art_palettes import Palette, pick_palette
from friendbot.canvas import Canvas, Colour, Dice, Point, mix, rgb

SIZE = 800
TURN = 2 * math.pi
STEMS = (5, 9)
HEAD_KINDS = 4
SWATCHES = 5
SWATCH_WIDE = 1000
SWATCH_HIGH = 420
HUE_STEPS = ((0, 30, -30, 60, -60), (0, 180, 30, 210, 150), (0, 120, 240, 60, 180))
STEM = rgb(0x4F7A4A)
GOLD = rgb(0xF2C14E)
WHITE = rgb(0xFFFDF2)
BYTE = 255


def draw_head(canvas: Canvas, dice: Dice, at: Point, colour: Colour) -> None:
    x, y = at
    size = dice.between(40, 62)
    kind = dice.below(HEAD_KINDS)
    assert size > 0, "the flower has a size"
    match kind:
        case 0:
            petals = dice.whole(6, 10)
            reach = size * 0.75
            for n in range(petals):
                angle = TURN * n / petals
                px, py = x + reach * math.cos(angle), y + reach * math.sin(angle)
                canvas.disc(px, py, size * 0.42, colour)
            canvas.disc(x, y, size * 0.42, GOLD)
        case 1:
            canvas.ellipse(x, y, size * 0.62, size * 0.85, colour)
            left, right = (x - size * 0.3, y - size), (x + size * 0.3, y - size)
            notch = [left, (x, y - size * 0.35), right]
            canvas.polygon(notch, mix(colour, WHITE, 0.35))
        case 2:
            for n, part in enumerate((1.0, 0.72, 0.44, 0.2)):
                canvas.disc(x, y, size * part, mix(colour, WHITE, 0.22 * n))
        case _:
            for _ in range(7):
                dx, dy = dice.between(-0.6, 0.6), dice.between(-0.6, 0.6)
                canvas.disc(x + dx * size, y + dy * size, size * 0.3, colour)


def draw_wrap(canvas: Canvas, x: float, palette: Palette) -> None:
    wrap, bow = palette.colours[1], palette.colours[2]
    left, low = (x - 150, 520.0), (x - 44, 770.0)
    assert wrap != palette.paper, "the wrap shows on the paper"
    canvas.polygon([left, (x + 150, 520), (x + 44, 770), low], wrap)
    canvas.polygon([left, (x, 600), low], mix(wrap, palette.ink, 0.18))
    canvas.ellipse(x, 640, 74, 18, bow)
    canvas.disc(x, 640, 22, mix(bow, palette.ink, 0.25))


def paint_flowers(seed: str) -> tuple[bytes, str]:
    dice = Dice(f"flowers:{seed}")
    palette = pick_palette(dice)
    canvas = Canvas(SIZE, SIZE, palette.paper)
    canvas.disc(SIZE / 2, 330, 300, mix(palette.paper, palette.colours[0], 0.18))
    knot = (SIZE / 2, 600.0)
    count = dice.whole(*STEMS)
    heads: list[Point] = []
    for n in range(count):
        spread = (n + 0.5) / count - 0.5
        head = (
            SIZE / 2 + spread * 560 + dice.between(-24, 24),
            dice.between(150, 330) + abs(spread) * 170,
        )
        bend = ((head[0] + knot[0]) / 2 + spread * 70, (head[1] + knot[1]) / 2)
        canvas.path([knot, bend, head], 8, STEM)
        canvas.ellipse(bend[0] + 26, bend[1] - 10, 34, 14, mix(STEM, WHITE, 0.2))
        heads.append(head)
    draw_wrap(canvas, knot[0], palette)
    for head in dice.shuffled(heads):
        draw_head(canvas, dice, head, dice.pick(palette.colours))
    result = canvas.png()
    assert len(heads) == count, "one flower per stem"
    return result, str(count)


def swatches(words: str) -> list[Colour]:
    dice = Dice(f"palette:{words}")
    base = dice.unit()
    steps = dice.pick(HUE_STEPS)
    found: list[Colour] = []
    for step in steps:
        hue = (base + step / 360) % 1
        red, green, blue = colorsys.hls_to_rgb(
            hue, dice.between(0.32, 0.78), dice.between(0.38, 0.82)
        )
        found.append((round(red * BYTE), round(green * BYTE), round(blue * BYTE)))
    assert len(found) == SWATCHES, "the palette has its colours"
    return found


def paint_swatches(words: str) -> tuple[bytes, str]:
    colours = swatches(words)
    canvas = Canvas(SWATCH_WIDE, SWATCH_HIGH, WHITE)
    wide = SWATCH_WIDE / SWATCHES
    for n, colour in enumerate(colours):
        canvas.rect(n * wide, 0, (n + 1) * wide, SWATCH_HIGH, colour)
        canvas.disc((n + 0.5) * wide, SWATCH_HIGH * 0.78, 26, mix(colour, WHITE, 0.3))
        canvas.disc((n + 0.5) * wide, SWATCH_HIGH * 0.78, 13, mix(colour, rgb(0), 0.3))
    codes = " ".join(f"{r:02X}{g:02X}{b:02X}" for r, g, b in colours)
    result = canvas.png()
    assert len(codes.split()) == SWATCHES, "one code per colour"
    return result, codes
