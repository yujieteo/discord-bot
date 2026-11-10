import math

from friendbot.art_palettes import Palette
from friendbot.canvas import Canvas, Colour, Dice, Point, mix

TURN = 2 * math.pi
HILL_LAYERS = (4, 6)
HILL_STEPS = 80
WAVES = 3
SWELL_LIMIT = 1.0001
FLOW_LINES = 240
FLOW_STEPS = 34
ORBITS = (4, 7)
SPECKS = 90
SPROUT_DEPTH = 6
SPROUT_MIN_DEPTH = 2
Wave = tuple[float, float, float]


def waves(dice: Dice, slow: float, fast: float) -> list[Wave]:
    found = [
        (dice.between(slow, fast), dice.between(0, TURN), dice.between(0.4, 1.0))
        for _ in range(WAVES)
    ]
    assert len(found) == WAVES, "one wave per term"
    return found


def swell(parts: list[Wave], at: float) -> float:
    total = sum(size * math.sin(speed * at + shift) for speed, shift, size in parts)
    result = total / sum(size for _, _, size in parts)
    assert abs(result) <= SWELL_LIMIT, "swell is a unit wave"
    return result


def hills(canvas: Canvas, dice: Dice, palette: Palette) -> None:
    wide, high = canvas.width, canvas.height
    far, near = dice.shuffled(palette.colours)[:2]
    sky = mix(palette.paper, far, 0.35)
    canvas.fade(0, high * 0.7, sky, palette.paper)
    sun = (dice.between(0.2, 0.8) * wide, dice.between(0.16, 0.36) * high)
    canvas.disc(*sun, wide * 0.13, mix(palette.paper, near, 0.25))
    canvas.disc(*sun, wide * 0.09, near)
    layers = dice.whole(*HILL_LAYERS)
    assert layers >= HILL_LAYERS[0], "the land has layers"
    for layer in range(layers):
        depth = layer / (layers - 1)
        base = high * (0.42 + 0.44 * depth)
        tall = high * (0.11 - 0.05 * depth)
        parts = waves(dice, 2.0, 9.0)
        ridge = [
            (wide * n / HILL_STEPS, base + tall * swell(parts, n / HILL_STEPS))
            for n in range(HILL_STEPS + 1)
        ]
        colour = mix(mix(palette.paper, far, 0.45), palette.ink, depth * 0.85)
        canvas.polygon([*ridge, (wide, high), (0, high)], colour)


def flow(canvas: Canvas, dice: Dice, palette: Palette) -> None:
    wide = canvas.width
    unit = wide / 100
    across, down = waves(dice, 2.0, 7.0), waves(dice, 2.0, 7.0)
    twist = dice.between(0.6, 1.4)
    drawn = 0
    for _ in range(FLOW_LINES):
        x, y = dice.between(-5, 105) * unit, dice.between(-5, 105) * unit
        colour = dice.pick((*palette.colours, palette.ink))
        width = dice.between(0.35, 1.5) * unit
        points: list[Point] = [(x, y)]
        for _ in range(dice.whole(8, FLOW_STEPS)):
            bend = swell(across, x / wide) + swell(down, y / wide)
            angle = bend * math.pi * twist
            x, y = x + math.cos(angle) * 2.2 * unit, y + math.sin(angle) * 2.2 * unit
            points.append((x, y))
        canvas.path(points, width, colour)
        drawn += 1
    assert drawn == FLOW_LINES, "every line is drawn"


def specks(canvas: Canvas, dice: Dice, colour: Colour) -> None:
    unit = canvas.width / 100
    assert unit > 0, "the picture has a size"
    for _ in range(SPECKS):
        x, y = dice.between(0, 100) * unit, dice.between(0, 100) * unit
        canvas.disc(x, y, dice.between(0.12, 0.42) * unit, colour)


def orbit(canvas: Canvas, dice: Dice, palette: Palette) -> None:
    centre = canvas.width / 2
    unit = canvas.width / 100
    colours = dice.shuffled(palette.colours)
    specks(canvas, dice, mix(palette.paper, palette.ink, 0.4))
    count = dice.whole(*ORBITS)
    canvas.disc(centre, centre, 7.5 * unit, mix(palette.paper, colours[0], 0.35))
    canvas.disc(centre, centre, 5 * unit, colours[0])
    assert count >= ORBITS[0], "the star has planets"
    for n in range(1, count + 1):
        radius = (9 + n * 36 / count) * unit
        canvas.ring(
            centre, centre, radius, 0.28 * unit, mix(palette.paper, palette.ink, 0.45)
        )
        angle = dice.between(0, TURN)
        x, y = centre + radius * math.cos(angle), centre + radius * math.sin(angle)
        size = dice.between(1.2, 3.6) * unit
        colour = colours[n % len(colours)]
        if dice.chance(0.3):
            canvas.ring(x, y, size * 1.7, size * 0.3, mix(colour, palette.paper, 0.4))
        canvas.disc(x, y, size, colour)
        if dice.chance(0.4):
            turn = dice.between(0, TURN)
            moon = (x + size * 2.4 * math.cos(turn), y + size * 2.4 * math.sin(turn))
            canvas.disc(*moon, size * 0.32, palette.ink)


def sprout(canvas: Canvas, dice: Dice, palette: Palette) -> None:
    wide, high = canvas.width, canvas.height
    unit = wide / 100
    leaf, fruit, soil = dice.shuffled(palette.colours)[:3]
    canvas.disc(
        wide * dice.between(0.2, 0.8),
        high * 0.3,
        24 * unit,
        mix(palette.paper, fruit, 0.22),
    )
    canvas.rect(0, high * 0.9, wide, high, mix(palette.paper, soil, 0.6))
    lean = dice.between(-0.12, 0.12)
    limbs: list[tuple[Point, float, float, int]] = [
        ((wide / 2, high * 0.9), -math.pi / 2 + lean, 21 * unit, SPROUT_DEPTH)
    ]
    tips = 0
    while limbs:
        (x, y), angle, length, depth = limbs.pop()
        end = (x + length * math.cos(angle), y + length * math.sin(angle))
        canvas.line((x, y), end, (0.5 + depth * 0.5) * unit, palette.ink)
        if depth == 0 or (depth < SPROUT_MIN_DEPTH and dice.chance(0.3)):
            tips += 1
            colour = fruit if dice.chance(0.25) else leaf
            canvas.disc(*end, dice.between(1.1, 2.3) * unit, colour)
            continue
        for side in (-1, 1):
            spread = dice.between(0.22, 0.62) * side
            limbs.append(
                (end, angle + spread, length * dice.between(0.62, 0.8), depth - 1)
            )
    assert tips > 0, "the plant has leaves"
