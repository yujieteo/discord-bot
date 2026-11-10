import math

from friendbot.art_palettes import Palette
from friendbot.canvas import Canvas, Colour, Dice, mix

TILE_KINDS = 6
BLOCK_KINDS = 4
QUILT_SIDES = (4, 8)
RIPPLE_DROPS = (3, 5)
RIPPLE_RINGS = (7, 16)
STACK_DEPTH = 5
STACK_MIN = 9.0
WEAVE_CELLS = 64
WEAVE_RULES = (30, 54, 60, 73, 90, 105, 110, 126, 150)
WEAVE_SEEDED = (30, 54, 73, 90, 105, 126, 150)
BLOOM_LAYERS = (4, 7)
BLOOM_FOLDS = (5, 6, 7, 8, 9, 10, 12)
TURN = 2 * math.pi
Box = tuple[float, float, float, float]


def tile(canvas: Canvas, dice: Dice, box: Box, inks: tuple[Colour, Colour]) -> None:
    left, top, right, bottom = box
    side = right - left
    front, extra = inks
    kind = dice.below(TILE_KINDS)
    cx, cy = dice.pick((left, right)), dice.pick((top, bottom))
    assert side > 0, "tile has a size"
    match kind:
        case 0:
            canvas.disc(cx, cy, side, front)
            canvas.disc(cx, cy, side * 0.55, extra)
        case 1:
            canvas.ring(cx, cy, side / 2, side / 5, front)
            canvas.ring(left + right - cx, top + bottom - cy, side / 2, side / 5, front)
        case 2:
            canvas.disc(left + side / 2, top + side / 2, side * 0.36, front)
            canvas.disc(left + side / 2, top + side / 2, side * 0.16, extra)
        case 3:
            canvas.polygon([(cx, top), (cx, bottom), (left + right - cx, cy)], front)
        case 4:
            canvas.disc(cx, top + side / 2, side / 2, front)
        case _:
            for n in range(0, 5, 2):
                low = top + n * side / 5
                canvas.rect(left, low, right, low + side / 5, front)


def quilt(canvas: Canvas, dice: Dice, palette: Palette) -> None:
    count = dice.whole(*QUILT_SIDES)
    side = canvas.width / count
    assert count >= QUILT_SIDES[0], "quilt has tiles"
    for row in range(count):
        for col in range(count):
            box = (col * side, row * side, (col + 1) * side, (row + 1) * side)
            back, front, extra = dice.shuffled([palette.paper, *palette.colours])[:3]
            canvas.window(*box)
            canvas.rect(*box, back)
            tile(canvas, dice, box, (front, extra))
    canvas.open()


def ripples(canvas: Canvas, dice: Dice, palette: Palette) -> None:
    unit = canvas.width / 100
    drops = dice.whole(*RIPPLE_DROPS)
    colours = dice.shuffled(palette.colours)
    places = [(dice.between(10, 90), dice.between(10, 90)) for _ in range(drops)]
    gaps = [dice.between(3.2, 6.0) for _ in range(drops)]
    rings = dice.whole(*RIPPLE_RINGS)
    assert drops <= len(colours) + 1, "each drop has a colour"
    for ring in range(rings, 0, -1):
        for n, (x, y) in enumerate(places):
            radius = ring * gaps[n] * unit
            width = (0.5 + 1.1 * ring / rings) * unit
            canvas.ring(x * unit, y * unit, radius, width, colours[n % len(colours)])
    for x, y in places:
        canvas.disc(x * unit, y * unit, 1.6 * unit, palette.ink)


def block(canvas: Canvas, dice: Dice, box: Box, palette: Palette) -> None:
    left, top, right, bottom = box
    gap = canvas.width / 160
    colour = dice.pick(palette.colours)
    canvas.rect(left + gap, top + gap, right - gap, bottom - gap, colour)
    small = min(right - left, bottom - top)
    other = dice.pick([c for c in (*palette.colours, palette.paper) if c != colour])
    choice = dice.below(BLOCK_KINDS)
    mid = ((left + right) / 2, (top + bottom) / 2)
    assert small > 0, "block has a size"
    match choice:
        case 0:
            canvas.disc(*mid, small * 0.3, other)
        case 1:
            inset = small / 4
            canvas.rect(left + inset, top + inset, right - inset, mid[1], other)
        case 2:
            canvas.ring(*mid, small * 0.28, small * 0.08, palette.ink)
        case _:
            return


def stacks(canvas: Canvas, dice: Dice, palette: Palette) -> None:
    edge = canvas.width / 25
    unit = canvas.width / 100
    boxes: list[tuple[Box, int]] = [
        ((edge, edge, canvas.width - edge, canvas.height - edge), 0)
    ]
    done = 0
    while boxes:
        (left, top, right, bottom), depth = boxes.pop()
        wide, tall = right - left, bottom - top
        small = max(wide, tall) < 2 * STACK_MIN * unit
        if depth >= STACK_DEPTH or small or (depth > 1 and dice.chance(0.22)):
            block(canvas, dice, (left, top, right, bottom), palette)
            done += 1
            continue
        part = dice.between(0.35, 0.65)
        if wide >= tall:
            cut = left + wide * part
            boxes += [((left, top, cut, bottom), depth + 1)]
            boxes += [((cut, top, right, bottom), depth + 1)]
        else:
            cut = top + tall * part
            boxes += [((left, top, right, cut), depth + 1)]
            boxes += [((left, cut, right, bottom), depth + 1)]
    assert done >= 1, "at least one block is drawn"


def weave(canvas: Canvas, dice: Dice, palette: Palette) -> None:
    rule = dice.pick(WEAVE_RULES)
    cell = canvas.width / WEAVE_CELLS
    colours = dice.shuffled(palette.colours)
    row = [dice.chance(0.5) for _ in range(WEAVE_CELLS)]
    if rule in WEAVE_SEEDED and dice.chance(0.6):
        row = [n == WEAVE_CELLS // 2 for n in range(WEAVE_CELLS)]
    dots = dice.chance(0.5)
    assert len(row) == WEAVE_CELLS, "the first row is full"
    for line in range(WEAVE_CELLS):
        nexts: list[bool] = []
        for n in range(WEAVE_CELLS):
            near = (row[n - 1], row[n], row[(n + 1) % WEAVE_CELLS])
            code = near[0] * 4 + near[1] * 2 + near[2]
            nexts.append(bool(rule >> code & 1))
            if not row[n]:
                continue
            x, y = (n + 0.5) * cell, (line + 0.5) * cell
            colour = colours[code % len(colours)]
            if dots:
                canvas.disc(x, y, cell * 0.44, colour)
            else:
                canvas.rect(
                    x - cell / 2, y - cell / 2, x + cell / 2, y + cell / 2, colour
                )
        row = nexts


def bloom(canvas: Canvas, dice: Dice, palette: Palette) -> None:
    centre = canvas.width / 2
    fold = dice.pick(BLOOM_FOLDS)
    layers = dice.whole(*BLOOM_LAYERS)
    colours = dice.shuffled(palette.colours)
    reach = canvas.width * 0.44
    assert layers >= BLOOM_LAYERS[0], "bloom has layers"
    canvas.disc(centre, centre, reach * 1.04, mix(palette.paper, palette.ink, 0.12))
    for layer in range(layers, 0, -1):
        radius = reach * layer / (layers + 0.6)
        petals = fold * dice.pick((1, 1, 2))
        size = radius * math.sin(math.pi / petals) * dice.between(0.9, 1.5)
        turn = dice.pick((0.0, 0.5)) * TURN / petals
        colour = colours[layer % len(colours)]
        for n in range(petals):
            angle = turn + n * TURN / petals
            x = centre + radius * math.cos(angle)
            y = centre + radius * math.sin(angle)
            canvas.disc(x, y, size, colour)
            canvas.disc(x, y, size * 0.4, mix(colour, palette.paper, 0.55))
        canvas.ring(centre, centre, radius, canvas.width / 260, palette.ink)
    canvas.disc(centre, centre, reach / (layers + 2), palette.ink)
    canvas.disc(centre, centre, reach / (layers + 2) * 0.5, colours[0])
