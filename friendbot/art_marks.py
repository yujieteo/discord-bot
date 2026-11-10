import math

from friendbot.art_palettes import Palette, pick_palette
from friendbot.canvas import Canvas, Dice, Point, mix, rgb

SIZE = 800
TURN = 2 * math.pi
SEAL_GRID = 7
SEAL_HALF = 4
SEAL_SCALLOPS = (22, 34)
SEAL_MIN_CELLS = 8
MAZE_SIDE = 14
MAZE_EDGE = 50.0
FUR = rgb(0x9C6B45)
FUR_DARK = rgb(0x6F4A2F)
ORANGE = rgb(0xF28C28)
LEAF = rgb(0x4F8A4B)
STEPS = ((0, -1), (1, 0), (0, 1), (-1, 0))
Cell = tuple[int, int]


def seal_cells(dice: Dice) -> list[Cell]:
    found: list[Cell] = []
    middle = SEAL_GRID // 2
    for row in range(SEAL_GRID):
        for col in range(SEAL_HALF):
            near = math.hypot(col - middle, row - middle) <= middle + 0.3
            if near and dice.chance(0.55):
                found += [(col, row), (SEAL_GRID - 1 - col, row)]
    if len(found) < SEAL_MIN_CELLS:
        found += [(middle, row) for row in range(1, SEAL_GRID - 1)]
    assert len(found) >= SEAL_GRID - 2, "the seal has a sign"
    return sorted(set(found))


def paint_seal(seed: str) -> tuple[bytes, str]:
    dice = Dice(f"seal:{seed}")
    palette = pick_palette(dice)
    wax, trim = dice.shuffled(palette.colours)[:2]
    canvas = Canvas(SIZE, SIZE, palette.paper)
    centre = SIZE / 2
    scallops = dice.whole(*SEAL_SCALLOPS)
    reach = SIZE * 0.4
    for n in range(scallops):
        angle = TURN * n / scallops
        x, y = centre + reach * math.cos(angle), centre + reach * math.sin(angle)
        canvas.disc(x, y, reach * math.sin(math.pi / scallops) * 1.25, wax)
    canvas.disc(centre, centre, reach, wax)
    canvas.ring(centre, centre, reach * 0.9, 5, mix(wax, palette.ink, 0.35))
    marks = dice.pick((8, 10, 12, 16))
    for n in range(marks):
        angle = TURN * (n + 0.5) / marks
        x = centre + reach * 0.79 * math.cos(angle)
        y = centre + reach * 0.79 * math.sin(angle)
        canvas.disc(x, y, 7 if n % 2 else 4.5, trim)
    canvas.disc(centre, centre, reach * 0.68, mix(wax, palette.ink, 0.22))
    cell = reach * 1.08 / SEAL_GRID
    left = centre - cell * SEAL_GRID / 2
    cells = seal_cells(dice)
    for col, row in cells:
        x, y = left + col * cell, left + row * cell
        canvas.rect(x - 0.5, y - 0.5, x + cell + 0.5, y + cell + 0.5, palette.paper)
    result = canvas.png()
    assert cells, "the seal has a sign"
    return result, palette.name


def carve(dice: Dice) -> dict[Cell, set[Cell]]:
    doors: dict[Cell, set[Cell]] = {(0, 0): set()}
    trail: list[Cell] = [(0, 0)]
    while trail:
        x, y = trail[-1]
        nexts = [
            (x + dx, y + dy)
            for dx, dy in STEPS
            if 0 <= x + dx < MAZE_SIDE
            and 0 <= y + dy < MAZE_SIDE
            and (x + dx, y + dy) not in doors
        ]
        if not nexts:
            _ = trail.pop()
            continue
        step = dice.pick(nexts)
        doors[x, y].add(step)
        doors[step] = {(x, y)}
        trail.append(step)
    assert len(doors) == MAZE_SIDE * MAZE_SIDE, "every cell is reached"
    return doors


def way_out(doors: dict[Cell, set[Cell]]) -> list[Cell]:
    goal: Cell = (MAZE_SIDE - 1, MAZE_SIDE - 1)
    back: dict[Cell, Cell] = {(0, 0): (0, 0)}
    queue: list[Cell] = [(0, 0)]
    for cell in queue:
        for step in sorted(doors[cell]):
            if step not in back:
                back[step] = cell
                queue.append(step)
    path: list[Cell] = [goal]
    while path[-1] != (0, 0):
        path.append(back[path[-1]])
    assert path[0] == goal, "the way ends at the orange"
    assert path[-1] == (0, 0), "the way starts at capy"
    return path[::-1]


def spot(cell: Cell) -> Point:
    side = (SIZE - 2 * MAZE_EDGE) / MAZE_SIDE
    point = (MAZE_EDGE + (cell[0] + 0.5) * side, MAZE_EDGE + (cell[1] + 0.5) * side)
    assert MAZE_EDGE < point[0] < SIZE - MAZE_EDGE, "the cell is in the maze"
    return point


def draw_walls(canvas: Canvas, doors: dict[Cell, set[Cell]], palette: Palette) -> None:
    side = (SIZE - 2 * MAZE_EDGE) / MAZE_SIDE
    width = side * 0.16
    far = SIZE - MAZE_EDGE
    corners = [(MAZE_EDGE, MAZE_EDGE), (far, MAZE_EDGE), (far, far), (MAZE_EDGE, far)]
    assert width > 0, "walls have a width"
    canvas.path([*corners, corners[0]], width, palette.ink)
    for (x, y), open_to in doors.items():
        left, top = MAZE_EDGE + x * side, MAZE_EDGE + y * side
        if x + 1 < MAZE_SIDE and (x + 1, y) not in open_to:
            canvas.line(
                (left + side, top), (left + side, top + side), width, palette.ink
            )
        if y + 1 < MAZE_SIDE and (x, y + 1) not in open_to:
            canvas.line(
                (left, top + side), (left + side, top + side), width, palette.ink
            )


def paint_maze(seed: str, *, solved: bool) -> tuple[bytes, str]:
    dice = Dice(f"maze:{seed}")
    palette = pick_palette(dice)
    doors = carve(dice)
    path = way_out(doors)
    canvas = Canvas(SIZE, SIZE, palette.paper)
    side = (SIZE - 2 * MAZE_EDGE) / MAZE_SIDE
    if solved:
        trail = mix(palette.paper, ORANGE, 0.75)
        canvas.path([spot(cell) for cell in path], side * 0.26, trail)
    draw_walls(canvas, doors, palette)
    x, y = spot(path[0])
    canvas.disc(x, y + side * 0.06, side * 0.3, FUR)
    canvas.disc(x - side * 0.2, y - side * 0.2, side * 0.09, FUR_DARK)
    canvas.disc(x + side * 0.2, y - side * 0.2, side * 0.09, FUR_DARK)
    canvas.disc(x - side * 0.1, y, side * 0.04, rgb(0x2B2D42))
    canvas.disc(x + side * 0.1, y, side * 0.04, rgb(0x2B2D42))
    canvas.ellipse(x, y + side * 0.12, side * 0.09, side * 0.06, FUR_DARK)
    x, y = spot(path[-1])
    canvas.disc(x, y + side * 0.04, side * 0.27, ORANGE)
    canvas.ellipse(x + side * 0.08, y - side * 0.26, side * 0.12, side * 0.06, LEAF)
    result = canvas.png()
    assert len(path) >= 2 * MAZE_SIDE - 1, "the way crosses the maze"
    return result, str(len(path) - 1)
