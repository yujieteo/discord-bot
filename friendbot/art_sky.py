import math
from dataclasses import dataclass
from datetime import UTC, date, datetime

from friendbot.art_scenes import swell, waves
from friendbot.canvas import Canvas, Colour, Dice, Point, mix, rgb

WIDE = 1200
HIGH = 800
SYNODIC = 29.530588853
NEW_MOON = datetime(2000, 1, 6, 18, 14, tzinfo=UTC)
DAY_SECONDS = 86400
EVENING_HOUR = 21
HALF = 0.5
FULL = 100
TURN = 2 * math.pi
STARS = (90, 220)
FIGURE = (5, 8)
SHOOTING_ODDS = 1 / 6
HORIZON = 0.66
MOON_RADIUS = 58.0
ROCKS = 16
STEAM_WISPS = 4
STEAM_PUFFS = 11
NIGHTS = (
    (0x0B1026, 0x3B2F5E),
    (0x0A1A2F, 0x1F4E5F),
    (0x12122B, 0x5A3A5E),
    (0x0D1B2A, 0x415A77),
    (0x161032, 0x6B3F5B),
)
FUR = rgb(0x9C6B45)
FUR_DARK = rgb(0x6F4A2F)
ORANGE = rgb(0xF28C28)
LEAF = rgb(0x4F8A4B)
STONE = rgb(0x2B2D42)
MOONLIGHT = rgb(0xFBF3D5)
STARLIGHT = rgb(0xFFFDF2)
WATER = rgb(0x2A6F7F)
FIGURE_LINE = rgb(0x8FA3C8)


@dataclass(frozen=True)
class Sky:
    day: str
    phase: float
    stars: int
    figure: int
    shooting: bool

    @property
    def lit(self) -> int:
        part = round((1 - math.cos(TURN * self.phase)) / 2 * FULL)
        assert 0 <= part <= FULL, "lit part is a percentage"
        return part


def moon_phase(day: date) -> float:
    evening = datetime(day.year, day.month, day.day, EVENING_HOUR, tzinfo=UTC)
    days = (evening - NEW_MOON).total_seconds() / DAY_SECONDS
    phase = (days % SYNODIC) / SYNODIC
    assert 0 <= phase < 1, "phase is a part of the month"
    return phase


def sky_dice(day: str) -> Dice:
    dice = Dice(f"sky:{day}")
    assert day, "the sky has a day"
    return dice


def sky_facts(day: date) -> Sky:
    dice = sky_dice(day.isoformat())
    stars = dice.whole(*STARS)
    figure = dice.whole(*FIGURE)
    shooting = dice.chance(SHOOTING_ODDS)
    assert STARS[0] <= stars <= STARS[1], "star count is in range"
    return Sky(day.isoformat(), moon_phase(day), stars, figure, shooting)


def draw_moon(canvas: Canvas, centre: Point, phase: float, sky: Colour) -> None:
    edge = math.cos(TURN * phase)
    sides = (edge, 1.0) if phase < HALF else (-1.0, -edge)
    assert -1 <= edge <= 1, "the edge of the light is on the moon"
    for n in range(4, 0, -1):
        glow = mix(sky, MOONLIGHT, 0.05 * (5 - n) * (0.3 + 0.7 * abs(1 - edge) / 2))
        canvas.disc(*centre, MOON_RADIUS * (1 + 0.28 * n), glow)
    canvas.disc(*centre, MOON_RADIUS, mix(sky, MOONLIGHT, 0.16))
    canvas.lune(centre, MOON_RADIUS, sides, MOONLIGHT)
    if abs(edge) < 1:
        for dx, dy, size in ((-0.3, -0.25, 0.16), (0.25, 0.3, 0.22), (0.35, -0.3, 0.1)):
            spot = (centre[0] + dx * MOON_RADIUS, centre[1] + dy * MOON_RADIUS)
            inside = sides[0] < dx * 1.3 < sides[1]
            if inside:
                canvas.disc(*spot, size * MOON_RADIUS, mix(MOONLIGHT, sky, 0.14))


def draw_stars(canvas: Canvas, dice: Dice, count: int) -> None:
    assert count > 0, "the sky has stars"
    for _ in range(count):
        x, y = dice.between(0, WIDE), dice.between(0, HIGH * HORIZON)
        bright = dice.between(0.35, 1.0)
        tint = mix(rgb(0x9FB4D9), STARLIGHT, bright)
        canvas.disc(x, y, dice.between(0.7, 2.1) * bright + 0.4, tint)


def draw_figure(canvas: Canvas, dice: Dice, count: int, moon_x: float) -> None:
    gap = MOON_RADIUS * 2.6
    left, right = WIDE * 0.06, moon_x - gap
    if right - left < WIDE * 0.94 - (moon_x + gap):
        left, right = moon_x + gap, WIDE * 0.94
    step = (right - left) / count
    x, y = left + dice.between(0, step * 0.5), HIGH * dice.between(0.14, 0.3)
    points: list[Point] = []
    assert count >= FIGURE[0], "a constellation has stars"
    assert step > 0, "the constellation has room"
    for _ in range(count):
        points.append((x, y))
        x += min(95.0, step) * dice.between(0.55, 1.0)
        y = min(HIGH * 0.5, max(HIGH * 0.06, y + dice.between(-80, 80)))
    canvas.path(points, 1.4, FIGURE_LINE)
    if dice.chance(HALF):
        spur = (points[1][0] + 30, points[1][1] + 70)
        canvas.line(points[1], spur, 1.4, FIGURE_LINE)
        canvas.disc(*spur, 3.2, STARLIGHT)
    for px, py in points:
        canvas.disc(px, py, 6.5, mix(FIGURE_LINE, STARLIGHT, 0.25))
        canvas.disc(px, py, 3.6, STARLIGHT)


def draw_land(canvas: Canvas, dice: Dice, low: Colour) -> None:
    assert HORIZON < 1, "the land is below the horizon"
    for layer, part in enumerate((0.55, 0.8)):
        ridge = waves(dice, 3.0, 11.0)
        base = HIGH * (HORIZON + 0.05 * layer)
        points = [(WIDE * n / 60, base + 26 * swell(ridge, n / 60)) for n in range(61)]
        canvas.polygon([*points, (WIDE, HIGH), (0, HIGH)], mix(low, STONE, part))


def draw_capy(canvas: Canvas, at: Point, water: float) -> None:
    x, y = at
    assert water > y - 60, "capy sits in the water"
    canvas.window(0, 0, WIDE, water)
    canvas.ellipse(x, y, 96, 58, FUR)
    canvas.ellipse(x + 84, y - 46, 50, 38, FUR)
    canvas.ellipse(x + 116, y - 38, 30, 27, FUR)
    canvas.disc(x + 58, y - 80, 10, FUR_DARK)
    canvas.disc(x + 96, y - 56, 4.6, STONE)
    canvas.disc(x + 138, y - 44, 3, FUR_DARK)
    canvas.disc(x + 82, y - 96, 16, ORANGE)
    canvas.ellipse(x + 76, y - 90, 6, 4, mix(ORANGE, MOONLIGHT, 0.45))
    canvas.ellipse(x + 90, y - 113, 8, 4, LEAF)
    canvas.open()


def draw_rocks(canvas: Canvas, rocks: list[tuple[Point, Point, Colour]]) -> None:
    assert len(rocks) <= ROCKS, "rocks come from the rim"
    for (x, y), (rx, ry), colour in rocks:
        canvas.ellipse(x, y, rx, ry, colour)


def draw_spring(canvas: Canvas, dice: Dice, moon_x: float) -> None:
    cx, cy = WIDE / 2, HIGH * 0.87
    rx, ry = WIDE * 0.36, HIGH * 0.105
    assert cy + ry < HIGH, "the spring is in the picture"
    rocks: list[tuple[Point, Point, Colour]] = []
    for n in range(ROCKS):
        angle = TURN * (n + dice.unit() * 0.6) / ROCKS
        place = (cx + (rx + 8) * math.cos(angle), cy + (ry + 6) * math.sin(angle))
        size = (dice.between(18, 34), dice.between(10, 17))
        rocks.append((place, size, mix(STONE, rgb(0x6C757D), dice.unit() * 0.5)))
    canvas.ellipse(cx, cy, rx + 14, ry + 10, mix(STONE, rgb(0), 0.25))
    canvas.ellipse(cx, cy, rx, ry, WATER)
    canvas.ellipse(cx, cy + 6, rx * 0.86, ry * 0.72, mix(WATER, MOONLIGHT, 0.1))
    draw_rocks(canvas, [rock for rock in rocks if rock[0][1] < cy])
    glint = min(cx + rx * 0.7, max(cx - rx * 0.7, moon_x))
    shine = mix(WATER, MOONLIGHT, 0.55)
    for n in range(5):
        half, top = 46 - n * 7, cy - ry * 0.55 + n * 13
        canvas.rect(glint - half, top, glint + half, top + 3.5, shine)
    capy = (
        max(360.0, glint - 230) if glint >= cx else min(780.0, glint + 180),
        cy - 26,
    )
    draw_capy(canvas, capy, cy + 4)
    wake = mix(WATER, MOONLIGHT, 0.3)
    for n in range(3):
        left, right = capy[0] - 120 + n * 18, capy[0] + 150 - n * 22
        canvas.rect(left, cy + 5 + n * 9, right, cy + 8 + n * 9, wake)
    draw_rocks(canvas, [rock for rock in rocks if rock[0][1] >= cy])


def draw_steam(canvas: Canvas, dice: Dice, back: Colour) -> None:
    assert HORIZON > HALF, "steam rises over the spring"
    for _ in range(STEAM_WISPS):
        x, y = WIDE * dice.between(0.3, 0.72), HIGH * 0.8
        sway = waves(dice, 3.0, 7.0)
        for n in range(STEAM_PUFFS):
            lift = n / STEAM_PUFFS
            cloud = mix(back, STARLIGHT, 0.17 - 0.07 * lift)
            canvas.disc(
                x + 20 * swell(sway, lift), y - n * 7, 11 * (1 - lift) + 1.5, cloud
            )


def paint_sky(day: date) -> bytes:
    facts = sky_facts(day)
    dice = sky_dice(facts.day)
    for _ in range(3):
        _ = dice.bits()
    high, low = (rgb(c) for c in dice.pick(NIGHTS))
    canvas = Canvas(WIDE, HIGH, high)
    canvas.fade(0, HIGH * (HORIZON + 0.06), high, low)
    draw_stars(canvas, dice, facts.stars)
    moon = (WIDE * dice.between(0.14, 0.86), HIGH * dice.between(0.14, 0.3))
    draw_figure(canvas, dice, facts.figure, moon[0])
    draw_moon(canvas, moon, facts.phase, mix(high, low, 0.3))
    if facts.shooting:
        sx, sy = WIDE * dice.between(0.2, 0.8), HIGH * dice.between(0.08, 0.2)
        canvas.line((sx, sy), (sx - 120, sy - 46), 1.6, rgb(0xC9D6F0))
        canvas.disc(sx, sy, 3.4, STARLIGHT)
    draw_land(canvas, dice, low)
    draw_steam(canvas, dice, mix(low, STONE, 0.72))
    draw_spring(canvas, dice, moon[0])
    result = canvas.png()
    assert result, "the sky is painted"
    return result
