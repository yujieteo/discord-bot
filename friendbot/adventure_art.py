"""Deterministic storybook & combat illustration renderer using friendbot.canvas.

Pure Python, zero external image dependencies, sub-50 ms CPU render times.
Every story scene, ending, and combat state produces a bespoke layered 16:9
illustration whose atmosphere, landmarks, props, and combat FX react directly
to live game state. Supports optional drop-in static PNG plates per scene_id.
"""

from __future__ import annotations

import math
import os
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import assert_never

from friendbot.adventure_engine import (
    AdventureState,
    CombatState,
    EndingState,
    StoryBeat,
    current_intent,
)
from friendbot.adventure_story import MONSTERS, SCENES
from friendbot.canvas import PNG_HEAD, Canvas, Colour, Dice, Point, mix, rgb

WIDTH = 320
HEIGHT = 180
CACHE_LIMIT = 64


@dataclass(frozen=True)
class ScenePalette:
    sky_top: Colour
    sky_bottom: Colour
    mid: Colour
    dark: Colour
    water: Colour
    accent: Colour
    glow: Colour


PALETTES: dict[str, ScenePalette] = {
    "dusk": ScenePalette(
        sky_top=rgb(0x182238),
        sky_bottom=rgb(0x4E5C76),
        mid=rgb(0x28364A),
        dark=rgb(0x101724),
        water=rgb(0x17293D),
        accent=rgb(0xE0A24A),
        glow=rgb(0xF6D98E),
    ),
    "twilight": ScenePalette(
        sky_top=rgb(0x1A213C),
        sky_bottom=rgb(0x3B5972),
        mid=rgb(0x243A4E),
        dark=rgb(0x0E1A26),
        water=rgb(0x1B364A),
        accent=rgb(0x7CC3D8),
        glow=rgb(0xD8F1F7),
    ),
    "mire": ScenePalette(
        sky_top=rgb(0x231A1D),
        sky_bottom=rgb(0x5E3E33),
        mid=rgb(0x362826),
        dark=rgb(0x151011),
        water=rgb(0x23241E),
        accent=rgb(0xDF7A44),
        glow=rgb(0xF7C179),
    ),
    "hearth": ScenePalette(
        sky_top=rgb(0x2A1A14),
        sky_bottom=rgb(0x5A3522),
        mid=rgb(0x3F261A),
        dark=rgb(0x1A100B),
        water=rgb(0x2C1B14),
        accent=rgb(0xEE9B42),
        glow=rgb(0xFFE09E),
    ),
    "cloister": ScenePalette(
        sky_top=rgb(0x132625),
        sky_bottom=rgb(0x2E5953),
        mid=rgb(0x203D39),
        dark=rgb(0x0C1A19),
        water=rgb(0x143332),
        accent=rgb(0x6ED0A9),
        glow=rgb(0xC9F8DF),
    ),
    "jade": ScenePalette(
        sky_top=rgb(0x11252C),
        sky_bottom=rgb(0x2D646B),
        mid=rgb(0x1D4249),
        dark=rgb(0x0A1A20),
        water=rgb(0x16414B),
        accent=rgb(0x73D9C8),
        glow=rgb(0xD5FAF2),
    ),
    "vault": ScenePalette(
        sky_top=rgb(0x19142B),
        sky_bottom=rgb(0x3E325D),
        mid=rgb(0x282040),
        dark=rgb(0x0E0B1A),
        water=rgb(0x16142A),
        accent=rgb(0xA688E0),
        glow=rgb(0xE1D3FA),
    ),
    "abyss": ScenePalette(
        sky_top=rgb(0x1C0E1E),
        sky_bottom=rgb(0x4E233A),
        mid=rgb(0x2D1628),
        dark=rgb(0x0E0710),
        water=rgb(0x1A0F1D),
        accent=rgb(0xE06088),
        glow=rgb(0xFFB3C8),
    ),
    "dawn": ScenePalette(
        sky_top=rgb(0x3C4C78),
        sky_bottom=rgb(0xE7A468),
        mid=rgb(0x526576),
        dark=rgb(0x1F2C38),
        water=rgb(0x4C6B84),
        accent=rgb(0xF6D37B),
        glow=rgb(0xFFF3C6),
    ),
    "silver": ScenePalette(
        sky_top=rgb(0x2B3746),
        sky_bottom=rgb(0x8899A8),
        mid=rgb(0x475766),
        dark=rgb(0x1B232C),
        water=rgb(0x3C4D5D),
        accent=rgb(0xC4D3DE),
        glow=rgb(0xEDF5FA),
    ),
    "fog": ScenePalette(
        sky_top=rgb(0x34414B),
        sky_bottom=rgb(0x76858F),
        mid=rgb(0x4A5963),
        dark=rgb(0x1F272D),
        water=rgb(0x3A4A54),
        accent=rgb(0xB4C5CF),
        glow=rgb(0xDCE7EE),
    ),
    "deep": ScenePalette(
        sky_top=rgb(0x0B1E33),
        sky_bottom=rgb(0x193A57),
        mid=rgb(0x0F263D),
        dark=rgb(0x06101B),
        water=rgb(0x0A1B2E),
        accent=rgb(0x6BA4D4),
        glow=rgb(0xF3D48B),
    ),
}

_FRAME_CACHE: OrderedDict[str, bytes] = OrderedDict()


def clear_art_cache() -> None:
    """Clear the in-memory rendered frame LRU cache."""
    _FRAME_CACHE.clear()


def _cache_get(key: str) -> bytes | None:
    hit = _FRAME_CACHE.get(key)
    if hit is not None:
        _FRAME_CACHE.move_to_end(key)
    return hit


def _cache_put(key: str, data: bytes) -> bytes:
    _FRAME_CACHE[key] = data
    _FRAME_CACHE.move_to_end(key)
    while len(_FRAME_CACHE) > CACHE_LIMIT:
        _FRAME_CACHE.popitem(last=False)
    return data


def _maybe_static_plate(scene_id: str, plates_dir: Path | None) -> bytes | None:
    directory = plates_dir
    if directory is None:
        env = os.environ.get("ADVENTURE_PLATES_DIR", "").strip()
        if env:
            directory = Path(env)
    if directory is None:
        return None
    candidate = directory / f"{scene_id}.png"
    if not candidate.is_file():
        return None
    data = candidate.read_bytes()
    return data if data.startswith(PNG_HEAD) else None


# ---------------------------------------------------------------------------
# Shared drawing motifs
# ---------------------------------------------------------------------------


def _draw_sky_and_water(
    canvas: Canvas,
    pal: ScenePalette,
    horizon: float,
    dice: Dice,
    *,
    stars: int = 18,
) -> None:
    canvas.fade(0, horizon, pal.sky_top, pal.sky_bottom)
    canvas.fade(horizon, HEIGHT, mix(pal.water, pal.sky_bottom, 0.25), pal.dark)
    for _ in range(stars):
        sx = dice.between(12, WIDTH - 12)
        sy = dice.between(8, horizon - 14)
        canvas.disc(sx, sy, dice.between(0.7, 1.5), mix(pal.glow, pal.sky_bottom, 0.35))
    # Horizon mist band
    canvas.rect(
        0, horizon - 3, WIDTH, horizon + 4, mix(pal.sky_bottom, pal.water, 0.45)
    )


def _draw_hills(canvas: Canvas, pal: ScenePalette, horizon: float, dice: Dice) -> None:
    for layer in range(2):
        depth = 0.45 + 0.4 * layer
        colour = mix(pal.mid, pal.dark, depth)
        base = horizon - 8 + layer * 10
        pts: list[Point] = [(0.0, float(horizon + 2))]
        steps = 24
        phase1 = dice.between(0, math.tau)
        phase2 = dice.between(0, math.tau)
        for i in range(steps + 1):
            x = WIDTH * i / steps
            t = i / steps
            y = base - 16 * (1 - 0.35 * layer) * (
                0.55
                + 0.3 * math.sin(t * 5.2 + phase1)
                + 0.2 * math.cos(t * 11.0 + phase2)
            )
            pts.append((x, y))
        pts.append((float(WIDTH), float(horizon + 2)))
        canvas.polygon(pts, colour)


def _draw_reeds(
    canvas: Canvas,
    x_positions: tuple[float, ...],
    base_y: float,
    colour: Colour,
    dice: Dice,
) -> None:
    for x in x_positions:
        h = dice.between(24, 48)
        lean = dice.between(-7, 7)
        canvas.line((x, base_y), (x + lean, base_y - h), 1.8, colour)
        canvas.ellipse(
            x + lean * 0.85, base_y - h + 7, 2.2, 5.5, mix(colour, rgb(0x3A281A), 0.35)
        )


def _draw_ripples(
    canvas: Canvas, cx: float, cy: float, colour: Colour, count: int = 3
) -> None:
    for i in range(1, count + 1):
        rx = 16 * i
        ry = 4.2 * i
        # Draw thin elliptical ring via top/bottom arcs approximation
        pts_top: list[Point] = []
        pts_bot: list[Point] = []
        for k in range(17):
            ang = math.pi * k / 16
            px = cx + math.cos(ang) * rx
            py_top = cy - math.sin(ang) * ry
            py_bot = cy + math.sin(ang) * ry
            pts_top.append((px, py_top))
            pts_bot.append((px, py_bot))
        ring_col = mix(colour, rgb(0xFFFFFF), 0.15)
        canvas.path(pts_top, 1.1, ring_col)
        canvas.path(pts_bot, 1.1, ring_col)


def _draw_lantern_halo(canvas: Canvas, x: float, y: float) -> None:
    canvas.disc(x, y, 24, mix(rgb(0xF6C86A), rgb(0x3E2A14), 0.55))
    canvas.disc(x, y, 14, rgb(0xF4B956))
    canvas.disc(x, y, 6.5, rgb(0xFFF1BD))


def _draw_capy_hero(
    canvas: Canvas,
    x: float,
    y: float,
    *,
    scale: float = 1.0,
    lantern: bool = False,
    guarded: bool = False,
    reinforced: bool = False,
) -> None:
    """Draw the cozy-heroic capybara traveler facing right."""
    fur = rgb(0x8C6244)
    fur_dark = rgb(0x573A27)
    cloak = rgb(0x2F5968)
    oar_col = rgb(0xC98D4F) if not reinforced else rgb(0xE8A958)

    if guarded:
        canvas.ring(
            x + 4 * scale, y - 6 * scale, 28 * scale, 3.0 * scale, rgb(0x66D9F2)
        )

    # Body & cloak
    canvas.ellipse(x, y, 17 * scale, 12 * scale, fur_dark)
    canvas.ellipse(x + 1 * scale, y - 2 * scale, 15 * scale, 10 * scale, fur)
    canvas.polygon(
        [
            (x - 16 * scale, y + 6 * scale),
            (x - 6 * scale, y - 10 * scale),
            (x + 8 * scale, y - 6 * scale),
            (x - 4 * scale, y + 12 * scale),
        ],
        cloak,
    )
    # Distinct blocky capybara snout & head
    canvas.ellipse(x + 15 * scale, y - 11 * scale, 11 * scale, 8 * scale, fur)
    canvas.rect(x + 16 * scale, y - 15 * scale, x + 27 * scale, y - 6 * scale, fur)
    canvas.disc(x + 9 * scale, y - 19 * scale, 3.2 * scale, fur_dark)
    canvas.disc(x + 18 * scale, y - 12 * scale, 1.8 * scale, rgb(0x161210))
    canvas.disc(x + 25 * scale, y - 10 * scale, 1.5 * scale, fur_dark)
    # Legs
    canvas.rect(x - 10 * scale, y + 8 * scale, x - 4 * scale, y + 18 * scale, fur_dark)
    canvas.rect(x + 4 * scale, y + 8 * scale, x + 10 * scale, y + 18 * scale, fur_dark)
    # Cedar oar held diagonally
    canvas.line(
        (x - 6 * scale, y + 10 * scale),
        (x + 30 * scale, y - 18 * scale),
        3.0 * scale,
        oar_col,
    )
    canvas.ellipse(x + 32 * scale, y - 20 * scale, 7 * scale, 3.5 * scale, oar_col)
    if reinforced:
        canvas.ring(
            x + 20 * scale, y - 10 * scale, 4.5 * scale, 1.5 * scale, rgb(0xF6C775)
        )
    if lantern:
        _draw_lantern_halo(canvas, x + 12 * scale, y - 28 * scale)


# ---------------------------------------------------------------------------
# Bespoke story scene & ending painters (12 distinct visual compositions)
# ---------------------------------------------------------------------------


def _paint_story_backdrop(
    canvas: Canvas,
    backdrop: str,
    pal: ScenePalette,
    flags: frozenset[str],
    dice: Dice,
) -> None:
    if backdrop == "pier":
        _draw_sky_and_water(canvas, pal, 98, dice)
        # Crescent moon
        canvas.lune((252, 34), 17, (-0.35, 1.0), pal.glow)
        _draw_hills(canvas, pal, 98, dice)
        # Timber pier perspective
        canvas.polygon(
            [(0, 142), (175, 110), (195, 118), (42, 180), (0, 180)], rgb(0x3D2C20)
        )
        for i in range(6):
            t = i / 5
            x0, y0 = 15 + 150 * t, 146 - 30 * t
            canvas.line(
                (x0, y0), (x0 + 36 - 16 * t, y0 + 18 - 10 * t), 2.2, rgb(0x251912)
            )
        # Carved bell-stone milestone
        canvas.polygon([(222, 148), (232, 108), (254, 108), (262, 148)], rgb(0x5A6670))
        canvas.ring(243, 124, 7, 1.6, pal.glow)
        # Lantern post
        canvas.rect(164, 58, 170, 116, rgb(0x221B17))
        canvas.line((167, 62), (186, 62), 2.5, rgb(0x221B17))
        canvas.rect(182, 62, 190, 74, rgb(0x6E563A))
        _draw_ripples(canvas, 240, 156, pal.accent, count=3)
        _draw_reeds(canvas, (14, 24, 34, 286, 296, 308), 180, pal.dark, dice)
        _draw_capy_hero(canvas, 82, 136, scale=0.85, lantern="lantern_lit" in flags)

    elif backdrop == "causeway":
        _draw_sky_and_water(canvas, pal, 92, dice)
        _draw_hills(canvas, pal, 92, dice)
        # Distant Mill on left & Cloister arches on right
        canvas.rect(36, 62, 74, 92, pal.dark)
        canvas.polygon([(30, 62), (55, 42), (80, 62)], pal.dark)
        canvas.ring(74, 78, 14, 2.5, pal.accent)
        for ax in (232, 256, 280):
            canvas.rect(ax, 66, ax + 16, 92, pal.dark)
            canvas.disc(ax + 8, 66, 8, pal.dark)
            canvas.disc(ax + 8, 66, 4.5, pal.sky_bottom)
        # Forking stepping stones
        for sx, sy, rx in [
            (160, 168, 22),
            (160, 148, 18),
            (132, 132, 15),
            (104, 118, 12),
            (188, 132, 15),
            (218, 118, 12),
        ]:
            canvas.ellipse(sx, sy, rx, 6.5, rgb(0x4E5C64))
            canvas.ellipse(sx, sy - 1.5, rx * 0.8, 4.0, rgb(0x6E7D82))
        _draw_ripples(canvas, 160, 122, pal.accent, count=3)
        _draw_capy_hero(canvas, 142, 146, scale=0.72, lantern="lantern_lit" in flags)

    elif backdrop == "mill":
        _draw_sky_and_water(canvas, pal, 102, dice)
        # Millhouse gable & giant spoked waterwheel
        canvas.rect(18, 38, 134, 154, pal.dark)
        canvas.polygon([(10, 40), (76, 12), (144, 40)], rgb(0x2B1E1A))
        canvas.rect(42, 66, 68, 92, rgb(0xB86A35))  # warm lit window
        wx, wy, wr = 186.0, 106.0, 44.0
        canvas.ring(wx, wy, wr, 5.5, rgb(0x4A3326))
        canvas.ring(wx, wy, wr * 0.55, 3.0, rgb(0x38251B))
        for k in range(8):
            ang = k * math.pi / 4
            canvas.line(
                (wx, wy),
                (wx + math.cos(ang) * wr, wy + math.sin(ang) * wr),
                2.5,
                rgb(0x4A3326),
            )
        # Glowing copper bell wires snarled across the wheel
        for yw in (74, 92, 118):
            canvas.line((115, yw), (265, yw + 14), 1.6, pal.accent)
        # Mire Stalker perched atop wheel
        _draw_monster_mire_stalker(canvas, 214, 72, scale=0.68)
        _draw_reeds(canvas, (274, 286, 298, 309), 180, pal.dark, dice)

    elif backdrop == "mill_interior":
        canvas.fade(0, HEIGHT, pal.sky_top, pal.dark)
        # Timber beams & floor
        canvas.rect(0, 134, WIDTH, HEIGHT, rgb(0x2B1A12))
        for bx in (20, 120, 290):
            canvas.rect(bx, 0, bx + 14, 134, rgb(0x20130C))
        # Brick hearth & warm fire
        canvas.polygon([(38, 136), (48, 44), (118, 44), (128, 136)], rgb(0x4E3328))
        canvas.ellipse(83, 124, 26, 28, rgb(0x160C08))
        canvas.ellipse(83, 128, 18, 18, rgb(0xE6782E))
        canvas.ellipse(83, 130, 10, 12, rgb(0xFFE08C))
        for _ in range(14):
            canvas.disc(
                dice.between(64, 102),
                dice.between(72, 122),
                dice.between(1.0, 2.2),
                pal.glow,
            )
        # Oak table with keeper's ledger & brass bell-clapper
        canvas.rect(146, 112, 232, 122, rgb(0x5E3E2A))
        canvas.rect(154, 122, 162, 152, rgb(0x3B2518))
        canvas.rect(218, 122, 226, 152, rgb(0x3B2518))
        canvas.polygon([(164, 112), (184, 104), (210, 104), (218, 112)], rgb(0xE6D8B8))
        # Hanging brass clapper
        canvas.line((254, 52), (254, 86), 3.0, rgb(0xD8A245))
        canvas.disc(254, 92, 9, rgb(0xF0C05A))
        # Window onto moonlit reeds
        canvas.rect(258, 22, 304, 72, rgb(0x18263A))
        canvas.disc(290, 36, 7, rgb(0xDCEAF7))
        if "stalker_spared" in flags:
            # Friendly horned silhouette outside the window
            canvas.disc(276, 62, 7, rgb(0x0D151F))
            canvas.line((272, 56), (266, 46), 2.0, rgb(0x0D151F))
            canvas.line((280, 56), (286, 46), 2.0, rgb(0x0D151F))
            canvas.disc(274, 60, 1.5, pal.glow)
            canvas.disc(279, 60, 1.5, pal.glow)

    elif backdrop == "cloister":
        _draw_sky_and_water(canvas, pal, 112, dice)
        # Three grand submerged stone arches
        for ax in (30, 122, 214):
            canvas.rect(ax, 42, ax + 76, 134, pal.mid)
            canvas.rect(ax + 12, 62, ax + 64, 134, pal.sky_bottom)
            canvas.disc(ax + 38, 62, 26, pal.sky_bottom)
        # Water floor reflection
        canvas.rect(0, 114, WIDTH, HEIGHT, pal.water)
        # Central altar with glowing Silver Tuning Fork
        canvas.rect(134, 104, 186, 132, rgb(0x455E58))
        canvas.line((160, 104), (160, 88), 2.5, rgb(0xD8F8F0))
        canvas.line((155, 88), (155, 72), 2.2, rgb(0xE8FFFA))
        canvas.line((165, 88), (165, 72), 2.2, rgb(0xE8FFFA))
        canvas.line((155, 88), (165, 88), 2.2, rgb(0xE8FFFA))
        # Sleeping Moss Golem behind altar
        _draw_monster_moss_golem(canvas, 232, 96, scale=0.66)
        # Illuminated fresco if lantern_lit
        if "lantern_lit" in flags:
            canvas.disc(86, 56, 22, mix(rgb(0xF6CC78), pal.sky_bottom, 0.35))
            canvas.ring(86, 56, 11, 2.0, rgb(0xFFF0B8))
        for _ in range(18):
            canvas.disc(dice.between(20, 300), dice.between(30, 145), 1.6, pal.glow)

    elif backdrop == "choir":
        canvas.fade(0, HEIGHT, pal.sky_top, pal.dark)
        # Vaulted stone tunnel + spiral stairs descending into glowing jade pool
        canvas.disc(160, 84, 96, pal.mid)
        canvas.disc(160, 84, 72, pal.sky_top)
        canvas.fade(116, HEIGHT, pal.accent, pal.water)
        for step in range(7):
            y = 54 + step * 12
            w = 130 - step * 10
            canvas.rect(
                160 - w / 2, y, 160 + w / 2, y + 9, mix(pal.mid, pal.dark, step / 9)
            )
        _draw_ripples(canvas, 160, 146, pal.glow, count=4)
        # Wall reliquary alcove
        canvas.rect(34, 62, 68, 104, pal.dark)
        canvas.disc(51, 86, 7, pal.accent)
        if "golem_spared" in flags:
            # Blooming green riverside lilies along steps
            for lx, ly in ((108, 128), (212, 134), (192, 152)):
                canvas.disc(lx, ly, 5, rgb(0x5EB87A))
                canvas.disc(lx, ly - 1, 2.5, rgb(0xF4FBE0))

    elif backdrop == "vault":
        _draw_sky_and_water(canvas, pal, 114, dice, stars=10)
        # Cavern ribs
        for rx in (18, 66, 254, 302):
            canvas.polygon(
                [(rx - 14, 0), (rx + 14, 0), (rx + 28, 114), (rx - 28, 114)], pal.dark
            )
        # Massive iron chains plunging into the black mirror pool
        for cx0, cx1 in ((90, 138), (160, 160), (230, 182)):
            canvas.line((cx0, 0), (cx1, 130), 4.0, rgb(0x2D283E))
            for k in range(6):
                t = k / 5
                lx = cx0 + (cx1 - cx0) * t
                ly = 14 + 106 * t
                canvas.ring(lx, ly, 4.5, 1.5, pal.accent)
        # Submerged bronze bell reflection in mirror-pool
        canvas.polygon(
            [(128, 162), (144, 124), (176, 124), (192, 162)],
            mix(rgb(0xC8964B), pal.water, 0.45),
        )
        _draw_ripples(canvas, 160, 138, pal.glow, count=3)
        # Foreground dry stone ledge + hero
        canvas.polygon([(0, 132), (104, 132), (82, 180), (0, 180)], pal.dark)
        _draw_capy_hero(
            canvas,
            50,
            130,
            scale=0.72,
            lantern="lantern_lit" in flags,
            reinforced="reinforced_guard" in flags,
        )
        if "bell_attuned" in flags:
            canvas.ring(160, 74, 24, 2.0, rgb(0xFFE799))
            canvas.ring(160, 74, 38, 1.3, pal.glow)

    elif backdrop == "bell_chamber":
        canvas.fade(0, HEIGHT, pal.sky_top, pal.dark)
        # Parted dark water walls left & right
        canvas.polygon([(0, 24), (72, 44), (58, 180), (0, 180)], rgb(0x142238))
        canvas.polygon(
            [(WIDTH, 24), (248, 44), (262, 180), (WIDTH, 180)], rgb(0x142238)
        )
        # Colossal Sunken Bell + Tollkeeper silhouette
        _draw_monster_tollkeeper(canvas, 162, 92, scale=1.08)
        _draw_ripples(canvas, 162, 154, pal.accent, count=4)

    elif backdrop == "ending_dawn":
        _draw_sky_and_water(canvas, pal, 102, dice, stars=4)
        # Radiant dawn sun & golden water path
        canvas.disc(160, 88, 34, mix(pal.glow, pal.sky_bottom, 0.35))
        canvas.disc(160, 88, 22, pal.glow)
        for i in range(6):
            y = 108 + i * 11
            w = 56 - i * 6
            canvas.rect(160 - w, y, 160 + w, y + 3.5, mix(pal.glow, pal.water, i / 7))
        _draw_hills(canvas, pal, 102, dice)
        # Floating golden sparks from unbound chains
        for _ in range(28):
            canvas.disc(
                dice.between(70, 250),
                dice.between(18, 96),
                dice.between(1.1, 2.6),
                pal.glow,
            )
        _draw_capy_hero(canvas, 78, 144, scale=0.82, lantern="lantern_lit" in flags)
        if "stalker_spared" in flags:
            _draw_monster_mire_stalker(canvas, 244, 134, scale=0.78)
        if "golem_spared" in flags:
            for lx, ly in ((178, 156), (196, 162), (214, 154), (232, 164)):
                canvas.disc(lx, ly, 7.5, rgb(0x56B875))
                canvas.disc(lx, ly - 1.5, 3.8, rgb(0xFFF6C2))

    elif backdrop == "ending_quiet":
        _draw_sky_and_water(canvas, pal, 106, dice, stars=6)
        _draw_hills(canvas, pal, 106, dice)
        # Quiet shoal with cracked bronze bell resting on its side
        canvas.ellipse(178, 140, 74, 18, pal.dark)
        canvas.polygon([(142, 136), (168, 98), (206, 104), (218, 138)], rgb(0x8C7352))
        canvas.line((178, 100), (190, 136), 3.0, pal.dark)  # split crack
        if "brass_clapper" in flags:
            canvas.line((88, 142), (108, 136), 3.2, rgb(0xE8BA5C))
            canvas.disc(112, 135, 5.5, rgb(0xF6D47A))
        _draw_ripples(canvas, 178, 156, pal.glow, count=2)

    elif backdrop == "ending_fog":
        _draw_sky_and_water(canvas, pal, 96, dice, stars=2)
        # Thick fog banks
        for fy in (70, 92, 114):
            canvas.ellipse(160, fy, 175, 16, mix(pal.sky_bottom, pal.water, 0.35))
        # Drifting cedar oar on the water
        canvas.line((96, 138), (218, 126), 4.0, rgb(0xA67546))
        canvas.ellipse(226, 125, 14, 5.5, rgb(0xB88552))
        # Distant submerged bell pulse
        _draw_ripples(canvas, 160, 156, rgb(0xE6B964), count=3)
        _draw_reeds(canvas, (18, 30, 44, 276, 290, 304), 180, pal.dark, dice)

    else:  # ending_deep
        canvas.fade(0, HEIGHT, pal.sky_bottom, pal.dark)
        # Shrinking amber lantern disc on surface far above
        canvas.ellipse(160, 28, 62, 14, mix(pal.accent, pal.sky_bottom, 0.3))
        canvas.disc(160, 26, 16, rgb(0xF6D484))
        canvas.disc(160, 26, 8, rgb(0xFFF6D6))
        # Swirling underwater current ribbons
        for i in range(5):
            pts: list[Point] = []
            base_y = 66 + i * 22
            for k in range(18):
                x = WIDTH * k / 17
                y = base_y + 10 * math.sin(k * 0.65 + i)
                pts.append((x, y))
            canvas.path(pts, 2.2, mix(pal.accent, pal.dark, 0.45))
        # Sinking cedar oar
        canvas.line((122, 118), (198, 148), 3.5, rgb(0x8A623B))
        canvas.ellipse(204, 150, 10, 4.5, rgb(0x9C7248))


# ---------------------------------------------------------------------------
# Bespoke monster painters (for both story previews and combat arenas)
# ---------------------------------------------------------------------------


def _draw_monster_mire_stalker(
    canvas: Canvas, x: float, y: float, *, scale: float = 1.0
) -> None:
    body = rgb(0x3B2A26)
    ridge = rgb(0x5E4034)
    wire = rgb(0xDF8C42)
    eye = rgb(0xFFE066)

    # Crouched muscular marsh silhouette
    canvas.ellipse(x, y + 6 * scale, 28 * scale, 18 * scale, body)
    canvas.polygon(
        [
            (x - 24 * scale, y + 4 * scale),
            (x - 14 * scale, y - 20 * scale),
            (x + 8 * scale, y - 16 * scale),
            (x + 26 * scale, y + 2 * scale),
        ],
        ridge,
    )
    # Jagged antlers/horns
    canvas.path(
        [
            (x - 14 * scale, y - 16 * scale),
            (x - 26 * scale, y - 34 * scale),
            (x - 16 * scale, y - 40 * scale),
        ],
        3.2 * scale,
        rgb(0x9C8368),
    )
    canvas.path(
        [
            (x + 2 * scale, y - 18 * scale),
            (x + 14 * scale, y - 36 * scale),
            (x + 24 * scale, y - 32 * scale),
        ],
        3.2 * scale,
        rgb(0x9C8368),
    )
    # Tangled copper bell-wire coils
    canvas.ring(x - 4 * scale, y + 4 * scale, 18 * scale, 2.2 * scale, wire)
    canvas.line(
        (x - 24 * scale, y + 10 * scale),
        (x + 22 * scale, y - 6 * scale),
        2.0 * scale,
        wire,
    )
    # Glowing amber eyes
    canvas.disc(x - 12 * scale, y - 4 * scale, 3.2 * scale, eye)
    canvas.disc(x - 2 * scale, y - 5 * scale, 2.8 * scale, eye)


def _draw_monster_moss_golem(
    canvas: Canvas, x: float, y: float, *, scale: float = 1.0
) -> None:
    stone = rgb(0x4E5E59)
    stone_dark = rgb(0x2F3B38)
    moss = rgb(0x4A8C5E)
    rune = rgb(0x9BF8D4)

    # Towering monolith torso & floating stone halo
    canvas.ring(x, y - 22 * scale, 22 * scale, 2.5 * scale, mix(rune, stone, 0.5))
    canvas.polygon(
        [
            (x - 24 * scale, y + 24 * scale),
            (x - 30 * scale, y - 18 * scale),
            (x, y - 32 * scale),
            (x + 30 * scale, y - 18 * scale),
            (x + 24 * scale, y + 24 * scale),
        ],
        stone,
    )
    # Heavy stone arms
    canvas.rect(
        x - 42 * scale, y - 10 * scale, x - 26 * scale, y + 22 * scale, stone_dark
    )
    canvas.rect(
        x + 26 * scale, y - 10 * scale, x + 42 * scale, y + 22 * scale, stone_dark
    )
    # Moss mantle across shoulders
    canvas.ellipse(x - 16 * scale, y - 18 * scale, 16 * scale, 8 * scale, moss)
    canvas.ellipse(x + 14 * scale, y - 16 * scale, 15 * scale, 7 * scale, moss)
    # Glowing emerald rune core & eyes
    canvas.disc(x, y, 10 * scale, rgb(0x1A2E2A))
    canvas.ring(x, y, 7 * scale, 2.2 * scale, rune)
    canvas.disc(x - 7 * scale, y - 15 * scale, 2.5 * scale, rune)
    canvas.disc(x + 7 * scale, y - 15 * scale, 2.5 * scale, rune)


def _draw_monster_tollkeeper(
    canvas: Canvas, x: float, y: float, *, scale: float = 1.0
) -> None:
    bronze = rgb(0x947044)
    bronze_hi = rgb(0xC99E5D)
    shadow = rgb(0x1E1220)
    crimson = rgb(0xF25C88)
    chain = rgb(0x4E415C)

    # Suspended chains from ceiling
    canvas.line(
        (x - 18 * scale, 0), (x - 12 * scale, y - 34 * scale), 3.0 * scale, chain
    )
    canvas.line(
        (x + 18 * scale, 0), (x + 12 * scale, y - 34 * scale), 3.0 * scale, chain
    )
    # Hollow iron crown
    canvas.polygon(
        [
            (x - 18 * scale, y - 28 * scale),
            (x - 14 * scale, y - 42 * scale),
            (x - 4 * scale, y - 33 * scale),
            (x, y - 46 * scale),
            (x + 4 * scale, y - 33 * scale),
            (x + 14 * scale, y - 42 * scale),
            (x + 18 * scale, y - 28 * scale),
        ],
        bronze_hi,
    )
    # Colossal bronze bell mantle
    canvas.polygon(
        [
            (x - 18 * scale, y - 28 * scale),
            (x + 18 * scale, y - 28 * scale),
            (x + 36 * scale, y + 22 * scale),
            (x - 36 * scale, y + 22 * scale),
        ],
        bronze,
    )
    canvas.ellipse(x, y + 22 * scale, 36 * scale, 8 * scale, shadow)
    # Cracked rune stripe & glowing clapper eye
    canvas.line(
        (x + 12 * scale, y - 22 * scale),
        (x + 22 * scale, y + 18 * scale),
        2.5 * scale,
        shadow,
    )
    canvas.line((x, y - 10 * scale), (x, y + 26 * scale), 3.0 * scale, bronze_hi)
    canvas.disc(x, y + 28 * scale, 8 * scale, crimson)
    canvas.disc(x, y + 28 * scale, 3.8 * scale, rgb(0xFFE3EC))
    # Ethereal eyes inside hood
    canvas.disc(x - 9 * scale, y - 12 * scale, 3.2 * scale, crimson)
    canvas.disc(x + 9 * scale, y - 12 * scale, 3.2 * scale, crimson)


# ---------------------------------------------------------------------------
# Combat HUD & FX overlays
# ---------------------------------------------------------------------------


_BAR_BG: Colour = rgb(0x1B202A)


def _draw_bar(
    canvas: Canvas,
    left: float,
    top: float,
    width: float,
    height: float,
    value: int,
    maximum: int,
    fill: Colour,
    bg: Colour = _BAR_BG,
) -> None:
    canvas.rect(left, top, left + width, top + height, bg)
    ratio = max(0.0, min(1.0, value / max(1, maximum)))
    if ratio > 0:
        canvas.rect(
            left + 1, top + 1, left + 1 + (width - 2) * ratio, top + height - 1, fill
        )


def _draw_intent_badge(canvas: Canvas, kind: str) -> None:
    cx, cy = WIDTH / 2, 22.0
    if kind == "heavy":
        bg, fg = rgb(0xD94E28), rgb(0xFFE680)
        canvas.disc(cx, cy, 13, bg)
        # Double heavy starburst
        canvas.polygon(
            [(cx, cy - 9), (cx + 7, cy + 2), (cx, cy + 9), (cx - 7, cy + 2)], fg
        )
        canvas.disc(cx, cy, 3.5, bg)
    elif kind == "attack":
        bg, fg = rgb(0xB83242), rgb(0xFFD6DC)
        canvas.disc(cx, cy, 12, bg)
        canvas.line((cx - 6, cy + 6), (cx + 6, cy - 6), 2.8, fg)
        canvas.line((cx - 5, cy - 1), (cx + 1, cy + 5), 2.0, fg)
    elif kind == "ward":
        bg, fg = rgb(0x2F6E9C), rgb(0xD1F1FF)
        canvas.disc(cx, cy, 12, bg)
        canvas.polygon(
            [
                (cx - 6, cy - 6),
                (cx + 6, cy - 6),
                (cx + 6, cy + 1),
                (cx, cy + 8),
                (cx - 6, cy + 1),
            ],
            fg,
        )
    else:  # hex
        bg, fg = rgb(0x733B9E), rgb(0xF0D4FF)
        canvas.disc(cx, cy, 12, bg)
        canvas.ring(cx, cy, 6.5, 2.0, fg)
        canvas.disc(cx, cy, 2.5, fg)


def _draw_combat_fx(canvas: Canvas, fx: str) -> None:
    if fx in ("hit", "counter"):
        col = rgb(0xFFE89E) if fx == "hit" else rgb(0x7CF4FF)
        canvas.line((190, 74), (266, 134), 4.0, col)
        canvas.line((258, 76), (198, 128), 2.5, rgb(0xFFFFFF))
    elif fx == "shatter":
        for dx, dy in ((-22, -16), (20, -20), (-18, 18), (24, 14), (0, -28)):
            canvas.polygon(
                [(228 + dx, 102 + dy), (235 + dx, 98 + dy), (231 + dx, 110 + dy)],
                rgb(0x98EEFF),
            )
    elif fx == "flare":
        canvas.polygon(
            [(94, 104), (260, 62), (260, 142)], mix(rgb(0xFFE082), rgb(0x4B3418), 0.35)
        )
        canvas.disc(228, 102, 18, rgb(0xFFF3BF))
    elif fx == "calm":
        for rad in (16, 28, 40):
            canvas.ring(228, 102, rad, 2.0, rgb(0x88F0C4))
    elif fx == "hurt":
        canvas.line((44, 86), (108, 146), 4.2, rgb(0xF24C60))
        canvas.line((102, 88), (52, 142), 2.6, rgb(0xFFB3BE))


def _paint_combat_frame(
    canvas: Canvas, state: AdventureState, combat: CombatState
) -> None:
    monster = MONSTERS[combat.encounter_id]
    pal = PALETTES[monster.palette_key]
    dice = Dice(f"arena:{monster.id}")

    _draw_sky_and_water(canvas, pal, 116, dice, stars=14)
    _draw_hills(canvas, pal, 116, dice)
    # Battle ground ripples
    canvas.ellipse(80, 152, 46, 10, mix(pal.water, pal.accent, 0.25))
    canvas.ellipse(228, 150, 56, 12, mix(pal.water, pal.accent, 0.25))

    # Hero on left, Monster on right
    _draw_capy_hero(
        canvas,
        74,
        132,
        scale=0.95,
        lantern="lantern_lit" in state.flags,
        guarded=combat.last_fx == "guard",
        reinforced="reinforced_guard" in state.flags,
    )
    if monster.id == "mire_stalker":
        _draw_monster_mire_stalker(canvas, 228, 112, scale=1.05)
    elif monster.id == "moss_golem":
        _draw_monster_moss_golem(canvas, 228, 110, scale=1.02)
    else:
        _draw_monster_tollkeeper(canvas, 228, 106, scale=1.02)

    if combat.enemy_guard > 0:
        canvas.ring(228, 110, 42, 3.0, rgb(0x6BBCE8))

    _draw_combat_fx(canvas, combat.last_fx)

    # Top HUD strip
    canvas.rect(0, 0, WIDTH, 42, rgb(0x0E131D))
    canvas.rect(0, 41, WIDTH, 43, mix(pal.accent, rgb(0x1A202C), 0.4))

    # Player HP bar + Focus pips (left)
    hp_ratio = state.hp / max(1, state.max_hp)
    hp_col = (
        rgb(0x52C97B)
        if hp_ratio > 0.5
        else (rgb(0xE8B44C) if hp_ratio > 0.25 else rgb(0xE54C5C))
    )
    _draw_bar(canvas, 12, 10, 116, 11, state.hp, state.max_hp, hp_col)
    for f in range(3):
        pip_col = rgb(0xFFD56B) if f < state.focus else rgb(0x2E3545)
        canvas.disc(18 + f * 12, 30, 4.0, pip_col)

    # Telegraphed enemy intent emblem (center)
    intent = current_intent(combat)
    _draw_intent_badge(canvas, intent.kind)

    # Enemy HP + Enemy Guard + Mercy/Calm bar (right)
    _draw_bar(
        canvas, 192, 10, 116, 11, combat.enemy_hp, combat.enemy_max_hp, rgb(0xDE4F60)
    )
    if combat.enemy_guard > 0:
        _draw_bar(
            canvas,
            192,
            10,
            116,
            4,
            combat.enemy_guard,
            12,
            rgb(0x63C5F2),
            bg=rgb(0xDE4F60),
        )
    mercy_col = rgb(0xFFE066) if combat.mercy >= combat.mercy_target else rgb(0x63D9A6)
    _draw_bar(canvas, 192, 26, 116, 8, combat.mercy, combat.mercy_target, mercy_col)


# ---------------------------------------------------------------------------
# Public rendering API
# ---------------------------------------------------------------------------


def _visual_cache_key(state: AdventureState) -> str:
    visual_flags = tuple(
        sorted(
            f
            for f in state.flags
            if f
            in {
                "lantern_lit",
                "knows_chime",
                "tuning_fork",
                "bell_attuned",
                "reinforced_guard",
                "stalker_spared",
                "golem_spared",
                "brass_clapper",
                "wounded",
            }
        )
    )
    low_hp = state.hp <= 8
    match state.phase:
        case StoryBeat(scene_id=sid) | EndingState(scene_id=sid):
            return f"story:{sid}:{visual_flags}:{low_hp}"
        case CombatState() as c:
            return (
                f"combat:{c.encounter_id}:{state.hp}/{state.max_hp}:{state.focus}:"
                f"{c.enemy_hp}/{c.enemy_max_hp}:{c.enemy_guard}:{c.mercy}/{c.mercy_target}:"
                f"{c.intent_index}:{c.last_fx}:{visual_flags}"
            )
        case _:
            assert_never(state.phase)


def render_title_frame() -> bytes:
    """Render the vault launcher cover illustration for The Sunken Bell."""
    cached = _cache_get("title:reedmire")
    if cached is not None:
        return cached
    pal = PALETTES["dusk"]
    canvas = Canvas(WIDTH, HEIGHT, pal.dark)
    dice = Dice("title:sunken-bell")
    _draw_sky_and_water(canvas, pal, 94, dice, stars=22)
    canvas.lune((244, 34), 19, (-0.3, 1.0), pal.glow)
    _draw_hills(canvas, pal, 94, dice)
    # Iconic sunken bell reflection under the river + glowing lantern pier
    canvas.polygon(
        [(128, 166), (144, 118), (176, 118), (192, 166)],
        mix(pal.accent, pal.water, 0.42),
    )
    _draw_ripples(canvas, 160, 142, pal.glow, count=4)
    canvas.polygon(
        [(0, 144), (104, 118), (112, 126), (18, 180), (0, 180)], rgb(0x34251B)
    )
    canvas.rect(94, 62, 99, 122, rgb(0x1E1713))
    _draw_lantern_halo(canvas, 108, 72)
    _draw_capy_hero(canvas, 56, 140, scale=0.82, lantern=False)
    _draw_reeds(canvas, (268, 282, 296, 308), 180, pal.dark, dice)
    return _cache_put("title:reedmire", canvas.png())


def render_adventure_frame(
    state: AdventureState,
    *,
    plates_dir: Path | None = None,
) -> bytes:
    """Render a PNG illustration for the current story beat, combat, or ending."""
    match state.phase:
        case StoryBeat(scene_id=sid) | EndingState(scene_id=sid):
            plate = _maybe_static_plate(sid, plates_dir)
            if plate is not None:
                return plate
        case CombatState():
            pass
        case _:
            assert_never(state.phase)

    key = _visual_cache_key(state)
    cached = _cache_get(key)
    if cached is not None:
        return cached

    match state.phase:
        case StoryBeat(scene_id=sid) | EndingState(scene_id=sid):
            scene = SCENES[sid]
            pal = PALETTES[scene.storyboard.palette_key]
            canvas = Canvas(WIDTH, HEIGHT, pal.dark)
            dice = Dice(f"scene:{sid}")
            _paint_story_backdrop(
                canvas, scene.storyboard.backdrop, pal, state.flags, dice
            )
            # State-reactive story overlays
            if "lantern_lit" in state.flags and scene.storyboard.backdrop not in (
                "ending_dawn",
                "ending_deep",
            ):
                _draw_lantern_halo(canvas, 34, 34)
            if (
                "knows_chime" in state.flags or "bell_attuned" in state.flags
            ) and scene.ending is None:
                canvas.ring(286, 34, 12, 1.5, pal.glow)
                canvas.ring(286, 34, 19, 1.0, pal.accent)
            if "tuning_fork" in state.flags and scene.ending is None:
                canvas.line((286, 56), (286, 46), 1.8, rgb(0xE8FFFA))
                canvas.line((282, 46), (282, 36), 1.6, rgb(0xE8FFFA))
                canvas.line((290, 46), (290, 36), 1.6, rgb(0xE8FFFA))
            if ("wounded" in state.flags or state.hp <= 8) and scene.ending is None:
                # Subtle crimson corner scar vignette
                scar = rgb(0xA82B3A)
                canvas.rect(0, 0, WIDTH, 4, scar)
                canvas.rect(0, HEIGHT - 4, WIDTH, HEIGHT, scar)
            png = canvas.png()
        case CombatState() as combat:
            pal = PALETTES[MONSTERS[combat.encounter_id].palette_key]
            canvas = Canvas(WIDTH, HEIGHT, pal.dark)
            _paint_combat_frame(canvas, state, combat)
            png = canvas.png()
        case _:
            assert_never(state.phase)

    return _cache_put(key, png)
