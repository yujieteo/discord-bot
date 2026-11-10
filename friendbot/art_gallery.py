from collections.abc import Callable

from friendbot.art_palettes import Palette, pick_palette
from friendbot.art_scenes import flow, hills, orbit, sprout
from friendbot.art_styles import bloom, quilt, ripples, stacks, weave
from friendbot.canvas import Canvas, Dice

SIZE = 800
Style = Callable[[Canvas, Dice, Palette], None]

STYLES: dict[str, Style] = {
    "quilt": quilt,
    "ripples": ripples,
    "stacks": stacks,
    "weave": weave,
    "bloom": bloom,
    "hills": hills,
    "flow": flow,
    "orbit": orbit,
    "sprout": sprout,
}


def split_style(words: str) -> tuple[str | None, str]:
    head, _, rest = words.partition(" ")
    if head in STYLES:
        return head, rest.strip()
    assert head not in STYLES, "the first word is not a style"
    return None, words


def style_for(words: str) -> str:
    style = Dice(f"style:{words}").pick(sorted(STYLES))
    assert style in STYLES, "the style is known"
    return style


def paint_art(style: str, words: str) -> tuple[bytes, str]:
    assert style in STYLES, "the style is known"
    dice = Dice(f"art:{style}:{words}")
    palette = pick_palette(dice)
    canvas = Canvas(SIZE, SIZE, palette.paper)
    STYLES[style](canvas, dice, palette)
    result = canvas.png()
    assert result, "the picture is painted"
    return result, palette.name
