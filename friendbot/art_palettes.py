from dataclasses import dataclass

from friendbot.canvas import Colour, Dice, rgb


@dataclass(frozen=True)
class Palette:
    name: str
    paper: Colour
    ink: Colour
    colours: tuple[Colour, ...]


def palette(name: str, paper: int, ink: int, *colours: int) -> Palette:
    made = Palette(name, rgb(paper), rgb(ink), tuple(rgb(c) for c in colours))
    assert len(made.colours) == len(colours), "one colour per value"
    assert made.name, "palette has a name"
    return made


PALETTES = (
    palette("hot spring", 0xF4E9D8, 0x3D405B, 0xE07A5F, 0xF2CC8F, 0x81B29A, 0x5B7C99),
    palette("orange peel", 0xFFF3E0, 0x4A2C17, 0xF28C28, 0xFFB703, 0xD9480F, 0x9C6644),
    palette("melon slice", 0xF7FFF2, 0x1B4332, 0xFF6B6B, 0x95D5B2, 0x2D6A4F, 0xFFD166),
    palette("duck pond", 0xE8F1F2, 0x13315C, 0x1B98E0, 0x247BA0, 0xF6AE2D, 0x86BBD8),
    palette("night towel", 0x14213D, 0xE5E5E5, 0xFCA311, 0x5C7AEA, 0xE63946, 0xA8DADC),
    palette("plum jam", 0xF8EDEB, 0x3C1642, 0x9D4EDD, 0xC77DFF, 0xFF8C42, 0x5A189A),
    palette("wet moss", 0xEDE6D6, 0x283618, 0x606C38, 0xDDA15E, 0xBC6C25, 0xA3B18A),
    palette("persimmon", 0xFDF0D5, 0x003049, 0xC1121F, 0xF77F00, 0x669BBC, 0x780000),
    palette("warm steam", 0xF1FAEE, 0x1D3557, 0xA8DADC, 0x457B9D, 0xE63946, 0xF4A261),
    palette("late snack", 0x0B132B, 0xF0EBD8, 0x3A506B, 0x5BC0BE, 0xFFD166, 0xEF476F),
    palette("old blanket", 0xFAF3DD, 0x5E503F, 0xC8553D, 0x588B8B, 0xFFD5C2, 0xF28F3B),
    palette("pond at dusk", 0x22223B, 0xF2E9E4, 0x4A4E69, 0x9A8C98, 0xC9ADA7, 0xF4A261),
)
MIN_COLOURS = 4


def pick_palette(dice: Dice) -> Palette:
    found = dice.pick(PALETTES)
    assert len(found.colours) >= MIN_COLOURS, "palette has enough colours"
    assert found.paper != found.ink, "ink shows on the paper"
    return found
