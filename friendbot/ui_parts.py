from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, NotRequired, TypedDict

import discord
from discord.ext import commands

CAPY = 0xC68E5A


COURT = 0xF1C40F


FRIENDS = 0xE74C3C


OTHER = 0x5865F2


ART = 0x2A9D8F


COLOURS = {
    "Capy": CAPY,
    "Ask": CAPY,
    "Draw": CAPY,
    "Court": COURT,
    "Fortune": CAPY,
    "Execute": CAPY,
    "Quips": FRIENDS,
    "Party": FRIENDS,
    "Aura": FRIENDS,
    "Review": FRIENDS,
    "Awards": FRIENDS,
    "Profiles": FRIENDS,
    "Art": ART,
    "Arcade": FRIENDS,
    "Tabletop": FRIENDS,
}


PAGE_ITEMS = 10


PAGE_TEXT = 3800


TIMEOUT = 300.0


ROW = 5


LABEL = 45


BUTTON = 80


OPTION = 100


MIN_PAGED_COUNT = 2


NONE = discord.AllowedMentions.none()


PRIMARY = discord.ButtonStyle.primary


SECONDARY = discord.ButtonStyle.secondary


@dataclass(frozen=True)
class Field:
    label: str
    hint: str = ""
    long: bool = False


@dataclass(frozen=True)
class Action:
    label: str
    command: str
    fields: tuple[Field, ...] = ()
    main: bool = False


def split_text(text: str, limit: int = PAGE_TEXT) -> list[str]:
    assert limit > 0, "limit positive"
    pages: list[str] = []
    page: list[str] = []
    size = 0
    for line in text.splitlines():
        if page and size + len(line) + 1 > limit:
            pages.append("\n".join(page))
            page, size = [], 0
        page.append(line[:limit])
        size += len(line[:limit]) + 1
    pages.append("\n".join(page))
    assert all(len(p) <= limit for p in pages), "page within limit"
    assert pages, "at least one page"
    return pages


def chunks[T](items: Sequence[T], size: int = PAGE_ITEMS) -> list[list[T]]:
    assert size > 0, "size positive"
    found = [list(items[n : n + size]) for n in range(0, len(items), size)]
    assert all(len(c) <= size for c in found), "chunk within size"
    return found or [[]]


def text_of(message: discord.Message) -> str:
    if message.content:
        return message.content
    stack: list[Any] = list(message.components)
    while stack:
        part = stack.pop(0)
        if isinstance(part, discord.TextDisplay):
            return part.content
        stack[:0] = list(getattr(part, "children", []))
    assert not stack, "stack drained"
    return ""


def colour_of(command: commands.Command[Any, ..., Any] | None) -> int:
    cog = None if command is None else command.cog_name
    found = COLOURS.get(cog or "", OTHER)
    assert found in {*COLOURS.values(), OTHER}, "known colour"
    assert found >= 0, "colour non-negative"
    return found


class PagedOptions(TypedDict):
    actions: NotRequired[Sequence[Action]]
    choices: NotRequired[Sequence[Action]]
    pick: NotRequired[str]
