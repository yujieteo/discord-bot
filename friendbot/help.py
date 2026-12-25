import re
from collections.abc import Mapping
from typing import Any, override

from discord.ext import commands

from friendbot.ui import OTHER as OTHER_COLOUR
from friendbot.ui import Card, card, colour_of, show, split_text

PAGE_LIMIT = 3500
MAX_TOPICS = 25

TOPICS: dict[str, tuple[str, ...]] = {
    "🦫 Capy": (
        "menu",
        "capy",
        "ask",
        "capys",
        "draw",
        "capyproject",
        "givecapy",
        "play",
        "wants",
        "museum",
        "remix",
        "execute",
        "tidy",
    ),
    "🔮 Fortunes": ("fortune", "tarot", "oracle", "horoscope", "weather", "bond"),
    "🎨 Art": (
        "art",
        "sky",
        "capysona",
        "seal",
        "flag",
        "flowers",
        "palette",
        "maze",
    ),
    "🎲 Games": (
        "adventure",
        "quip",
        "priorities",
        "wyr",
        "ducks",
        "four",
        "hanabi",
        "cryptic",
        "mathgame",
        "samsara",
        "capywordle",
        "wordle",
        "wordle_analyse",
        "nibble",
        "splash",
        "pond",
        "spin",
        "scratch",
        "pop",
        "roll",
        "flip",
        "choose",
    ),
    "⚖️ Court": ("court", "defend", "jury"),
    "🔊 Voice": (
        "tts",
        "sing",
        "parody",
        "choir",
        "translate",
        "skit",
        "super",
        "intro",
        "autotts",
        "filters",
        "gameshow",
        "stage",
        "karaoke",
        "playlist",
        "queue",
        "loop",
        "shuffle",
        "pause",
        "stop",
        "join",
        "leave",
        "skip",
        "voice",
    ),
    "⚔️ Friends": ("aura", "auraboard", "review", "award", "unaward", "profile"),
    "📎 Clips": ("c", "clip"),
    "🔍 Search": ("s", "tex", "typst", "debug"),
}
OTHER = "💬 Other"
OVERVIEW = "📖 All commands"
FOOTER = (
    "-# Tip: Run `?menu` (or `/menu`) for clickable buttons, or type `/` for "
    "slash commands with pickers! Pick a topic below for full help."
)
SENTENCE = re.compile(r"(?<=[.!?])\s")
USAGE = re.compile(r":\s*`?\?.*$")


def summary(command: commands.Command[Any, ..., Any]) -> str:
    text = command.brief or (command.help or "").strip()
    first = SENTENCE.split(text, maxsplit=1)[0].splitlines()[0]
    cleaned = USAGE.sub(".", first).rstrip(".")
    return cleaned + "."


def grouped(
    found: list[commands.Command[Any, ..., Any]],
) -> dict[str, list[commands.Command[Any, ..., Any]]]:
    by_name = {c.name: c for c in found}
    groups: dict[str, list[commands.Command[Any, ..., Any]]] = {}
    for topic, names in TOPICS.items():
        groups[topic] = [by_name.pop(n) for n in names if n in by_name]
    groups[OTHER] = sorted(by_name.values(), key=lambda c: c.name)
    return {t: items for t, items in groups.items() if items}


def _pack_blocks(
    blocks: list[str],
    *,
    header: str = "",
    footer: str = "",
    repeat_header: bool = False,
    limit: int = PAGE_LIMIT,
) -> list[str]:
    """Pack text blocks into pages strictly under ``limit`` characters."""
    pages: list[str] = []
    current: list[str] = []

    def page_prefix(first_page: bool) -> str:
        if header and (first_page or repeat_header):
            return header
        return ""

    def render(items: list[str], first_page: bool) -> str:
        parts = [p for p in (page_prefix(first_page), *items, footer) if p]
        return "\n\n".join(parts)

    def flush() -> None:
        if current:
            pages.append(render(current, not pages))
            current.clear()

    for block in blocks:
        if not block:
            continue
        candidate = render([*current, block], not pages)
        if len(candidate) <= limit:
            current.append(block)
            continue
        flush()
        # Try placing the whole block on a fresh page first.
        single = render([block], not pages)
        if len(single) <= limit:
            current.append(block)
            continue
        # Block itself is too large for one page — split cleanly on line boundaries.
        prefix = page_prefix(not pages)
        overhead = (len(prefix) + 2 if prefix else 0) + (
            len(footer) + 2 if footer else 0
        )
        chunk_limit = max(200, limit - overhead)
        for chunk in split_text(block, chunk_limit):
            if chunk:
                pages.append(render([chunk], not pages))

    flush()
    if not pages:
        fallback = render([], True) or "No commands available."
        pages.extend(split_text(fallback, limit))
    return pages


def overview(found: list[commands.Command[Any, ..., Any]], description: str) -> str:
    blocks = [description]
    for topic, items in grouped(found).items():
        lines = [f"`?{c.name}` {summary(c)}" for c in items]
        blocks.append("\n".join([f"**{topic}**", *lines]))
    blocks.append(FOOTER)
    return "\n\n".join(blocks)


def overview_pages(
    groups: Mapping[str, list[commands.Command[Any, ..., Any]]],
    description: str,
    *,
    limit: int = PAGE_LIMIT,
) -> list[str]:
    blocks = [
        "\n".join([f"**{topic}**", *(f"`?{c.name}` {summary(c)}" for c in items)])
        for topic, items in groups.items()
    ]
    return _pack_blocks(
        blocks,
        header=description.strip(),
        footer=FOOTER,
        repeat_header=False,
        limit=limit,
    )


def topic_page(topic: str, items: list[commands.Command[Any, ..., Any]]) -> str:
    return "\n\n".join([f"## {topic}", *map(detail, items)])


def topic_pages(
    topic: str,
    items: list[commands.Command[Any, ..., Any]],
    *,
    limit: int = PAGE_LIMIT,
) -> list[str]:
    return _pack_blocks(
        [detail(c) for c in items],
        header=f"## {topic}",
        repeat_header=True,
        limit=limit,
    )


def _numbered_labels(base: str, count: int) -> list[str]:
    if count <= 1:
        return [base]
    return [f"{base} ({idx}/{count})" for idx in range(1, count + 1)]


def help_card(
    found: list[commands.Command[Any, ..., Any]],
    description: str,
    *,
    limit: int = PAGE_LIMIT,
) -> Card:
    groups = grouped(found)
    pages: list[str] = []
    topic_labels: list[str] = []
    colours: list[int] = []

    ov = overview_pages(groups, description, limit=limit)
    pages.extend(ov)
    topic_labels.extend(_numbered_labels(OVERVIEW, len(ov)))
    colours.extend([OTHER_COLOUR] * len(ov))

    for topic, items in groups.items():
        tp = topic_pages(topic, items, limit=limit)
        col = colour_of(items[0])
        pages.extend(tp)
        topic_labels.extend(_numbered_labels(topic, len(tp)))
        colours.extend([col] * len(tp))

    topics = topic_labels if len(topic_labels) <= MAX_TOPICS else ()
    return Card(
        pages,
        OTHER_COLOUR,
        topics=topics,
        colours=colours,
    )


def detail(command: commands.Command[Any, ..., Any]) -> str:
    usage = f"?{command.qualified_name} {command.signature}".rstrip()
    names = ", ".join(f"`?{a}`" for a in command.aliases)
    lines = [f"`{usage}`", (command.help or "").strip()]
    if names:
        lines.append(f"Also: {names}")
    return "\n".join(line for line in lines if line)


class Help(commands.HelpCommand):
    def __init__(self) -> None:
        super().__init__(command_attrs={"help": "Show the commands, or one command."})

    @override
    async def send_bot_help(
        self,
        mapping: Mapping[commands.Cog | None, list[commands.Command[Any, ..., Any]]],
    ) -> None:
        ctx = self.context
        found = await self.filter_commands(
            [c for cs in mapping.values() for c in cs], sort=True
        )
        await show(ctx, help_card(found, ctx.bot.description), reply=False)

    @override
    async def send_command_help(self, command: commands.Command[Any, ..., Any]) -> None:
        ctx = self.context
        view = card(detail(command), colour_of(command))
        await show(ctx, view, reply=False)
