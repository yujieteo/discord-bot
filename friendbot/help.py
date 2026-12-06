import re
from collections.abc import Mapping
from typing import Any, override

from discord.ext import commands

from friendbot.ui import OTHER as OTHER_COLOUR
from friendbot.ui import Card, colour_of, show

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
        "quip",
        "wyr",
        "ducks",
        "four",
        "hanabi",
        "wordle",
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
        "choir",
        "translate",
        "skit",
        "super",
        "intro",
        "autotts",
        "filters",
        "gameshow",
        "queue",
        "pause",
        "stop",
        "join",
        "leave",
        "skip",
        "voice",
    ),
    "⚔️ Friends": ("aura", "auraboard", "review", "award", "unaward", "profile"),
}
OTHER = "💬 Other"
OVERVIEW = "📖 All commands"
FOOTER = (
    "-# Tip: Run `?menu` (or `/menu`) for clickable buttons, or type `/` for "
    "slash commands with pickers! Pick a topic below for full help."
)
SENTENCE = re.compile(r"(?<=[.!?])\s")
USAGE = re.compile(r":\s*\?.*$")


def summary(command: commands.Command[Any, ..., Any]) -> str:
    text = command.brief or (command.help or "").strip()
    first = SENTENCE.split(text, maxsplit=1)[0]
    return USAGE.sub(".", first).rstrip(".") + "."


def grouped(
    found: list[commands.Command[Any, ..., Any]],
) -> dict[str, list[commands.Command[Any, ..., Any]]]:
    by_name = {c.name: c for c in found}
    groups: dict[str, list[commands.Command[Any, ..., Any]]] = {}
    for topic, names in TOPICS.items():
        groups[topic] = [by_name.pop(n) for n in names if n in by_name]
    groups[OTHER] = sorted(by_name.values(), key=lambda c: c.name)
    return {t: items for t, items in groups.items() if items}


def overview(found: list[commands.Command[Any, ..., Any]], description: str) -> str:
    blocks = [description]
    for topic, items in grouped(found).items():
        lines = [f"`?{c.name}` {summary(c)}" for c in items]
        blocks.append("\n".join([f"**{topic}**", *lines]))
    blocks.append(FOOTER)
    return "\n\n".join(blocks)


def topic_page(topic: str, items: list[commands.Command[Any, ..., Any]]) -> str:
    return "\n\n".join([f"## {topic}", *map(detail, items)])


def help_card(found: list[commands.Command[Any, ..., Any]], description: str) -> Card:
    groups = grouped(found)
    pages = [overview(found, description)]
    pages += [topic_page(t, items) for t, items in groups.items()]
    colours = [OTHER_COLOUR, *(colour_of(items[0]) for items in groups.values())]
    return Card(
        pages,
        OTHER_COLOUR,
        topics=[OVERVIEW, *groups],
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
        view = Card([detail(command)], colour_of(command))
        await show(ctx, view, reply=False)
