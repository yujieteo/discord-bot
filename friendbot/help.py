import re
from collections.abc import Mapping
from typing import Any, override

from discord.ext import commands

from friendbot.ui import OTHER as OTHER_COLOUR
from friendbot.ui import Card, colour_of, show

TOPICS: dict[str, tuple[str, ...]] = {
    "🦫 Capy": (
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
    "⚔️ Friends": ("aura", "auraboard", "review", "award", "unaward", "profile"),
}
OTHER = "💬 Other"
OVERVIEW = "📖 All commands"
FOOTER = "-# Pick a topic below for the full help, or type `?help <command>`."
SENTENCE = re.compile(r"(?<=[.!?])\s")
USAGE = re.compile(r":\s*\?.*$")


def summary(command: commands.Command[Any, ..., Any]) -> str:
    text = command.brief or (command.help or "").strip()
    first = SENTENCE.split(text, maxsplit=1)[0]
    result = USAGE.sub(".", first).rstrip(".") + "."
    assert result.endswith("."), "summary ends with a full stop"
    assert len(result) >= 1, "summary has text"
    return result


def grouped(
    found: list[commands.Command[Any, ..., Any]],
) -> dict[str, list[commands.Command[Any, ..., Any]]]:
    by_name = {c.name: c for c in found}
    groups: dict[str, list[commands.Command[Any, ..., Any]]] = {}
    for topic, names in TOPICS.items():
        groups[topic] = [by_name.pop(n) for n in names if n in by_name]
    groups[OTHER] = sorted(by_name.values(), key=lambda c: c.name)
    result = {t: items for t, items in groups.items() if items}
    assert all(result.values()), "no empty groups"
    assert len(result) <= len(TOPICS) + 1, "groups come from topics"
    return result


def overview(found: list[commands.Command[Any, ..., Any]], description: str) -> str:
    blocks = [description]
    for topic, items in grouped(found).items():
        lines = [f"`?{c.name}` {summary(c)}" for c in items]
        blocks.append("\n".join([f"**{topic}**", *lines]))
    blocks.append(FOOTER)
    assert blocks[0] == description, "description comes first"
    assert blocks[-1] == FOOTER, "footer comes last"
    return "\n\n".join(blocks)


def topic_page(topic: str, items: list[commands.Command[Any, ..., Any]]) -> str:
    result = "\n\n".join([f"## {topic}", *map(detail, items)])
    assert result.startswith(f"## {topic}"), "page starts with the topic"
    assert result.count("\n\n") >= len(items), "one block per command"
    return result


def help_card(found: list[commands.Command[Any, ..., Any]], description: str) -> Card:
    groups = grouped(found)
    pages = [overview(found, description)]
    pages += [topic_page(t, items) for t, items in groups.items()]
    colours = [OTHER_COLOUR, *(colour_of(items[0]) for items in groups.values())]
    assert len(colours) == len(groups) + 1, "one colour per topic"
    assert len(pages) == len(groups) + 1, "one page per topic"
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
    result = "\n".join(line for line in lines if line)
    assert result.startswith("`?"), "detail starts with usage"
    assert command.qualified_name in result, "detail names the command"
    return result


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
        assert len(found) <= sum(len(cs) for cs in mapping.values()), (
            "found is a subset"
        )
        await show(ctx, help_card(found, ctx.bot.description), reply=False)

    @override
    async def send_command_help(self, command: commands.Command[Any, ..., Any]) -> None:
        ctx = self.context
        assert command.qualified_name, "command has a name"
        assert detail(command), "detail has text"
        view = Card([detail(command)], colour_of(command))
        await show(ctx, view, reply=False)
