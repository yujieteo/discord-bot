import re
from collections.abc import Mapping
from typing import Any

from discord.ext import commands

TOPICS: dict[str, tuple[str, ...]] = {
    "🦫 Capy": ("capy", "givecapy", "play", "wants", "museum"),
    "📈 Market": (
        "market",
        "buy",
        "sell",
        "short",
        "cover",
        "bid",
        "portfolio",
        "forbes",
    ),
    "🎲 Bets": ("kalshi", "bet", "bets", "markets", "trade", "propose", "evidence"),
    "⚖️ Court": ("court", "defend"),
    "⚔️ Friends": ("duel", "aura", "auraboard", "award", "unaward", "profile"),
}
OTHER = "💬 Other"
FOOTER = "Type `?help <command>` to see the full help for one command."
SENTENCE = re.compile(r"(?<=[.!?])\s")
USAGE = re.compile(r":\s*\?.*$")


def summary(command: commands.Command[Any, ..., Any]) -> str:
    text = command.brief or (command.help or "").strip()
    first = SENTENCE.split(text, maxsplit=1)[0]
    return USAGE.sub(".", first).rstrip(".") + "."


def overview(found: list[commands.Command[Any, ..., Any]], description: str) -> str:
    by_name = {c.name: c for c in found}
    groups: dict[str, list[commands.Command[Any, ..., Any]]] = {}
    for topic, names in TOPICS.items():
        groups[topic] = [by_name.pop(n) for n in names if n in by_name]
    groups[OTHER] = sorted(by_name.values(), key=lambda c: c.name)
    blocks = [description]
    for topic, items in groups.items():
        if items:
            lines = [f"`?{c.name}` {summary(c)}" for c in items]
            blocks.append("\n".join([f"**{topic}**", *lines]))
    blocks.append(FOOTER)
    return "\n\n".join(blocks)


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

    async def send_bot_help(
        self,
        mapping: Mapping[commands.Cog | None, list[commands.Command[Any, ..., Any]]],
    ) -> None:
        ctx = self.context
        found = await self.filter_commands(
            [c for cs in mapping.values() for c in cs], sort=True
        )
        await ctx.send(overview(found, ctx.bot.description))

    async def send_command_help(self, command: commands.Command[Any, ..., Any]) -> None:
        ctx = self.context
        await ctx.send(detail(command))
