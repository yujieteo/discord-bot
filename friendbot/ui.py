import copy
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import discord
from discord.ext import commands

from friendbot.limits import can_post

CAPY = 0xC68E5A
MARKET = 0x2ECC71
BETS = 0x9B59B6
COURT = 0xF1C40F
FRIENDS = 0xE74C3C
OTHER = 0x5865F2
PAGE_ITEMS = 10
PAGE_TEXT = 3800
TIMEOUT = 300.0
ROW = 5
LABEL = 45
OPTION = 100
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


@dataclass(frozen=True)
class Board:
    head: str
    items: Sequence[str]
    empty: str
    tail: str = ""
    choices: Sequence[Action] = field(default_factory=list[Action])


def split_text(text: str, limit: int = PAGE_TEXT) -> list[str]:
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
    return pages


def board_pages(board: Board) -> tuple[list[str], list[list[Action]]]:
    items = list(board.items) or [board.empty]
    pages: list[str] = []
    picks: list[list[Action]] = []
    for start in range(0, len(items), PAGE_ITEMS):
        chunk = items[start : start + PAGE_ITEMS]
        text = "\n".join(p for p in (board.head, *chunk, board.tail) if p)
        pages.append(text[:PAGE_TEXT])
        picks.append(list(board.choices[start : start + PAGE_ITEMS]))
    return pages, picks


def text_of(message: discord.Message) -> str:
    if message.content:
        return message.content
    stack: list[Any] = list(message.components)
    while stack:
        part = stack.pop(0)
        if isinstance(part, discord.TextDisplay):
            return part.content
        stack[:0] = list(getattr(part, "children", []))
    return ""


async def run(interaction: discord.Interaction, command: str) -> None:
    source = interaction.message
    bot = interaction.client
    if not can_post(interaction.channel) or source is None:
        return
    if not isinstance(bot, commands.Bot):
        return
    if not interaction.response.is_done():
        await interaction.response.defer()
    message = copy.copy(source)
    message.author = interaction.user
    message.content = f"?{command}".strip()
    ctx = await bot.get_context(message)
    await bot.invoke(ctx)


class Form(discord.ui.Modal):
    def __init__(self, action: Action) -> None:
        super().__init__(title=action.label[:LABEL], timeout=TIMEOUT)
        self.command = action.command
        self.inputs = [
            discord.ui.TextInput(
                label=f.label[:LABEL],
                placeholder=f.hint[:OPTION] or None,
                style=discord.TextStyle.paragraph
                if f.long
                else discord.TextStyle.short,
            )
            for f in action.fields
        ]
        for text in self.inputs:
            self.add_item(text)

    async def on_submit(self, interaction: discord.Interaction) -> None:
        words = " ".join(" ".join(t.value.split()) for t in self.inputs)
        await run(interaction, f"{self.command} {words}")


async def start(interaction: discord.Interaction, action: Action) -> None:
    if not can_post(interaction.channel):
        return
    if action.fields:
        await interaction.response.send_modal(Form(action))
    else:
        await run(interaction, action.command)


class ActionButton(discord.ui.Button["Card"]):
    def __init__(self, action: Action) -> None:
        super().__init__(
            label=action.label[:OPTION], style=PRIMARY if action.main else SECONDARY
        )
        self.action = action

    async def callback(self, interaction: discord.Interaction) -> None:
        await start(interaction, self.action)


class PageButton(discord.ui.Button["Card"]):
    def __init__(self, step: int, *, disabled: bool) -> None:
        super().__init__(
            label="◀" if step < 0 else "▶", style=SECONDARY, disabled=disabled
        )
        self.step = step

    async def callback(self, interaction: discord.Interaction) -> None:
        if self.view is not None:
            await self.view.turn(interaction, self.view.page + self.step)


class PickMenu(discord.ui.Select["Card"]):
    def __init__(self, choices: Sequence[Action], placeholder: str) -> None:
        options = [
            discord.SelectOption(label=c.label[:OPTION], value=str(n))
            for n, c in enumerate(choices)
        ]
        super().__init__(placeholder=placeholder[:OPTION], options=options)
        self.choices = list(choices)

    async def callback(self, interaction: discord.Interaction) -> None:
        await start(interaction, self.choices[int(self.values[0])])


class TopicMenu(discord.ui.Select["Card"]):
    def __init__(self, topics: Sequence[str], page: int) -> None:
        options = [
            discord.SelectOption(label=t[:OPTION], value=str(n), default=n == page)
            for n, t in enumerate(topics)
        ]
        super().__init__(placeholder="Jump to a topic", options=options)

    async def callback(self, interaction: discord.Interaction) -> None:
        if self.view is not None:
            await self.view.turn(interaction, int(self.values[0]))


class Card(discord.ui.LayoutView):
    def __init__(  # noqa: PLR0913
        self,
        pages: Sequence[str],
        colour: int,
        *,
        hint: str = "",
        actions: Sequence[Action] = (),
        picks: Sequence[Sequence[Action]] = (),
        pick: str = "Pick one",
        topics: Sequence[str] = (),
        colours: Sequence[int] = (),
    ) -> None:
        live = bool(actions or len(pages) > 1 or any(picks))
        super().__init__(timeout=TIMEOUT if live else None)
        self.pages = list(pages) or [""]
        self.colour = colour
        self.colours = list(colours)
        self.hint = hint
        self.actions = list(actions)
        self.picks = [list(p) for p in picks]
        self.pick = pick
        self.topics = list(topics)
        self.page = 0
        self.closed = False
        self.message: discord.Message | None = None
        self.build()

    @property
    def text(self) -> str:
        return self.pages[self.page]

    def footer(self) -> str:
        parts = [self.hint] if self.hint else []
        if len(self.pages) > 1:
            parts.append(f"Page {self.page + 1} of {len(self.pages)}")
        return "-# " + " · ".join(parts) if parts else ""

    def rows(self) -> list[discord.ui.ActionRow["Card"]]:
        if self.closed:
            return []
        rows: list[discord.ui.ActionRow[Card]] = []
        if len(self.topics) > 1:
            rows.append(discord.ui.ActionRow(TopicMenu(self.topics, self.page)))
        choices = self.picks[self.page] if self.page < len(self.picks) else []
        if choices:
            rows.append(discord.ui.ActionRow(PickMenu(choices, self.pick)))
        buttons: list[discord.ui.Button[Card]] = []
        if len(self.pages) > 1:
            last = len(self.pages) - 1
            buttons.append(PageButton(-1, disabled=self.page == 0))
            buttons.append(PageButton(1, disabled=self.page == last))
        buttons.extend(ActionButton(a) for a in self.actions)
        rows.extend(
            discord.ui.ActionRow(*buttons[n : n + ROW])
            for n in range(0, len(buttons), ROW)
        )
        return rows

    def build(self) -> None:
        self.clear_items()
        colour = self.colour
        if self.page < len(self.colours):
            colour = self.colours[self.page]
        parts: list[discord.ui.Item[Card]] = [discord.ui.TextDisplay(self.text)]
        footer = self.footer()
        if footer:
            parts.append(discord.ui.TextDisplay(footer))
        controls = self.rows()
        if controls:
            parts.append(discord.ui.Separator(visible=False))
            parts.extend(controls)
        self.add_item(discord.ui.Container(*parts, accent_colour=colour))

    async def interaction_check(self, interaction: discord.Interaction, /) -> bool:
        return can_post(interaction.channel)

    async def turn(self, interaction: discord.Interaction, page: int) -> None:
        if not can_post(interaction.channel):
            return
        self.page = max(0, min(page, len(self.pages) - 1))
        self.build()
        await interaction.response.edit_message(view=self, allowed_mentions=NONE)

    async def on_timeout(self) -> None:
        self.closed = True
        self.build()
        message = self.message
        if message is None or not can_post(message.channel):
            return
        try:
            await message.edit(view=self, allowed_mentions=NONE)
        except discord.HTTPException:
            return


def card(  # noqa: PLR0913
    text: str,
    colour: int,
    *,
    hint: str = "",
    actions: Sequence[Action] = (),
    board: Board | None = None,
    pick: str = "Pick one",
) -> Card:
    if board is None:
        return Card(split_text(text), colour, hint=hint, actions=actions)
    pages, picks = board_pages(board)
    return Card(pages, colour, hint=hint, actions=actions, picks=picks, pick=pick)


async def show(ctx: commands.Context[Any], view: Card, *, reply: bool = True) -> None:
    if reply:
        view.message = await ctx.reply(view=view, allowed_mentions=NONE)
    else:
        view.message = await ctx.send(view=view, allowed_mentions=NONE)
