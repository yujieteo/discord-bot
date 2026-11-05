import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import discord
from discord.ext import commands

from friendbot.limits import can_post

CAPY = 0xC68E5A
COURT = 0xF1C40F
FRIENDS = 0xE74C3C
OTHER = 0x5865F2
COLOURS = {
    "Capy": CAPY,
    "Ask": CAPY,
    "Court": COURT,
    "Aura": FRIENDS,
    "Awards": FRIENDS,
    "Profiles": FRIENDS,
}
PAGE_ITEMS = 10
PAGE_TEXT = 3800
TIMEOUT = 300.0
ROW = 5
LABEL = 45
BUTTON = 80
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


def chunks[T](items: Sequence[T], size: int = PAGE_ITEMS) -> list[list[T]]:
    found = [list(items[n : n + size]) for n in range(0, len(items), size)]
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
        self.inputs: list[discord.ui.TextInput[Form]] = [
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
            label=action.label[:BUTTON], style=PRIMARY if action.main else SECONDARY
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
        actions: Sequence[Action] = (),
        picks: Sequence[Sequence[Action]] = (),
        pick: str = "Pick one",
        topics: Sequence[str] = (),
        colours: Sequence[int] = (),
        image: str = "",
    ) -> None:
        live = bool(actions or len(pages) > 1 or any(picks))
        super().__init__(timeout=TIMEOUT if live else None)
        self.pages = list(pages) or [""]
        self.colour = colour
        self.colours = list(colours)
        self.actions = list(actions)
        self.picks = [list(p) for p in picks]
        self.pick = pick
        self.topics = list(topics)
        self.image = image
        self.page = 0
        self.closed = False
        self.message: discord.Message | None = None
        self.build()

    @property
    def text(self) -> str:
        return self.pages[self.page]

    def footer(self) -> str:
        if len(self.pages) < 2:  # noqa: PLR2004
            return ""
        return f"-# Page {self.page + 1} of {len(self.pages)}"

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
        parts: list[discord.ui.Item[Card]] = []
        if self.text or not self.image:
            parts.append(discord.ui.TextDisplay(self.text))
        if self.image:
            gallery: discord.ui.MediaGallery[Card] = discord.ui.MediaGallery(
                discord.MediaGalleryItem(f"attachment://{self.image}")
            )
            parts.append(gallery)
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


def colour_of(command: commands.Command[Any, ..., Any] | None) -> int:
    cog = None if command is None else command.cog_name
    return COLOURS.get(cog or "", OTHER)


def card(
    text: str, colour: int, *, actions: Sequence[Action] = (), image: str = ""
) -> Card:
    return Card(split_text(text), colour, actions=actions, image=image)


def paged(  # noqa: PLR0913
    render: Callable[[list[str]], str],
    items: Sequence[str],
    colour: int,
    *,
    actions: Sequence[Action] = (),
    choices: Sequence[Action] = (),
    pick: str = "Pick one",
) -> Card:
    groups = chunks(choices) if choices else []
    pages: list[str] = []
    picks: list[list[Action]] = []
    for n, chunk in enumerate(chunks(items)):
        parts = split_text(render(chunk))
        pages += parts
        picks += [groups[n] if n < len(groups) else []] * len(parts)
    return Card(pages, colour, actions=actions, picks=picks, pick=pick)


def frames(
    texts: Sequence[str], colour: int, actions: Sequence[Action] = ()
) -> list[Card]:
    last = len(texts) - 1
    return [
        card(t, colour, actions=actions if n == last else ())
        for n, t in enumerate(texts)
    ]


async def show(ctx: commands.Context[Any], view: Card, *, reply: bool = True) -> None:
    if reply:
        view.message = await ctx.reply(view=view, allowed_mentions=NONE)
    else:
        view.message = await ctx.send(view=view, allowed_mentions=NONE)
