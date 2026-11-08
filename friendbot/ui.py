import copy
from collections.abc import Callable, Sequence
from typing import Any, NotRequired, TypedDict, Unpack, override

import discord
from discord.ext import commands

from friendbot import ui_parts
from friendbot.limits import can_post

BUTTON = ui_parts.BUTTON
CAPY = ui_parts.CAPY
COLOURS = ui_parts.COLOURS
COURT = ui_parts.COURT
FRIENDS = ui_parts.FRIENDS
LABEL = ui_parts.LABEL
MIN_PAGED_COUNT = ui_parts.MIN_PAGED_COUNT
NONE = ui_parts.NONE
OPTION = ui_parts.OPTION
OTHER = ui_parts.OTHER
PAGE_ITEMS = ui_parts.PAGE_ITEMS
PAGE_TEXT = ui_parts.PAGE_TEXT
PRIMARY = ui_parts.PRIMARY
ROW = ui_parts.ROW
SECONDARY = ui_parts.SECONDARY
TIMEOUT = ui_parts.TIMEOUT
PagedOptions = ui_parts.PagedOptions
Action = ui_parts.Action
Field = ui_parts.Field
chunks = ui_parts.chunks
colour_of = ui_parts.colour_of
split_text = ui_parts.split_text
text_of = ui_parts.text_of


async def run(interaction: discord.Interaction, command: str) -> None:
    assert TIMEOUT > 0, "timeout positive"
    assert ROW > 0, "row positive"
    source = interaction.message
    bot = interaction.client
    if not can_post(interaction.channel) or source is None:
        return
    if not isinstance(bot, commands.Bot):
        return
    if not interaction.response.is_done():
        _ = await interaction.response.defer()
    message = copy.copy(source)
    message.author = interaction.user
    message.content = f"?{command}".strip()
    ctx = await bot.get_context(message)
    await bot.invoke(ctx)


class Form(discord.ui.Modal):
    def __init__(self, action: Action) -> None:
        assert LABEL <= BUTTON, "label fits button"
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
            _ = self.add_item(text)
        assert len(self.inputs) == len(action.fields), "one input per field"

    @override
    async def on_submit(self, interaction: discord.Interaction) -> None:
        words = " ".join(" ".join(t.value.split()) for t in self.inputs)
        assert "\n" not in words, "words on one line"
        assert OPTION > 0, "option positive"
        await run(interaction, f"{self.command} {words}")


async def start(interaction: discord.Interaction, action: Action) -> None:
    assert LABEL > 0, "label positive"
    assert len(action.fields) >= 0, "fields counted"
    if not can_post(interaction.channel):
        return
    if action.fields:
        _ = await interaction.response.send_modal(Form(action))
    else:
        await run(interaction, action.command)


class ActionButton(discord.ui.Button["Card"]):
    def __init__(self, action: Action) -> None:
        super().__init__(
            label=action.label[:BUTTON], style=PRIMARY if action.main else SECONDARY
        )
        self.action = action
        assert len(self.label or "") <= BUTTON, "label within limit"
        assert self.action is action, "action stored"

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        assert BUTTON > 0, "button positive"
        assert len(self.action.command) >= 0, "command measured"
        await start(interaction, self.action)


class PageButton(discord.ui.Button["Card"]):
    def __init__(self, step: int, *, disabled: bool) -> None:
        super().__init__(
            label="◀" if step < 0 else "▶", style=SECONDARY, disabled=disabled
        )
        self.step = step
        assert self.step == step, "step stored"
        assert self.label in {"◀", "▶"}, "arrow label"

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        assert self.step != 0, "step moves"
        assert abs(self.step) == 1, "step is one page"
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
        assert len(options) == len(self.choices), "option per choice"
        assert len(placeholder[:OPTION]) <= OPTION, "placeholder within limit"

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        assert OPTION > 0, "option positive"
        assert len(self.choices) >= 0, "choices counted"
        await start(interaction, self.choices[int(self.values[0])])


class TopicMenu(discord.ui.Select["Card"]):
    def __init__(self, topics: Sequence[str], page: int) -> None:
        options = [
            discord.SelectOption(label=t[:OPTION], value=str(n), default=n == page)
            for n, t in enumerate(topics)
        ]
        assert len(options) == len(topics), "option per topic"
        assert page >= 0, "page non-negative"
        super().__init__(placeholder="Jump to a topic", options=options)

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        assert OPTION > 0, "option positive"
        assert len(self.options) >= 0, "options counted"
        if self.view is not None:
            await self.view.turn(interaction, int(self.values[0]))


class CardOptions(TypedDict):
    actions: NotRequired[Sequence[Action]]
    picks: NotRequired[Sequence[Sequence[Action]]]
    pick: NotRequired[str]
    topics: NotRequired[Sequence[str]]
    colours: NotRequired[Sequence[int]]
    image: NotRequired[str]


class Card(discord.ui.LayoutView):
    def __init__(
        self,
        pages: Sequence[str],
        colour: int,
        **options: Unpack[CardOptions],
    ) -> None:
        actions = options.get("actions", ())
        picks = options.get("picks", ())
        pick = options.get("pick", "Pick one")
        topics = options.get("topics", ())
        colours = options.get("colours", ())
        image = options.get("image", "")
        assert colour >= 0, "colour non-negative"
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
        assert self.pages, "at least one page"
        assert self.page == 0, "starts on first page"
        self.build()

    @property
    def text(self) -> str:
        shown = self.pages[self.page]
        assert 0 <= self.page < len(self.pages), "page in range"
        assert len(shown) >= 0, "text measured"
        return shown

    def footer(self) -> str:
        assert 0 <= self.page < len(self.pages), "page in range"
        if len(self.pages) < MIN_PAGED_COUNT:
            return ""
        line = f"-# Page {self.page + 1} of {len(self.pages)}"
        assert line.startswith("-# "), "footer is small text"
        return line

    def rows(self) -> list[discord.ui.ActionRow["Card"]]:
        assert 0 <= self.page < len(self.pages), "page in range"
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
        assert len(rows) <= len(self.topics) + len(self.picks) + len(buttons), (
            "rows bounded"
        )
        return rows

    def build(self) -> None:
        assert 0 <= self.page < len(self.pages), "page in range"
        _ = self.clear_items()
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
        assert parts, "container has content"
        assert colour >= 0, "colour non-negative"
        _ = self.add_item(discord.ui.Container(*parts, accent_colour=colour))

    @override
    async def interaction_check(self, interaction: discord.Interaction, /) -> bool:
        allowed = can_post(interaction.channel)
        assert bool(allowed) is allowed, "boolean verdict"
        assert TIMEOUT > 0, "timeout positive"
        return allowed

    async def turn(self, interaction: discord.Interaction, page: int) -> None:
        if not can_post(interaction.channel):
            return
        self.page = max(0, min(page, len(self.pages) - 1))
        assert 0 <= self.page < len(self.pages), "page clamped"
        assert self.pages, "pages present"
        self.build()
        _ = await interaction.response.edit_message(view=self, allowed_mentions=NONE)

    @override
    async def on_timeout(self) -> None:
        assert TIMEOUT > 0, "timeout positive"
        self.closed = True
        assert self.closed, "closed set"
        self.build()
        message = self.message
        if message is None or not can_post(message.channel):
            return
        try:
            _ = await message.edit(view=self, allowed_mentions=NONE)
        except discord.HTTPException:
            return


def card(
    text: str, colour: int, *, actions: Sequence[Action] = (), image: str = ""
) -> Card:
    assert colour >= 0, "colour non-negative"
    made = Card(split_text(text), colour, actions=actions, image=image)
    assert made.pages, "card has pages"
    return made


def paged(
    render: Callable[[list[str]], str],
    items: Sequence[str],
    colour: int,
    **options: Unpack[PagedOptions],
) -> Card:
    actions = options.get("actions", ())
    choices = options.get("choices", ())
    pick = options.get("pick", "Pick one")
    assert colour >= 0, "colour non-negative"
    groups = chunks(choices) if choices else []
    pages: list[str] = []
    picks: list[list[Action]] = []
    for n, chunk in enumerate(chunks(items)):
        parts = split_text(render(chunk))
        pages += parts
        picks += [groups[n] if n < len(groups) else []] * len(parts)
    assert len(picks) == len(pages), "pick row per page"
    return Card(pages, colour, actions=actions, picks=picks, pick=pick)


def frames(
    texts: Sequence[str], colour: int, actions: Sequence[Action] = ()
) -> list[Card]:
    last = len(texts) - 1
    assert colour >= 0, "colour non-negative"
    built = [
        card(t, colour, actions=actions if n == last else ())
        for n, t in enumerate(texts)
    ]
    assert len(built) == len(texts), "card per text"
    return built


async def show(ctx: commands.Context[Any], view: Card, *, reply: bool = True) -> None:
    assert view.pages, "view has pages"
    assert 0 <= view.page < len(view.pages), "page in range"
    if reply:
        view.message = await ctx.reply(view=view, allowed_mentions=NONE)
    else:
        view.message = await ctx.send(view=view, allowed_mentions=NONE)
