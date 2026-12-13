import contextlib
import copy
from collections.abc import Callable, Sequence
from typing import Any, NotRequired, TypedDict, Unpack, override

import discord
from discord.ext import commands

from friendbot import ui_parts
from friendbot.channel_governor import ChannelGovernor
from friendbot.limits import can_post

ART = ui_parts.ART
BUTTON = ui_parts.BUTTON
CAPY = ui_parts.CAPY
COURT = ui_parts.COURT
FRIENDS = ui_parts.FRIENDS
LABEL = ui_parts.LABEL
MIN_PAGED_COUNT = ui_parts.MIN_PAGED_COUNT
NONE = ui_parts.NONE
OPTION = ui_parts.OPTION
OTHER = ui_parts.OTHER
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
    source = interaction.message
    bot = interaction.client
    if not can_post(interaction.channel) or source is None:
        return
    if not isinstance(bot, commands.Bot):
        return
    if not interaction.response.is_done():
        try:
            await interaction.response.defer()
        except discord.NotFound:
            return
        except discord.HTTPException:
            return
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

    @override
    async def on_submit(self, interaction: discord.Interaction) -> None:
        words = " ".join(" ".join(t.value.split()) for t in self.inputs)
        await run(interaction, f"{self.command} {words}")


async def start(interaction: discord.Interaction, action: Action) -> None:
    if not can_post(interaction.channel):
        return
    if action.fields:
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.send_modal(Form(action))
    else:
        await run(interaction, action.command)


class ActionButton(discord.ui.Button["Card"]):
    def __init__(self, action: Action) -> None:
        super().__init__(
            label=action.label[:BUTTON], style=PRIMARY if action.main else SECONDARY
        )
        self.action = action

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        await start(interaction, self.action)


class PageButton(discord.ui.Button["Card"]):
    def __init__(self, step: int, *, disabled: bool) -> None:
        super().__init__(
            label="◀" if step < 0 else "▶", style=SECONDARY, disabled=disabled
        )
        self.step = step

    @override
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

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        await start(interaction, self.choices[int(self.values[0])])


class TopicMenu(discord.ui.Select["Card"]):
    def __init__(self, topics: Sequence[str], page: int) -> None:
        options = [
            discord.SelectOption(label=t[:OPTION], value=str(n), default=n == page)
            for n, t in enumerate(topics)
        ]
        super().__init__(placeholder="Jump to a topic", options=options)

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        if self.view is not None:
            await self.view.turn(interaction, int(self.values[0]))


class CardOptions(TypedDict):
    actions: NotRequired[Sequence[Action]]
    page_actions: NotRequired[Sequence[Sequence[Action]]]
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
        page_actions = options.get("page_actions", ())
        picks = options.get("picks", ())
        pick = options.get("pick", "Pick one")
        topics = options.get("topics", ())
        colours = options.get("colours", ())
        image = options.get("image", "")
        live = bool(actions or any(page_actions) or len(pages) > 1 or any(picks))
        super().__init__(timeout=TIMEOUT if live else None)
        self.pages = list(pages) or [""]
        self.colour = colour
        self.colours = list(colours)
        self.actions = list(actions)
        self.page_actions = [list(a) for a in page_actions]
        self.picks = [list(p) for p in picks]
        self.pick = pick
        self.topics = list(topics)
        self.image = image
        self.page = 0
        self.closed = False
        self.message: discord.Message | None = None
        self._governor: ChannelGovernor | None = None
        self.build()

    @property
    def text(self) -> str:
        return self.pages[self.page]

    def footer(self) -> str:
        if len(self.pages) < MIN_PAGED_COUNT:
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
        page_btns = (
            self.page_actions[self.page]
            if self.page < len(self.page_actions)
            else self.actions
        )
        buttons.extend(ActionButton(a) for a in page_btns)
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
            body = self.text or " "
            if len(body) > 4000:
                body = body[:3999].rstrip() + "…"
            parts.append(discord.ui.TextDisplay(body))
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

    @override
    async def interaction_check(self, interaction: discord.Interaction, /) -> bool:
        return can_post(interaction.channel)

    async def turn(self, interaction: discord.Interaction, page: int) -> None:
        if not can_post(interaction.channel):
            return
        self.page = max(0, min(page, len(self.pages) - 1))
        self.build()
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.edit_message(view=self, allowed_mentions=NONE)

    @override
    async def on_timeout(self) -> None:
        self.closed = True
        self.build()
        message = self.message
        gov = self._governor
        if message is None or not can_post(message.channel):
            if gov is not None and message is not None:
                gov.release_lease(message.id)
            return
        with contextlib.suppress(discord.HTTPException):
            await message.edit(view=self, allowed_mentions=NONE)
        if gov is not None:
            gov.release_lease(message.id)


def card(
    text: str, colour: int, *, actions: Sequence[Action] = (), image: str = ""
) -> Card:
    return Card(split_text(text), colour, actions=actions, image=image)


def paged(
    render: Callable[[list[str]], str],
    items: Sequence[str],
    colour: int,
    **options: Unpack[PagedOptions],
) -> Card:
    actions = options.get("actions", ())
    choices = options.get("choices", ())
    pick = options.get("pick", "Pick one")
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


async def show(
    ctx: commands.Context[Any],
    view: Card,
    *,
    reply: bool = True,
    file: discord.File | None = None,
) -> None:
    kwargs: dict[str, Any] = {"view": view, "allowed_mentions": NONE}
    if file is not None:
        kwargs["file"] = file
    sent: discord.Message | None = None
    if reply:
        try:
            sent = await ctx.reply(**kwargs)
        except discord.HTTPException:
            sent = None
    if sent is None:
        sent = await ctx.send(**kwargs)
    view.message = sent
    gov = getattr(getattr(ctx, "bot", None), "governor", None)
    if isinstance(gov, ChannelGovernor) and sent is not None:
        slot_key = getattr(ctx, "_capy_slot_key", None)
        leased = view.timeout is not None and not view.closed
        if gov.track_bot_message(sent, leased=leased, slot_key=slot_key):
            view._governor = gov


async def close(view: Card) -> None:
    view.stop()
    await view.on_timeout()
