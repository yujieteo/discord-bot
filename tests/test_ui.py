import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import discord
import pytest
from discord.ext import commands

from friendbot import menus, ui
from friendbot.limits import ALL_BOTS, TEXACKERS
from friendbot.lint import lint_text
from tests.test_limits import OTHER, loaded_bot

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable


class Response:
    def __init__(self) -> None:
        super().__init__()
        self.done = False
        self.calls: list[tuple[str, object]] = []

    def is_done(self) -> bool:
        return self.done

    async def defer(self) -> None:
        self.done = True
        self.calls.append(("defer", None))

    async def edit_message(self, **kw: object) -> None:
        self.done = True
        self.calls.append(("edit", kw.get("view")))

    async def send_modal(self, modal: object) -> None:
        self.done = True
        self.calls.append(("modal", modal))


class Sent:
    def __init__(self, channel: int) -> None:
        super().__init__()
        self.channel = SimpleNamespace(id=channel, guild=SimpleNamespace(id=TEXACKERS))
        self.edits: list[object] = []

    async def edit(self, **kw: object) -> None:
        self.edits.append(kw.get("view"))


def interaction(
    channel: int, client: object = None, message: object = None
) -> tuple[discord.Interaction, Response]:
    response = Response()
    found = SimpleNamespace(
        channel=SimpleNamespace(id=channel, guild=SimpleNamespace(id=TEXACKERS)),
        response=response,
        client=client,
        message=message,
        user=SimpleNamespace(id=42, bot=False, display_name="presser"),
    )
    return cast("discord.Interaction", found), response


def run[T](make: "Callable[[], Awaitable[T]]") -> T:
    return asyncio.run(make())


def controls(view: ui.Card) -> list[discord.ui.Item[ui.Card]]:
    return [
        item
        for item in view.walk_children()
        if isinstance(item, discord.ui.Button | discord.ui.Select)
    ]


def labels(view: ui.Card) -> list[str]:
    return [str(i.label) for i in controls(view) if isinstance(i, discord.ui.Button)]


def render(chunk: list[str]) -> str:
    return "\n".join(["## Board", *(chunk or ["- none yet"])])


def test_pages_hold_ten_items_for_zero_one_and_many() -> None:
    async def make() -> list[ui.Card]:
        return [
            ui.paged(render, [f"- {n}" for n in range(k)], ui.OTHER) for k in (0, 1, 23)
        ]

    empty, one, many = run(make)
    assert empty.pages == ["## Board\n- none yet"]
    assert one.pages == ["## Board\n- 0"]
    assert controls(empty) == []
    assert controls(one) == []
    assert empty.timeout is None
    assert len(many.pages) == 3
    assert many.pages[2].endswith("- 22")
    assert many.footer() == "-# Page 1 of 3"
    nav = [i for i in controls(many) if isinstance(i, ui.PageButton)]
    assert [(b.label, b.disabled) for b in nav] == [("◀", True), ("▶", False)]


def test_page_buttons_turn_the_page_in_an_allowed_channel() -> None:
    async def make() -> tuple[ui.Card, Response]:
        view = ui.paged(render, [f"- {n}" for n in range(15)], ui.OTHER)
        found, response = interaction(ALL_BOTS)
        nxt = [i for i in controls(view) if isinstance(i, ui.PageButton)][1]
        assert await view.interaction_check(found)
        await nxt.callback(found)
        return view, response

    view, response = run(make)
    assert view.page == 1
    assert view.text.endswith("- 14")
    assert response.calls == [("edit", view)]
    nav = [i for i in controls(view) if isinstance(i, ui.PageButton)]
    assert [b.disabled for b in nav] == [False, True]


def test_components_do_nothing_in_a_blocked_channel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bot = loaded_bot(monkeypatch)
    ran: list[object] = []

    async def invoke(_: commands.Bot, ctx: object) -> None:
        ran.append(ctx)

    monkeypatch.setattr(commands.Bot, "invoke", invoke)

    async def make() -> Response:
        view = ui.paged(
            render,
            [f"- {n}" for n in range(15)],
            ui.OTHER,
            actions=[menus.PLAY, menus.GIVE],
            choices=[menus.sue(n) for n in range(15)],
        )
        found, response = interaction(OTHER, bot, Sent(OTHER))
        assert not await view.interaction_check(found)
        for item in controls(view):
            if isinstance(item, ui.PickMenu):
                item._values = ["0"]  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
            _ = await item.callback(found)
        await ui.Form(menus.GIVE).on_submit(found)
        return response

    assert run(make).calls == []
    assert ran == []


def test_a_button_runs_its_command_for_the_friend_who_pressed_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bot = loaded_bot(monkeypatch)
    ran: list[tuple[str, int, str]] = []

    async def invoke(_: commands.Bot, ctx: commands.Context[Any]) -> None:
        assert ctx.command is not None
        ran.append((ctx.command.name, ctx.author.id, ctx.message.content))

    monkeypatch.setattr(commands.Bot, "invoke", invoke)
    channel = SimpleNamespace(id=ALL_BOTS, guild=SimpleNamespace(id=TEXACKERS))
    card_message = SimpleNamespace(
        id=9,
        content="",
        channel=channel,
        guild=channel.guild,
        author=SimpleNamespace(id=1, bot=True),
        mentions=[],
        reference=None,
        _state=None,
    )

    async def make() -> Response:
        view = ui.card("x", ui.CAPY, actions=[menus.PLAY])
        found, response = interaction(ALL_BOTS, bot, card_message)
        button = controls(view)[0]
        await button.callback(found)
        return response

    assert run(make).calls == [("defer", None)]
    assert ran == [("play", 42, "?play")]
    assert card_message.author.id == 1


def test_a_form_adds_its_fields_to_the_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[str] = []

    async def fake_run(_: discord.Interaction, command: str) -> None:
        sent.append(command)

    monkeypatch.setattr(ui, "run", fake_run)

    async def make() -> Response:
        found, response = interaction(ALL_BOTS)
        button = controls(ui.card("x", ui.CAPY, actions=[menus.GIVE]))[0]
        await button.callback(found)
        form = cast("ui.Form", response.calls[0][1])
        for text, value in zip(form.inputs, (" a big watermelon ",), strict=True):
            text._value = value  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]
        await form.on_submit(found)
        return response

    assert run(make).calls[0][0] == "modal"
    assert sent == ["givecapy a big watermelon"]


def test_timeout_removes_the_controls_and_keeps_the_text() -> None:
    async def make() -> tuple[ui.Card, Sent, Sent]:
        view = ui.card("hello", ui.CAPY, actions=[menus.PLAY])
        allowed, blocked = Sent(ALL_BOTS), Sent(OTHER)
        view.message = cast("discord.Message", allowed)
        await view.on_timeout()
        other = ui.card("hello", ui.CAPY, actions=[menus.PLAY])
        other.message = cast("discord.Message", blocked)
        await other.on_timeout()
        return view, allowed, blocked

    view, allowed, blocked = run(make)
    assert view.timeout == ui.TIMEOUT
    assert controls(view) == []
    assert view.text == "hello"
    assert allowed.edits == [view]
    assert blocked.edits == []


def test_ask_reads_the_text_of_a_card() -> None:
    async def make() -> ui.Card:
        return ui.card("capy says hi", ui.CAPY, actions=[menus.PLAY])

    view = run(make)
    parts = [
        discord.components._component_factory(c)  # noqa: SLF001  # pyright: ignore[reportPrivateUsage, reportArgumentType]
        for c in view.to_components()
    ]
    parsed = cast("discord.Message", SimpleNamespace(content="", components=parts))
    assert ui.text_of(parsed) == "capy says hi"


def test_every_button_and_form_text_passes_goosemarklint() -> None:
    async def errors() -> list[str]:
        found: list[str] = []
        for text in menus.texts():
            report = await lint_text(text)
            assert report is not None
            found.extend(f"{text}: {f.rule}" for f in report.errors)
        return found

    assert asyncio.run(errors()) == []


def test_the_fullest_card_stays_inside_the_discord_limits() -> None:
    long = "x" * 400

    async def make() -> ui.Card:
        return ui.paged(
            render,
            [f"- {long}" for _ in range(30)],
            ui.CAPY,
            actions=[menus.GIVE, menus.PLAY, menus.WANTS, menus.MUSEUM, menus.DEFEND],
            choices=[
                ui.Action(long, "court", (ui.Field("Claim", long),)) for _ in range(30)
            ],
        )

    view = run(make)
    for page in range(len(view.pages)):
        view.page = page
        view.build()
        assert view.content_length() <= 4000
        assert view.total_children_count <= 40
        for item in controls(view):
            if isinstance(item, discord.ui.Button):
                assert len(str(item.label)) <= 80
            elif isinstance(item, ui.PickMenu):
                assert all(len(o.label) <= 100 for o in item.options)
