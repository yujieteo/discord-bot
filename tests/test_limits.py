import ast
import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest
from discord.ext import commands, tasks

from friendbot import limits
from friendbot.app import FriendBot
from friendbot.capy import Capy
from friendbot.ipo import news_channel
from friendbot.limits import ALL_BOTS, CAPYSLOP_ONLY, TEXACKERS, can_post
from friendbot.storage import Store

if TYPE_CHECKING:
    import random

    import discord

    from friendbot.ask import Ask
    from friendbot.ipo import Ipos
    from friendbot.predict import Predict

OTHER = 5


def channel(guild: int | None, number: int) -> SimpleNamespace:
    return SimpleNamespace(
        id=number, guild=None if guild is None else SimpleNamespace(id=guild)
    )


def test_texackers_allows_only_two_channels_and_other_servers_stay_open() -> None:
    assert can_post(channel(TEXACKERS, CAPYSLOP_ONLY))
    assert can_post(channel(TEXACKERS, ALL_BOTS))
    assert not can_post(channel(TEXACKERS, OTHER))
    assert can_post(channel(OTHER, OTHER))
    assert can_post(channel(None, OTHER))


def test_bot_hides_blocked_channels_and_skips_their_commands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bot = FriendBot(Store(":memory:"))
    found = {n: channel(TEXACKERS, n) for n in (CAPYSLOP_ONLY, OTHER)}

    def get_channel(_: commands.Bot, number: int) -> SimpleNamespace:
        return found[number]

    ran: list[int] = []

    async def process(_: commands.Bot, message: SimpleNamespace) -> None:
        ran.append(message.channel.id)

    monkeypatch.setattr(commands.Bot, "get_channel", get_channel)
    monkeypatch.setattr(commands.Bot, "process_commands", process)
    assert bot.get_channel(CAPYSLOP_ONLY) is found[CAPYSLOP_ONLY]
    assert bot.get_channel(OTHER) is None
    for number in (CAPYSLOP_ONLY, OTHER):
        message = SimpleNamespace(channel=found[number])
        asyncio.run(bot.process_commands(cast("discord.Message", message)))
    assert ran == [CAPYSLOP_ONLY]


def test_news_skips_blocked_system_channel() -> None:
    store = Store(":memory:")

    def get_channel(_: int) -> None:
        return None

    def guild(system: SimpleNamespace) -> "discord.Guild":
        return cast(
            "discord.Guild",
            SimpleNamespace(
                id=TEXACKERS, get_channel=get_channel, system_channel=system
            ),
        )

    blocked = channel(TEXACKERS, OTHER)
    open_channel = channel(TEXACKERS, ALL_BOTS)
    assert news_channel(store, guild(blocked)) is None
    assert news_channel(store, guild(open_channel)) is open_channel


def test_capy_stays_silent_in_blocked_channel() -> None:
    class Rng:
        def random(self) -> float:
            raise AssertionError

    ask = SimpleNamespace(lock=asyncio.Lock())
    cog = Capy(
        cast("commands.Bot", SimpleNamespace()),
        Store(":memory:"),
        cast("random.Random", Rng()),
        cast("Ask", ask),
    )
    message = SimpleNamespace(
        guild=SimpleNamespace(id=TEXACKERS),
        author=SimpleNamespace(bot=False, display_name="a"),
        content="hello",
        channel=channel(TEXACKERS, OTHER),
    )
    asyncio.run(cog.on_message(cast("discord.Message", message)))


def test_channel_limit_is_exactly_two_texackers_channels() -> None:
    pinned = {846677253290983444: frozenset({1567345080560259213, 963345689008541726})}
    assert pinned == limits.ALLOWED_CHANNELS


class Spy:
    def __init__(self, guild: int, number: int) -> None:
        self.id = number
        self.guild = SimpleNamespace(id=guild)
        self.sent: list[object] = []

    async def send(self, *args: object, **_: object) -> None:
        self.sent.append(args)


def loaded_bot(monkeypatch: pytest.MonkeyPatch) -> FriendBot:
    async def no_sync(*_: object, **__: object) -> list[object]:
        return []

    def no_start(*_: object, **__: object) -> None:
        return None

    monkeypatch.setattr(tasks.Loop, "start", no_start)
    monkeypatch.setattr(FriendBot, "user", SimpleNamespace(id=1))
    bot = FriendBot(Store(":memory:"))
    monkeypatch.setattr(bot.tree, "sync", no_sync)
    asyncio.run(bot.setup_hook())
    return bot


def test_every_prefix_command_is_silent_in_a_blocked_channel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bot = loaded_bot(monkeypatch)
    names = sorted({c.qualified_name for c in bot.walk_commands()})
    assert len(names) > 20
    ran: list[str] = []

    async def invoke(_: commands.Bot, ctx: commands.Context[commands.Bot]) -> None:
        assert ctx.command is not None
        ran.append(ctx.command.qualified_name)

    monkeypatch.setattr(commands.Bot, "invoke", invoke)
    listeners = bot.extra_events.get("on_message", [])
    for number in (OTHER, ALL_BOTS):
        spy = Spy(TEXACKERS, number)
        for name in names:
            message = SimpleNamespace(
                id=1,
                content=f"?{name}",
                channel=spy,
                guild=spy.guild,
                author=SimpleNamespace(id=2, bot=False, display_name="a"),
                mentions=[],
                reference=None,
                _state=None,
            )
            for handle in [bot.on_message, *listeners]:
                asyncio.run(handle(cast("discord.Message", message)))
        assert spy.sent == []
        assert ran == ([] if number == OTHER else names)


POSTS = {"send", "reply", "send_message", "edit_message", "send_modal"}
GATES = {"can_post", "news_channel", "get_channel"}


def root(node: ast.expr) -> str:
    while isinstance(node, ast.Attribute | ast.Call | ast.Subscript):
        node = node.func if isinstance(node, ast.Call) else node.value
    return node.id if isinstance(node, ast.Name) else ""


def called(function: ast.AST) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(function):
        if isinstance(node, ast.Call):
            target = node.func
            if isinstance(target, ast.Attribute):
                found.add(target.attr)
            elif isinstance(target, ast.Name):
                found.add(target.id)
    return found


def test_every_post_outside_a_command_goes_through_the_channel_limit() -> None:
    package = Path(__file__).resolve().parent.parent / "friendbot"
    ungated: list[str] = []
    for path in sorted(package.glob("*.py")):
        tree = ast.parse(path.read_text())
        for function in ast.walk(tree):
            if not isinstance(function, ast.AsyncFunctionDef):
                continue
            posts = [
                n
                for n in ast.walk(function)
                if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr in POSTS
                and root(n.func.value) != "ctx"
            ]
            if posts and not called(function) & GATES:
                ungated.append(f"{path.name}:{function.name}")
    assert ungated == []


def test_scheduled_posts_skip_blocked_channels(monkeypatch: pytest.MonkeyPatch) -> None:
    bot = loaded_bot(monkeypatch)
    spy = Spy(TEXACKERS, OTHER)

    def lookup(*_: object) -> Spy:
        return spy

    monkeypatch.setattr(commands.Bot, "get_channel", lookup)
    guild = SimpleNamespace(id=TEXACKERS, get_channel=lookup, system_channel=spy)
    asyncio.run(cast("Capy", bot.get_cog("Capy")).post(OTHER, "hello"))
    asyncio.run(cast("Predict", bot.get_cog("Predict")).post(OTHER, "hello"))
    found = cast("discord.Guild", guild)
    asyncio.run(cast("Ipos", bot.get_cog("Ipos")).post(found, "hello"))
    assert spy.sent == []
