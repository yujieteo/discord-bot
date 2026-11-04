import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from discord.ext import commands

from friendbot import app, messages
from friendbot.app import FriendBot
from friendbot.help import OVERVIEW, help_card
from friendbot.limits import ALL_BOTS, TEXACKERS
from friendbot.lint import lint_text
from friendbot.storage import Store
from friendbot.ui import Card
from tests.said import said
from tests.test_limits import Spy, loaded_bot

if TYPE_CHECKING:
    import discord


def all_commands() -> list[commands.Command[Any, ..., Any]]:
    found: list[commands.Command[Any, ..., Any]] = []
    for name in dir(app):
        cog = getattr(app, name)
        if isinstance(cog, type) and issubclass(cog, commands.Cog):
            for command in cog.__cog_commands__:
                found.append(command)
                if isinstance(command, commands.Group):
                    found.extend(command.walk_commands())
    return found


def test_every_command_has_help() -> None:
    found = all_commands()
    names = {c.qualified_name for c in found}
    assert {"givecapy", "play", "wants", "capy", "ask", "about", "museum"} <= names
    assert {"aura", "auraboard"} <= names
    assert {"buy", "sell", "portfolio", "market", "kalshi", "bet", "bets"} <= names
    assert {"short", "cover", "bid"} <= names
    assert {"markets", "trade", "propose", "evidence"} <= names
    assert [c.qualified_name for c in found if not c.help] == []


def test_help_says_csd_is_play_money() -> None:
    bot = app.FriendBot(Store(":memory:"))
    assert bot.description == messages.BOT_DESCRIPTION
    assert messages.PLAY_MONEY in bot.description


def rendered_help(
    monkeypatch: pytest.MonkeyPatch, words: str = ""
) -> tuple[FriendBot, list[str]]:
    bot = loaded_bot(monkeypatch)
    spy = Spy(TEXACKERS, ALL_BOTS)
    sent: list[str] = []

    async def send(
        _: commands.Context[Any], text: str | None = None, **kw: object
    ) -> None:
        sent.append(said(text, kw.get("view")))

    monkeypatch.setattr(commands.Context, "send", send)
    message = SimpleNamespace(
        id=1,
        content=f"?help {words}".rstrip(),
        channel=spy,
        guild=spy.guild,
        author=SimpleNamespace(id=2, bot=False, display_name="a"),
        mentions=[],
        reference=None,
        attachments=[],
        _state=None,
    )
    asyncio.run(bot.process_commands(cast("discord.Message", message)))
    return bot, sent


def test_help_lists_every_command_in_one_short_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bot, sent = rendered_help(monkeypatch)
    assert len(sent) == 1
    text = sent[0]
    names = {c.qualified_name for c in bot.walk_commands()}
    assert len(names) > 20
    assert [n for n in names if f"`?{n}`" not in text] == []
    assert len(text) <= 2000


def test_help_for_one_command_keeps_the_full_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bot, sent = rendered_help(monkeypatch, "givecapy")
    command = bot.get_command("givecapy")
    assert command is not None
    assert command.help
    assert sent == [f"`?givecapy [gift]`\n{command.help}"]


def test_help_passes_goosemarklint(monkeypatch: pytest.MonkeyPatch) -> None:
    _, overview = rendered_help(monkeypatch)
    _, one = rendered_help(monkeypatch, "bet")

    async def errors(text: str) -> list[str]:
        report = await lint_text(text)
        assert report is not None
        return [f"{f.rule}: {f.message}" for f in report.errors]

    for text in [*overview, *one]:
        assert asyncio.run(errors(text)) == []


def test_help_card_pages_through_each_topic_with_full_help(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bot = loaded_bot(monkeypatch)
    found = [c for c in bot.walk_commands() if not c.hidden]

    async def make() -> Card:
        return help_card(found, bot.description)

    view = asyncio.run(make())
    assert view.topics[0] == OVERVIEW
    assert len(view.pages) == len(view.topics) > 2
    market = view.pages[view.topics.index("📈 Market")]
    command = bot.get_command("buy")
    assert command is not None
    assert command.help
    assert command.help in market

    async def errors(text: str) -> list[str]:
        report = await lint_text(text)
        assert report is not None
        return [f"{f.rule}: {f.message}" for f in report.errors]

    assert [e for page in view.pages for e in asyncio.run(errors(page))] == []
