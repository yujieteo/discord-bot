import asyncio
import random
import unittest
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast
from unittest.mock import patch

from discord.ext import commands

from friendbot import execute, ui
from friendbot.execute_text import (
    AFTERMATH,
    DEFAULT_NAME,
    METHODS,
    VERDICTS,
    frame_texts,
)

if TYPE_CHECKING:
    import discord

type Ctx = commands.Context[commands.Bot]
type Handler = Callable[..., Awaitable[None]]


@dataclass
class Person:
    display_name: str


@dataclass
class Post:
    author: Person


@dataclass
class SentMessage:
    edits: list[ui.Card] = field(default_factory=list[ui.Card])

    async def edit(self, *, view: ui.Card, **_kwargs: object) -> None:
        self.edits.append(view)
        await asyncio.sleep(0)


@dataclass
class FakeContext:
    message: object = None


async def no_sleep(_seconds: float) -> None:
    await asyncio.sleep(0)


async def run(
    capybara: Person | None, parent: Post | None, name: str = ""
) -> list[str]:
    shown: list[ui.Card] = []
    sent = SentMessage()

    async def show(_ctx: object, view: ui.Card, **_kwargs: object) -> None:
        view.message = cast("discord.Message", cast("object", sent))
        shown.append(view)
        await asyncio.sleep(0)

    async def parent_of(_message: object) -> Post | None:
        await asyncio.sleep(0)
        return parent

    cog = execute.Execute(random.Random(0), no_sleep)
    ctx = cast("Ctx", cast("object", FakeContext()))
    handler = cast("Handler", cast("object", execute.Execute.execute.callback))
    with (
        patch.object(ui, "show", show),
        patch.object(execute, "parent_of", parent_of),
    ):
        await handler(cog, ctx, capybara, name=name)
    assert len(shown) == 1
    return ["\n".join(view.pages) for view in [*shown, *sent.edits]]


class FrameTests(unittest.TestCase):
    def test_frames_build_up_to_the_aftermath(self) -> None:
        frames = frame_texts("Pip", VERDICTS[0], METHODS[0], AFTERMATH[0])
        assert len(frames) == 3
        assert frames[1].startswith(frames[0])
        assert frames[2].startswith(frames[1])
        assert frames[2].endswith(AFTERMATH[0])

    def test_every_line_names_the_capybara(self) -> None:
        for line in (*VERDICTS, *METHODS):
            assert "**{name}**" in line, line


class ExecuteCommandTests(unittest.IsolatedAsyncioTestCase):
    async def test_without_a_target_removes_the_default(self) -> None:
        frames = await run(None, None)
        assert len(frames) == 3
        assert f"**{DEFAULT_NAME}**" in frames[-1]

    async def test_typed_name_is_removed(self) -> None:
        frames = await run(None, Post(Person("Mabel")), "  capybara  ")
        assert "**capybara**" in frames[-1]
        assert "Mabel" not in frames[-1]

    async def test_long_name_is_cut(self) -> None:
        frames = await run(None, None, "a" * 100)
        assert "a" * 41 not in frames[-1]

    async def test_named_friend_is_removed(self) -> None:
        frames = await run(Person("Pip"), None)
        assert len(frames) == 3
        assert all("**Pip**" in frame for frame in frames)
        assert frames[-1].split("\n")[-1] in AFTERMATH

    async def test_replied_message_author_is_removed(self) -> None:
        frames = await run(None, Post(Person("Mabel")))
        assert "**Mabel**" in frames[-1]

    async def test_name_markdown_is_escaped(self) -> None:
        frames = await run(Person("*capy*"), None)
        assert "**\\*capy\\***" in frames[-1]


if __name__ == "__main__":
    _ = unittest.main()
