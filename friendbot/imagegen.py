import asyncio
import contextlib
import io
import logging
import os
import random
import secrets
import shlex
from dataclasses import replace
from typing import TYPE_CHECKING, override

import discord
from discord.ext import commands

from friendbot import image_prompts, image_worker, messages, ui
from friendbot.ask_text import WAIT_EMOJI
from friendbot.personas import (
    DEFAULT_PERSONA,
    drawing_text,
    persona_of,
    requested_persona,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from friendbot.engagement import Turn


SKILL = image_prompts.SKILL
blocked = image_prompts.blocked
request_for = image_prompts.request_for

ImageError = image_worker.ImageError
Painter = image_worker.Painter
default_command = image_worker.default_command


log = logging.getLogger(__name__)
MAX_QUEUE = 4
FILENAME = "capy-drawing.png"


class BusyError(Exception):
    pass


class StableDiffusion(image_worker.ImageWorker):
    def __init__(self, command: list[str] | None = None) -> None:
        resolved = command or shlex.split(
            os.environ.get("IMAGE_COMMAND", shlex.join(default_command()))
        )
        super().__init__(resolved)


class Draw(commands.Cog):
    def __init__(
        self, painter: Painter | None = None, rng: random.Random | None = None
    ) -> None:
        super().__init__()
        self.painter: Painter = painter or StableDiffusion()
        self.rng = rng or secrets.SystemRandom()
        self.lock = asyncio.Lock()
        self.queued = 0
        self.turn: (
            Callable[
                [commands.Context[commands.Bot], list[tuple[bool, str]]],
                Awaitable[Turn | None],
            ]
            | None
        ) = None
        self.record: (
            Callable[[commands.Context[commands.Bot], discord.Message, Turn], None]
            | None
        ) = None
        assert self.queued == 0, "queue starts empty"

    @override
    async def cog_unload(self) -> None:
        assert self.queued >= 0, "queue count is not negative"
        await self.painter.close()

    async def picture(self, text: str, persona: str | None = None) -> bytes:
        assert self.queued >= 0, "queue count is not negative"
        if self.queued >= MAX_QUEUE:
            raise BusyError
        self.queued += 1
        assert self.queued <= MAX_QUEUE, "queue stays within its limit"
        try:
            async with self.lock:
                return await self.painter.paint(request_for(text, persona))
        finally:
            self.queued -= 1
            assert self.queued >= 0, "queue count is not negative"

    async def notice(
        self, ctx: commands.Context[commands.Bot], text: str, persona: str | None
    ) -> discord.Message:
        label = "" if persona is None else f"-# {persona_of(persona).label} · drawing\n"
        assert text, "a drawing notice explains the result"
        assert persona is None or persona_of(persona).label, "artist is identified"
        return await ctx.reply(
            view=ui.card(label + text, ui.CAPY), allowed_mentions=ui.NONE
        )

    async def post(
        self,
        ctx: commands.Context[commands.Bot],
        text: str,
        *,
        loud: bool,
        persona: str | None = None,
    ) -> discord.Message | None:
        assert 0 <= self.queued <= MAX_QUEUE, "queue count is in range"
        if blocked(text):
            return (
                await self.notice(ctx, self.rng.choice(messages.DRAW_BLOCKED), persona)
                if loud
                else None
            )
        waiting = self.lock.locked()
        if waiting:
            with contextlib.suppress(discord.HTTPException):
                await ctx.message.add_reaction(WAIT_EMOJI)
        try:
            async with ctx.typing():
                data = await self.picture(text, persona)
        except BusyError:
            return await self.notice(ctx, messages.DRAW_BUSY, persona) if loud else None
        except ImageError:
            log.exception("Image generation failed")
            return await self.notice(ctx, messages.DRAW_DOWN, persona) if loud else None
        finally:
            if waiting:
                with contextlib.suppress(discord.HTTPException):
                    await ctx.message.remove_reaction(WAIT_EMOJI, ctx.me)
        return await self.send_picture(ctx, data, persona)

    async def send_picture(
        self, ctx: commands.Context[commands.Bot], data: bytes, persona: str | None
    ) -> discord.Message | None:
        try:
            label = (
                "" if persona is None else f"-# {persona_of(persona).label} · drawing"
            )
            return await ctx.reply(
                view=ui.card(label, ui.CAPY, image=FILENAME),
                file=discord.File(io.BytesIO(data), filename=FILENAME),
                allowed_mentions=ui.NONE,
            )
        except discord.HTTPException:
            log.exception("Posting the drawing failed")
            return None

    async def skill(
        self,
        ctx: commands.Context[commands.Bot],
        text: str,
        persona: str | None = None,
    ) -> discord.Message | None:
        assert self.queued >= 0, "queue count is not negative"
        return await self.post(ctx, text, loud=True, persona=persona)

    @commands.command(help="Ask a named capybara to draw in their own style.")
    async def draw(
        self, ctx: commands.Context[commands.Bot], *, text: str = ""
    ) -> None:
        assert self.queued >= 0, "queue count is not negative"
        if not text.strip():
            await ui.show(ctx, ui.card(messages.DRAW_USAGE, ui.CAPY))
            return
        turn = await self.turn(ctx, [(False, text)]) if self.turn else None
        inherited = (
            turn.persona if turn is not None and turn.depth > 1 else DEFAULT_PERSONA
        )
        persona = requested_persona(text, drawing=True) or inherited
        subject = drawing_text(text, drawing=True)
        match = SKILL.match(subject)
        subject = match["text"] if match is not None else subject
        if not subject.strip():
            await ui.show(ctx, ui.card(messages.DRAW_USAGE, ui.CAPY))
            return
        sent = await self.post(ctx, subject, loud=True, persona=persona)
        if sent is not None and turn is not None and self.record is not None:
            self.record(ctx, sent, replace(turn, persona=persona, hook=False))

    async def quiet(
        self,
        ctx: commands.Context[commands.Bot],
        text: str,
        persona: str | None = None,
    ) -> None:
        assert self.queued >= 0, "queue count is not negative"
        _ = await self.post(ctx, text, loud=False, persona=persona)
