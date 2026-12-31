import asyncio
import contextlib
import io
import logging
import os
import random
import re
import secrets
import shlex
from dataclasses import replace
from typing import TYPE_CHECKING, override

import discord
from discord.ext import commands

from friendbot import config, image_prompts, image_worker, messages, ui
from friendbot.ask_text import WAIT_EMOJI
from friendbot.gemini_api import DEFAULT_FALLBACK_IMAGE_MODEL, GeminiApi
from friendbot.gemini_live import (
    GeminiConfigError,
    GeminiLiveError,
    GeminiQuotaError,
)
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
clean_enhanced_prompt = image_prompts.clean_enhanced_prompt

ImageError = image_worker.ImageError
Painter = image_worker.Painter
default_command = image_worker.default_command


log = logging.getLogger(__name__)
MAX_QUEUE = 4
FILENAME = "capy-drawing.png"
CJK_SEPS = "\uff0c\uff1a"
LEADING_CJK_SEP = re.compile(
    rf"^(\s*(?:(?:hey|hi|hello)\s+)?[A-Za-z ]+?)\s*[{CJK_SEPS}]\s*",
    re.IGNORECASE,
)
EMPTY_PERSONA_ADDRESS = re.compile(
    r"^\s*(?:(?:hey|hi|hello)\s+)?[A-Za-z ]+?\s*[:,]\s*$",
    re.IGNORECASE,
)


def _normalize_persona_sep(text: str) -> str:
    return LEADING_CJK_SEP.sub(r"\1, ", text, count=1)


def _draw_actions(*, use_super: bool) -> tuple[ui.Action, ...]:
    prefix = "super ?draw" if use_super else "draw"
    return (
        ui.Action(
            "🎨 Draw (Grandpa)",
            prefix,
            (ui.Field("What to draw", "a cozy red lighthouse", long=True),),
            main=True,
        ),
        ui.Action(
            "🔧 Pip Sketch",
            f"{prefix} Pip,",
            (ui.Field("What to draw", "a steam-powered teapot", long=True),),
        ),
        ui.Action(
            "🌿 Mabel Watercolor",
            f"{prefix} Mabel,",
            (ui.Field("What to draw", "pressed autumn leaves", long=True),),
        ),
        ui.Action(
            "🖍️ Pebble Fingerpaint",
            f"{prefix} Pebble,",
            (ui.Field("What to draw", "a sunny yellow duck", long=True),),
        ),
        ui.Action(
            "📋 Karen Diagram",
            f"{prefix} Karen,",
            (ui.Field("What to draw", "a wobbly cafe chair", long=True),),
        ),
    )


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
        self,
        painter: Painter | None = None,
        rng: random.Random | None = None,
        *,
        gemini: GeminiApi | None = None,
    ) -> None:
        super().__init__()
        self.painter: Painter = painter or StableDiffusion()
        self.rng = rng or secrets.SystemRandom()
        self.gemini = gemini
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
        self.super_default: Callable[[commands.Context[commands.Bot]], bool] | None = (
            None
        )

    @override
    async def cog_unload(self) -> None:
        await self.painter.close()

    async def _gemini_picture(self, prompt: str, *, allow_default: bool) -> bytes:
        if self.gemini is None or not self.gemini.available():
            msg = "Gemini image backend requires GEMINI_API_KEY"
            raise ImageError(msg)
        try:
            if self.gemini.image_model:
                return await self.gemini.generate_image(prompt)
            if not allow_default:
                msg = "No Gemini image model configured"
                raise ImageError(msg)
            return await self.gemini.generate_image(
                prompt, model=DEFAULT_FALLBACK_IMAGE_MODEL
            )
        except (GeminiConfigError, GeminiQuotaError, GeminiLiveError) as exc:
            msg = f"Gemini image generation failed: {exc}"
            raise ImageError(msg) from exc

    def _prefer_gemini_auto(self) -> bool:
        return (
            isinstance(self.painter, StableDiffusion)
            and not image_worker.local_sd_configured()
            and self.gemini is not None
            and self.gemini.available()
        )

    async def picture(self, text: str, persona: str | None = None) -> bytes:
        backend = config.image_backend()
        if backend == "off":
            msg = "Image generation is disabled via IMAGE_BACKEND=off"
            raise ImageError(msg)
        prompt = request_for(text, persona)
        if backend == "gemini":
            return await self._gemini_picture(prompt, allow_default=True)
        if backend == "auto" and self._prefer_gemini_auto():
            return await self._gemini_picture(prompt, allow_default=True)
        if self.queued >= MAX_QUEUE:
            raise BusyError
        self.queued += 1
        try:
            async with self.lock:
                return await self.painter.paint(prompt)
        except ImageError:
            if (
                backend == "auto"
                and self.gemini is not None
                and self.gemini.available()
                and (
                    bool(self.gemini.image_model)
                    or (
                        isinstance(self.painter, StableDiffusion)
                        and not image_worker.local_sd_configured()
                    )
                )
            ):
                log.warning(
                    "Local image worker failed; falling back to Gemini image gen",
                    exc_info=True,
                )
                return await self._gemini_picture(
                    prompt, allow_default=not bool(self.gemini.image_model)
                )
            raise
        finally:
            self.queued -= 1

    async def _enhance_super_prompt(
        self, text: str, persona: str | None, base_prompt: str
    ) -> tuple[str, bool]:
        if self.gemini is None:
            return base_prompt, False
        chosen = None if persona is None else persona_of(persona)
        style = image_prompts.STYLE if chosen is None else chosen.drawing
        appearance = (
            chosen.appearance
            if chosen is not None and image_prompts.SELF_PORTRAIT.search(text)
            else ""
        )
        try:
            enhanced = await self.gemini.enhance_draw_prompt(
                text, style, appearance=appearance
            )
            cleaned = clean_enhanced_prompt(enhanced) if enhanced else ""
            if cleaned and not blocked(cleaned):
                return cleaned, True
        except (GeminiConfigError, GeminiQuotaError, GeminiLiveError):
            log.warning(
                "Gemini draw prompt enhancement failed; using local prompt",
                exc_info=True,
            )
        return base_prompt, False

    async def _try_gemini_auto_image(self, base_prompt: str) -> bytes | None:
        if self.gemini is None:
            return None
        try:
            if self.gemini.image_model:
                return await self.gemini.generate_image(base_prompt)
            return await self.gemini.generate_image(
                base_prompt, model=DEFAULT_FALLBACK_IMAGE_MODEL
            )
        except (GeminiConfigError, GeminiQuotaError, GeminiLiveError):
            log.warning(
                "Gemini image generation failed; falling back to local SD",
                exc_info=True,
            )
            return None

    async def picture_super(
        self, text: str, persona: str | None = None
    ) -> tuple[bytes, bool]:
        backend = config.image_backend()
        if backend == "off":
            msg = "Image generation is disabled via IMAGE_BACKEND=off"
            raise ImageError(msg)
        base_prompt = request_for(text, persona)
        if backend == "gemini":
            return await self._gemini_picture(base_prompt, allow_default=True), True
        if self.gemini is None or not self.gemini.available():
            return await self.picture(text, persona), False
        if backend == "auto" and (
            self.gemini.image_model or self._prefer_gemini_auto()
        ):
            gemini_img = await self._try_gemini_auto_image(base_prompt)
            if gemini_img is not None:
                return gemini_img, True
        prompt, enhanced_ok = await self._enhance_super_prompt(
            text, persona, base_prompt
        )
        if self.queued >= MAX_QUEUE:
            raise BusyError
        self.queued += 1
        try:
            async with self.lock:
                if enhanced_ok and isinstance(self.painter, image_worker.ImageWorker):
                    data = await self.painter.paint_super(prompt)
                else:
                    data = await self.painter.paint(prompt)
                return data, enhanced_ok
        finally:
            self.queued -= 1

    async def notice(
        self, ctx: commands.Context[commands.Bot], text: str, persona: str | None
    ) -> discord.Message | None:
        label = "" if persona is None else f"-# {persona_of(persona).label} · drawing\n"
        try:
            return await ctx.reply(
                view=ui.card(label + text, ui.CAPY), allowed_mentions=ui.NONE
            )
        except discord.HTTPException:
            log.warning("Sending drawing notice failed", exc_info=True)
            return None

    async def post(
        self,
        ctx: commands.Context[commands.Bot],
        text: str,
        *,
        loud: bool,
        persona: str | None = None,
        use_super: bool = False,
    ) -> discord.Message | None:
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
        used_super = False
        try:
            async with ctx.typing():
                if use_super:
                    data, used_super = await self.picture_super(text, persona)
                else:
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
        return await self.send_picture(
            ctx,
            data,
            persona,
            used_super=used_super,
            super_fallback=use_super and not used_super,
        )

    async def send_picture(
        self,
        ctx: commands.Context[commands.Bot],
        data: bytes,
        persona: str | None,
        *,
        used_super: bool = False,
        super_fallback: bool = False,
    ) -> discord.Message | None:
        try:
            if persona is None:
                if used_super:
                    label = "-# ✨ super drawing"
                elif super_fallback:
                    label = "-# local drawing (super unavailable)"
                else:
                    label = ""
            elif used_super:
                label = f"-# ✨ {persona_of(persona).label} · drawing"
            elif super_fallback:
                label = (
                    f"-# {persona_of(persona).label} · local drawing "
                    "(super unavailable)"
                )
            else:
                label = f"-# {persona_of(persona).label} · drawing"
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
        return await self.post(ctx, text, loud=True, persona=persona)

    async def super_skill(
        self,
        ctx: commands.Context[commands.Bot],
        text: str,
        persona: str | None = None,
    ) -> discord.Message | None:
        return await self.post(ctx, text, loud=True, persona=persona, use_super=True)

    @commands.command(help="Ask a named capybara to draw in their own style.")
    async def draw(
        self, ctx: commands.Context[commands.Bot], *, text: str = ""
    ) -> None:
        use_super = self.super_default(ctx) if self.super_default is not None else False
        await self.run_draw(ctx, text=text, use_super=use_super)

    async def super_draw(
        self, ctx: commands.Context[commands.Bot], text: str = ""
    ) -> None:
        await self.run_draw(ctx, text=text, use_super=True)

    async def run_draw(
        self,
        ctx: commands.Context[commands.Bot],
        *,
        text: str = "",
        use_super: bool = False,
    ) -> None:
        if not text.strip():
            try:
                await ui.show(
                    ctx,
                    ui.card(
                        messages.DRAW_USAGE,
                        ui.CAPY,
                        actions=_draw_actions(use_super=use_super),
                    ),
                )
            except discord.HTTPException:
                log.warning("Could not send draw usage card", exc_info=True)
            return
        normalized = _normalize_persona_sep(text)
        if (
            EMPTY_PERSONA_ADDRESS.fullmatch(normalized) is not None
            and requested_persona(f"{normalized} x", drawing=True) is not None
        ):
            try:
                await ui.show(
                    ctx,
                    ui.card(
                        messages.DRAW_USAGE,
                        ui.CAPY,
                        actions=_draw_actions(use_super=use_super),
                    ),
                )
            except discord.HTTPException:
                log.warning("Could not send draw usage card", exc_info=True)
            return
        turn = await self.turn(ctx, [(False, normalized)]) if self.turn else None
        inherited = (
            turn.persona if turn is not None and turn.depth > 1 else DEFAULT_PERSONA
        )
        persona = requested_persona(normalized, drawing=True) or inherited
        subject = drawing_text(normalized, drawing=True)
        match = SKILL.match(subject)
        subject = match["text"] if match is not None else subject
        if not subject.strip():
            try:
                await ui.show(
                    ctx,
                    ui.card(
                        messages.DRAW_USAGE,
                        ui.CAPY,
                        actions=_draw_actions(use_super=use_super),
                    ),
                )
            except discord.HTTPException:
                log.warning("Could not send draw usage card", exc_info=True)
            return
        sent = await self.post(
            ctx, subject, loud=True, persona=persona, use_super=use_super
        )
        if sent is not None and turn is not None and self.record is not None:
            self.record(ctx, sent, replace(turn, persona=persona, hook=False))

    async def quiet(
        self,
        ctx: commands.Context[commands.Bot],
        text: str,
        persona: str | None = None,
    ) -> None:
        await self.post(ctx, text, loud=False, persona=persona)

    async def super_quiet(
        self,
        ctx: commands.Context[commands.Bot],
        text: str,
        persona: str | None = None,
    ) -> None:
        await self.post(ctx, text, loud=False, persona=persona, use_super=True)
