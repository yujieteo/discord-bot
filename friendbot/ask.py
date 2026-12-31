import contextlib
import logging
import random
import secrets
import time
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

import discord
from discord.ext import commands

from friendbot import ask_history, ask_text, ui
from friendbot.ask_client import AskClient
from friendbot.ask_errors import LlmError
from friendbot.continuity import memory_for, project_context
from friendbot.discord_md import count_words
from friendbot.engagement import (
    Turn,
    first_wording,
    hook_allowed,
    plan_turn,
    prompt_wording,
)
from friendbot.gemini_api import GeminiApi, ImageInput, extract_images
from friendbot.gemini_live import GeminiLive
from friendbot.imagegen import SKILL
from friendbot.limits import can_use_super
from friendbot.messages import ASLEEP_REPLY, EMPTY_REPLY
from friendbot.personas import (
    DEFAULT_PERSONA,
    PERSONAS,
    drawing_text,
    persona_choices,
    persona_of,
    pick_persona,
    requested_persona,
)
from friendbot.speech import Clip, Speech, names_in, speech_parts
from friendbot.storage import Store

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable


parent_of = ask_history.parent_of
walk_chain = ask_history.walk_chain

CAPY_ETHOS = ask_text.CAPY_ETHOS
COSY_FUNNY = ask_text.COSY_FUNNY
DEADPAN = ask_text.DEADPAN
DISCORD_STYLE = ask_text.DISCORD_STYLE
LABEL_MARK = ask_text.LABEL_MARK
PERSONA = ask_text.PERSONA
RECENT_TURNS = ask_text.RECENT_TURNS
WAIT_EMOJI = ask_text.WAIT_EMOJI
build_messages = ask_text.build_messages
chill = ask_text.chill
clean_llm_reply = ask_text.clean_llm_reply
cut_reply = ask_text.cut_reply
llm_url = ask_text.llm_url
visible_text = ask_text.visible_text
wants_dream = ask_text.wants_dream


log = logging.getLogger(__name__)


class Ask(AskClient):
    def __init__(
        self,
        url: str | None = None,
        speech: Speech | None = None,
        store: Store | None = None,
        rng: random.Random | None = None,
        *,
        gemini: GeminiApi | None = None,
        gemini_live: GeminiLive | None = None,
    ) -> None:
        super().__init__(
            llm_url() if url is None else url,
            speech,
            gemini=gemini,
            gemini_live=gemini_live,
        )
        self.store = store
        self.rng = rng or secrets.SystemRandom()
        self.status: Callable[[int, int], str] | None = None
        self.recent: dict[tuple[int, int], Turn] = {}
        self.dream: (
            Callable[[commands.Context[commands.Bot]], Awaitable[bool]] | None
        ) = None
        self.drawing: (
            Callable[
                [commands.Context[commands.Bot], str, str],
                Awaitable[discord.Message | None],
            ]
            | None
        ) = None
        self.super_drawing: (
            Callable[
                [commands.Context[commands.Bot], str, str],
                Awaitable[discord.Message | None],
            ]
            | None
        ) = None

    @commands.command(help="Meet the five fictional capybaras and choose who answers.")
    async def capys(self, ctx: commands.Context[commands.Bot]) -> None:
        text = persona_choices()
        actions = [
            ui.Action(
                p.label.split(" · ")[0].title(), f"ask {p.label.split(' · ')[0]}, hello"
            )
            for p in PERSONAS.values()
        ]
        await ui.show(ctx, ui.card(text, ui.CAPY, actions=actions))

    def use_super_default(self, ctx: commands.Context[commands.Bot]) -> bool:
        guild = ctx.guild
        if guild is None or not can_use_super(guild.id) or self.store is None:
            return False
        return self.store.voice_prefs(guild.id, ctx.author.id).super_default

    @commands.command(
        help="Chat with a capybara. Try `?ask Pip, hello`. `?capys` lists the cast. "
        "Reply to keep the same capy, or address another by name to switch."
    )
    async def ask(self, ctx: commands.Context[commands.Bot], *, text: str = "") -> None:
        await self.run_ask(ctx, text=text, use_super=self.use_super_default(ctx))

    async def super_ask(
        self, ctx: commands.Context[commands.Bot], text: str = ""
    ) -> None:
        await self.run_ask(ctx, text=text, use_super=True)

    async def run_ask(
        self,
        ctx: commands.Context[commands.Bot],
        *,
        text: str = "",
        use_super: bool = False,
    ) -> None:
        cleaned_text = visible_text(text)
        images: list[ImageInput] = []
        if use_super:
            parent = await parent_of(ctx.message)
            images = await extract_images([ctx.message, parent])
        if not cleaned_text and not images:
            await self.reply_with_speech(ctx, EMPTY_REPLY)
            return
        wanted = SKILL.match(drawing_text(cleaned_text)) if cleaned_text else None
        drawer = (
            self.super_drawing
            if use_super and self.super_drawing is not None
            else self.drawing
        )
        if drawer is not None and wanted:
            turn = await self.plan(ctx, [(False, cleaned_text)])
            persona = turn.persona if turn else DEFAULT_PERSONA
            sent = await drawer(ctx, wanted["text"], persona)
            if sent is not None and turn is not None:
                self.remember(ctx, sent, replace(turn, hook=False))
            return
        if (
            cleaned_text
            and wants_dream(cleaned_text)
            and self.dream is not None
            and await self.dream(ctx)
        ):
            return
        used_super = False
        if use_super:
            override_text = cleaned_text or "Look at this image and respond."
            reply, turn, used_super = await self._answer_super(
                ctx, override_text, images
            )
        else:
            reply, turn = await self._answer_locked(ctx)
        persona = turn.persona if turn is not None else DEFAULT_PERSONA
        if use_super:
            sent = await self.reply_with_speech(
                ctx, reply, persona, used_super=used_super, super_voice=True
            )
        else:
            sent = await self.reply_with_speech(ctx, reply, persona)
        if turn is not None:
            self.remember(ctx, sent, turn)

    async def _answer_locked(
        self,
        ctx: commands.Context[commands.Bot],
        *,
        override_text: str | None = None,
    ) -> tuple[str, Turn | None]:
        waiting = self.lock.locked()
        if waiting:
            with contextlib.suppress(discord.HTTPException):
                await ctx.message.add_reaction(WAIT_EMOJI)
        queued = time.perf_counter()
        try:
            async with self.lock:
                log.info("Ask model_queue_secs=%.3f", time.perf_counter() - queued)
                if waiting:
                    with contextlib.suppress(discord.HTTPException):
                        await ctx.message.remove_reaction(WAIT_EMOJI, ctx.me)
                    waiting = False
                if override_text is None:
                    return await self.answer(ctx)
                return await self.answer(ctx, override_text=override_text)
        finally:
            if waiting:
                with contextlib.suppress(discord.HTTPException):
                    await ctx.message.remove_reaction(WAIT_EMOJI, ctx.me)

    async def _answer_super(
        self,
        ctx: commands.Context[commands.Bot],
        override_text: str,
        images: Sequence[ImageInput],
    ) -> tuple[str, Turn | None, bool]:
        async with ctx.typing():
            chain = await walk_chain(ctx.message, ctx.me)
            if chain and not chain[-1][0]:
                chain[-1] = (False, override_text)
            else:
                chain.append((False, override_text))
            turn = await self.plan(ctx, chain)
            persona = turn.persona if turn else DEFAULT_PERSONA
            status, callback = self.context_for(
                ctx, persona, chain[-1][1] if chain else ""
            )
            chat = build_messages(
                chain,
                status,
                prompt_wording(turn, drawing_text(chain[-1][1]) if chain else ""),
                hook=turn.hook if turn else False,
                persona=persona,
            )
            gemini_reply = await self.request_gemini(
                chat,
                max_tokens=220,
                images=images,
                search=True,
            )
        if gemini_reply is not None:
            final = cut_reply(chill(clean_llm_reply(gemini_reply)))
            if final:
                return final, replace(turn, callback=callback) if turn else None, True
        reply, local_turn = await self._answer_locked(ctx, override_text=override_text)
        return reply, local_turn, False

    def remember(
        self, ctx: commands.Context[commands.Bot], sent: discord.Message, turn: Turn
    ) -> None:
        scope = ctx.guild.id if ctx.guild is not None else -ctx.author.id
        key = (scope, sent.id)
        self.recent[key] = turn
        if len(self.recent) > RECENT_TURNS:
            del self.recent[next(iter(self.recent))]
        if self.store is not None and ctx.guild is not None:
            now = int(time.time())
            self.store.add_ask_turn(ctx.guild.id, ctx.author.id, now, sent.id, turn)
            if turn.callback:
                self.store.record_callback(
                    ctx.guild.id, ctx.author.id, turn.callback, now
                )

    async def reply_with_speech(
        self,
        ctx: commands.Context[commands.Bot],
        text: str,
        persona: str = DEFAULT_PERSONA,
        *,
        used_super: bool = False,
        super_voice: bool = False,
    ) -> discord.Message:
        label = persona_of(persona).label
        prefix = f"{LABEL_MARK}✨ {label}" if used_super else f"{LABEL_MARK}{label}"
        shown = f"{prefix}\n{text}"
        card = ui.card(shown, ui.CAPY)
        try:
            message = await ctx.reply(view=card, allowed_mentions=ui.NONE)
        except discord.HTTPException:
            message = await ctx.send(view=card, allowed_mentions=ui.NONE)
        await self.speak(ctx, text, message, persona, use_super=super_voice)
        return message

    async def speak(
        self,
        ctx: commands.Context[commands.Bot],
        text: str,
        message: discord.Message,
        persona: str = DEFAULT_PERSONA,
        *,
        use_super: bool = False,
    ) -> None:
        if self.speech is None:
            return
        custom_synth = None
        if use_super and self.gemini_live is not None and self.gemini_live.available():
            live = self.gemini_live
            parts = speech_parts(text, names_in(ctx, text))
            script = " ".join(
                f"({part.text})" if part.narrator else part.text for part in parts
            )
            if script:

                async def synth() -> Clip:
                    return await live.synthesize_ogg(script, persona_key=persona)

                custom_synth = synth
        await self.speech.submit(
            ctx,
            text,
            message,
            persona_of(persona).voice,
            custom_synth=custom_synth,
        )

    def status_text(self, ctx: commands.Context[commands.Bot]) -> str:
        if self.status is None or ctx.guild is None:
            return ""
        return self.status(ctx.guild.id, ctx.author.id)

    def previous_turn(
        self, ctx: commands.Context[commands.Bot], parent: discord.Message | None
    ) -> Turn | None:
        before = None
        if parent is not None:
            if self.store is not None and ctx.guild is not None:
                before = self.store.ask_turn(ctx.guild.id, parent.id)
            if before is None:
                scope = ctx.guild.id if ctx.guild is not None else -ctx.author.id
                before = self.recent.get((scope, parent.id))
        return before

    async def plan(
        self, ctx: commands.Context[commands.Bot], chain: list[tuple[bool, str]]
    ) -> Turn | None:
        parent = await parent_of(ctx.message)
        before = self.previous_turn(ctx, parent)
        if before is None:
            depth = sum(1 for is_bot, _ in chain if not is_bot)
            wording = first_wording(ctx.message.id)
        else:
            depth, wording = before.depth + 1, before.wording
        gap = None
        if parent is not None:
            gap = int((ctx.message.created_at - parent.created_at).total_seconds())
        words = count_words(chain[-1][1]) if chain else 0
        request = requested_persona(chain[-1][1]) if chain else None
        persona = request or (
            pick_persona(self.rng) if before is None else before.persona
        )
        turn = plan_turn(
            self.rng,
            depth=depth,
            words=words,
            gap=gap,
            wording=wording,
        )
        turn = replace(turn, persona=persona_of(persona).key)
        prior_hook = before is not None and before.hook
        closing = bool(chain) and not hook_allowed(drawing_text(chain[-1][1]))
        if turn.hook and (prior_hook or closing):
            return replace(turn, hook=False)
        return turn

    def context_for(
        self, ctx: commands.Context[commands.Bot], persona: str, text: str
    ) -> tuple[str, str]:
        status = self.status_text(ctx)
        text = drawing_text(text)
        if self.store is None or ctx.guild is None or not hook_allowed(text):
            return status, ""
        memory, key = memory_for(
            self.store, ctx.guild.id, ctx.author.id, text, int(time.time())
        )
        project = self.store.capy_project(ctx.guild.id, ctx.author.id, persona)
        parts = [status, memory, project_context(project) if project else ""]
        return "\n".join(part for part in parts if part), key

    async def checked_reply(self, chat: list[dict[str, str]]) -> str:
        started = time.perf_counter()
        reply = clean_llm_reply(await self.request_with_fallback(chat))
        log.info("Ask model_secs=%.3f", time.perf_counter() - started)
        return reply

    async def answer(
        self,
        ctx: commands.Context[commands.Bot],
        *,
        override_text: str | None = None,
    ) -> tuple[str, Turn | None]:
        async with ctx.typing():
            chain = await walk_chain(ctx.message, ctx.me)
            if override_text is not None:
                if chain and not chain[-1][0]:
                    chain[-1] = (False, override_text)
                else:
                    chain.append((False, override_text))
            turn = await self.plan(ctx, chain)
            persona = turn.persona if turn else DEFAULT_PERSONA
            status, callback = self.context_for(
                ctx, persona, chain[-1][1] if chain else ""
            )
            chat = build_messages(
                chain,
                status,
                prompt_wording(turn, drawing_text(chain[-1][1]) if chain else ""),
                hook=turn.hook if turn else False,
                persona=persona,
            )
            try:
                reply = await self.checked_reply(chat)
            except LlmError:
                log.exception("LLM request failed")
                return ASLEEP_REPLY, turn
        final = cut_reply(chill(reply))
        if not final:
            return ASLEEP_REPLY, turn
        return final, replace(turn, callback=callback) if turn else None
