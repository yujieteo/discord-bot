import logging
import random
import secrets
import time
from dataclasses import replace
from typing import TYPE_CHECKING, override

import discord
from discord.ext import commands

from friendbot import ask_history, ask_text, ui
from friendbot.ask_client import AskClient
from friendbot.ask_errors import LlmError
from friendbot.continuity import memory_for, project_context
from friendbot.discord_md import to_discord
from friendbot.engagement import (
    Turn,
    first_wording,
    hook_allowed,
    plan_turn,
    prompt_wording,
)
from friendbot.imagegen import SKILL
from friendbot.lint import Report, polish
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
from friendbot.speech import Speech
from friendbot.storage import Store

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable


continuation = ask_history.continuation
parent_of = ask_history.parent_of
walk_chain = ask_history.walk_chain

CAPY_ETHOS = ask_text.CAPY_ETHOS
CODE_SPAN = ask_text.CODE_SPAN
CONTEXT_PARTS = ask_text.CONTEXT_PARTS
CONTEXT_PREFIX = ask_text.CONTEXT_PREFIX
COSY = ask_text.COSY
COSY_FUNNY = ask_text.COSY_FUNNY
DEADPAN = ask_text.DEADPAN
DEFAULT_LLM_URL = ask_text.DEFAULT_LLM_URL
DISCORD_LIMIT = ask_text.DISCORD_LIMIT
DISCORD_STYLE = ask_text.DISCORD_STYLE
DREAM_REQUESTS = ask_text.DREAM_REQUESTS
FUNNY = ask_text.FUNNY
GRUMPY = ask_text.GRUMPY
LABEL_MARK = ask_text.LABEL_MARK
MAX_CHAIN = ask_text.MAX_CHAIN
MAX_TOKENS = ask_text.MAX_TOKENS
PERSONA = ask_text.PERSONA
RECENT_TURNS = ask_text.RECENT_TURNS
RETRY_PROMPT = ask_text.RETRY_PROMPT
TIMEOUT_SECONDS = ask_text.TIMEOUT_SECONDS
WAIT_EMOJI = ask_text.WAIT_EMOJI
WORD = ask_text.WORD
build_messages = ask_text.build_messages
chill = ask_text.chill
cut_reply = ask_text.cut_reply
keep_case = ask_text.keep_case
llm_url = ask_text.llm_url
persona_text = ask_text.persona_text
request_reply = ask_text.request_reply
strip_command = ask_text.strip_command
strip_label = ask_text.strip_label
wants_dream = ask_text.wants_dream


log = logging.getLogger(__name__)


class Ask(AskClient):
    def __init__(
        self,
        url: str | None = None,
        speech: Speech | None = None,
        store: Store | None = None,
        rng: random.Random | None = None,
    ) -> None:
        super().__init__(url or llm_url(), speech)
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
        assert not self.session, "no session yet"

    @override
    async def request(
        self,
        chat: list[dict[str, str]],
        max_tokens: int = MAX_TOKENS,
        temperature: float | None = None,
    ) -> str:
        assert max_tokens > 0, "max tokens positive"
        assert len(self.url) > 0, "url present"
        return await request_reply(
            self.client(), self.url, chat, max_tokens, temperature
        )

    @commands.command(help="Meet the five fictional capybaras and choose who answers.")
    async def capys(self, ctx: commands.Context[commands.Bot]) -> None:
        assert RECENT_TURNS > 0, "recent turn cache is bounded"
        text = persona_choices()
        assert text, "cast has a description"
        actions = [
            ui.Action(
                p.label.split(" · ")[0].title(), f"ask {p.label.split(' · ')[0]}, hello"
            )
            for p in PERSONAS.values()
        ]
        await ui.show(ctx, ui.card(text, ui.CAPY, actions=actions))

    @commands.command(
        help="Chat with a capybara. Try ?ask Pip, hello. ?capys lists the cast. "
        "Reply to keep the same capy, or address another by name to switch."
    )
    async def ask(self, ctx: commands.Context[commands.Bot], *, text: str = "") -> None:
        assert MAX_CHAIN > 0, "chain limit positive"
        assert len(WAIT_EMOJI) > 0, "wait emoji set"
        if not text.strip():
            _ = await self.reply_with_speech(ctx, EMPTY_REPLY)
            return
        wanted = SKILL.match(drawing_text(text))
        if self.drawing is not None and wanted:
            turn = await self.plan(ctx, [(False, text)])
            persona = turn.persona if turn else DEFAULT_PERSONA
            sent = await self.drawing(ctx, wanted["text"], persona)
            if sent is not None and turn is not None:
                self.remember(ctx, sent, replace(turn, hook=False))
            return
        if wants_dream(text) and self.dream is not None and await self.dream(ctx):
            return
        waiting = self.lock.locked()
        if waiting:
            await ctx.message.add_reaction(WAIT_EMOJI)
        queued = time.perf_counter()
        try:
            async with self.lock:
                log.info("Ask model_queue_secs=%.3f", time.perf_counter() - queued)
                if waiting:
                    await ctx.message.remove_reaction(WAIT_EMOJI, ctx.me)
                    waiting = False
                reply, turn = await self.answer(ctx)
        finally:
            if waiting:
                await ctx.message.remove_reaction(WAIT_EMOJI, ctx.me)
        persona = turn.persona if turn is not None else DEFAULT_PERSONA
        sent = await self.reply_with_speech(ctx, reply, persona)
        if turn is not None:
            self.remember(ctx, sent, turn)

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
        assert len(self.recent) <= RECENT_TURNS, "recent turns stay bounded"
        assert key in self.recent, "sent persona can be continued"

    async def reply_with_speech(
        self,
        ctx: commands.Context[commands.Bot],
        text: str,
        persona: str = DEFAULT_PERSONA,
    ) -> discord.Message:
        label = persona_of(persona).label
        shown = f"{LABEL_MARK}{label}\n{text}"
        card = ui.card(shown, ui.CAPY)
        assert card.pages, "card has pages"
        message = await ctx.reply(view=card, allowed_mentions=ui.NONE)
        await self.speak(ctx, text, message, persona)
        assert len(text) >= 0, "text measured"
        return message

    async def speak(
        self,
        ctx: commands.Context[commands.Bot],
        text: str,
        message: discord.Message,
        persona: str = DEFAULT_PERSONA,
    ) -> None:
        assert DISCORD_LIMIT > 0, "limit positive"
        assert MAX_TOKENS > 0, "tokens positive"
        if self.speech is not None:
            await self.speech.submit(ctx, text, message, persona_of(persona).voice)

    def status_text(self, ctx: commands.Context[commands.Bot]) -> str:
        assert MAX_CHAIN > 0, "chain limit positive"
        if self.status is None or ctx.guild is None:
            return ""
        found = self.status(ctx.guild.id, ctx.author.id)
        assert MAX_CHAIN > 0, "chain limit still positive"
        return found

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
        assert MAX_CHAIN > 0, "chain limit positive"
        assert len(chain) <= MAX_CHAIN, "chain bounded"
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
        words = len(chain[-1][1].split()) if chain else 0
        assert words >= 0, "word count non-negative"
        assert depth >= 0, "depth non-negative"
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
        assert len(parts) == CONTEXT_PARTS, "status, memory and project are bounded"
        return "\n".join(part for part in parts if part), key

    async def checked_reply(self, chat: list[dict[str, str]]) -> str:
        started = time.perf_counter()
        reply = to_discord(await self.request(chat))
        log.info("Ask model_secs=%.3f", time.perf_counter() - started)
        checked = time.perf_counter()

        async def retry(report: Report) -> str:
            assert len(self.url) > 0, "url present"
            assert DISCORD_LIMIT > 0, "limit positive"
            return await self.retry_with(chat, reply, report)

        reply = await polish(reply, retry)
        log.info("Ask checking_secs=%.3f", time.perf_counter() - checked)
        return reply

    async def answer(
        self, ctx: commands.Context[commands.Bot]
    ) -> tuple[str, Turn | None]:
        assert TIMEOUT_SECONDS > 0, "timeout positive"
        async with ctx.typing():
            chain = await walk_chain(ctx.message, ctx.me)
            assert len(chain) <= MAX_CHAIN, "chain bounded"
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
        assert len(final) <= DISCORD_LIMIT, "reply fits Discord"
        return final, replace(turn, callback=callback) if turn else None
