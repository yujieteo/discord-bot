import asyncio
import logging
from collections.abc import Sequence
from typing import override

import aiohttp
from discord.ext import commands

from friendbot import config
from friendbot.ask_errors import LlmError
from friendbot.ask_text import (
    MAX_TOKENS,
    TIMEOUT_SECONDS,
    request_reply,
)
from friendbot.gemini_api import GeminiApi, ImageInput
from friendbot.gemini_live import (
    GeminiConfigError,
    GeminiLive,
    GeminiLiveError,
    GeminiQuotaError,
)
from friendbot.speculate import current_priority, default_governor
from friendbot.speech import Speech

log = logging.getLogger(__name__)


class AskClient(commands.Cog):
    def __init__(
        self,
        url: str,
        speech: Speech | None,
        *,
        gemini: GeminiApi | None = None,
        gemini_live: GeminiLive | None = None,
    ) -> None:
        super().__init__()
        self.url = url
        self.speech = speech
        self.gemini = gemini
        self.gemini_live = gemini_live
        self.lock = asyncio.Lock()
        self.session: aiohttp.ClientSession | None = None

    @override
    async def cog_unload(self) -> None:
        if self.speech is not None:
            await self.speech.close()
        if self.gemini is not None:
            await self.gemini.close()
        if self.gemini_live is not None:
            await self.gemini_live.close()
        if self.session is not None and not self.session.closed:
            await self.session.close()
        self.session = None

    def client(self) -> aiohttp.ClientSession:
        if self.session is None or self.session.closed:
            timeout = aiohttp.ClientTimeout(total=TIMEOUT_SECONDS)
            self.session = aiohttp.ClientSession(timeout=timeout)
        return self.session

    async def request(
        self,
        chat: list[dict[str, str]],
        max_tokens: int = MAX_TOKENS,
        temperature: float | None = None,
    ) -> str:
        gov = default_governor()
        async with gov.gate_current("llama_cpp", feature="ask.llama_cpp"):
            with gov.spans.span(
                "ask.llama_cpp", "backend_io", priority=current_priority()
            ):
                return await request_reply(
                    self.client(), self.url, chat, max_tokens, temperature
                )

    async def request_with_fallback(
        self,
        chat: list[dict[str, str]],
        max_tokens: int = MAX_TOKENS,
        temperature: float | None = None,
    ) -> str:
        fallback_enabled = config.llm_fallback_gemini()
        cleaned_url = self.url.strip()
        if fallback_enabled and (not cleaned_url or cleaned_url.casefold() == "gemini"):
            reply = await self.request_gemini(
                chat, max_tokens=max_tokens, temperature=temperature
            )
            if reply is not None:
                return reply
            msg = "Gemini LLM fallback unavailable"
            raise LlmError(msg)
        try:
            return await self.request(
                chat, max_tokens=max_tokens, temperature=temperature
            )
        except LlmError:
            if fallback_enabled:
                reply = await self.request_gemini(
                    chat, max_tokens=max_tokens, temperature=temperature
                )
                if reply is not None:
                    return reply
            raise

    async def request_gemini(
        self,
        chat: list[dict[str, str]],
        max_tokens: int = MAX_TOKENS,
        temperature: float | None = None,
        *,
        images: Sequence[ImageInput] = (),
        search: bool = False,
    ) -> str | None:
        if self.gemini is None or not self.gemini.available():
            return None
        gov = default_governor()
        try:
            async with gov.gate_current("gemini", feature="ask.gemini"):
                with gov.spans.span(
                    "ask.gemini", "backend_io", priority=current_priority()
                ):
                    return await self.gemini.generate_text(
                        chat,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        images=images,
                        search=search,
                    )
        except GeminiQuotaError as exc:
            log.info(
                "Gemini text quota unavailable (%s); falling back to local LLM", exc
            )
            return None
        except (GeminiConfigError, GeminiLiveError):
            log.warning(
                "Gemini text request failed; falling back to local LLM",
                exc_info=True,
            )
            return None
