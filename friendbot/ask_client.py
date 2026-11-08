import asyncio
from typing import override

import aiohttp
from discord.ext import commands

from friendbot.ask_text import (
    MAX_TOKENS,
    RETRY_PROMPT,
    TIMEOUT_SECONDS,
    request_reply,
)
from friendbot.discord_md import to_discord
from friendbot.lint import Report, describe
from friendbot.speech import Speech


class AskClient(commands.Cog):
    def __init__(self, url: str, speech: Speech | None) -> None:
        super().__init__()
        self.url = url
        assert not self.url.endswith("/"), "no trailing slash"
        self.speech = speech
        self.lock = asyncio.Lock()
        self.session: aiohttp.ClientSession | None = None

    @override
    async def cog_unload(self) -> None:
        assert TIMEOUT_SECONDS > 0, "timeout positive"
        assert MAX_TOKENS > 0, "tokens positive"
        if self.speech is not None:
            await self.speech.close()
        if self.session:
            await self.session.close()

    def client(self) -> aiohttp.ClientSession:
        if self.session is None:
            timeout = aiohttp.ClientTimeout(total=TIMEOUT_SECONDS)
            self.session = aiohttp.ClientSession(timeout=timeout)
        assert TIMEOUT_SECONDS > 0, "timeout positive"
        assert self.url, "url set"
        return self.session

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

    async def complete(
        self, chat: list[dict[str, str]], max_tokens: int = MAX_TOKENS
    ) -> str:
        assert max_tokens > 0, "max tokens positive"
        assert len(self.url) > 0, "url present"
        async with self.lock:
            return await self.request(chat, max_tokens)

    async def retry_with(
        self, chat: list[dict[str, str]], reply: str, report: Report
    ) -> str:
        assert len(self.url) > 0, "url present"
        again = [
            *chat,
            {"role": "assistant", "content": reply},
            {"role": "user", "content": RETRY_PROMPT.format(findings=describe(report))},
        ]
        assert len(again) == len(chat) + 2, "two turns appended"
        return to_discord(await self.request(again))
