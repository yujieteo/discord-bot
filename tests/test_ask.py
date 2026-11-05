import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

import aiohttp
import pytest
from aiohttp import web

from friendbot.ask import (
    MAX_CHAIN,
    PERSONA,
    LlmError,
    build_messages,
    chill,
    cut_reply,
    request_reply,
    strip_command,
)

Handler = Callable[[web.Request], Awaitable[web.Response]]


def test_build_messages_roles_and_order() -> None:
    chain = [(False, "hi"), (True, "splish"), (False, "more")]
    assert build_messages(chain) == [
        {"role": "system", "content": PERSONA},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "splish"},
        {"role": "user", "content": "more"},
    ]


def test_build_messages_merges_same_role() -> None:
    messages = build_messages([(False, "a"), (False, "b")])
    assert messages[1] == {"role": "user", "content": "a\nb"}


def test_build_messages_keeps_last_turns() -> None:
    chain = [(i % 2 == 1, str(i)) for i in range(10)]
    messages = build_messages(chain)
    assert len(messages) == MAX_CHAIN + 1
    assert messages[-1]["content"] == "9"


def test_chill_lowercases_but_keeps_shouts_code_and_links() -> None:
    text = "Hey, Sam is GUILTY. I have 5 HP. Use `?giveCapy` at <@12> https://X.com/A"
    assert chill(text) == (
        "hey, sam is GUILTY. i have 5 HP. use `?giveCapy` at <@12> https://X.com/A"
    )


def test_strip_command() -> None:
    assert strip_command("?ask  why sky blue ") == "why sky blue"
    assert strip_command("plain reply") == "plain reply"


def test_cut_reply_short_is_unchanged() -> None:
    assert cut_reply("  nom  ") == "nom"


def test_cut_reply_long_fits_limit() -> None:
    cut = cut_reply("x" * 5000)
    assert len(cut) == 2000
    assert cut.endswith("\N{HORIZONTAL ELLIPSIS}")


async def serve(handler: Handler) -> tuple[web.AppRunner, str]:
    app = web.Application()
    _ = app.router.add_post("/v1/chat/completions", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = runner.addresses[0][1]
    return runner, f"http://127.0.0.1:{port}"


async def call(handler: Handler) -> str:
    runner, url = await serve(handler)
    try:
        async with aiohttp.ClientSession() as session:
            return await request_reply(session, url, build_messages([(False, "hi")]))
    finally:
        await runner.cleanup()


def test_request_reply_success() -> None:
    seen: list[dict[str, Any]] = []

    async def handler(request: web.Request) -> web.Response:
        seen.append(await request.json())
        return web.json_response({"choices": [{"message": {"content": " nom. "}}]})

    assert asyncio.run(call(handler)) == "nom."
    assert seen[0]["max_tokens"] == 120
    assert "temperature" not in seen[0]
    assert seen[0]["messages"][-1] == {"role": "user", "content": "hi"}


@pytest.mark.parametrize(
    "response",
    [
        web.Response(status=500, text="boom"),
        web.json_response({"nope": 1}),
        web.json_response({"choices": [{"message": {"content": "  "}}]}),
        web.Response(text="not json"),
    ],
)
def test_request_reply_errors(response: web.Response) -> None:
    async def handler(_: web.Request) -> web.Response:
        return response

    with pytest.raises(LlmError):
        _ = asyncio.run(call(handler))


def test_request_reply_sends_temperature() -> None:
    seen: list[dict[str, Any]] = []

    async def handler(request: web.Request) -> web.Response:
        seen.append(await request.json())
        return web.json_response({"choices": [{"message": {"content": "nom"}}]})

    async def run() -> str:
        runner, url = await serve(handler)
        try:
            async with aiohttp.ClientSession() as session:
                return await request_reply(session, url, [], 60, 1.2)
        finally:
            await runner.cleanup()

    assert asyncio.run(run()) == "nom"
    assert seen[0]["temperature"] == 1.2
    assert seen[0]["max_tokens"] == 60


def test_request_reply_unreachable() -> None:
    async def run() -> str:
        async with aiohttp.ClientSession() as session:
            return await request_reply(session, "http://127.0.0.1:1", [])

    with pytest.raises(LlmError):
        _ = asyncio.run(run())
