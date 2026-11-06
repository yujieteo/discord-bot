import asyncio
import json
import random
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, patch

from friendbot import ask as ask_module
from friendbot import capy as capy_module
from friendbot import messages
from friendbot.ask import Ask
from friendbot.capy import Capy
from friendbot.court import JUDGE_PROMPT
from friendbot.storage import Store

if TYPE_CHECKING:
    import discord


async def direct(text: str) -> dict[str, Any]:
    ask = Ask(store=Store(":memory:"), rng=random.Random(1))
    dream = AsyncMock(return_value=True)
    answer = AsyncMock(return_value=("acknowledged.", None))
    reply = AsyncMock()
    ctx = SimpleNamespace()
    with (
        patch.object(ask, "dream", dream),
        patch.object(ask, "answer", answer),
        patch.object(ask, "reply_with_speech", reply),
    ):
        await cast("Any", Ask.ask.callback)(ask, ctx, text=text)
    result = {
        "input": text,
        "dream": dream.await_count,
        "answer": answer.await_count,
        "reply": reply.await_count,
    }
    assert dream.await_count + answer.await_count == 1, "one route handles the request"
    assert reply.await_count <= 1, "at most one direct answer"
    return result


async def unsolicited(text: str, model_reply: str) -> dict[str, Any]:
    store = Store(":memory:")
    ask = Ask(store=store, rng=random.Random(1))
    capy = Capy(
        cast("Any", SimpleNamespace(user=SimpleNamespace(id=8))),
        store,
        random.Random(1),
        ask,
    )
    model = AsyncMock(return_value=model_reply)
    message = SimpleNamespace(
        guild=SimpleNamespace(id=1),
        channel=SimpleNamespace(id=10),
        author=SimpleNamespace(id=7, bot=False, display_name="Sam"),
        content=text,
        reference=None,
        reply=AsyncMock(),
    )
    with (
        patch.object(capy.voice, "chat", model),
        patch.object(capy.rng, "random", return_value=0.0),
        patch("friendbot.capy.can_post", return_value=True),
        patch("friendbot.capy.continuation", return_value=False),
    ):
        await capy.on_message(cast("discord.Message", message))
    result = {
        "input": text,
        "model_calls": model.await_count,
        "replies": message.reply.await_count,
    }
    assert message.reply.await_count <= 1, "at most one unsolicited reply"
    assert model.await_count <= 1, "at most one model call"
    return result


async def replay() -> dict[str, Any]:
    ethos = getattr(ask_module, "CAPY_ETHOS", "")
    result = {
        "direct": [await direct("my dog died"), await direct("dream")],
        "unsolicited": [
            await unsolicited("please stop joking about that", "hello."),
            await unsolicited("a sad day", ""),
        ],
        "begs": list(messages.BEGS),
        "shared_ethos": {
            "persona": bool(ethos) and ethos in ask_module.PERSONA,
            "gift": bool(ethos) and ethos in capy_module.GIFT_PROMPT,
            "court": bool(ethos) and ethos in JUDGE_PROMPT,
        },
    }
    assert len(result["direct"]) == 2, "two direct cases"
    assert len(result["unsolicited"]) == 2, "two unsolicited cases"
    return result


def main() -> None:
    _ = sys.stdout.write(
        json.dumps(asyncio.run(replay()), indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
