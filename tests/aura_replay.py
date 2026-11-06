import asyncio
import json
import random
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast, override
from unittest.mock import AsyncMock, patch

from friendbot.ask import Ask, LlmError
from friendbot.aura import RATE_TOKENS, TITLE_TOKENS, Aura
from friendbot.storage import Store

if TYPE_CHECKING:
    import discord

CASES = ((1, False), (5, False), (10, False), (1, True))


class ReplayAsk(Ask):
    def __init__(self, *, fail: bool) -> None:
        super().__init__("http://127.0.0.1:1")
        self.fail = fail
        self.prompts: list[str] = []

    @override
    async def request(
        self,
        chat: list[dict[str, str]],
        max_tokens: int = 120,
        temperature: float | None = None,
    ) -> str:
        del temperature
        self.prompts.append(chat[-1]["content"])
        if self.fail:
            msg = "offline"
            raise LlmError(msg)
        if max_tokens == RATE_TOKENS:
            return "5"
        if max_tokens == TITLE_TOKENS:
            return "Royal Auditor of Suspicious Ducks"
        return "The duck requested a receipt."


async def replay_case(score: int, *, fail: bool) -> dict[str, Any]:
    store = Store(":memory:")
    ask = ReplayAsk(fail=fail)
    aura = Aura(store, random.Random(3), ask)
    member = cast("discord.abc.User", SimpleNamespace(id=7, display_name="Alex"))
    with (
        patch("friendbot.aura.draw_aura", return_value=score),
        patch("friendbot.aura.time.time", return_value=1000),
    ):
        frames = await aura.measure(1, member, "gave a duck a receipt")
    titles = store.aura_board(1, 5)
    send = AsyncMock()
    ctx = SimpleNamespace(guild=SimpleNamespace(id=1), send=send)
    await cast("Any", Aura.auraboard.callback)(aura, ctx)
    assert send.await_args is not None, "board is shown"
    view = send.await_args.kwargs["view"]
    result = {
        "score": score,
        "fail": fail,
        "result": frames[-1],
        "titles": [title.title for title in titles],
        "board": view.text,
        "actions": [action.command for action in view.actions],
        "requests": len(ask.prompts),
    }
    assert len(titles) <= 1, "one measurement gives at most one title"
    assert len(frames) > 1, "meter and result are present"
    return result


async def replay() -> list[dict[str, Any]]:
    results = [await replay_case(score, fail=fail) for score, fail in CASES]
    assert len(results) == len(CASES), "one output per case"
    assert all(result["score"] for result in results), "each result has a score"
    return results


def main() -> None:
    _ = sys.stdout.write(
        json.dumps(asyncio.run(replay()), indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
