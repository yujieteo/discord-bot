import argparse
import asyncio
import ipaddress
import json
import logging
import random
import sys
from contextlib import nullcontext
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, cast, override
from unittest.mock import patch
from urllib.parse import urlsplit

import aiohttp

from friendbot.ask import Ask, LlmError
from friendbot.engagement import Turn
from friendbot.storage import Store

if __package__:
    from .persona_replay import CASES, CONTEXT
else:
    from persona_replay import CASES, CONTEXT

SEED = 17
TEMPERATURE = 0.0
DEFAULT_URL = "http://127.0.0.1:8080"


def local_url(url: str) -> str:
    parsed = urlsplit(url)
    try:
        address = ipaddress.ip_address(parsed.hostname or "")
    except ValueError as exc:
        msg = "model URL must use a loopback IP address"
        raise ValueError(msg) from exc
    if (
        parsed.scheme != "http"
        or not address.is_loopback
        or parsed.username
        or parsed.password
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
    ):
        msg = "model URL must be an HTTP loopback origin without credentials"
        raise ValueError(msg)
    assert address.is_loopback, "only a local model receives synthetic cases"
    assert parsed.scheme == "http", "local model uses HTTP"
    return url.rstrip("/")


def checked_status(status: int) -> None:
    if status != 200:
        msg = f"model returned HTTP {status}"
        raise LlmError(msg)
    assert status == 200, "successful response is required"
    assert status > 0, "status is positive"


def checked_text(data: dict[str, Any]) -> str:
    content: object = data["choices"][0]["message"]["content"]
    if not isinstance(content, str):
        msg = "model content is not text"
        raise LlmError(msg)
    raw = content.strip()
    if not raw:
        msg = "model returned an empty reply"
        raise LlmError(msg)
    assert raw == raw.strip(), "model output is trimmed"
    assert bool(raw), "model output is not empty"
    return raw


class RecordingAsk(Ask):
    def __init__(self, url: str) -> None:
        super().__init__(
            url=local_url(url), store=Store(":memory:"), rng=random.Random(1)
        )
        self.status = lambda _guild, _user: CONTEXT
        self.exchanges: list[dict[str, Any]] = []
        self.failure = ""

    @override
    async def request(
        self,
        chat: list[dict[str, str]],
        max_tokens: int = 120,
        temperature: float | None = None,
    ) -> str:
        del temperature
        payload = {
            "messages": chat,
            "max_tokens": max_tokens,
            "stream": False,
            "temperature": TEMPERATURE,
            "seed": SEED,
        }
        try:
            async with self.client().post(
                f"{self.url}/v1/chat/completions", json=payload, allow_redirects=False
            ) as response:
                checked_status(response.status)
                data: dict[str, Any] = await response.json()
                raw = checked_text(data)
                self.exchanges.append(
                    {
                        "messages": chat,
                        "raw": raw,
                        "model": data.get("model", "unknown"),
                    }
                )
                return raw
        except (
            aiohttp.ClientError,
            TimeoutError,
            KeyError,
            IndexError,
            TypeError,
            AttributeError,
            ValueError,
            LlmError,
        ) as exc:
            self.failure = str(exc)
            raise LlmError(self.failure) from exc


async def replay_case(url: str, name: str, text: str) -> dict[str, Any]:
    ask = RecordingAsk(url)
    parent = SimpleNamespace(id=50, created_at=datetime(2026, 1, 1, tzinfo=UTC))
    message = SimpleNamespace(
        id=60, created_at=datetime(2026, 1, 1, 0, 0, 30, tzinfo=UTC)
    )
    ctx = SimpleNamespace(
        guild=SimpleNamespace(id=1),
        author=SimpleNamespace(id=7),
        message=message,
        me=SimpleNamespace(id=8),
        typing=nullcontext,
    )
    turn = Turn(
        depth=2, words=len(text.split()), gap=30, wording="B", fading=True, hook=True
    )
    try:
        with (
            patch(
                "friendbot.ask.walk_chain", return_value=[(True, "past"), (False, text)]
            ),
            patch("friendbot.ask.parent_of", return_value=parent),
            patch("friendbot.ask.plan_turn", return_value=turn),
        ):
            final, actual = await ask.answer(cast("Any", ctx))
        if ask.failure:
            msg = f"model request failed: {ask.failure}"
            raise RuntimeError(msg)
        assert actual is not None, "a server turn is planned"
        assert ask.exchanges, "at least one model output is recorded"
        return {
            "case": name,
            "input": text,
            "seed": SEED,
            "temperature": TEMPERATURE,
            "exchanges": ask.exchanges,
            "final": final,
            "hook": actual.hook,
        }
    finally:
        if ask.session is not None:
            await ask.session.close()


async def replay(url: str, chosen: str = "") -> list[dict[str, Any]]:
    selected = [(name, text) for name, text in CASES if not chosen or name == chosen]
    if not selected:
        msg = "unknown case"
        raise ValueError(msg)
    result = [await replay_case(url, name, text) for name, text in selected]
    assert len(result) == len(selected), "one output per input"
    assert selected, "at least one input is selected"
    return result


def main() -> None:
    logging.disable(logging.CRITICAL)
    parser = argparse.ArgumentParser(
        description="Compare synthetic persona inputs with a local model."
    )
    _ = parser.add_argument("--url", default=DEFAULT_URL)
    _ = parser.add_argument("--case", default="")
    args = parser.parse_args()
    try:
        result = asyncio.run(replay(args.url, args.case))
    except (RuntimeError, ValueError) as exc:
        _ = sys.stderr.write(f"persona model replay: {exc}\n")
        raise SystemExit(2) from exc
    _ = sys.stdout.write(json.dumps(result, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
