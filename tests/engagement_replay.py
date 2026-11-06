import asyncio
import json
import random
import sys
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

from friendbot.ask import Ask
from friendbot.engagement import WORDINGS, Turn, first_wording, plan_turn
from friendbot.storage import Store

CASES: tuple[tuple[str, int, int, int, int | None, str], ...] = (
    ("engaged_deep", 1340000000000000000, 5, 10, 30, "A"),
    ("short_reply", 1340000000004194304, 2, 2, 30, "B"),
    ("long_gap", 1340000000008388608, 2, 12, 601, "A"),
    ("first_message", 1340000000016777216, 1, 1, None, "A"),
)


def replay() -> list[dict[str, str | int | bool]]:
    result: list[dict[str, str | int | bool]] = []
    for name, message_id, depth, words, gap, wording in CASES:
        turn = plan_turn(
            random.Random(1), depth=depth, words=words, gap=gap, wording=wording
        )
        result.append(
            {
                "case": name,
                "assignment": first_wording(message_id),
                "inherited_wording": wording,
                "prompt": WORDINGS[wording],
                "fading": turn.fading,
                "hook": turn.hook,
                "gap": turn.gap,
            }
        )
    result.append(asyncio.run(replay_previous_hook()))
    assert len(result) == len(CASES) + 1, "one output per case"
    assert all(item["case"] for item in result), "each case is named"
    return result


async def replay_previous_hook() -> dict[str, str | int | bool]:
    store = Store(":memory:")
    ask = Ask(store=store, rng=random.Random(1))
    parent = SimpleNamespace(id=50, created_at=datetime(2026, 1, 1, tzinfo=UTC))
    turn = Turn(depth=3, words=2, gap=10, wording="B", fading=True, hook=True)
    store.add_ask_turn(1, 7, 0, 50, turn)
    message = SimpleNamespace(
        id=60, created_at=datetime(2026, 1, 1, 0, 0, 30, tzinfo=UTC)
    )
    ctx = SimpleNamespace(guild=SimpleNamespace(id=1), message=message)
    with patch("friendbot.ask.parent_of", return_value=parent):
        next_turn = await ask.plan(cast("Any", ctx), [(False, "ok")])
    assert next_turn is not None, "server turn exists"
    assert next_turn.gap == 30, "reply gap is measured"
    store.db.close()
    return {"case": "previous_hook", "fading": next_turn.fading, "hook": next_turn.hook}


def main() -> None:
    _ = sys.stdout.write(json.dumps(replay(), indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
