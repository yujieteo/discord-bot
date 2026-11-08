import asyncio
import json
import random
import sys
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

from friendbot import ui
from friendbot.ask import Ask
from friendbot.capy import Capy, GiftJudgement, gift_actions
from friendbot.storage import Store

CASES = (
    (1000, 7, "a crown"),
    (1120, 8, "a spoon"),
    (1121, 8, "a bowl"),
    (100000, 7, "a hat"),
)


def replay() -> list[dict[str, Any]]:
    store = Store(":memory:")
    capy = Capy(
        cast("Any", object()), store, random.Random(3), Ask("http://127.0.0.1:1")
    )
    judgement = GiftJudgement(5, food=False, wish=False, reaction="A gift.")
    events: list[dict[str, Any]] = []
    with patch("friendbot.capy.gift_hp", return_value=20):
        for now, user, gift in CASES:
            with patch("friendbot.capy.time.time", return_value=now):
                result = capy.apply_gift(1, user, gift, judgement)
                state = store.capy_state(1, now)
            events.append(
                {
                    "gift": gift,
                    "change": result.change,
                    "hp": state.hp,
                    "xp": state.xp,
                    "frames": result.frames,
                    "actions": [a.command for a in gift_actions(result)],
                }
            )
    assert len(events) == len(CASES), "one event per input"
    assert all(event["change"] > 0 for event in events), "gifts gain HP"
    return events


class SceneRecorder:
    def __init__(self) -> None:
        super().__init__()
        self.events: list[dict[str, Any]] = []

    @asynccontextmanager
    async def typing(self) -> AsyncGenerator[None]:
        yield

    def context(self) -> SimpleNamespace:
        return SimpleNamespace(
            guild=SimpleNamespace(id=1),
            channel=SimpleNamespace(id=10),
            author=SimpleNamespace(id=8, display_name="Alex"),
            typing=self.typing,
        )

    async def scene(self, _first: str, _second: str) -> str:
        self.events.append({"event": "scene_model"})
        return "The spoon crowns capy."

    async def remix(self, first: str, second: str, *, context: str = "") -> str:
        self.events.append(
            {
                "event": "scene_model",
                "first": first,
                "second": second,
                "context": context,
            }
        )
        return "The spoon crowns the bowl."

    async def reply(
        self,
        _ctx: object,
        frames: list[str],
        _delay: float,
        actions: Sequence[ui.Action],
        *_: object,
    ) -> None:
        self.events.append(
            {
                "event": "reply",
                "text": frames[0],
                "actions": [a.command for a in actions],
            }
        )

    async def remix_reply(
        self,
        _ctx: object,
        frames: list[str],
        _delay: float,
        _actions: Sequence[ui.Action],
        *_: object,
    ) -> None:
        self.events.append({"event": "reply", "text": frames[0]})


async def replay_delivery() -> list[dict[str, Any]]:
    store = Store(":memory:")
    capy = Capy(
        cast("Any", object()), store, random.Random(3), Ask("http://127.0.0.1:1")
    )
    judgement = GiftJudgement(5, food=False, wish=False, reaction="A gift.")
    recorder = SceneRecorder()
    with (
        patch("friendbot.capy.gift_hp", return_value=20),
        patch("friendbot.capy.time.time", return_value=1000),
        patch.object(capy, "reply_dream", return_value=False),
        patch.object(capy, "judge", return_value=judgement),
        patch.object(capy.voice, "shared_scene", side_effect=recorder.scene),
        patch.object(capy, "reply_frames", side_effect=recorder.reply),
    ):
        _ = capy.apply_gift(1, 7, "a crown", judgement)
        await capy.give_gift(cast("Any", recorder.context()), "a spoon")
    assert len(recorder.events) == 2, "one reply and one scene generation"
    assert {event["event"] for event in recorder.events} == {"reply", "scene_model"}, (
        "both events"
    )
    return recorder.events


def museum_event(store: Store, scene_id: int) -> dict[str, Any]:
    callback = store.capy_latest_remix(1, scene_id)
    assert callback is not None, "the remix is stored"
    item = cast("Any", callback)
    gift = getattr(item, "gift", item)
    result = {"event": "museum", "gift": gift.text, "story": getattr(item, "story", "")}
    assert result["gift"], "museum displays the gift"
    return result


async def replay_remix() -> list[dict[str, Any]]:
    store = Store(":memory:")
    capy = Capy(
        cast("Any", object()), store, random.Random(3), Ask("http://127.0.0.1:1")
    )
    judgement = GiftJudgement(5, food=False, wish=False, reaction="A gift.")
    recorder = SceneRecorder()
    with (
        patch("friendbot.capy.gift_hp", return_value=20),
        patch("friendbot.capy.time.time", return_value=1000),
        patch.object(capy, "reply_dream", return_value=False),
        patch.object(capy, "judge", return_value=judgement),
        patch.object(capy.voice, "shared_scene", side_effect=recorder.remix),
        patch.object(capy, "reply_frames", side_effect=recorder.remix_reply),
    ):
        _ = capy.apply_gift(1, 7, "a crown", judgement)
        prior = capy.apply_gift(1, 8, "a spoon", judgement)
        assert prior.scene is not None, "two gifts form a scene"
        store.capy_scene_story(1, prior.scene.id, "The spoon crowns capy.")
        source = store.capy_scene(1, prior.scene.id)
        assert source is not None, "the source scene is stored"
        await capy.give_gift(cast("Any", recorder.context()), "a bowl", source)
        recorder.events.append(museum_event(store, source.id))
    assert recorder.events, "remix produces a reply"
    assert recorder.events[0]["event"] == "reply", "initial gift reply arrives"
    return recorder.events


def main() -> None:
    _ = sys.stdout.write(
        json.dumps(
            {
                "gifts": replay(),
                "delivery": asyncio.run(replay_delivery()),
                "remix": asyncio.run(replay_remix()),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
