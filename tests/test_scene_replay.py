import asyncio

from tests.scene_replay import replay, replay_delivery, replay_remix


def test_scene_replay_is_deterministic() -> None:
    first = replay()
    assert replay() == first
    assert [item["change"] for item in first] == [20, 30, 20, 20]
    assert "within 24 hours" not in first[0]["frames"][0]
    assert "#1:" not in first[0]["frames"][0]
    assert "#1:" in first[1]["frames"][0]
    assert "within 24 hours" not in first[1]["frames"][0]
    assert "#2:" not in first[2]["frames"][0]
    assert "#2:" not in first[3]["frames"][0]


def test_delivery_replay_posts_before_generation() -> None:
    first = asyncio.run(replay_delivery())
    assert asyncio.run(replay_delivery()) == first
    assert [event["event"] for event in first] == ["reply", "scene_model"]
    assert "remix 1" in first[0]["actions"]
    assert "The spoon crowns capy." not in first[0]["text"]


def test_remix_replay_uses_the_selected_scene() -> None:
    first = asyncio.run(replay_remix())
    assert asyncio.run(replay_remix()) == first
    assert [event["event"] for event in first] == ["reply", "scene_model", "museum"]
    assert first[1]["first"] == "a spoon"
    assert first[1]["second"] == "a bowl"
    assert first[1]["context"] == "a crown; a spoon; The spoon crowns capy."
    assert first[2]["gift"] == "a bowl"
    assert first[2]["story"] == "The spoon crowns the bowl."
