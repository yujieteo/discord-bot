import asyncio

from tests.aura_replay import replay


def test_aura_replay_awards_every_score() -> None:
    first = asyncio.run(replay())
    assert asyncio.run(replay()) == first
    assert [row["score"] for row in first] == [1, 5, 10, 1]
    assert all(len(row["titles"]) == 1 for row in first)
    assert all(row["actions"] == ["aura"] for row in first)
    assert "gave a duck a receipt" in first[-1]["titles"][0]
    assert "Royal Auditor of Suspicious Ducks" in first[0]["titles"][0]
