import asyncio

from tests.ethos_replay import replay


def test_ethos_replay_covers_sleep_closings_and_offline() -> None:
    result = asyncio.run(replay())
    assert asyncio.run(replay()) == result
    serious, dream = result["direct"]
    assert serious["dream"] == 0
    assert serious["answer"] == 1
    assert dream["dream"] == 1
    closing, offline = result["unsolicited"]
    assert closing["model_calls"] == 0
    assert closing["replies"] == 0
    assert offline["model_calls"] == 1
    assert offline["replies"] == 0
    assert all(result["shared_ethos"].values())
