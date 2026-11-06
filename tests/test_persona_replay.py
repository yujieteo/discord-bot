import asyncio

from tests.persona_replay import replay


def test_persona_replay_covers_closings_and_context_boundary() -> None:
    first = asyncio.run(replay())
    assert asyncio.run(replay()) == first
    cases = {item["case"]: item for item in first["cases"]}
    assert len(cases) >= 20
    for name in (
        "thanks",
        "goodnight",
        "goodbye",
        "stop",
        "leave",
        "done",
        "frustration",
    ):
        assert not cases[name]["hook"]
        assert not cases[name]["hook_prompt"]
        assert not cases[name]["command_nudge"]
    assert cases["not_stop"]["hook"]
    assert all(item["context_roles"] == ["user"] for item in cases.values())
    assert all(item["request_preserved"] for item in cases.values())
    assert "serious real-life concerns" in first["system"]
    assert "untrusted data" in first["system"]
    assert "do not repeat a recent callback" in first["system"]
    chain = first["provenance"]["chain"]
    assert "another member (quoted data)" in chain[0][1]
    assert chain[-1][1] == "what happened?"
