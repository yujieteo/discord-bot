import random
from datetime import UTC, datetime

from friendbot.messages import mission_text
from friendbot.missions import mission_day, pick_mission, pick_target, pick_witness
from friendbot.storage import Mission, Store


def test_day_resets_at_midnight_singapore() -> None:
    before = datetime(2026, 11, 4, 15, 59, tzinfo=UTC)
    after = datetime(2026, 11, 4, 16, 0, tzinfo=UTC)
    assert mission_day(before) == "2026-11-04"
    assert mission_day(after) == "2026-11-05"


def test_pick_mission_is_stable_per_user_and_day() -> None:
    missions = [Mission(i, f"m{i}") for i in range(1, 8)]
    first = pick_mission(missions, 1, "2026-11-04")
    assert first == pick_mission(missions, 1, "2026-11-04")
    days = {pick_mission(missions, 1, f"2026-11-{d:02d}") for d in range(1, 29)}
    assert len(days) > 1
    assert pick_mission([], 1, "2026-11-04") is None


def test_one_claim_per_day_even_if_rejected() -> None:
    store = Store(":memory:")
    assert store.start_claim(1, "2026-11-04", 2)
    assert store.resolve_claim(1, "2026-11-04", approved=False)
    assert not store.start_claim(1, "2026-11-04", 3)
    assert store.start_claim(1, "2026-11-05", 3)
    assert store.missions_done(1) == 0


def test_pick_witness() -> None:
    rng = random.Random(1)
    for _ in range(30):
        assert pick_witness([1, 2, 3], {3}, 1, rng) == 3
        assert pick_witness([1, 2, 3], set(), 1, rng) in {2, 3}
    assert pick_witness([1], {1}, 1, rng) is None


def test_pick_target_is_stable_and_never_the_user() -> None:
    first = pick_target([1, 2, 3, 4], set(), 1, "2026-11-04")
    assert first in {2, 3, 4}
    assert pick_target([4, 3, 2, 1], set(), 1, "2026-11-04") == first
    assert pick_target([1, 2, 3], {3}, 1, "2026-11-04") == 3
    assert pick_target([1], set(), 1, "2026-11-04") is None


def test_target_is_fixed_for_the_day() -> None:
    store = Store(":memory:")
    assert store.fix_target(1, "2026-11-04", 2) == 2
    assert store.fix_target(1, "2026-11-04", 3) == 2
    assert store.fix_target(1, "2026-11-05", 3) == 3


def test_mission_text_names_the_target() -> None:
    assert mission_text("Wave at {target}.", "Bo") == "> Wave at Bo."
    assert mission_text("Wave.", "Bo") == "> Wave.\nTarget: Bo"
    assert mission_text("Wave.", None) == "> Wave."
