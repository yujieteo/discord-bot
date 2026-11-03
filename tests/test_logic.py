import random

import pytest

from friendbot.choose import parse_choices
from friendbot.dice import parse_dice, roll_dice
from friendbot.duels import duel_outcome, duel_scores


def test_parse_dice_valid() -> None:
    assert parse_dice("2d6") == (2, 6)
    assert parse_dice(" 10D20 ") == (10, 20)


@pytest.mark.parametrize(
    "text", ["", "d6", "2d", "2x6", "0d6", "101d6", "2d1", "2d1001", "-1d6"]
)
def test_parse_dice_invalid(text: str) -> None:
    with pytest.raises(ValueError, match=r"\w"):
        parse_dice(text)


def test_roll_dice_range_and_count() -> None:
    results = roll_dice(50, 6, random.Random(1))
    assert len(results) == 50
    assert all(1 <= value <= 6 for value in results)


def test_roll_dice_uses_injected_source() -> None:
    assert roll_dice(3, 6, random.Random(7)) == roll_dice(3, 6, random.Random(7))


def test_parse_choices() -> None:
    assert parse_choices("pizza, sushi ,tacos") == ["pizza", "sushi", "tacos"]
    assert parse_choices("a,, ,b") == ["a", "b"]


@pytest.mark.parametrize("text", ["", "  ", ",", " , ,"])
def test_parse_choices_empty(text: str) -> None:
    with pytest.raises(ValueError, match=r"\w"):
        parse_choices(text)


def test_duel_scores_range() -> None:
    rng = random.Random(3)
    scores = [value for _ in range(500) for value in duel_scores(rng)]
    assert min(scores) >= 1
    assert max(scores) <= 100
    assert 1 in scores
    assert 100 in scores


def test_duel_outcome() -> None:
    assert duel_outcome(82, 47) == "win"
    assert duel_outcome(47, 82) == "loss"
    assert duel_outcome(50, 50) == "draw"
