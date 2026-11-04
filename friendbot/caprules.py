import random
from dataclasses import dataclass

START_HP = 100
MIN_HP = 1
BASE_MAX_HP = 300
TOP_MAX_HP = 200_000
MAX_LEVEL = 110
DECAY_SECONDS = 10 * 60
DECAY_STEPS = 12
GIFT_MIN = -300
GIFT_MAX = 50
MAX_SCORE = 10
NEUTRAL_SCORE = 5
FOOD_BONUS = 5
DEEP_CHANCE = 0.06
DEEP_HP = 100
DEEP_ALPHA = 4
LOSE_CHANCE = 0.49
SCORE_STEP = 0.015
SMALL_LOSS = 30
GAIN_LOW = 22
WIN_HP = 10
LOSS_HP = -3
ADJECTIVES = (
    "Chill",
    "Fluffy",
    "Chonky",
    "Splashy",
    "Mighty",
    "Majestic",
    "Cosmic",
    "Legendary",
    "Divine",
    "Eternal",
)
MOODS = ("miserable", "grumpy", "okay", "happy", "joyful", "ecstatic")
MOOD_HP = (20, 60, 120, 200, 260)
RECENT_GOOD = 30
RECENT_BAD = -5
HOUR = 60 * 60
BEG_SHARE = 5
MAX_BEG_STEP = 3


def clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def osrs_xp(number: int) -> int:
    return sum(int(n + 300 * 2 ** (n / 7)) for n in range(1, number)) // 4


TOP_XP = osrs_xp(MAX_LEVEL)
LEVEL_HP = tuple(
    -(-osrs_xp(number) * TOP_MAX_HP // TOP_XP) for number in range(1, MAX_LEVEL + 1)
)


def level_hp(number: int) -> int:
    return LEVEL_HP[clamp(number, 1, MAX_LEVEL) - 1]


def max_hp(number: int) -> int:
    return max(BASE_MAX_HP, level_hp(number))


def clamp_hp(hp: int, top: int) -> int:
    return clamp(hp, MIN_HP, top)


def decay_hp(number: int) -> int:
    return -(-(max_hp(number) - MIN_HP) // DECAY_STEPS)


def decay(hp: int, since: int, now: int, number: int) -> tuple[int, int]:
    steps = max(0, now - since) // DECAY_SECONDS
    if steps == 0:
        return hp, since
    hp = max(MIN_HP, hp - decay_hp(number) * steps)
    return hp, since + steps * DECAY_SECONDS


def scale(value: int, number: int) -> int:
    return round(value * max_hp(number) / BASE_MAX_HP)


def gift_bounds(number: int) -> tuple[int, int]:
    return scale(GIFT_MIN, number), scale(GIFT_MAX, number)


def gift_hp(
    score: int, *, food: bool, wish: bool, number: int, rng: random.Random
) -> int:
    score = clamp(score, 0, MAX_SCORE)
    roll = rng.random()
    if roll < DEEP_CHANCE:
        hp = round(-DEEP_HP * rng.paretovariate(DEEP_ALPHA))
    elif roll < DEEP_CHANCE + LOSE_CHANCE - SCORE_STEP * score:
        hp = -rng.randint(1, SMALL_LOSS)
    else:
        hp = rng.randint(GAIN_LOW, GIFT_MAX)
    hp += FOOD_BONUS if food else 0
    if wish and hp > 0:
        hp *= 2
    return scale(clamp(hp, GIFT_MIN, GIFT_MAX), number)


def play_hp(*, won: bool, number: int) -> int:
    return scale(WIN_HP if won else LOSS_HP, number)


def level(eaten: int) -> int:
    return sum(eaten >= need for need in LEVEL_HP[1:]) + 1


def level_name(number: int) -> str:
    words = [
        ADJECTIVES[bit % len(ADJECTIVES)]
        for bit in range(number.bit_length())
        if number >> bit & 1
    ]
    return " ".join([*reversed(words), "Capy"])


def mood(hp: int, recent: list[int], number: int) -> str:
    index = sum(hp > scale(limit, number) for limit in MOOD_HP)
    change = sum(recent)
    if change >= scale(RECENT_GOOD, number):
        index += 1
    elif change <= scale(RECENT_BAD, number):
        index -= 1
    return MOODS[clamp(index, 0, len(MOODS) - 1)]


@dataclass(frozen=True)
class Beg:
    last: int | None
    step: int


def hungry(hp: int, top: int) -> bool:
    return hp * BEG_SHARE < top


def next_beg(hp: int, top: int, beg: Beg, now: int) -> Beg | None:
    if not hungry(hp, top):
        return None
    if beg.last is None:
        return Beg(now, 0)
    if now - beg.last < HOUR << beg.step:
        return None
    return Beg(now, min(beg.step + 1, MAX_BEG_STEP))
