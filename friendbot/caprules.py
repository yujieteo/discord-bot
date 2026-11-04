import random
from dataclasses import dataclass

START_HP = 100
MIN_HP = 1
MAX_HP = 300
MAX_LEVEL = 110
START_LEVEL = 15
TOP_XP = 200_000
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
FAINT_SECONDS = HOUR
WAKE_HP = 100
BEG_SHARE = 5
MAX_BEG_STEP = 3


def clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def osrs_xp(number: int) -> int:
    return sum(int(n + 300 * 2 ** (n / 7)) for n in range(1, number)) // 4


OSRS_TOP_XP = osrs_xp(MAX_LEVEL)
LEVEL_XP = tuple(
    -(-osrs_xp(number) * TOP_XP // OSRS_TOP_XP) for number in range(1, MAX_LEVEL + 1)
)
START_XP = LEVEL_XP[START_LEVEL - 1]
DECAY_HP = -(-(MAX_HP - MIN_HP) // DECAY_STEPS)


def decay(hp: int, since: int, now: int) -> tuple[int, int]:
    steps = max(0, now - since) // DECAY_SECONDS
    if steps == 0:
        return hp, since
    hp = max(MIN_HP, hp - DECAY_HP * steps)
    return hp, since + steps * DECAY_SECONDS


def gift_hp(score: int, *, food: bool, wish: bool, rng: random.Random) -> int:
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
    return clamp(hp, GIFT_MIN, GIFT_MAX)


def play_hp(*, won: bool) -> int:
    return WIN_HP if won else LOSS_HP


def level(xp: int) -> int:
    return sum(xp >= need for need in LEVEL_XP[1:]) + 1


def next_level_xp(number: int) -> int | None:
    return LEVEL_XP[number] if number < MAX_LEVEL else None


def gift_xp(score: int) -> int:
    return clamp(score, 0, MAX_SCORE)


def level_name(number: int) -> str:
    words = [
        ADJECTIVES[bit % len(ADJECTIVES)]
        for bit in range(number.bit_length())
        if number >> bit & 1
    ]
    return " ".join([*reversed(words), "Capy"])


def mood(hp: int, recent: list[int]) -> str:
    index = sum(hp > limit for limit in MOOD_HP)
    change = sum(recent)
    if change >= RECENT_GOOD:
        index += 1
    elif change <= RECENT_BAD:
        index -= 1
    return MOODS[clamp(index, 0, len(MOODS) - 1)]


@dataclass(frozen=True)
class Beg:
    last: int | None
    step: int


def hungry(hp: int) -> bool:
    return hp * BEG_SHARE < MAX_HP


def next_beg(hp: int, beg: Beg, now: int) -> Beg | None:
    if not hungry(hp):
        return None
    if beg.last is None:
        return Beg(now, 0)
    if now - beg.last < HOUR << beg.step:
        return None
    return Beg(now, min(beg.step + 1, MAX_BEG_STEP))
