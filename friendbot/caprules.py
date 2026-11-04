import random
from dataclasses import dataclass
from datetime import datetime

START_HP = 100
MIN_HP = 1
BASE_MAX_HP = 300
MAX_LEVEL = 110
START_LEVEL = 15
TOP_XP = 200_000
DECAY_SECONDS = 10 * 60
DECAY_STEPS = 6
GIFT_MIN = -300
GIFT_MAX = 50
MAX_SCORE = 10
NEUTRAL_SCORE = 5
FOOD_BONUS = 5
DEEP_CHANCE = 0.12
DEEP_HP = 100
DEEP_ALPHA = 4
LOSE_CHANCE = 0.49
SCORE_STEP = 0.015
SMALL_LOSS = 30
GAIN_LOW = 22
WIN_HP = 10
LOSS_HP = -3
DIARY_START_HOUR = 10
DIARY_END_HOUR = 22
CHAT_CHANCE = 0.37
CHAT_GAP = 15 * 60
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
GRUDGE_SECONDS = 24 * HOUR
SUE_MIN = 10 * 60
SUE_MAX = 120 * 60
WAKE_HP = 100
BEG_SHARE = 5
MAX_BEG_STEP = 3
DREAM_SECONDS = 20 * 60


def clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def osrs_xp(number: int) -> int:
    return sum(int(n + 300 * 2 ** (n / 7)) for n in range(1, number)) // 4


OSRS_TOP_XP = osrs_xp(MAX_LEVEL)
LEVEL_XP = tuple(
    -(-osrs_xp(number) * TOP_XP // OSRS_TOP_XP) for number in range(1, MAX_LEVEL + 1)
)
START_XP = LEVEL_XP[START_LEVEL - 1]


def max_hp(number: int) -> int:
    return max(BASE_MAX_HP, LEVEL_XP[clamp(number, 1, MAX_LEVEL) - 1])


def scale(value: int, number: int) -> int:
    return round(value * max_hp(number) / BASE_MAX_HP)


def decay_hp(number: int) -> int:
    return -(-max_hp(number) // DECAY_STEPS)


def decay(hp: int, since: int, now: int, number: int) -> tuple[int, int]:
    steps = max(0, now - since) // DECAY_SECONDS
    steps = min(steps, -(-hp // decay_hp(number)))
    return max(0, hp - decay_hp(number) * steps), since + steps * DECAY_SECONDS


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


COMBO_SECONDS = 2 * 60
COMBO_MULTIPLIERS = (1.0, 1.5, 2.0, 3.0)
SPIN_MIN = 3
SPIN_MAX = 5
NEAR_MISS_CHANCE = 0.25


@dataclass(frozen=True)
class Combo:
    step: int
    last: int | None
    user: int | None


NO_COMBO = Combo(0, None, None)


def next_combo(combo: Combo, user: int, now: int) -> Combo:
    chained = (
        combo.last is not None
        and now - combo.last <= COMBO_SECONDS
        and user != combo.user
    )
    step = min(combo.step + 1, len(COMBO_MULTIPLIERS) - 1) if chained else 0
    return Combo(step, now, user)


def combo_hp(change: int, step: int) -> int:
    return round(change * COMBO_MULTIPLIERS[step])


def gift_range(number: int, step: int) -> tuple[int, int]:
    return (
        combo_hp(scale(GIFT_MIN, number), step),
        combo_hp(scale(GIFT_MAX, number), step),
    )


def near_misses(change: int, high: int, kill: int | None) -> list[int]:
    found: list[int] = []
    if change < high - 1:
        found.append(high - 1)
    if kill is not None and change > kill + 1:
        found.append(kill + 1)
    return found


def spin_numbers(
    change: int, low: int, high: int, kill: int | None, rng: random.Random
) -> list[int]:
    spins = [rng.randint(low, high) for _ in range(rng.randint(SPIN_MIN, SPIN_MAX))]
    near = near_misses(change, high, kill)
    if near and rng.random() < NEAR_MISS_CHANCE:
        spins[-1] = rng.choice(near)
    return spins


def at_hour(local: datetime, hour: int) -> int:
    return int(local.replace(hour=hour, minute=0, second=0, microsecond=0).timestamp())


def diary_slot(local: datetime, rng: random.Random) -> int | None:
    low = max(at_hour(local, DIARY_START_HOUR), int(local.timestamp()))
    high = at_hour(local, DIARY_END_HOUR)
    if low >= high:
        return None
    return rng.randint(low, high)


def chat_due(last: int | None, now: int, roll: float) -> bool:
    return roll < CHAT_CHANCE and (last is None or now - last >= CHAT_GAP)


def dream_due(last: tuple[int, int] | None, wake: int, now: int) -> bool:
    return last is None or last[0] != wake or now - last[1] >= DREAM_SECONDS
