import random

START_HP = 100
MIN_HP = 1
MAX_HP = 300
DECAY_SECONDS = 10 * 60
DECAY_HP = 20
GIFT_MIN = -10
GIFT_MAX = 50
MAX_SCORE = 10
NEUTRAL_SCORE = 5
FOOD_BONUS = 5
TAIL_SCALE = 5
WIN_HP = 10
LOSS_HP = -3
HP_PER_LEVEL = 100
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


def clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def clamp_hp(hp: int) -> int:
    return clamp(hp, MIN_HP, MAX_HP)


def decay(hp: int, since: int, now: int) -> tuple[int, int]:
    steps = max(0, now - since) // DECAY_SECONDS
    if steps == 0:
        return hp, since
    return clamp_hp(hp - DECAY_HP * steps), since + steps * DECAY_SECONDS


def tail_alpha(score: int) -> float:
    return 4.0 - 0.25 * clamp(score, 0, MAX_SCORE)


def gift_hp(score: int, *, food: bool, wish: bool, rng: random.Random) -> int:
    score = clamp(score, 0, MAX_SCORE)
    base = -8 + 2 * score + (FOOD_BONUS if food else 0)
    tail = TAIL_SCALE * (rng.paretovariate(tail_alpha(score)) - 1)
    hp = round(base + tail) + rng.randint(-3, 3)
    if wish and hp > 0:
        hp *= 2
    return clamp(hp, GIFT_MIN, GIFT_MAX)


def play_hp(*, won: bool) -> int:
    return WIN_HP if won else LOSS_HP


def level(eaten: int) -> int:
    return 1 + max(0, eaten) // HP_PER_LEVEL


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
