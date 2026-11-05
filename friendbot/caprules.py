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
FAINT_SECONDS = 60
FAINT_GUARD_SECONDS = 6 * HOUR
FAINT_CHANCE = 0.01
LOSS_SHARE = 10
HUNGER_FLOOR_SHARE = 5
BEG_SHARE = 5
MAX_BEG_STEP = 3
DREAM_SECONDS = 20 * 60


def clamp(value: int, low: int, high: int) -> int:
    assert low <= high, "clamp bounds must be ordered"
    result = max(low, min(high, value))
    assert low <= result <= high, "result must lie within the bounds"
    return result


def osrs_xp(number: int) -> int:
    assert number >= 1, "level number starts at one"
    total = sum(int(n + 300 * 2 ** (n / 7)) for n in range(1, number)) // 4
    assert total >= 0, "xp must not be negative"
    return total


OSRS_TOP_XP = osrs_xp(MAX_LEVEL)
LEVEL_XP = tuple(
    -(-osrs_xp(number) * TOP_XP // OSRS_TOP_XP) for number in range(1, MAX_LEVEL + 1)
)
START_XP = LEVEL_XP[START_LEVEL - 1]


def max_hp(number: int) -> int:
    top = max(BASE_MAX_HP, LEVEL_XP[clamp(number, 1, MAX_LEVEL) - 1])
    assert top >= BASE_MAX_HP, "max hp never drops below the base"
    assert top >= MIN_HP, "max hp must allow the minimum hp"
    return top


def scale(value: int, number: int) -> int:
    assert BASE_MAX_HP > 0, "base max hp must be positive"
    scaled = round(value * max_hp(number) / BASE_MAX_HP)
    assert (scaled >= 0) == (value >= 0), "scaling keeps the sign"
    return scaled


def decay_hp(number: int) -> int:
    assert DECAY_STEPS > 0, "decay steps must be positive"
    loss = -(-max_hp(number) // DECAY_STEPS)
    assert 0 < loss <= max_hp(number), "decay loss is a share of max hp"
    return loss


def hunger_floor(number: int) -> int:
    assert HUNGER_FLOOR_SHARE > 0, "floor share must be positive"
    floor = -(-max_hp(number) // HUNGER_FLOOR_SHARE)
    assert 0 < floor <= max_hp(number), "floor is a share of max hp"
    return floor


def loss_cap(number: int) -> int:
    assert LOSS_SHARE > 0, "loss share must be positive"
    cap = max_hp(number) // LOSS_SHARE
    assert 0 < cap <= max_hp(number), "cap is a share of max hp"
    return cap


def decay(hp: int, since: int, now: int, number: int) -> tuple[int, int]:
    steps = max(0, now - since) // DECAY_SECONDS
    lowered = max(hp - decay_hp(number) * steps, min(hp, hunger_floor(number)))
    assert lowered <= hp, "decay never raises hp"
    assert steps >= 0, "decay steps must not be negative"
    return lowered, since + steps * DECAY_SECONDS


def faint_allowed(last: int | None, now: int) -> bool:
    assert FAINT_GUARD_SECONDS > 0, "faint guard must be positive"
    allowed = last is None or now - last >= FAINT_GUARD_SECONDS
    assert last is not None or allowed, "a first faint is always allowed"
    return allowed


def faint_rolled(change: int, roll: float) -> bool:
    assert 0 <= FAINT_CHANCE <= 1, "faint chance must be a probability"
    rolled = change < 0 and roll < FAINT_CHANCE
    assert change < 0 or not rolled, "only losses can faint"
    return rolled


def gift_hp(
    score: int, *, food: bool, wish: bool, number: int, rng: random.Random
) -> int:
    assert GIFT_MIN < 0 < GIFT_MAX, "gift bounds must straddle zero"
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
    result = max(scale(clamp(hp, GIFT_MIN, GIFT_MAX), number), -loss_cap(number))
    assert result >= -loss_cap(number), "loss never exceeds the cap"
    return result


def play_hp(*, won: bool, number: int) -> int:
    assert WIN_HP > 0 > LOSS_HP, "a win gains and a loss costs"
    change = scale(WIN_HP if won else LOSS_HP, number)
    assert (change > 0) == won, "play hp sign follows the result"
    return change


def level(xp: int) -> int:
    assert len(LEVEL_XP) == MAX_LEVEL, "one xp threshold per level"
    result = sum(xp >= need for need in LEVEL_XP[1:]) + 1
    assert 1 <= result <= MAX_LEVEL, "level must be in range"
    return result


def next_level_xp(number: int) -> int | None:
    assert len(LEVEL_XP) == MAX_LEVEL, "one xp threshold per level"
    needed = LEVEL_XP[number] if number < MAX_LEVEL else None
    assert needed is None or needed >= 0, "xp threshold must not be negative"
    return needed


def gift_xp(score: int) -> int:
    assert MAX_SCORE > 0, "max score must be positive"
    xp = clamp(score, 0, MAX_SCORE)
    assert 0 <= xp <= MAX_SCORE, "xp must be a valid score"
    return xp


def level_name(number: int) -> str:
    words = [
        ADJECTIVES[bit % len(ADJECTIVES)]
        for bit in range(number.bit_length())
        if number >> bit & 1
    ]
    assert len(ADJECTIVES) > 0, "adjectives must exist"
    name = " ".join([*reversed(words), "Capy"])
    assert name.endswith("Capy"), "every level name ends in Capy"
    return name


def mood(hp: int, recent: list[int], number: int) -> str:
    index = sum(hp > scale(limit, number) for limit in MOOD_HP)
    change = sum(recent)
    if change >= scale(RECENT_GOOD, number):
        index += 1
    elif change <= scale(RECENT_BAD, number):
        index -= 1
    assert len(MOODS) == len(MOOD_HP) + 1, "one mood per hp band"
    chosen = MOODS[clamp(index, 0, len(MOODS) - 1)]
    assert chosen in MOODS, "mood must be a known mood"
    return chosen


@dataclass(frozen=True)
class Beg:
    last: int | None
    step: int


def hungry(hp: int, top: int) -> bool:
    assert BEG_SHARE > 0, "beg share must be positive"
    hunger = hp * BEG_SHARE < top
    assert top > 0 or not hunger or hp < 0, "hunger needs a positive top"
    return hunger


def next_beg(hp: int, top: int, beg: Beg, now: int) -> Beg | None:
    assert MAX_BEG_STEP > 0, "beg steps must be positive"
    assert beg.step >= 0, "beg step must not be negative"
    if not hungry(hp, top):
        return None
    if beg.last is None:
        return Beg(now, 0)
    if now - beg.last < HOUR << beg.step:
        return None
    following = Beg(now, min(beg.step + 1, MAX_BEG_STEP))
    assert following.step >= 1, "a repeat beg raises the step"
    return following


COMBO_SECONDS = 2 * 60
COMBO_MULTIPLIERS = (1.0, 1.5, 2.0, 3.0)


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
    assert COMBO_SECONDS > 0, "combo window must be positive"
    step = min(combo.step + 1, len(COMBO_MULTIPLIERS) - 1) if chained else 0
    assert 0 <= step < len(COMBO_MULTIPLIERS), "combo step must be in range"
    return Combo(step, now, user)


def combo_hp(change: int, step: int) -> int:
    assert len(COMBO_MULTIPLIERS) > 0, "multipliers must exist"
    boosted = round(change * COMBO_MULTIPLIERS[step]) if change > 0 else change
    assert change <= 0 or boosted >= change, "combos never shrink a gain"
    return boosted


def at_hour(local: datetime, hour: int) -> int:
    assert hour >= 0, "hour must not be negative"
    stamp = int(local.replace(hour=hour, minute=0, second=0, microsecond=0).timestamp())
    assert stamp >= 0 or hour >= 0, "stamp must be computed"
    return stamp


def diary_slot(local: datetime, rng: random.Random) -> int | None:
    low = max(at_hour(local, DIARY_START_HOUR), int(local.timestamp()))
    high = at_hour(local, DIARY_END_HOUR)
    assert DIARY_START_HOUR < DIARY_END_HOUR, "diary window must be ordered"
    if low >= high:
        return None
    slot = rng.randint(low, high)
    assert low <= slot <= high, "slot lies in the window"
    return slot


def chat_due(last: int | None, now: int, roll: float) -> bool:
    assert 0 <= CHAT_CHANCE <= 1, "chat chance must be a probability"
    due = roll < CHAT_CHANCE and (last is None or now - last >= CHAT_GAP)
    assert roll < CHAT_CHANCE or not due, "chat needs a passing roll"
    return due


def dream_due(last: tuple[int, int] | None, wake: int, now: int) -> bool:
    assert DREAM_SECONDS > 0, "dream gap must be positive"
    due = last is None or last[0] != wake or now - last[1] >= DREAM_SECONDS
    assert last is not None or due, "a first dream is always due"
    return due
