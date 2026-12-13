from collections.abc import Sequence

from friendbot.capy_messages import hp_bar
from friendbot.message_text import plural

MARKS = ("🅰️", "🅱️")
MAX_NAMES = 8

WYR_BUSY = "🤔 A question is already open in this channel."
WYR_NONE = "🤔 No question is open here. Start one with `?wyr`."
WYR_VOTED = "🤔 You already picked. No way back."
WYR_NO_GO = "🤔 Pick a side first (or be the one who asked) to close early."
WYR_NO_CANCEL = "🤔 Only the person who started this question can cancel it."
WYR_USAGE = (
    "🤔 `?wyr` asks a question. Ask your own with `?wyr <one thing> or <other thing>`. "
    "`?wyr go` closes early and `?wyr stop` cancels."
)
WYR_LINES = (
    "capy picked fast. capy regrets nothing. capy regrets very little in general.",
    "the other one has stairs in it. capy is sure of this.",
    "capy asked the orange. the orange picked. capy only reports.",
    "this one works from inside the hot spring. so this one.",
    "capy would explain, but it is nap time in four seconds.",
)
WYR_QUESTIONS = (
    ("have a duck follow you forever", "always smell a little of soup"),
    ("speak only in whispers", "speak only in announcements"),
    ("have hands for feet", "have feet for hands"),
    ("fight one goose the size of a horse", "fight fifty horses the size of a goose"),
    ("know every language", "talk to one very rude pigeon"),
    ("live in the hot spring", "live on the orange"),
    ("sneeze glitter", "hiccup tiny bubbles"),
    ("have a personal cloud that rains on you", "have a sun that follows too close"),
    ("always be ten minutes late", "always be two hours early"),
    ("eat only round food", "eat only square food"),
    ("have a tail", "have a very small trunk"),
    ("be the best at a game no one plays", "be the worst at a game all play"),
    ("own a boat that cannot float", "own a car that only goes back"),
    ("wear wet socks for a week", "wear a hat of jelly for a day"),
    ("have every door creak at you", "have every chair sigh when you sit"),
    ("be able to pause rain", "be able to fast forward queues"),
    ("have a fridge that judges you", "have a mirror that gives bad advice"),
    ("be famous among ducks", "be feared by geese"),
    ("always know the time", "always know where the nearest snack is"),
    ("nap for one hour each noon", "sleep one hour less each night"),
    ("only walk sideways", "only walk in slow motion"),
    ("have soup for rain", "have bread for snow"),
    ("lose every coin toss", "win every argument with a toddler"),
    ("read minds, but only of cats", "fly, but only as high as a table"),
)

SPLASH_USAGE = "💦 Start a splash race with a friend: `?splash @friend`."
SPLASH_BUSY = "💦 A splash race is already running in this channel."
SPLASH_NONE = "💦 No splash race is waiting for you here."
SPLASH_ALREADY_READY = "💦 The race is already underway! Wait for **SPLASH**."
SPLASH_WAIT = (
    "💦 Paws on the edge of the hot spring. Wait for capy.\n"
    "Hit **SPLASH** when capy says it. Too early loses."
)
SPLASH_NOW = "## 💦 SPLASH!"
SPLASH_SLEEP = "💦 No one jumped. Capy takes the hot spring for itself."

ROLL_USAGE = "🎲 Roll dice like `?roll 2d6`. At most 10 dice with 2 to 100 sides."
ROLL_HIGH = "capy checks the dice for magnets."
ROLL_LOW = "capy pats the dice. the dice tried."
FLIP_SIDES = ("Heads", "Tails")
FLIP_EDGE = "🪙 The coin lands on its edge. Capy did that. Flip again."
CHOOSE_USAGE = "👉 Give capy two or more things: `?choose pizza, soup, nap`."
CHOOSE_LINES = (
    "capy did not think about it. that is why it is right.",
    "the orange leaned that way.",
    "capy has a feeling. it is in the bad knee.",
    "the others had stairs.",
    "capy asked a duck. the duck was sure.",
)


def wyr_open(options: tuple[str, str], seconds: int) -> str:
    return (
        "## 🤔 Would You Rather"
        f"\n{MARKS[0]} **{options[0]}**\n{MARKS[1]} **{options[1]}**"
        f"\nPick a side in {plural(seconds, 'second')}."
    )


def wyr_voted(name: str, count: int) -> str:
    return f"🤔 {name} picked a side. {plural(count, 'pick')} so far."


def wyr_closed(name: str) -> str:
    return f"⏩ {name} closed the poll early."


def wyr_cancelled(name: str) -> str:
    return f"🤔 {name} cancelled the question."


def wyr_side(mark: str, option: str, names: Sequence[str], total: int) -> str:
    shown = ", ".join(names[:MAX_NAMES]) or "no one"
    bar = hp_bar(len(names), max(total, 1))
    return f"{mark} **{option}**\n{bar} {len(names)}: {shown}"


def wyr_results(sides: Sequence[str], capy: int, line: str) -> str:
    lines = ["## 🤔 Would You Rather — Results", *sides]
    lines.append(f"🦫 **Capy picks {MARKS[capy]}:** {line}")
    return "\n".join(lines)


def splash_open(challenger: str, friend: str, seconds: int) -> str:
    return (
        f"## 💦 Splash race\n{challenger} challenges {friend}. "
        "The first friend in the hot spring wins."
        f"\n{friend}, get ready in {plural(seconds, 'second')}."
    )


def splash_no_show(friend: str) -> str:
    return f"💦 {friend} did not come to the hot spring. No race."


def splash_waiting_for(friend: str) -> str:
    return f"💦 Waiting for **{friend}** to get ready."


def splash_not_ready(friend: str) -> str:
    return f"💦 Hold on — **{friend}** hasn't readied up yet."


def splash_cancelled(name: str) -> str:
    return f"💦 {name} cancelled the splash race."


def splash_early(loser: str, winner: str) -> str:
    return f"💦 {loser} jumps too early and slips. **{winner} wins.**"


def splash_win(winner: str, loser: str, seconds: float | None) -> str:
    elapsed = "" if seconds is None else f" in {seconds:.2f} s"
    return f"🏆 **{winner} splashes first**{elapsed}. {loser} is still dry."


def splash_news(winner: str, loser: str) -> str:
    return f"{winner} beat {loser} in a splash race at the hot spring."


def roll_text(name: str, dice: str, rolls: Sequence[int], sides: int) -> str:
    shown = " + ".join(str(n) for n in rolls)
    total = f"{shown} = **{sum(rolls)}**" if len(rolls) > 1 else f"**{rolls[0]}**"
    text = f"🎲 {name} rolls {dice}: {total}"
    if all(n == sides for n in rolls):
        text += f"\n🦫 {ROLL_HIGH}"
    elif all(n == 1 for n in rolls):
        text += f"\n🦫 {ROLL_LOW}"
    return text


def flip_text(name: str, side: str) -> str:
    return f"🪙 {name} flips a coin: **{side}.**"


def choose_text(option: str, line: str) -> str:
    return f"👉 Capy points at **{option}**.\n🦫 {line}"
