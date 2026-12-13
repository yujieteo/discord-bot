from collections.abc import Sequence

from friendbot.message_text import plural

GOOSE = "🪿"
WATER = "🟦"
COUNTS = ("1️⃣", "2️⃣", "3️⃣", "4️⃣", "5️⃣", "6️⃣", "7️⃣", "8️⃣")
DUCK = "🦆"
FLAG = "🏁"
MAX_NAMES = 8

POND_FOOTER = (
    "-# Tap a tile to step on it. A number counts the geese next to it. "
    f"{WATER} is safe water. Wake no goose."
)
REELS = ("🍊", "🍉", "🦆", "🪿", "🫧", "🧦")
HIDDEN = "❔"
BUBBLE = "🫧"
SCRATCH_SYMBOLS = ("🍊", "🍊", "🍉", "🍉", "🦆", "🪿", "🧦")
SCRATCH_FOOTER = "-# Scratch all nine tiles first. Then look at the result."
POP_FOOTER = "-# One bubble hides a duck. Pop with care."
SPIN_NONE = "Nothing lines up. The machine thanks you for the exercise."
DUCKS_BUSY = "🦆 A duck race is already running in this channel."
DUCKS_NONE = "🦆 No duck race is open for picks here. Start one with `?ducks`."
DUCKS_PICKED = "🦆 You already picked a duck. A duck remembers."
DUCKS_NO_GO = "🦆 Pick a duck first (or be the race starter) to start early."
DUCKS_NO_CANCEL = "🦆 Only the person who started the duck race can cancel it."
DUCK_NAMES = (
    "Gerald",
    "Soup",
    "Madam Quack",
    "Pebble",
    "Toast",
    "Sir Paddles",
    "Beans",
    "Nugget",
    "Waddles",
    "Dumpling",
    "Mango",
    "Biscuit",
    "Noodle",
    "The Mayor",
    "Puddle",
    "Kevin",
)
DUCK_LINES = (
    "capy saw it coming. capy sees most things coming. they are slow.",
    "a fair race. the other ducks ask for a recount anyway.",
    "the winner gets one pea. the pea is already eaten.",
    "capy held the flag. capy also held the orange. a busy day.",
    "no duck was hurried. two ducks were encouraged.",
)


def pond_text(rows: Sequence[str], geese: int) -> str:
    verb = "hides" if geese == 1 else "hide"
    return "\n".join(
        [
            "## 🪿 Goose pond",
            f"Capy checked the open water. {plural(geese, 'goose')} {verb} "
            "under the other tiles.",
            *rows,
            POND_FOOTER,
        ]
    )


def ducks_open(names: Sequence[str], seconds: int) -> str:
    lanes = [f"`{lane}` {DUCK} **{name}**" for lane, name in enumerate(names, 1)]
    return "\n".join(
        [
            "## 🦆 Duck race",
            *lanes,
            f"Pick your duck in {plural(seconds, 'second')}. No stakes. Only honour.",
        ]
    )


def ducks_picked(name: str, duck: str) -> str:
    return f"🦆 {name} cheers for **{duck}**."


def ducks_invalid(lanes: int) -> str:
    return (
        f"🦆 Pick a duck lane from 1 to {lanes} (or type a duck's name). "
        "Use `?ducks go` to start early."
    )


def ducks_started(name: str) -> str:
    return f"🏁 {name} started the duck race early!"


def ducks_cancelled(name: str) -> str:
    return f"🦆 {name} cancelled the duck race."


def ducks_frame(names: Sequence[str], places: Sequence[int], track: int) -> str:
    lanes: list[str] = []
    for lane, (name, place) in enumerate(zip(names, places, strict=True), 1):
        left = max(0, track - place)
        water = WATER * left + DUCK + WATER * (track - left)
        lanes.append(f"`{lane}` {FLAG}{water} {name}")
    return "\n".join(["## 🦆 Duck race", *lanes])


def ducks_result(duck: str, fans: Sequence[str], line: str) -> str:
    shown = ", ".join(fans[:MAX_NAMES])
    if len(fans) > MAX_NAMES:
        shown += f" and {len(fans) - MAX_NAMES} more"
    cheer = (
        f"🎉 {shown} picked the right duck."
        if fans
        else "No one picked this duck. Capy did, in secret."
    )
    return f"🏆 **{duck}** wins the duck race!\n{cheer}\n🦫 {line}"


def ducks_news(duck: str, fans: Sequence[str]) -> str:
    who = ", ".join(fans[:MAX_NAMES]) if fans else "no one"
    return f"the duck {duck} won a duck race. {who} cheered for it."


def spin_frame(shown: Sequence[str], end: str = "") -> str:
    lines = ["## 🎰 The hot spring machine", f"# {' '.join(shown)}"]
    if end:
        lines.append(end)
    return "\n".join(lines)


def spin_end(name: str, reels: Sequence[str]) -> str:
    top = max(reels, key=reels.count)
    same = reels.count(top)
    if same == len(reels):
        text = f"🎉 Three {top} for {name}! Jackpot. The prize is a slow nod from capy."
    elif same > 1:
        text = f"Two {top} for {name}. So close. Capy felt that in the bad knee."
    else:
        text = SPIN_NONE
    return text


def spin_news(name: str, reel: str) -> str:
    return f"{name} hit the jackpot of three {reel} on the hot spring machine."


def scratch_text(rows: Sequence[str], lines: int) -> str:
    if lines == 0:
        verdict = "no line. capy keeps the card as a coaster."
    elif lines == 1:
        verdict = "one line! capy claps once, slowly."
    else:
        verdict = f"{lines} lines! capy checks the card for magnets."
    return "\n".join(
        ["## 🎟️ Scratch card", *rows, f"Result: ||{verdict}||", SCRATCH_FOOTER]
    )


def pop_text(rows: Sequence[str]) -> str:
    return "\n".join(["## 🫧 Bubble wrap", *rows, POP_FOOTER])
