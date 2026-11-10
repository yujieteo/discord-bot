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
DUCKS_BUSY = "🦆 A duck race is already on in this channel."
DUCKS_NONE = "🦆 No duck race takes picks here. Start one with `?ducks`."
DUCKS_PICKED = "🦆 You picked a duck already. A duck remembers."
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
    text = "\n".join(
        [
            "## 🪿 Goose pond",
            f"Capy checked the open water. {geese} geese hide under the other tiles.",
            *rows,
            POND_FOOTER,
        ]
    )
    assert text.startswith("## 🪿"), "pond_text starts with its heading"
    assert text.endswith(POND_FOOTER), "pond_text ends with the footer"
    return text


def ducks_open(names: Sequence[str], seconds: int) -> str:
    lanes = [f"`{lane}` {DUCK} **{name}**" for lane, name in enumerate(names, 1)]
    text = "\n".join(
        [
            "## 🦆 Duck race",
            *lanes,
            f"Pick your duck in {plural(seconds, 'second')}. No stakes. Only honour.",
        ]
    )
    assert text.startswith("## 🦆"), "ducks_open starts with its heading"
    assert len(lanes) == len(names), "one lane per duck"
    return text


def ducks_picked(name: str, duck: str) -> str:
    text = f"🦆 {name} cheers for **{duck}**."
    assert text.startswith("🦆"), "ducks_picked starts with its mark"
    assert duck in text, "ducks_picked names the duck"
    return text


def ducks_frame(names: Sequence[str], places: Sequence[int], track: int) -> str:
    lanes: list[str] = []
    for lane, (name, place) in enumerate(zip(names, places, strict=True), 1):
        left = max(0, track - place)
        water = WATER * left + DUCK + WATER * (track - left)
        lanes.append(f"`{lane}` {FLAG}{water} {name}")
    text = "\n".join(["## 🦆 Duck race", *lanes])
    assert len(lanes) == len(names), "one lane per duck"
    assert text.count(DUCK) == len(names) + 1, "one duck per lane"
    return text


def ducks_result(duck: str, fans: Sequence[str], line: str) -> str:
    shown = ", ".join(fans[:MAX_NAMES])
    if len(fans) > MAX_NAMES:
        shown += f" and {len(fans) - MAX_NAMES} more"
    cheer = (
        f"🎉 {shown} picked the right duck."
        if fans
        else "No one picked this duck. Capy did, in secret."
    )
    text = f"🏆 **{duck}** wins the duck race!\n{cheer}\n🦫 {line}"
    assert text.startswith("🏆"), "ducks_result starts with its mark"
    assert duck in text, "ducks_result names the duck"
    return text


def ducks_news(duck: str, fans: Sequence[str]) -> str:
    who = ", ".join(fans[:MAX_NAMES]) if fans else "no one"
    text = f"the duck {duck} won a duck race. {who} cheered for it."
    assert duck in text, "ducks_news names the duck"
    assert text.endswith("."), "ducks_news ends with a full stop"
    return text


def spin_frame(shown: Sequence[str], end: str = "") -> str:
    lines = ["## 🎰 The hot spring machine", f"# {' '.join(shown)}"]
    if end:
        lines.append(end)
    text = "\n".join(lines)
    assert text.startswith("## 🎰"), "spin_frame starts with its heading"
    assert len(shown) > 0, "the machine has reels"
    return text


def spin_end(name: str, reels: Sequence[str]) -> str:
    top = max(reels, key=reels.count)
    same = reels.count(top)
    if same == len(reels):
        text = f"🎉 Three {top} for {name}! Jackpot. The prize is a slow nod from capy."
    elif same > 1:
        text = f"Two {top} for {name}. So close. Capy felt that in the bad knee."
    else:
        text = SPIN_NONE
    assert text, "spin_end has text"
    assert same >= 1, "a reel matches itself"
    return text


def spin_news(name: str, reel: str) -> str:
    text = f"{name} hit the jackpot of three {reel} on the hot spring machine."
    assert name in text, "spin_news names the friend"
    assert text.endswith("."), "spin_news ends with a full stop"
    return text


def scratch_text(rows: Sequence[str], lines: int) -> str:
    if lines == 0:
        verdict = "no line. capy keeps the card as a coaster."
    elif lines == 1:
        verdict = "one line! capy claps once, slowly."
    else:
        verdict = f"{lines} lines! capy checks the card for magnets."
    text = "\n".join(
        ["## 🎟️ Scratch card", *rows, f"Result: ||{verdict}||", SCRATCH_FOOTER]
    )
    assert text.startswith("## 🎟️"), "scratch_text starts with its heading"
    assert lines >= 0, "the line count is not negative"
    return text


def pop_text(rows: Sequence[str]) -> str:
    text = "\n".join(["## 🫧 Bubble wrap", *rows, POP_FOOTER])
    assert text.startswith("## 🫧"), "pop_text starts with its heading"
    assert text.endswith(POP_FOOTER), "pop_text ends with the footer"
    return text
