from collections.abc import Sequence

from friendbot.message_text import plural

MARKS = ("🍊", "🍉")
EMPTY = "⚪"
HEADS = ("1️⃣", "2️⃣", "3️⃣", "4️⃣", "5️⃣", "6️⃣", "7️⃣")
SLICE = "🍉"
EATEN = "▫️"

FOUR_USAGE = "🍊 Start Four in a Row with a friend: `?four @friend`."
FOUR_BUSY = "🍊 A Four in a Row game is already running in this channel."
FOUR_NONE = "🍊 No Four in a Row game is running here. Start one with `?four @friend`."
FOUR_WAIT = "🍊 It is not your turn. Capy watches the board."
FOUR_FULL = "🍊 That column is full or out of bounds. Pick an open column from 1 to 7."
FOUR_DRAW = "🤝 The board is full. A draw. Capy eats the pieces."
NIBBLE_BUSY = "🍉 A word is already open in this channel."
NIBBLE_HELP = (
    "Guess the word. Type one letter, or the whole word. "
    "Each miss lets capy eat a slice."
)
NIBBLE_WORDS = (
    "pigeon",
    "kettle",
    "pebble",
    "noodle",
    "bucket",
    "towel",
    "carrot",
    "goose",
    "spoon",
    "melon",
    "pillow",
    "biscuit",
    "dumpling",
    "mango",
    "cloud",
    "turtle",
    "soup",
    "raincoat",
    "sandwich",
    "lantern",
    "bathrobe",
    "mushroom",
    "cabbage",
    "walnut",
)


def four_board(cells: Sequence[Sequence[int]], rows: int) -> list[str]:
    lines = ["".join(HEADS[: len(cells)])]
    lines += [
        "".join(MARKS[col[row]] if row < len(col) else EMPTY for col in cells)
        for row in range(rows - 1, -1, -1)
    ]
    return lines


def four_text(names: tuple[str, str], board: Sequence[str], end: str) -> str:
    lines = [
        "## 🍊 Four in a Row",
        f"{MARKS[0]} **{names[0]}** against {MARKS[1]} **{names[1]}**",
        *board,
        end,
    ]
    return "\n".join(lines)


def four_turn(mark: str, name: str) -> str:
    return f"{mark} **{name}**, pick a column."


def four_win(mark: str, name: str) -> str:
    return f"🏆 {mark} **{name}** has four in a row. Capy nods at the board."


def four_others(names: tuple[str, str]) -> str:
    return f"🍊 This game is between {names[0]} and {names[1]}."


def four_stopped(name: str) -> str:
    return f"🍊 {name} ended the Four in a Row game."


def four_news(winner: str, loser: str) -> str:
    return f"{winner} beat {loser} at four in a row."


def nibble_text(shown: str, left: int, eaten: int, missed: Sequence[str]) -> str:
    plate = SLICE * left + EATEN * eaten
    misses = f" · Missed: {', '.join(missed)}" if missed else ""
    return "\n".join(["## 🍉 Nibble", NIBBLE_HELP, f"`{shown}`", f"{plate}{misses}"])


def nibble_win(name: str, word: str, left: int) -> str:
    return (
        f"🍉 **{name}** finished the word: **{word}**. "
        f"Capy shares the last {plural(left, 'slice')}."
    )


def nibble_loss(word: str, *, slow: bool) -> str:
    start = "No guess came. Capy ate the rest." if slow else "Capy ate the whole melon."
    return f"🍉 {start} The word was **{word}**."


def nibble_cancelled(name: str, word: str) -> str:
    return f"🍉 {name} stopped the word. It was **{word}**."
