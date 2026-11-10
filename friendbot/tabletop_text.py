from collections.abc import Sequence

from friendbot.message_text import plural

MARKS = ("🍊", "🍉")
EMPTY = "⚪"
HEADS = ("1️⃣", "2️⃣", "3️⃣", "4️⃣", "5️⃣", "6️⃣", "7️⃣")
SLICE = "🍉"
EATEN = "▫️"

FOUR_USAGE = "🍊 Start four in a row with a friend: `?four @friend`."
FOUR_BUSY = "🍊 A game of four in a row is already on in this channel."
FOUR_NONE = "🍊 No game of four in a row is on here. Start one: `?four @friend`."
FOUR_WAIT = "🍊 It is not your turn. Capy watches the board."
FOUR_FULL = "🍊 That column is full, or it is not on the board."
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
    assert len(lines) == rows + 1, "one line per row, and the heads"
    return lines


def four_text(names: tuple[str, str], board: Sequence[str], end: str) -> str:
    lines = [
        "## 🍊 Four in a row",
        f"{MARKS[0]} **{names[0]}** against {MARKS[1]} **{names[1]}**",
        *board,
        end,
    ]
    text = "\n".join(lines)
    assert text.startswith("## 🍊"), "four_text starts with its heading"
    assert text.endswith(end), "four_text ends with the state"
    return text


def four_turn(mark: str, name: str) -> str:
    text = f"{mark} **{name}**, pick a column."
    assert text.startswith(mark), "four_turn starts with the mark"
    assert name in text, "four_turn names the player"
    return text


def four_win(mark: str, name: str) -> str:
    text = f"🏆 {mark} **{name}** has four in a row. Capy nods at the board."
    assert text.startswith("🏆"), "four_win starts with its mark"
    assert name in text, "four_win names the winner"
    return text


def four_others(names: tuple[str, str]) -> str:
    text = f"🍊 This game is between {names[0]} and {names[1]}."
    assert text.startswith("🍊"), "four_others starts with its mark"
    assert names[0] in text, "four_others names the players"
    return text


def four_news(winner: str, loser: str) -> str:
    text = f"{winner} beat {loser} at four in a row."
    assert winner in text, "four_news names the winner"
    assert text.endswith("."), "four_news ends with a full stop"
    return text


def nibble_text(shown: str, left: int, eaten: int, missed: Sequence[str]) -> str:
    plate = SLICE * left + EATEN * eaten
    misses = f" · Missed: {', '.join(missed)}" if missed else ""
    text = "\n".join(["## 🍉 Nibble", NIBBLE_HELP, f"`{shown}`", f"{plate}{misses}"])
    assert text.startswith("## 🍉"), "nibble_text starts with its heading"
    assert left >= 0, "slices are not negative"
    return text


def nibble_win(name: str, word: str, left: int) -> str:
    text = (
        f"🍉 **{name}** finished the word: **{word}**. "
        f"Capy shares the last {plural(left, 'slice')}."
    )
    assert text.startswith("🍉"), "nibble_win starts with its mark"
    assert word in text, "nibble_win shows the word"
    return text


def nibble_loss(word: str, *, slow: bool) -> str:
    start = "No guess came. Capy ate the rest." if slow else "Capy ate the whole melon."
    text = f"🍉 {start} The word was **{word}**."
    assert text.startswith("🍉"), "nibble_loss starts with its mark"
    assert word in text, "nibble_loss shows the word"
    return text
