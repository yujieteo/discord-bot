from collections.abc import Sequence

from friendbot.message_text import plural

CUPS_WIN = "🥤 The orange! Capy claps very slowly."
CUPS_UNKNOWN = "🥤 That is not a cup. Capy keeps the orange."
HIGHLOW_UNKNOWN = "🃏 That is not `higher` or `lower`. Capy keeps the cards."
GAME_CANCELLED = "🎲 Game stopped. Capy puts the pieces away."
GAME_IGNORED_COMMAND = (
    "🎲 Bot command ignored — your game is still open. "
    "Type your answer, or `cancel` to stop."
)
DUCKS = "🦆"
DECOYS = ("🐸", "🐢", "🐟", "🐥", "🦢")


def cups_start(cups: int, seconds: int) -> str:
    return (
        f"🥤 Capy hides the orange under one of {cups} cups. "
        f"Type a number from 1 to {cups} in {plural(seconds, 'second')}."
    )


def cups_loss(cup: int) -> str:
    return f"🥤 Empty. The orange was under cup **{cup}**."


def highlow_start(card: int, high: int, seconds: int) -> str:
    return (
        f"🃏 Capy draws a **{card}** from 1 to {high}. Is the next card "
        f"`higher` or `lower`? You have {plural(seconds, 'second')}."
    )


def highlow_end(card: int, *, won: bool) -> str:
    end = "Correct! Capy saw it coming." if won else "Wrong. Capy shrugs slowly."
    return f"🃏 The next card is **{card}**. {end}"


def count_start(row: str, seconds: int) -> str:
    return f"🦆 Count the ducks in {plural(seconds, 'second')}. Type the number.\n{row}"


def count_end(ducks: int, *, won: bool) -> str:
    return (
        f"🦆 Correct! {plural(ducks, 'duck')}. Capy knows each one by name."
        if won
        else f"🦆 Wrong. Capy counts **{plural(ducks, 'duck')}**."
    )


CODE_MARKS = ("🟢", "🟡", "⚪")
CODE_WIN = "🔐 The box opens. Capy shares the snack. A small part of it."
ODD_PAIRS = (
    ("🌕", "🌝"),
    ("🍊", "🍑"),
    ("🐸", "🐢"),
    ("🦆", "🐥"),
    ("🍉", "🍓"),
    ("😴", "😪"),
    ("🌲", "🌳"),
    ("🧦", "🧤"),
)
ROW_MARKS = ("1️⃣", "2️⃣", "3️⃣", "4️⃣")
SUM_THINGS = ("orange", "melon", "towel", "pebble", "spoon", "carrot")
SUM_GIVERS = ("A duck", "A goose", "The wind", "A kind frog", "A very small boat")


def tries_text(tries: int) -> str:
    return "1 try" if tries == 1 else f"{tries} tries"


def code_start(size: int, top: int, tries: int, seconds: int) -> str:
    return (
        f"🔐 Capy locks the snack box with {size} different digits from 1 to {top}. "
        f"Type a guess like `{''.join(str(n) for n in range(1, size + 1))}`. "
        f"You have {tries_text(tries)} and "
        f"{plural(seconds, 'second')} for each.\n"
        f"-# {CODE_MARKS[0]} right digit, right place. {CODE_MARKS[1]} right digit, "
        f"wrong place. {CODE_MARKS[2]} not in the code."
    )


def code_hint(exact: int, close: int, size: int, tries: int) -> str:
    marks = CODE_MARKS[0] * exact + CODE_MARKS[1] * close
    marks += CODE_MARKS[2] * (size - exact - close)
    return f"🔐 {marks} You have {tries_text(tries)} left."


def code_unknown(size: int, top: int) -> str:
    return f"🔐 Type {size} different digits from 1 to {top}. This guess was free."


def code_loss(secret: str) -> str:
    return f"🔐 The box stays shut. The code was **{secret}**."


def odd_start(rows: list[str], seconds: int) -> str:
    grid = "\n".join(
        f"{mark} {row}" for mark, row in zip(ROW_MARKS, rows, strict=False)
    )
    return (
        f"🔎 One is not like the others. Type its row and its place in the row, "
        f"like `2 4`, in {plural(seconds, 'second')}.\n{grid}"
    )


def odd_end(row: int, place: int, *, won: bool) -> str:
    where = f"row {row}, place {place}"
    return (
        f"🔎 Correct! It was {where}. Capy saw it too. Capy says so now."
        if won
        else f"🔎 Wrong. It was {where}. Capy points with the whole paw."
    )


def sum_start(
    numbers: tuple[int, int, int], thing: str, giver: str, seconds: int
) -> str:
    have, more, eaten = numbers
    return (
        f"🧮 Capy has {plural(have, thing)}. {giver} brings {more} more. "
        f"Capy eats {eaten}. How many are left? "
        f"Type the number in {plural(seconds, 'second')}."
    )


def sum_end(left: int, thing: str, *, won: bool) -> str:
    return (
        f"🧮 Correct! {plural(left, thing)}. Capy eats one more to be sure."
        if won
        else f"🧮 Wrong. Capy counts **{plural(left, thing)}**."
    )


def next_start(shown: list[int], seconds: int) -> str:
    row = ", ".join(str(n) for n in shown)
    return (
        f"🔢 Capy lines up pebbles: `{row}, ?`. "
        f"Type the next number in {plural(seconds, 'second')}."
    )


def next_end(answer: int, *, won: bool) -> str:
    return (
        f"🔢 Correct! **{answer}**. Capy adds the pebble to the row."
        if won
        else f"🔢 Wrong. The next number was **{answer}**."
    )


FRUITS = ("🍊", "🍉", "🍋", "🍇", "🍓", "🍑")
DIG_WIN = "⛏️ The orange! A little sandy. Capy does not mind."


def dig_start(side: int, tries: int, seconds: int) -> str:
    last = chr(ord("a") + side - 1)
    return (
        f"⛏️ Capy buried the orange in a field of {side} by {side}. Columns are "
        f"`a` to `{last}`, rows are `1` to `{side}`. Type a place like `b3`. "
        f"You have {plural(tries, 'dig')} and {plural(seconds, 'second')} for each."
    )


def dig_hint(away: int, digs: int) -> str:
    return (
        f"⛏️ Only sand. The orange is {plural(away, 'step')} away. "
        f"You have {plural(digs, 'dig')} left."
    )


def dig_unknown(side: int) -> str:
    return f"⛏️ Type a place like `b3`, inside the {side} by {side} field."


def dig_loss(place: str) -> str:
    return f"⛏️ No more digs. The orange was at **{place}**. Capy digs it up alone."


def fruits_start(pair: Sequence[str], sums: tuple[int, int], seconds: int) -> str:
    first, second = pair
    return (
        f"⚖️ Capy weighs fruit.\n{first} + {first} = {sums[0]}\n"
        f"{first} + {second} = {sums[1]}\n{second} = ?\n"
        f"Type the number in {plural(seconds, 'second')}."
    )


def fruits_end(fruit: str, weight: int, *, won: bool) -> str:
    return (
        f"⚖️ Correct! {fruit} = **{weight}**. Capy eats the proof."
        if won
        else f"⚖️ Wrong. {fruit} = **{weight}**. Capy weighs it again to be kind."
    )


def mirror_start(word: str, seconds: int) -> str:
    return (
        f"🪞 Capy looks into the water. Type `{word}` backwards "
        f"in {plural(seconds, 'second')}."
    )


def mirror_end(back: str, *, won: bool) -> str:
    return (
        f"🪞 Correct! **{back}**. The water agrees."
        if won
        else f"🪞 Wrong. The water says **{back}**."
    )
