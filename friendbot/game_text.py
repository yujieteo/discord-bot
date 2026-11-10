from collections.abc import Sequence

from friendbot.message_text import plural

CUPS_WIN = "🥤 The orange! Capy claps very slowly."
CUPS_UNKNOWN = "🥤 That is not a cup. Capy keeps the orange."
HIGHLOW_UNKNOWN = "🃏 That is not `higher` or `lower`. Capy keeps the cards."
DUCKS = "🦆"
DECOYS = ("🐸", "🐢", "🐟", "🐥", "🦢")


def cups_start(cups: int, seconds: int) -> str:
    text = (
        f"🥤 Capy hides the orange under one of {cups} cups. "
        f"Type a number from 1 to {cups} in {plural(seconds, 'second')}."
    )
    assert text.startswith("🥤"), "cups_start starts with its mark"
    assert text.endswith(("second.", "seconds.")), "cups_start ends with the time"
    return text


def cups_loss(cup: int) -> str:
    text = f"🥤 Empty. The orange was under cup **{cup}**."
    assert text.startswith("🥤"), "cups_loss starts with its mark"
    assert str(cup) in text, "cups_loss shows the cup"
    return text


def highlow_start(card: int, high: int, seconds: int) -> str:
    text = (
        f"🃏 Capy draws a **{card}** from 1 to {high}. Is the next card "
        f"`higher` or `lower`? You have {plural(seconds, 'second')}."
    )
    assert text.startswith("🃏"), "highlow_start starts with its mark"
    assert text.endswith(("second.", "seconds.")), "highlow_start ends with the time"
    return text


def highlow_end(card: int, *, won: bool) -> str:
    end = "Correct! Capy saw it coming." if won else "Wrong. Capy shrugs slowly."
    text = f"🃏 The next card is **{card}**. {end}"
    assert text.startswith("🃏"), "highlow_end starts with its mark"
    assert str(card) in text, "highlow_end shows the card"
    return text


def count_start(row: str, seconds: int) -> str:
    text = f"🦆 Count the ducks in {plural(seconds, 'second')}. Type the number.\n{row}"
    assert text.startswith("🦆"), "count_start starts with its mark"
    assert text.endswith(row), "count_start ends with the row"
    return text


def count_end(ducks: int, *, won: bool) -> str:
    text = (
        f"🦆 Correct! {plural(ducks, 'duck')}. Capy knows each one by name."
        if won
        else f"🦆 Wrong. Capy counts **{plural(ducks, 'duck')}**."
    )
    assert text.startswith("🦆"), "count_end starts with its mark"
    assert str(ducks) in text, "count_end shows the count"
    return text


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
    text = "1 try" if tries == 1 else f"{tries} tries"
    assert text.startswith(str(tries)), "tries_text starts with the count"
    assert text.endswith(("try", "tries")), "tries_text names the tries"
    return text


def code_start(size: int, top: int, tries: int, seconds: int) -> str:
    text = (
        f"🔐 Capy locks the snack box with {size} different digits from 1 to {top}. "
        f"Type a guess like `{''.join(str(n) for n in range(1, size + 1))}`. "
        f"You have {tries_text(tries)} and "
        f"{plural(seconds, 'second')} for each.\n"
        f"-# {CODE_MARKS[0]} right digit, right place. {CODE_MARKS[1]} right digit, "
        f"wrong place. {CODE_MARKS[2]} not in the code."
    )
    assert text.startswith("🔐"), "code_start starts with its mark"
    assert str(top) in text, "code_start names the top digit"
    return text


def code_hint(exact: int, close: int, size: int, tries: int) -> str:
    marks = CODE_MARKS[0] * exact + CODE_MARKS[1] * close
    marks += CODE_MARKS[2] * (size - exact - close)
    text = f"🔐 {marks} You have {tries_text(tries)} left."
    assert exact + close <= size, "marks fit the code"
    assert text.endswith("left."), "code_hint ends with the tries"
    return text


def code_unknown(size: int, top: int) -> str:
    text = f"🔐 Type {size} different digits from 1 to {top}. This guess was free."
    assert text.startswith("🔐"), "code_unknown starts with its mark"
    assert str(size) in text, "code_unknown names the size"
    return text


def code_loss(secret: str) -> str:
    text = f"🔐 The box stays shut. The code was **{secret}**."
    assert text.startswith("🔐"), "code_loss starts with its mark"
    assert secret in text, "code_loss shows the code"
    return text


def odd_start(rows: list[str], seconds: int) -> str:
    grid = "\n".join(
        f"{mark} {row}" for mark, row in zip(ROW_MARKS, rows, strict=False)
    )
    text = (
        f"🔎 One is not like the others. Type its row and its place in the row, "
        f"like `2 4`, in {plural(seconds, 'second')}.\n{grid}"
    )
    assert text.startswith("🔎"), "odd_start starts with its mark"
    assert text.endswith(rows[-1]), "odd_start ends with the last row"
    return text


def odd_end(row: int, place: int, *, won: bool) -> str:
    where = f"row {row}, place {place}"
    text = (
        f"🔎 Correct! It was {where}. Capy saw it too. Capy says so now."
        if won
        else f"🔎 Wrong. It was {where}. Capy points with the whole paw."
    )
    assert text.startswith("🔎"), "odd_end starts with its mark"
    assert where in text, "odd_end shows the place"
    return text


def sum_start(
    numbers: tuple[int, int, int], thing: str, giver: str, seconds: int
) -> str:
    have, more, eaten = numbers
    text = (
        f"🧮 Capy has {plural(have, thing)}. {giver} brings {more} more. "
        f"Capy eats {eaten}. How many are left? "
        f"Type the number in {plural(seconds, 'second')}."
    )
    assert text.startswith("🧮"), "sum_start starts with its mark"
    assert text.endswith(("second.", "seconds.")), "sum_start ends with the time"
    return text


def sum_end(left: int, thing: str, *, won: bool) -> str:
    text = (
        f"🧮 Correct! {plural(left, thing)}. Capy eats one more to be sure."
        if won
        else f"🧮 Wrong. Capy counts **{plural(left, thing)}**."
    )
    assert text.startswith("🧮"), "sum_end starts with its mark"
    assert str(left) in text, "sum_end shows the count"
    return text


def next_start(shown: list[int], seconds: int) -> str:
    row = ", ".join(str(n) for n in shown)
    text = (
        f"🔢 Capy lines up pebbles: `{row}, ?`. "
        f"Type the next number in {plural(seconds, 'second')}."
    )
    assert text.startswith("🔢"), "next_start starts with its mark"
    assert row in text, "next_start shows the row"
    return text


def next_end(answer: int, *, won: bool) -> str:
    text = (
        f"🔢 Correct! **{answer}**. Capy adds the pebble to the row."
        if won
        else f"🔢 Wrong. The next number was **{answer}**."
    )
    assert text.startswith("🔢"), "next_end starts with its mark"
    assert str(answer) in text, "next_end shows the number"
    return text


FRUITS = ("🍊", "🍉", "🍋", "🍇", "🍓", "🍑")
DIG_WIN = "⛏️ The orange! A little sandy. Capy does not mind."


def dig_start(side: int, tries: int, seconds: int) -> str:
    last = chr(ord("a") + side - 1)
    text = (
        f"⛏️ Capy buried the orange in a field of {side} by {side}. Columns are "
        f"`a` to `{last}`, rows are `1` to `{side}`. Type a place like `b3`. "
        f"You have {plural(tries, 'dig')} and {plural(seconds, 'second')} for each."
    )
    assert text.startswith("⛏️"), "dig_start starts with its mark"
    assert str(side) in text, "dig_start names the size"
    return text


def dig_hint(away: int, digs: int) -> str:
    text = (
        f"⛏️ Only sand. The orange is {plural(away, 'step')} away. "
        f"You have {plural(digs, 'dig')} left."
    )
    assert text.startswith("⛏️"), "dig_hint starts with its mark"
    assert text.endswith("left."), "dig_hint ends with the digs"
    return text


def dig_unknown(side: int) -> str:
    text = f"⛏️ Type a place like `b3`, inside the {side} by {side} field."
    assert text.startswith("⛏️"), "dig_unknown starts with its mark"
    assert str(side) in text, "dig_unknown names the size"
    return text


def dig_loss(place: str) -> str:
    text = f"⛏️ No more digs. The orange was at **{place}**. Capy digs it up alone."
    assert text.startswith("⛏️"), "dig_loss starts with its mark"
    assert place in text, "dig_loss shows the place"
    return text


def fruits_start(pair: Sequence[str], sums: tuple[int, int], seconds: int) -> str:
    first, second = pair
    text = (
        f"⚖️ Capy weighs fruit.\n{first} + {first} = {sums[0]}\n"
        f"{first} + {second} = {sums[1]}\n{second} = ?\n"
        f"Type the number in {plural(seconds, 'second')}."
    )
    assert text.startswith("⚖️"), "fruits_start starts with its mark"
    assert text.endswith(("second.", "seconds.")), "fruits_start ends with the time"
    return text


def fruits_end(fruit: str, weight: int, *, won: bool) -> str:
    text = (
        f"⚖️ Correct! {fruit} = **{weight}**. Capy eats the proof."
        if won
        else f"⚖️ Wrong. {fruit} = **{weight}**. Capy weighs it again to be kind."
    )
    assert text.startswith("⚖️"), "fruits_end starts with its mark"
    assert str(weight) in text, "fruits_end shows the weight"
    return text


def mirror_start(word: str, seconds: int) -> str:
    text = (
        f"🪞 Capy looks into the water. Type `{word}` backwards "
        f"in {plural(seconds, 'second')}."
    )
    assert text.startswith("🪞"), "mirror_start starts with its mark"
    assert word in text, "mirror_start shows the word"
    return text


def mirror_end(back: str, *, won: bool) -> str:
    text = (
        f"🪞 Correct! **{back}**. The water agrees."
        if won
        else f"🪞 Wrong. The water says **{back}**."
    )
    assert text.startswith("🪞"), "mirror_end starts with its mark"
    assert back in text, "mirror_end shows the word"
    return text
