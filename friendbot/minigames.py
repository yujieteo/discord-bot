import random
import re
import unicodedata
from collections.abc import Callable

from friendbot import capgames, game_text, messages
from friendbot.capgames import Game, Step

CODE_SECONDS = 40.0
CODE_SIZE = 3
CODE_TOP = 6
CODE_TRIES = 6
ODD_SECONDS = 20.0
ODD_ROWS = 3
ODD_COLUMNS = 6
SUM_SECONDS = 20.0
NEXT_SECONDS = 25.0
NEXT_SHOWN = 4
NEXT_KINDS = 4
MAX_DIGITS = 9
DIG_SECONDS = 30.0
DIG_SIDE = 4
DIG_TRIES = 4
DIG_PLACE = re.compile(r"([a-d])\s*([1-4])")
FRUITS_SECONDS = 30.0
MIRROR_SECONDS = 20.0
NUMBERS = re.compile(r"-?\d+")
CANCEL_WORDS = frozenset({"cancel", "stop", "quit"})


def is_command(text: str) -> bool:
    return text.lstrip().startswith("?")


def is_cancel(text: str) -> bool:
    return text.strip().casefold() in CANCEL_WORDS


def is_game_message(
    content: str,
    author_id: int,
    target_author_id: int,
    channel_id: int,
    target_channel_id: int,
    *,
    is_bot: bool = False,
) -> bool:
    return (
        not is_bot
        and author_id == target_author_id
        and channel_id == target_channel_id
        and not is_command(content)
    )


def check_control(text: str) -> Step | None:
    if is_command(text):
        return Step(game_text.GAME_IGNORED_COMMAND, done=False)
    if is_cancel(text):
        return Step(game_text.GAME_CANCELLED, done=True, won=False)
    return None


def first_number(text: str) -> int | None:
    found = NUMBERS.search(text)
    return (
        None if found is None or len(found.group()) > MAX_DIGITS else int(found.group())
    )


class Code:
    timeout = CODE_SECONDS

    def __init__(self, rng: random.Random) -> None:
        digits = [str(n) for n in range(1, CODE_TOP + 1)]
        self.secret = "".join(rng.sample(digits, CODE_SIZE))
        self.tries = CODE_TRIES

    def start(self) -> str:
        return game_text.code_start(CODE_SIZE, CODE_TOP, CODE_TRIES, int(self.timeout))

    def answer(self, text: str) -> Step:
        if (control := check_control(text)) is not None:
            return control
        guess = unicodedata.normalize("NFKC", text).strip().replace(" ", "")
        digits = {str(n) for n in range(1, CODE_TOP + 1)}
        fine = len(guess) == CODE_SIZE and set(guess) <= digits
        if not fine or len(set(guess)) != CODE_SIZE:
            return Step(game_text.code_unknown(CODE_SIZE, CODE_TOP), done=False)
        exact = sum(a == b for a, b in zip(guess, self.secret, strict=True))
        close = len(set(guess) & set(self.secret)) - exact
        self.tries -= 1
        if exact == CODE_SIZE:
            return Step(game_text.CODE_WIN, done=True, won=True)
        if self.tries == 0:
            return Step(game_text.code_loss(self.secret), done=True)
        hint = game_text.code_hint(exact, close, CODE_SIZE, self.tries)
        return Step(hint, done=False)


class Odd:
    timeout = ODD_SECONDS

    def __init__(self, rng: random.Random) -> None:
        pair = list(rng.choice(game_text.ODD_PAIRS))
        rng.shuffle(pair)
        self.row = rng.randint(1, ODD_ROWS)
        self.place = rng.randint(1, ODD_COLUMNS)
        self.rows = [
            "".join(
                pair[1] if (row, place) == (self.row, self.place) else pair[0]
                for place in range(1, ODD_COLUMNS + 1)
            )
            for row in range(1, ODD_ROWS + 1)
        ]

    def start(self) -> str:
        return game_text.odd_start(self.rows, int(self.timeout))

    def answer(self, text: str) -> Step:
        if (control := check_control(text)) is not None:
            return control
        found = [int(n) for n in re.findall(r"\d", text)][:2]
        won = found == [self.row, self.place]
        return Step(
            game_text.odd_end(self.row, self.place, won=won), done=True, won=won
        )


class Sum:
    timeout = SUM_SECONDS

    def __init__(self, rng: random.Random) -> None:
        have, more = rng.randint(3, 12), rng.randint(2, 9)
        self.numbers = (have, more, rng.randint(1, have + more - 1))
        self.thing = rng.choice(game_text.SUM_THINGS)
        self.giver = rng.choice(game_text.SUM_GIVERS)
        self.left = have + more - self.numbers[2]

    def start(self) -> str:
        return game_text.sum_start(
            self.numbers, self.thing, self.giver, int(self.timeout)
        )

    def answer(self, text: str) -> Step:
        if (control := check_control(text)) is not None:
            return control
        won = first_number(text) == self.left
        return Step(
            game_text.sum_end(self.left, self.thing, won=won), done=True, won=won
        )


def pebbles(rng: random.Random) -> list[int]:
    kind = rng.randrange(NEXT_KINDS)
    start, step = rng.randint(1, 9), rng.randint(2, 7)
    count = NEXT_SHOWN + 1
    times = rng.choice((2, 3))
    match kind:
        case 0:
            row = [start + step * n for n in range(count)]
        case 1:
            row = [start * times**n for n in range(count)]
        case 2:
            row = [(start + n) ** 2 for n in range(count)]
        case _:
            row = [start, start + step]
            while len(row) < count:
                row.append(row[-1] + row[-2])
    return row


class Next:
    timeout = NEXT_SECONDS

    def __init__(self, rng: random.Random) -> None:
        row = pebbles(rng)
        self.shown = row[:NEXT_SHOWN]
        self.hidden = row[NEXT_SHOWN]

    def start(self) -> str:
        return game_text.next_start(self.shown, int(self.timeout))

    def answer(self, text: str) -> Step:
        if (control := check_control(text)) is not None:
            return control
        won = first_number(text) == self.hidden
        return Step(game_text.next_end(self.hidden, won=won), done=True, won=won)


class Dig:
    timeout = DIG_SECONDS

    def __init__(self, rng: random.Random) -> None:
        self.spot = (rng.randrange(DIG_SIDE), rng.randrange(DIG_SIDE))
        self.digs = DIG_TRIES

    def start(self) -> str:
        return game_text.dig_start(DIG_SIDE, DIG_TRIES, int(self.timeout))

    def answer(self, text: str) -> Step:
        if (control := check_control(text)) is not None:
            return control
        normalized = unicodedata.normalize("NFKC", text).strip().lower()
        found = DIG_PLACE.search(normalized)
        if found is None:
            return Step(game_text.dig_unknown(DIG_SIDE), done=False)
        col, row = ord(found.group(1)) - ord("a"), int(found.group(2)) - 1
        away = abs(col - self.spot[0]) + abs(row - self.spot[1])
        self.digs -= 1
        if away == 0:
            return Step(game_text.DIG_WIN, done=True, won=True)
        if self.digs == 0:
            place = f"{chr(ord('a') + self.spot[0])}{self.spot[1] + 1}"
            return Step(game_text.dig_loss(place), done=True)
        return Step(game_text.dig_hint(away, self.digs), done=False)


class Fruits:
    timeout = FRUITS_SECONDS

    def __init__(self, rng: random.Random) -> None:
        self.first, self.second = rng.randint(2, 9), rng.randint(2, 9)
        self.pair = rng.sample(game_text.FRUITS, 2)

    def start(self) -> str:
        sums = (2 * self.first, self.first + self.second)
        return game_text.fruits_start(self.pair, sums, int(self.timeout))

    def answer(self, text: str) -> Step:
        if (control := check_control(text)) is not None:
            return control
        won = first_number(text) == self.second
        end = game_text.fruits_end(self.pair[1], self.second, won=won)
        return Step(end, done=True, won=won)


class Mirror:
    timeout = MIRROR_SECONDS

    def __init__(self, rng: random.Random) -> None:
        self.word = rng.choice(messages.SCRAMBLE_WORDS)

    def start(self) -> str:
        return game_text.mirror_start(self.word, int(self.timeout))

    def answer(self, text: str) -> Step:
        if (control := check_control(text)) is not None:
            return control
        back = self.word[::-1]
        won = text.strip().casefold().strip("!.") == back.casefold()
        return Step(game_text.mirror_end(back, won=won), done=True, won=won)


MAKERS: tuple[Callable[[random.Random], Game], ...] = (
    *capgames.MAKERS,
    Code,
    Odd,
    Sum,
    Next,
    Dig,
    Fruits,
    Mirror,
)


def pick_game(rng: random.Random) -> Game:
    return rng.choice(MAKERS)(rng)
