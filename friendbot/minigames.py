import random
import re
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


def first_number(text: str) -> int | None:
    found = NUMBERS.search(text)
    number = (
        None if found is None or len(found.group()) > MAX_DIGITS else int(found.group())
    )
    assert number is None or abs(number) < 10**MAX_DIGITS, "number stays small"
    return number


class Code:
    timeout = CODE_SECONDS

    def __init__(self, rng: random.Random) -> None:
        super().__init__()
        digits = [str(n) for n in range(1, CODE_TOP + 1)]
        self.secret = "".join(rng.sample(digits, CODE_SIZE))
        self.tries = CODE_TRIES
        assert len(set(self.secret)) == CODE_SIZE, "the digits differ"

    def start(self) -> str:
        assert self.tries == CODE_TRIES, "a new box has all its tries"
        return game_text.code_start(CODE_SIZE, CODE_TOP, CODE_TRIES, int(self.timeout))

    def answer(self, text: str) -> Step:
        guess = text.strip().replace(" ", "")
        digits = {str(n) for n in range(1, CODE_TOP + 1)}
        fine = len(guess) == CODE_SIZE and set(guess) <= digits
        if not fine or len(set(guess)) != CODE_SIZE:
            return Step(game_text.code_unknown(CODE_SIZE, CODE_TOP), done=False)
        exact = sum(a == b for a, b in zip(guess, self.secret, strict=True))
        close = len(set(guess) & set(self.secret)) - exact
        self.tries -= 1
        assert 0 <= self.tries < CODE_TRIES, "a guess uses one try"
        if exact == CODE_SIZE:
            return Step(game_text.CODE_WIN, done=True, won=True)
        if self.tries == 0:
            return Step(game_text.code_loss(self.secret), done=True)
        hint = game_text.code_hint(exact, close, CODE_SIZE, self.tries)
        return Step(hint, done=False)


class Odd:
    timeout = ODD_SECONDS

    def __init__(self, rng: random.Random) -> None:
        super().__init__()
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
        assert sum(row.count(pair[1]) for row in self.rows) == 1, "one is odd"

    def start(self) -> str:
        assert len(self.rows) == ODD_ROWS, "the grid has its rows"
        return game_text.odd_start(self.rows, int(self.timeout))

    def answer(self, text: str) -> Step:
        found = [int(n) for n in re.findall(r"\d", text)][:2]
        won = found == [self.row, self.place]
        assert 1 <= self.row <= ODD_ROWS, "the odd one is in a row"
        return Step(
            game_text.odd_end(self.row, self.place, won=won), done=True, won=won
        )


class Sum:
    timeout = SUM_SECONDS

    def __init__(self, rng: random.Random) -> None:
        super().__init__()
        have, more = rng.randint(3, 12), rng.randint(2, 9)
        self.numbers = (have, more, rng.randint(1, have + more - 1))
        self.thing = rng.choice(game_text.SUM_THINGS)
        self.giver = rng.choice(game_text.SUM_GIVERS)
        self.left = have + more - self.numbers[2]
        assert self.left > 0, "capy leaves at least one"

    def start(self) -> str:
        assert self.timeout == SUM_SECONDS, "sum uses its own timeout"
        return game_text.sum_start(
            self.numbers, self.thing, self.giver, int(self.timeout)
        )

    def answer(self, text: str) -> Step:
        won = first_number(text) == self.left
        assert self.left > 0, "capy leaves at least one"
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
    assert len(row) == count, "the row has one hidden number"
    return row


class Next:
    timeout = NEXT_SECONDS

    def __init__(self, rng: random.Random) -> None:
        super().__init__()
        row = pebbles(rng)
        self.shown = row[:NEXT_SHOWN]
        self.hidden = row[NEXT_SHOWN]
        assert len(self.shown) == NEXT_SHOWN, "the row shows its numbers"

    def start(self) -> str:
        assert self.timeout == NEXT_SECONDS, "next uses its own timeout"
        return game_text.next_start(self.shown, int(self.timeout))

    def answer(self, text: str) -> Step:
        won = first_number(text) == self.hidden
        assert self.hidden > 0, "the row grows"
        return Step(game_text.next_end(self.hidden, won=won), done=True, won=won)


class Dig:
    timeout = DIG_SECONDS

    def __init__(self, rng: random.Random) -> None:
        super().__init__()
        self.spot = (rng.randrange(DIG_SIDE), rng.randrange(DIG_SIDE))
        self.digs = DIG_TRIES
        assert 0 <= self.spot[0] < DIG_SIDE, "the orange is in the field"

    def start(self) -> str:
        assert self.digs == DIG_TRIES, "a new field has all its digs"
        return game_text.dig_start(DIG_SIDE, DIG_TRIES, int(self.timeout))

    def answer(self, text: str) -> Step:
        found = DIG_PLACE.search(text.strip().lower())
        if found is None:
            return Step(game_text.dig_unknown(DIG_SIDE), done=False)
        col, row = ord(found.group(1)) - ord("a"), int(found.group(2)) - 1
        away = abs(col - self.spot[0]) + abs(row - self.spot[1])
        self.digs -= 1
        assert 0 <= self.digs < DIG_TRIES, "a dig uses one try"
        if away == 0:
            return Step(game_text.DIG_WIN, done=True, won=True)
        if self.digs == 0:
            place = f"{chr(ord('a') + self.spot[0])}{self.spot[1] + 1}"
            return Step(game_text.dig_loss(place), done=True)
        return Step(game_text.dig_hint(away, self.digs), done=False)


class Fruits:
    timeout = FRUITS_SECONDS

    def __init__(self, rng: random.Random) -> None:
        super().__init__()
        self.first, self.second = rng.randint(2, 9), rng.randint(2, 9)
        self.pair = rng.sample(game_text.FRUITS, 2)
        assert self.pair[0] != self.pair[1], "the fruits differ"

    def start(self) -> str:
        assert self.timeout == FRUITS_SECONDS, "fruits uses its own timeout"
        sums = (2 * self.first, self.first + self.second)
        return game_text.fruits_start(self.pair, sums, int(self.timeout))

    def answer(self, text: str) -> Step:
        won = first_number(text) == self.second
        assert self.second > 0, "a fruit weighs something"
        end = game_text.fruits_end(self.pair[1], self.second, won=won)
        return Step(end, done=True, won=won)


class Mirror:
    timeout = MIRROR_SECONDS

    def __init__(self, rng: random.Random) -> None:
        super().__init__()
        self.word = rng.choice(messages.SCRAMBLE_WORDS)
        assert self.word == self.word.lower(), "mirror words are lower case"

    def start(self) -> str:
        assert self.timeout == MIRROR_SECONDS, "mirror uses its own timeout"
        return game_text.mirror_start(self.word, int(self.timeout))

    def answer(self, text: str) -> Step:
        back = self.word[::-1]
        won = text.strip().lower().strip("!.") == back
        assert len(back) == len(self.word), "the mirror keeps the letters"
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
    game = rng.choice(MAKERS)(rng)
    assert game.timeout > 0, "a game has a time limit"
    return game
