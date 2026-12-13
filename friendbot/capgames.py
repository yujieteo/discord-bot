import random
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from friendbot import game_text, messages

FETCH_SECONDS = 8.0
RIDDLE_SECONDS = 30.0
GUESS_SECONDS = 20.0
GUESS_HIGH = 10
GUESS_TRIES = 3
SCRAMBLE_SECONDS = 30.0
SCRAMBLE_SHUFFLES = 8
RPS_SECONDS = 15.0
RPS_PICKS = ("rock", "paper", "scissors")
RPS_BEATS = {"rock": "scissors", "paper": "rock", "scissors": "paper"}
CUPS_SECONDS = 15.0
CUPS = 3
HIGHLOW_SECONDS = 15.0
HIGHLOW_TOP = 13
HIGHLOW_WORDS = {
    "higher": True,
    "high": True,
    "h": True,
    "lower": False,
    "low": False,
    "l": False,
}
COUNT_SECONDS = 15.0
COUNT_DUCKS = (3, 9)
COUNT_DECOYS = (6, 10)
CANCEL_WORDS = frozenset({"cancel", "stop", "quit", "exit", "nevermind", "nvm"})


def is_command_message(text: str) -> bool:
    return text.lstrip().startswith("?")


def is_cancel_message(text: str) -> bool:
    return text.strip().casefold().strip("!.?") in CANCEL_WORDS


@dataclass(frozen=True, slots=True)
class Step:
    text: str
    done: bool
    won: bool = False
    cancelled: bool = False


class Game(Protocol):
    timeout: float

    def start(self) -> str: ...

    def answer(self, text: str) -> Step: ...


class Fetch:
    timeout = FETCH_SECONDS

    def start(self) -> str:
        return messages.fetch_start(int(self.timeout))

    def answer(self, text: str) -> Step:
        won = text.strip().lower().strip("!.?") == "fetch"
        return Step(
            messages.FETCH_WIN if won else messages.FETCH_LOSS, done=True, won=won
        )


class Riddle:
    timeout = RIDDLE_SECONDS

    def __init__(self, question: str, answers: tuple[str, ...]) -> None:
        self.question = question
        self.answers = answers

    def start(self) -> str:
        return messages.riddle_start(self.question, int(self.timeout))

    def answer(self, text: str) -> Step:
        words = re.findall(r"[^\W_]+", text.casefold())
        won = any(a in words for a in self.answers)
        if won:
            return Step(messages.RIDDLE_WIN, done=True, won=True)
        return Step(messages.riddle_loss(self.answers[0]), done=True)


class Guess:
    timeout = GUESS_SECONDS

    def __init__(self, secret: int) -> None:
        self.secret = secret
        self.tries = GUESS_TRIES

    def start(self) -> str:
        return messages.guess_start(GUESS_HIGH, GUESS_TRIES)

    def answer(self, text: str) -> Step:
        self.tries -= 1
        try:
            number = int(text.strip())
        except ValueError:
            number = None
        if number == self.secret:
            return Step(messages.GUESS_WIN, done=True, won=True)
        if self.tries == 0:
            return Step(messages.guess_loss(self.secret), done=True)
        if number is None:
            return Step(messages.guess_not_number(self.tries), done=False)
        hint = "higher" if number < self.secret else "lower"
        return Step(messages.guess_hint(hint, self.tries), done=False)


def jumble(word: str, rng: random.Random) -> str:
    letters = list(word)
    for _ in range(SCRAMBLE_SHUFFLES):
        rng.shuffle(letters)
        if "".join(letters) != word:
            break
    else:
        letters = [*word[1:], word[0]]
    return "".join(letters)


class Scramble:
    timeout = SCRAMBLE_SECONDS

    def __init__(self, word: str, rng: random.Random) -> None:
        self.word = word
        self.mixed = jumble(word, rng)

    def start(self) -> str:
        return messages.scramble_start(self.mixed, int(self.timeout))

    def answer(self, text: str) -> Step:
        won = text.strip().lower().strip("!.?") == self.word
        if won:
            return Step(messages.SCRAMBLE_WIN, done=True, won=True)
        return Step(messages.scramble_loss(self.word), done=True)


class Rps:
    timeout = RPS_SECONDS

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng

    def start(self) -> str:
        return messages.rps_start(int(self.timeout))

    def answer(self, text: str) -> Step:
        pick = text.strip().lower().strip("!.?")
        if pick not in RPS_PICKS:
            return Step(messages.RPS_UNKNOWN, done=True)
        capy = self.rng.choice(RPS_PICKS)
        if capy == pick:
            return Step(messages.rps_draw(capy), done=False)
        if RPS_BEATS[pick] == capy:
            return Step(messages.rps_win(capy), done=True, won=True)
        return Step(messages.rps_loss(capy), done=True)


class Cups:
    timeout = CUPS_SECONDS

    def __init__(self, rng: random.Random) -> None:
        self.secret = rng.randint(1, CUPS)

    def start(self) -> str:
        return game_text.cups_start(CUPS, int(self.timeout))

    def answer(self, text: str) -> Step:
        pick = text.strip().strip("!.?")
        if pick not in {str(n) for n in range(1, CUPS + 1)}:
            return Step(game_text.CUPS_UNKNOWN, done=True)
        if int(pick) == self.secret:
            return Step(game_text.CUPS_WIN, done=True, won=True)
        return Step(game_text.cups_loss(self.secret), done=True)


class HighLow:
    timeout = HIGHLOW_SECONDS

    def __init__(self, rng: random.Random) -> None:
        self.first = rng.randint(2, HIGHLOW_TOP - 1)
        others = [n for n in range(1, HIGHLOW_TOP + 1) if n != self.first]
        self.second = rng.choice(others)

    def start(self) -> str:
        return game_text.highlow_start(self.first, HIGHLOW_TOP, int(self.timeout))

    def answer(self, text: str) -> Step:
        higher = HIGHLOW_WORDS.get(text.strip().lower().strip("!.?"))
        if higher is None:
            return Step(game_text.HIGHLOW_UNKNOWN, done=True)
        won = higher == (self.second > self.first)
        return Step(game_text.highlow_end(self.second, won=won), done=True, won=won)


class Count:
    timeout = COUNT_SECONDS

    def __init__(self, rng: random.Random) -> None:
        self.ducks = rng.randint(*COUNT_DUCKS)
        decoys = rng.choices(game_text.DECOYS, k=rng.randint(*COUNT_DECOYS))
        animals = [game_text.DUCKS] * self.ducks + decoys
        rng.shuffle(animals)
        self.row = "".join(animals)

    def start(self) -> str:
        return game_text.count_start(self.row, int(self.timeout))

    def answer(self, text: str) -> Step:
        won = text.strip().strip("!.?") == str(self.ducks)
        return Step(game_text.count_end(self.ducks, won=won), done=True, won=won)


def riddle(rng: random.Random) -> Game:
    question, answers = rng.choice(messages.RIDDLES)
    return Riddle(question, answers)


MAKERS: tuple[Callable[[random.Random], Game], ...] = (
    lambda _: Fetch(),
    riddle,
    lambda rng: Guess(rng.randint(1, GUESS_HIGH)),
    lambda rng: Scramble(rng.choice(messages.SCRAMBLE_WORDS), rng),
    Rps,
    Cups,
    HighLow,
    Count,
)
