import random
import re
from dataclasses import dataclass
from typing import Protocol

from friendbot import messages

FETCH_SECONDS = 8.0
RIDDLE_SECONDS = 30.0
GUESS_SECONDS = 20.0
GUESS_HIGH = 10
GUESS_TRIES = 3


@dataclass(frozen=True)
class Step:
    text: str
    done: bool
    won: bool = False


class Game(Protocol):
    timeout: float

    def start(self) -> str: ...

    def answer(self, text: str) -> Step: ...


class Fetch:
    timeout = FETCH_SECONDS

    def start(self) -> str:
        return messages.FETCH_START

    def answer(self, text: str) -> Step:
        won = text.strip().lower().strip("!.") == "fetch"
        return Step(
            messages.FETCH_WIN if won else messages.FETCH_LOSS, done=True, won=won
        )


class Riddle:
    timeout = RIDDLE_SECONDS

    def __init__(self, question: str, answers: tuple[str, ...]) -> None:
        self.question = question
        self.answers = answers

    def start(self) -> str:
        return messages.riddle_start(self.question)

    def answer(self, text: str) -> Step:
        words = re.findall(r"[a-z]+", text.lower())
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


def pick_game(rng: random.Random) -> Game:
    kind = rng.randrange(3)
    if kind == 0:
        return Fetch()
    if kind == 1:
        question, answers = rng.choice(messages.RIDDLES)
        return Riddle(question, answers)
    return Guess(rng.randint(1, GUESS_HIGH))
