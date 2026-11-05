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
        assert FETCH_SECONDS > 0, "fetch timeout must be positive"
        assert self.timeout == FETCH_SECONDS, "fetch uses its own timeout"
        return messages.FETCH_START

    def answer(self, text: str) -> Step:
        assert self.timeout > 0, "fetch timeout must be positive"
        assert FETCH_SECONDS > 0, "fetch timeout must be positive"
        won = text.strip().lower().strip("!.") == "fetch"
        step = Step(
            messages.FETCH_WIN if won else messages.FETCH_LOSS, done=True, won=won
        )
        assert step.done, "fetch ends after one answer"
        return step


class Riddle:
    timeout = RIDDLE_SECONDS

    def __init__(self, question: str, answers: tuple[str, ...]) -> None:
        super().__init__()
        assert len(answers) >= 1, "a riddle needs an answer"
        assert RIDDLE_SECONDS > 0, "riddle timeout must be positive"
        self.question = question
        self.answers = answers

    def start(self) -> str:
        assert len(self.answers) >= 1, "a riddle needs an answer"
        assert self.timeout == RIDDLE_SECONDS, "riddle uses its own timeout"
        return messages.riddle_start(self.question)

    def answer(self, text: str) -> Step:
        assert len(self.answers) >= 1, "a riddle needs an answer"
        words = re.findall(r"[a-z]+", text.lower())
        assert RIDDLE_SECONDS > 0, "riddle timeout must be positive"
        won = any(a in words for a in self.answers)
        if won:
            return Step(messages.RIDDLE_WIN, done=True, won=True)
        step = Step(messages.riddle_loss(self.answers[0]), done=True)
        assert not step.won, "a lost riddle is not won"
        return step


class Guess:
    timeout = GUESS_SECONDS

    def __init__(self, secret: int) -> None:
        super().__init__()
        assert 1 <= secret <= GUESS_HIGH, "secret must be in range"
        assert GUESS_TRIES > 0, "guess tries must be positive"
        self.secret = secret
        self.tries = GUESS_TRIES

    def start(self) -> str:
        assert GUESS_HIGH > 1, "guess range must hold several numbers"
        assert self.timeout == GUESS_SECONDS, "guess uses its own timeout"
        return messages.guess_start(GUESS_HIGH, GUESS_TRIES)

    def answer(self, text: str) -> Step:
        assert self.tries <= GUESS_TRIES, "tries never exceed the start value"
        assert 1 <= self.secret <= GUESS_HIGH, "secret must be in range"
        self.tries -= 1
        try:
            number = int(text.strip())
        except ValueError:
            number = None
        assert GUESS_SECONDS > 0, "guess timeout must be positive"
        if number == self.secret:
            return Step(messages.GUESS_WIN, done=True, won=True)
        if self.tries == 0:
            return Step(messages.guess_loss(self.secret), done=True)
        if number is None:
            return Step(messages.guess_not_number(self.tries), done=False)
        hint = "higher" if number < self.secret else "lower"
        return Step(messages.guess_hint(hint, self.tries), done=False)


def pick_game(rng: random.Random) -> Game:
    assert GUESS_HIGH >= 1, "guess range must be positive"
    assert len(messages.RIDDLES) >= 1, "riddles must exist"
    kind = rng.randrange(3)
    if kind == 0:
        return Fetch()
    if kind == 1:
        question, answers = rng.choice(messages.RIDDLES)
        return Riddle(question, answers)
    return Guess(rng.randint(1, GUESS_HIGH))
