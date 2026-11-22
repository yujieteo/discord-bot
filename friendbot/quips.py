import asyncio
import logging
import random
import time
from dataclasses import dataclass, field

from discord.ext import commands

from friendbot import menus, ui
from friendbot import quip_text as text
from friendbot.ask import Ask
from friendbot.frames import Sleep
from friendbot.news import quip_news
from friendbot.phases import QuipPhase
from friendbot.quip_judge import MAX_ANSWER, Judge, clean_answer
from friendbot.storage import Store
from friendbot.ui import close
from friendbot.voice import FACTS_ARE_DATA, Voice

log = logging.getLogger(__name__)

ANSWER_SECONDS = 60
VOTE_SECONDS = 45
MAX_ANSWERS = 10
BOARD_SIZE = 5
CAPY = 0
LINE_PROMPT = (
    'Friends played a party game. The prompt was "{prompt}". '
    'The winning answer was "{answer}". '
    f"{FACTS_ARE_DATA} "
    "React to the winning answer in exactly one short sentence."
)


@dataclass
class Round:
    prompt: str
    answers: dict[int, str] = field(default_factory=dict)
    names: dict[int, str] = field(default_factory=dict)
    order: list[int] = field(default_factory=list)
    votes: dict[int, int] = field(default_factory=dict)
    phase: QuipPhase = QuipPhase.ANSWERS
    hurry: asyncio.Event = field(default_factory=asyncio.Event)


def parse_choice(raw: str, count: int) -> int | None:
    assert count >= 0, "count is not negative"
    word = raw.strip().rstrip(".")
    if not word.isascii() or not word.isdigit() or not 1 <= int(word) <= count:
        return None
    choice = int(word)
    assert 1 <= choice <= count, "choice is on the ballot"
    return choice


def ranking(game: Round) -> list[tuple[int, int]]:
    score = dict.fromkeys(game.order, 0)
    for author in game.votes.values():
        score[author] += 1
    ranked = sorted(score.items(), key=lambda item: -item[1])
    assert len(ranked) == len(game.order), "one score per answer"
    assert sum(n for _, n in ranked) == len(game.votes), "every vote counts once"
    return ranked


def leaders(ranked: list[tuple[int, int]]) -> list[int]:
    assert ranked, "a ranking has answers"
    top = ranked[0][1]
    found = [author for author, votes in ranked if votes == top]
    assert found, "the top score has an author"
    return found


def judge_note(game: Round, tied: int) -> str:
    assert tied >= 1, "a round has a leader"
    if tied == 1:
        return ""
    if CAPY in game.answers:
        return text.JUDGE_SOLO
    note = text.JUDGE_TIE if game.votes else text.JUDGE_SILENT
    assert note, "a judged round says why"
    return note


def result_rows(game: Round, ranked: list[tuple[int, int]], winner: int) -> list[str]:
    ordered = sorted(ranked, key=lambda item: item[0] != winner)
    counted = CAPY not in game.answers
    rows = [
        text.quip_row(
            rank,
            game.answers[author],
            game.names[author],
            votes if counted else None,
            won=author == winner,
        )
        for rank, (author, votes) in enumerate(ordered)
    ]
    assert len(rows) == len(ranked), "one row per answer"
    assert ordered[0][0] == winner, "the winner is the first row"
    return rows


def ballot(game: Round) -> ui.Card:
    answers = [game.answers[author] for author in game.order]
    picks = [
        ui.Action(f"{n}. {answer}", f"quip vote {n}")
        for n, answer in enumerate(answers, 1)
    ]
    page = text.quip_ballot(game.prompt, answers, VOTE_SECONDS)
    assert len(picks) == len(game.order), "one pick per answer"
    assert 1 < len(picks) <= MAX_ANSWERS, "ballot size in range"
    return ui.Card([page], ui.FRIENDS, picks=[picks], pick="Vote for the best answer")


class Quips(commands.Cog):
    def __init__(
        self,
        store: Store,
        rng: random.Random,
        ask: Ask,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        super().__init__()
        self.store = store
        self.rng = rng
        self.voice = Voice(ask, rng)
        self.judge = Judge(ask, rng)
        self.sleep = sleep
        self.rounds: dict[int, Round] = {}
        assert not self.rounds, "no round starts open"

    @commands.command(
        help="Start a party round: ?quip. Capy gives a prompt, friends answer in "
        "secret with the button, then all vote for the funniest answer. "
        "Play alone and capy answers too. Judge capy picks the winner of a solo "
        "round, a tie or a round with no votes. "
        "Typed forms: ?quip answer <text>, ?quip vote <number> and ?quip go."
    )
    @commands.guild_only()
    async def quip(
        self, ctx: commands.Context[commands.Bot], action: str = "", *, words: str = ""
    ) -> None:
        action = action.casefold()
        if action == "answer":
            await self.take_answer(ctx, words)
        elif action == "vote":
            await self.take_vote(ctx, words)
        elif action == "go":
            await self.take_go(ctx)
        elif action:
            await self.say(ctx, text.QUIP_USAGE)
        else:
            await self.start(ctx)

    async def say(
        self,
        ctx: commands.Context[commands.Bot],
        body: str,
        actions: tuple[ui.Action, ...] = (),
    ) -> None:
        assert body, "message has text"
        await ui.show(ctx, ui.card(body, ui.FRIENDS, actions=actions), reply=False)

    async def start(self, ctx: commands.Context[commands.Bot]) -> None:
        channel = ctx.channel.id
        if channel in self.rounds:
            await self.say(ctx, text.QUIP_BUSY)
            return
        game = Round(self.rng.choice(text.QUIP_PROMPTS))
        self.rounds[channel] = game
        assert not game.order, "a new round takes answers"
        try:
            await self.play(ctx, game)
        finally:
            game.phase = QuipPhase.DONE
            del self.rounds[channel]

    async def wait(self, game: Round, seconds: float) -> None:
        assert seconds > 0, "the wait has a length"
        timer = asyncio.ensure_future(self.sleep(seconds))
        early = asyncio.ensure_future(game.hurry.wait())
        try:
            _ = await asyncio.wait({timer, early}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            _ = timer.cancel()
            _ = early.cancel()

    async def play(self, ctx: commands.Context[commands.Bot], game: Round) -> None:
        assert game.phase == QuipPhase.ANSWERS, "round is open"
        opening = ui.card(
            text.quip_open(game.prompt, ANSWER_SECONDS),
            ui.FRIENDS,
            actions=[menus.QUIP_ANSWER],
        )
        await ui.show(ctx, opening, reply=False)
        await self.wait(game, ANSWER_SECONDS)
        game.phase = QuipPhase.VOTES if len(game.answers) > 1 else QuipPhase.DONE
        await close(opening)
        if not game.answers:
            await self.say(ctx, text.QUIP_EMPTY, (menus.QUIP,))
            return
        if game.phase == QuipPhase.DONE:
            async with ctx.typing():
                await self.add_rival(game)
        game.order = list(game.answers)
        self.rng.shuffle(game.order)
        if game.phase == QuipPhase.VOTES:
            await self.vote(ctx, game)
        await self.finish(ctx, game)

    async def add_rival(self, game: Round) -> None:
        assert len(game.answers) == 1, "capy joins only a solo round"
        taken = {answer.casefold() for answer in game.answers.values()}
        rival = await self.judge.rival(game.prompt)
        if not rival or rival.casefold() in taken:
            free = [a for a in text.RIVAL_ANSWERS if a.casefold() not in taken]
            rival = self.rng.choice(free)
        game.answers[CAPY] = rival
        game.names[CAPY] = text.CAPY_NAME
        assert rival.casefold() not in taken, "capy gives its own answer"

    async def vote(self, ctx: commands.Context[commands.Bot], game: Round) -> None:
        assert game.phase == QuipPhase.VOTES, "the ballot is open"
        assert not game.votes, "no vote before the ballot"
        votes = ballot(game)
        await ui.show(ctx, votes, reply=False)
        await self.sleep(VOTE_SECONDS)
        game.phase = QuipPhase.DONE
        await close(votes)

    async def decide(self, game: Round, tied: list[int]) -> tuple[int, str]:
        assert tied, "a round has a leader"
        if len(tied) == 1:
            task = LINE_PROMPT.format(prompt=game.prompt, answer=game.answers[tied[0]])
            return tied[0], await self.voice.line(task, text.QUIP_LINES)
        ruling = await self.judge.rule(game.prompt, [game.answers[a] for a in tied])
        assert 0 <= ruling.winner < len(tied), "the judge picks a leader"
        return tied[ruling.winner], ruling.reason

    def record(self, guild: int, game: Round, winner: int) -> None:
        assert winner in game.answers, "the winner gave an answer"
        if winner != CAPY:
            self.store.add_quip_win(guild, winner)
        news = quip_news(game.names[winner], game.prompt, game.answers[winner])
        self.store.add_news(guild, int(time.time()), news)

    async def finish(self, ctx: commands.Context[commands.Bot], game: Round) -> None:
        assert game.phase == QuipPhase.DONE, "votes are closed"
        ranked = ranking(game)
        tied = leaders(ranked)
        if ctx.guild is None:
            return
        async with ctx.typing():
            winner, line = await self.decide(game, tied)
        self.record(ctx.guild.id, game, winner)
        top = self.store.quip_top(ctx.guild.id, BOARD_SIZE)
        board = ", ".join(f"<@{user}> {n}" for user, n in top)
        body = text.quip_results(
            game.prompt,
            result_rows(game, ranked, winner),
            text.quip_line(line, judge_note(game, len(tied))),
            board,
        )
        await self.say(ctx, body, (menus.QUIP,))

    async def take_answer(self, ctx: commands.Context[commands.Bot], raw: str) -> None:
        game = self.rounds.get(ctx.channel.id)
        answer = clean_answer(raw)
        user = ctx.author.id
        assert len(answer) <= MAX_ANSWER, "answer stays short"
        problem = ""
        if game is None or game.phase != QuipPhase.ANSWERS:
            problem = text.QUIP_NONE
        elif not answer:
            problem = text.QUIP_USAGE
        elif user in game.answers:
            problem = text.QUIP_ANSWERED
        elif len(game.answers) >= MAX_ANSWERS:
            problem = text.QUIP_FULL
        if problem or game is None:
            await self.say(ctx, problem)
            return
        game.answers[user] = answer
        game.names[user] = clean_answer(ctx.author.display_name) or "a friend"
        assert user in game.names, "author has a name"
        joined = text.quip_joined(game.names[user], len(game.answers))
        await self.say(ctx, joined, (menus.QUIP_GO,))

    async def take_go(self, ctx: commands.Context[commands.Bot]) -> None:
        game = self.rounds.get(ctx.channel.id)
        if game is None or game.phase != QuipPhase.ANSWERS:
            await self.say(ctx, text.QUIP_NONE)
            return
        if ctx.author.id not in game.answers:
            await self.say(ctx, text.QUIP_NO_GO)
            return
        assert game.answers, "a friend answered"
        game.hurry.set()

    async def take_vote(self, ctx: commands.Context[commands.Bot], raw: str) -> None:
        game = self.rounds.get(ctx.channel.id)
        voter = ctx.author.id
        assert voter > 0, "member ids are positive"
        if game is None or game.phase != QuipPhase.VOTES or not game.order:
            await self.say(ctx, text.QUIP_NO_VOTE)
            return
        choice = parse_choice(raw, len(game.order))
        problem = ""
        if choice is None:
            problem = text.QUIP_USAGE
        elif game.order[choice - 1] == voter:
            problem = text.QUIP_OWN
        elif voter in game.votes:
            problem = text.QUIP_VOTED
        if problem or choice is None:
            await self.say(ctx, problem)
            return
        game.votes[voter] = game.order[choice - 1]
        name = clean_answer(ctx.author.display_name) or "a friend"
        assert game.votes[voter] != voter, "no vote for the own answer"
        await self.say(ctx, text.quip_voted(name, len(game.votes)))
