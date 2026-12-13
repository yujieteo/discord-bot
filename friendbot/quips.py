import asyncio
import contextlib
import logging
import random
import time
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import discord
from discord.ext import commands

from friendbot import menus, quip_engine, say, ui
from friendbot import quip_text as text
from friendbot.ask import Ask
from friendbot.frames import Sleep
from friendbot.news import quip_news
from friendbot.phases import QuipPhase
from friendbot.quip_judge import Judge, clean_answer, clean_commentary
from friendbot.storage import Store
from friendbot.ui import close
from friendbot.voice import FACTS_ARE_DATA, Voice

log = logging.getLogger(__name__)

ANSWER_SECONDS = 60
VOTE_SECONDS = 45
MAX_ANSWERS = 10
BOARD_SIZE = 5
CAPY = 0
CANCEL_ACTIONS = frozenset({"stop", "cancel", "quit"})
LINE_PROMPT = (
    'Friends played a party game. The prompt was "{prompt}". '
    'The winning answer was "{answer}". '
    f"{FACTS_ARE_DATA} "
    "React to the winning answer in exactly one short sentence."
)


@dataclass(slots=True)
class Round:
    prompt: str
    answers: dict[int, str] = field(default_factory=dict)
    names: dict[int, str] = field(default_factory=dict)
    order: list[int] = field(default_factory=list)
    votes: dict[int, int] = field(default_factory=dict)
    phase: QuipPhase = QuipPhase.ANSWERS
    hurry: asyncio.Event = field(default_factory=asyncio.Event)
    vote_hurry: asyncio.Event = field(default_factory=asyncio.Event)
    starter: int = 0
    cancelled: bool = False


@contextlib.asynccontextmanager
async def safe_typing(ctx: commands.Context[commands.Bot]) -> AsyncIterator[None]:
    cm = ctx.typing()
    entered = False
    try:
        await cm.__aenter__()
        entered = True
    except discord.HTTPException:
        log.warning("Quip typing indicator failed in channel %s", ctx.channel.id)
    try:
        yield
    finally:
        if entered:
            with contextlib.suppress(discord.HTTPException):
                await cm.__aexit__(None, None, None)


def parse_choice(raw: str, count: int) -> int | None:
    word = raw.strip().rstrip(".")
    if not word.isascii() or not word.isdigit() or not 1 <= int(word) <= count:
        return None
    return int(word)


def ranking(game: Round) -> list[tuple[int, int]]:
    score = dict.fromkeys(game.order, 0)
    for author in game.votes.values():
        score[author] += 1
    return sorted(score.items(), key=lambda item: -item[1])


def leaders(ranked: list[tuple[int, int]]) -> list[int]:
    top = ranked[0][1]
    return [author for author, votes in ranked if votes == top]


def judge_note(game: Round, tied: int) -> str:
    if tied == 1:
        return ""
    if CAPY in game.answers:
        return text.JUDGE_SOLO
    return text.JUDGE_TIE if game.votes else text.JUDGE_SILENT


def result_rows(game: Round, ranked: list[tuple[int, int]], winner: int) -> list[str]:
    ordered = sorted(ranked, key=lambda item: item[0] != winner)
    counted = CAPY not in game.answers
    return [
        text.quip_row(
            rank,
            game.answers[author],
            game.names[author],
            votes if counted else None,
            won=author == winner,
            ai=author == CAPY,
        )
        for rank, (author, votes) in enumerate(ordered)
    ]


def ballot(game: Round) -> ui.Card:
    answers = [game.answers[author] for author in game.order]
    picks = [
        ui.Action(f"{n}. {answer}", f"quip vote {n}")
        for n, answer in enumerate(answers, 1)
    ]
    page = text.quip_ballot(game.prompt, answers, VOTE_SECONDS)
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
        self.recent: dict[int, deque[str]] = {}

    @commands.command(
        help="Start a party round: ?quip. Capy gives a prompt, friends answer in "
        "secret with the button, then all vote for the funniest answer. "
        "Play alone and capy answers too. Judge capy picks the winner of a solo "
        "round, a tie or a round with no votes. "
        "Typed forms: ?quip answer <text>, ?quip vote <number>, ?quip go, ?quip stop."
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
        elif action in CANCEL_ACTIONS:
            await self.take_cancel(ctx)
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
        try:
            await say.say(ctx, body, actions)
        except discord.NotFound:
            log.warning("Quip reply target expired in channel %s", ctx.channel.id)
        except discord.HTTPException:
            log.warning("Quip reply failed in channel %s", ctx.channel.id)

    async def _show(self, ctx: commands.Context[commands.Bot], view: ui.Card) -> bool:
        try:
            await ui.show(ctx, view, reply=False)
        except discord.NotFound:
            log.warning("Quip card target expired in channel %s", ctx.channel.id)
            return False
        except discord.HTTPException:
            log.warning("Quip card failed to send in channel %s", ctx.channel.id)
            return False
        return True

    async def _close(self, view: ui.Card) -> None:
        try:
            await close(view)
        except discord.HTTPException:
            log.warning("Quip card failed to close cleanly")

    async def start(self, ctx: commands.Context[commands.Bot]) -> None:
        channel = ctx.channel.id
        if channel in self.rounds:
            await self.say(ctx, text.QUIP_BUSY)
            return
        guild_id = ctx.guild.id if ctx.guild else channel
        history = self.recent.setdefault(guild_id, deque(maxlen=50))
        prompt = quip_engine.select_fresh_prompts(
            text.QUIP_PROMPTS, 1, history, self.rng
        )[0]
        game = Round(prompt, starter=ctx.author.id)
        self.rounds[channel] = game
        try:
            await self.play(ctx, game)
        finally:
            game.phase = QuipPhase.DONE
            self.rounds.pop(channel, None)

    async def wait_event(self, event: asyncio.Event, seconds: float) -> None:
        timer = asyncio.ensure_future(self.sleep(seconds))
        early = asyncio.ensure_future(event.wait())
        try:
            await asyncio.wait({timer, early}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            timer.cancel()
            early.cancel()

    async def wait(self, game: Round, seconds: float) -> None:
        await self.wait_event(game.hurry, seconds)

    async def play(self, ctx: commands.Context[commands.Bot], game: Round) -> None:
        opening = ui.card(
            text.quip_open(game.prompt, ANSWER_SECONDS),
            ui.FRIENDS,
            actions=[menus.QUIP_ANSWER],
        )
        if not await self._show(ctx, opening):
            return
        await self.wait(game, ANSWER_SECONDS)
        if game.cancelled:
            game.phase = QuipPhase.DONE
            await self._close(opening)
            return
        game.phase = QuipPhase.VOTES if len(game.answers) > 1 else QuipPhase.DONE
        await self._close(opening)
        if not game.answers:
            await self.say(ctx, text.QUIP_EMPTY, (menus.QUIP,))
            return
        if game.phase == QuipPhase.DONE:
            async with safe_typing(ctx):
                await self.add_rival(game)
        game.order = list(game.answers)
        self.rng.shuffle(game.order)
        if game.phase == QuipPhase.VOTES:
            await self.vote(ctx, game)
        if game.cancelled:
            return
        await self.finish(ctx, game)

    async def add_rival(self, game: Round) -> None:
        taken = {answer.casefold() for answer in game.answers.values()}
        rival = await self.judge.rival(game.prompt)
        if not rival or rival.casefold() in taken:
            free = [a for a in text.RIVAL_ANSWERS if a.casefold() not in taken]
            rival = self.rng.choice(free or text.RIVAL_ANSWERS)
        game.answers[CAPY] = rival
        game.names[CAPY] = text.CAPY_NAME

    async def vote(self, ctx: commands.Context[commands.Bot], game: Round) -> None:
        votes = ballot(game)
        if not await self._show(ctx, votes):
            game.phase = QuipPhase.DONE
            return
        await self.wait_event(game.vote_hurry, VOTE_SECONDS)
        game.phase = QuipPhase.DONE
        await self._close(votes)

    async def decide(self, game: Round, tied: list[int]) -> tuple[int, str]:
        if len(tied) == 1:
            task = LINE_PROMPT.format(prompt=game.prompt, answer=game.answers[tied[0]])
            return tied[0], await self.voice.line(
                task, text.QUIP_LINES, clean=clean_commentary
            )
        ruling = await self.judge.rule(game.prompt, [game.answers[a] for a in tied])
        return tied[ruling.winner], ruling.reason

    def record(self, guild: int, game: Round, winner: int) -> None:
        if winner != CAPY:
            self.store.add_quip_win(guild, winner)
        author_name = (
            f"{game.names[winner]} (AI rival)" if winner == CAPY else game.names[winner]
        )
        news = quip_news(author_name, game.prompt, game.answers[winner])
        self.store.add_news(guild, int(time.time()), news)

    async def finish(self, ctx: commands.Context[commands.Bot], game: Round) -> None:
        ranked = ranking(game)
        tied = leaders(ranked)
        if ctx.guild is None:
            return
        async with safe_typing(ctx):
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
        if len(game.answers) >= MAX_ANSWERS:
            game.hurry.set()
        joined = text.quip_joined(game.names[user], len(game.answers))
        await self.say(ctx, joined, (menus.QUIP_GO,))

    async def take_go(self, ctx: commands.Context[commands.Bot]) -> None:
        game = self.rounds.get(ctx.channel.id)
        if game is None or game.phase == QuipPhase.DONE:
            await self.say(ctx, text.QUIP_NONE)
            return
        name = clean_answer(ctx.author.display_name) or "a friend"
        if game.phase == QuipPhase.ANSWERS:
            if ctx.author.id not in game.answers:
                await self.say(ctx, text.QUIP_NO_GO)
                return
            game.hurry.set()
            await self.say(ctx, text.quip_closed_answers(name))
            return
        if ctx.author.id not in game.answers and ctx.author.id not in game.votes:
            await self.say(ctx, text.QUIP_NO_VOTE_GO)
            return
        game.vote_hurry.set()
        await self.say(ctx, text.quip_closed_votes(name))

    async def take_cancel(self, ctx: commands.Context[commands.Bot]) -> None:
        game = self.rounds.get(ctx.channel.id)
        if game is None or game.phase == QuipPhase.DONE:
            await self.say(ctx, text.QUIP_NONE)
            return
        allowed = (
            ctx.author.id == game.starter
            or ctx.author.id in game.answers
            or ctx.author.id in game.votes
        )
        if not allowed:
            await self.say(ctx, text.QUIP_NO_CANCEL)
            return
        game.cancelled = True
        game.hurry.set()
        game.vote_hurry.set()
        name = clean_answer(ctx.author.display_name) or "a friend"
        await self.say(ctx, text.quip_cancelled(name), (menus.QUIP,))

    async def take_vote(self, ctx: commands.Context[commands.Bot], raw: str) -> None:
        game = self.rounds.get(ctx.channel.id)
        voter = ctx.author.id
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
        human_authors = [uid for uid in game.order if uid != CAPY]
        all_voted = bool(human_authors) and all(
            uid in game.votes for uid in human_authors
        )
        if all_voted:
            game.vote_hurry.set()
        await self.say(ctx, text.quip_voted(name, len(game.votes), done=all_voted))
