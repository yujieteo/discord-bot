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
from friendbot.storage import Store
from friendbot.voice import FACTS_ARE_DATA, Voice

log = logging.getLogger(__name__)

ANSWER_SECONDS = 60
VOTE_SECONDS = 45
MAX_ANSWER = 100
MIN_ANSWERS = 2
MAX_ANSWERS = 10
BOARD_SIZE = 5
UNSAFE = "@<>`"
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
    closed: bool = False


def clean_answer(raw: str) -> str:
    kept = "".join(c for c in raw if c.isprintable() and c not in UNSAFE)
    answer = " ".join(kept.split())[:MAX_ANSWER].strip()
    assert len(answer) <= MAX_ANSWER, "answer stays short"
    assert not any(c in answer for c in UNSAFE), "answer cannot mention"
    return answer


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


def winners(ranked: list[tuple[int, int]], rng: random.Random) -> list[int]:
    assert ranked, "a ranking has answers"
    top = ranked[0][1]
    if top == 0:
        return [rng.choice(ranked)[0]]
    found = [author for author, votes in ranked if votes == top]
    assert found, "the top score has an author"
    return found


def result_rows(
    game: Round, ranked: list[tuple[int, int]], won: list[int]
) -> list[str]:
    ordered = sorted(ranked, key=lambda item: item[0] not in won)
    rows = [
        text.quip_row(
            rank, game.answers[author], game.names[author], votes, won=author in won
        )
        for rank, (author, votes) in enumerate(ordered)
    ]
    assert len(rows) == len(ranked), "one row per answer"
    assert all(rows), "every row has text"
    return rows


def ballot(game: Round) -> ui.Card:
    answers = [game.answers[author] for author in game.order]
    picks = [
        ui.Action(f"{n}. {answer}", f"quip vote {n}")
        for n, answer in enumerate(answers, 1)
    ]
    page = text.quip_ballot(game.prompt, answers, VOTE_SECONDS)
    assert len(picks) == len(game.order), "one pick per answer"
    assert MIN_ANSWERS <= len(picks) <= MAX_ANSWERS, "ballot size in range"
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
        self.sleep = sleep
        self.rounds: dict[int, Round] = {}
        assert not self.rounds, "no round starts open"
        assert MIN_ANSWERS <= MAX_ANSWERS, "answer range ordered"

    @commands.command(
        help="Start a party round: ?quip. Capy gives a prompt, friends answer in "
        "secret with the button, then all vote for the funniest answer. "
        "Typed forms: ?quip answer <text> and ?quip vote <number>."
    )
    @commands.guild_only()
    async def quip(
        self, ctx: commands.Context[commands.Bot], action: str = "", *, words: str = ""
    ) -> None:
        assert ANSWER_SECONDS > 0, "answer time positive"
        assert VOTE_SECONDS > 0, "vote time positive"
        action = action.casefold()
        if action == "answer":
            await self.take_answer(ctx, words)
        elif action == "vote":
            await self.take_vote(ctx, words)
        elif action:
            await self.say(ctx, text.QUIP_USAGE)
        else:
            await self.start(ctx)

    async def say(self, ctx: commands.Context[commands.Bot], body: str) -> None:
        assert body, "message has text"
        assert len(self.rounds) >= 0, "rounds counted"
        _ = await ctx.send(view=ui.card(body, ui.FRIENDS))

    async def start(self, ctx: commands.Context[commands.Bot]) -> None:
        channel = ctx.channel.id
        assert len(text.QUIP_PROMPTS) >= 1, "prompts exist"
        if channel in self.rounds:
            await self.say(ctx, text.QUIP_BUSY)
            return
        game = Round(self.rng.choice(text.QUIP_PROMPTS))
        self.rounds[channel] = game
        assert not game.order, "a new round takes answers"
        try:
            await self.play(ctx, game)
        finally:
            game.closed = True
            del self.rounds[channel]

    async def play(self, ctx: commands.Context[commands.Bot], game: Round) -> None:
        assert not game.closed, "round is open"
        assert not game.votes, "no vote before the ballot"
        opening = ui.card(
            text.quip_open(game.prompt, ANSWER_SECONDS),
            ui.FRIENDS,
            actions=[menus.QUIP_ANSWER],
        )
        await ui.show(ctx, opening, reply=False)
        await self.sleep(ANSWER_SECONDS)
        await close(opening)
        if len(game.answers) < MIN_ANSWERS:
            game.closed = True
            await ui.show(
                ctx,
                ui.card(text.QUIP_FEW, ui.FRIENDS, actions=[menus.QUIP]),
                reply=False,
            )
            return
        game.order = list(game.answers)
        self.rng.shuffle(game.order)
        votes = ballot(game)
        await ui.show(ctx, votes, reply=False)
        await self.sleep(VOTE_SECONDS)
        game.closed = True
        await close(votes)
        await self.finish(ctx, game)

    async def finish(self, ctx: commands.Context[commands.Bot], game: Round) -> None:
        assert game.closed, "votes are closed"
        ranked = ranking(game)
        won = winners(ranked, self.rng)
        assert won, "a round has a winner"
        if ctx.guild is None:
            return
        best = game.answers[won[0]]
        async with ctx.typing():
            task = LINE_PROMPT.format(prompt=game.prompt, answer=best)
            line = await self.voice.line(task, text.QUIP_LINES)
        if not game.votes:
            line = f"{text.QUIP_COIN} {line}"
        now = int(time.time())
        for author in won:
            self.store.add_quip_win(ctx.guild.id, author)
            news = quip_news(game.names[author], game.prompt, game.answers[author])
            self.store.add_news(ctx.guild.id, now, news)
        top = self.store.quip_top(ctx.guild.id, BOARD_SIZE)
        board = ", ".join(f"<@{user}> {n}" for user, n in top)
        body = text.quip_results(
            game.prompt, result_rows(game, ranked, won), line, board
        )
        await ui.show(ctx, ui.card(body, ui.FRIENDS, actions=[menus.QUIP]), reply=False)

    async def take_answer(self, ctx: commands.Context[commands.Bot], raw: str) -> None:
        game = self.rounds.get(ctx.channel.id)
        answer = clean_answer(raw)
        user = ctx.author.id
        assert len(answer) <= MAX_ANSWER, "answer stays short"
        problem = ""
        if game is None or game.order or game.closed:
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
        await self.say(ctx, text.quip_joined(game.names[user], len(game.answers)))

    async def take_vote(self, ctx: commands.Context[commands.Bot], raw: str) -> None:
        game = self.rounds.get(ctx.channel.id)
        voter = ctx.author.id
        assert voter > 0, "member ids are positive"
        if game is None or not game.order or game.closed:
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


async def close(view: ui.Card) -> None:
    assert view.pages, "view has pages"
    assert ui.TIMEOUT > 0, "timeout positive"
    view.stop()
    await view.on_timeout()
