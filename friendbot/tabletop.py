import asyncio
import contextlib
import random
import time
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field

import discord
from discord.ext import commands

from friendbot import menus, messages, ui
from friendbot import tabletop_text as text
from friendbot.party import name_of
from friendbot.storage import Store
from friendbot.ui import close

COLUMNS = 7
ROWS = 6
LINE = 4
IDLE_SECONDS = 600
SLICES = 6
NIBBLE_SECONDS = 60.0
MAX_GUESSES = 60
WAYS = ((1, 0), (0, 1), (1, 1), (1, -1))


@dataclass
class Board:
    players: tuple[int, int]
    names: tuple[str, str]
    cells: list[list[int]] = field(default_factory=lambda: [[] for _ in range(COLUMNS)])
    turn: int = 0
    moved: float = field(default_factory=time.monotonic)
    view: ui.Card | None = None

    def at(self, col: int, row: int) -> int | None:
        inside = 0 <= col < COLUMNS and 0 <= row < len(self.cells[col])
        assert col < COLUMNS + LINE, "the look stays near the board"
        return self.cells[col][row] if inside else None

    def wins(self, col: int) -> bool:
        row = len(self.cells[col]) - 1
        mark = self.cells[col][row]
        assert row >= 0, "the column has a piece"
        for dx, dy in WAYS:
            run = 1
            for way in (1, -1):
                step = 1
                while self.at(col + dx * step * way, row + dy * step * way) == mark:
                    run, step = run + 1, step + 1
            if run >= LINE:
                return True
        return False

    def full(self) -> bool:
        result = all(len(col) == ROWS for col in self.cells)
        assert all(len(col) <= ROWS for col in self.cells), "columns fit the board"
        return result


@dataclass
class Word:
    secret: str
    found: set[str] = field(default_factory=set[str])
    missed: list[str] = field(default_factory=list[str])

    @property
    def shown(self) -> str:
        shown = " ".join(c if c in self.found else "_" for c in self.secret)
        assert len(shown) == 2 * len(self.secret) - 1, "one mark per letter"
        return shown

    @property
    def left(self) -> int:
        left = SLICES - len(self.missed)
        assert left >= 0, "slices are not negative"
        return left

    @property
    def done(self) -> bool:
        solved = set(self.secret) <= self.found
        assert self.left >= 0, "slices are not negative"
        return solved or self.left == 0

    def take(self, guess: str) -> None:
        assert guess, "a guess has letters"
        if guess == self.secret:
            self.found |= set(self.secret)
        elif len(guess) == 1 and guess in self.secret:
            self.found.add(guess)
        elif guess not in self.missed and guess not in self.found:
            self.missed.append(guess)


def is_guess(raw: str, size: int) -> bool:
    word = raw.strip().lower()
    letters = word.isascii() and word.isalpha()
    assert size > 0, "the word has letters"
    return letters and len(word) in {1, size}


def guess_listener(
    ctx: commands.Context[commands.Bot],
    word: Word,
    guesses: asyncio.Queue[discord.Message],
) -> Callable[[discord.Message], Coroutine[None, None, None]]:
    async def collect(message: discord.Message) -> None:
        here = message.guild == ctx.guild and message.channel.id == ctx.channel.id
        if (
            here
            and not message.author.bot
            and is_guess(message.content, len(word.secret))
        ):
            with contextlib.suppress(asyncio.QueueFull):
                guesses.put_nowait(message)

    return collect


class Tabletop(commands.Cog):
    def __init__(self, store: Store, rng: random.Random) -> None:
        super().__init__()
        self.store = store
        self.rng = rng
        self.boards: dict[int, Board] = {}
        self.words: set[int] = set()
        assert not self.boards, "no board starts open"

    async def say(
        self,
        ctx: commands.Context[commands.Bot],
        body: str,
        actions: tuple[ui.Action, ...] = (),
    ) -> None:
        assert body, "message has text"
        await ui.show(ctx, ui.card(body, ui.FRIENDS, actions=actions), reply=False)

    @commands.command(
        help="Play four in a row with a friend: ?four @friend. Take turns with "
        "the number buttons. Four pieces in a line win. No stakes."
    )
    @commands.guild_only()
    async def four(self, ctx: commands.Context[commands.Bot], *, who: str = "") -> None:
        word = who.strip()
        if word.isascii() and word.isdigit():
            await self.move(ctx, int(word) - 1)
            return
        if not word:
            await self.say(ctx, text.FOUR_USAGE)
            return
        friend = await commands.MemberConverter().convert(ctx, word)
        old = self.boards.get(ctx.channel.id)
        live = old is not None and time.monotonic() - old.moved < IDLE_SECONDS
        if friend.bot or friend.id == ctx.author.id or live:
            await self.say(ctx, text.FOUR_BUSY if live else messages.PICK_OTHER)
            return
        if old is not None and old.view is not None:
            await close(old.view)
        board = Board(
            (ctx.author.id, friend.id), (name_of(ctx.author), name_of(friend))
        )
        self.boards[ctx.channel.id] = board
        await self.show_board(ctx, board, text.four_turn(text.MARKS[0], board.names[0]))

    async def show_board(
        self,
        ctx: commands.Context[commands.Bot],
        board: Board,
        end: str,
        *,
        over: bool = False,
    ) -> None:
        page = text.four_text(board.names, text.four_board(board.cells, ROWS), end)
        actions = [] if over else menus.four_moves(COLUMNS)
        view = ui.card(page, ui.FRIENDS, actions=actions)
        if actions:
            view.timeout = IDLE_SECONDS
        old, board.view = board.view, view
        if old is not None:
            await close(old)
        if board.view is not view:
            return
        assert view.pages, "the board has a page"
        await ui.show(ctx, view, reply=False)

    async def move(self, ctx: commands.Context[commands.Bot], col: int) -> None:
        board = self.boards.get(ctx.channel.id)
        if board is None:
            await self.say(ctx, text.FOUR_NONE)
            return
        if ctx.author.id not in board.players:
            await self.say(ctx, text.four_others(board.names))
            return
        if ctx.author.id != board.players[board.turn]:
            await self.say(ctx, text.FOUR_WAIT)
            return
        if not 0 <= col < COLUMNS or len(board.cells[col]) >= ROWS:
            await self.say(ctx, text.FOUR_FULL)
            return
        board.cells[col].append(board.turn)
        board.moved = time.monotonic()
        await self.after_move(ctx, board, col)

    async def after_move(
        self, ctx: commands.Context[commands.Bot], board: Board, col: int
    ) -> None:
        mover = board.turn
        assert board.cells[col], "the move is on the board"
        if board.wins(col):
            del self.boards[ctx.channel.id]
            end = text.four_win(text.MARKS[mover], board.names[mover])
            await self.show_board(ctx, board, end, over=True)
            if ctx.guild is not None:
                news = text.four_news(board.names[mover], board.names[1 - mover])
                self.store.add_news(ctx.guild.id, int(time.time()), news)
        elif board.full():
            del self.boards[ctx.channel.id]
            await self.show_board(ctx, board, text.FOUR_DRAW, over=True)
        else:
            board.turn = 1 - mover
            turn = text.four_turn(text.MARKS[board.turn], board.names[board.turn])
            await self.show_board(ctx, board, turn)

    @commands.command(
        help="Guess a hidden word with the channel: ?nibble. Type one letter, "
        "or the whole word. Each miss lets capy eat a slice of melon."
    )
    @commands.guild_only()
    async def nibble(self, ctx: commands.Context[commands.Bot]) -> None:
        channel = ctx.channel.id
        if channel in self.words:
            await self.say(ctx, text.NIBBLE_BUSY)
            return
        self.words.add(channel)
        try:
            await self.run_word(ctx)
        finally:
            self.words.discard(channel)

    def word_card(self, word: Word) -> ui.Card:
        page = text.nibble_text(word.shown, word.left, len(word.missed), word.missed)
        assert page, "the word has a page"
        return ui.card(page, ui.FRIENDS)

    async def run_word(self, ctx: commands.Context[commands.Bot]) -> None:
        pool = (*messages.SCRAMBLE_WORDS, *text.NIBBLE_WORDS)
        word = Word(self.rng.choice(pool))
        card = await ctx.send(view=self.word_card(word))
        winner = ""
        guesses: asyncio.Queue[discord.Message] = asyncio.Queue(maxsize=MAX_GUESSES)
        collect = guess_listener(ctx, word, guesses)
        ctx.bot.add_listener(collect, "on_message")
        try:
            for _ in range(MAX_GUESSES):
                try:
                    guess = await asyncio.wait_for(
                        guesses.get(), timeout=NIBBLE_SECONDS
                    )
                except TimeoutError:
                    break
                word.take(guess.content.strip().lower())
                with contextlib.suppress(discord.HTTPException):
                    _ = await card.edit(
                        view=self.word_card(word), allowed_mentions=ui.NONE
                    )
                if word.done:
                    winner = name_of(guess.author)
                    break
        finally:
            ctx.bot.remove_listener(collect, "on_message")
        solved = set(word.secret) <= word.found
        end = (
            text.nibble_win(winner, word.secret, word.left)
            if solved
            else text.nibble_loss(word.secret, slow=word.left > 0)
        )
        await self.say(ctx, end, (menus.NIBBLE,))
