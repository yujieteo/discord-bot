import asyncio
import contextlib
import logging
import random
import time
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field

import discord
from discord.ext import commands

from friendbot import menus, messages, say, ui
from friendbot import tabletop_text as text
from friendbot.party import name_of
from friendbot.storage import Store
from friendbot.ui import close

log = logging.getLogger(__name__)

COLUMNS = 7
ROWS = 6
LINE = 4
IDLE_SECONDS = 600
SLICES = 6
NIBBLE_SECONDS = 60.0
MAX_GUESSES = 60
WAYS = ((1, 0), (0, 1), (1, 1), (1, -1))
CANCEL_WORDS = frozenset({"cancel", "stop", "quit"})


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
        return self.cells[col][row] if inside else None

    def wins(self, col: int) -> bool:
        row = len(self.cells[col]) - 1
        mark = self.cells[col][row]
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
        return all(len(col) == ROWS for col in self.cells)


@dataclass
class Word:
    secret: str
    found: set[str] = field(default_factory=set[str])
    missed: list[str] = field(default_factory=list[str])

    @property
    def shown(self) -> str:
        return " ".join(c if c in self.found else "_" for c in self.secret)

    @property
    def left(self) -> int:
        return SLICES - len(self.missed)

    @property
    def done(self) -> bool:
        solved = set(self.secret) <= self.found
        return solved or self.left == 0

    def take(self, guess: str) -> None:
        if guess == self.secret:
            self.found |= set(self.secret)
        elif len(guess) == 1 and guess in self.secret:
            self.found.add(guess)
        elif guess not in self.missed and guess not in self.found:
            self.missed.append(guess)


def is_command(raw: str) -> bool:
    return raw.lstrip().startswith("?")


def is_guess(raw: str, size: int) -> bool:
    if is_command(raw):
        return False
    word = raw.strip().lower()
    letters = word.isascii() and word.isalpha()
    return letters and len(word) in {1, size}


def guess_listener(
    ctx: commands.Context[commands.Bot],
    word: Word,
    guesses: asyncio.Queue[discord.Message],
) -> Callable[[discord.Message], Coroutine[None, None, None]]:
    async def collect(message: discord.Message) -> None:
        here = message.guild == ctx.guild and message.channel.id == ctx.channel.id
        if not here or message.author.bot or is_command(message.content):
            return
        trimmed = message.content.strip().lower()
        if trimmed in CANCEL_WORDS or is_guess(message.content, len(word.secret)):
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

    async def say(
        self,
        ctx: commands.Context[commands.Bot],
        body: str,
        actions: tuple[ui.Action, ...] = (),
    ) -> None:
        try:
            await say.say(ctx, body, actions)
        except discord.NotFound:
            log.warning("Tabletop reply target expired in channel %s", ctx.channel.id)
        except discord.HTTPException:
            log.warning("Tabletop reply failed in channel %s", ctx.channel.id)

    async def _close(self, view: ui.Card) -> None:
        try:
            await close(view)
        except discord.HTTPException:
            log.warning("Tabletop card failed to close cleanly")

    @commands.command(
        help="Play Four in a Row with a friend: `?four @friend`. Take turns with "
        "the number buttons. Four pieces in a line win. Use `?four stop` to end "
        "an active game. No stakes."
    )
    @commands.guild_only()
    async def four(self, ctx: commands.Context[commands.Bot], *, who: str = "") -> None:
        word = who.strip()
        if word.casefold() in CANCEL_WORDS:
            await self.stop_board(ctx)
            return
        if word.isascii() and word.isdigit():
            await self.move(ctx, int(word) - 1)
            return
        if not word:
            await self.say(ctx, text.FOUR_USAGE)
            return
        old = self.boards.get(ctx.channel.id)
        live = old is not None and time.monotonic() - old.moved < IDLE_SECONDS
        if live:
            await self.say(ctx, text.FOUR_BUSY)
            return
        friend = await commands.MemberConverter().convert(ctx, word)
        if friend.bot or friend.id == ctx.author.id:
            await self.say(ctx, messages.PICK_OTHER)
            return
        if old is not None and old.view is not None:
            await self._close(old.view)
        board = Board(
            (ctx.author.id, friend.id), (name_of(ctx.author), name_of(friend))
        )
        self.boards[ctx.channel.id] = board
        await self.show_board(ctx, board, text.four_turn(text.MARKS[0], board.names[0]))

    async def stop_board(self, ctx: commands.Context[commands.Bot]) -> None:
        board = self.boards.get(ctx.channel.id)
        if board is None or time.monotonic() - board.moved >= IDLE_SECONDS:
            self.boards.pop(ctx.channel.id, None)
            await self.say(ctx, text.FOUR_NONE)
            return
        if ctx.author.id not in board.players:
            await self.say(ctx, text.four_others(board.names))
            return
        del self.boards[ctx.channel.id]
        if board.view is not None:
            await self._close(board.view)
        await self.say(ctx, text.four_stopped(name_of(ctx.author)))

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
            await self._close(old)
        if board.view is not view:
            return
        try:
            await ui.show(ctx, view, reply=False)
        except discord.NotFound:
            log.warning("Four board target expired in channel %s", ctx.channel.id)
        except discord.HTTPException:
            log.warning("Four board failed to send in channel %s", ctx.channel.id)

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
        help="Guess a hidden word with the channel: `?nibble`. Type one letter "
        "or the whole word. Type `stop` or `cancel` to end early. "
        "Each miss lets Capy eat a slice of melon."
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
        return ui.card(page, ui.FRIENDS)

    async def run_word(self, ctx: commands.Context[commands.Bot]) -> None:
        pool = (*messages.SCRAMBLE_WORDS, *text.NIBBLE_WORDS)
        word = Word(self.rng.choice(pool))
        try:
            card = await ctx.send(view=self.word_card(word))
        except discord.HTTPException:
            log.warning("Nibble card failed to send in channel %s", ctx.channel.id)
            return
        winner = ""
        cancelled_by = ""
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
                token = guess.content.strip().lower()
                if token in CANCEL_WORDS:
                    cancelled_by = name_of(guess.author)
                    break
                word.take(token)
                with contextlib.suppress(discord.HTTPException):
                    await card.edit(view=self.word_card(word), allowed_mentions=ui.NONE)
                if word.done:
                    winner = name_of(guess.author)
                    break
        finally:
            ctx.bot.remove_listener(collect, "on_message")
        if cancelled_by:
            end = text.nibble_cancelled(cancelled_by, word.secret)
            await self.say(ctx, end, (menus.NIBBLE,))
            return
        solved = set(word.secret) <= word.found
        end = (
            text.nibble_win(winner, word.secret, word.left)
            if solved
            else text.nibble_loss(word.secret, slow=word.left > 0)
        )
        await self.say(ctx, end, (menus.NIBBLE,))
