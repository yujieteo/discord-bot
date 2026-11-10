import asyncio
import io
import random
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime

import discord
from discord.ext import commands

from friendbot import art_text as text
from friendbot import menus, ui
from friendbot.art_faces import EXTRAS, HATS, MOODS, paint_persona, persona
from friendbot.art_flags import flag_facts, paint_flag
from friendbot.art_gallery import STYLES, paint_art, split_style, style_for
from friendbot.art_gifts import paint_flowers, paint_swatches
from friendbot.art_marks import paint_maze, paint_seal
from friendbot.art_sky import paint_sky, sky_facts

FILENAME = "capy-art.png"
CACHE = 24
MAX_QUEUE = 4
STYLE_PICK = "Same words, another style"
Painted = tuple[bytes, str]


@dataclass(frozen=True)
class Frame:
    key: str
    maker: Callable[[], Painted]
    body: Callable[[str], str]
    actions: Sequence[ui.Action] = ()
    picks: Sequence[ui.Action] = ()


class Art(commands.Cog):
    def __init__(self, rng: random.Random) -> None:
        super().__init__()
        self.rng = rng
        self.lock = asyncio.Lock()
        self.queued = 0
        self.cache: OrderedDict[str, Painted] = OrderedDict()
        assert not self.cache, "no picture is painted yet"

    async def paint(self, key: str, maker: Callable[[], Painted]) -> Painted | None:
        assert 0 <= self.queued <= MAX_QUEUE, "queue count is in range"
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        if self.queued >= MAX_QUEUE:
            return None
        self.queued += 1
        try:
            async with self.lock:
                made = await asyncio.to_thread(maker)
        finally:
            self.queued -= 1
        self.cache[key] = made
        while len(self.cache) > CACHE:
            _ = self.cache.popitem(last=False)
        assert len(self.cache) <= CACHE, "cache stays small"
        return made

    async def post(self, ctx: commands.Context[commands.Bot], frame: Frame) -> None:
        async with ctx.typing():
            made = await self.paint(frame.key, frame.maker)
        if made is None:
            await ui.show(ctx, ui.card(text.ART_BUSY, ui.ART))
            return
        data, note = made
        assert data, "the picture has bytes"
        view = ui.Card(
            [frame.body(note)],
            ui.ART,
            actions=frame.actions,
            picks=[frame.picks] if frame.picks else (),
            pick=STYLE_PICK,
            image=FILENAME,
        )
        file = discord.File(io.BytesIO(data), filename=FILENAME)
        await ui.show(ctx, view, reply=False, file=file)

    @commands.command(
        help="Paint a picture from words: ?art warm soup. The same words always "
        "give the same picture. With no words, capy picks a title. "
        "Put a style first to choose it: ?art quilt warm soup. The styles are "
        "quilt, ripples, stacks, weave, bloom, hills, flow, orbit and sprout."
    )
    async def art(
        self, ctx: commands.Context[commands.Bot], *, words: str = ""
    ) -> None:
        chosen, rest = split_style(text.clean_words(words))
        rest = rest or text.title(self.rng)
        style = chosen or style_for(rest)
        others = [name for name in STYLES if name != style]
        assert style in STYLES, "the style is known"
        frame = Frame(
            f"art:{style}:{rest}",
            lambda: paint_art(style, rest),
            lambda colours: text.art_text(rest, style, colours),
            [menus.ART, menus.ART_WORDS],
            menus.art_styles(others, rest),
        )
        await self.post(ctx, frame)

    @commands.command(
        aliases=["sigil"],
        help="Show your wax seal, or the seal of a friend: ?seal @friend. "
        "Each friend has one seal. It never changes.",
    )
    async def seal(
        self, ctx: commands.Context[commands.Bot], friend: discord.User | None = None
    ) -> None:
        who = friend or ctx.author
        key = str(who.id)
        name = who.display_name
        assert key.isdigit(), "a friend has a numeric id"
        frame = Frame(
            f"seal:{key}",
            lambda: paint_seal(key),
            lambda colours: text.seal_text(name, colours, key),
            [menus.SEAL],
        )
        await self.post(ctx, frame)

    @commands.command(
        help="Show the sky over the hot spring tonight. All friends see the same "
        "sky on the same day. The moon has its real phase."
    )
    async def sky(self, ctx: commands.Context[commands.Bot]) -> None:
        day = datetime.now().astimezone().date()
        facts = sky_facts(day)
        assert facts.day == day.isoformat(), "the facts are for today"
        frame = Frame(
            f"sky:{facts.day}",
            lambda: (paint_sky(day), ""),
            lambda _: text.sky_text(
                facts.day, facts.phase, facts.lit, facts.stars, shooting=facts.shooting
            ),
            [menus.ART],
        )
        await self.post(ctx, frame)

    @commands.command(
        help="Build a maze from words: ?maze warm soup. The same words always "
        "build the same maze. With no words, capy picks a title. "
        "A button shows the way to the orange."
    )
    async def maze(
        self, ctx: commands.Context[commands.Bot], *, words: str = ""
    ) -> None:
        cleaned = text.clean_words(words)
        head, _, rest = cleaned.partition(" ")
        solved = head == text.SOLVED
        title = (rest.strip() if solved else cleaned) or text.title(self.rng)
        actions = [menus.MAZE] if solved else [menus.maze_way(title), menus.MAZE]
        assert title, "the maze has a title"
        frame = Frame(
            f"maze:{solved}:{title}",
            lambda: paint_maze(title, solved=solved),
            lambda steps: text.maze_text(title, int(steps), solved=solved),
            actions,
        )
        await self.post(ctx, frame)

    @commands.command(
        aliases=["capyme", "portrait"],
        help="Meet your own capybara, or the capybara of a friend: "
        "?capysona @friend. Each friend has one capy. It never changes.",
    )
    async def capysona(
        self, ctx: commands.Context[commands.Bot], friend: discord.User | None = None
    ) -> None:
        who = friend or ctx.author
        key = str(who.id)
        capy = persona(key)
        traits = {
            "name": capy.name,
            "hat": HATS[capy.hat],
            "mood": MOODS[capy.mood],
            "extra": EXTRAS[capy.extra],
            "snack": capy.snack,
            "skill": capy.skill,
        }
        name = who.display_name
        assert key.isdigit(), "a friend has a numeric id"
        frame = Frame(
            f"capysona:{key}",
            lambda: paint_persona(key),
            lambda _: text.capysona_text(name, traits),
            [menus.CAPYSONA, menus.SEAL],
        )
        await self.post(ctx, frame)

    @commands.command(
        help="Raise the flag of a small nation made from words: ?flag warm soup. "
        "The same words always raise the same flag. With no words, capy picks."
    )
    async def flag(
        self, ctx: commands.Context[commands.Bot], *, words: str = ""
    ) -> None:
        title = text.clean_words(words) or text.title(self.rng)
        facts = flag_facts(title)
        assert facts.nation, "the nation has a name"
        frame = Frame(
            f"flag:{title}",
            lambda: paint_flag(title),
            lambda _: text.flag_text(
                title, facts.nation, (facts.motto, facts.animal, facts.dish)
            ),
            [menus.FLAG, menus.FLAG_WORDS],
        )
        await self.post(ctx, frame)

    @commands.command(
        help="Let capy pick flowers for a friend: ?flowers @friend. "
        "With no friend, the flowers are for you. Capy picks new ones each day."
    )
    async def flowers(
        self, ctx: commands.Context[commands.Bot], friend: discord.User | None = None
    ) -> None:
        who = friend or ctx.author
        key = f"{who.id}:{datetime.now().astimezone().date().isoformat()}"
        name, giver = who.display_name, ctx.author.display_name
        assert key, "the flowers have a day"
        frame = Frame(
            f"flowers:{key}",
            lambda: paint_flowers(key),
            lambda count: text.flowers_text(name, giver, int(count), key),
            [menus.FLOWERS],
        )
        await self.post(ctx, frame)

    @commands.command(
        help="Mix five colours from words: ?palette warm soup. The card lists "
        "the colour codes. The same words always mix the same colours."
    )
    async def palette(
        self, ctx: commands.Context[commands.Bot], *, words: str = ""
    ) -> None:
        title = text.clean_words(words) or text.title(self.rng)
        assert title, "the colours have a title"
        frame = Frame(
            f"palette:{title}",
            lambda: paint_swatches(title),
            lambda codes: text.palette_text(title, codes),
            [menus.PALETTE],
        )
        await self.post(ctx, frame)
