import asyncio
import io
import logging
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
log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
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

    async def paint(self, key: str, maker: Callable[[], Painted]) -> Painted | None:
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
            self.cache.popitem(last=False)
        return made

    async def post(self, ctx: commands.Context[commands.Bot], frame: Frame) -> None:
        async with ctx.typing():
            made = await self.paint(frame.key, frame.maker)
        if made is None:
            try:
                await ui.show(ctx, ui.card(text.ART_BUSY, ui.ART))
            except discord.HTTPException:
                log.warning("Could not send art busy card", exc_info=True)
            return
        data, note = made
        view = ui.Card(
            [frame.body(note)],
            ui.ART,
            actions=frame.actions,
            picks=[frame.picks] if frame.picks else (),
            pick=STYLE_PICK,
            image=FILENAME,
        )
        file = discord.File(io.BytesIO(data), filename=FILENAME)
        try:
            await ui.show(ctx, view, reply=False, file=file)
        except discord.HTTPException:
            log.warning("Could not send art card", exc_info=True)

    @commands.command(
        brief="Paint a deterministic picture from words.",
        help=(
            "Paint a picture from words: `?art warm soup` "
            "(same words always paint the same picture).\n"
            "Optional style: `?art quilt warm soup` "
            "(quilt, ripples, stacks, weave, bloom, hills, flow, orbit, sprout)."
        ),
    )
    async def art(
        self, ctx: commands.Context[commands.Bot], *, words: str = ""
    ) -> None:
        chosen, rest = split_style(words)
        rest = rest or text.title(self.rng)
        style = chosen or style_for(rest)
        others = [name for name in STYLES if name != style]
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
        help="Show your wax seal, or a friend's: `?seal @friend`. "
        "Each friend has one seal. It never changes.",
    )
    async def seal(
        self,
        ctx: commands.Context[commands.Bot],
        friend: discord.Member | discord.User | None = None,
    ) -> None:
        who = friend or ctx.author
        key = str(who.id)
        name = who.display_name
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
        help="Build a maze from words: `?maze warm soup`. The same words always "
        "build the same maze. With no words, Capy picks a title. "
        "A button shows the path to the orange."
    )
    async def maze(
        self, ctx: commands.Context[commands.Bot], *, words: str = ""
    ) -> None:
        prefix, title = text.split_words(words, (text.SOLVED,))
        solved = prefix is not None
        title = title or text.title(self.rng)
        actions = [menus.MAZE] if solved else [menus.maze_way(title), menus.MAZE]
        frame = Frame(
            f"maze:{solved}:{title}",
            lambda: paint_maze(title, solved=solved),
            lambda steps: text.maze_text(title, int(steps), solved=solved),
            actions,
        )
        await self.post(ctx, frame)

    @commands.command(
        aliases=["capyme", "portrait"],
        help="Meet your own capybara, or a friend's: `?capysona @friend`. "
        "Each friend has one capy. It never changes.",
    )
    async def capysona(
        self,
        ctx: commands.Context[commands.Bot],
        friend: discord.Member | discord.User | None = None,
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
        frame = Frame(
            f"capysona:{key}",
            lambda: paint_persona(key),
            lambda _: text.capysona_text(name, traits),
            [menus.CAPYSONA, menus.SEAL],
        )
        await self.post(ctx, frame)

    @commands.command(
        help="Raise the flag of a small nation made from words: `?flag warm soup`. "
        "The same words always raise the same flag. With no words, Capy picks."
    )
    async def flag(
        self, ctx: commands.Context[commands.Bot], *, words: str = ""
    ) -> None:
        title = text.clean_words(words) or text.title(self.rng)
        facts = flag_facts(title)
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
        help="Let Capy pick flowers for a friend: `?flowers @friend`. "
        "With no friend, the flowers are for you. Capy picks new ones each day."
    )
    async def flowers(
        self,
        ctx: commands.Context[commands.Bot],
        friend: discord.Member | discord.User | None = None,
    ) -> None:
        who = friend or ctx.author
        key = f"{who.id}:{datetime.now().astimezone().date().isoformat()}"
        name, giver = who.display_name, ctx.author.display_name
        frame = Frame(
            f"flowers:{key}",
            lambda: paint_flowers(key),
            lambda count: text.flowers_text(name, giver, int(count), key),
            [menus.FLOWERS],
        )
        await self.post(ctx, frame)

    @commands.command(
        help="Mix five colours from words: `?palette warm soup`. The card lists "
        "the colour codes. The same words always mix the same colours."
    )
    async def palette(
        self, ctx: commands.Context[commands.Bot], *, words: str = ""
    ) -> None:
        title = text.clean_words(words) or text.title(self.rng)
        frame = Frame(
            f"palette:{title}",
            lambda: paint_swatches(title),
            lambda codes: text.palette_text(title, codes),
            [menus.PALETTE],
        )
        await self.post(ctx, frame)
