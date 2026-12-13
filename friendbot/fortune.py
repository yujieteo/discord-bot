import random
from datetime import datetime

import discord
from discord.ext import commands

from friendbot import fortune_text as text
from friendbot import menus, messages, ui
from friendbot import tarot as cards
from friendbot.ask import Ask, parent_of
from friendbot.voice import FACTS_ARE_DATA, Voice, first_sentences

READING_SENTENCES = 2
READING_PROMPT = (
    "A friend named {name} asks the tarot cards{question}. "
    "The cards are: {cards} "
    f"{FACTS_ARE_DATA} "
    "Read the three cards together as one playful answer for this friend. "
    "Use the meanings of the cards. Promise nothing about health, money, "
    "love or the law. Reply with at most 2 short sentences."
)


def today() -> str:
    return datetime.now().astimezone().date().isoformat()


def clean_reading(raw: str) -> str:
    reading = first_sentences(raw, READING_SENTENCES)
    return "" if "@" in reading or "<" in reading else reading


def reading_task(name: str, question: str, draws: list[cards.Draw]) -> str:
    asked = f' this question: "{question}"' if question else " for a reading"
    return READING_PROMPT.format(
        name=cards.clean_question(name), question=asked, cards=cards.facts(draws)
    )


def sign_menu(header: str = text.HOROSCOPE_USAGE) -> ui.Card:
    picks = [
        ui.Action(f"{mark} {name.title()}", f"horoscope {name}")
        for name, mark in text.SIGNS
    ]
    return ui.Card([header], ui.CAPY, picks=[picks], pick="Pick your sign")


class Fortune(commands.Cog):
    def __init__(self, rng: random.Random, ask: Ask) -> None:
        super().__init__()
        self.rng = rng
        self.voice = Voice(ask, rng)

    @commands.command(help="Read your capy fortune for today. It changes each day.")
    async def fortune(self, ctx: commands.Context[commands.Bot]) -> None:
        body = text.fortune_text(ctx.author.display_name, ctx.author.id, today())
        await ui.show(ctx, ui.card(body, ui.CAPY, actions=[menus.FORTUNE]), reply=False)

    @commands.command(
        help="Draw three tarot cards for past, present, and future: "
        "`?tarot <question>`. The question is optional. Capy reads the cards."
    )
    async def tarot(
        self, ctx: commands.Context[commands.Bot], *, question: str = ""
    ) -> None:
        question = cards.clean_question(question)
        draws = cards.spread(self.rng)
        name = ctx.author.display_name
        async with ctx.typing():
            task = reading_task(name, question, draws)
            reading = await self.voice.line(task, cards.READINGS, clean=clean_reading)
        body = cards.tarot_text(name, question, draws, reading)
        await ui.show(ctx, ui.card(body, ui.CAPY, actions=[menus.TAROT]), reply=False)

    @commands.command(
        aliases=["8ball"],
        help="Ask Capy's orange a yes-or-no question: `?oracle <question>`.",
    )
    async def oracle(
        self, ctx: commands.Context[commands.Bot], *, question: str = ""
    ) -> None:
        question = cards.clean_question(question)
        if not question:
            usage = ui.card(text.ORACLE_USAGE, ui.CAPY, actions=[menus.ORACLE])
            await ui.show(ctx, usage)
            return
        answer = self.rng.choice(text.ORACLE)
        body = text.oracle_text(ctx.author.display_name, question, answer)
        await ui.show(ctx, ui.card(body, ui.CAPY, actions=[menus.ORACLE]), reply=False)

    @commands.command(
        help="Read today's stars for a zodiac sign: `?horoscope leo`. "
        "With no sign, Capy shows a picker."
    )
    async def horoscope(
        self, ctx: commands.Context[commands.Bot], *, sign: str = ""
    ) -> None:
        found = text.find_sign(sign)
        if found is None:
            header = (
                text.horoscope_unknown(sign) if sign.strip() else text.HOROSCOPE_USAGE
            )
            await ui.show(ctx, sign_menu(header), reply=False)
            return
        body = text.horoscope_text(found, today())
        view = ui.card(body, ui.CAPY, actions=[menus.HOROSCOPE])
        await ui.show(ctx, view, reply=False)

    @commands.command(
        help="Read the weather at the hot spring today. It changes each day."
    )
    async def weather(self, ctx: commands.Context[commands.Bot]) -> None:
        body = text.weather_text(today())
        await ui.show(ctx, ui.card(body, ui.CAPY), reply=False)

    @commands.command(
        help="Measure today's bond between you and a friend: `?bond @friend`."
    )
    @commands.guild_only()
    async def bond(
        self,
        ctx: commands.Context[commands.Bot],
        friend: discord.Member | None = None,
    ) -> None:
        if ctx.guild is None:
            await ui.show(ctx, ui.card(messages.GUILD_ONLY, ui.CAPY))
            return
        if friend is None:
            parent = await parent_of(ctx.message)
            if parent is not None:
                author = parent.author
                friend = (
                    author
                    if isinstance(author, discord.Member)
                    else ctx.guild.get_member(author.id)
                )
        if friend is None:
            await ui.show(ctx, ui.card(text.BOND_USAGE, ui.CAPY))
            return
        if friend.bot or friend.id == ctx.author.id:
            await ui.show(ctx, ui.card(messages.PICK_OTHER, ui.CAPY))
            return
        names = (ctx.author.display_name, friend.display_name)
        body = text.bond_text(names, (ctx.author.id, friend.id), today())
        await ui.show(ctx, ui.card(body, ui.CAPY), reply=False)
