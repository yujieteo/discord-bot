import random
import re

from discord.ext import commands

from friendbot import messages

MAX_DICE = 100
MIN_SIDES = 2
MAX_SIDES = 1000
DICE_PATTERN = re.compile(r"(\d+)d(\d+)", re.IGNORECASE)


def parse_dice(text: str) -> tuple[int, int]:
    match = DICE_PATTERN.fullmatch(text.strip())
    if match is None:
        msg = messages.ROLL_USAGE
        raise ValueError(msg)
    count, sides = int(match.group(1)), int(match.group(2))
    if not 1 <= count <= MAX_DICE:
        msg = messages.dice_count(MAX_DICE)
        raise ValueError(msg)
    if not MIN_SIDES <= sides <= MAX_SIDES:
        msg = messages.dice_sides(MIN_SIDES, MAX_SIDES)
        raise ValueError(msg)
    return count, sides


def roll_dice(count: int, sides: int, rng: random.Random) -> list[int]:
    return [rng.randint(1, sides) for _ in range(count)]


def format_roll(results: list[int]) -> str:
    return messages.roll_text(results)


class Dice(commands.Cog):
    def __init__(self, rng: random.Random) -> None:
        self.rng = rng

    @commands.command(help="Roll dice, for example 2d6.")
    async def roll(self, ctx: commands.Context[commands.Bot], spec: str = "") -> None:
        try:
            count, sides = parse_dice(spec)
        except ValueError as error:
            await ctx.send(str(error))
            return
        await ctx.send(format_roll(roll_dice(count, sides, self.rng)))
