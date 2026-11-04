import random

from discord.ext import commands

from friendbot import messages


def parse_choices(text: str) -> list[str]:
    options = [part.strip() for part in text.split(",")]
    options = [option for option in options if option]
    if not options:
        msg = messages.CHOOSE_USAGE
        raise ValueError(msg)
    return options


class Choose(commands.Cog):
    def __init__(self, rng: random.Random) -> None:
        self.rng = rng

    @commands.command(help="Pick one option from a comma-separated list.")
    async def choose(
        self, ctx: commands.Context[commands.Bot], *, options: str = ""
    ) -> None:
        try:
            choices = parse_choices(options)
        except ValueError as error:
            await ctx.send(str(error))
            return
        await ctx.send(self.rng.choice(choices))
