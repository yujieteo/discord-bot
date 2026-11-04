import random

from discord.ext import commands

from friendbot import messages
from friendbot.storage import Store

MAX_ANSWER = 200


class EightBall(commands.Cog):
    def __init__(self, store: Store, rng: random.Random) -> None:
        self.store = store
        self.rng = rng

    @commands.group(
        name="8ball",
        invoke_without_command=True,
        help="Get a random answer to a question.",
    )
    async def eight_ball(
        self, ctx: commands.Context[commands.Bot], *, question: str = ""
    ) -> None:
        if not question.strip():
            await ctx.send(messages.EIGHTBALL_USAGE)
            return
        answer = self.store.random_answer(self.rng)
        await ctx.send(
            messages.eight_ball_text(answer) if answer else messages.EIGHTBALL_EMPTY
        )

    @eight_ball.command(name="add", help="Add an 8ball answer (owner only).")
    @commands.is_owner()
    async def add(self, ctx: commands.Context[commands.Bot], *, answer: str) -> None:
        answer = answer.strip()
        if not answer or len(answer) > MAX_ANSWER:
            await ctx.send(messages.answer_length(MAX_ANSWER))
            return
        added = self.store.add_answer(answer)
        await ctx.send(messages.ANSWER_ADDED if added else messages.ANSWER_EXISTS)

    @eight_ball.command(name="remove", help="Remove an 8ball answer (owner only).")
    @commands.is_owner()
    async def remove(self, ctx: commands.Context[commands.Bot], *, answer: str) -> None:
        removed = self.store.remove_answer(answer.strip())
        await ctx.send(messages.ANSWER_REMOVED if removed else messages.ANSWER_MISSING)

    @eight_ball.command(name="list", help="List the 8ball answers (owner only).")
    @commands.is_owner()
    async def list_answers(self, ctx: commands.Context[commands.Bot]) -> None:
        answers = self.store.list_answers()
        if not answers:
            await ctx.send(messages.ANSWER_LIST_EMPTY)
            return
        await ctx.send("\n".join(f"{i}. {a}" for i, a in enumerate(answers, 1)))
