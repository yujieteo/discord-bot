import random

from discord.ext import commands

from friendbot.storage import Store

MAX_ANSWER = 200
EMPTY_REPLY = "The 8-ball has no answers yet. The owner can use ?8ball add <answer>."


class EightBall(commands.Cog):
    def __init__(self, store: Store, rng: random.Random) -> None:
        self.store = store
        self.rng = rng

    @commands.group(name="8ball", invoke_without_command=True)
    async def eight_ball(
        self, ctx: commands.Context[commands.Bot], *, question: str = ""
    ) -> None:
        if not question.strip():
            await ctx.send("Use ?8ball <question>.")
            return
        await ctx.send(self.store.random_answer(self.rng) or EMPTY_REPLY)

    @eight_ball.command(name="add")
    @commands.is_owner()
    async def add(self, ctx: commands.Context[commands.Bot], *, answer: str) -> None:
        answer = answer.strip()
        if not answer or len(answer) > MAX_ANSWER:
            await ctx.send(f"An answer must have 1 to {MAX_ANSWER} characters.")
            return
        added = self.store.add_answer(answer)
        await ctx.send("Answer added." if added else "That answer already exists.")

    @eight_ball.command(name="remove")
    @commands.is_owner()
    async def remove(self, ctx: commands.Context[commands.Bot], *, answer: str) -> None:
        removed = self.store.remove_answer(answer.strip())
        await ctx.send("Answer removed." if removed else "No such answer.")

    @eight_ball.command(name="list")
    @commands.is_owner()
    async def list_answers(self, ctx: commands.Context[commands.Bot]) -> None:
        answers = self.store.list_answers()
        if not answers:
            await ctx.send("The answer list is empty.")
            return
        await ctx.send("\n".join(f"{i}. {a}" for i, a in enumerate(answers, 1)))
