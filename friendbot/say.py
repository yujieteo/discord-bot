from discord.ext import commands

from friendbot import ui


async def say(
    ctx: commands.Context[commands.Bot],
    body: str,
    actions: tuple[ui.Action, ...] = (),
) -> None:
    assert body, "message has text"
    await ui.show(ctx, ui.card(body, ui.FRIENDS, actions=actions), reply=False)
