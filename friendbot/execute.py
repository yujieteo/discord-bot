import asyncio
import logging
import random

import discord
from discord.ext import commands

from friendbot import execute_text as text
from friendbot import ui
from friendbot.ask import parent_of
from friendbot.frames import Sleep, play_frames

log = logging.getLogger(__name__)

FRAME_SECONDS = 1.5


def short_name(raw: str) -> str:
    result = " ".join(raw.split())[: text.MAX_NAME]
    assert len(result) <= text.MAX_NAME, "name within limit"
    return result


class Execute(commands.Cog):
    def __init__(self, rng: random.Random, sleep: Sleep = asyncio.sleep) -> None:
        super().__init__()
        self.rng = rng
        self.sleep = sleep
        assert self.rng is rng, "rng stored"

    def frames_for(self, name: str) -> list[str]:
        frames = text.frame_texts(
            name,
            self.rng.choice(text.VERDICTS),
            self.rng.choice(text.METHODS),
            self.rng.choice(text.AFTERMATH),
        )
        assert frames, "frames built"
        return frames

    @commands.command(
        help=(
            "Remove an annoying capybara in a silly, harmless way:"
            " ?execute @friend, ?execute <name>, or reply to its message with"
            " ?execute. With no name, capy removes the annoying capybara."
        )
    )
    async def execute(
        self,
        ctx: commands.Context[commands.Bot],
        capybara: discord.Member | None = None,
        *,
        name: str = "",
    ) -> None:
        shown = capybara.display_name if capybara else short_name(name)
        if not shown:
            target = await parent_of(ctx.message)
            shown = target.author.display_name if target else text.DEFAULT_NAME
        frames = self.frames_for(discord.utils.escape_markdown(shown))
        await self.reveal(ctx, frames)

    async def reveal(
        self, ctx: commands.Context[commands.Bot], frames: list[str]
    ) -> None:
        holder: list[ui.Card] = []

        async def post(body: str) -> None:
            assert not holder, "posted once"
            view = ui.card(body, ui.CAPY)
            await ui.show(ctx, view, reply=False)
            holder.append(view)

        async def edit(body: str) -> None:
            assert len(holder) == 1, "post came first"
            message = holder[0].message
            if message is None:
                return
            view = ui.card(body, ui.CAPY)
            view.message = message
            _ = await message.edit(view=view, allowed_mentions=ui.NONE)

        try:
            await play_frames(frames, post, edit, self.sleep, FRAME_SECONDS)
        except discord.HTTPException:
            log.exception("Execute update failed")
