import asyncio
import logging
import random
import unicodedata

import discord
from discord.ext import commands

from friendbot import execute_text as text
from friendbot import ui
from friendbot.ask import parent_of
from friendbot.frames import Sleep, play_frames

log = logging.getLogger(__name__)

FRAME_SECONDS = 1.5
EMOJI_KEEP = frozenset({"\u200d", "\ufe0f"})


def short_name(raw: str) -> str:
    normalized = unicodedata.normalize("NFC", raw)
    kept = "".join(c for c in normalized if c.isprintable() or c in EMOJI_KEEP)
    collapsed = " ".join(kept.split())
    if not any(
        c.isprintable() and not c.isspace() and c not in EMOJI_KEEP for c in collapsed
    ):
        return ""
    if len(collapsed) <= text.MAX_NAME:
        return collapsed
    cut = collapsed[: text.MAX_NAME]
    while cut and (
        unicodedata.category(cut[-1]) in {"Mn", "Mc"} or cut[-1] == "\u200d"
    ):
        cut = cut[:-1]
    return cut.strip()


class Execute(commands.Cog):
    def __init__(self, rng: random.Random, sleep: Sleep = asyncio.sleep) -> None:
        super().__init__()
        self.rng = rng
        self.sleep = sleep

    def frames_for(self, name: str) -> list[str]:
        return text.frame_texts(
            name,
            self.rng.choice(text.VERDICTS),
            self.rng.choice(text.METHODS),
            self.rng.choice(text.AFTERMATH),
        )

    @commands.command(
        brief="Remove an annoying capybara in a silly, harmless way.",
        help=(
            "Remove an annoying capybara in a silly, harmless way.\n"
            "Use `?execute @friend`, `?execute <name>`, or reply with `?execute`."
        ),
    )
    async def execute(
        self,
        ctx: commands.Context[commands.Bot],
        capybara: discord.Member | None = None,
        *,
        name: str = "",
    ) -> None:
        shown = short_name(capybara.display_name) if capybara else short_name(name)
        if not shown:
            target = await parent_of(ctx.message)
            shown = (
                short_name(target.author.display_name) if target else ""
            ) or text.DEFAULT_NAME
        frames = self.frames_for(discord.utils.escape_markdown(shown))
        await self.reveal(ctx, frames)

    async def reveal(
        self, ctx: commands.Context[commands.Bot], frames: list[str]
    ) -> None:
        holder: list[ui.Card] = []

        async def post(body: str) -> None:
            view = ui.card(body, ui.CAPY)
            await ui.show(ctx, view, reply=False)
            holder.append(view)

        async def edit(body: str) -> None:
            message = holder[0].message
            if message is None:
                return
            view = ui.card(body, ui.CAPY)
            view.message = message
            await message.edit(view=view, allowed_mentions=ui.NONE)

        try:
            await play_frames(frames, post, edit, self.sleep, FRAME_SECONDS)
        except discord.NotFound:
            log.warning("Execute message expired or deleted during reveal")
        except discord.HTTPException:
            log.warning("Execute update failed")
