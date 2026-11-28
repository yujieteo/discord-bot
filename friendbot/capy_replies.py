import logging
import time
from collections.abc import Sequence

import discord
from discord.ext import commands

from friendbot import ui
from friendbot.capy_context import CapyContext
from friendbot.capy_text import snapshot, summary
from friendbot.capy_types import (
    Snapshot,
)
from friendbot.frames import play_frames
from friendbot.limits import can_post

log = logging.getLogger("friendbot.capy")


class CapyReplies:
    async def reply_frames(
        self: CapyContext,
        ctx: commands.Context[commands.Bot],
        frames: list[str],
        delay: float,
        actions: Sequence[ui.Action] = (),
        capture: list[ui.Card] | None = None,
    ) -> discord.Message | None:
        views = ui.frames(frames, ui.CAPY, actions)
        reply = FrameReply(ctx, views)
        try:
            await play_frames(frames, reply.post, reply.edit, self.sleep, delay)
        except commands.CheckFailure:
            return None
        except discord.HTTPException:
            log.exception("Capy reply update failed")
            return None
        if capture is not None:
            capture.append(views[-1])
        return reply.holder[0]

    def snapshot_for(self: CapyContext, guild: int) -> Snapshot:
        return snapshot(self.store, guild, int(time.time()))

    def summary_for(self: CapyContext, guild: int) -> str:
        return summary(self.snapshot_for(guild))

    def status_for(self: CapyContext, guild: int, user: int) -> str:
        del user
        snap = self.snapshot_for(guild)
        return (
            "Shared server pet game state (not a separate pet per character): "
            f"level {snap.level}, {snap.hp}/{snap.max_hp} HP, mood {snap.mood}. "
            f"The shared game wish is {snap.wish}. "
            "These are fictional game details, not a request for food or attention."
        )


class FrameReply:
    def __init__(
        self, ctx: commands.Context[commands.Bot], views: list[ui.Card]
    ) -> None:
        self.ctx = ctx
        self.views = views
        self.holder: list[discord.Message] = []
        self.later = iter(views[1:])

    async def post(self, _text: str) -> None:
        ctx = self.ctx
        if not can_post(getattr(ctx, "channel", ctx)):
            message = "Capy replies are not allowed in this channel"
            raise commands.CheckFailure(message)
        message = await ctx.reply(view=self.views[0], allowed_mentions=ui.NONE)
        self.holder.append(message)
        self.views[0].message = message

    async def edit(self, _text: str) -> None:
        view = next(self.later)
        view.message = self.holder[0]
        await self.holder[0].edit(view=view, allowed_mentions=ui.NONE)
