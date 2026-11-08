import logging
import time
from collections.abc import Sequence

import discord
from discord.ext import commands

from friendbot import menus, ui
from friendbot.capy_context import CapyContext
from friendbot.capy_text import snapshot, summary
from friendbot.capy_types import (
    GIFT_TOKENS,
    HUNGRY_HP,
    MAX_GIFT,
    RECENT_EVENTS,
    Snapshot,
)
from friendbot.frames import play_frames
from friendbot.limits import can_post

log = logging.getLogger("friendbot.capy")


class CapyReplies:
    async def post(
        self: CapyContext,
        channel_id: int | None,
        text: str,
        actions: Sequence[ui.Action] = (),
    ) -> None:
        assert MAX_GIFT > 0, "gift limit must be positive"
        assert len(actions) <= len(menus.texts()), "actions come from the menus"
        channel = None if channel_id is None else self.bot.get_channel(channel_id)
        if not isinstance(channel, discord.abc.Messageable):
            log.warning("No capy channel %s", channel_id)
            return
        view = ui.card(text, ui.CAPY, actions=actions)
        try:
            view.message = await channel.send(view=view)
        except discord.HTTPException:
            log.exception("Capy post failed in channel %s", channel_id)

    async def reply_frames(
        self: CapyContext,
        ctx: commands.Context[commands.Bot],
        frames: list[str],
        delay: float,
        actions: Sequence[ui.Action] = (),
        capture: list[ui.Card] | None = None,
    ) -> discord.Message | None:
        assert delay >= 0, "delay must not be negative"
        views = ui.frames(frames, ui.CAPY, actions)
        assert len(views) == len(frames), "one view per frame"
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
        assert len(reply.holder) == 1, "one message holds the frames"
        assert delay >= 0, "delay must not be negative"
        return reply.holder[0]

    def snapshot_for(self: CapyContext, guild: int) -> Snapshot:
        assert RECENT_EVENTS > 0, "recent window must be positive"
        assert MAX_GIFT > 0, "gift limit must be positive"
        return snapshot(self.store, guild, int(time.time()))

    def summary_for(self: CapyContext, guild: int) -> str:
        assert MAX_GIFT > 0, "gift limit must be positive"
        assert GIFT_TOKENS > 0, "gift token budget must be positive"
        return summary(self.snapshot_for(guild))

    def status_for(self: CapyContext, guild: int, user: int) -> str:
        assert MAX_GIFT > 0, "gift limit must be positive"
        assert HUNGRY_HP > 0, "hungry hp must be positive"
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
        super().__init__()
        self.ctx = ctx
        self.views = views
        self.holder: list[discord.Message] = []
        self.later = iter(views[1:])

    async def post(self, _text: str) -> None:
        assert not self.holder, "the first frame is posted once"
        assert len(self.views) >= 1, "there is a first view"
        ctx = self.ctx
        if not can_post(getattr(ctx, "channel", ctx)):
            message = "Capy replies are not allowed in this channel"
            raise commands.CheckFailure(message)
        message = await ctx.reply(view=self.views[0], allowed_mentions=ui.NONE)
        self.holder.append(message)
        self.views[0].message = message

    async def edit(self, _text: str) -> None:
        assert len(self.holder) == 1, "the first frame is posted before edits"
        assert len(self.views) > 1, "edits need later views"
        view = next(self.later)
        view.message = self.holder[0]
        _ = await self.holder[0].edit(view=view, allowed_mentions=ui.NONE)
