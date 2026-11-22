import time
from datetime import datetime

from discord.ext import commands

from friendbot import messages
from friendbot.caprules import (
    FAINT_SECONDS,
    MUSEUM_SIZE,
)
from friendbot.capy_context import CapyContext
from friendbot.capy_text import dream_frames, minutes_left
from friendbot.capy_types import (
    DREAM_FRAME_SECONDS,
    DREAM_MUSEUM,
)
from friendbot.storage import Dream


class CapyDreams:
    async def dream_if_due(self: CapyContext, guild: int, now: int) -> None:
        wake = self.store.capy_state(guild, now).wake
        if wake is None:
            return
        last = self.store.capy_dream(guild)
        if last is not None and last.wake == wake:
            return
        text = await self.voice.dream(
            self.dream_facts(guild, wake, now), messages.DREAM_LINES
        )
        self.store.capy_set_dream(guild, Dream(wake, now, text))

    def dream_facts(self: CapyContext, guild: int, wake: int, now: int) -> list[str]:
        local = datetime.fromtimestamp(now).astimezone()
        midnight = int(
            local.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        )
        assert midnight <= int(local.timestamp()), "midnight is not in the future"
        facts = self.store.capy_news(guild, midnight, now)
        killer = self.store.capy_killer(guild, wake - FAINT_SECONDS)
        name = None if killer is None else self.member_name(guild, killer)
        if name is not None:
            facts.append(f"{name} gave you the gift that made you faint.")
        museum = [gift.text for gift in self.store.capy_museum(guild, MUSEUM_SIZE)]
        picks = self.rng.sample(museum, min(DREAM_MUSEUM, len(museum)))
        facts += [f'"{text}" is a gift in your museum.' for text in picks]
        assert len(picks) <= DREAM_MUSEUM, "dream picks are capped"
        return facts

    def member_name(self: CapyContext, guild_id: int, user: int) -> str | None:
        guild = self.bot.get_guild(guild_id)
        member = None if guild is None else guild.get_member(user)
        name = None if member is None else member.display_name
        assert member is not None or name is None, "no member means no name"
        return name

    def dream_reply(self: CapyContext, guild: int) -> tuple[list[str], str] | None:
        now = int(time.time())
        wake = self.store.capy_state(guild, now).wake
        if wake is None:
            return None
        last = self.store.capy_dream(guild)
        if last is not None and last.wake == wake:
            text = last.text
        else:
            text = self.rng.choice(messages.DREAM_LINES)
        frames = dream_frames(minutes_left(wake, now), text)
        assert len(frames) >= 1, "a dream has a frame"
        assert minutes_left(wake, now) >= 1, "a dream shows a minute"
        return frames, text

    async def reply_ask_dream(
        self: CapyContext, ctx: commands.Context[commands.Bot]
    ) -> bool:
        return await self.reply_dream(ctx, speak=True)

    async def reply_dream(
        self: CapyContext,
        ctx: commands.Context[commands.Bot],
        *,
        speak: bool = False,
        draw: bool = False,
    ) -> bool:
        reply = None if ctx.guild is None else self.dream_reply(ctx.guild.id)
        if reply is None:
            return False
        frames, text = reply
        message = await self.reply_frames(ctx, frames, DREAM_FRAME_SECONDS)
        if speak and message is not None:
            await self.ask.speak(ctx, frames[-1], message)
        if draw and self.pictures is not None:
            await self.pictures(ctx, text)
        return True
