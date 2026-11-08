import time
from datetime import datetime

from discord.ext import commands

from friendbot import menus, messages
from friendbot.caprules import (
    FAINT_SECONDS,
    diary_slot,
    dream_due,
    max_hp,
    next_beg,
)
from friendbot.capy_context import CapyContext
from friendbot.capy_text import dream_frames, minutes_left
from friendbot.capy_types import (
    BEG_MINUTES,
    DREAM_FRAME_SECONDS,
    DREAM_MUSEUM,
    HUNGRY_HP,
    MAX_GAME_ANSWERS,
    MAX_GIFT,
    MUSEUM_SIZE,
)
from friendbot.storage import Dream


class CapyDreams:
    async def send_begs(self: CapyContext, now: int) -> None:
        assert HUNGRY_HP > 0, "hungry hp must be positive"
        assert BEG_MINUTES > 0, "beg interval must be positive"
        for guild, channel_id, beg in self.store.capy_begs():
            state = self.store.capy_state(guild, now)
            top = max_hp(state.level)
            due = None if state.wake else next_beg(state.hp, top, beg, now)
            if due is None:
                continue
            self.store.capy_set_beg(guild, due)
            text = messages.beg(self.rng.choice(messages.BEGS), state.hp, top)
            await self.post(channel_id, text, [menus.GIVE])

    async def send_diaries(self: CapyContext, now: int, local: datetime) -> None:
        assert MUSEUM_SIZE > 0, "museum size must be positive"
        today = local.date().isoformat()
        midnight = int(
            local.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        )
        assert midnight <= int(local.timestamp()), "midnight is not in the future"
        for guild, channel_id, _ in self.store.capy_begs():
            plan = self.store.capy_diary(guild)
            if plan is None or plan[0] != today:
                plan = (today, diary_slot(local, self.rng))
                self.store.capy_set_diary(guild, *plan)
            if plan[1] is None or now < plan[1]:
                continue
            news = self.store.capy_news(guild, midnight, now)
            if news:
                entry = await self.voice.diary(news, messages.DIARY_LINES)
                await self.post(channel_id, messages.diary_entry(today, entry))
            self.store.capy_set_diary(guild, today, None)

    async def send_dreams(self: CapyContext, now: int) -> None:
        assert DREAM_MUSEUM > 0, "dream picks must be positive"
        assert FAINT_SECONDS > 0, "faint time must be positive"
        for guild, _, _ in self.store.capy_begs():
            await self.dream_if_due(guild, now)

    async def dream_if_due(self: CapyContext, guild: int, now: int) -> None:
        assert FAINT_SECONDS > 0, "faint time must be positive"
        assert MUSEUM_SIZE > 0, "museum size must be positive"
        wake = self.store.capy_state(guild, now).wake
        if wake is None:
            return
        last = self.store.capy_dream(guild)
        if not dream_due(None if last is None else (last.wake, last.at), wake, now):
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
        assert MAX_GIFT > 0, "gift limit must be positive"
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

    def dream_reply_frames(self: CapyContext, guild: int) -> list[str] | None:
        reply = self.dream_reply(guild)
        frames = None if reply is None else reply[0]
        assert frames is None or len(frames) >= 1, "a dream has a frame"
        assert DREAM_FRAME_SECONDS > 0, "dream frame delay must be positive"
        return frames

    async def reply_ask_dream(
        self: CapyContext, ctx: commands.Context[commands.Bot]
    ) -> bool:
        assert DREAM_FRAME_SECONDS > 0, "dream frame delay must be positive"
        spoke = await self.reply_dream(ctx, speak=True)
        assert MAX_GAME_ANSWERS > 0, "a game needs answers"
        return spoke

    async def reply_dream(
        self: CapyContext,
        ctx: commands.Context[commands.Bot],
        *,
        speak: bool = False,
        draw: bool = False,
    ) -> bool:
        assert DREAM_FRAME_SECONDS > 0, "dream frame delay must be positive"
        assert MAX_GIFT > 0, "gift limit must be positive"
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
