import time
from collections.abc import Sequence

from discord.ext import commands

from friendbot import ui
from friendbot.caprules import (
    COMBO_MULTIPLIERS,
    MAX_SCORE,
    combo_hp,
    gift_xp,
    next_combo,
)
from friendbot.capy_awards import GiftAward, finish_gift
from friendbot.capy_context import CapyContext
from friendbot.capy_delivery import GiftRequest, prepare_gift, valid_gift
from friendbot.capy_text import asleep_text
from friendbot.capy_types import (
    DREAM_FRAME_SECONDS,
    GIFT_TOKENS,
    MAX_GIFT,
    GiftJudgement,
    GiftResult,
    gift_actions,
    guild_id,
)
from friendbot.continuity import PROJECT_EVENTS, PROJECTS, ProjectEvent
from friendbot.scenes import (
    Scene,
)
from friendbot.storage import CapyEvent


class CapyGifts:
    def apply_gift(
        self: CapyContext,
        guild: int,
        user: int,
        gift: str,
        judgement: GiftJudgement,
        *,
        new_wish: str | None = None,
    ) -> GiftResult:
        assert MAX_SCORE > 0, "max score must be positive"
        assert len(COMBO_MULTIPLIERS) > 0, "multipliers must exist"
        now = int(time.time())
        state = self.store.capy_state(guild, now)
        asleep = asleep_text(state, now)
        if asleep is not None:
            return GiftResult([asleep], applied=False)
        before = state.level
        previous = self.store.capy_recent_gift(guild)
        combo = next_combo(self.store.capy_combo(guild), user, now)
        self.store.capy_set_combo(guild, combo)
        change = combo_hp(self.gift_change(judgement, before), combo.step)
        faint = self.gift_fainted(change, guild, now)
        xp = gift_xp(judgement.score)
        event = CapyEvent(user, "gift", gift, change, judgement.score)
        hp = self.store.capy_event(guild, event, now, xp, faint=faint)
        award = GiftAward(event, judgement, state, combo, now, hp, faint)
        return finish_gift(self, guild, award, previous, new_wish)

    def advance_projects(
        self: CapyContext,
        guild: int,
        user: int,
        events: Sequence[ProjectEvent],
        now: int,
    ) -> list[str]:
        changed = {
            p.persona: p
            for event in events
            for p in self.store.advance_capy_projects(guild, user, event, now)
        }
        assert len(events) <= len(PROJECT_EVENTS), (
            "only gift, wish and museum can advance a project"
        )
        assert len(changed) <= len(PROJECTS), "one current project per capybara"
        return [
            f"{PROJECTS[p.persona].title}: {p.status}, {p.progress}/3."
            for p in changed.values()
        ]

    async def give_gift(
        self: CapyContext,
        ctx: commands.Context[commands.Bot],
        gift: str,
        source: Scene | None = None,
    ) -> None:
        gift = " ".join(gift.split())
        assert MAX_GIFT > 0, "gift limit must be positive"
        assert GIFT_TOKENS > 0, "gift token budget must be positive"
        if not await valid_gift(ctx, gift):
            return
        guild = guild_id(ctx)
        if await self.reply_dream(ctx, draw=True):
            return
        wish = self.snapshot_for(guild).wish
        name = ctx.author.display_name
        request = GiftRequest(gift, wish, name, source)
        async with ctx.typing():
            result, frames = await prepare_gift(self, ctx, request)
        self.store.capy_set_channel(guild, ctx.channel.id)
        await self.post_gift(ctx, guild, result, frames)
        if result.applied and self.pictures is not None:
            await self.pictures(ctx, gift)
        if result.fainted:
            await self.dream_if_due(guild, int(time.time()))

    async def post_gift(
        self: CapyContext,
        ctx: commands.Context[commands.Bot],
        guild: int,
        result: GiftResult,
        frames: list[str],
    ) -> None:
        actions = gift_actions(result)
        posted: list[ui.Card] = []
        message = await self.reply_frames(
            ctx, frames, DREAM_FRAME_SECONDS, actions, posted
        )
        view = posted[0] if posted else None
        await self.update_scene_reply(guild, result, frames, view, message)
        assert frames, "gift reply has frames"
        assert actions, "gift reply has actions"

    async def give_remix(
        self: CapyContext,
        ctx: commands.Context[commands.Bot],
        scene_id: int,
        *,
        gift: str = "",
    ) -> None:
        assert MAX_GIFT > 0, "gift limit must be positive"
        scene = self.store.capy_scene(guild_id(ctx), max(0, scene_id))
        if scene is None:
            await ui.show(ctx, ui.card("That scene is not in this museum.", ui.CAPY))
            return
        await self.give_gift(ctx, gift, source=scene)
