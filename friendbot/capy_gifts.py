import logging
import time
from collections.abc import Sequence

import discord
from discord.ext import commands

from friendbot import menus, ui
from friendbot.caprules import (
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
    GiftJudgement,
    GiftResult,
    gift_actions,
    guild_id,
)
from friendbot.continuity import PROJECTS, ProjectEvent
from friendbot.scenes import (
    Scene,
)
from friendbot.storage import CapyEvent

log = logging.getLogger("friendbot.capy")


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
        return [
            f"{PROJECTS[p.persona].title}: {p.status}, {p.progress}/3."
            for p in changed.values()
        ]

    async def give_gift(
        self: CapyContext,
        ctx: commands.Context[commands.Bot],
        gift: str,
        source: Scene | None = None,
        *,
        use_super: bool = False,
    ) -> None:
        gift = " ".join(gift.split())
        if not await valid_gift(ctx, gift):
            return
        guild = guild_id(ctx)
        if await self.reply_dream(ctx, draw=True):
            return
        wish = self.snapshot_for(guild).wish
        name = ctx.author.display_name
        request = GiftRequest(gift, wish, name, source, use_super=use_super)
        async with ctx.typing():
            result, frames = await prepare_gift(self, ctx, request)
        await self.post_gift(ctx, guild, result, frames)
        if result.fainted:
            await self.dream_if_due(guild, int(time.time()))
        if result.applied:
            drawer = (
                self.super_pictures
                if use_super and self.super_pictures is not None
                else self.pictures
            )
            if drawer is not None:
                await drawer(ctx, gift)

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

    async def give_remix(
        self: CapyContext,
        ctx: commands.Context[commands.Bot],
        scene_id: int,
        *,
        gift: str = "",
        use_super: bool = False,
    ) -> None:
        scene = self.store.capy_scene(guild_id(ctx), max(0, scene_id))
        if scene is None:
            try:
                await ui.show(
                    ctx,
                    ui.card(
                        "That scene is not in this museum. "
                        "Use `?museum` to see scene numbers.",
                        ui.CAPY,
                        actions=[menus.MUSEUM],
                    ),
                )
            except discord.HTTPException:
                log.warning("Could not send missing scene card", exc_info=True)
            return
        if not gift.strip():
            try:
                await ui.show(
                    ctx,
                    ui.card(
                        f"🎨 Include a gift to remix scene #{scene.id}: "
                        f"`?remix {scene.id} <gift>`.",
                        ui.CAPY,
                        actions=[menus.remix_scene(scene.id)],
                    ),
                )
            except discord.HTTPException:
                log.warning("Could not send remix usage card", exc_info=True)
            return
        await self.give_gift(ctx, gift, source=scene, use_super=use_super)
