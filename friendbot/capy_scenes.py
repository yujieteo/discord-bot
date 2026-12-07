import logging
from dataclasses import replace

import discord

from friendbot import ui
from friendbot.capy_context import CapyContext
from friendbot.capy_judgement import clean_line
from friendbot.capy_types import GiftResult
from friendbot.scenes import (
    SCENE_FALLBACK,
    Scene,
    SceneGift,
    can_pair,
    remix_text,
    scene_context,
    scene_text,
)
from friendbot.scenes import (
    gift_text as safe_scene_text,
)

log = logging.getLogger("friendbot.capy")


class CapyScenes:
    def record_scene(
        self: CapyContext, guild: int, previous: SceneGift | None
    ) -> Scene | None:
        current = self.store.capy_recent_gift(guild)
        if previous is None or current is None or not can_pair(previous, current):
            return None
        scene_id = self.store.capy_add_scene(guild, previous, current)
        scene = Scene(scene_id, previous, current)
        self.store.advance_capy_projects(guild, previous.user, "museum", current.at)
        return scene

    def record_remix(
        self: CapyContext, guild: int, source: Scene | None, result: GiftResult
    ) -> GiftResult:
        if source is None or not result.applied:
            return result
        gift = self.store.capy_recent_gift(guild)
        if gift is None:
            return result
        self.store.capy_add_remix(guild, source.id, gift)
        updates = self.advance_projects(guild, gift.user, ["museum"], gift.at)
        frames = (
            [result.frames[0] + "\n" + "\n".join(updates)] if updates else result.frames
        )
        return replace(result, frames=frames, remix=(source, gift))

    def museum_scene(self: CapyContext, guild: int, scene: Scene) -> str:
        gift = self.store.capy_latest_remix(guild, scene.id)
        text = scene_text(scene)
        if gift is not None:
            text += "\n" + remix_text(gift)
        return text

    async def update_scene_reply(
        self: CapyContext,
        guild: int,
        result: GiftResult,
        frames: list[str],
        view: ui.Card | None,
        message: discord.Message | None,
    ) -> None:
        if result.fainted or (result.scene is None and result.remix is None):
            return
        await self.enrich_scene(guild, result.scene, frames, remix=result.remix)
        if message is None or view is None or view.closed:
            return
        view.pages = ui.split_text(frames[-1])
        view.page = 0
        view.build()
        try:
            await message.edit(view=view, allowed_mentions=ui.NONE)
        except discord.HTTPException:
            log.exception("Could not update the scene reply")

    async def enrich_scene(
        self: CapyContext,
        guild: int,
        scene: Scene | None,
        frames: list[str],
        *,
        remix: tuple[Scene, SceneGift] | None = None,
    ) -> None:
        if scene is None:
            if remix is None:
                return
            source, gift = remix
            raw_story = await self.voice.shared_scene(
                source.second.text, gift.text, context=scene_context(source)
            )
            story = clean_line(raw_story, max_sentences=1) or SCENE_FALLBACK
            self.store.capy_remix_story(guild, gift.id, story)
            frames[-1] += "\n🎨 " + safe_scene_text(story)
            return
        if remix is None:
            raw_story = await self.voice.shared_scene(
                scene.first.text, scene.second.text
            )
        else:
            source, gift = remix
            raw_story = await self.voice.shared_scene(
                scene.first.text, scene.second.text, context=scene_context(source)
            )
        story = clean_line(raw_story, max_sentences=1) or SCENE_FALLBACK
        if remix is not None:
            _, gift = remix
            self.store.capy_remix_story(guild, gift.id, story)
        self.store.capy_scene_story(guild, scene.id, story)
        enriched = replace(scene, story=story)
        frames[-1] = frames[-1].replace(scene_text(scene), scene_text(enriched))
