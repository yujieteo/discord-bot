import logging
from dataclasses import replace

import discord

from friendbot import ui
from friendbot.capy_context import CapyContext
from friendbot.capy_types import GiftResult
from friendbot.scenes import (
    SCENE_TEXT_MAX,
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
        assert current is not None, "a gift was just recorded"
        if not can_pair(previous, current) or previous is None:
            return None
        scene_id = self.store.capy_add_scene(guild, previous, current)
        scene = Scene(scene_id, previous, current)
        _ = self.store.advance_capy_projects(guild, previous.user, "museum", current.at)
        assert scene.id > 0, "stored scene has an id"
        return scene

    def record_remix(
        self: CapyContext, guild: int, source: Scene | None, result: GiftResult
    ) -> GiftResult:
        if source is None or not result.applied:
            return result
        gift = self.store.capy_recent_gift(guild)
        assert gift is not None, "a remix has a recorded gift"
        self.store.capy_add_remix(guild, source.id, gift)
        updates = self.advance_projects(guild, gift.user, ["museum"], gift.at)
        frames = (
            [result.frames[0] + "\n" + "\n".join(updates)] if updates else result.frames
        )
        assert gift.id > 0, "remix gift has an id"
        return replace(result, frames=frames, remix=(source, gift))

    def museum_scene(self: CapyContext, guild: int, scene: Scene) -> str:
        gift = self.store.capy_latest_remix(guild, scene.id)
        text = scene_text(scene)
        if gift is not None:
            text += "\n" + remix_text(gift)
        assert text.startswith(f"#{scene.id}:"), "scene keeps its id"
        assert bool(text), "scene has display text"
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
            _ = await message.edit(view=view, allowed_mentions=ui.NONE)
        except discord.HTTPException:
            log.exception("Could not update the scene reply")
        assert len(frames) == 1, "gift has one frame"
        assert bool(view.actions), "gift reply has an action"

    async def enrich_scene(
        self: CapyContext,
        guild: int,
        scene: Scene | None,
        frames: list[str],
        *,
        remix: tuple[Scene, SceneGift] | None = None,
    ) -> None:
        if scene is None and remix is None:
            return
        if scene is None:
            assert remix is not None, "a standalone remix has a source"
            source, gift = remix
            story = await self.voice.shared_scene(
                source.second.text, gift.text, context=scene_context(source)
            )
            self.store.capy_remix_story(guild, gift.id, story)
            frames[-1] += "\n🎨 " + safe_scene_text(story)
            return
        if remix is None:
            story = await self.voice.shared_scene(scene.first.text, scene.second.text)
        else:
            source, gift = remix
            story = await self.voice.shared_scene(
                scene.first.text, scene.second.text, context=scene_context(source)
            )
            self.store.capy_remix_story(guild, gift.id, story)
        self.store.capy_scene_story(guild, scene.id, story)
        enriched = replace(scene, story=story)
        frames[-1] = frames[-1].replace(scene_text(scene), scene_text(enriched))
        assert len(story) <= SCENE_TEXT_MAX, "scene story stays short"
        assert scene_text(enriched) in frames[-1], "reply contains the scene"
