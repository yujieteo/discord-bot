import random
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime
from typing import Protocol

import discord
from discord.ext import commands

from friendbot import ui
from friendbot.ask import (
    Ask,
)
from friendbot.capgames import Step
from friendbot.capy_types import GiftJudgement, GiftResult, Snapshot
from friendbot.continuity import ProjectEvent
from friendbot.frames import Sleep
from friendbot.scenes import (
    Scene,
    SceneGift,
)
from friendbot.storage import Store
from friendbot.voice import Voice


class CapyContext(Protocol):
    bot: commands.Bot
    store: Store
    rng: random.Random
    ask: Ask
    sleep: Sleep
    voice: Voice
    players: set[tuple[int, int]]
    chats: dict[int, int]
    pictures: Callable[[commands.Context[commands.Bot], str], Awaitable[None]] | None

    def advance_projects(
        self, guild: int, user: int, events: Sequence[ProjectEvent], now: int
    ) -> list[str]: ...

    def apply_gift(
        self,
        guild: int,
        user: int,
        gift: str,
        judgement: GiftJudgement,
        *,
        new_wish: str | None = None,
    ) -> GiftResult: ...

    def dream_facts(self, guild: int, wake: int, now: int) -> list[str]: ...

    async def dream_if_due(self, guild: int, now: int) -> None: ...

    def dream_reply(self, guild: int) -> tuple[list[str], str] | None: ...

    async def enrich_scene(
        self,
        guild: int,
        scene: Scene | None,
        frames: list[str],
        *,
        remix: tuple[Scene, SceneGift] | None = None,
    ) -> None: ...

    async def give_gift(
        self,
        ctx: commands.Context[commands.Bot],
        gift: str,
        source: Scene | None = None,
    ) -> None: ...

    async def judge(self, gift: str, wish: str) -> GiftJudgement: ...

    def member_name(self, guild_id: int, user: int) -> str | None: ...

    def museum_scene(self, guild: int, scene: Scene) -> str: ...

    async def polish_reaction(
        self, chat: list[dict[str, str]], reply: str, parsed: GiftJudgement
    ) -> GiftJudgement: ...

    async def post(
        self, channel_id: int | None, text: str, actions: Sequence[ui.Action] = ()
    ) -> None: ...

    async def post_gift(
        self,
        ctx: commands.Context[commands.Bot],
        guild: int,
        result: GiftResult,
        frames: list[str],
    ) -> None: ...

    def record_remix(
        self, guild: int, source: Scene | None, result: GiftResult
    ) -> GiftResult: ...

    def record_scene(self, guild: int, previous: SceneGift | None) -> Scene | None: ...

    async def reply_dream(
        self,
        ctx: commands.Context[commands.Bot],
        *,
        speak: bool = False,
        draw: bool = False,
    ) -> bool: ...

    async def reply_frames(
        self,
        ctx: commands.Context[commands.Bot],
        frames: list[str],
        delay: float,
        actions: Sequence[ui.Action] = (),
        capture: list[ui.Card] | None = None,
    ) -> discord.Message | None: ...

    async def run_game(self, ctx: commands.Context[commands.Bot]) -> Step: ...

    async def send_begs(self, now: int) -> None: ...

    async def send_diaries(self, now: int, local: datetime) -> None: ...

    async def send_dreams(self, now: int) -> None: ...

    def snapshot_for(self, guild: int) -> Snapshot: ...

    async def update_scene_reply(
        self,
        guild: int,
        result: GiftResult,
        frames: list[str],
        view: ui.Card | None,
        message: discord.Message | None,
    ) -> None: ...

    def gift_change(self, judgement: GiftJudgement, number: int) -> int: ...

    def gift_fainted(self, change: int, guild: int, now: int) -> bool: ...
