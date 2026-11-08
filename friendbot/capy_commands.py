import time
from datetime import UTC, datetime

import discord
from discord.ext import commands

from friendbot import menus, messages, ui
from friendbot.capgames import Step, pick_game
from friendbot.caprules import (
    MAX_SCORE,
    max_hp,
    play_hp,
)
from friendbot.capy_context import CapyContext
from friendbot.capy_text import gift_text, minutes_left, snapshot, xp_text
from friendbot.capy_types import (
    MAX_GAME_ANSWERS,
    MAX_GIFT,
    MUSEUM_SIZE,
    TOP_FEEDERS,
    TOP_KILLERS,
    guild_id,
)
from friendbot.continuity import Project, project_text
from friendbot.personas import requested_persona
from friendbot.scenes import (
    SCENE_LIMIT,
)
from friendbot.storage import CapyEvent, Store

PROJECT_USAGE = (
    "Use `?capyproject start Pip` (or Grandpa, Mabel, Pebble, Karen). "
    "Actions: start, status, finish, stop, restart. "
    "`?capys` meets the cast."
)


def project_action(
    store: Store, guild: int, user: int, persona: str, action: str
) -> Project | None:
    project = store.capy_project(guild, user, persona)
    if action in {"start", "restart"}:
        project = store.start_capy_project(
            guild, user, persona, int(time.time()), restart=action == "restart"
        )
    elif action == "finish":
        project = store.finish_capy_project(guild, user, persona)
    elif action == "stop":
        project = store.stop_capy_project(guild, user, persona)
    return project


def feeder_lines(store: Store, guild: int) -> list[str]:
    return [
        messages.feeder_item(rank, f"<@{user}>", given)
        for rank, (user, given) in enumerate(
            store.capy_top(guild, TOP_FEEDERS), start=1
        )
    ]


def killer_lines(store: Store, guild: int) -> list[str]:
    return [
        messages.killer_item(rank, f"<@{user}>", kills)
        for rank, (user, kills) in enumerate(
            store.capy_top_killers(guild, TOP_KILLERS), start=1
        )
    ]


class CapyCommands:
    async def show_project(
        self: CapyContext,
        ctx: commands.Context[commands.Bot],
        action: str = "status",
        *,
        capy: str = "grandpa",
    ) -> None:
        assert MAX_GIFT > 0, "gift limit is positive"
        if ctx.guild is None:
            await ui.show(ctx, ui.card("Capy projects stay in their server.", ui.CAPY))
            return
        persona = requested_persona(f"switch to {capy}")
        action = action.casefold()
        if persona is None or action not in {
            "start",
            "restart",
            "status",
            "finish",
            "stop",
        }:
            await ui.show(ctx, ui.card(PROJECT_USAGE, ui.CAPY))
            return
        guild, user = ctx.guild.id, ctx.author.id
        project = project_action(self.store, guild, user, persona, action)
        text = (
            project_text(project)
            if project
            else (
                "No project started for this capybara. "
                "It is optional. `?help capyproject` shows the controls."
            )
        )
        await ui.show(ctx, ui.card(text, ui.CAPY))

    async def play_game(self: CapyContext, ctx: commands.Context[commands.Bot]) -> None:
        assert MAX_GAME_ANSWERS > 0, "a game needs answers"
        assert MAX_GIFT > 0, "gift limit must be positive"
        guild = guild_id(ctx)
        if await self.reply_dream(ctx):
            return
        key = (guild, ctx.author.id)
        if key in self.players:
            _ = await ctx.send(view=ui.card(messages.CAPY_PLAY_BUSY, ui.CAPY))
            return
        self.players.add(key)
        try:
            step = await self.run_game(ctx)
        finally:
            self.players.discard(key)
        if await self.reply_dream(ctx):
            return
        now = int(time.time())
        number = self.store.capy_state(guild, now).level
        change = play_hp(won=step.won, number=number)
        event = CapyEvent(ctx.author.id, "play", "won" if step.won else "lost", change)
        hp = self.store.capy_event(guild, event, now)
        text = messages.play_result(step.text, change, hp, max_hp(number))
        await ui.show(ctx, ui.card(text, ui.CAPY, actions=[menus.PLAY]), reply=False)

    async def run_game(self: CapyContext, ctx: commands.Context[commands.Bot]) -> Step:
        assert MAX_GAME_ANSWERS > 0, "a game needs answers"
        assert MAX_GIFT > 0, "gift limit must be positive"
        game = pick_game(self.rng)
        _ = await ctx.send(view=ui.card(game.start(), ui.CAPY))

        def check(message: discord.Message) -> bool:
            assert MAX_GAME_ANSWERS > 0, "a game needs answers"
            assert MAX_GIFT > 0, "gift limit must be positive"
            return (
                message.author.id == ctx.author.id
                and message.channel.id == ctx.channel.id
            )

        for _ in range(MAX_GAME_ANSWERS):
            try:
                answer = await self.bot.wait_for(
                    "message", check=check, timeout=game.timeout
                )
            except TimeoutError:
                return Step(messages.TOO_SLOW, done=True)
            step = game.answer(answer.content)
            if step.done:
                return step
            _ = await ctx.send(view=ui.card(step.text, ui.CAPY))
        return Step(messages.TOO_SLOW, done=True)

    async def show_museum(
        self: CapyContext, ctx: commands.Context[commands.Bot]
    ) -> None:
        assert MUSEUM_SIZE > 0, "museum size must be positive"
        assert MAX_GIFT > 0, "gift limit must be positive"
        items = [
            messages.museum_item(
                rank,
                gift.text,
                f"<@{gift.user_id}>",
                gift.score,
                datetime.fromtimestamp(gift.at, UTC).date().isoformat(),
            )
            for rank, gift in enumerate(
                self.store.capy_museum(guild_id(ctx), MUSEUM_SIZE), 1
            )
        ]
        scenes = self.store.capy_scenes(guild_id(ctx), MUSEUM_SIZE)
        scene_lines = [self.museum_scene(guild_id(ctx), scene) for scene in scenes]
        pages = [messages.museum_board(items)]
        pages += [
            messages.scene_board(group)
            for group in ui.chunks(scene_lines, SCENE_LIMIT)
            if group
        ]
        actions = [menus.GIVE, menus.REMIX] if scenes else [menus.GIVE]
        picks: list[list[ui.Action]] = [[]]
        picks.extend([menus.remix_scene(scene.id)] for scene in scenes)
        view = ui.Card(
            pages, ui.CAPY, actions=actions, picks=picks, pick="Remix this scene"
        )
        await ui.show(ctx, view, reply=False)

    async def show_wants(
        self: CapyContext, ctx: commands.Context[commands.Bot]
    ) -> None:
        assert MAX_GIFT > 0, "gift limit must be positive"
        assert MAX_SCORE > 0, "max score must be positive"
        guild = guild_id(ctx)
        text = messages.capy_wants(self.snapshot_for(guild).wish)
        await ui.show(ctx, ui.card(text, ui.CAPY, actions=[menus.GIVE]), reply=False)

    async def show_capy(self: CapyContext, ctx: commands.Context[commands.Bot]) -> None:
        assert TOP_FEEDERS > 0, "feeder list must be positive"
        assert TOP_KILLERS > 0, "killer list must be positive"
        guild = guild_id(ctx)
        now = int(time.time())
        snap = snapshot(self.store, guild, now)
        top = feeder_lines(self.store, guild)
        killers = killer_lines(self.store, guild)
        asleep = None if snap.wake is None else minutes_left(snap.wake, now)
        await ui.show(
            ctx,
            ui.card(
                messages.capy_board(
                    name=snap.name,
                    number=snap.level,
                    hp=snap.hp,
                    max_hp=snap.max_hp,
                    xp=xp_text(snap.xp, snap.level),
                    mood=snap.mood,
                    wish=snap.wish,
                    best=gift_text(snap.best),
                    worst=gift_text(snap.worst),
                    top=top,
                    killers=killers,
                    asleep=asleep,
                ),
                ui.CAPY,
                actions=[menus.GIVE, menus.PLAY, menus.WANTS, menus.MUSEUM],
            ),
            reply=False,
        )
