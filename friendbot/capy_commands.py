import logging
import time
from datetime import UTC, datetime

import discord
from discord.ext import commands

from friendbot import menus, messages, ui
from friendbot.capgames import Step, is_cancel_message, is_command_message
from friendbot.caprules import (
    MUSEUM_SIZE,
    max_hp,
    play_hp,
)
from friendbot.capy_context import CapyContext
from friendbot.capy_text import gift_text, minutes_left, snapshot, xp_text
from friendbot.capy_types import (
    MAX_GAME_ANSWERS,
    TOP_FEEDERS,
    TOP_KILLERS,
    guild_id,
)
from friendbot.continuity import Project, project_text
from friendbot.minigames import pick_game
from friendbot.personas import requested_persona
from friendbot.scenes import (
    SCENE_LIMIT,
)
from friendbot.storage import CapyEvent, Store

log = logging.getLogger("friendbot.capy")

PROJECT_USAGE = (
    "Use `?capyproject start Pip` (or Grandpa, Mabel, Pebble, Karen). "
    "Actions: start, status, finish, stop, restart. "
    "`?capys` meets the cast."
)
PLAY_CANCELLED = "🦫 Game cancelled. Capy puts the game away. No HP lost."
PLAY_VC_PROMPT = (
    "## 🎵 Play music or a Capy minigame?\n"
    "- **Music in voice:** `?play <song name or YouTube URL>`\n"
    "- **Capy minigame:** `?play capy` (or pick a button below)"
)
PLAY_MUSIC_ACTION = ui.Action(
    "🎵 Play Music",
    "play",
    (ui.Field("Song or URL", "lofi hip hop or YouTube URL"),),
    main=True,
)
PLAY_VOICE_ACTION = ui.Action("🎙️ Voice & Super", "voice")
PLAY_CAPY_ACTION = ui.Action("🎲 Play Capy Game", "play capy")


def in_voice_text_channel(ctx: commands.Context[commands.Bot]) -> bool:
    ch = getattr(ctx, "channel", None)
    if isinstance(ch, (discord.VoiceChannel, discord.StageChannel)):
        return True
    ch_type = getattr(ch, "type", None)
    if ch_type in (discord.ChannelType.voice, discord.ChannelType.stage_voice):
        return True
    ch_id = getattr(ch, "id", None)
    if ch_id is not None:
        voice = getattr(ctx.author, "voice", None)
        vch = getattr(voice, "channel", None)
        if vch is not None and getattr(vch, "id", None) == ch_id:
            return True
        vc = getattr(ctx.guild, "voice_client", None)
        bch = getattr(vc, "channel", None)
        if bch is not None and getattr(bch, "id", None) == ch_id:
            return True
    return False


def play_action(ctx: commands.Context[commands.Bot]) -> ui.Action:
    return PLAY_CAPY_ACTION if in_voice_text_channel(ctx) else menus.PLAY


async def _safe_show(
    ctx: commands.Context[commands.Bot],
    view: ui.Card,
    *,
    reply: bool = True,
) -> None:
    try:
        await ui.show(ctx, view, reply=reply)
    except discord.HTTPException:
        log.warning("Could not send capy card", exc_info=True)


async def _safe_send(
    ctx: commands.Context[commands.Bot],
    view: ui.Card,
) -> None:
    try:
        sent = await ctx.send(view=view, allowed_mentions=ui.NONE)
        view.message = sent
    except discord.HTTPException:
        log.warning("Could not send capy message", exc_info=True)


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
        if ctx.guild is None:
            await _safe_show(
                ctx, ui.card("Capy projects stay in their server.", ui.CAPY)
            )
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
            await _safe_show(ctx, ui.card(PROJECT_USAGE, ui.CAPY))
            return
        guild, user = ctx.guild.id, ctx.author.id
        project = project_action(self.store, guild, user, persona, action)
        text = (
            project_text(project)
            if project
            else (
                "No project started for this capybara yet — run `?help capyproject` "
                "to see the controls."
            )
        )
        await _safe_show(ctx, ui.card(text, ui.CAPY))

    async def show_play_menu(
        self: CapyContext, ctx: commands.Context[commands.Bot]
    ) -> None:
        view = ui.card(
            PLAY_VC_PROMPT,
            ui.CAPY,
            actions=[PLAY_MUSIC_ACTION, PLAY_VOICE_ACTION, PLAY_CAPY_ACTION],
        )
        await _safe_show(ctx, view)

    async def play_game(self: CapyContext, ctx: commands.Context[commands.Bot]) -> None:
        guild = guild_id(ctx)
        if await self.reply_dream(ctx):
            return
        key = (guild, ctx.author.id)
        if key in self.players:
            await _safe_send(ctx, ui.card(messages.CAPY_PLAY_BUSY, ui.CAPY))
            return
        self.players.add(key)
        try:
            step = await self.run_game(ctx)
        finally:
            self.players.discard(key)
        if step.cancelled:
            await _safe_show(
                ctx,
                ui.card(step.text, ui.CAPY, actions=[play_action(ctx)]),
                reply=False,
            )
            return
        if await self.reply_dream(ctx):
            return
        now = int(time.time())
        number = self.store.capy_state(guild, now).level
        change = play_hp(won=step.won, number=number)
        event = CapyEvent(ctx.author.id, "play", "won" if step.won else "lost", change)
        hp = self.store.capy_event(guild, event, now)
        text = messages.play_result(step.text, change, hp, max_hp(number))
        await _safe_show(
            ctx, ui.card(text, ui.CAPY, actions=[play_action(ctx)]), reply=False
        )

    async def run_game(self: CapyContext, ctx: commands.Context[commands.Bot]) -> Step:
        game = pick_game(self.rng)
        start_text = f"{game.start()}\n-# Type `cancel` to stop with no HP change."
        await _safe_send(ctx, ui.card(start_text, ui.CAPY))

        def check(message: discord.Message) -> bool:
            if (
                message.author.id != ctx.author.id
                or message.channel.id != ctx.channel.id
            ):
                return False
            content = (message.content or "").strip()
            return bool(content) and not is_command_message(content)

        for _ in range(MAX_GAME_ANSWERS):
            try:
                answer = await self.bot.wait_for(
                    "message", check=check, timeout=game.timeout
                )
            except TimeoutError:
                return Step(messages.TOO_SLOW, done=True)
            if is_cancel_message(answer.content):
                return Step(PLAY_CANCELLED, done=True, cancelled=True)
            step = game.answer(answer.content)
            if step.done:
                return step
            await _safe_send(ctx, ui.card(step.text, ui.CAPY))
        return Step(messages.TOO_SLOW, done=True)

    async def show_museum(
        self: CapyContext, ctx: commands.Context[commands.Bot]
    ) -> None:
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
        pages = [messages.museum_board(items, MUSEUM_SIZE)]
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
        await _safe_show(ctx, view, reply=False)

    async def show_wants(
        self: CapyContext, ctx: commands.Context[commands.Bot]
    ) -> None:
        guild = guild_id(ctx)
        text = messages.capy_wants(self.snapshot_for(guild).wish)
        await _safe_show(ctx, ui.card(text, ui.CAPY, actions=[menus.GIVE]), reply=False)

    async def show_capy(self: CapyContext, ctx: commands.Context[commands.Bot]) -> None:
        guild = guild_id(ctx)
        now = int(time.time())
        snap = snapshot(self.store, guild, now)
        top = feeder_lines(self.store, guild)
        killers = killer_lines(self.store, guild)
        asleep = None if snap.wake is None else minutes_left(snap.wake, now)
        await _safe_show(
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
                actions=[menus.GIVE, play_action(ctx), menus.WANTS, menus.MUSEUM],
            ),
            reply=False,
        )
