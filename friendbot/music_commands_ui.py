from __future__ import annotations

import contextlib
from typing import Protocol

import discord
from discord.ext import commands

from friendbot import ui
from friendbot.music_modals_ui import SkipHistoryView
from friendbot.music_models import (
    MAX_QUEUE,
    GuildMusic,
    LoopMode,
    Track,
    format_duration,
    next_loop_mode,
    parse_loop_mode,
    parse_timestamp,
)
from friendbot.music_ui import MusicCogProtocol
from friendbot.storage import MusicPlaylist


class MusicCommandsHost(MusicCogProtocol, Protocol):
    def _voice_conflict_message(
        self, guild: discord.Guild, user_channel: object
    ) -> str | None: ...

    def _ensure_worker(self, guild: discord.Guild) -> None: ...

    def _build_tracks_from_saved_playlist(
        self,
        guild_id: int,
        name: str,
        requester: str,
        *,
        shuffle: bool = False,
        limit: int = MAX_QUEUE,
    ) -> tuple[MusicPlaylist, list[Track]] | str: ...

    async def post_controller(
        self, ctx: commands.Context[commands.Bot], guild: discord.Guild
    ) -> None: ...

    async def _run_playlist(
        self, ctx: commands.Context[commands.Bot], raw: str
    ) -> None: ...

    async def _run_queue(self, ctx: commands.Context[commands.Bot]) -> None: ...

    async def _run_pause(self, ctx: commands.Context[commands.Bot]) -> None: ...

    async def _run_stop(self, ctx: commands.Context[commands.Bot]) -> None: ...

    async def _apply_chapter_command(
        self, ctx: commands.Context[commands.Bot], chapter_num: int
    ) -> None: ...

    async def _apply_loop_command(
        self, ctx: commands.Context[commands.Bot], mode: str
    ) -> None: ...

    async def _apply_shuffle_command(
        self, ctx: commands.Context[commands.Bot], mode: str
    ) -> None: ...

    async def _apply_seek_command(
        self, ctx: commands.Context[commands.Bot], raw_ts: str
    ) -> None: ...

    async def play_track(
        self,
        ctx: commands.Context[commands.Bot],
        query: str,
        *,
        play_next: bool = False,
        force_picker: bool = False,
    ) -> None: ...


async def _refresh_or_post(
    host: MusicCommandsHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    state: GuildMusic,
    emoji: str,
) -> None:
    if state.controller_msg is not None:
        await host.refresh_controller(guild)
        with contextlib.suppress(discord.HTTPException):
            await ctx.message.add_reaction(emoji)
    else:
        await host.post_controller(ctx, guild)


async def apply_loop_command(
    host: MusicCommandsHost, ctx: commands.Context[commands.Bot], mode: str
) -> None:
    guild = ctx.guild
    if guild is None:
        return
    state = host._state(guild.id)
    raw = mode.strip()
    if not raw:
        target: LoopMode = next_loop_mode(state.loop_mode)
    else:
        parsed = parse_loop_mode(raw)
        if parsed is None:
            await ui.show(
                ctx,
                ui.card(
                    "Usage: `?loop single`, `?loop all`, or `?loop off` "
                    "(also works via `?play loop single|all|off`).",
                    ui.CAPY,
                ),
            )
            return
        target = parsed
    host.set_loop_mode(guild, target)
    emoji = {"single": "🔂", "all": "🔁", "off": "➡️"}[target]
    await _refresh_or_post(host, ctx, guild, state, emoji)


async def apply_shuffle_command(
    host: MusicCommandsHost, ctx: commands.Context[commands.Bot], mode: str
) -> None:
    guild = ctx.guild
    if guild is None:
        return
    state = host._state(guild.id)
    low = mode.strip().casefold()
    if low in {"on", "enable", "enabled", "true", "1"}:
        host.toggle_shuffle(guild, enabled=True, reshuffle=True)
    elif low in {"off", "disable", "disabled", "false", "0"}:
        host.toggle_shuffle(guild, enabled=False)
    elif not low:
        if state.shuffle and len(state.queue) >= 2:
            host.toggle_shuffle(guild, enabled=True, reshuffle=True)
        else:
            host.toggle_shuffle(guild)
    else:
        await ui.show(
            ctx,
            ui.card(
                "Usage: `?shuffle`, `?shuffle on`, or `?shuffle off` "
                "(also works via `?play shuffle`).",
                ui.CAPY,
            ),
        )
        return
    await _refresh_or_post(host, ctx, guild, state, "🔀")


async def apply_seek_command(
    host: MusicCommandsHost, ctx: commands.Context[commands.Bot], raw_ts: str
) -> None:
    guild = ctx.guild
    if guild is None:
        return
    state = host.guilds.get(guild.id)
    if state is None or state.current is None:
        await ui.show(ctx, ui.card("No song is playing right now.", ui.CAPY))
        return
    mixer = host.hub.mixer_for(guild.id)
    cur_elapsed = state.current_seek_offset + mixer.music_elapsed_seconds
    target = parse_timestamp(raw_ts, current_elapsed=cur_elapsed)
    if target is None:
        await ui.show(
            ctx,
            ui.card(
                "Usage: `?play seek <mm:ss>` (e.g. `1:30`, `45`, `+15`, `-15`).",
                ui.CAPY,
            ),
        )
        return
    applied = host.seek_track(guild, target)
    if applied is None:
        await ui.show(ctx, ui.card("No song is playing right now.", ui.CAPY))
        return
    state.last_notice = f"⏩ Seeked to `{format_duration(int(applied))}`."
    await _refresh_or_post(host, ctx, guild, state, "⏩")


async def apply_chapter_command(
    host: MusicCommandsHost, ctx: commands.Context[commands.Bot], chapter_num: int
) -> None:
    guild = ctx.guild
    if guild is None:
        return
    state = host.guilds.get(guild.id)
    if state is None or state.current is None:
        await ui.show(ctx, ui.card("No song is playing right now.", ui.CAPY))
        return
    chaps = state.current.chapters
    if not chaps:
        await ui.show(
            ctx, ui.card("This track does not have chapters/movements.", ui.CAPY)
        )
        return
    if chapter_num < 1 or chapter_num > len(chaps):
        await ui.show(
            ctx,
            ui.card(f"Pick a chapter number between `1` and `{len(chaps)}`.", ui.CAPY),
        )
        return
    chap = chaps[chapter_num - 1]
    applied = host.seek_track(guild, chap.start_time)
    if applied is None:
        await ui.show(ctx, ui.card("No song is playing right now.", ui.CAPY))
        return
    state.last_notice = (
        f"📑 **{ctx.author.display_name}** jumped to **{chap.title}** "
        f"(`{format_duration(int(applied))}`)."
    )
    await _refresh_or_post(host, ctx, guild, state, "📑")


async def _dispatch_single_word_verb(
    host: MusicCommandsHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    verb: str,
    cur_state: GuildMusic | None,
) -> bool:
    if verb in {"queue", "q", "np", "nowplaying"}:
        await host._run_queue(ctx)
        return True
    music_active = cur_state is not None and (
        cur_state.current is not None or bool(cur_state.queue)
    )
    if not music_active:
        return False
    handled = True
    if verb in {"pause", "resume", "unpause"}:
        ctx.invoked_with = verb
        await host._run_pause(ctx)
    elif verb == "stop":
        await host._run_stop(ctx)
    elif verb == "skip":
        skipped = host.skip_track(
            guild,
            clear_all=False,
            skipped_by=ctx.author.display_name,
            skipped_by_id=ctx.author.id,
            via="?play skip",
        )
        await _refresh_or_post(host, ctx, guild, host._state(guild.id), "⏭️")
        if skipped:
            ev = host.last_skip_event(guild.id)
            if ev is not None:
                await host._announce_skip(ctx.channel, ev)
    elif verb in {"replay", "restart"}:
        await host._apply_seek_command(ctx, "0")
    elif verb == "clear" and cur_state is not None and cur_state.queue:
        cleared = host.clear_queue_only(guild)
        cur_state.last_notice = (
            f"🗑️ **{ctx.author.display_name}** cleared **{cleared}** upcoming track(s)."
        )
        await _refresh_or_post(host, ctx, guild, cur_state, "🗑️")
    else:
        handled = False
    return handled


async def _dispatch_remove_subcommand(
    host: MusicCommandsHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    raw_idx: str,
) -> None:
    removed = host.remove_queued_track(guild, int(raw_idx) - 1)
    if removed is None:
        await ui.show(ctx, ui.card("That track number is not in the queue.", ui.CAPY))
        return
    st = host._state(guild.id)
    st.last_notice = (
        f"🗑️ **{ctx.author.display_name}** removed **{removed.title}** from queue."
    )
    await _refresh_or_post(host, ctx, guild, st, "🗑️")


async def _dispatch_two_part_subcommand(
    host: MusicCommandsHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    raw_parts: list[str],
    low_parts: list[str],
) -> bool:
    head = low_parts[0]
    handled = True
    if (
        head in {"chapter", "chap", "movement", "mvt"}
        and len(raw_parts) == 2
        and raw_parts[1].isdigit()
    ):
        await host._apply_chapter_command(ctx, int(raw_parts[1]))
    elif head in {"loop", "repeat"} and (
        len(low_parts) == 1
        or (len(low_parts) == 2 and parse_loop_mode(low_parts[1]) is not None)
    ):
        await host._apply_loop_command(ctx, low_parts[1] if len(low_parts) == 2 else "")
    elif head == "shuffle" and (
        len(low_parts) == 1
        or (len(low_parts) == 2 and low_parts[1] in {"on", "off", "enable", "disable"})
    ):
        await host._apply_shuffle_command(
            ctx, low_parts[1] if len(low_parts) == 2 else ""
        )
    elif head == "next" and len(raw_parts) >= 2:
        await host.play_track(ctx, " ".join(raw_parts[1:]), play_next=True)
    elif head == "seek" and len(raw_parts) == 2:
        await host._apply_seek_command(ctx, raw_parts[1])
    elif (
        head in {"remove", "rm", "del"}
        and len(raw_parts) == 2
        and raw_parts[1].isdigit()
    ):
        await _dispatch_remove_subcommand(host, ctx, guild, raw_parts[1])
    else:
        handled = False
    return handled


async def dispatch_play_subcommand(
    host: MusicCommandsHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    cleaned: str,
) -> bool:
    raw_parts = cleaned.split()
    if not raw_parts:
        return False
    low_parts = [p.casefold() for p in raw_parts]
    head = low_parts[0]
    if head in {"playlist", "pl", "playlists"}:
        await host._run_playlist(ctx, cleaned[len(raw_parts[0]) :].strip())
        return True
    if head in {"pick", "search", "choose"} and len(raw_parts) >= 2:
        await host.play_track(ctx, " ".join(raw_parts[1:]), force_picker=True)
        return True
    if head in {"skips", "whoskipped", "skiplog"} and len(low_parts) == 1:
        sv = SkipHistoryView(host, guild)
        sent = await ctx.reply(
            sv.render_text(), view=sv, allowed_mentions=ui.NONE, suppress_embeds=True
        )
        sv.message = sent
        return True
    if await _dispatch_two_part_subcommand(host, ctx, guild, raw_parts, low_parts):
        return True
    return len(low_parts) == 1 and await _dispatch_single_word_verb(
        host, ctx, guild, head, host.guilds.get(guild.id)
    )
