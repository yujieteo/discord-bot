from __future__ import annotations

import random
from collections.abc import Awaitable, Callable
from typing import cast

import discord
from discord.ext import commands

from friendbot import ui
from friendbot.music_commands_ui import MusicCommandsHost
from friendbot.music_extract import extract_playlist_tracks
from friendbot.music_models import (
    MAX_QUEUE,
    MusicError,
    Track,
    extract_embedded_playlist_url,
    is_playlist_url,
)
from friendbot.music_playlists import PlaylistDetailView, PlaylistHubView
from friendbot.storage import MusicPlaylist, Store
from friendbot.tts_presets import VoiceTarget, guild_voice_client


def save_queue_as_playlist(
    host: MusicCommandsHost,
    guild: discord.Guild,
    name: str,
    *,
    owner_id: int,
    owner_name: str,
) -> str:
    if host.store is None:
        return "📚 Playlist storage is not available right now."
    state = host.guilds.get(guild.id)
    tracks: list[Track] = []
    if state is not None:
        if state.current is not None and state.current.webpage_url:
            tracks.append(state.current)
        tracks.extend(t for t in state.queue if t.webpage_url)
    if not tracks:
        return "📚 Nothing is playing or queued right now to save."
    try:
        pl, created = host.store.get_or_create_playlist(
            guild.id, name, owner_id, owner_name
        )
    except ValueError as exc:
        return f"📚 {exc}"
    added = host.store.add_playlist_tracks(
        pl.id,
        [(t.title, t.webpage_url, t.duration) for t in tracks],
        added_by_id=owner_id,
        added_by_name=owner_name,
    )
    verb = "Saved" if created else "Appended"
    return f"💾 {verb} **{added}** track(s) to playlist **{pl.name}**!"


def add_current_to_playlist(
    host: MusicCommandsHost,
    guild: discord.Guild,
    name: str,
    *,
    actor_id: int,
    actor_name: str,
) -> str:
    if host.store is None:
        return "📚 Playlist storage is not available right now."
    state = host.guilds.get(guild.id)
    if state is None or state.current is None or not state.current.webpage_url:
        return "📚 No song is playing right now to add."
    pl = host.store.get_playlist(guild.id, name)
    if pl is None:
        try:
            pl = host.store.create_playlist(guild.id, name, actor_id, actor_name)
        except ValueError as exc:
            return f"📚 {exc}"
    added = host.store.add_playlist_tracks(
        pl.id,
        [(state.current.title, state.current.webpage_url, state.current.duration)],
        added_by_id=actor_id,
        added_by_name=actor_name,
    )
    if added <= 0:
        return f"📚 Playlist **{pl.name}** is already full."
    return f"🎵 Added **{state.current.title}** to playlist **{pl.name}**!"


async def add_query_track_to_playlist(
    host: MusicCommandsHost,
    guild: discord.Guild,
    name: str,
    query: str,
    *,
    actor_id: int,
    actor_name: str,
    extract_fn: Callable[[str, str], Awaitable[Track]],
) -> str:
    if host.store is None:
        return "📚 Playlist storage is not available right now."
    pl = host.store.get_playlist(guild.id, name)
    if pl is None:
        try:
            pl = host.store.create_playlist(guild.id, name, actor_id, actor_name)
        except ValueError as exc:
            return f"📚 {exc}"
    cleaned = " ".join(query.split()).strip()
    try:
        if is_playlist_url(cleaned) or extract_embedded_playlist_url(cleaned):
            resolved = await extract_playlist_tracks(
                cleaned, actor_name, limit=MAX_QUEUE
            )
        else:
            resolved = [await extract_fn(cleaned, actor_name)]
    except MusicError as exc:
        return f"🎵 {exc}"
    added = host.store.add_playlist_tracks(
        pl.id,
        [(t.title, t.webpage_url, t.duration) for t in resolved if t.webpage_url],
        added_by_id=actor_id,
        added_by_name=actor_name,
    )
    if added <= 0:
        return f"📚 Playlist **{pl.name}** is already full."
    if added == 1:
        return f"🎵 Added **{resolved[0].title}** to playlist **{pl.name}**!"
    return f"🎵 Added **{added}** tracks to playlist **{pl.name}**!"


def build_tracks_from_saved_playlist(
    store: Store | None,
    guild_id: int,
    name: str,
    requester: str,
    *,
    shuffle: bool = False,
    limit: int = MAX_QUEUE,
) -> tuple[MusicPlaylist, list[Track]] | str:
    if store is None:
        return "📚 Playlist storage is not available right now."
    pl = store.get_playlist(guild_id, name)
    if pl is None:
        return (
            f"📚 No playlist named **{name}** found. "
            "Run `?playlist` to see all playlists."
        )
    recs = store.playlist_tracks(pl.id)
    if not recs:
        return f"📚 Playlist **{pl.name}** is empty."
    if shuffle and len(recs) >= 2:
        recs = list(recs)
        random.shuffle(recs)
    cap = max(1, min(MAX_QUEUE, limit))
    tracks = [
        Track(
            title=r.title,
            webpage_url=r.webpage_url,
            stream_url="",
            duration=r.duration,
            requester=requester,
            fetched_at=0.0,
        )
        for r in recs[:cap]
    ]
    return pl, tracks


async def play_saved_playlist_interaction(
    host: MusicCommandsHost,
    interaction: discord.Interaction,
    guild: discord.Guild,
    name: str,
    *,
    shuffle: bool = False,
) -> str | None:
    member = interaction.user
    user_ch = getattr(getattr(member, "voice", None), "channel", None)
    conflict = host._voice_conflict_message(guild, user_ch)
    if conflict is not None:
        return conflict
    vc = guild_voice_client(guild)
    if vc is None or not vc.is_connected():
        if user_ch is None:
            return "Join a voice channel first!"
        vc = await host.tts._connect_channel(guild, cast(VoiceTarget, user_ch))
        if vc is None:
            return "Could not join your voice channel."
    state = host._state(guild.id)
    slots = MAX_QUEUE - len(state.queue)
    if slots <= 0:
        return f"Music queue is full (max {MAX_QUEUE} tracks)."
    built = host._build_tracks_from_saved_playlist(
        guild.id, name, member.display_name, shuffle=shuffle, limit=slots
    )
    if isinstance(built, str):
        return built
    pl, tracks = built
    if host.store is not None:
        host.store.bump_playlist_plays(pl.id)
    state.queue.extend(tracks)
    prefix = "🔀 Shuffled & queued" if shuffle else "📚 Queued"
    state.last_notice = (
        f"{prefix} **{len(tracks)}** track(s) from playlist **{pl.name}** "
        f"({member.display_name})."
    )
    if state.shuffle:
        state.shuffle_cycle_remaining += len(tracks)
    host._ensure_worker(guild)
    await host.refresh_controller(guild)
    return None


async def _reply_playlist_hub(
    host: MusicCommandsHost, ctx: commands.Context[commands.Bot], guild: discord.Guild
) -> None:
    hub = PlaylistHubView(host, guild)
    sent = await ctx.reply(
        hub.render_text(), view=hub, allowed_mentions=ui.NONE, suppress_embeds=True
    )
    hub.message = sent


async def _reply_playlist_detail(
    host: MusicCommandsHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    playlist_id: int,
    *,
    notice: str = "",
) -> None:
    detail = PlaylistDetailView(host, guild, playlist_id, notice=notice)
    sent = await ctx.reply(
        detail.render_text(),
        view=detail,
        allowed_mentions=ui.NONE,
        suppress_embeds=True,
    )
    detail.message = sent


async def _pl_save(
    host: MusicCommandsHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    rest: str,
) -> None:
    if not rest:
        await ui.show(
            ctx,
            ui.card(
                "Usage: `?playlist save <name>` — saves now playing + queue.", ui.CAPY
            ),
        )
        return
    msg = host.save_current_queue_as_playlist(
        guild, rest, owner_id=ctx.author.id, owner_name=ctx.author.display_name
    )
    await ui.show(ctx, ui.card(msg, ui.CAPY))


async def _pl_create(
    host: MusicCommandsHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    store: Store,
    rest: str,
) -> None:
    if not rest:
        await ui.show(ctx, ui.card("Usage: `?playlist create <name>`", ui.CAPY))
        return
    try:
        pl = store.create_playlist(
            guild.id, rest, ctx.author.id, ctx.author.display_name
        )
    except ValueError as exc:
        await ui.show(ctx, ui.card(f"📚 {exc}", ui.CAPY))
        return
    await _reply_playlist_detail(
        host, ctx, guild, pl.id, notice=f"📚 Created playlist **{pl.name}**!"
    )


def _parse_playlist_play_args(
    guild_id: int, store: Store, sub: str, rest: str
) -> tuple[str, bool]:
    shuffle_mode = sub == "shuffle"
    name_arg = rest
    if not shuffle_mode and name_arg.casefold().endswith(" --shuffle"):
        return name_arg[: -len(" --shuffle")].strip(), True
    if not shuffle_mode and name_arg.casefold().endswith(" shuffle"):
        candidate_name = name_arg[: -len(" shuffle")].strip()
        if candidate_name and store.get_playlist(guild_id, candidate_name):
            return candidate_name, True
    return name_arg, shuffle_mode


async def _pl_play(
    host: MusicCommandsHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    store: Store,
    sub: str,
    rest: str,
) -> None:
    name_arg, shuffle_mode = _parse_playlist_play_args(guild.id, store, sub, rest)
    if not name_arg:
        await ui.show(
            ctx,
            ui.card(
                "Usage: `?playlist play <name>` or `?playlist shuffle <name>`.", ui.CAPY
            ),
        )
        return
    user_ch = getattr(getattr(ctx.author, "voice", None), "channel", None)
    conflict = host._voice_conflict_message(guild, user_ch)
    if conflict is not None:
        await ui.show(ctx, ui.card(conflict, ui.CAPY))
        return
    if await host.tts.ensure_voice(ctx) is None:
        return
    state = host._state(guild.id)
    slots = MAX_QUEUE - len(state.queue)
    if slots <= 0:
        await ui.show(
            ctx, ui.card(f"Music queue is full (max {MAX_QUEUE} tracks).", ui.CAPY)
        )
        return
    built = host._build_tracks_from_saved_playlist(
        guild.id,
        name_arg,
        ctx.author.display_name,
        shuffle=shuffle_mode,
        limit=slots,
    )
    if isinstance(built, str):
        await ui.show(ctx, ui.card(built, ui.CAPY))
        return
    pl, tracks = built
    store.bump_playlist_plays(pl.id)
    state.queue.extend(tracks)
    prefix = "🔀 Shuffled & queued" if shuffle_mode else "📚 Queued"
    state.last_notice = (
        f"{prefix} **{len(tracks)}** track(s) from playlist **{pl.name}** "
        f"({ctx.author.display_name})."
    )
    if state.shuffle:
        state.shuffle_cycle_remaining += len(tracks)
    host._ensure_worker(guild)
    await host.post_controller(ctx, guild)


def _match_playlist_prefix(guild_id: int, store: Store, rest: str) -> tuple[str, str]:
    rest_words = rest.split()
    pl_match: MusicPlaylist | None = None
    query_part = ""
    for cut in range(len(rest_words), 0, -1):
        found_pl = store.get_playlist(guild_id, " ".join(rest_words[:cut]))
        if found_pl is not None:
            pl_match = found_pl
            query_part = " ".join(rest_words[cut:]).strip()
            break
    if pl_match is None:
        return rest_words[0], " ".join(rest_words[1:]).strip()
    return pl_match.name, query_part


async def _pl_add(
    host: MusicCommandsHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    store: Store,
    rest: str,
) -> None:
    if not rest:
        await ui.show(
            ctx,
            ui.card(
                "Usage: `?playlist add <name> [song or URL]` "
                "(leave song empty to add the currently playing track!).",
                ui.CAPY,
            ),
        )
        return
    pl_name, query_part = _match_playlist_prefix(guild.id, store, rest)
    if not query_part:
        msg = host.add_current_track_to_playlist(
            guild, pl_name, actor_id=ctx.author.id, actor_name=ctx.author.display_name
        )
        await ui.show(ctx, ui.card(msg, ui.CAPY))
        return
    async with ctx.typing():
        msg = await host.add_query_to_playlist(
            guild,
            pl_name,
            query_part,
            actor_id=ctx.author.id,
            actor_name=ctx.author.display_name,
        )
    await ui.show(ctx, ui.card(msg, ui.CAPY))


async def _pl_remove(
    ctx: commands.Context[commands.Bot], guild: discord.Guild, store: Store, rest: str
) -> None:
    rem_words = rest.split()
    if len(rem_words) < 2 or not rem_words[-1].isdigit():
        await ui.show(
            ctx, ui.card("Usage: `?playlist remove <name> <track number>`", ui.CAPY)
        )
        return
    idx_1 = int(rem_words[-1])
    pl_name = " ".join(rem_words[:-1]).strip()
    pl = store.get_playlist(guild.id, pl_name)
    if pl is None:
        await ui.show(
            ctx, ui.card(f"📚 No playlist named **{pl_name}** found.", ui.CAPY)
        )
        return
    removed = store.remove_playlist_track(pl.id, idx_1 - 1)
    if removed is None:
        await ui.show(
            ctx, ui.card(f"📚 Track `#{idx_1}` is not in **{pl.name}**.", ui.CAPY)
        )
        return
    await ui.show(
        ctx,
        ui.card(f"🗑️ Removed **{removed.title}** from playlist **{pl.name}**.", ui.CAPY),
    )


async def _pl_delete(
    ctx: commands.Context[commands.Bot], guild: discord.Guild, store: Store, rest: str
) -> None:
    if not rest:
        await ui.show(ctx, ui.card("Usage: `?playlist delete <name>`", ui.CAPY))
        return
    pl = store.get_playlist(guild.id, rest)
    if pl is None:
        await ui.show(ctx, ui.card(f"📚 No playlist named **{rest}** found.", ui.CAPY))
        return
    perms = getattr(ctx.author, "guild_permissions", None)
    can_del = ctx.author.id == pl.owner_id or bool(
        perms is not None
        and (
            getattr(perms, "manage_guild", False)
            or getattr(perms, "administrator", False)
        )
    )
    if not can_del:
        await ui.show(
            ctx,
            ui.card(
                f"Only **{pl.owner_name or 'the creator'}** or a server "
                f"manager can delete **{pl.name}**.",
                ui.CAPY,
            ),
        )
        return
    store.delete_playlist(guild.id, pl.slug)
    await ui.show(ctx, ui.card(f"🗑️ Deleted playlist **{pl.name}**.", ui.CAPY))


async def _pl_rename(
    ctx: commands.Context[commands.Bot], guild: discord.Guild, store: Store, rest: str
) -> None:
    if "->" in rest:
        old_name, new_name = (p.strip() for p in rest.split("->", 1))
    else:
        rparts = rest.split(None, 1)
        if len(rparts) != 2:
            await ui.show(
                ctx,
                ui.card("Usage: `?playlist rename <old name> -> <new name>`", ui.CAPY),
            )
            return
        old_name, new_name = rparts[0].strip(), rparts[1].strip()
    try:
        updated = store.rename_playlist(guild.id, old_name, new_name)
    except ValueError as exc:
        await ui.show(ctx, ui.card(f"📚 {exc}", ui.CAPY))
        return
    if updated is None:
        await ui.show(
            ctx, ui.card(f"📚 No playlist named **{old_name}** found.", ui.CAPY)
        )
        return
    await ui.show(
        ctx,
        ui.card(f"✏️ Renamed playlist **{old_name}** → **{updated.name}**.", ui.CAPY),
    )


async def _pl_show(
    host: MusicCommandsHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    store: Store,
    rest: str,
) -> None:
    if not rest:
        await _reply_playlist_hub(host, ctx, guild)
        return
    pl = store.get_playlist(guild.id, rest)
    if pl is None:
        await ui.show(ctx, ui.card(f"📚 No playlist named **{rest}** found.", ui.CAPY))
        return
    await _reply_playlist_detail(host, ctx, guild, pl.id)


async def _dispatch_playlist_sub(
    host: MusicCommandsHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    store: Store,
    sub: str,
    rest: str,
) -> bool:
    handled = True
    if sub in {"save", "fromqueue", "snapshot"}:
        await _pl_save(host, ctx, guild, rest)
    elif sub in {"create", "new"}:
        await _pl_create(host, ctx, guild, store, rest)
    elif sub in {"play", "load", "start", "shuffle"}:
        await _pl_play(host, ctx, guild, store, sub, rest)
    elif sub in {"add", "import"}:
        await _pl_add(host, ctx, guild, store, rest)
    elif sub in {"show", "view", "info", "open"}:
        await _pl_show(host, ctx, guild, store, rest)
    elif sub in {"remove", "rm"}:
        await _pl_remove(ctx, guild, store, rest)
    elif sub in {"delete", "del"}:
        await _pl_delete(ctx, guild, store, rest)
    elif sub == "rename":
        await _pl_rename(ctx, guild, store, rest)
    else:
        handled = False
    return handled


async def run_playlist_command(
    host: MusicCommandsHost, ctx: commands.Context[commands.Bot], raw: str
) -> None:
    guild = ctx.guild
    if guild is None:
        return
    store = host.store
    if store is None:
        await ui.show(
            ctx, ui.card("📚 Playlist storage is not available right now.", ui.CAPY)
        )
        return
    cleaned = " ".join(raw.split()).strip()
    if not cleaned or cleaned.casefold() in {"list", "ls", "all"}:
        await _reply_playlist_hub(host, ctx, guild)
        return
    parts = cleaned.split()
    sub = parts[0].casefold()
    rest = cleaned[len(parts[0]) :].strip()
    if await _dispatch_playlist_sub(host, ctx, guild, store, sub, rest):
        return
    direct = store.get_playlist(guild.id, cleaned)
    if direct is not None:
        await _reply_playlist_detail(host, ctx, guild, direct.id)
        return
    await ui.show(
        ctx,
        ui.card(
            f"📚 Unknown playlist or subcommand `{cleaned}`.\n"
            "Try `?playlist` to browse, `?playlist save <name>`, "
            "`?playlist play <name>`, `?playlist add <name> [song]`, "
            "`?playlist import <name> <url>`, or `?playlist delete <name>`.",
            ui.CAPY,
        ),
    )
