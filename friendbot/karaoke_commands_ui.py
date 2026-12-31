from __future__ import annotations

from collections.abc import Awaitable, Callable

from discord.ext import commands

from friendbot import ui
from friendbot.karaoke_dsp import format_pitch_shift, format_sync_offset
from friendbot.karaoke_models import (
    PITCH_NOTICE_DELETE_AFTER,
    clamp_semitones,
    fmt_mmss,
    format_pitch_change_notice,
)
from friendbot.karaoke_protocols_ui import KaraokeHostProtocol

type BotContext = commands.Context[commands.Bot]
type SubcmdHandler = Callable[
    [KaraokeHostProtocol, BotContext, int, list[str], str], Awaitable[bool]
]


async def _handle_queue(
    cog: KaraokeHostProtocol,
    ctx: BotContext,
    session_key: int,
    _parts: list[str],
    _low: str,
) -> bool:
    await ctx.reply(cog.render_queue_text(session_key), allowed_mentions=ui.NONE)
    return True


async def _handle_skip(
    cog: KaraokeHostProtocol,
    ctx: BotContext,
    session_key: int,
    _parts: list[str],
    _low: str,
) -> bool:
    has_more = bool(cog.queues.get(session_key))
    if cog.skip_track(session_key):
        msg = (
            "⏭️ Skipping to the next karaoke song…"
            if has_more
            else "⏭️ Skipped karaoke song."
        )
        await ctx.reply(msg, allowed_mentions=ui.NONE)
    else:
        await ctx.reply(
            "No active VC karaoke session to skip.", allowed_mentions=ui.NONE
        )
    return True


async def _handle_clear(
    cog: KaraokeHostProtocol,
    ctx: BotContext,
    session_key: int,
    _parts: list[str],
    _low: str,
) -> bool:
    cleared = cog.clear_queue(session_key)
    if cleared:
        await ctx.reply(
            f"🗑️ Cleared **{cleared}** song(s) from the karaoke queue.",
            allowed_mentions=ui.NONE,
        )
    else:
        await ctx.reply("The karaoke queue is already empty.", allowed_mentions=ui.NONE)
    return True


async def _handle_np(
    cog: KaraokeHostProtocol,
    ctx: BotContext,
    session_key: int,
    _parts: list[str],
    _low: str,
) -> bool:
    if ctx.guild is not None and await cog.repost_live_controller(ctx, ctx.guild):
        return True
    await ctx.reply(cog.render_queue_text(session_key), allowed_mentions=ui.NONE)
    return True


async def _handle_replay(
    cog: KaraokeHostProtocol,
    ctx: BotContext,
    _session_key: int,
    _parts: list[str],
    _low: str,
) -> bool:
    if ctx.guild is None:
        await ctx.reply(
            "No live VC karaoke session is running.", allowed_mentions=ui.NONE
        )
        return True
    replayed = await cog.replay_current_live(ctx.guild)
    if replayed is None:
        await ctx.reply(
            "No live VC karaoke session is running.", allowed_mentions=ui.NONE
        )
        return True
    await ctx.reply(
        f"🔁 Restarted **{replayed}** from `0:00`!", allowed_mentions=ui.NONE
    )
    return True


async def _handle_stop(
    cog: KaraokeHostProtocol,
    ctx: BotContext,
    session_key: int,
    _parts: list[str],
    _low: str,
) -> bool:
    if cog.stop_guild(session_key):
        await ctx.reply("⏹️ Karaoke stopped.", allowed_mentions=ui.NONE)
    else:
        await ctx.reply("No karaoke session is running.", allowed_mentions=ui.NONE)
    return True


async def _handle_pause(
    cog: KaraokeHostProtocol,
    ctx: BotContext,
    _session_key: int,
    _parts: list[str],
    low: str,
) -> bool:
    if ctx.guild is None:
        await ctx.reply(
            "No live VC karaoke session is running.", allowed_mentions=ui.NONE
        )
        return True
    notice = await cog.toggle_pause_live(ctx.guild, paused=(low == "pause"))
    if notice is None:
        await ctx.reply(
            "No live VC karaoke session is running.", allowed_mentions=ui.NONE
        )
        return True
    await ctx.reply(notice, allowed_mentions=ui.NONE)
    return True


async def _handle_undo_redo(
    cog: KaraokeHostProtocol,
    ctx: BotContext,
    session_key: int,
    _parts: list[str],
    low: str,
) -> bool:
    state = cog.sessions.get(session_key)
    if state is None or state.doc is None:
        await ctx.reply("No active karaoke session.", allowed_mentions=ui.NONE)
        return True
    ok = state.doc.undo() if low == "undo" else state.doc.redo()
    if not ok:
        await ctx.reply(f"Nothing to {low}.", allowed_mentions=ui.NONE)
        return True
    cog.search_index.upsert_document(state.doc)
    if cog.beam_server is not None:
        cog.beam_server.broadcast_document_patch(
            session_key,
            list(range(len(state.doc.phrases))),
            lyric_offset_sec=state.lyric_offset_sec,
        )
    state.teleprompter_wake.set()
    await ctx.reply(
        f"↩️ Applied `{low}` (doc v{state.doc.version}).",
        allowed_mentions=ui.NONE,
    )
    return True


async def _handle_remove(
    cog: KaraokeHostProtocol,
    ctx: BotContext,
    session_key: int,
    parts: list[str],
    _low: str,
) -> bool:
    if len(parts) != 2:
        return False
    if not parts[1].isdigit():
        await ctx.reply(
            "Usage: `?karaoke remove <number>` (see `?karaoke queue`).",
            allowed_mentions=ui.NONE,
        )
        return True
    removed = cog.remove_queued_track(session_key, int(parts[1]) - 1)
    if removed is None:
        await ctx.reply(
            "That position is not in the karaoke queue.", allowed_mentions=ui.NONE
        )
    else:
        await ctx.reply(
            f"🗑️ Removed **{removed.title}** from the karaoke queue.",
            allowed_mentions=ui.NONE,
        )
    return True


async def _handle_pitch(
    cog: KaraokeHostProtocol,
    ctx: BotContext,
    session_key: int,
    parts: list[str],
    _low: str,
) -> bool:
    if len(parts) != 2:
        return False
    state = cog.sessions.get(session_key)
    if state is None:
        await ctx.reply("No active karaoke session.", allowed_mentions=ui.NONE)
        return True
    try:
        target_semi = clamp_semitones(round(float(parts[1])))
    except ValueError:
        await ctx.reply(
            "Usage: `?karaoke pitch <steps>` "
            "(e.g. `?karaoke pitch -2` for lower or `+2` for higher).",
            allowed_mentions=ui.NONE,
        )
        return True
    if state.mode == "vc" and ctx.guild is not None:
        old_semi = state.pitch_semitones
        await cog.adjust_pitch_live(ctx.guild, target=target_semi)
        notice = (
            format_pitch_change_notice(ctx.author, old_semi, target_semi)
            if target_semi != old_semi
            else f"🎹 Pitch is already **{format_pitch_shift(target_semi)}**."
        )
        await ctx.reply(
            notice,
            allowed_mentions=ui.NONE,
            delete_after=PITCH_NOTICE_DELETE_AFTER,
        )
    else:
        await cog.rerender_text_session(
            session_key,
            pitch_target=target_semi,
            channel=ctx.channel,
            actor=ctx.author,
        )
    return True


async def _handle_sync(
    cog: KaraokeHostProtocol,
    ctx: BotContext,
    session_key: int,
    parts: list[str],
    _low: str,
) -> bool:
    if len(parts) != 2:
        return False
    state = cog.sessions.get(session_key)
    if state is None:
        await ctx.reply("No active karaoke session.", allowed_mentions=ui.NONE)
        return True
    try:
        new_off = max(-15.0, min(15.0, float(parts[1])))
    except ValueError:
        await ctx.reply(
            "Usage: `?karaoke sync <seconds>` "
            "(negative = lyrics earlier, positive = lyrics later).",
            allowed_mentions=ui.NONE,
        )
        return True
    cog.set_lyric_offset(session_key, new_off)
    if state.mode == "text":
        await cog.rerender_text_session(
            session_key, offset_target=new_off, channel=ctx.channel
        )
    else:
        await ctx.reply(
            f"⏱️ Lyrics timing set to **{format_sync_offset(new_off)}**.",
            allowed_mentions=ui.NONE,
        )
    return True


async def _handle_edit(
    cog: KaraokeHostProtocol,
    ctx: BotContext,
    session_key: int,
    parts: list[str],
    _low: str,
) -> bool:
    state = cog.sessions.get(session_key)
    if state is None or state.doc is None:
        await ctx.reply("No active karaoke session.", allowed_mentions=ui.NONE)
        return True
    if len(parts) < 3 or not parts[1].isdigit():
        await ctx.reply(
            "Usage: `?karaoke edit <line#> [--all] <new lyric text>`",
            allowed_mentions=ui.NONE,
        )
        return True
    line_idx = int(parts[1]) - 1
    rest_tokens = parts[2:]
    propagate_fold = bool(
        rest_tokens and rest_tokens[0].casefold() in ("--all", "--fold")
    )
    if propagate_fold:
        rest_tokens = rest_tokens[1:]
    new_text = " ".join(rest_tokens).strip()
    if not new_text:
        await ctx.reply("Provide replacement lyric text.", allowed_mentions=ui.NONE)
        return True
    try:
        patch = state.doc.edit_line(line_idx, new_text, propagate_fold=propagate_fold)
    except IndexError as exc:
        await ctx.reply(f"⚠️ {exc}", allowed_mentions=ui.NONE)
        return True
    cog.search_index.upsert_document(state.doc)
    if cog.beam_server is not None:
        cog.beam_server.broadcast_document_patch(
            session_key, patch.touched_lines, lyric_offset_sec=state.lyric_offset_sec
        )
    state.teleprompter_wake.set()
    ph = state.doc.phrases[line_idx]
    rom_note = f" → *{ph.romaji}*" if ph.romaji else ""
    await ctx.reply(
        f"✏️ {patch.summary}: **{ph.surface}**{rom_note} "
        f"(`{patch.preserved_overrides}` pinned override(s) preserved).",
        allowed_mentions=ui.NONE,
    )
    return True


async def _handle_reading(
    cog: KaraokeHostProtocol,
    ctx: BotContext,
    session_key: int,
    parts: list[str],
    _low: str,
) -> bool:
    state = cog.sessions.get(session_key)
    if state is None or state.doc is None:
        await ctx.reply("No active karaoke session.", allowed_mentions=ui.NONE)
        return True
    if len(parts) < 4 or not parts[1].isdigit():
        await ctx.reply(
            "Usage: `?karaoke reading <line#> <word> <reading> [--only]` "
            "(e.g. `?karaoke reading 1 明日 asu`).",
            allowed_mentions=ui.NONE,
        )
        return True
    line_idx = int(parts[1]) - 1
    token_ref: int | str = int(parts[2]) - 1 if parts[2].isdigit() else parts[2]
    propagate_fold = "--only" not in {p.casefold() for p in parts[4:]}
    try:
        patch = state.doc.override_token_reading(
            line_idx, token_ref, parts[3], propagate_fold=propagate_fold
        )
    except (IndexError, KeyError) as exc:
        await ctx.reply(f"⚠️ {exc}", allowed_mentions=ui.NONE)
        return True
    cog.search_index.upsert_document(state.doc)
    if cog.beam_server is not None:
        cog.beam_server.broadcast_document_patch(
            session_key, patch.touched_lines, lyric_offset_sec=state.lyric_offset_sec
        )
    state.teleprompter_wake.set()
    await ctx.reply(f"📌 {patch.summary}.", allowed_mentions=ui.NONE)
    return True


async def _handle_fold(
    cog: KaraokeHostProtocol,
    ctx: BotContext,
    session_key: int,
    parts: list[str],
    _low: str,
) -> bool:
    state = cog.sessions.get(session_key)
    if state is None or state.doc is None:
        await ctx.reply("No active karaoke session.", allowed_mentions=ui.NONE)
        return True
    if len(parts) >= 2:
        try:
            patch = state.doc.toggle_fold_group(parts[1])
        except KeyError as exc:
            await ctx.reply(f"⚠️ {exc}", allowed_mentions=ui.NONE)
            return True
        if cog.beam_server is not None:
            cog.beam_server.broadcast_document_patch(session_key, patch.touched_lines)
        await ctx.reply(f"🗂️ {patch.summary}.", allowed_mentions=ui.NONE)
        return True
    if not state.doc.fold_groups:
        await ctx.reply(
            "No repeated chorus/refrain fold groups detected in this song.",
            allowed_mentions=ui.NONE,
        )
        return True
    summary_lines = ["🗂️ **Detected repeat fold groups:**"]
    for gid, idxs in state.doc.fold_groups.items():
        first = state.doc.phrases[idxs[0]].surface
        nums = ", ".join(f"#{i + 1}" for i in idxs)
        marker = " (folded)" if gid in state.doc.folded_groups else ""
        summary_lines.append(f"- `{gid}`{marker}: lines {nums} — *{first[:50]}*")
    await ctx.reply("\n".join(summary_lines), allowed_mentions=ui.NONE)
    return True


async def _handle_search(
    cog: KaraokeHostProtocol,
    ctx: BotContext,
    session_key: int,
    parts: list[str],
    _low: str,
) -> bool:
    if len(parts) < 2:
        return False
    q = " ".join(parts[1:]).strip()
    snap = cog.search_coordinator.search_local_immediate(
        f"guild:{session_key}", q, limit=6
    )
    if not snap.hits:
        remote = await cog.hooks.search_lrclib_candidates(
            q, limit=6, search_index=cog.search_index
        )
        if not remote:
            await ctx.reply(
                f"No phonetic or catalog matches for **{q}**.",
                allowed_mentions=ui.NONE,
            )
            return True
        lines_s = [f"🔎 Matches for **{q}**:"]
        for idx, cand in enumerate(remote[:5], start=1):
            lines_s.append(
                f"{idx}. **{cand.display_title}** ({fmt_mmss(cand.duration_sec)})"
            )
        await ctx.reply("\n".join(lines_s), allowed_mentions=ui.NONE)
        return True
    lines_s = [f"⚡ Instant phonetic matches for **{q}** ({snap.elapsed_ms:.1f} ms):"]
    for idx, hit in enumerate(snap.hits[:5], start=1):
        who = f"{hit.track.artist} - " if hit.track.artist else ""
        lines_s.append(f"{idx}. **{who}{hit.track.title}** (`{hit.match_kind}`)")
    await ctx.reply("\n".join(lines_s), allowed_mentions=ui.NONE)
    return True


_EXACT_SUBCMDS: dict[str, SubcmdHandler] = {
    "queue": _handle_queue,
    "q": _handle_queue,
    "list": _handle_queue,
    "skip": _handle_skip,
    "next": _handle_skip,
    "clear": _handle_clear,
    "np": _handle_np,
    "nowplaying": _handle_np,
    "status": _handle_np,
    "replay": _handle_replay,
    "restart": _handle_replay,
    "stop": _handle_stop,
    "end": _handle_stop,
    "off": _handle_stop,
    "pause": _handle_pause,
    "resume": _handle_pause,
    "undo": _handle_undo_redo,
    "redo": _handle_undo_redo,
}

_PREFIX_SUBCMDS: dict[str, SubcmdHandler] = {
    "remove": _handle_remove,
    "rm": _handle_remove,
    "del": _handle_remove,
    "pitch": _handle_pitch,
    "key": _handle_pitch,
    "transpose": _handle_pitch,
    "offset": _handle_sync,
    "sync": _handle_sync,
    "edit": _handle_edit,
    "reading": _handle_reading,
    "romaji": _handle_reading,
    "pin": _handle_reading,
    "fold": _handle_fold,
    "search": _handle_search,
}


async def dispatch_subcommand(
    cog: KaraokeHostProtocol,
    ctx: BotContext,
    session_key: int,
    stripped: str,
) -> bool:
    low = stripped.casefold()
    parts = stripped.split()
    exact_handler = _EXACT_SUBCMDS.get(low)
    if exact_handler is not None:
        return await exact_handler(cog, ctx, session_key, parts, low)
    if not parts:
        return False
    prefix_handler = _PREFIX_SUBCMDS.get(parts[0].casefold())
    if prefix_handler is not None:
        return await prefix_handler(cog, ctx, session_key, parts, low)
    return False
