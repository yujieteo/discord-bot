from __future__ import annotations

import asyncio
import contextlib
from collections import deque
from collections.abc import Sequence

import discord
from discord.ext import commands

from friendbot import bot_players, quip_engine, sfx, ui
from friendbot.gameshow_quip_duel import run_quip_duel_round
from friendbot.gameshow_quip_lash import run_quip_last_lash
from friendbot.gameshow_types import (
    QUIP_LOBBY_SECONDS,
    RECENT_HISTORY_SIZE,
    ShowHost,
)
from friendbot.gameshow_views import QuipLobbyView
from friendbot.message_text import plural
from friendbot.quip_judge import clean_answer


async def _run_quip_lobby(
    host: ShowHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    *,
    host_id: int,
    host_name: str,
    vc_humans: dict[int, str],
    rounds: int,
    initial_bots: Sequence[bot_players.BotContestant],
    intro_line: str,
    intro_task: asyncio.Task[bytes | None],
    all_names: dict[int, str],
    use_super: bool,
) -> list[int]:
    if len(vc_humans) > 1:

        def _pub_lobby(roster_map: dict[int, str]) -> None:
            host.publish_stage(
                guild.id,
                activity="quip",
                phase="lobby",
                title=f"Quiplash Lobby ({plural(rounds, 'round')})",
                subtitle="Click Join or +Bot to enter!",
                payload={"players": list(roster_map.values())},
            )

        lobby = QuipLobbyView(
            host_id=host_id,
            host_name=host_name,
            vc_human_ids=set(vc_humans),
            rounds=rounds,
            timeout=QUIP_LOBBY_SECONDS + 10,
            initial_bots=initial_bots,
            on_update=_pub_lobby,
        )
        _pub_lobby(lobby.all_players())
        lobby_msg = await ctx.send(
            lobby.render_text(), view=lobby, allowed_mentions=ui.NONE
        )
        lobby.message = lobby_msg
        host.track_view(guild.id, lobby, lobby_msg)
        await host.host_say(guild, intro_line, use_super=use_super, prepared=intro_task)
        await host.wait_with_music(guild, QUIP_LOBBY_SECONDS, early_done=lobby.ready)
        lobby.stop()
        host.untrack_view(guild.id, lobby)
        locked_players = lobby.all_players()
        with contextlib.suppress(discord.HTTPException):
            locked_txt = plural(len(locked_players), "player")
            await lobby_msg.edit(
                content=lobby.render_text() + f"\n✅ **Stage locked ({locked_txt})!**",
                view=None,
            )
        all_names.update(locked_players)
        return list(locked_players)
    solo_roster = {host_id: host_name}
    for b in initial_bots:
        solo_roster[b.bot_id] = b.display_name
    host.publish_stage(
        guild.id,
        activity="quip",
        phase="lobby",
        title=f"Quiplash Stage ({plural(rounds, 'round')})",
        subtitle=(
            "Playing vs " + ", ".join(b.name for b in initial_bots)
            if initial_bots
            else "Solo vs Capyslop"
        ),
        payload={"players": list(solo_roster.values())},
    )
    await host.host_say(guild, intro_line, use_super=use_super, prepared=intro_task)
    all_names.update(solo_roster)
    return list(solo_roster)


async def _show_quip_standings(
    host: ShowHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    *,
    scores: dict[int, int],
    all_names: dict[int, str],
    round_num: int,
    rounds: int,
) -> None:
    mid_board = sorted(scores.items(), key=lambda kv: -kv[1])
    lines = [
        f"{i}. **{all_names.get(u, 'Friend')}** — {s:,} pts"
        for i, (u, s) in enumerate(mid_board[:8], start=1)
    ]
    host.publish_stage(
        guild.id,
        activity="quip",
        phase="standings",
        title=f"Standings after Round {round_num}/{rounds}",
        subtitle="Next round coming up!",
        payload={"scores": host.stage_scores(scores, all_names)},
    )
    await ui.show(
        ctx,
        ui.card(
            f"## 📊 Standings after Round {round_num}/{rounds}\n" + "\n".join(lines),
            ui.FRIENDS,
        ),
        reply=False,
    )


async def _show_quip_final_standings(
    host: ShowHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    *,
    scores: dict[int, int],
    all_names: dict[int, str],
    use_super: bool,
) -> None:
    await host.tts.play_sfx(guild, sfx.victory_fanfare())
    final = sorted(scores.items(), key=lambda kv: -kv[1])
    if not final:
        return
    top_score = final[0][1]
    champs = [u for u, s in final if s == top_score]
    champ_names = " and ".join(all_names.get(u, "a mystery capybara") for u in champs)
    board = "\n".join(
        f"{i}. **{all_names.get(u, 'Friend')}** — {s:,} pts"
        for i, (u, s) in enumerate(final[:8], start=1)
    )
    host.publish_stage(
        guild.id,
        activity="quip",
        phase="standings",
        title="🏆 Final Quiplash Standings",
        subtitle=f"Champion: {champ_names}",
        payload={"scores": host.stage_scores(scores, all_names)},
        urgent=True,
    )
    await ui.show(
        ctx,
        ui.card("## 🏆 Final Quiplash Standings\n" + board, ui.FRIENDS),
        reply=False,
    )
    outro = (
        f"It is a tie at the top! Co-champions {champ_names}!"
        if len(champs) > 1
        else f"And our Quiplash champion is {champ_names}! Take a bow!"
    )
    await host.host_say(guild, outro, use_super=use_super)


async def _run_quip_round(
    host: ShowHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    *,
    round_num: int,
    rounds: int,
    players: list[int],
    audience: list[int],
    host_id: int,
    all_names: dict[int, str],
    scores: dict[int, int],
    recent: deque[str],
    previous_pairs: set[frozenset[int]],
    winning_quips: list[str],
    use_super: bool,
    pending: list[asyncio.Task[object]],
) -> None:
    spec = quip_engine.round_spec(round_num, rounds)
    if spec.stage == "duel":
        await run_quip_duel_round(
            host,
            ctx,
            guild,
            spec=spec,
            players=players,
            audience=audience,
            host_id=host_id,
            all_names=all_names,
            scores=scores,
            recent=recent,
            previous_pairs=previous_pairs,
            winning_quips=winning_quips,
            use_super=use_super,
            pending=pending,
        )
    else:
        await run_quip_last_lash(
            host,
            ctx,
            guild,
            spec=spec,
            players=players,
            audience=audience,
            host_id=host_id,
            all_names=all_names,
            scores=scores,
            winning_quips=winning_quips,
            use_super=use_super,
            pending=pending,
        )
    if round_num < rounds and scores:
        await _show_quip_standings(
            host,
            ctx,
            guild,
            scores=scores,
            all_names=all_names,
            round_num=round_num,
            rounds=rounds,
        )


async def run_quip(
    host: ShowHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    rounds: int,
    *,
    use_super: bool,
    bot_count: int | None = None,
) -> None:
    recent = host.recent_quip.setdefault(guild.id, deque(maxlen=RECENT_HISTORY_SIZE))
    host_id = ctx.author.id
    host_name = clean_answer(ctx.author.display_name) or "Host"
    vc_humans = host.vc_human_members(guild)
    all_names: dict[int, str] = {
        **vc_humans,
        host_id: host_name,
        quip_engine.CAPY_ID: "Capyslop",
    }
    scores: dict[int, int] = {}
    previous_pairs: set[frozenset[int]] = set()
    winning_quips: list[str] = []
    pending: list[asyncio.Task[object]] = []
    try:
        initial_bots = bot_players.default_auto_fill_bots(
            max(1, len(vc_humans)), requested_bots=bot_count, rng=host.rng
        )
        intro_line = (
            f"Welcome to Capyslop Live Quiplash! {plural(rounds, 'round')} "
            "of head-to-head comedy with escalating stakes!"
        )
        intro_task = host.prepare_host_say(intro_line, use_super=use_super)
        pending.append(intro_task)
        await host.tts.play_sfx(guild, sfx.intro_fanfare())
        players = await _run_quip_lobby(
            host,
            ctx,
            guild,
            host_id=host_id,
            host_name=host_name,
            vc_humans=vc_humans,
            rounds=rounds,
            initial_bots=initial_bots,
            intro_line=intro_line,
            intro_task=intro_task,
            all_names=all_names,
            use_super=use_super,
        )
        audience = [u for u in vc_humans if u not in set(players)]
        for uid in players:
            scores.setdefault(uid, 0)
        for r in range(1, rounds + 1):
            await _run_quip_round(
                host,
                ctx,
                guild,
                round_num=r,
                rounds=rounds,
                players=players,
                audience=audience,
                host_id=host_id,
                all_names=all_names,
                scores=scores,
                recent=recent,
                previous_pairs=previous_pairs,
                winning_quips=winning_quips,
                use_super=use_super,
                pending=pending,
            )
        await _show_quip_final_standings(
            host, ctx, guild, scores=scores, all_names=all_names, use_super=use_super
        )
    finally:
        await host.cancel_pending(pending)
