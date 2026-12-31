from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Sequence

import discord
from discord.ext import commands

from friendbot import bot_players, priorities_engine, priorities_ui, sfx, ui
from friendbot.gameshow_priorities_round import (
    priorities_stage_payload,
    run_priorities_round,
)
from friendbot.gameshow_types import (
    PRIORITIES_LOBBY_SECONDS,
    PRIORITIES_MAX_ROUNDS,
    PRIORITIES_REVEAL_BEAT_SECONDS,
    ShowHost,
)
from friendbot.quip_judge import clean_answer

__all__ = [
    "priorities_stage_payload",
    "run_priorities",
    "run_priorities_round",
]


def _initial_priorities_bots(
    host: ShowHost, initial_humans: dict[int, str], bot_count: int | None
) -> list[bot_players.BotContestant]:
    if bot_count is not None:
        return bot_players.pick_bots(bot_count, rng=host.rng)
    if len(initial_humans) == 1:
        return bot_players.pick_bots(2, rng=host.rng)
    return []


async def _run_priorities_lobby(
    host: ShowHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    *,
    host_id: int,
    host_name: str,
    initial_humans: dict[int, str],
    initial_bots: Sequence[bot_players.BotContestant],
    bot_count: int | None,
    intro_line: str,
    intro_task: asyncio.Task[bytes | None],
    use_super: bool,
) -> tuple[dict[int, str], list[bot_players.BotContestant]]:
    if len(initial_humans) > 1 or bot_count is not None:

        def _pub_lobby(roster_map: dict[int, str]) -> None:
            host.publish_stage(
                guild.id,
                activity="priorities",
                phase="lobby",
                title="🎴 Priorities Lobby",
                subtitle="Join the team or add bot Rankers!",
                payload={"players": list(roster_map.values())},
            )

        lobby = priorities_ui.PrioritiesLobbyView(
            host_id=host_id,
            host_name=host_name,
            initial_humans=initial_humans,
            initial_bots=initial_bots,
            timeout=PRIORITIES_LOBBY_SECONDS + 10.0,
            on_update=_pub_lobby,
        )
        _pub_lobby(lobby.all_players())
        lobby_msg = await ctx.send(
            lobby.render_text(), view=lobby, allowed_mentions=ui.NONE
        )
        lobby.message = lobby_msg
        host.track_view(guild.id, lobby, lobby_msg)
        await host.host_say(guild, intro_line, use_super=use_super, prepared=intro_task)
        await host.wait_with_music(
            guild, PRIORITIES_LOBBY_SECONDS, early_done=lobby.ready
        )
        lobby.closed = True
        lobby.stop()
        host.untrack_view(guild.id, lobby)
        humans = dict(lobby.humans)
        bots = list(lobby.bots)
        if len(humans) == 1 and not bots:
            bots = list(bot_players.pick_bots(2, rng=host.rng))
        with contextlib.suppress(discord.HTTPException):
            locked_names = ", ".join(
                f"**{n}**" for n in [*humans.values(), *(b.display_name for b in bots)]
            )
            await lobby_msg.edit(
                content=f"## 🎴 Priorities Locked In!\nTeam: {locked_names}",
                view=None,
            )
        return humans, bots
    humans = dict(initial_humans)
    bots = list(initial_bots) or list(bot_players.pick_bots(2, rng=host.rng))
    host.publish_stage(
        guild.id,
        activity="priorities",
        phase="lobby",
        title="🎴 Priorities Stage",
        subtitle="Solo vs Capyslop with bot Rankers!",
        payload={"players": [*humans.values(), *(b.display_name for b in bots)]},
    )
    await host.host_say(guild, intro_line, use_super=use_super, prepared=intro_task)
    return humans, bots


async def run_priorities(
    host: ShowHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    *,
    use_super: bool,
    bot_count: int | None = None,
    reveal_beat_seconds: float = PRIORITIES_REVEAL_BEAT_SECONDS,
) -> None:
    host_id = ctx.author.id
    host_name = clean_answer(ctx.author.display_name) or "Host"
    initial_humans: dict[int, str] = {
        **host.vc_human_members(guild),
        host_id: host_name,
    }
    initial_bots = _initial_priorities_bots(host, initial_humans, bot_count)
    pending: list[asyncio.Task[object]] = []
    try:
        intro_line = (
            "Welcome to Capyslop Live Priorities! "
            "It is all of you versus me — first to spell "
            "P, R, I, O, R, I, T, I, E, S wins! "
            "Every card you rank right goes to your pile. "
            "Every card you miss goes straight to mine!"
        )
        intro_task = host.prepare_host_say(
            intro_line, use_super=use_super, guild_id=guild.id
        )
        pending.append(intro_task)
        await host.tts.play_sfx(guild, sfx.intro_fanfare())
        humans, bots = await _run_priorities_lobby(
            host,
            ctx,
            guild,
            host_id=host_id,
            host_name=host_name,
            initial_humans=initial_humans,
            initial_bots=initial_bots,
            bot_count=bot_count,
            intro_line=intro_line,
            intro_task=intro_task,
            use_super=use_super,
        )
        names = {**humans, **{b.bot_id: b.display_name for b in bots}}
        bots_by_id = {b.bot_id: b for b in bots}
        roster = [*humans.keys(), *(b.bot_id for b in bots)]
        state = priorities_engine.create_game(
            roster, human_ids=humans.keys(), rng=host.rng
        )
        for _ in range(PRIORITIES_MAX_ROUNDS):
            if state.phase == priorities_engine.PrioritiesPhase.ENDED:
                break
            state = priorities_engine.start_next_round(state, host.rng)
            next_state = await run_priorities_round(
                host,
                ctx,
                guild,
                state=state,
                host_id=host_id,
                names=names,
                bots_by_id=bots_by_id,
                use_super=use_super,
                pending=pending,
                reveal_beat_seconds=reveal_beat_seconds,
            )
            if next_state is None:
                return
            state = next_state
            if state.winner is not None:
                return
        await host.host_say(
            guild,
            "That hits the round cap for tonight — rematch anytime!",
            use_super=use_super,
        )
    finally:
        await host.cancel_pending(pending)
