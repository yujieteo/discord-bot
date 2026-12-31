from __future__ import annotations

import asyncio
import contextlib
from collections import deque
from collections.abc import Sequence

import discord
from discord.ext import commands

from friendbot import bot_players, party_text, sfx, ui
from friendbot.gameshow_types import RECENT_HISTORY_SIZE, WYR_SECONDS, ShowHost
from friendbot.gameshow_views import ChoiceVoteView
from friendbot.message_text import plural


async def _collect_wyr_bot_takes(
    host: ShowHost,
    bots: Sequence[bot_players.BotContestant],
    bot_tasks: Sequence[asyncio.Task[tuple[int, str]]],
    view: ChoiceVoteView,
) -> list[str]:
    if not bot_tasks:
        return []
    bot_results = await bot_players.gather_with_deadline(
        bot_tasks,
        timeout=2.0,
        fallback_fn=lambda i: (
            host.rng.randrange(2),
            host.rng.choice(bots[i].fallback_wyr_takes),
        ),
    )
    bot_takes: list[str] = []
    for b, (b_pick, b_take) in zip(bots, bot_results, strict=True):
        view.picks[b.bot_id] = b_pick
        view.names[b.bot_id] = b.display_name
        side_tag = "🅰️" if b_pick == 0 else "🅱️"
        bot_takes.append(f"{b.display_name} ({side_tag}): {b_take}")
    return bot_takes


async def _present_wyr_results(
    host: ShowHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    *,
    round_num: int,
    rounds: int,
    opt_a: str,
    opt_b: str,
    view: ChoiceVoteView,
    bot_takes: Sequence[str],
    use_super: bool,
    pending: list[asyncio.Task[object]],
) -> None:
    side_a = [view.names[u] for u, p in view.picks.items() if p == 0]
    side_b = [view.names[u] for u, p in view.picks.items() if p == 1]
    banter = await host.banter(
        f"Would you rather '{opt_a}' ({len(side_a)} votes) or "
        f"'{opt_b}' ({len(side_b)} votes). Roast the vote split!",
        host.rng.choice(party_text.WYR_LINES),
        use_super=use_super,
    )
    banter_line = f"{len(side_a)} picked A, {len(side_b)} picked B! {banter}"
    banter_task = host.prepare_host_say(banter_line, use_super=use_super)
    pending.append(banter_task)
    host.publish_stage(
        guild.id,
        activity="wyr",
        phase="results",
        title=f"Would You Rather — Round {round_num}/{rounds} Split",
        subtitle=f"A: {len(side_a)} vs B: {len(side_b)}",
        payload={
            "opt_a": opt_a,
            "opt_b": opt_b,
            "count_a": len(side_a),
            "count_b": len(side_b),
            "bot_takes": list(bot_takes),
            "banter": banter,
        },
        urgent=True,
    )
    takes_block = "\n" + "\n".join(f"- {t}" for t in bot_takes) if bot_takes else ""
    result = (
        f"🅰️ **{opt_a}** — {len(side_a)}: {', '.join(side_a) or 'no one'}\n"
        f"🅱️ **{opt_b}** — {len(side_b)}: {', '.join(side_b) or 'no one'}"
        f"{takes_block}\n\n🦫 {banter}"
    )
    await ui.show(ctx, ui.card(result, ui.FRIENDS), reply=False)
    await host.tts.play_sfx(guild, sfx.correct_chime())
    await host.host_say(guild, banter_line, use_super=use_super, prepared=banter_task)


async def _run_wyr_round(
    host: ShowHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    *,
    round_num: int,
    rounds: int,
    pool: Sequence[tuple[str, str]],
    vc_humans: dict[int, str],
    bots: Sequence[bot_players.BotContestant],
    next_q_task: asyncio.Task[bytes | None],
    use_super: bool,
    pending: list[asyncio.Task[object]],
) -> asyncio.Task[bytes | None]:
    opt_a, opt_b = pool[(round_num - 1) % len(pool)]
    view = ChoiceVoteView(
        (f"A: {opt_a}", f"B: {opt_b}"),
        timeout=WYR_SECONDS + 15,
        expected_voters=frozenset(vc_humans),
    )
    body = (
        f"## 🤔 Would You Rather — Round {round_num}/{rounds}\n"
        f"🅰️ **{opt_a}**\n"
        f"🅱️ **{opt_b}**\n"
        f"-# Vote within {int(WYR_SECONDS)} seconds!"
    )
    msg = await ctx.send(body, view=view, allowed_mentions=ui.NONE)
    view.message = msg
    host.track_view(guild.id, view, msg)
    host.publish_stage(
        guild.id,
        activity="wyr",
        phase="voting",
        title=f"Would You Rather — Round {round_num}/{rounds}",
        subtitle="Pick A or B!",
        payload={"opt_a": opt_a, "opt_b": opt_b},
    )
    bot_tasks = [
        asyncio.create_task(
            bot_players.choose_wyr(
                b, opt_a, opt_b, ask=host.ask, use_super=use_super, rng=host.rng
            )
        )
        for b in bots
    ]
    pending.extend(bot_tasks)
    q_line = f"Round {round_num}! Would you rather {opt_a}, or {opt_b}?"
    await host.host_say(guild, q_line, use_super=use_super, prepared=next_q_task)
    upcoming_task = next_q_task
    if round_num < rounds:
        next_a, next_b = pool[round_num % len(pool)]
        upcoming_task = host.prepare_host_say(
            f"Round {round_num + 1}! Would you rather {next_a}, or {next_b}?",
            use_super=use_super,
        )
        pending.append(upcoming_task)
    await host.wait_with_music(
        guild, WYR_SECONDS, early_done=view.all_voted if vc_humans else None
    )
    view.stop()
    host.untrack_view(guild.id, view)
    with contextlib.suppress(discord.HTTPException):
        await msg.edit(view=None)
    bot_takes = await _collect_wyr_bot_takes(host, bots, bot_tasks, view)
    await _present_wyr_results(
        host,
        ctx,
        guild,
        round_num=round_num,
        rounds=rounds,
        opt_a=opt_a,
        opt_b=opt_b,
        view=view,
        bot_takes=bot_takes,
        use_super=use_super,
        pending=pending,
    )
    return upcoming_task


async def run_wyr(
    host: ShowHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    rounds: int,
    *,
    use_super: bool,
    bot_count: int | None = None,
) -> None:
    vc_humans = host.vc_human_members(guild)
    bots = (
        bot_players.pick_bots(bot_count, rng=host.rng)
        if bot_count is not None
        else (bot_players.pick_bots(2, rng=host.rng) if len(vc_humans) <= 1 else [])
    )
    recent = host.recent_wyr.setdefault(guild.id, deque(maxlen=RECENT_HISTORY_SIZE))
    fresh = [pair for pair in party_text.WYR_QUESTIONS if pair not in recent]
    pool = fresh if len(fresh) >= rounds else list(party_text.WYR_QUESTIONS)
    host.rng.shuffle(pool)
    pending: list[asyncio.Task[object]] = []
    try:
        first_a, first_b = pool[0]
        recent.extend(pool[:rounds])
        next_q_task = host.prepare_host_say(
            f"Round 1! Would you rather {first_a}, or {first_b}?",
            use_super=use_super,
        )
        pending.append(next_q_task)
        host.publish_stage(
            guild.id,
            activity="wyr",
            phase="intro",
            title="Capyslop Would You Rather",
            subtitle=f"{plural(rounds, 'round')} of impossible choices",
            payload={},
        )
        await host.tts.play_sfx(guild, sfx.intro_fanfare())
        await host.host_say(
            guild,
            f"Welcome to Capyslop Live Would You Rather! "
            f"{plural(rounds, 'round')} of impossible choices!",
            use_super=use_super,
        )
        for r in range(1, rounds + 1):
            next_q_task = await _run_wyr_round(
                host,
                ctx,
                guild,
                round_num=r,
                rounds=rounds,
                pool=pool,
                vc_humans=vc_humans,
                bots=bots,
                next_q_task=next_q_task,
                use_super=use_super,
                pending=pending,
            )
        await host.tts.play_sfx(guild, sfx.victory_fanfare())
        await host.host_say(
            guild,
            "That concludes Would You Rather! My knees need the hot spring now.",
            use_super=use_super,
        )
    finally:
        await host.cancel_pending(pending)
