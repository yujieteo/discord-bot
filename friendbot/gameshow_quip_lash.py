from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Sequence
from dataclasses import dataclass

import discord
from discord.ext import commands

from friendbot import bot_players, quip_engine, quip_text, sfx, ui
from friendbot.gameshow_types import (
    QUIP_LAST_LASH_SECONDS,
    QUIP_LAST_LASH_VOTE_SECONDS,
    ShowHost,
)
from friendbot.gameshow_views import QuipSubmitView
from friendbot.gameshow_vote_views import QuipLastLashVoteView


@dataclass(slots=True)
class _LastLashCtx:
    host: ShowHost
    ctx: commands.Context[commands.Bot]
    guild: discord.Guild
    spec: quip_engine.RoundSpec
    prompt: str
    players: list[int]
    audience: list[int]
    host_id: int
    all_names: dict[int, str]
    scores: dict[int, int]
    use_super: bool
    pending: list[asyncio.Task[object]]
    active_bots: list[bot_players.BotContestant]


async def _merge_last_lash_bot_answers(
    lc: _LastLashCtx,
    answers: dict[int, str],
    bot_answer_tasks: Sequence[asyncio.Task[str]],
) -> None:
    if not bot_answer_tasks:
        return
    bot_answers = await bot_players.gather_with_deadline(
        bot_answer_tasks,
        timeout=2.5,
        fallback_fn=lambda i: lc.host.rng.choice(lc.active_bots[i].fallback_quips),
    )
    for b, ans in zip(lc.active_bots, bot_answers, strict=True):
        answers[b.bot_id] = ans
        lc.all_names[b.bot_id] = b.display_name


async def _collect_last_lash_answers(lc: _LastLashCtx) -> dict[int, str]:
    human_assignments = {
        uid: [(0, lc.prompt)] for uid in lc.players if not bot_players.is_bot_id(uid)
    }
    bot_answer_tasks: list[asyncio.Task[str]] = [
        asyncio.create_task(
            bot_players.write_quip_answer(
                b, lc.prompt, ask=lc.host.ask, use_super=lc.use_super, rng=lc.host.rng
            )
        )
        for b in lc.active_bots
    ]
    lc.pending.extend(bot_answer_tasks)
    header = f"## ⚡ Round {lc.spec.round_num}/{lc.spec.total_rounds} — {lc.spec.label}"
    submit_view = QuipSubmitView(
        assignments=human_assignments,
        host_id=lc.host_id,
        header=header,
        seconds=QUIP_LAST_LASH_SECONDS,
        shared_prompt=lc.prompt,
        timeout=QUIP_LAST_LASH_SECONDS + 15,
    )
    lc.host.publish_stage(
        lc.guild.id,
        activity="quip",
        phase="submitting",
        title="⚡ THE LAST LASH — 3x Finale!",
        subtitle="Everyone answers the same final prompt!",
        payload={
            "prompt": lc.prompt,
            "progress": "Lock in your final quip…",
            "scores": lc.host.stage_scores(lc.scores, lc.all_names),
        },
        urgent=True,
    )
    intro_line = (
        "It is time for THE LAST LASH! Triple stakes, everyone answers the same "
        f"final prompt, and awards Gold, Silver, and Bronze medals! {lc.prompt}"
    )
    intro_task = lc.host.prepare_host_say(intro_line, use_super=lc.use_super)
    lc.pending.append(intro_task)
    submit_msg = await lc.ctx.send(
        submit_view.render_text(), view=submit_view, allowed_mentions=ui.NONE
    )
    submit_view.message = submit_msg
    lc.host.track_view(lc.guild.id, submit_view, submit_msg)
    await lc.host.host_say(
        lc.guild, intro_line, use_super=lc.use_super, prepared=intro_task
    )
    if human_assignments:
        await lc.host.wait_with_music(
            lc.guild, QUIP_LAST_LASH_SECONDS, early_done=submit_view.early_done
        )
    submit_view.closed = True
    submit_view.stop()
    lc.host.untrack_view(lc.guild.id, submit_view)
    with contextlib.suppress(discord.HTTPException):
        await submit_msg.edit(
            content=submit_view.render_text() + "\n🔒 **Final answers locked!**",
            view=None,
        )
    lc.all_names.update(submit_view.names)
    lc.all_names.setdefault(quip_engine.CAPY_ID, "Capyslop")
    answers: dict[int, str] = {
        uid: ans for (_, uid), ans in submit_view.answers.items()
    }
    await _merge_last_lash_bot_answers(lc, answers, bot_answer_tasks)
    return answers


def _partition_last_lash_jinx(
    host: ShowHost, answers: dict[int, str]
) -> tuple[list[int], set[int]]:
    by_norm: dict[str, list[int]] = {}
    for uid, ans in answers.items():
        norm = quip_engine.normalize_for_jinx(ans)
        if norm:
            by_norm.setdefault(norm, []).append(uid)
    jinx_uids = {u for uids in by_norm.values() if len(uids) >= 2 for u in uids}
    order = [u for u in answers if u not in jinx_uids]
    host.rng.shuffle(order)
    return order, jinx_uids


async def _reveal_last_lash_beats(
    lc: _LastLashCtx,
    order: Sequence[int],
    answers: dict[int, str],
    jinx_uids: set[int],
) -> tuple[discord.Message, str, list[dict[str, str]]]:
    header_lines = [
        "## ⚡ THE LAST LASH — Vote with 🥇 🥈 🥉 Medals!",
        f"**{lc.prompt}**",
    ]
    if jinx_uids:
        header_lines.append("-# ⚡ Duplicate Jinx answers were eliminated (0 pts)!")
    beats = [
        (f"Answer number {i}: {answers[u]}", f"**{i}.** {answers[u]}")
        for i, u in enumerate(order, start=1)
    ]
    stage_items = [
        {"tag": f"#{i}", "text": answers[u]} for i, u in enumerate(order, start=1)
    ]
    lc.host.publish_stage(
        lc.guild.id,
        activity="quip",
        phase="revealing",
        title="⚡ THE LAST LASH — Reading Answers",
        subtitle="Listen up — Capy is reading!",
        payload={
            "prompt": lc.prompt,
            "revealed": [],
            "scores": lc.host.stage_scores(lc.scores, lc.all_names),
        },
        urgent=True,
    )

    def _on_ll_beat(beat_idx: int) -> None:
        lc.host.publish_stage(
            lc.guild.id,
            activity="quip",
            phase="revealing",
            title="⚡ THE LAST LASH — Reading Answers",
            subtitle="Listen up — Capy is reading!",
            payload={
                "prompt": lc.prompt,
                "revealed": stage_items[: beat_idx + 1],
                "scores": lc.host.stage_scores(lc.scores, lc.all_names),
            },
            urgent=True,
        )

    vote_msg, revealed_content = await lc.host.reveal_beats(
        lc.ctx,
        lc.guild,
        header_lines=header_lines,
        beats=beats,
        use_super=lc.use_super,
        pending=lc.pending,
        on_beat_reveal=_on_ll_beat,
    )
    return vote_msg, revealed_content, stage_items


async def _collect_last_lash_ballots(
    lc: _LastLashCtx,
    order: Sequence[int],
    answers: dict[int, str],
    vote_msg: discord.Message,
    revealed_content: str,
    stage_items: Sequence[dict[str, str]],
) -> dict[int, list[int]]:
    expected_human_voters = frozenset(
        u
        for u in lc.players
        if not bot_players.is_bot_id(u)
        and sum(1 for target in order if target != u) > 0
    )
    bot_ballot_tasks = [
        asyncio.create_task(
            bot_players.vote_last_lash_blind(
                b,
                lc.prompt,
                {u: answers[u] for u in order},
                ask=lc.host.ask,
                rng=lc.host.rng,
            )
        )
        for b in lc.active_bots
    ]
    lc.pending.extend(bot_ballot_tasks)
    vote_view = QuipLastLashVoteView(
        order,
        answers,
        expected_voters=expected_human_voters,
        base_content=revealed_content,
        timeout=QUIP_LAST_LASH_VOTE_SECONDS + 10,
    )
    vote_view.message = vote_msg
    lc.host.track_view(lc.guild.id, vote_view, vote_msg)
    with contextlib.suppress(discord.HTTPException):
        await vote_msg.edit(content=vote_view.render_text(), view=vote_view)
    lc.host.publish_stage(
        lc.guild.id,
        activity="quip",
        phase="voting",
        title="⚡ THE LAST LASH — Award 🥇 🥈 🥉 Medals!",
        subtitle="Pick your top 3!",
        payload={
            "prompt": lc.prompt,
            "revealed": list(stage_items),
            "scores": lc.host.stage_scores(lc.scores, lc.all_names),
        },
        urgent=True,
    )
    if expected_human_voters or lc.audience:
        await lc.host.wait_with_music(
            lc.guild, QUIP_LAST_LASH_VOTE_SECONDS, early_done=vote_view.all_voted
        )
    vote_view.stop()
    lc.host.untrack_view(lc.guild.id, vote_view)
    with contextlib.suppress(discord.HTTPException):
        await vote_msg.edit(view=None)
    all_ballots: dict[int, list[int]] = dict(vote_view.ballots)
    if bot_ballot_tasks:
        bot_ballots = await bot_players.gather_with_deadline(
            bot_ballot_tasks,
            timeout=2.0,
            fallback_fn=lambda i: [u for u in order if u != lc.active_bots[i].bot_id][
                :3
            ],
        )
        for b, ballot in zip(lc.active_bots, bot_ballots, strict=True):
            if ballot:
                all_ballots[b.bot_id] = ballot
    return all_ballots


def _format_last_lash_rows(
    outcome: quip_engine.LastLashOutcome, all_names: dict[int, str]
) -> tuple[list[str], list[dict[str, object]]]:
    rows: list[str] = []
    stage_rows: list[dict[str, object]] = []
    for idx, entry in enumerate(outcome.entries, start=1):
        author_name = all_names.get(entry.author_id, "Friend")
        if entry.is_jinx:
            rows.append(f'⚡ "{entry.answer}" — **{author_name}** *(JINX! +0 pts)*')
            continue
        medals = "".join(
            [
                "🥇" * entry.gold_count,
                "🥈" * entry.silver_count,
                "🥉" * entry.bronze_count,
            ]
        )
        sweep_tag = " ⚡ **GOLD SWEEP!**" if entry.is_gold_sweep else ""
        rows.append(
            f'**{idx}.** "{entry.answer}" — **{author_name}** '
            f"{medals} • **+{entry.points} pts**{sweep_tag}"
        )
        stage_rows.append(
            {
                "tag": f"#{idx} {medals}".strip(),
                "text": entry.answer,
                "author": author_name,
                "points": entry.points,
            }
        )
    return rows, stage_rows


async def _present_last_lash_results(
    lc: _LastLashCtx,
    answers: dict[int, str],
    outcome: quip_engine.LastLashOutcome,
    judge_reason: str,
    vote_msg: discord.Message,
) -> None:
    rows, stage_rows = _format_last_lash_rows(outcome, lc.all_names)
    if outcome.winner_ids:
        top_ans = answers[outcome.winner_ids[0]]
        top_names = " & ".join(
            lc.all_names.get(u, "Friend") for u in outcome.winner_ids
        )
        comment = judge_reason or await lc.host.banter(
            f"The Last Lash winning answer to '{lc.prompt}' was '{top_ans}'. React!",
            lc.host.rng.choice(quip_text.QUIP_LINES),
            use_super=lc.use_super,
        )
        win_line = f"The Last Lash winner is {top_names} with: {top_ans}! {comment}"
    else:
        comment = lc.host.rng.choice(quip_text.QUIP_LINES)
        win_line = f"That wraps up The Last Lash! {comment}"
    win_task = lc.host.prepare_host_say(win_line, use_super=lc.use_super)
    lc.pending.append(win_task)
    lc.host.publish_stage(
        lc.guild.id,
        activity="quip",
        phase="results",
        title="🏆 The Last Lash Results",
        subtitle=comment,
        payload={
            "prompt": lc.prompt,
            "revealed": stage_rows,
            "scores": lc.host.stage_scores(lc.scores, lc.all_names),
        },
        urgent=True,
    )
    with contextlib.suppress(discord.HTTPException):
        await vote_msg.edit(
            content=(
                f"## 🏆 The Last Lash Results\n"
                f"**{lc.prompt}**\n\n" + "\n".join(rows) + f"\n\n🦫 {comment}"
            ),
            view=None,
        )
    await lc.host.tts.play_sfx(lc.guild, sfx.correct_chime())
    await lc.host.host_say(
        lc.guild, win_line, use_super=lc.use_super, prepared=win_task
    )


async def _prepare_last_lash_order(
    lc: _LastLashCtx, answers: dict[int, str]
) -> tuple[list[int], set[int]] | None:
    if not answers:
        await ui.show(
            lc.ctx,
            ui.card("🎭 Nobody answered The Last Lash!", ui.FRIENDS),
            reply=False,
        )
        return None
    if len(answers) == 1:
        solo_ans = next(iter(answers.values()))
        answers[quip_engine.CAPY_ID] = await lc.host.rival_answer(
            lc.prompt, avoid={solo_ans}, use_super=lc.use_super
        )
    order, jinx_uids = _partition_last_lash_jinx(lc.host, answers)
    if order:
        return order, jinx_uids
    jinx_line = lc.host.rng.choice(quip_text.JINX_LINES)
    await ui.show(
        lc.ctx,
        ui.card(
            f"## ⚡ MASSIVE LAST LASH JINX!\n**{lc.prompt}**\n\n🦫 {jinx_line}",
            ui.FRIENDS,
        ),
        reply=False,
    )
    await lc.host.tts.play_sfx(lc.guild, sfx.wrong_buzzer())
    await lc.host.host_say(lc.guild, jinx_line, use_super=lc.use_super)
    return None


async def run_quip_last_lash(
    host: ShowHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    *,
    spec: quip_engine.RoundSpec,
    players: list[int],
    audience: list[int],
    host_id: int,
    all_names: dict[int, str],
    scores: dict[int, int],
    winning_quips: list[str],
    use_super: bool,
    pending: list[asyncio.Task[object]],
) -> None:
    prompt = quip_engine.build_callback_prompt(
        winning_quips,
        quip_text.LAST_LASH_CALLBACK_TEMPLATES,
        quip_text.LAST_LASH_FALLBACK_PROMPTS,
        host.rng,
    )
    lc = _LastLashCtx(
        host=host,
        ctx=ctx,
        guild=guild,
        spec=spec,
        prompt=prompt,
        players=players,
        audience=audience,
        host_id=host_id,
        all_names=all_names,
        scores=scores,
        use_super=use_super,
        pending=pending,
        active_bots=[
            b for u in players if (b := bot_players.bot_for_id(u)) is not None
        ],
    )
    answers = await _collect_last_lash_answers(lc)
    prepared = await _prepare_last_lash_order(lc, answers)
    if prepared is None:
        return
    order, jinx_uids = prepared
    vote_msg, revealed_content, stage_items = await _reveal_last_lash_beats(
        lc, order, answers, jinx_uids
    )
    all_ballots = await _collect_last_lash_ballots(
        lc, order, answers, vote_msg, revealed_content, stage_items
    )
    judge_winner: int | None = None
    judge_reason = ""
    if not all_ballots:
        win_idx, judge_reason = await host.judge_choose(
            prompt, [answers[u] for u in order]
        )
        judge_winner = order[win_idx]
    outcome = quip_engine.score_last_lash(
        prompt, answers, all_ballots, judge_winner=judge_winner
    )
    for uid, pts in outcome.points_by_author.items():
        if uid != quip_engine.CAPY_ID:
            scores[uid] = scores.get(uid, 0) + pts
    await _present_last_lash_results(lc, answers, outcome, judge_reason, vote_msg)
