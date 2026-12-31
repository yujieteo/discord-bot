from __future__ import annotations

import asyncio
import contextlib
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import discord
from discord.ext import commands

from friendbot import bot_players, quip_engine, quip_text, sfx, ui
from friendbot.gameshow_types import (
    QUIP_ANSWER_SECONDS,
    QUIP_VOTE_SECONDS,
    ShowHost,
    duel_spoken_winner,
    duel_winner_label,
    vote_bar,
)
from friendbot.gameshow_views import QuipSubmitView
from friendbot.gameshow_vote_views import QuipVoteView
from friendbot.speculate import default_governor


@dataclass(slots=True)
class _DuelRoundCtx:
    host: ShowHost
    ctx: commands.Context[commands.Bot]
    guild: discord.Guild
    spec: quip_engine.RoundSpec
    players: list[int]
    audience: list[int]
    host_id: int
    all_names: dict[int, str]
    scores: dict[int, int]
    winning_quips: list[str]
    use_super: bool
    pending: list[asyncio.Task[object]]
    human_player_set: frozenset[int]
    active_bots: list[bot_players.BotContestant]


def _spawn_duel_bot_answers(
    rc: _DuelRoundCtx,
    bot_slots: Sequence[tuple[int, bot_players.BotContestant, str]],
) -> list[asyncio.Task[str]]:
    quip_scope = f"gameshow:quip:{rc.guild.id}:{rc.spec.round_num}"
    quip_resource = "gemini" if rc.use_super else "llama_cpp"
    gov = default_governor()

    def _spawn(
        idx: int, bot: bot_players.BotContestant, prompt: str
    ) -> asyncio.Task[str]:
        fallback_quip = rc.host.rng.choice(bot.fallback_quips)
        handle = gov.submit(
            "gameshow.bot_quips",
            f"{quip_scope}:{bot.bot_id}:{idx}",
            lambda b=bot, p=prompt: bot_players.write_quip_answer(
                b, p, ask=rc.host.ask, use_super=rc.use_super, rng=rc.host.rng
            ),
            scope=quip_scope,
            resource=quip_resource,
            ttl_s=QUIP_ANSWER_SECONDS + 30.0,
        )

        async def _consume_quip() -> str:
            if handle is None:
                return fallback_quip
            try:
                got = await gov.consume(
                    handle.key, scope=handle.scope, expected_epoch=handle.epoch
                )
                if isinstance(got, str) and got.strip():
                    return got
            except asyncio.CancelledError:
                gov.invalidate_key(handle.key)
                raise
            return fallback_quip

        return asyncio.create_task(_consume_quip())

    return [_spawn(i, bot, prompt) for i, (_, bot, prompt) in enumerate(bot_slots)]


async def _collect_duel_submissions(
    rc: _DuelRoundCtx,
    human_assignments: dict[int, list[tuple[int, str]]],
    bot_slots: Sequence[tuple[int, bot_players.BotContestant, str]],
) -> QuipSubmitView:
    bot_answer_tasks = _spawn_duel_bot_answers(rc, bot_slots)
    rc.pending.extend(bot_answer_tasks)
    spec = rc.spec
    header = (
        f"## 🎭 Live Quiplash — Round {spec.round_num}/{spec.total_rounds} "
        f"({spec.label})"
    )
    submit_view = QuipSubmitView(
        assignments=human_assignments,
        host_id=rc.host_id,
        header=header,
        seconds=QUIP_ANSWER_SECONDS,
        timeout=QUIP_ANSWER_SECONDS + 15,
    )
    rc.host.publish_stage(
        rc.guild.id,
        activity="quip",
        phase="submitting",
        title=f"Quiplash — Round {spec.round_num}/{spec.total_rounds}",
        subtitle=spec.label,
        payload={
            "progress": "Players are writing their secret quips…",
            "scores": rc.host.stage_scores(rc.scores, rc.all_names),
        },
    )
    intro_line = (
        f"Round {spec.round_num}, {spec.label}! "
        "Check your secret prompts and lock in your sharpest punchlines!"
    )
    intro_task = rc.host.prepare_host_say(intro_line, use_super=rc.use_super)
    rc.pending.append(intro_task)
    submit_msg = await rc.ctx.send(
        submit_view.render_text(), view=submit_view, allowed_mentions=ui.NONE
    )
    submit_view.message = submit_msg
    rc.host.track_view(rc.guild.id, submit_view, submit_msg)
    await rc.host.host_say(
        rc.guild, intro_line, use_super=rc.use_super, prepared=intro_task
    )
    if human_assignments:
        await rc.host.wait_with_music(
            rc.guild, QUIP_ANSWER_SECONDS, early_done=submit_view.early_done
        )
    submit_view.closed = True
    submit_view.stop()
    rc.host.untrack_view(rc.guild.id, submit_view)
    with contextlib.suppress(discord.HTTPException):
        await submit_msg.edit(
            content=submit_view.render_text() + "\n🔒 **Answers locked!**",
            view=None,
        )
    if bot_answer_tasks:
        bot_answers = await bot_players.gather_with_deadline(
            bot_answer_tasks,
            timeout=2.5,
            fallback_fn=lambda i: rc.host.rng.choice(bot_slots[i][1].fallback_quips),
        )
        for (mid, bot, _), ans in zip(bot_slots, bot_answers, strict=True):
            submit_view.answers[(mid, bot.bot_id)] = ans
            rc.all_names[bot.bot_id] = bot.display_name
    rc.all_names.update(submit_view.names)
    rc.all_names.setdefault(quip_engine.CAPY_ID, "Capyslop")
    return submit_view


async def _resolve_matchup_answers(
    rc: _DuelRoundCtx,
    matchup: quip_engine.DuelMatchup,
    raw_a: str,
    raw_b: str,
) -> tuple[str, str, set[int]]:
    pinch_hits: set[int] = set()
    ans_a, ans_b = raw_a, raw_b
    if not ans_a:
        ans_a = await rc.host.rival_answer(
            matchup.prompt, avoid={ans_b}, use_super=rc.use_super
        )
        if matchup.author_a != quip_engine.CAPY_ID:
            pinch_hits.add(matchup.author_a)
    if not ans_b:
        ans_b = await rc.host.rival_answer(
            matchup.prompt, avoid={ans_a}, use_super=rc.use_super
        )
        if matchup.author_b != quip_engine.CAPY_ID:
            pinch_hits.add(matchup.author_b)
    return ans_a, ans_b, pinch_hits


async def _handle_duel_jinx(
    rc: _DuelRoundCtx,
    idx: int,
    total_matchups: int,
    matchup: quip_engine.DuelMatchup,
    ans_a: str,
) -> None:
    jinx_line = rc.host.rng.choice(quip_text.JINX_LINES)
    rc.host.publish_stage(
        rc.guild.id,
        activity="quip",
        phase="jinx",
        title=f"⚡ JINX! — Matchup {idx}/{total_matchups}",
        subtitle=rc.spec.label,
        payload={
            "prompt": matchup.prompt,
            "banner": f'Both players wrote "{ans_a}" — 0 pts!',
            "scores": rc.host.stage_scores(rc.scores, rc.all_names),
        },
        urgent=True,
    )
    jinx_spoken = f"Matchup {idx}! Both players wrote {ans_a}! {jinx_line}"
    jinx_task = rc.host.prepare_host_say(jinx_spoken, use_super=rc.use_super)
    rc.pending.append(jinx_task)
    await ui.show(
        rc.ctx,
        ui.card(
            f"## ⚡ JINX! — Matchup {idx}/{total_matchups}\n"
            f"**{matchup.prompt}**\n\n"
            f"**{rc.all_names.get(matchup.author_a, 'Friend')}** and "
            f"**{rc.all_names.get(matchup.author_b, 'Friend')}** both wrote: "
            f'"{ans_a}"\n'
            f"🦫 {jinx_line}",
            ui.FRIENDS,
        ),
        reply=False,
    )
    await rc.host.tts.play_sfx(rc.guild, sfx.wrong_buzzer())
    await rc.host.host_say(
        rc.guild, jinx_spoken, use_super=rc.use_super, prepared=jinx_task
    )


async def _reveal_duel_beats(
    rc: _DuelRoundCtx,
    idx: int,
    total_matchups: int,
    matchup: quip_engine.DuelMatchup,
    ans_a: str,
    ans_b: str,
) -> tuple[discord.Message, str, list[dict[str, str]]]:
    header_lines = [
        f"## ⚔️ Matchup {idx}/{total_matchups} — "
        f"Round {rc.spec.round_num} ({rc.spec.multiplier}x)",
        f"**{matchup.prompt}**",
    ]
    beats = [
        (f"Prompt: {matchup.prompt} Answer A: {ans_a}", f"🅰️ **{ans_a}**"),
        (f"Answer B: {ans_b}", f"🅱️ **{ans_b}**"),
    ]
    stage_items = [{"tag": "🅰️", "text": ans_a}, {"tag": "🅱️", "text": ans_b}]
    rc.host.publish_stage(
        rc.guild.id,
        activity="quip",
        phase="revealing",
        title=f"Matchup {idx}/{total_matchups} — Round {rc.spec.round_num}",
        subtitle="Listen up — Capy is reading!",
        payload={
            "prompt": matchup.prompt,
            "revealed": [],
            "scores": rc.host.stage_scores(rc.scores, rc.all_names),
        },
        urgent=True,
    )

    def _on_duel_beat(beat_idx: int) -> None:
        rc.host.publish_stage(
            rc.guild.id,
            activity="quip",
            phase="revealing",
            title=f"Matchup {idx}/{total_matchups} — Round {rc.spec.round_num}",
            subtitle="Listen up — Capy is reading!",
            payload={
                "prompt": matchup.prompt,
                "revealed": stage_items[: beat_idx + 1],
                "scores": rc.host.stage_scores(rc.scores, rc.all_names),
            },
            urgent=True,
        )

    vote_msg, revealed_content = await rc.host.reveal_beats(
        rc.ctx,
        rc.guild,
        header_lines=header_lines,
        beats=beats,
        use_super=rc.use_super,
        pending=rc.pending,
        on_beat_reveal=_on_duel_beat,
    )
    return vote_msg, revealed_content, stage_items


async def _collect_duel_votes(
    rc: _DuelRoundCtx,
    idx: int,
    total_matchups: int,
    matchup: quip_engine.DuelMatchup,
    ans_a: str,
    ans_b: str,
    vote_msg: discord.Message,
    revealed_content: str,
    stage_items: Sequence[dict[str, str]],
) -> dict[int, int]:
    expected_human_voters = rc.human_player_set - frozenset(matchup.authors)
    eligible_bots = [b for b in rc.active_bots if matchup.can_vote(b.bot_id)]
    bot_vote_tasks = [
        asyncio.create_task(
            bot_players.vote_duel_blind(
                b, matchup, ans_a, ans_b, ask=rc.host.ask, rng=rc.host.rng
            )
        )
        for b in eligible_bots
    ]
    rc.pending.extend(bot_vote_tasks)
    vote_view = QuipVoteView(
        matchup,
        (ans_a, ans_b),
        expected_voters=expected_human_voters,
        base_content=revealed_content,
        timeout=QUIP_VOTE_SECONDS + 10,
    )
    vote_view.message = vote_msg
    rc.host.track_view(rc.guild.id, vote_view, vote_msg)
    with contextlib.suppress(discord.HTTPException):
        await vote_msg.edit(content=vote_view.render_text(), view=vote_view)
    rc.host.publish_stage(
        rc.guild.id,
        activity="quip",
        phase="voting",
        title=f"Matchup {idx}/{total_matchups} — Vote Now!",
        subtitle=f"Round {rc.spec.round_num} ({rc.spec.multiplier}x)",
        payload={
            "prompt": matchup.prompt,
            "revealed": list(stage_items),
            "scores": rc.host.stage_scores(rc.scores, rc.all_names),
        },
        urgent=True,
    )
    if expected_human_voters or rc.audience:
        await rc.host.wait_with_music(
            rc.guild, QUIP_VOTE_SECONDS, early_done=vote_view.all_voted
        )
    vote_view.stop()
    rc.host.untrack_view(rc.guild.id, vote_view)
    with contextlib.suppress(discord.HTTPException):
        await vote_msg.edit(view=None)
    all_votes = dict(vote_view.votes)
    if bot_vote_tasks:
        bot_picks = await bot_players.gather_with_deadline(
            bot_vote_tasks,
            timeout=2.0,
            fallback_fn=lambda _i, authors=matchup.authors: rc.host.rng.choice(authors),
        )
        for b, pick in zip(eligible_bots, bot_picks, strict=True):
            if pick is not None:
                all_votes[b.bot_id] = pick
    return all_votes


async def _build_duel_narration(
    rc: _DuelRoundCtx,
    matchup: quip_engine.DuelMatchup,
    outcome: quip_engine.DuelOutcome,
    ans_a: str,
    ans_b: str,
    judge_reason: str,
    pinch_hits: set[int],
) -> tuple[str, str, str, bytes]:
    if outcome.kind == "quiplash":
        w_uid = outcome.winner_ids[0]
        w_ans = ans_a if w_uid == outcome.author_a else ans_b
        if w_uid not in pinch_hits:
            rc.winning_quips.append(w_ans)
        comment = rc.host.rng.choice(quip_text.QUIPLASH_LINES)
        banner = f"⚡ **QUIPLASH! (+{outcome.sweep_bonus} sweep bonus!)**"
        w_spoken = duel_spoken_winner(w_uid, rc.all_names, pinch_hits)
        spoken = f"QUIPLASH! {w_spoken} sweeps the room with: {w_ans}! {comment}"
        return comment, banner, spoken, sfx.victory_fanfare()
    if outcome.kind == "tie":
        comment = await rc.host.banter(
            f"A dead-even tie on '{matchup.prompt}' between "
            f"'{ans_a}' and '{ans_b}'. React!",
            "Split down the middle! Both halves of the hot spring win.",
            use_super=rc.use_super,
        )
        sp_a = duel_spoken_winner(outcome.author_a, rc.all_names, pinch_hits)
        sp_b = duel_spoken_winner(outcome.author_b, rc.all_names, pinch_hits)
        spoken = f"It's a tie! {sp_a} and {sp_b} split the points! {comment}"
        return (
            comment,
            "⚖️ **DEAD TIE — Points split evenly!**",
            spoken,
            sfx.correct_chime(),
        )
    if outcome.kind == "judge":
        w_uid = outcome.winner_ids[0]
        w_ans = ans_a if w_uid == outcome.author_a else ans_b
        if w_uid != quip_engine.CAPY_ID and w_uid not in pinch_hits:
            rc.winning_quips.append(w_ans)
        comment = judge_reason or rc.host.rng.choice(quip_text.JUDGE_LINES)
        w_spoken = duel_spoken_winner(w_uid, rc.all_names, pinch_hits)
        spoken = f"Judge Capy picks {w_spoken} with: {w_ans}! {comment}"
        return comment, "⚖️ **Judge Capy Decides!**", spoken, sfx.correct_chime()
    if outcome.winner_ids:
        w_uid = outcome.winner_ids[0]
        w_ans = ans_a if w_uid == outcome.author_a else ans_b
        if w_uid != quip_engine.CAPY_ID and w_uid not in pinch_hits:
            rc.winning_quips.append(w_ans)
        comment = await rc.host.banter(
            f"The winning Quiplash answer to '{matchup.prompt}' was '{w_ans}'. React!",
            rc.host.rng.choice(quip_text.QUIP_LINES),
            use_super=rc.use_super,
        )
        w_label = duel_winner_label(w_uid, rc.all_names, pinch_hits)
        w_spoken = duel_spoken_winner(w_uid, rc.all_names, pinch_hits)
        spoken = f"{w_spoken} takes it with: {w_ans}! {comment}"
        return comment, f"🏆 **Winner: {w_label}**", spoken, sfx.correct_chime()
    return (
        "Silence in the hot spring.",
        "🎭 **No points scored**",
        "Silence in the hot spring.",
        sfx.correct_chime(),
    )


def _format_duel_author(
    uid: int, all_names: dict[int, str], pinch_hits: set[int]
) -> str:
    base = all_names.get(uid, "Friend")
    return f"{base} *(Capy sub)*" if uid in pinch_hits else base


async def _present_duel_result(
    rc: _DuelRoundCtx,
    idx: int,
    total_matchups: int,
    matchup: quip_engine.DuelMatchup,
    outcome: quip_engine.DuelOutcome,
    ans_a: str,
    ans_b: str,
    judge_reason: str,
    vote_msg: discord.Message,
    pinch_hits: set[int],
) -> None:
    if outcome.author_a != quip_engine.CAPY_ID:
        rc.scores[outcome.author_a] = (
            rc.scores.get(outcome.author_a, 0) + outcome.points_a
        )
    if outcome.author_b != quip_engine.CAPY_ID:
        rc.scores[outcome.author_b] = (
            rc.scores.get(outcome.author_b, 0) + outcome.points_b
        )
    total_votes = outcome.votes_a + outcome.votes_b
    name_a = _format_duel_author(outcome.author_a, rc.all_names, pinch_hits)
    name_b = _format_duel_author(outcome.author_b, rc.all_names, pinch_hits)
    comment, banner, spoken_win, chime = await _build_duel_narration(
        rc, matchup, outcome, ans_a, ans_b, judge_reason, pinch_hits
    )
    win_task = rc.host.prepare_host_say(spoken_win, use_super=rc.use_super)
    rc.pending.append(win_task)
    rc.host.publish_stage(
        rc.guild.id,
        activity="quip",
        phase="results",
        title=f"Matchup {idx}/{total_matchups} Results",
        subtitle=comment,
        payload={
            "prompt": matchup.prompt,
            "total_votes": total_votes,
            "banner": banner.replace("**", ""),
            "revealed": [
                {
                    "tag": "🅰️",
                    "text": ans_a,
                    "author": name_a.replace("*", ""),
                    "votes": outcome.votes_a,
                    "points": outcome.points_a,
                },
                {
                    "tag": "🅱️",
                    "text": ans_b,
                    "author": name_b.replace("*", ""),
                    "votes": outcome.votes_b,
                    "points": outcome.points_b,
                },
            ],
            "scores": rc.host.stage_scores(rc.scores, rc.all_names),
        },
        urgent=True,
    )
    bar_a = vote_bar(outcome.votes_a, total_votes)
    bar_b = vote_bar(outcome.votes_b, total_votes)
    body = (
        f"{banner}\n**{matchup.prompt}**\n\n"
        f"🅰️ **{ans_a}** — **{name_a}**\n"
        f"   `{bar_a}` ({outcome.votes_a}v) • **+{outcome.points_a} pts**\n"
        f"🅱️ **{ans_b}** — **{name_b}**\n"
        f"   `{bar_b}` ({outcome.votes_b}v) • **+{outcome.points_b} pts**\n\n"
        f"🦫 {comment}"
    )
    with contextlib.suppress(discord.HTTPException):
        await vote_msg.edit(content=body, view=None)
    await rc.host.tts.play_sfx(rc.guild, chime)
    await rc.host.host_say(
        rc.guild, spoken_win, use_super=rc.use_super, prepared=win_task
    )


async def _run_single_duel_matchup(
    rc: _DuelRoundCtx,
    idx: int,
    total_matchups: int,
    matchup: quip_engine.DuelMatchup,
    submit_answers: dict[tuple[int, int], str],
) -> None:
    raw_a = submit_answers.get((matchup.matchup_id, matchup.author_a), "")
    raw_b = submit_answers.get((matchup.matchup_id, matchup.author_b), "")
    if not raw_a and not raw_b:
        return
    ans_a, ans_b, pinch_hits = await _resolve_matchup_answers(rc, matchup, raw_a, raw_b)
    if quip_engine.is_jinx(ans_a, ans_b):
        await _handle_duel_jinx(rc, idx, total_matchups, matchup, ans_a)
        return
    vote_msg, revealed_content, stage_items = await _reveal_duel_beats(
        rc, idx, total_matchups, matchup, ans_a, ans_b
    )
    all_votes = await _collect_duel_votes(
        rc,
        idx,
        total_matchups,
        matchup,
        ans_a,
        ans_b,
        vote_msg,
        revealed_content,
        stage_items,
    )
    judge_winner: int | None = None
    judge_reason = ""
    if not all_votes:
        win_idx, judge_reason = await rc.host.judge_choose(
            matchup.prompt, [ans_a, ans_b]
        )
        judge_winner = matchup.author_a if win_idx == 0 else matchup.author_b
    outcome = quip_engine.score_duel(
        matchup,
        ans_a,
        ans_b,
        all_votes,
        multiplier=rc.spec.multiplier,
        judge_winner=judge_winner,
        pinch_hit_authors=pinch_hits,
    )
    await _present_duel_result(
        rc,
        idx,
        total_matchups,
        matchup,
        outcome,
        ans_a,
        ans_b,
        judge_reason,
        vote_msg,
        pinch_hits,
    )


async def run_quip_duel_round(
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
    recent: deque[str],
    previous_pairs: set[frozenset[int]],
    winning_quips: list[str],
    use_super: bool,
    pending: list[asyncio.Task[object]],
) -> None:
    rc = _DuelRoundCtx(
        host=host,
        ctx=ctx,
        guild=guild,
        spec=spec,
        players=players,
        audience=audience,
        host_id=host_id,
        all_names=all_names,
        scores=scores,
        winning_quips=winning_quips,
        use_super=use_super,
        pending=pending,
        human_player_set=frozenset(u for u in players if not bot_players.is_bot_id(u)),
        active_bots=[
            b for u in players if (b := bot_players.bot_for_id(u)) is not None
        ],
    )
    prompt_count = 1 if len(players) <= 2 else len(players)
    prompts = quip_engine.select_fresh_prompts(
        quip_text.QUIP_PROMPTS, prompt_count, recent, host.rng
    )
    matchups = quip_engine.schedule_round_matchups(
        players,
        prompts,
        audience=audience,
        previous_pairs=previous_pairs,
        bot_ids=[u for u in players if bot_players.is_bot_id(u)],
        rng=host.rng,
    )
    for m in matchups:
        if quip_engine.CAPY_ID not in m.authors:
            previous_pairs.add(frozenset(m.authors))
    assignments = quip_engine.player_prompt_assignments(matchups)
    human_assignments = {
        u: items for u, items in assignments.items() if not bot_players.is_bot_id(u)
    }
    bot_slots = [
        (mid, bot, prompt)
        for uid, items in assignments.items()
        if (bot := bot_players.bot_for_id(uid)) is not None
        for mid, prompt in items
    ]
    submit_view = await _collect_duel_submissions(rc, human_assignments, bot_slots)
    if not submit_view.answers:
        await ui.show(
            ctx,
            ui.card(
                "🎭 Nobody submitted a quip this round — skipping ahead!", ui.FRIENDS
            ),
            reply=False,
        )
        return
    for idx, matchup in enumerate(matchups, start=1):
        await _run_single_duel_matchup(
            rc, idx, len(matchups), matchup, submit_view.answers
        )
