from __future__ import annotations

import asyncio
import contextlib
import logging

import discord
from discord.ext import commands

from friendbot import bot_players, priorities_engine, priorities_ui, sfx, ui
from friendbot.gameshow_types import (
    PRIORITIES_DISCUSS_SECONDS,
    PRIORITIES_RANK_SECONDS,
    PRIORITIES_REVEAL_BEAT_SECONDS,
    ShowHost,
)
from friendbot.message_text import plural

log = logging.getLogger(__name__)


def priorities_stage_payload(
    state: priorities_engine.PrioritiesState,
    names: dict[int, str],
    *,
    revealed_count: int = 0,
    banter: str = "",
    banner: str = "",
) -> dict[str, object]:
    pub = priorities_engine.public_view(state)
    payload: dict[str, object] = {
        "players_board": pub.players_board.render(),
        "capy_board": pub.capy_board.render(),
        "ranker": names.get(pub.ranker_id or 0, ""),
        "captain": names.get(pub.captain_id or 0, ""),
        "cards": list(pub.card_texts),
        "draft": [pub.card_texts[i] for i in pub.team_draft],
    }
    if pub.last_outcome is not None and revealed_count > 0:
        rows: list[str] = []
        for rev in pub.last_outcome.reveals[:revealed_count]:
            if rev.matched:
                rows.append(
                    f"#{rev.rank} **{rev.card_text}** — ✅ Players `[{rev.letter}]`"
                )
            else:
                rows.append(
                    f"#{rev.rank} **{rev.card_text}** "
                    f"*(guessed {rev.team_card_text})* — ❌ Capy `[{rev.letter}]`"
                )
        payload["revealed"] = rows
    if banter:
        payload["banter"] = banter
    if banner:
        payload["banner"] = banner
    return payload


class _RankingTurnState:
    def __init__(self, state: priorities_engine.PrioritiesState) -> None:
        self.state = state
        self.done = asyncio.Event()
        self.swap_requested = False

    def on_secret_locked(self, rnum: int, uid: int, order: tuple[int, ...]) -> bool:
        if (
            self.state.round_num != rnum
            or self.state.phase != priorities_engine.PrioritiesPhase.RANKING
        ):
            return False
        try:
            self.state = priorities_engine.submit_ranker_order(self.state, uid, order)
        except (ValueError, PermissionError):
            return False
        self.done.set()
        return True

    def on_skip_ranker(self, rnum: int) -> bool:
        if (
            self.state.round_num != rnum
            or self.state.phase != priorities_engine.PrioritiesPhase.RANKING
        ):
            return False
        self.swap_requested = True
        self.done.set()
        return True


async def _run_human_ranking_turn(
    host: ShowHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    *,
    state: priorities_engine.PrioritiesState,
    ranker_name: str,
    spoken_cards: str,
    host_id: int,
    names: dict[int, str],
    use_super: bool,
) -> tuple[priorities_engine.PrioritiesState | None, bool]:
    turn = _RankingTurnState(state)
    rank_view = priorities_ui.RankerOpenView(
        state=state,
        names=names,
        host_id=host_id,
        on_secret_locked=turn.on_secret_locked,
        on_skip_ranker=turn.on_skip_ranker if len(state.players) > 1 else None,
        timeout=PRIORITIES_RANK_SECONDS + 10.0,
    )
    rank_msg = await ctx.send(
        rank_view.render_text(), view=rank_view, allowed_mentions=ui.NONE
    )
    rank_view.message = rank_msg
    host.track_view(guild.id, rank_view, rank_msg)
    deal_line = (
        f"Round {state.round_num}! {ranker_name} is in the hot seat! "
        f"Your five cards are: {spoken_cards}. "
        f"{ranker_name}, tap Rank Secretly and order them from "
        "number one most loved to number five most hated!"
    )
    await host.host_say(guild, deal_line, use_super=use_super)
    if not turn.done.is_set():
        await host.wait_with_music(guild, PRIORITIES_RANK_SECONDS, early_done=turn.done)
    rank_view.close_all()
    host.untrack_view(guild.id, rank_view)
    if turn.state.phase == priorities_engine.PrioritiesPhase.DISCUSSING:
        with contextlib.suppress(discord.HTTPException):
            await rank_msg.edit(
                content=f"🔒 **{ranker_name}** locked in their secret 1-5 ranking!",
                view=None,
            )
        return turn.state, False
    if turn.swap_requested and len(turn.state.players) > 1:
        swapped_state = priorities_engine.reassign_ranker(turn.state)
        new_name = names.get(swapped_state.ranker_id or 0, "Next player")
        with contextlib.suppress(discord.HTTPException):
            await rank_msg.edit(
                content=f"⏭️ Swapped Ranker — **{new_name}** is up!", view=None
            )
        return swapped_state, True
    with contextlib.suppress(discord.HTTPException):
        await rank_msg.edit(
            content=(
                f"⏱️ **{ranker_name}** timed out before locking in — ending Priorities!"
            ),
            view=None,
        )
    await host.host_say(
        guild,
        f"Looks like {ranker_name} wandered off! Wrapping up Priorities for now.",
        use_super=use_super,
    )
    return None, False


async def _run_ranking_phase(
    host: ShowHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    *,
    state: priorities_engine.PrioritiesState,
    host_id: int,
    names: dict[int, str],
    bots_by_id: dict[int, bot_players.BotContestant],
    use_super: bool,
    pending: list[asyncio.Task[object]],
) -> tuple[priorities_engine.PrioritiesState | None, str]:
    bot_quip = ""
    while state.phase == priorities_engine.PrioritiesPhase.RANKING:
        ranker_id = state.ranker_id
        assert ranker_id is not None
        ranker_name = names.get(ranker_id, "Ranker")
        spoken_cards = (
            ", ".join(c.text for c in state.cards[:-1])
            + f", and {state.cards[-1].text}"
        )
        host.publish_stage(
            guild.id,
            activity="priorities",
            phase="ranking",
            title=f"🎴 Round {state.round_num} — {ranker_name} Ranking",
            subtitle="Secretly ordering #1 (love) to #5 (loathe)...",
            payload=priorities_stage_payload(state, names),
        )
        bot_ranker = bots_by_id.get(ranker_id)
        if bot_ranker is not None:
            deal_line = (
                f"Round {state.round_num}! {bot_ranker.name} is in the hot seat! "
                f"The five cards are: {spoken_cards}. "
                f"How well do you know {bot_ranker.name}?"
            )
            bot_task = asyncio.create_task(
                bot_players.rank_priorities_cards(
                    bot_ranker,
                    [c.text for c in state.cards],
                    ask=host.ask,
                    use_super=use_super,
                    rng=host.rng,
                )
            )
            pending.append(bot_task)
            await host.host_say(guild, deal_line, use_super=use_super)
            order, bot_quip = await bot_task
            state = priorities_engine.submit_ranker_order(state, ranker_id, order)
            break
        next_state, swapped = await _run_human_ranking_turn(
            host,
            ctx,
            guild,
            state=state,
            ranker_name=ranker_name,
            spoken_cards=spoken_cards,
            host_id=host_id,
            names=names,
            use_super=use_super,
        )
        if next_state is None:
            return None, ""
        state = next_state
        if not swapped:
            break
    return state, bot_quip


class _DiscussionSession:
    def __init__(
        self,
        host: ShowHost,
        guild_id: int,
        state: priorities_engine.PrioritiesState,
        names: dict[int, str],
        ranker_name: str,
    ) -> None:
        self.host = host
        self.guild_id = guild_id
        self.state = state
        self.names = names
        self.ranker_name = ranker_name
        self.done = asyncio.Event()
        self.outcome: priorities_engine.RoundOutcome | None = None

    def publish(self) -> None:
        captain = self.names.get(self.state.captain_id or 0, "Captain")
        self.host.publish_stage(
            self.guild_id,
            activity="priorities",
            phase="discussing",
            title=f"🗣️ Round {self.state.round_num} — Guess {self.ranker_name}!",
            subtitle=f"Captain {captain} is arranging 1-5 live",
            payload=priorities_stage_payload(self.state, self.names),
        )

    def _is_active(self, rnum: int) -> bool:
        return (
            self.state.round_num == rnum
            and self.state.phase == priorities_engine.PrioritiesPhase.DISCUSSING
        )

    def on_draft_change(
        self, rnum: int, uid: int, draft: tuple[int, ...]
    ) -> priorities_engine.PrioritiesState | None:
        if not self._is_active(rnum):
            return None
        try:
            self.state = priorities_engine.update_team_draft(self.state, uid, draft)
        except (ValueError, PermissionError):
            return None
        self.publish()
        return self.state

    def on_take_over(
        self, rnum: int, uid: int
    ) -> priorities_engine.PrioritiesState | None:
        if not self._is_active(rnum):
            return None
        try:
            self.state = priorities_engine.take_over_captain(self.state, uid)
        except (ValueError, PermissionError):
            return None
        self.publish()
        return self.state

    def on_lock(self, rnum: int, uid: int, guess: tuple[int, ...]) -> bool:
        if not self._is_active(rnum):
            return False
        try:
            self.state, out = priorities_engine.lock_team_guess(self.state, uid, guess)
        except (ValueError, PermissionError):
            return False
        self.outcome = out
        self.done.set()
        return True

    def auto_lock(self) -> priorities_engine.RoundOutcome:
        partial = list(self.state.team_draft)
        for idx in range(priorities_engine.HAND_SIZE):
            if idx not in partial:
                partial.append(idx)
        cap_id = self.state.captain_id
        assert cap_id is not None
        self.state, out = priorities_engine.lock_team_guess(
            self.state, cap_id, tuple(partial)
        )
        self.outcome = out
        return out


async def _run_discussion_phase(
    host: ShowHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    *,
    state: priorities_engine.PrioritiesState,
    names: dict[int, str],
    bots_by_id: dict[int, bot_players.BotContestant],
    use_super: bool,
) -> tuple[priorities_engine.PrioritiesState, priorities_engine.RoundOutcome]:
    assert state.ranker_id is not None
    assert state.captain_id is not None
    ranker_name = names.get(state.ranker_id, "Ranker")
    captain_name = names.get(state.captain_id, "Captain")
    session = _DiscussionSession(host, guild.id, state, names, ranker_name)
    draft_view = priorities_ui.TeamDraftView(
        state=state,
        names=names,
        on_draft_change=session.on_draft_change,
        on_take_over=session.on_take_over,
        on_lock=session.on_lock,
        timeout=PRIORITIES_DISCUSS_SECONDS + 10.0,
    )
    draft_msg = await ctx.send(
        draft_view.render_text(), view=draft_view, allowed_mentions=ui.NONE
    )
    draft_view.message = draft_msg
    host.track_view(guild.id, draft_view, draft_msg)
    session.publish()
    discuss_line = (
        f"{ranker_name} has locked in! {captain_name}, you have the "
        "controls — talk it out and lock in your one through five!"
        if state.ranker_id in bots_by_id
        else (
            f"{ranker_name} is locked in! Stay dead silent, {ranker_name}, "
            f"no hints! Team, {captain_name} has the board — argue it out "
            "and lock in your one through five!"
        )
    )
    await host.host_say(guild, discuss_line, use_super=use_super)
    if not session.done.is_set():
        await host.wait_with_music(
            guild, PRIORITIES_DISCUSS_SECONDS, early_done=session.done
        )
    draft_view.closed = True
    draft_view.stop()
    host.untrack_view(guild.id, draft_view)
    if session.outcome is None:
        outcome = session.auto_lock()
        with contextlib.suppress(discord.HTTPException):
            await draft_msg.edit(
                content=draft_view.render_text()
                + "\n\n⏱️ **Time's up! Auto-locking the board!**",
                view=None,
            )
        return session.state, outcome
    return session.state, session.outcome


async def _build_recap_audio(
    host: ShowHost,
    guild: discord.Guild,
    *,
    outcome: priorities_engine.RoundOutcome,
    ranker_name: str,
    bot_quip: str,
    use_super: bool,
) -> tuple[str, bytes | None]:
    miss_detail = (
        f"The wildest miss was {outcome.biggest_miss_card}, off by "
        f"{outcome.biggest_miss_gap} spots."
        if outcome.biggest_miss_card and outcome.biggest_miss_gap >= 2
        else ""
    )
    banter_prompt = (
        f"In Priorities, the team guessed {outcome.matches}/5 of "
        f"{ranker_name}'s rankings. {miss_detail} "
        f"Players have {outcome.players_board.filled_slots}/10 letters; "
        f"Capyslop has {outcome.capy_board.filled_slots}/10. "
        "Roast or hype them in one punchy spoken sentence!"
    )
    fallback = (
        "Wait a second, you actually read their mind!"
        if outcome.matches >= 3
        else "Delicious! Hand those missed cards right over to my pile!"
    )
    banter_line = await host.banter(banter_prompt, fallback, use_super=use_super)
    p_need = priorities_engine.format_missing_spoken(outcome.players_board)
    c_need = priorities_engine.format_missing_spoken(outcome.capy_board)
    quip_bit = f" {ranker_name} says: {bot_quip}" if bot_quip else ""
    if outcome.winner is None:
        spoken = (
            f"{outcome.matches} for the team, {outcome.misses} for me! "
            f"{banter_line}{quip_bit} "
            f"Team still needs {p_need}. I still need {c_need}."
        )
    else:
        spoken = (
            f"{outcome.matches} for the team, {outcome.misses} for me! "
            f"{banter_line}{quip_bit}"
        )
    cue = host.host_cue(spoken, use_super=use_super, guild_id=guild.id)
    pcm: bytes | None = None
    try:
        raw = await host.tts.prepare_speech(
            cue, voice=host.host_voice, use_super=use_super
        )
        pcm = raw or None
    except asyncio.CancelledError:
        raise
    except Exception:
        log.warning(
            "Priorities recap speech preparation failed in guild %s; falling back",
            guild.id,
            exc_info=True,
        )
    return spoken, pcm


async def _run_reveal_phase(
    host: ShowHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    *,
    state: priorities_engine.PrioritiesState,
    outcome: priorities_engine.RoundOutcome,
    names: dict[int, str],
    ranker_name: str,
    bot_quip: str,
    reveal_beat_seconds: float,
    recap_task: asyncio.Task[tuple[str, bytes | None]],
    use_super: bool,
) -> None:
    await host.tts.play_sfx(guild, sfx.tick_tock())
    reveal_msg = await ctx.send(
        priorities_ui.render_reveal_progress(outcome, names, revealed_count=1),
        allowed_mentions=ui.NONE,
    )
    for step, rev in enumerate(outcome.reveals, start=1):
        if step > 1:
            await asyncio.sleep(reveal_beat_seconds)
            quip_arg = bot_quip if step == priorities_engine.HAND_SIZE else ""
            with contextlib.suppress(discord.HTTPException):
                await reveal_msg.edit(
                    content=priorities_ui.render_reveal_progress(
                        outcome, names, revealed_count=step, bot_quip=quip_arg
                    )
                )
        host.publish_stage(
            guild.id,
            activity="priorities",
            phase="revealing",
            title=f"🎴 Round {outcome.round_num} Reveal ({step}/5)",
            subtitle=f"{ranker_name}'s true Priorities",
            payload=priorities_stage_payload(state, names, revealed_count=step),
            urgent=(step == priorities_engine.HAND_SIZE),
        )
        await host.tts.play_sfx(
            guild, sfx.correct_chime() if rev.matched else sfx.wrong_buzzer()
        )
    spoken_recap, recap_pcm = await recap_task
    await host.tts.speak_now(
        guild,
        host.host_cue(spoken_recap, use_super=use_super, guild_id=guild.id),
        voice=host.host_voice,
        use_super=use_super,
        prepared_pcm=recap_pcm,
    )


async def _announce_priorities_winner(
    host: ShowHost,
    guild: discord.Guild,
    *,
    state: priorities_engine.PrioritiesState,
    outcome: priorities_engine.RoundOutcome,
    names: dict[int, str],
    use_super: bool,
) -> None:
    if outcome.winner == "players":
        await host.tts.play_sfx(guild, sfx.victory_fanfare())
        host.publish_stage(
            guild.id,
            activity="priorities",
            phase="standings",
            title="🎉 Players Spelled PRIORITIES!",
            subtitle=f"Victory in {plural(outcome.round_num, 'round')}!",
            payload=priorities_stage_payload(
                state,
                names,
                revealed_count=priorities_engine.HAND_SIZE,
                banner="🏆 **PLAYERS WIN!**",
            ),
            urgent=True,
        )
        await host.host_say(
            guild,
            "No! You actually spelled P, R, I, O, R, I, T, I, E, S "
            "before me! Fine, you know your friends way too well. GG!",
            use_super=use_super,
        )
    elif outcome.winner == "capy":
        await host.tts.play_sfx(guild, sfx.wrong_buzzer())
        host.publish_stage(
            guild.id,
            activity="priorities",
            phase="standings",
            title="😈 Capyslop Spelled PRIORITIES!",
            subtitle=f"Capy takes it in {plural(outcome.round_num, 'round')}!",
            payload=priorities_stage_payload(
                state,
                names,
                revealed_count=priorities_engine.HAND_SIZE,
                banner="😈 **CAPYSLOP WINS!**",
            ),
            urgent=True,
        )
        await host.host_say(
            guild,
            "P, R, I, O, R, I, T, I, E, S! That is game! "
            "Capyslop takes the crown — turns out you do not know "
            "each other at all!",
            use_super=use_super,
        )


async def run_priorities_round(
    host: ShowHost,
    ctx: commands.Context[commands.Bot],
    guild: discord.Guild,
    *,
    state: priorities_engine.PrioritiesState,
    host_id: int,
    names: dict[int, str],
    bots_by_id: dict[int, bot_players.BotContestant],
    use_super: bool,
    pending: list[asyncio.Task[object]],
    reveal_beat_seconds: float = PRIORITIES_REVEAL_BEAT_SECONDS,
) -> priorities_engine.PrioritiesState | None:
    ranked_state, bot_quip = await _run_ranking_phase(
        host,
        ctx,
        guild,
        state=state,
        host_id=host_id,
        names=names,
        bots_by_id=bots_by_id,
        use_super=use_super,
        pending=pending,
    )
    if ranked_state is None:
        return None
    ranker_name = names.get(ranked_state.ranker_id or 0, "Ranker")
    state, outcome = await _run_discussion_phase(
        host,
        ctx,
        guild,
        state=ranked_state,
        names=names,
        bots_by_id=bots_by_id,
        use_super=use_super,
    )
    recap_task = asyncio.create_task(
        _build_recap_audio(
            host,
            guild,
            outcome=outcome,
            ranker_name=ranker_name,
            bot_quip=bot_quip,
            use_super=use_super,
        )
    )
    pending.append(recap_task)
    await _run_reveal_phase(
        host,
        ctx,
        guild,
        state=state,
        outcome=outcome,
        names=names,
        ranker_name=ranker_name,
        bot_quip=bot_quip,
        reveal_beat_seconds=reveal_beat_seconds,
        recap_task=recap_task,
        use_super=use_super,
    )
    await _announce_priorities_winner(
        host, guild, state=state, outcome=outcome, names=names, use_super=use_super
    )
    return state
