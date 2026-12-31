from __future__ import annotations

import asyncio
import contextlib
import logging
import random
import secrets
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from typing import override

import discord
from discord.ext import commands

from friendbot import priorities_ui, sfx, ui
from friendbot.gameshow_priorities import run_priorities
from friendbot.gameshow_quip import run_quip
from friendbot.gameshow_trivia import (
    TOPIC_ANGLES,
    TRIVIA_BANK,
    TRIVIA_CATEGORIES,
    TRIVIA_STOPWORDS,
    TriviaQuestion,
    is_duplicate_trivia,
    parse_trivia_reply,
    run_trivia,
)
from friendbot.gameshow_types import (
    BOTS_FLAG_PATTERN,
    DEFAULT_ROUNDS,
    HOST_STYLE_FLAG_PATTERN,
    HOST_STYLES,
    LETTERS,
    MAX_ROUNDS,
    MEDAL_ICONS,
    MEDAL_NAMES,
    PRIORITIES_DISCUSS_SECONDS,
    PRIORITIES_LOBBY_SECONDS,
    PRIORITIES_MAX_ROUNDS,
    PRIORITIES_RANK_SECONDS,
    PRIORITIES_REVEAL_BEAT_SECONDS,
    QUIP_ANSWER_SECONDS,
    QUIP_LAST_LASH_SECONDS,
    QUIP_LAST_LASH_VOTE_SECONDS,
    QUIP_LOBBY_SECONDS,
    QUIP_VOTE_SECONDS,
    RECENT_HISTORY_SIZE,
    THINK_PATTERN,
    TRIVIA_SECONDS,
    WYR_SECONDS,
    AskClient,
    TTSHost,
    gameshow_lobby_card,
    generate_banter,
    generate_rival_answer,
    parse_bot_count,
    parse_gameshow_args,
    parse_host_style,
    play_reveal_beats,
    prepare_host_speech,
    speak_host_line,
)
from friendbot.gameshow_views import (
    ChoiceVoteView,
    QuipAnswerModal,
    QuipLobbyView,
    QuipPromptSheetView,
    QuipSubmitView,
)
from friendbot.gameshow_vote_views import QuipLastLashVoteView, QuipVoteView
from friendbot.gameshow_wyr import run_wyr
from friendbot.limits import can_post
from friendbot.personas import Voice
from friendbot.quip_judge import Judge, clean_answer
from friendbot.tts_presets import GAMESHOW_HOST_VOICE
from friendbot.vc_arbiter import ClaimGameShow, GuildVoiceArbiter, ReleaseOwner
from friendbot.vc_stage import StageActivity, VCStageHub, render_discord_stage

log = logging.getLogger(__name__)

__all__ = [
    "BOTS_FLAG_PATTERN",
    "DEFAULT_ROUNDS",
    "HOST_STYLES",
    "HOST_STYLE_FLAG_PATTERN",
    "LETTERS",
    "MAX_ROUNDS",
    "MEDAL_ICONS",
    "MEDAL_NAMES",
    "PRIORITIES_DISCUSS_SECONDS",
    "PRIORITIES_LOBBY_SECONDS",
    "PRIORITIES_MAX_ROUNDS",
    "PRIORITIES_RANK_SECONDS",
    "PRIORITIES_REVEAL_BEAT_SECONDS",
    "QUIP_ANSWER_SECONDS",
    "QUIP_LAST_LASH_SECONDS",
    "QUIP_LAST_LASH_VOTE_SECONDS",
    "QUIP_LOBBY_SECONDS",
    "QUIP_VOTE_SECONDS",
    "RECENT_HISTORY_SIZE",
    "THINK_PATTERN",
    "TOPIC_ANGLES",
    "TRIVIA_BANK",
    "TRIVIA_CATEGORIES",
    "TRIVIA_SECONDS",
    "TRIVIA_STOPWORDS",
    "WYR_SECONDS",
    "ChoiceVoteView",
    "GameShow",
    "QuipAnswerModal",
    "QuipLastLashVoteView",
    "QuipLobbyView",
    "QuipPromptSheetView",
    "QuipSubmitView",
    "QuipVoteView",
    "TriviaQuestion",
    "can_post",
    "gameshow_lobby_card",
    "is_duplicate_trivia",
    "parse_bot_count",
    "parse_gameshow_args",
    "parse_host_style",
    "parse_trivia_reply",
]


class GameShow(commands.Cog):
    def __init__(
        self,
        tts: TTSHost,
        ask: AskClient,
        rng: random.Random | None = None,
        *,
        host_voice: Voice | None = None,
        stage: VCStageHub | None = None,
    ) -> None:
        super().__init__()
        self.tts = tts
        self.ask = ask
        self.rng = rng or secrets.SystemRandom()
        self.host_voice = host_voice or GAMESHOW_HOST_VOICE
        self.stage = stage
        self.active: dict[int, asyncio.Task[None]] = {}
        self._starting: set[int] = set()
        self._active_views: dict[
            int, list[tuple[discord.ui.View, discord.Message | None]]
        ] = {}
        self._cleanup_tasks: set[asyncio.Task[None]] = set()
        self.host_styles: dict[int, str] = {}
        self.recent_trivia: dict[int, deque[tuple[str, str]]] = {}
        self.recent_wyr: dict[int, deque[tuple[str, str]]] = {}
        self.recent_quip: dict[int, deque[str]] = {}
        self.music_stop: Callable[[discord.Guild], None] | None = None
        self.karaoke_stop: Callable[[int], bool] | None = None
        self.arbiter: GuildVoiceArbiter = (
            getattr(tts, "arbiter", None) or GuildVoiceArbiter()
        )
        register = getattr(tts, "register_activity_check", None)
        if callable(register):
            register(self._has_active_show)

    def _has_active_show(self, guild_id: int) -> bool:
        if guild_id in self._starting:
            return True
        task = self.active.get(guild_id)
        return task is not None and not task.done()

    def track_view(
        self,
        guild_id: int,
        view: discord.ui.View,
        msg: discord.Message | None = None,
    ) -> None:
        self._active_views.setdefault(guild_id, []).append((view, msg))

    _track_view = track_view

    def untrack_view(self, guild_id: int, view: discord.ui.View) -> None:
        entries = self._active_views.get(guild_id)
        if not entries:
            return
        remaining = [(v, m) for v, m in entries if v is not view]
        if remaining:
            self._active_views[guild_id] = remaining
        else:
            self._active_views.pop(guild_id, None)

    _untrack_view = untrack_view

    async def _clear_message_view(self, msg: discord.Message) -> None:
        with contextlib.suppress(discord.HTTPException):
            await msg.edit(view=None)

    def _close_guild_views(self, guild_id: int) -> None:
        entries = self._active_views.pop(guild_id, ())
        for view, msg in entries:
            if isinstance(view, priorities_ui.RankerOpenView):
                view.close_all()
            else:
                if isinstance(
                    view,
                    (
                        QuipSubmitView,
                        priorities_ui.PrioritiesLobbyView,
                        priorities_ui.TeamDraftView,
                    ),
                ):
                    view.closed = True
                view.stop()
            if msg is not None:
                with contextlib.suppress(RuntimeError):
                    loop = asyncio.get_running_loop()
                    task = loop.create_task(self._clear_message_view(msg))
                    self._cleanup_tasks.add(task)
                    task.add_done_callback(self._cleanup_tasks.discard)

    def publish_stage(
        self,
        guild_id: int,
        *,
        activity: StageActivity,
        phase: str,
        title: str,
        subtitle: str = "",
        payload: dict[str, object] | None = None,
        urgent: bool = False,
    ) -> None:
        if self.stage is None:
            return
        self.stage.publish(
            guild_id,
            activity=activity,
            phase=phase,
            title=title,
            subtitle=subtitle,
            payload=payload,
            urgent=urgent,
        )

    def host_cue(
        self,
        text: str,
        *,
        use_super: bool,
        host_style: str = "",
        guild_id: int | None = None,
    ) -> str:
        if not use_super:
            return text
        chosen = host_style or (
            self.host_styles.get(guild_id, "hype") if guild_id is not None else "hype"
        )
        cue = HOST_STYLES.get(chosen, HOST_STYLES["hype"])
        return f"({cue}) {text}"

    def prepare_host_say(
        self,
        text: str,
        *,
        use_super: bool,
        host_style: str = "",
        guild_id: int | None = None,
    ) -> asyncio.Task[bytes | None]:
        cue = self.host_cue(
            text, use_super=use_super, host_style=host_style, guild_id=guild_id
        )
        return prepare_host_speech(
            self.tts, self.host_voice, cue, use_super=use_super, guild_id=guild_id
        )

    _prepare_host_say = prepare_host_say

    async def host_say(
        self,
        guild: discord.Guild,
        text: str,
        *,
        use_super: bool,
        host_style: str = "hype",
        prepared: asyncio.Task[bytes | None] | None = None,
        on_speak_start: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        cue = self.host_cue(
            text, use_super=use_super, host_style=host_style, guild_id=guild.id
        )
        await speak_host_line(
            self.tts,
            self.host_voice,
            guild,
            cue,
            use_super=use_super,
            prepared=prepared,
            on_speak_start=on_speak_start,
        )

    _host_say = host_say

    async def cancel_pending(self, tasks: Sequence[asyncio.Task[object]]) -> None:
        for task in tasks:
            if not task.done():
                task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    _cancel_pending = cancel_pending

    async def banter(self, prompt: str, fallback: str, *, use_super: bool) -> str:
        return await generate_banter(self.ask, prompt, fallback, use_super=use_super)

    async def _wait_with_music(
        self,
        guild: discord.Guild,
        seconds: float,
        *,
        early_done: asyncio.Event | None = None,
    ) -> None:
        waiting_pcm = await sfx.trivia_waiting_music(seconds)
        stop_bg = self.tts.start_background_pcm(guild, waiting_pcm)
        try:
            if early_done is not None:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(early_done.wait(), timeout=seconds)
            else:
                await asyncio.sleep(seconds)
        finally:
            stop_bg()

    async def wait_with_music(
        self,
        guild: discord.Guild,
        seconds: float,
        *,
        early_done: asyncio.Event | None = None,
    ) -> None:
        await self._wait_with_music(guild, seconds, early_done=early_done)

    def vc_human_members(self, guild: discord.Guild) -> dict[int, str]:
        vc = getattr(guild, "voice_client", None)
        channel = getattr(vc, "channel", None)
        members = getattr(channel, "members", None) or ()
        humans: dict[int, str] = {}
        for m in members:
            if getattr(m, "bot", False):
                continue
            uid = getattr(m, "id", None)
            if isinstance(uid, int):
                humans[uid] = (
                    clean_answer(getattr(m, "display_name", "") or "") or "Friend"
                )
        return humans

    async def rival_answer(
        self, prompt: str, *, avoid: set[str], use_super: bool
    ) -> str:
        return await generate_rival_answer(
            self.ask, self.rng, prompt, avoid=avoid, use_super=use_super
        )

    async def judge_choose(
        self, prompt: str, answers: Sequence[str]
    ) -> tuple[int, str]:
        ruling = await Judge(self.ask, self.rng).rule(prompt, answers)
        return ruling.winner, ruling.reason

    async def reveal_beats(
        self,
        ctx: commands.Context[commands.Bot],
        guild: discord.Guild,
        *,
        header_lines: Sequence[str],
        beats: Sequence[tuple[str, str]],
        use_super: bool,
        pending: list[asyncio.Task[object]],
        on_beat_reveal: Callable[[int], None] | None = None,
    ) -> tuple[discord.Message, str]:
        return await play_reveal_beats(
            self,
            ctx,
            guild,
            header_lines=header_lines,
            beats=beats,
            use_super=use_super,
            pending=pending,
            on_beat_reveal=on_beat_reveal,
        )

    _reveal_beats = reveal_beats

    def stage_scores(
        self, scores: dict[int, int], all_names: dict[int, str]
    ) -> list[dict[str, object]]:
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        return [{"name": all_names.get(u, "Friend"), "score": s} for u, s in ranked[:8]]

    async def _run_trivia(
        self,
        ctx: commands.Context[commands.Bot],
        guild: discord.Guild,
        rounds: int,
        topic: str,
        *,
        use_super: bool,
        bot_count: int | None = None,
    ) -> None:
        await run_trivia(
            self,
            ctx,
            guild,
            rounds,
            topic,
            use_super=use_super,
            bot_count=bot_count,
        )

    async def _run_wyr(
        self,
        ctx: commands.Context[commands.Bot],
        guild: discord.Guild,
        rounds: int,
        *,
        use_super: bool,
        bot_count: int | None = None,
    ) -> None:
        await run_wyr(
            self, ctx, guild, rounds, use_super=use_super, bot_count=bot_count
        )

    async def _run_quip(
        self,
        ctx: commands.Context[commands.Bot],
        guild: discord.Guild,
        rounds: int,
        *,
        use_super: bool,
        bot_count: int | None = None,
    ) -> None:
        await run_quip(
            self, ctx, guild, rounds, use_super=use_super, bot_count=bot_count
        )

    async def _run_priorities(
        self,
        ctx: commands.Context[commands.Bot],
        guild: discord.Guild,
        *,
        use_super: bool,
        bot_count: int | None = None,
    ) -> None:
        await run_priorities(
            self,
            ctx,
            guild,
            use_super=use_super,
            bot_count=bot_count,
            reveal_beat_seconds=PRIORITIES_REVEAL_BEAT_SECONDS,
        )

    async def _dispatch_mode(
        self,
        ctx: commands.Context[commands.Bot],
        guild: discord.Guild,
        *,
        mode: str,
        rounds: int,
        topic: str,
        use_super: bool,
        bot_count: int | None,
    ) -> None:
        if mode == "trivia":
            await self._run_trivia(
                ctx, guild, rounds, topic, use_super=use_super, bot_count=bot_count
            )
        elif mode == "wyr":
            await self._run_wyr(
                ctx, guild, rounds, use_super=use_super, bot_count=bot_count
            )
        elif mode == "priorities":
            await self._run_priorities(
                ctx, guild, use_super=use_super, bot_count=bot_count
            )
        else:
            await self._run_quip(
                ctx, guild, rounds, use_super=use_super, bot_count=bot_count
            )

    def _stop_conflicting_audio(self, guild: discord.Guild) -> None:
        music_stop = self.music_stop or getattr(self.tts, "music_stop", None)
        if callable(music_stop):
            with contextlib.suppress(Exception):
                music_stop(guild)
        karaoke_stop = self.karaoke_stop or getattr(self.tts, "karaoke_stop", None)
        if callable(karaoke_stop):
            with contextlib.suppress(Exception):
                karaoke_stop(guild.id)

    def _launch_show_runner(
        self,
        ctx: commands.Context[commands.Bot],
        guild: discord.Guild,
        *,
        mode: str,
        rounds: int,
        topic: str,
        use_super: bool,
        bot_count: int | None,
    ) -> asyncio.Task[None]:
        task: asyncio.Task[None]

        async def runner() -> None:
            try:
                await self._dispatch_mode(
                    ctx,
                    guild,
                    mode=mode,
                    rounds=rounds,
                    topic=topic,
                    use_super=use_super,
                    bot_count=bot_count,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("Live voice game show crashed in guild %s", guild.id)
                with contextlib.suppress(discord.HTTPException):
                    await ui.show(
                        ctx,
                        ui.card(
                            "The game show hit a snag — capy tripped over a mic cable.",
                            ui.FRIENDS,
                        ),
                        reply=False,
                    )
            finally:
                if self.active.get(guild.id) is task:
                    self.active.pop(guild.id, None)
                    self.host_styles.pop(guild.id, None)
                    self._close_guild_views(guild.id)
                    self.arbiter.apply(guild.id, ReleaseOwner("gameshow"))
                    self.publish_stage(
                        guild.id,
                        activity="idle",
                        phase="idle",
                        title="Capyslop VC Stage",
                        subtitle="Game show ended",
                        payload={},
                    )

        task = asyncio.create_task(runner())
        return task

    async def start_show(
        self,
        ctx: commands.Context[commands.Bot],
        raw: str = "",
        *,
        use_super: bool = False,
    ) -> None:
        guild = ctx.guild
        if guild is None:
            return
        mode, rounds, raw_topic = parse_gameshow_args(raw)
        bot_count, topic = parse_bot_count(raw_topic)
        host_style, topic = parse_host_style(topic)
        if mode == "stop":
            msg = (
                "🛑 Ended the live voice game show."
                if self.stop_guild(guild.id)
                else "No game show is running right now."
            )
            await ui.show(ctx, ui.card(msg, ui.FRIENDS))
            return
        if mode == "menu":
            await ui.show(ctx, gameshow_lobby_card())
            return
        if self._has_active_show(guild.id):
            await ui.show(
                ctx,
                ui.card(
                    "🎤 A game show is already live in this server! "
                    "Use `?gameshow stop` to end it first.",
                    ui.FRIENDS,
                ),
            )
            return
        self._starting.add(guild.id)
        try:
            vc = await self.tts.ensure_voice(ctx)
            if vc is None:
                return
            vch_id = int(getattr(getattr(vc, "channel", None), "id", 0) or 0)
            self.arbiter.apply(guild.id, ClaimGameShow(vch_id, mode))
            self._stop_conflicting_audio(guild)
            self.host_styles[guild.id] = host_style
            self.active[guild.id] = self._launch_show_runner(
                ctx,
                guild,
                mode=mode,
                rounds=rounds,
                topic=topic,
                use_super=use_super,
                bot_count=bot_count,
            )
        finally:
            self._starting.discard(guild.id)

    @commands.command(
        name="stage",
        aliases=("tv", "screen"),
        help="Open Capyslop's live-updating VC Stage Display card in this channel.",
    )
    @commands.guild_only()
    async def stage_cmd(self, ctx: commands.Context[commands.Bot]) -> None:
        guild = ctx.guild
        if guild is None:
            return
        if self.stage is None:
            await ui.show(
                ctx,
                ui.card("📺 Live VC Stage is not enabled on this bot.", ui.FRIENDS),
            )
            return
        snap = self.stage.current(guild.id)
        msg = await ctx.send(
            render_discord_stage(snap),
            allowed_mentions=ui.NONE,
            suppress_embeds=True,
        )
        self.stage.attach_discord_stage(guild.id, msg)

    @commands.command(
        aliases=("host", "show"),
        usage="[trivia | wyr | quip | priorities] [rounds] [bots=N]",
        brief=(
            "Host a live voice game show in VC (Trivia, WYR, Quiplash, or Priorities)."
        ),
        help=(
            "Host a live VC game show (Trivia, WYR, Quiplash, or Priorities; "
            "works with `?super`).\n"
            "Try `?gameshow trivia 3`, `wyr`, `quip`, `priorities`, or `stop`."
        ),
    )
    @commands.guild_only()
    async def gameshow(
        self, ctx: commands.Context[commands.Bot], *, args: str = ""
    ) -> None:
        use_super = ctx.guild is not None and self.tts.super_default_for(
            ctx.guild.id, ctx.author.id
        )
        await self.start_show(ctx, args, use_super=use_super)

    async def super_gameshow(
        self, ctx: commands.Context[commands.Bot], args: str = ""
    ) -> None:
        await self.start_show(ctx, args, use_super=True)

    def stop_guild(self, guild_id: int) -> bool:
        task = self.active.pop(guild_id, None)
        self.host_styles.pop(guild_id, None)
        self._close_guild_views(guild_id)
        self.arbiter.apply(guild_id, ReleaseOwner("gameshow"))
        if task is not None and not task.done():
            task.cancel()
            self.publish_stage(
                guild_id,
                activity="idle",
                phase="idle",
                title="Capyslop VC Stage",
                subtitle="Game show stopped",
                payload={},
            )
            return True
        return False

    @override
    async def cog_unload(self) -> None:
        for gid in list(self.active):
            self._close_guild_views(gid)
        for task in list(self.active.values()):
            if not task.done():
                task.cancel()
        if self.active:
            await asyncio.gather(*self.active.values(), return_exceptions=True)
        if self._cleanup_tasks:
            cleanup = list(self._cleanup_tasks)
            for t in cleanup:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*cleanup, return_exceptions=True)
            self._cleanup_tasks.clear()
        self.active.clear()
