from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping
from typing import Protocol, TypedDict

import discord
from discord.ext import commands

from friendbot import ui
from friendbot.music_models import (
    GuildMusic,
    LoopMode,
    SkipEvent,
    Track,
    format_duration,
    format_progress_bar,
)
from friendbot.music_search import ScoredCandidate, SearchCandidate
from friendbot.personas import Voice
from friendbot.storage import Store
from friendbot.tts_presets import VoiceTarget
from friendbot.vc_arbiter import GuildVoiceArbiter, VoiceControlBus
from friendbot.voice_mixer import GuildAudioHub, VoiceMixer


class MusicTTSProtocol(Protocol):
    @property
    def store(self) -> Store | None: ...

    @property
    def arbiter(self) -> GuildVoiceArbiter: ...

    @property
    def bus(self) -> VoiceControlBus: ...

    @property
    def voices(self) -> MutableMapping[tuple[int, int], tuple[str, Voice]]: ...

    @property
    def autotts_users(self) -> dict[tuple[int, int], bool]: ...

    def register_activity_check(self, check: Callable[[int], bool]) -> None: ...

    def voice_for(self, guild_id: int, user_id: int) -> tuple[str, Voice]: ...

    def filter_for(self, guild_id: int, user_id: int) -> str: ...

    def set_filter_pref(
        self, guild_id: int, user_id: int, filter_name: str
    ) -> None: ...

    def super_default_for(self, guild_id: int, user_id: int) -> bool: ...

    def set_super_pref(self, guild_id: int, user_id: int, *, enabled: bool) -> None: ...

    def _effective_super(
        self, guild_id: int, user_id: int, *, explicit: bool
    ) -> bool: ...

    async def ensure_voice(
        self, ctx: commands.Context[commands.Bot]
    ) -> discord.VoiceClient | None: ...

    async def _connect_channel(
        self, guild: discord.Guild, channel: VoiceTarget
    ) -> discord.VoiceClient | None: ...

    def _ensure_worker(self, guild: discord.Guild) -> None: ...

    async def speak_now(
        self,
        guild: discord.Guild,
        text: str,
        *,
        voice: Voice | None = None,
        use_super: bool = False,
        filter_name: str = "",
        prepared_pcm: bytes | None = None,
    ) -> None: ...


class MusicCogProtocol(Protocol):
    @property
    def tts(self) -> MusicTTSProtocol: ...

    @property
    def hub(self) -> GuildAudioHub: ...

    @property
    def store(self) -> Store | None: ...

    @property
    def arbiter(self) -> GuildVoiceArbiter: ...

    @property
    def bus(self) -> VoiceControlBus: ...

    @property
    def guilds(self) -> Mapping[int, GuildMusic]: ...

    def can_post_in(self, channel: object) -> bool: ...

    def _state(self, guild_id: int) -> GuildMusic: ...

    def set_loop_mode(self, guild: discord.Guild, mode: LoopMode) -> LoopMode: ...

    def toggle_shuffle(
        self,
        guild: discord.Guild,
        *,
        enabled: bool | None = None,
        reshuffle: bool = False,
    ) -> tuple[bool, int]: ...

    def remove_queued_track(self, guild: discord.Guild, index: int) -> Track | None: ...

    def bump_queued_track(self, guild: discord.Guild, index: int) -> Track | None: ...

    def seek_track(
        self, guild: discord.Guild, target_seconds: float
    ) -> float | None: ...

    def clear_queue_only(self, guild: discord.Guild) -> int: ...

    def skip_track(
        self,
        guild: discord.Guild | int,
        clear_all: bool = False,
        *,
        skipped_by: str = "",
        skipped_by_id: int = 0,
        via: str = "",
    ) -> bool: ...

    def last_skip_event(self, guild_id: int) -> SkipEvent | None: ...

    def stop_guild(
        self, guild: discord.Guild | int, *, retire_controller: bool = True
    ) -> None: ...

    def save_current_queue_as_playlist(
        self,
        guild: discord.Guild,
        name: str,
        *,
        owner_id: int,
        owner_name: str,
    ) -> str: ...

    def add_current_track_to_playlist(
        self,
        guild: discord.Guild,
        name: str,
        *,
        actor_id: int,
        actor_name: str,
    ) -> str: ...

    async def add_query_to_playlist(
        self,
        guild: discord.Guild,
        name: str,
        query: str,
        *,
        actor_id: int,
        actor_name: str,
    ) -> str: ...

    async def play_saved_playlist_from_interaction(
        self,
        interaction: discord.Interaction,
        guild: discord.Guild,
        name: str,
        *,
        shuffle: bool = False,
    ) -> str | None: ...

    async def _announce_skip(
        self, channel: discord.abc.Messageable | None, ev: SkipEvent
    ) -> None: ...

    async def refresh_controller(
        self, guild: discord.Guild, *, force_view: bool = False
    ) -> None: ...

    async def edit_controller_interaction(
        self, interaction: discord.Interaction, guild: discord.Guild
    ) -> None: ...

    async def enqueue_from_interaction(
        self,
        interaction: discord.Interaction,
        guild: discord.Guild,
        query: str,
        *,
        play_next: bool = False,
        allow_disambiguate: bool = False,
        force_picker: bool = False,
    ) -> str | None: ...

    async def enqueue_candidate_from_interaction(
        self,
        interaction: discord.Interaction,
        guild: discord.Guild,
        candidate: SearchCandidate,
        *,
        alternatives: tuple[SearchCandidate, ...] = (),
        query: str = "",
        play_next: bool = False,
        requested_movement: int | None = None,
    ) -> str | None: ...

    async def replace_track_from_interaction(
        self,
        interaction: discord.Interaction,
        guild: discord.Guild,
        target_url: str,
        candidate: SearchCandidate,
        *,
        alternatives: tuple[SearchCandidate, ...] = (),
        query: str = "",
        requested_movement: int | None = None,
    ) -> str | None: ...


class _EditWebhookKwargs(TypedDict, total=False):
    content: str | None
    view: discord.ui.View | None
    allowed_mentions: discord.AllowedMentions


class _EditRegularKwargs(_EditWebhookKwargs, total=False):
    suppress: bool


async def _edit_controller_message(
    msg: discord.Message,
    *,
    content: str | None = discord.utils.MISSING,
    view: discord.ui.View | None = discord.utils.MISSING,
    allowed_mentions: discord.AllowedMentions | None = None,
) -> None:
    """Edit the live music controller while keeping link embeds suppressed."""
    if isinstance(msg, (discord.WebhookMessage, discord.InteractionMessage)):
        wh_kwargs: _EditWebhookKwargs = {}
        if content is not discord.utils.MISSING:
            wh_kwargs["content"] = content
        if view is not discord.utils.MISSING:
            wh_kwargs["view"] = view
        if allowed_mentions is not None and content is not discord.utils.MISSING:
            wh_kwargs["allowed_mentions"] = allowed_mentions
        await msg.edit(**wh_kwargs)
        return
    reg_kwargs: _EditRegularKwargs = {"suppress": True}
    if content is not discord.utils.MISSING:
        reg_kwargs["content"] = content
    if view is not discord.utils.MISSING:
        reg_kwargs["view"] = view
    if allowed_mentions is not None and content is not discord.utils.MISSING:
        reg_kwargs["allowed_mentions"] = allowed_mentions
    await msg.edit(**reg_kwargs)


def _format_mode_badges(state: GuildMusic) -> list[str]:
    badges: list[str] = []
    if state.loop_mode == "single":
        badges.append("🔂 **Loop: Single**")
    elif state.loop_mode == "all":
        badges.append("🔁 **Loop: All**")
    if state.shuffle:
        badges.append("🔀 **Shuffle: ON**")
    return badges


def _render_now_playing_lines(
    state: GuildMusic, mixer: VoiceMixer, mode_badges: list[str]
) -> list[str]:
    if state.current is not None:
        status = "⏸️ **Paused**" if mixer.music_paused else "▶️ **Now Playing**"
        link = (
            f"[{state.current.title}](<{state.current.webpage_url.strip('<>')}>)"
            if state.current.webpage_url
            else state.current.title
        )
        progress = format_progress_bar(
            state.current_seek_offset + mixer.music_elapsed_seconds,
            state.current.duration,
        )
        meta = f"{progress} · requested by **{state.current.requester}**"
        if mode_badges:
            meta += " · " + " · ".join(mode_badges)
        return [f"{status}: {link}", meta]
    if state.queue:
        header = "🎵 **Loading next track…**"
        if mode_badges:
            header += " · " + " · ".join(mode_badges)
        return [header]
    lines = [
        "🎵 **Music & Voice Studio** — click **🎵 Add Song** or "
        "**🎙️ Voice & Super** below."
    ]
    if mode_badges:
        lines.append(" · ".join(mode_badges))
    return lines


def render_controller_text(state: GuildMusic, mixer: VoiceMixer) -> str:
    mode_badges = _format_mode_badges(state)
    lines = _render_now_playing_lines(state, mixer, mode_badges)
    if state.queue:
        lines.append("")
        total_dur = sum(t.duration for t in state.queue if t.duration > 0)
        dur_suffix = f" · {format_duration(total_dur)}" if total_dur > 0 else ""
        lines.append(f"**Up next ({len(state.queue)}{dur_suffix}):**")
        for idx, item in enumerate(list(state.queue)[:10], start=1):
            lines.append(
                f"`{idx}.` {item.title} (`{format_duration(item.duration)}`) — "
                f"{item.requester}"
            )
        extra = len(state.queue) - 10
        if extra > 0:
            lines.append(f"-# …and {extra} more in queue")
    if state.last_notice:
        lines.append("")
        lines.append(f"-# {state.last_notice}")
    return "\n".join(lines)


def music_actions(*, paused: bool = False) -> tuple[ui.Action, ...]:
    return (
        ui.Action("▶️ Resume" if paused else "⏸️ Pause", "pause", main=True),
        ui.Action("⏭️ Skip", "skip"),
        ui.Action("📜 Queue", "queue"),
        ui.Action("⏹️ Stop", "stop"),
    )


def _format_candidate_option_desc(
    cand: SearchCandidate, scored: ScoredCandidate | None = None
) -> str:
    parts = [format_duration(cand.duration)]
    if cand.channel:
        parts.append(cand.channel)
    if scored is not None and scored.badges:
        parts.append(" · ".join(scored.badges[:2]))
    return " · ".join(parts)[:100]
