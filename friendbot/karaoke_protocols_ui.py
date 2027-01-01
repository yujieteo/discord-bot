from __future__ import annotations

import asyncio
from collections import deque
from typing import Protocol

import discord
from discord.ext import commands

from friendbot.karaoke_models import (
    GuildKaraokeState,
    KaraokeArgs,
    KaraokeHooks,
    KaraokeTTSProtocol,
    LrcCandidate,
    QueuedKaraokeTrack,
    VoiceChannelTarget,
)
from friendbot.karaoke_search import (
    KaraokeSearchIndex,
    LatencyHidingSearchCoordinator,
)
from friendbot.karaoke_stage import KaraokeBeamServer
from friendbot.music_models import Track
from friendbot.vc_arbiter import GuildVoiceArbiter, VoiceControlBus
from friendbot.vc_stage import VCStageHub
from friendbot.voice_mixer import GuildAudioHub, VoiceMixer


class KaraokeViewCogProtocol(Protocol):
    hub: GuildAudioHub
    arbiter: GuildVoiceArbiter
    bus: VoiceControlBus
    sessions: dict[int, GuildKaraokeState]
    queues: dict[int, deque[QueuedKaraokeTrack]]

    async def enqueue_from_interaction(
        self,
        interaction: discord.Interaction,
        guild: discord.Guild,
        query: str,
        *,
        pitch_semitones: int = 0,
    ) -> str: ...

    def remove_queued_track(
        self, guild_id: int, index: int
    ) -> QueuedKaraokeTrack | None: ...

    async def refresh_controller_interaction(
        self, interaction: discord.Interaction, guild: discord.Guild
    ) -> None: ...

    async def adjust_pitch_live(
        self,
        guild: discord.Guild,
        *,
        delta: int | None = None,
        target: int | None = None,
        actor: object = None,
        channel: object = None,
    ) -> str | None: ...

    def stop_guild(self, guild_id: int, *, clear_queue: bool = True) -> bool: ...

    def nudge_lyric_offset(
        self, session_key: int, delta_sec: float
    ) -> float | None: ...

    def set_lyric_offset(self, session_key: int, offset_sec: float) -> float | None: ...

    def skip_track(self, guild_id: int, clear_all: bool = False) -> bool: ...

    async def promote_text_session_to_vc(
        self,
        guild: discord.Guild,
        channel: VoiceChannelTarget,
        controller_msg: discord.Message | None,
    ) -> str | None: ...

    async def rerender_text_session(
        self,
        session_key: int,
        *,
        pitch_delta: int | None = None,
        pitch_target: int | None = None,
        offset_delta: float | None = None,
        offset_target: float | None = None,
        channel: object = None,
        actor: object = None,
    ) -> str | None: ...


class KaraokeHostProtocol(KaraokeViewCogProtocol, Protocol):
    tts: KaraokeTTSProtocol
    stage: VCStageHub | None
    beam_server: KaraokeBeamServer | None
    search_index: KaraokeSearchIndex
    search_coordinator: LatencyHidingSearchCoordinator
    _advance_tasks: dict[int, asyncio.Task[None]]
    _queue_gen: dict[int, int]

    @property
    def hooks(self) -> KaraokeHooks: ...

    def _guild_lock(self, session_key: int) -> asyncio.Lock: ...

    def _queue(self, guild_id: int) -> deque[QueuedKaraokeTrack]: ...

    def _queue_prefetch_scope(self, guild_id: int) -> str: ...

    def _queue_prefetch_key(self, guild_id: int, entry: QueuedKaraokeTrack) -> str: ...

    def _cancel_queue_prefetch(self, guild_id: int) -> None: ...

    def _schedule_queue_prefetch(self, guild_id: int) -> None: ...

    def _public_beam_url(self, session_key: int) -> str: ...

    async def _ensure_optional_beam_server(self) -> KaraokeBeamServer | None: ...

    def _is_vc_karaoke_busy(self, guild_id: int) -> bool: ...

    def _voice_conflict_message(
        self, guild: discord.Guild, user_channel: object
    ) -> str | None: ...

    def _render_teleprompter_text(
        self, state: GuildKaraokeState, mixer: VoiceMixer
    ) -> str: ...

    def _render_text_mode_card(
        self, state: GuildKaraokeState, *, media_kind: str
    ) -> str: ...

    async def _render_text_media(
        self, state: GuildKaraokeState
    ) -> tuple[bytes, str]: ...

    def _publish_discord_stage(
        self, state: GuildKaraokeState, mixer: VoiceMixer
    ) -> None: ...

    def _schedule_queue_advance(
        self, guild: discord.Guild, finished_state: GuildKaraokeState
    ) -> None: ...

    def clear_queue(self, guild_id: int) -> int: ...

    def render_queue_text(self, session_key: int) -> str: ...

    async def toggle_pause_live(
        self, guild: discord.Guild | int, paused: bool | None = None
    ) -> str | None: ...

    async def replay_current_live(self, guild: discord.Guild) -> str | None: ...

    async def repost_live_controller(
        self, ctx: commands.Context[commands.Bot], guild: discord.Guild
    ) -> bool: ...

    async def _prepare_and_start_vc_session(
        self,
        guild: discord.Guild,
        vc: discord.VoiceClient,
        *,
        title: str,
        requester: str,
        parsed: KaraokeArgs,
        track: Track,
        lyrics_raw: str,
        chosen_lrc: LrcCandidate | None,
        status_msg: discord.Message | None,
        fallback_channel: discord.abc.Messageable | None,
        expected_gen: int | None = None,
    ) -> bool: ...

    async def _teleprompter_loop(
        self, state: GuildKaraokeState, mixer: VoiceMixer
    ) -> None: ...
