from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable

import discord

from friendbot.voice_bus import VoiceMixer
from friendbot.voice_frame_mix import HUB_IDLE_GRACE_FRAMES
from friendbot.voice_limiter import (
    SAMPLES_PER_CHANNEL,
    NonBlockingAudioSource,
    PrecisionAudioPlayer,
    _channel_target_bitrate_kbps,
    _sync_opus_signal_type,
    passthrough_tolerance_db_for_bitrate,
)


def _current_running_loop() -> asyncio.AbstractEventLoop | None:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


def _player_still_alive(vc: discord.VoiceClient) -> bool:
    prev = getattr(vc, "_player", None)
    is_alive = getattr(prev, "is_alive", None)
    return callable(is_alive) and bool(is_alive())


def _launch_mixer_player(
    vc: discord.VoiceClient,
    mixer: VoiceMixer,
    on_after: Callable[[Exception | None], object],
) -> None:
    mixer.reset_opus_flag()
    music_active = mixer.has_music
    if type(vc) is discord.VoiceClient:
        target_kbps = _channel_target_bitrate_kbps(vc) if music_active else 128
        vc.encoder = discord.opus.Encoder(
            application="audio",
            bitrate=target_kbps,
            fec=not music_active,
            expected_packet_loss=0.01 if music_active else 0.10,
            bandwidth="full",
            signal_type="music" if music_active else "voice",
        )
        _sync_opus_signal_type(vc, music_active=music_active)
        player = PrecisionAudioPlayer(mixer, vc, after=on_after)
        vc._player = player
        player.start()
    else:
        vc.play(
            mixer,
            after=on_after,
            signal_type="music" if music_active else "voice",
        )
        _sync_opus_signal_type(vc, music_active=music_active)


class GuildAudioHub:
    """Coordinates shared VoiceMixer playback per guild across TTS, Music, and Shows."""

    def __init__(self) -> None:
        self._mixers: dict[int, VoiceMixer] = {}
        self._speech_locks: dict[int, asyncio.Lock] = {}
        self._voice_clients: dict[int, discord.VoiceClient] = {}

    def _speech_lock(self, guild_id: int) -> asyncio.Lock:
        lock = self._speech_locks.get(guild_id)
        if lock is None:
            lock = asyncio.Lock()
            self._speech_locks[guild_id] = lock
        return lock

    def _on_mixer_unpaused(self, guild_id: int) -> None:
        vc = self._voice_clients.get(guild_id)
        if vc is not None and vc.is_connected():
            self.ensure_playing(guild_id, vc)

    def _prime_guild_encoder(self, guild_id: int, pcm48: bytes) -> None:
        vc = self._voice_clients.get(guild_id)
        encoder = getattr(vc, "encoder", None) if vc is not None else None
        if encoder is None:
            return
        encode_fn = getattr(encoder, "encode", None)
        samples_per_frame = getattr(encoder, "SAMPLES_PER_FRAME", SAMPLES_PER_CHANNEL)
        if callable(encode_fn):
            with contextlib.suppress(Exception):
                encode_fn(pcm48, samples_per_frame)

    def mixer_for(self, guild_id: int) -> VoiceMixer:
        mixer = self._mixers.get(guild_id)
        if mixer is None:
            mixer = VoiceMixer(idle_grace_frames=HUB_IDLE_GRACE_FRAMES)
            mixer.set_unpause_callback(
                lambda gid=guild_id: self._on_mixer_unpaused(gid)
            )
            mixer.set_encode_primer(
                lambda pcm, gid=guild_id: self._prime_guild_encoder(gid, pcm)
            )
            self._mixers[guild_id] = mixer
        return mixer

    def ensure_playing(self, guild_id: int, vc: discord.VoiceClient) -> VoiceMixer:
        mixer = self.mixer_for(guild_id)
        if not vc.is_connected():
            return mixer
        self._voice_clients[guild_id] = vc
        if vc.is_playing() or vc.is_paused():
            _sync_opus_signal_type(vc, music_active=mixer.has_music)
            return mixer
        if _player_still_alive(vc):
            return mixer
        loop = _current_running_loop()

        def _recover() -> None:
            if not vc.is_connected():
                mixer.stop_speech()
                mixer.stop_music()
                return
            if mixer.has_speech or (mixer.has_music and not mixer.music_paused):
                self.ensure_playing(guild_id, vc)

        def on_after(_error: Exception | None) -> None:
            if loop is not None and not loop.is_closed():
                loop.call_soon_threadsafe(_recover)
            else:
                _recover()

        _launch_mixer_player(vc, mixer, on_after)
        return mixer

    async def play_speech(
        self, guild_id: int, vc: discord.VoiceClient, source: discord.AudioSource
    ) -> None:
        if not vc.is_connected():
            return
        async with self._speech_lock(guild_id):
            if not vc.is_connected():
                return
            loop = asyncio.get_running_loop()
            done = asyncio.Event()
            mixer = self.mixer_for(guild_id)
            mixer.set_speech(
                source, on_done=lambda: loop.call_soon_threadsafe(done.set)
            )
            self.ensure_playing(guild_id, vc)
            try:
                await done.wait()
            finally:
                mixer.stop_speech_if(source)
                if vc.is_connected():
                    _sync_opus_signal_type(vc, music_active=mixer.has_music)

    def play_music(
        self,
        guild_id: int,
        vc: discord.VoiceClient,
        source: discord.AudioSource,
        on_done: Callable[[], object] | None = None,
        *,
        gain_db: float | None = None,
        passthrough_tolerance_db: float | None = None,
    ) -> None:
        if not vc.is_connected():
            if on_done is not None:
                on_done()
            return
        mixer = self.mixer_for(guild_id)
        wrapped: discord.AudioSource = (
            NonBlockingAudioSource(source)
            if isinstance(source, discord.FFmpegAudio)
            else source
        )
        tol = (
            passthrough_tolerance_db
            if passthrough_tolerance_db is not None
            else passthrough_tolerance_db_for_bitrate(_channel_target_bitrate_kbps(vc))
        )
        mixer.set_music(
            wrapped,
            on_done=on_done,
            gain_db=gain_db,
            passthrough_tolerance_db=tol,
        )
        self.ensure_playing(guild_id, vc)
        _sync_opus_signal_type(vc, music_active=True)

    def shutdown_guild(self, guild_id: int) -> None:
        mixer = self._mixers.pop(guild_id, None)
        self._speech_locks.pop(guild_id, None)
        self._voice_clients.pop(guild_id, None)
        if mixer is not None:
            mixer.set_unpause_callback(None)
            mixer.set_encode_primer(None)
            mixer.close()

    def shutdown_all(self) -> None:
        guild_ids = (
            set(self._mixers) | set(self._speech_locks) | set(self._voice_clients)
        )
        for guild_id in list(guild_ids):
            self.shutdown_guild(guild_id)
