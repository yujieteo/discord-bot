import asyncio
import contextlib
import threading
from collections.abc import Callable
from typing import override

import audioop
import discord

from friendbot import kokoro_audio

FRAME_BYTES = kokoro_audio.VOICE_FRAME_BYTES
SILENCE_FRAME = b"\x00" * FRAME_BYTES
DEFAULT_MUSIC_VOLUME = 0.75
DUCK_MUSIC_VOLUME = 0.18
DUCK_ATTACK_STEP = 0.25  # smooth ~60 ms duck down per 20 ms frame
DUCK_RELEASE_STEP = 0.05  # smooth ~240 ms swell back up per 20 ms frame
DUCK_HOLD_FRAMES = 15  # 300 ms hold so music never pumps between TTS clauses
HUB_IDLE_GRACE_FRAMES = 250  # 5 s seamless handoff across rounds and songs


def _pad_frame(chunk: bytes) -> bytes:
    if len(chunk) == FRAME_BYTES:
        return chunk
    if len(chunk) > FRAME_BYTES:
        return chunk[:FRAME_BYTES]
    return chunk + b"\x00" * (FRAME_BYTES - len(chunk))


class VoiceMixer(discord.AudioSource):
    """Dual-channel PCM48 stereo mixer that ducks music smoothly under TTS/SFX."""

    def __init__(self, *, idle_grace_frames: int = 0) -> None:
        self._lock = threading.Lock()
        self._music: discord.AudioSource | None = None
        self._music_done: Callable[[], object] | None = None
        self._music_paused = False
        self._music_volume = DEFAULT_MUSIC_VOLUME
        self._current_music_gain = DEFAULT_MUSIC_VOLUME
        self._duck_hold_frames = 0
        self._music_frames = 0
        self._speech: discord.AudioSource | None = None
        self._speech_done: Callable[[], object] | None = None
        self._closed = False
        self._idle_grace_frames = max(0, idle_grace_frames)
        self._idle_remaining = 0

    def set_speech(
        self,
        source: discord.AudioSource,
        on_done: Callable[[], object] | None = None,
    ) -> None:
        old: discord.AudioSource | None = None
        old_done: Callable[[], object] | None = None
        with self._lock:
            old, old_done = self._speech, self._speech_done
            self._speech = source
            self._speech_done = on_done
            self._closed = False
            self._idle_remaining = self._idle_grace_frames
        if old is not None:
            with contextlib.suppress(Exception):
                old.cleanup()
        if old_done is not None:
            with contextlib.suppress(Exception):
                old_done()

    def stop_speech(self) -> bool:
        old: discord.AudioSource | None = None
        old_done: Callable[[], object] | None = None
        with self._lock:
            if self._speech is None:
                return False
            old, old_done = self._speech, self._speech_done
            self._speech = None
            self._speech_done = None
        if old is not None:
            with contextlib.suppress(Exception):
                old.cleanup()
        if old_done is not None:
            with contextlib.suppress(Exception):
                old_done()
        return True

    def set_music(
        self,
        source: discord.AudioSource,
        on_done: Callable[[], object] | None = None,
    ) -> None:
        old: discord.AudioSource | None = None
        old_done: Callable[[], object] | None = None
        with self._lock:
            old, old_done = self._music, self._music_done
            self._music = source
            self._music_done = on_done
            self._music_paused = False
            self._music_frames = 0
            self._closed = False
            self._idle_remaining = self._idle_grace_frames
        if old is not None:
            with contextlib.suppress(Exception):
                old.cleanup()
        if old_done is not None:
            with contextlib.suppress(Exception):
                old_done()

    def stop_speech_if(self, expected: discord.AudioSource) -> bool:
        old: discord.AudioSource | None = None
        old_done: Callable[[], object] | None = None
        with self._lock:
            if self._speech is not expected:
                return False
            old, old_done = self._speech, self._speech_done
            self._speech = None
            self._speech_done = None
        if old is not None:
            with contextlib.suppress(Exception):
                old.cleanup()
        if old_done is not None:
            with contextlib.suppress(Exception):
                old_done()
        return True

    def stop_music(self) -> bool:
        old: discord.AudioSource | None = None
        old_done: Callable[[], object] | None = None
        with self._lock:
            if self._music is None:
                return False
            old, old_done = self._music, self._music_done
            self._music = None
            self._music_done = None
            self._music_paused = False
        if old is not None:
            with contextlib.suppress(Exception):
                old.cleanup()
        if old_done is not None:
            with contextlib.suppress(Exception):
                old_done()
        return True

    def stop_music_if(self, expected: discord.AudioSource) -> bool:
        old: discord.AudioSource | None = None
        old_done: Callable[[], object] | None = None
        with self._lock:
            if self._music is not expected:
                return False
            old, old_done = self._music, self._music_done
            self._music = None
            self._music_done = None
            self._music_paused = False
        if old is not None:
            with contextlib.suppress(Exception):
                old.cleanup()
        if old_done is not None:
            with contextlib.suppress(Exception):
                old_done()
        return True

    def toggle_music_pause(self) -> bool | None:
        with self._lock:
            if self._music is None:
                return None
            self._music_paused = not self._music_paused
            return self._music_paused

    def set_music_paused(self, *, paused: bool) -> bool:
        with self._lock:
            if self._music is None:
                return False
            self._music_paused = paused
            return True

    @property
    def has_speech(self) -> bool:
        with self._lock:
            return self._speech is not None

    @property
    def has_music(self) -> bool:
        with self._lock:
            return self._music is not None

    @property
    def music_paused(self) -> bool:
        with self._lock:
            return self._music is not None and self._music_paused

    @property
    def music_frames(self) -> int:
        with self._lock:
            return self._music_frames

    @property
    def music_elapsed_seconds(self) -> float:
        return self.music_frames * 0.02

    def close(self) -> None:
        with self._lock:
            self._closed = True
        self.stop_speech()
        self.stop_music()

    @override
    def read(self) -> bytes:
        with self._lock:
            if self._closed:
                return b""
            speech = self._speech
            music = self._music
            paused = self._music_paused
            vol = self._music_volume
        if speech is None and music is None:
            with self._lock:
                if (
                    not self._closed
                    and self._speech is None
                    and self._music is None
                    and self._idle_remaining > 0
                ):
                    self._idle_remaining -= 1
                    return SILENCE_FRAME
            return b""
        speech_frame = b""
        if speech is not None:
            try:
                speech_frame = speech.read()
            except Exception:
                speech_frame = b""
            if not speech_frame:
                self._finish_speech(speech)
        music_frame = b""
        if music is not None and not paused:
            try:
                music_frame = music.read()
            except Exception:
                music_frame = b""
            if not music_frame:
                self._finish_music(music)
        if music_frame:
            with self._lock:
                self._music_frames += 1
        if speech_frame or music_frame:
            with self._lock:
                self._idle_remaining = self._idle_grace_frames
        if speech_frame:
            self._duck_hold_frames = DUCK_HOLD_FRAMES
            self._current_music_gain = max(
                DUCK_MUSIC_VOLUME,
                self._current_music_gain - DUCK_ATTACK_STEP,
            )
        elif self._duck_hold_frames > 0:
            self._duck_hold_frames -= 1
            self._current_music_gain = max(
                DUCK_MUSIC_VOLUME,
                self._current_music_gain - DUCK_ATTACK_STEP,
            )
        else:
            self._current_music_gain = min(
                vol,
                self._current_music_gain + DUCK_RELEASE_STEP,
            )
        if speech_frame and music_frame:
            ducked = audioop.mul(_pad_frame(music_frame), 2, self._current_music_gain)
            voice = audioop.mul(_pad_frame(speech_frame), 2, 0.92)
            return audioop.add(ducked, voice, 2)
        if speech_frame:
            return _pad_frame(speech_frame)
        if music_frame:
            return audioop.mul(_pad_frame(music_frame), 2, self._current_music_gain)
        with self._lock:
            still_alive = not self._closed and (
                self._speech is not None
                or self._music is not None
                or self._idle_remaining > 0
            )
            if still_alive and self._speech is None and self._music is None:
                self._idle_remaining -= 1
        return SILENCE_FRAME if still_alive else b""

    def _finish_speech(self, expected: discord.AudioSource) -> None:
        done: Callable[[], object] | None = None
        with self._lock:
            if self._speech is not expected:
                return
            self._speech = None
            done = self._speech_done
            self._speech_done = None
        with contextlib.suppress(Exception):
            expected.cleanup()
        if done is not None:
            with contextlib.suppress(Exception):
                done()

    def _finish_music(self, expected: discord.AudioSource) -> None:
        done: Callable[[], object] | None = None
        with self._lock:
            if self._music is not expected:
                return
            self._music = None
            done = self._music_done
            self._music_done = None
            self._music_paused = False
        with contextlib.suppress(Exception):
            expected.cleanup()
        if done is not None:
            with contextlib.suppress(Exception):
                done()

    @override
    def is_opus(self) -> bool:
        return False

    @override
    def cleanup(self) -> None:
        return None


class GuildAudioHub:
    """Coordinates shared VoiceMixer playback per guild across TTS, Music, and Shows."""

    def __init__(self) -> None:
        self._mixers: dict[int, VoiceMixer] = {}
        self._speech_locks: dict[int, asyncio.Lock] = {}

    def _speech_lock(self, guild_id: int) -> asyncio.Lock:
        lock = self._speech_locks.get(guild_id)
        if lock is None:
            lock = asyncio.Lock()
            self._speech_locks[guild_id] = lock
        return lock

    def mixer_for(self, guild_id: int) -> VoiceMixer:
        mixer = self._mixers.get(guild_id)
        if mixer is None:
            mixer = VoiceMixer(idle_grace_frames=HUB_IDLE_GRACE_FRAMES)
            self._mixers[guild_id] = mixer
        return mixer

    def ensure_playing(self, guild_id: int, vc: discord.VoiceClient) -> VoiceMixer:
        mixer = self.mixer_for(guild_id)
        if not vc.is_connected() or vc.is_playing() or vc.is_paused():
            return mixer
        # If the previous AudioPlayer thread is still inside send_silence()/cleanup,
        # let its on_after callback restart playback once teardown completes instead
        # of spawning a second concurrent AudioPlayer on the same VoiceClient.
        prev = getattr(vc, "_player", None)
        is_alive = getattr(prev, "is_alive", None)
        if callable(is_alive) and is_alive():
            return mixer
        try:
            loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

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

        vc.play(
            mixer,
            after=on_after,
            signal_type="music" if mixer.has_music else "voice",
        )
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

    def play_music(
        self,
        guild_id: int,
        vc: discord.VoiceClient,
        source: discord.AudioSource,
        on_done: Callable[[], object] | None = None,
    ) -> None:
        if not vc.is_connected():
            if on_done is not None:
                on_done()
            return
        mixer = self.mixer_for(guild_id)
        mixer.set_music(source, on_done=on_done)
        self.ensure_playing(guild_id, vc)

    def shutdown_guild(self, guild_id: int) -> None:
        mixer = self._mixers.pop(guild_id, None)
        self._speech_locks.pop(guild_id, None)
        if mixer is not None:
            mixer.close()
