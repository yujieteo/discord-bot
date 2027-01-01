"""Sans-I/O algebraic typestate kernels for Capyslop's coupled VC arbiter and workers.

Illegal cross-subsystem states (such as simultaneous Music + GameShow ownership in one
guild, or TTS idle-disconnecting an active GameShow) are unrepresentable by construction
and exhaustively checked by ``basedpyright`` via ``match`` + ``typing.assert_never``.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from typing import Literal, Protocol, assert_never

log = logging.getLogger(__name__)

ActivityOwner = Literal["music", "karaoke", "gameshow"]


@dataclass(frozen=True, slots=True)
class Disconnected:
    """Bot is not connected to any voice channel in this guild."""


@dataclass(frozen=True, slots=True)
class IdleInVC:
    """Bot is connected to ``channel_id`` with no exclusive activity owner."""

    channel_id: int


@dataclass(frozen=True, slots=True)
class MusicOwned:
    """Music player owns the guild voice session."""

    channel_id: int
    paused: bool = False


@dataclass(frozen=True, slots=True)
class KaraokeOwned:
    """Live VC karaoke owns the guild voice session."""

    channel_id: int
    paused: bool = False


@dataclass(frozen=True, slots=True)
class GameShowOwned:
    """A live voice game show owns the guild voice session."""

    channel_id: int
    mode: str = "show"


GuildVoiceState = Disconnected | IdleInVC | MusicOwned | KaraokeOwned | GameShowOwned


@dataclass(frozen=True, slots=True)
class ConnectVC:
    channel_id: int


@dataclass(frozen=True, slots=True)
class ClaimMusic:
    channel_id: int


@dataclass(frozen=True, slots=True)
class ClaimKaraoke:
    channel_id: int


@dataclass(frozen=True, slots=True)
class ClaimGameShow:
    channel_id: int
    mode: str = "show"


@dataclass(frozen=True, slots=True)
class ReleaseOwner:
    owner: ActivityOwner


@dataclass(frozen=True, slots=True)
class SetOwnerPaused:
    owner: Literal["music", "karaoke"]
    paused: bool


@dataclass(frozen=True, slots=True)
class TtsIdleTimeout:
    pass


@dataclass(frozen=True, slots=True)
class VoiceChannelEmpty:
    pass


@dataclass(frozen=True, slots=True)
class BotDisconnected:
    pass


@dataclass(frozen=True, slots=True)
class BotMovedToEmpty:
    channel_id: int


GuildVoiceEvent = (
    ConnectVC
    | ClaimMusic
    | ClaimKaraoke
    | ClaimGameShow
    | ReleaseOwner
    | SetOwnerPaused
    | TtsIdleTimeout
    | VoiceChannelEmpty
    | BotDisconnected
    | BotMovedToEmpty
)


@dataclass(frozen=True, slots=True)
class StopMusicEffect:
    pass


@dataclass(frozen=True, slots=True)
class StopKaraokeEffect:
    pass


@dataclass(frozen=True, slots=True)
class StopGameShowEffect:
    pass


@dataclass(frozen=True, slots=True)
class StopTtsEffect:
    pass


@dataclass(frozen=True, slots=True)
class ShutdownMixerEffect:
    pass


@dataclass(frozen=True, slots=True)
class DisconnectVCEffect:
    pass


@dataclass(frozen=True, slots=True)
class PublishStageIdleEffect:
    pass


@dataclass(frozen=True, slots=True)
class EnsureAudioPlayingEffect:
    pass


ArbiterEffect = (
    StopMusicEffect
    | StopKaraokeEffect
    | StopGameShowEffect
    | StopTtsEffect
    | ShutdownMixerEffect
    | DisconnectVCEffect
    | PublishStageIdleEffect
    | EnsureAudioPlayingEffect
)

_STOP_BY_OWNER: dict[ActivityOwner, tuple[ArbiterEffect, ...]] = {
    "music": (StopMusicEffect(),),
    "karaoke": (StopKaraokeEffect(),),
    "gameshow": (StopGameShowEffect(),),
}
_SWEEP_OTHER_OWNERS: dict[ActivityOwner, tuple[ArbiterEffect, ...]] = {
    "music": (StopKaraokeEffect(), StopGameShowEffect()),
    "karaoke": (StopMusicEffect(), StopGameShowEffect()),
    "gameshow": (StopMusicEffect(), StopKaraokeEffect()),
}
_TEARDOWN_KEEP_VC: tuple[ArbiterEffect, ...] = (
    StopTtsEffect(),
    StopMusicEffect(),
    StopKaraokeEffect(),
    StopGameShowEffect(),
    ShutdownMixerEffect(),
    PublishStageIdleEffect(),
)
_TEARDOWN_DISCONNECT: tuple[ArbiterEffect, ...] = (
    *_TEARDOWN_KEEP_VC,
    DisconnectVCEffect(),
)
_PUBLISH_IDLE: tuple[ArbiterEffect, ...] = (PublishStageIdleEffect(),)
_ENSURE_PLAYING: tuple[ArbiterEffect, ...] = (EnsureAudioPlayingEffect(),)
_DISCONNECTED = Disconnected()


def owner_of(state: GuildVoiceState) -> ActivityOwner | None:
    match state:
        case Disconnected() | IdleInVC():
            return None
        case MusicOwned():
            return "music"
        case KaraokeOwned():
            return "karaoke"
        case GameShowOwned():
            return "gameshow"
        case _:
            assert_never(state)


def _stop_other_effects(
    state: GuildVoiceState, incoming: ActivityOwner
) -> tuple[ArbiterEffect, ...]:
    current = owner_of(state)
    return () if current is None or current == incoming else _STOP_BY_OWNER[current]


def step_guild_voice(
    state: GuildVoiceState, event: GuildVoiceEvent
) -> tuple[GuildVoiceState, tuple[ArbiterEffect, ...]]:
    """Total pure transition function for one guild's voice-session ownership.

    >>> step_guild_voice(MusicOwned(10), ClaimKaraoke(10))
    (KaraokeOwned(channel_id=10, paused=False), (StopMusicEffect(),))
    >>> step_guild_voice(GameShowOwned(10, "trivia"), TtsIdleTimeout())
    (GameShowOwned(channel_id=10, mode='trivia'), ())
    """
    match event:
        case ConnectVC(channel_id=cid):
            match state:
                case Disconnected() | IdleInVC():
                    return IdleInVC(cid), ()
                case MusicOwned(paused=p):
                    return MusicOwned(cid, paused=p), ()
                case KaraokeOwned(paused=p):
                    return KaraokeOwned(cid, paused=p), ()
                case GameShowOwned(mode=m):
                    return GameShowOwned(cid, mode=m), ()
                case _:
                    assert_never(state)
        case ClaimMusic(channel_id=cid):
            paused = state.paused if isinstance(state, MusicOwned) else False
            return MusicOwned(cid, paused=paused), _stop_other_effects(state, "music")
        case ClaimKaraoke(channel_id=cid):
            return KaraokeOwned(cid, paused=False), _stop_other_effects(
                state, "karaoke"
            )
        case ClaimGameShow(channel_id=cid, mode=mode):
            return GameShowOwned(cid, mode=mode), _stop_other_effects(state, "gameshow")
        case ReleaseOwner(owner=owner):
            if owner_of(state) == owner and not isinstance(state, Disconnected):
                return IdleInVC(state.channel_id), _PUBLISH_IDLE
            return state, ()
        case SetOwnerPaused(owner=owner, paused=paused):
            eff = () if paused else _ENSURE_PLAYING
            if owner == "music" and isinstance(state, MusicOwned):
                return MusicOwned(state.channel_id, paused=paused), eff
            if owner == "karaoke" and isinstance(state, KaraokeOwned):
                return KaraokeOwned(state.channel_id, paused=paused), eff
            return state, ()
        case TtsIdleTimeout():
            if isinstance(state, IdleInVC):
                return _DISCONNECTED, _TEARDOWN_DISCONNECT
            return state, ()
        case VoiceChannelEmpty() | BotMovedToEmpty():
            if isinstance(state, Disconnected):
                return _DISCONNECTED, ()
            return _DISCONNECTED, _TEARDOWN_DISCONNECT
        case BotDisconnected():
            if isinstance(state, Disconnected):
                return _DISCONNECTED, ()
            return _DISCONNECTED, _TEARDOWN_KEEP_VC
        case _:
            assert_never(event)


class GuildVoiceArbiter:
    """Per-guild runtime holder around the pure ``step_guild_voice`` kernel."""

    __slots__ = ("_states",)

    def __init__(self) -> None:
        self._states: dict[int, GuildVoiceState] = {}

    def state_of(self, guild_id: int) -> GuildVoiceState:
        return self._states.get(guild_id, _DISCONNECTED)

    def owner_of(self, guild_id: int) -> ActivityOwner | None:
        return owner_of(self.state_of(guild_id))

    def can_idle_disconnect(self, guild_id: int) -> bool:
        return isinstance(self.state_of(guild_id), IdleInVC | Disconnected)

    def apply(
        self, guild_id: int, event: GuildVoiceEvent
    ) -> tuple[GuildVoiceState, tuple[ArbiterEffect, ...]]:
        nxt, effects = step_guild_voice(self.state_of(guild_id), event)
        if isinstance(nxt, Disconnected):
            self._states.pop(guild_id, None)
        else:
            self._states[guild_id] = nxt
        return nxt, effects

    def clear_guild(self, guild_id: int) -> None:
        self._states.pop(guild_id, None)


@dataclass(frozen=True, slots=True)
class ArbiterEffectHandlers:
    """Typed guild-ID-keyed callbacks invoked by ``dispatch_effects``."""

    stop_music: Callable[[int], object] | None = None
    stop_karaoke: Callable[[int], object] | None = None
    stop_gameshow: Callable[[int], object] | None = None
    stop_tts: Callable[[int], object] | None = None
    shutdown_mixer: Callable[[int], object] | None = None
    disconnect_vc: Callable[[int], object] | None = None
    publish_stage_idle: Callable[[int], object] | None = None
    ensure_audio_playing: Callable[[int], object] | None = None


def _handler_for(
    effect: ArbiterEffect, handlers: ArbiterEffectHandlers
) -> Callable[[int], object] | None:
    handler: Callable[[int], object] | None
    match effect:
        case StopMusicEffect():
            handler = handlers.stop_music
        case StopKaraokeEffect():
            handler = handlers.stop_karaoke
        case StopGameShowEffect():
            handler = handlers.stop_gameshow
        case StopTtsEffect():
            handler = handlers.stop_tts
        case ShutdownMixerEffect():
            handler = handlers.shutdown_mixer
        case DisconnectVCEffect():
            handler = handlers.disconnect_vc
        case PublishStageIdleEffect():
            handler = handlers.publish_stage_idle
        case EnsureAudioPlayingEffect():
            handler = handlers.ensure_audio_playing
        case _:
            assert_never(effect)
    return handler


def dispatch_effects(
    guild_id: int,
    effects: Sequence[ArbiterEffect],
    handlers: ArbiterEffectHandlers,
) -> tuple[ArbiterEffect, ...]:
    """Execute each emitted ``ArbiterEffect`` through typed ``handlers``.

    >>> log_calls: list[tuple[str, int]] = []
    >>> handlers = ArbiterEffectHandlers(
    ...     stop_music=lambda gid: log_calls.append(("music", gid)),
    ...     publish_stage_idle=lambda gid: log_calls.append(("idle", gid)),
    ... )
    >>> _, effects = step_guild_voice(MusicOwned(10), ClaimKaraoke(10))
    >>> dispatch_effects(42, effects, handlers)
    (StopMusicEffect(),)
    >>> log_calls
    [('music', 42)]
    """
    executed: list[ArbiterEffect] = []
    for effect in effects:
        handler = _handler_for(effect, handlers)
        if handler is None:
            continue
        try:
            handler(guild_id)
        except Exception:
            log.warning(
                "Arbiter effect %s failed for guild %s",
                type(effect).__name__,
                guild_id,
                exc_info=True,
            )
        executed.append(effect)
    return tuple(executed)


class SkipMusicHandler(Protocol):
    def __call__(
        self,
        guild_id: int,
        /,
        *,
        clear_all: bool = False,
        skipped_by: str = "",
        skipped_by_id: int = 0,
        via: str = "",
    ) -> bool: ...


class VoiceControlBus:
    """Shared typed control bus connecting voice cogs around ``GuildVoiceArbiter``.

    All cross-cog teardown and playback controls are keyed by ``guild_id: int``
    and dispatched exhaustively from ``ArbiterEffect`` tuples.

    >>> bus = VoiceControlBus()
    >>> stopped: list[tuple[str, int]] = []
    >>> bus.register_music(stop=lambda gid: stopped.append(("music", gid)))
    >>> bus.register_karaoke(stop=lambda gid: stopped.append(("karaoke", gid)) is None)
    >>> bus.apply(7, ClaimMusic(100))
    (MusicOwned(channel_id=100, paused=False), ())
    >>> bus.apply(7, ClaimKaraoke(100))
    (KaraokeOwned(channel_id=100, paused=False), (StopMusicEffect(),))
    >>> stopped
    [('music', 7)]
    """

    __slots__ = (
        "_handlers",
        "_karaoke_queue_text",
        "_on_music_skip",
        "_pause_karaoke",
        "_skip_karaoke",
        "_skip_music",
        "arbiter",
    )

    def __init__(self, arbiter: GuildVoiceArbiter | None = None) -> None:
        self.arbiter: GuildVoiceArbiter = arbiter or GuildVoiceArbiter()
        self._handlers = ArbiterEffectHandlers()
        self._skip_music: SkipMusicHandler | None = None
        self._on_music_skip: Callable[[int, object], Awaitable[None]] | None = None
        self._skip_karaoke: Callable[[int, bool], bool] | None = None
        self._pause_karaoke: (
            Callable[[int, bool | None], Awaitable[str | None]] | None
        ) = None
        self._karaoke_queue_text: Callable[[int], str] | None = None

    @property
    def handlers(self) -> ArbiterEffectHandlers:
        return self._handlers

    def register_tts(
        self,
        *,
        stop_tts: Callable[[int], object] | None = None,
        shutdown_mixer: Callable[[int], object] | None = None,
        disconnect_vc: Callable[[int], object] | None = None,
        publish_stage_idle: Callable[[int], object] | None = None,
        ensure_audio_playing: Callable[[int], object] | None = None,
    ) -> None:
        cur = self._handlers
        self._handlers = replace(
            cur,
            stop_tts=stop_tts or cur.stop_tts,
            shutdown_mixer=shutdown_mixer or cur.shutdown_mixer,
            disconnect_vc=disconnect_vc or cur.disconnect_vc,
            publish_stage_idle=publish_stage_idle or cur.publish_stage_idle,
            ensure_audio_playing=ensure_audio_playing or cur.ensure_audio_playing,
        )

    def register_music(
        self,
        *,
        stop: Callable[[int], object] | None = None,
        skip: SkipMusicHandler | None = None,
        on_skip: Callable[[int, object], Awaitable[None]] | None = None,
    ) -> None:
        if stop is not None:
            self._handlers = replace(self._handlers, stop_music=stop)
        self._skip_music = skip or self._skip_music
        self._on_music_skip = on_skip or self._on_music_skip

    def register_karaoke(
        self,
        *,
        stop: Callable[[int], bool] | None = None,
        skip: Callable[[int, bool], bool] | None = None,
        pause: Callable[[int, bool | None], Awaitable[str | None]] | None = None,
        queue_text: Callable[[int], str] | None = None,
    ) -> None:
        if stop is not None:
            self._handlers = replace(self._handlers, stop_karaoke=stop)
        self._skip_karaoke = skip or self._skip_karaoke
        self._pause_karaoke = pause or self._pause_karaoke
        self._karaoke_queue_text = queue_text or self._karaoke_queue_text

    def register_gameshow(self, *, stop: Callable[[int], bool] | None = None) -> None:
        if stop is not None:
            self._handlers = replace(self._handlers, stop_gameshow=stop)

    def apply(
        self, guild_id: int, event: GuildVoiceEvent
    ) -> tuple[GuildVoiceState, tuple[ArbiterEffect, ...]]:
        nxt, effects = self.arbiter.apply(guild_id, event)
        dispatch_effects(guild_id, effects, self._handlers)
        return nxt, effects

    def claim_owner(
        self, guild_id: int, event: ClaimMusic | ClaimKaraoke | ClaimGameShow
    ) -> tuple[GuildVoiceState, tuple[ArbiterEffect, ...]]:
        prev_owner = self.arbiter.owner_of(guild_id)
        nxt, effects = self.arbiter.apply(guild_id, event)
        new_owner = owner_of(nxt)
        if effects:
            dispatch_effects(guild_id, effects, self._handlers)
        elif prev_owner is None and new_owner is not None:
            dispatch_effects(guild_id, _SWEEP_OTHER_OWNERS[new_owner], self._handlers)
        return nxt, effects

    def dispatch_teardown(
        self, guild_id: int, *, disconnect: bool
    ) -> tuple[ArbiterEffect, ...]:
        effects = _TEARDOWN_DISCONNECT if disconnect else _TEARDOWN_KEEP_VC
        return dispatch_effects(guild_id, effects, self._handlers)

    def stop_karaoke(self, guild_id: int) -> bool:
        handler = self._handlers.stop_karaoke
        return bool(handler(guild_id)) if handler is not None else False

    def skip_music(
        self,
        guild_id: int,
        *,
        clear_all: bool = False,
        skipped_by: str = "",
        skipped_by_id: int = 0,
        via: str = "",
    ) -> bool:
        if self._skip_music is None:
            return False
        return bool(
            self._skip_music(
                guild_id,
                clear_all=clear_all,
                skipped_by=skipped_by,
                skipped_by_id=skipped_by_id,
                via=via,
            )
        )

    async def notify_music_skip(self, guild_id: int, channel: object = None) -> None:
        if self._on_music_skip is not None:
            await self._on_music_skip(guild_id, channel)

    def skip_karaoke(self, guild_id: int, *, clear_all: bool = False) -> bool:
        fn = self._skip_karaoke
        return bool(fn(guild_id, clear_all)) if fn is not None else False

    async def pause_karaoke(
        self, guild_id: int, *, paused: bool | None = None
    ) -> str | None:
        fn = self._pause_karaoke
        return await fn(guild_id, paused) if fn is not None else None

    def karaoke_queue_text(self, guild_id: int) -> str | None:
        fn = self._karaoke_queue_text
        return fn(guild_id) if fn is not None else None


def resolve_voice_bus(
    owner: object, bus: VoiceControlBus | None = None
) -> VoiceControlBus:
    """Return an explicit ``bus``, reuse ``owner.bus``, or wrap ``owner.arbiter``."""
    if bus is not None:
        return bus
    existing = getattr(owner, "bus", None)
    if isinstance(existing, VoiceControlBus):
        return existing
    raw_arbiter = getattr(owner, "arbiter", None)
    arbiter = (
        raw_arbiter
        if isinstance(raw_arbiter, GuildVoiceArbiter)
        else GuildVoiceArbiter()
    )
    return VoiceControlBus(arbiter)


@dataclass(frozen=True, slots=True)
class WorkerStopped:
    pass


@dataclass(frozen=True, slots=True)
class WorkerStarting:
    generation: int


@dataclass(frozen=True, slots=True)
class WorkerReady:
    generation: int


WorkerState = WorkerStopped | WorkerStarting | WorkerReady


@dataclass(frozen=True, slots=True)
class WorkerStartRequested:
    pass


@dataclass(frozen=True, slots=True)
class WorkerBecameReady:
    generation: int


@dataclass(frozen=True, slots=True)
class WorkerStartCancelledOrTimedOut:
    generation: int


@dataclass(frozen=True, slots=True)
class WorkerProcessExited:
    generation: int


@dataclass(frozen=True, slots=True)
class WorkerStopRequested:
    pass


WorkerEvent = (
    WorkerStartRequested
    | WorkerBecameReady
    | WorkerStartCancelledOrTimedOut
    | WorkerProcessExited
    | WorkerStopRequested
)


@dataclass(frozen=True, slots=True)
class SpawnProcessEffect:
    generation: int


@dataclass(frozen=True, slots=True)
class TerminateProcessEffect:
    pass


@dataclass(frozen=True, slots=True)
class FailPendingEffect:
    pass


WorkerEffect = SpawnProcessEffect | TerminateProcessEffect | FailPendingEffect

_WORKER_STOPPED = WorkerStopped()
_WORKER_ABORT: tuple[WorkerEffect, ...] = (
    TerminateProcessEffect(),
    FailPendingEffect(),
)


def step_worker(
    state: WorkerState, event: WorkerEvent, *, next_generation: int
) -> tuple[WorkerState, tuple[WorkerEffect, ...]]:
    """Total pure transition function for managed subprocess workers."""
    match event:
        case WorkerStartRequested():
            if isinstance(state, WorkerStopped):
                return WorkerStarting(next_generation), (
                    SpawnProcessEffect(next_generation),
                )
            return state, ()
        case WorkerBecameReady(generation=gen):
            if isinstance(state, WorkerStarting) and state.generation == gen:
                return WorkerReady(gen), ()
            return state, ()
        case WorkerStartCancelledOrTimedOut(generation=gen):
            if isinstance(state, WorkerStarting) and state.generation == gen:
                return _WORKER_STOPPED, _WORKER_ABORT
            return state, ()
        case WorkerProcessExited(generation=gen):
            if (
                isinstance(state, WorkerStarting | WorkerReady)
                and state.generation == gen
            ):
                return _WORKER_STOPPED, _WORKER_ABORT
            return state, ()
        case WorkerStopRequested():
            if isinstance(state, WorkerStopped):
                return _WORKER_STOPPED, ()
            return _WORKER_STOPPED, _WORKER_ABORT
        case _:
            assert_never(event)
