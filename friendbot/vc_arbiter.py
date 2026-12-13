"""Sans-I/O algebraic typestate kernels for Capyslop's coupled VC arbiter and workers.

Illegal cross-subsystem states (such as simultaneous Music + GameShow ownership in one
guild, or TTS idle-disconnecting an active GameShow) are unrepresentable by construction
and exhaustively checked by ``basedpyright`` via ``match`` + ``typing.assert_never``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, assert_never

ActivityOwner = Literal["music", "karaoke", "gameshow"]


# ---------------------------------------------------------------------------
# Guild Voice & Session Arbiter (coupled product-state kernel)
# ---------------------------------------------------------------------------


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

# Pre-allocated immutable effect tuples (zero per-transition heap allocation)
_STOP_BY_OWNER: dict[ActivityOwner, tuple[ArbiterEffect, ...]] = {
    "music": (StopMusicEffect(),),
    "karaoke": (StopKaraokeEffect(),),
    "gameshow": (StopGameShowEffect(),),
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
    """Total pure transition function for one guild's voice-session ownership."""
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


# ---------------------------------------------------------------------------
# Subprocess Worker Lifecycle Typestate (Kokoro / ImageWorker)
# ---------------------------------------------------------------------------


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
