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


@dataclass(frozen=True)
class Disconnected:
    """Bot is not connected to any voice channel in this guild."""


@dataclass(frozen=True)
class IdleInVC:
    """Bot is connected to ``channel_id`` with no exclusive activity owner."""

    channel_id: int


@dataclass(frozen=True)
class MusicOwned:
    """Music player owns the guild voice session."""

    channel_id: int
    paused: bool = False


@dataclass(frozen=True)
class KaraokeOwned:
    """Live VC karaoke owns the guild voice session."""

    channel_id: int
    paused: bool = False


@dataclass(frozen=True)
class GameShowOwned:
    """A live voice game show owns the guild voice session."""

    channel_id: int
    mode: str = "show"


GuildVoiceState = Disconnected | IdleInVC | MusicOwned | KaraokeOwned | GameShowOwned


@dataclass(frozen=True)
class ConnectVC:
    channel_id: int


@dataclass(frozen=True)
class ClaimMusic:
    channel_id: int


@dataclass(frozen=True)
class ClaimKaraoke:
    channel_id: int


@dataclass(frozen=True)
class ClaimGameShow:
    channel_id: int
    mode: str = "show"


@dataclass(frozen=True)
class ReleaseOwner:
    owner: ActivityOwner


@dataclass(frozen=True)
class SetOwnerPaused:
    owner: Literal["music", "karaoke"]
    paused: bool


@dataclass(frozen=True)
class TtsIdleTimeout:
    pass


@dataclass(frozen=True)
class VoiceChannelEmpty:
    pass


@dataclass(frozen=True)
class BotDisconnected:
    pass


@dataclass(frozen=True)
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


@dataclass(frozen=True)
class StopMusicEffect:
    pass


@dataclass(frozen=True)
class StopKaraokeEffect:
    pass


@dataclass(frozen=True)
class StopGameShowEffect:
    pass


@dataclass(frozen=True)
class StopTtsEffect:
    pass


@dataclass(frozen=True)
class ShutdownMixerEffect:
    pass


@dataclass(frozen=True)
class DisconnectVCEffect:
    pass


@dataclass(frozen=True)
class PublishStageIdleEffect:
    pass


@dataclass(frozen=True)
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
    if current is None or current == incoming:
        return ()
    match current:
        case "music":
            return (StopMusicEffect(),)
        case "karaoke":
            return (StopKaraokeEffect(),)
        case "gameshow":
            return (StopGameShowEffect(),)
        case _:
            assert_never(current)


def _full_teardown_effects(*, disconnect: bool) -> tuple[ArbiterEffect, ...]:
    effects: list[ArbiterEffect] = [
        StopTtsEffect(),
        StopMusicEffect(),
        StopKaraokeEffect(),
        StopGameShowEffect(),
        ShutdownMixerEffect(),
        PublishStageIdleEffect(),
    ]
    if disconnect:
        effects.append(DisconnectVCEffect())
    return tuple(effects)


def step_guild_voice(
    state: GuildVoiceState, event: GuildVoiceEvent
) -> tuple[GuildVoiceState, tuple[ArbiterEffect, ...]]:
    """Total pure transition function for one guild's voice-session ownership."""
    match event:
        case ConnectVC(channel_id=cid):
            match state:
                case Disconnected():
                    return IdleInVC(cid), ()
                case IdleInVC():
                    return IdleInVC(cid), ()
                case MusicOwned(paused=paused):
                    return MusicOwned(cid, paused=paused), ()
                case KaraokeOwned(paused=paused):
                    return KaraokeOwned(cid, paused=paused), ()
                case GameShowOwned(mode=mode):
                    return GameShowOwned(cid, mode=mode), ()
                case _:
                    assert_never(state)

        case ClaimMusic(channel_id=cid):
            effects = _stop_other_effects(state, "music")
            match state:
                case MusicOwned(paused=paused):
                    return MusicOwned(cid, paused=paused), effects
                case Disconnected() | IdleInVC() | KaraokeOwned() | GameShowOwned():
                    return MusicOwned(cid, paused=False), effects
                case _:
                    assert_never(state)

        case ClaimKaraoke(channel_id=cid):
            effects = _stop_other_effects(state, "karaoke")
            return KaraokeOwned(cid, paused=False), effects

        case ClaimGameShow(channel_id=cid, mode=mode):
            effects = _stop_other_effects(state, "gameshow")
            return GameShowOwned(cid, mode=mode), effects

        case ReleaseOwner(owner=owner):
            match state:
                case MusicOwned(channel_id=cid) if owner == "music":
                    return IdleInVC(cid), (PublishStageIdleEffect(),)
                case KaraokeOwned(channel_id=cid) if owner == "karaoke":
                    return IdleInVC(cid), (PublishStageIdleEffect(),)
                case GameShowOwned(channel_id=cid) if owner == "gameshow":
                    return IdleInVC(cid), (PublishStageIdleEffect(),)
                case (
                    Disconnected()
                    | IdleInVC()
                    | MusicOwned()
                    | KaraokeOwned()
                    | GameShowOwned()
                ):
                    return state, ()
                case _:
                    assert_never(state)

        case SetOwnerPaused(owner=owner, paused=paused):
            match state:
                case MusicOwned(channel_id=cid) if owner == "music":
                    eff: tuple[ArbiterEffect, ...] = (
                        () if paused else (EnsureAudioPlayingEffect(),)
                    )
                    return MusicOwned(cid, paused=paused), eff
                case KaraokeOwned(channel_id=cid) if owner == "karaoke":
                    eff = () if paused else (EnsureAudioPlayingEffect(),)
                    return KaraokeOwned(cid, paused=paused), eff
                case (
                    Disconnected()
                    | IdleInVC()
                    | MusicOwned()
                    | KaraokeOwned()
                    | GameShowOwned()
                ):
                    return state, ()
                case _:
                    assert_never(state)

        case TtsIdleTimeout():
            match state:
                case IdleInVC():
                    return Disconnected(), _full_teardown_effects(disconnect=True)
                case Disconnected() | MusicOwned() | KaraokeOwned() | GameShowOwned():
                    return state, ()
                case _:
                    assert_never(state)

        case VoiceChannelEmpty() | BotMovedToEmpty():
            match state:
                case Disconnected():
                    return Disconnected(), ()
                case IdleInVC() | MusicOwned() | KaraokeOwned() | GameShowOwned():
                    return Disconnected(), _full_teardown_effects(disconnect=True)
                case _:
                    assert_never(state)

        case BotDisconnected():
            match state:
                case Disconnected():
                    return Disconnected(), ()
                case IdleInVC() | MusicOwned() | KaraokeOwned() | GameShowOwned():
                    return Disconnected(), _full_teardown_effects(disconnect=False)
                case _:
                    assert_never(state)

        case _:
            assert_never(event)


class GuildVoiceArbiter:
    """Per-guild runtime holder around the pure ``step_guild_voice`` kernel."""

    def __init__(self) -> None:
        self._states: dict[int, GuildVoiceState] = {}

    def state_of(self, guild_id: int) -> GuildVoiceState:
        return self._states.get(guild_id, Disconnected())

    def owner_of(self, guild_id: int) -> ActivityOwner | None:
        return owner_of(self.state_of(guild_id))

    def can_idle_disconnect(self, guild_id: int) -> bool:
        return isinstance(self.state_of(guild_id), IdleInVC | Disconnected)

    def apply(
        self, guild_id: int, event: GuildVoiceEvent
    ) -> tuple[GuildVoiceState, tuple[ArbiterEffect, ...]]:
        cur = self.state_of(guild_id)
        nxt, effects = step_guild_voice(cur, event)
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


@dataclass(frozen=True)
class WorkerStopped:
    pass


@dataclass(frozen=True)
class WorkerStarting:
    generation: int


@dataclass(frozen=True)
class WorkerReady:
    generation: int


WorkerState = WorkerStopped | WorkerStarting | WorkerReady


@dataclass(frozen=True)
class WorkerStartRequested:
    pass


@dataclass(frozen=True)
class WorkerBecameReady:
    generation: int


@dataclass(frozen=True)
class WorkerStartCancelledOrTimedOut:
    generation: int


@dataclass(frozen=True)
class WorkerProcessExited:
    generation: int


@dataclass(frozen=True)
class WorkerStopRequested:
    pass


WorkerEvent = (
    WorkerStartRequested
    | WorkerBecameReady
    | WorkerStartCancelledOrTimedOut
    | WorkerProcessExited
    | WorkerStopRequested
)


@dataclass(frozen=True)
class SpawnProcessEffect:
    generation: int


@dataclass(frozen=True)
class TerminateProcessEffect:
    pass


@dataclass(frozen=True)
class FailPendingEffect:
    pass


WorkerEffect = SpawnProcessEffect | TerminateProcessEffect | FailPendingEffect


def step_worker(
    state: WorkerState, event: WorkerEvent, *, next_generation: int
) -> tuple[WorkerState, tuple[WorkerEffect, ...]]:
    """Total pure transition function for managed subprocess workers."""
    match event:
        case WorkerStartRequested():
            match state:
                case WorkerStopped():
                    return (
                        WorkerStarting(next_generation),
                        (SpawnProcessEffect(next_generation),),
                    )
                case WorkerStarting() | WorkerReady():
                    return state, ()
                case _:
                    assert_never(state)

        case WorkerBecameReady(generation=gen):
            match state:
                case WorkerStarting(generation=cur) if cur == gen:
                    return WorkerReady(gen), ()
                case WorkerStopped() | WorkerStarting() | WorkerReady():
                    return state, ()
                case _:
                    assert_never(state)

        case WorkerStartCancelledOrTimedOut(generation=gen):
            match state:
                case WorkerStarting(generation=cur) if cur == gen:
                    return (
                        WorkerStopped(),
                        (TerminateProcessEffect(), FailPendingEffect()),
                    )
                case WorkerStopped() | WorkerStarting() | WorkerReady():
                    return state, ()
                case _:
                    assert_never(state)

        case WorkerProcessExited(generation=gen):
            match state:
                case WorkerStarting(generation=cur) | WorkerReady(generation=cur) if (
                    cur == gen
                ):
                    return (
                        WorkerStopped(),
                        (TerminateProcessEffect(), FailPendingEffect()),
                    )
                case WorkerStopped() | WorkerStarting() | WorkerReady():
                    return state, ()
                case _:
                    assert_never(state)

        case WorkerStopRequested():
            match state:
                case WorkerStopped():
                    return WorkerStopped(), ()
                case WorkerStarting() | WorkerReady():
                    return (
                        WorkerStopped(),
                        (TerminateProcessEffect(), FailPendingEffect()),
                    )
                case _:
                    assert_never(state)

        case _:
            assert_never(event)
