from __future__ import annotations

import asyncio
import contextlib
import copy
import json
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import discord

StageActivity = Literal[
    "idle", "music", "karaoke", "trivia", "wyr", "quip", "priorities"
]
type StagePayload = dict[str, Any]

DEFAULT_DISCORD_EDIT_INTERVAL = 1.5


@dataclass(frozen=True, slots=True)
class StageSnapshot:
    guild_id: int
    seq: int
    activity: StageActivity
    phase: str
    title: str
    subtitle: str = ""
    payload: StagePayload = field(default_factory=dict)
    updated_at: float = 0.0

    def to_dict(self) -> StagePayload:
        return {
            "guild_id": self.guild_id,
            "seq": self.seq,
            "activity": self.activity,
            "phase": self.phase,
            "title": self.title,
            "subtitle": self.subtitle,
            "payload": copy.deepcopy(self.payload),
            "updated_at": self.updated_at,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))


def _bar(num: float, den: float, width: int = 12) -> str:
    if den <= 0:
        return "░" * width
    frac = max(0.0, min(1.0, num / den))
    filled = round(width * frac)
    return "█" * filled + "░" * (width - filled)


def _fmt_mmss(seconds: float) -> str:
    total = max(0, int(seconds))
    mins, secs = divmod(total, 60)
    return f"{mins}:{secs:02d}"


def _render_music_lines(p: StagePayload) -> list[str]:
    lines: list[str] = []
    track = str(p.get("track") or "Nothing playing")
    requester = str(p.get("requester") or "")
    elapsed = float(p.get("elapsed", 0.0))
    duration = float(p.get("duration", 0.0))
    paused = bool(p.get("paused", False))
    badge = "⏸️ Paused" if paused else "▶️ Now Playing"
    req_note = f" *(requested by {requester})*" if requester else ""
    lines.append(f"{badge}: **{track}**{req_note}")
    if duration > 0:
        bar = _bar(elapsed, duration, 14)
        lines.append(f"`{bar}` `{_fmt_mmss(elapsed)} / {_fmt_mmss(duration)}`")
    queue = p.get("queue") or []
    if queue:
        preview = ", ".join(str(q) for q in queue[:3])
        more = f" (+{len(queue) - 3} more)" if len(queue) > 3 else ""
        lines.append(f"Up next: {preview}{more}")
    return lines


def _render_karaoke_lines(p: StagePayload) -> list[str]:
    lines: list[str] = []
    track = str(p.get("track") or "Karaoke idle")
    elapsed = float(p.get("elapsed", 0.0))
    duration = float(p.get("duration", 0.0))
    paused = bool(p.get("paused", False))
    pitch = int(p.get("pitch_semitones", 0) or 0)
    offset = float(p.get("lyric_offset_sec", 0.0) or 0.0)
    badge = "⏸️ Paused" if paused else "🎤 Karaoke Live"
    meta: list[str] = ["🎹 Backing track"]
    if pitch:
        meta.append(f"Key {pitch:+d} st")
    if abs(offset) >= 0.01:
        meta.append(f"Sync {offset:+.2f}s")
    lines.append(f"{badge}: **{track}** · {' · '.join(meta)}")
    if duration > 0:
        bar = _bar(elapsed, duration, 14)
        lines.append(f"`{bar}` `{_fmt_mmss(elapsed)} / {_fmt_mmss(duration)}`")
    current_line = str(p.get("current_line") or "")
    next_line = str(p.get("next_line") or "")
    if current_line:
        lines.append(f"> **{current_line}**")
    if next_line:
        lines.append(f"-# Next: {next_line}")
    beam_url = str(p.get("beam_url") or "")
    if beam_url:
        lines.append(f"📺 60 fps synced lyrics: {beam_url}")
    return lines


def _render_trivia_lines(p: StagePayload) -> list[str]:
    lines: list[str] = []
    question = str(p.get("question") or "")
    if question:
        lines.append(f"**{question}**")
    choices = p.get("choices") or []
    correct_idx = p.get("correct_index")
    for idx, ch in enumerate(choices[:4]):
        letter = "ABCD"[idx]
        mark = "✅ " if correct_idx == idx else ""
        lines.append(f"{mark}**{letter}.** {ch}")
    explanation = str(p.get("explanation") or "")
    if explanation:
        lines.append(f"> {explanation}")
    scores = p.get("scores") or []
    if scores:
        top = ", ".join(f"**{row['name']}** ({row['score']})" for row in scores[:5])
        lines.append(f"🏆 {top}")
    return lines


def _render_wyr_lines(p: StagePayload) -> list[str]:
    lines: list[str] = []
    opt_a = str(p.get("opt_a") or "")
    opt_b = str(p.get("opt_b") or "")
    count_a = int(p.get("count_a", 0))
    count_b = int(p.get("count_b", 0))
    total = count_a + count_b
    if opt_a:
        bar_a = f" `{_bar(count_a, total, 10)}` ({count_a})" if total > 0 else ""
        lines.append(f"🅰️ **{opt_a}**{bar_a}")
    if opt_b:
        bar_b = f" `{_bar(count_b, total, 10)}` ({count_b})" if total > 0 else ""
        lines.append(f"🅱️ **{opt_b}**{bar_b}")
    for take in (p.get("bot_takes") or [])[:3]:
        lines.append(f"- {take}")
    banter = str(p.get("banter") or "")
    if banter:
        lines.append(f"🦫 {banter}")
    return lines


def _render_quip_lines(p: StagePayload, phase: str) -> list[str]:
    lines: list[str] = []
    prompt = str(p.get("prompt") or "")
    if prompt:
        lines.append(f"**{prompt}**")
    players = p.get("players") or []
    if phase == "lobby" and players:
        lines.append("Players: " + ", ".join(f"**{n}**" for n in players))
    progress = str(p.get("progress") or "")
    if progress:
        lines.append(progress)
    total_v = int(p.get("total_votes", 0))
    for item in p.get("revealed") or []:
        tag = str(item.get("tag") or "•")
        text = str(item.get("text") or "")
        author = item.get("author")
        votes = item.get("votes")
        pts = item.get("points")
        if author is not None:
            bar_s = (
                f" `{_bar(int(votes), total_v, 8)}`"
                if votes is not None and total_v > 0
                else ""
            )
            pts_s = f" **+{pts} pts**" if pts is not None else ""
            lines.append(f"{tag} **{text}** — **{author}**{bar_s}{pts_s}")
        else:
            lines.append(f"{tag} **{text}**")
    banner = str(p.get("banner") or "")
    if banner:
        lines.append(banner)
    scores = p.get("scores") or []
    if scores:
        top = ", ".join(f"**{row['name']}** {row['score']:,}" for row in scores[:6])
        lines.append(f"🏆 {top}")
    return lines


def _render_priorities_lines(p: StagePayload, phase: str) -> list[str]:
    lines: list[str] = []
    players_board = str(p.get("players_board") or "")
    capy_board = str(p.get("capy_board") or "")
    if players_board:
        lines.append(f"👥 Players: {players_board}")
    if capy_board:
        lines.append(f"🦫 Capyslop: {capy_board}")
    roster = p.get("players") or []
    if phase == "lobby" and roster:
        lines.append("Team: " + ", ".join(f"**{n}**" for n in roster))
    ranker = str(p.get("ranker") or "")
    captain = str(p.get("captain") or "")
    if ranker and phase in ("ranking", "discussing"):
        cap_note = f" · Captain: **{captain}**" if captain else ""
        lines.append(f"🎯 Ranker: **{ranker}**{cap_note}")
    draft = p.get("draft") or []
    if draft:
        lines.extend(
            f"**#{pos}.** {card_txt}" for pos, card_txt in enumerate(draft[:5], start=1)
        )
    elif (cards := p.get("cards") or []) and phase in ("ranking", "discussing"):
        lines.extend(
            f"{idx}. {card_txt}" for idx, card_txt in enumerate(cards[:5], start=1)
        )
    lines.extend(str(row) for row in (p.get("revealed") or [])[:5])
    banter = str(p.get("banter") or "")
    if banter:
        lines.append(f"🦫 {banter}")
    banner = str(p.get("banner") or "")
    if banner:
        lines.append(banner)
    return lines


def render_discord_stage(snap: StageSnapshot) -> str:
    """Render any ``StageSnapshot`` into a single-message Discord VC stage card."""
    p = snap.payload
    lines: list[str] = [f"## 📺 {snap.title}"]
    if snap.subtitle:
        lines.append(f"*{snap.subtitle}*")

    if snap.activity == "idle":
        lines.append(
            "Waiting for a VC activity — start `?play`, `?karaoke`, or `?gameshow`!"
        )
    elif snap.activity == "music":
        lines.extend(_render_music_lines(p))
    elif snap.activity == "karaoke":
        lines.extend(_render_karaoke_lines(p))
    elif snap.activity == "trivia":
        lines.extend(_render_trivia_lines(p))
    elif snap.activity == "wyr":
        lines.extend(_render_wyr_lines(p))
    elif snap.activity == "quip":
        lines.extend(_render_quip_lines(p, snap.phase))
    elif snap.activity == "priorities":
        lines.extend(_render_priorities_lines(p, snap.phase))

    lines.append(f"-# Stage #{snap.seq} • {snap.activity.upper()} ({snap.phase})")
    return "\n".join(lines)[:1950]


class _DiscordStageSlot:
    """Rate-limited, coalesced single-message Discord mirror for one guild."""

    def __init__(
        self,
        message: discord.Message,
        *,
        min_edit_interval: float,
    ) -> None:
        self.message = message
        self.min_edit_interval = max(0.0, min_edit_interval)
        self.last_edit = 0.0
        self.pending: StageSnapshot | None = None
        self._urgent = False
        self._wake = asyncio.Event()
        self.task: asyncio.Task[None] | None = None
        self.closed = False

    def schedule(self, snap: StageSnapshot, *, urgent: bool = False) -> None:
        if self.closed:
            return
        self.pending = snap
        if urgent:
            self._urgent = True
        self._wake.set()
        if self.task is None or self.task.done():
            self.task = asyncio.create_task(self._flush_loop())

    async def _flush_loop(self) -> None:
        try:
            while self.pending is not None and not self.closed:
                if not self._urgent and self.min_edit_interval > 0:
                    wait = self.min_edit_interval - (time.monotonic() - self.last_edit)
                    if wait > 0:
                        self._wake.clear()
                        with contextlib.suppress(TimeoutError):
                            await asyncio.wait_for(self._wake.wait(), timeout=wait)
                if self.closed:
                    break
                self._urgent = False
                self._wake.clear()
                snap = self.pending
                self.pending = None
                if snap is None or self.closed:
                    break
                content = render_discord_stage(snap)
                self.last_edit = time.monotonic()
                with contextlib.suppress(discord.HTTPException):
                    await self.message.edit(content=content)
        except asyncio.CancelledError:
            pass

    def close(self) -> None:
        self.closed = True
        self.pending = None
        self._urgent = False
        self._wake.set()
        if self.task is not None and not self.task.done():
            self.task.cancel()

    async def aclose(self) -> None:
        self.close()
        task = self.task
        if task is not None and not task.done():
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self.task = None


class VCStageHub:
    """Central event-sourced live Discord stage hub for all VC activities."""

    def __init__(
        self,
        *,
        discord_edit_interval: float = DEFAULT_DISCORD_EDIT_INTERVAL,
    ) -> None:
        self.discord_edit_interval = discord_edit_interval
        self._seq: dict[int, int] = {}
        self._snapshots: dict[int, StageSnapshot] = {}
        self._subscribers: dict[int, set[asyncio.Queue[StageSnapshot]]] = {}
        self._discord_slots: dict[int, _DiscordStageSlot] = {}

    def current(self, guild_id: int) -> StageSnapshot:
        snap = self._snapshots.get(guild_id)
        if snap is not None:
            return snap
        return StageSnapshot(
            guild_id=guild_id,
            seq=0,
            activity="idle",
            phase="idle",
            title="Capyslop VC Stage",
            subtitle="Ready for Music, Karaoke, Trivia, Would You Rather, or Quiplash",
            payload={},
            updated_at=time.time(),
        )

    def publish(
        self,
        guild_id: int,
        *,
        activity: StageActivity,
        phase: str,
        title: str,
        subtitle: str = "",
        payload: StagePayload | None = None,
        urgent: bool = False,
    ) -> StageSnapshot:
        next_seq = self._seq.get(guild_id, 0) + 1
        self._seq[guild_id] = next_seq
        snap = StageSnapshot(
            guild_id=guild_id,
            seq=next_seq,
            activity=activity,
            phase=phase,
            title=title,
            subtitle=subtitle,
            payload=copy.deepcopy(payload) if payload else {},
            updated_at=time.time(),
        )
        self._snapshots[guild_id] = snap
        for queue in list(self._subscribers.get(guild_id, ())):
            if queue.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                queue.put_nowait(snap)
        slot = self._discord_slots.get(guild_id)
        if slot is not None:
            slot.schedule(snap, urgent=urgent)
        return snap

    def subscribe(self, guild_id: int) -> asyncio.Queue[StageSnapshot]:
        queue: asyncio.Queue[StageSnapshot] = asyncio.Queue(maxsize=32)
        self._subscribers.setdefault(guild_id, set()).add(queue)
        queue.put_nowait(self.current(guild_id))
        return queue

    def unsubscribe(self, guild_id: int, queue: asyncio.Queue[StageSnapshot]) -> None:
        subs = self._subscribers.get(guild_id)
        if subs is not None:
            subs.discard(queue)
            if not subs:
                self._subscribers.pop(guild_id, None)

    def attach_discord_stage(
        self,
        guild_id: int,
        message: discord.Message,
        *,
        min_edit_interval: float | None = None,
    ) -> None:
        old = self._discord_slots.pop(guild_id, None)
        if old is not None:
            old.close()
        interval = (
            self.discord_edit_interval
            if min_edit_interval is None
            else min_edit_interval
        )
        self._discord_slots[guild_id] = _DiscordStageSlot(
            message, min_edit_interval=interval
        )

    def detach_discord_stage(self, guild_id: int) -> None:
        old = self._discord_slots.pop(guild_id, None)
        if old is not None:
            old.close()

    def close(self) -> None:
        for slot in list(self._discord_slots.values()):
            slot.close()
        self._discord_slots.clear()
        self._subscribers.clear()

    async def aclose(self) -> None:
        slots = list(self._discord_slots.values())
        self._discord_slots.clear()
        self._subscribers.clear()
        for slot in slots:
            slot.close()
        tasks = [
            slot.task
            for slot in slots
            if slot.task is not None and not slot.task.done()
        ]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        for slot in slots:
            slot.task = None
