from __future__ import annotations

import asyncio
import contextlib
import copy
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import discord
from aiohttp import web

log = logging.getLogger(__name__)

StageActivity = Literal["idle", "music", "trivia", "wyr", "quip"]

DEFAULT_STAGE_HOST = "127.0.0.1"
DEFAULT_STAGE_PORT = 8765
DEFAULT_DISCORD_EDIT_INTERVAL = 1.5


@dataclass(frozen=True)
class StageSnapshot:
    guild_id: int
    seq: int
    activity: StageActivity
    phase: str
    title: str
    subtitle: str = ""
    payload: dict[str, Any] = field(default_factory=dict)
    updated_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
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


def render_discord_stage(
    snap: StageSnapshot,
    *,
    stage_url: str | None = None,
) -> str:
    """Render any ``StageSnapshot`` into a single-message Discord VC stage card."""
    p = snap.payload
    lines: list[str] = [f"## 📺 {snap.title}"]
    if snap.subtitle:
        lines.append(f"*{snap.subtitle}*")

    if snap.activity == "idle":
        lines.append("Waiting for a VC activity — start `?play` or `?gameshow`!")
    elif snap.activity == "music":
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
            lines.append(
                f"`{bar}` `{_fmt_mmss(elapsed)} / {_fmt_mmss(duration)}`"
            )
        queue = p.get("queue") or []
        if queue:
            preview = ", ".join(str(q) for q in queue[:3])
            more = f" (+{len(queue) - 3} more)" if len(queue) > 3 else ""
            lines.append(f"Up next: {preview}{more}")
    elif snap.activity == "trivia":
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
            top = ", ".join(
                f"**{row['name']}** ({row['score']})" for row in scores[:5]
            )
            lines.append(f"🏆 {top}")
    elif snap.activity == "wyr":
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
        takes = p.get("bot_takes") or []
        for take in takes[:3]:
            lines.append(f"- {take}")
        banter = str(p.get("banter") or "")
        if banter:
            lines.append(f"🦫 {banter}")
    elif snap.activity == "quip":
        prompt = str(p.get("prompt") or "")
        if prompt:
            lines.append(f"**{prompt}**")
        players = p.get("players") or []
        if snap.phase == "lobby" and players:
            lines.append("Players: " + ", ".join(f"**{n}**" for n in players))
        progress = str(p.get("progress") or "")
        if progress:
            lines.append(progress)
        revealed = p.get("revealed") or []
        for item in revealed:
            tag = str(item.get("tag") or "•")
            text = str(item.get("text") or "")
            author = item.get("author")
            votes = item.get("votes")
            pts = item.get("points")
            if author is not None:
                total_v = int(p.get("total_votes", 0))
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
            top = ", ".join(
                f"**{row['name']}** {row['score']:,}" for row in scores[:6]
            )
            lines.append(f"🏆 {top}")

    if stage_url:
        lines.append(f"-# 📺 Live TV Stage (1-click Go Live screenshare): {stage_url}")
    else:
        lines.append(f"-# Stage #{snap.seq} • {snap.activity.upper()} ({snap.phase})")
    return "\n".join(lines)[:1950]


class _DiscordStageSlot:
    """Rate-limited, coalesced single-message Discord mirror for one guild."""

    def __init__(
        self,
        message: discord.Message,
        *,
        min_edit_interval: float,
        stage_url_fn: Any,
    ) -> None:
        self.message = message
        self.min_edit_interval = max(0.0, min_edit_interval)
        self.stage_url_fn = stage_url_fn
        self.last_edit = 0.0
        self.pending: StageSnapshot | None = None
        self.task: asyncio.Task[None] | None = None
        self.closed = False

    def schedule(self, snap: StageSnapshot, *, urgent: bool = False) -> None:
        if self.closed:
            return
        self.pending = snap
        if urgent and self.task is not None and not self.task.done():
            self.task.cancel()
            self.task = None
        if self.task is None or self.task.done():
            self.task = asyncio.create_task(self._flush_loop(immediate=urgent))

    async def _flush_loop(self, *, immediate: bool = False) -> None:
        try:
            while self.pending is not None and not self.closed:
                if not immediate and self.min_edit_interval > 0:
                    wait = self.min_edit_interval - (time.monotonic() - self.last_edit)
                    if wait > 0:
                        await asyncio.sleep(wait)
                immediate = False
                snap = self.pending
                self.pending = None
                if snap is None or self.closed:
                    break
                content = render_discord_stage(
                    snap, stage_url=self.stage_url_fn(snap.guild_id)
                )
                self.last_edit = time.monotonic()
                with contextlib.suppress(discord.HTTPException):
                    await self.message.edit(content=content)
        except asyncio.CancelledError:
            pass

    def close(self) -> None:
        self.closed = True
        self.pending = None
        if self.task is not None and not self.task.done():
            self.task.cancel()


class VCStageHub:
    """Central event-sourced live visual stage hub for all VC activities."""

    def __init__(
        self,
        *,
        public_url: str | None = None,
        discord_edit_interval: float = DEFAULT_DISCORD_EDIT_INTERVAL,
    ) -> None:
        self.public_url = (
            public_url
            if public_url is not None
            else os.environ.get("STAGE_PUBLIC_URL", "").strip().rstrip("/")
        )
        self.discord_edit_interval = discord_edit_interval
        self._seq: dict[int, int] = {}
        self._snapshots: dict[int, StageSnapshot] = {}
        self._subscribers: dict[int, set[asyncio.Queue[StageSnapshot]]] = {}
        self._discord_slots: dict[int, _DiscordStageSlot] = {}
        self._local_base_url: str | None = None

    def set_local_base_url(self, base_url: str | None) -> None:
        self._local_base_url = base_url.rstrip("/") if base_url else None

    def stage_url(self, guild_id: int) -> str | None:
        base = self.public_url or self._local_base_url
        if not base:
            return None
        return f"{base}/stage/{guild_id}"

    def active_guilds(self) -> list[StageSnapshot]:
        return list(self._snapshots.values())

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
            subtitle="Ready for Music, Trivia, Would You Rather, or Quiplash",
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
        payload: dict[str, Any] | None = None,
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

    def unsubscribe(
        self, guild_id: int, queue: asyncio.Queue[StageSnapshot]
    ) -> None:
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
            message, min_edit_interval=interval, stage_url_fn=self.stage_url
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


STAGE_HTML_PATH = Path(__file__).with_name("vc_stage.html")
STAGE_HTML_TEMPLATE = STAGE_HTML_PATH.read_text(encoding="utf-8")


class StageWebServer:
    """Lightweight aiohttp HTTP + WebSocket live TV stage server."""

    def __init__(
        self,
        hub: VCStageHub,
        *,
        host: str = DEFAULT_STAGE_HOST,
        port: int = DEFAULT_STAGE_PORT,
    ) -> None:
        self.hub = hub
        self.host = host
        self.port = port
        self._app = web.Application()
        self._app.router.add_get("/", self._index)
        self._app.router.add_get("/stage/{guild_id}", self._stage_page)
        self._app.router.add_get("/api/stage/{guild_id}", self._stage_api)
        self._app.router.add_get("/ws/{guild_id}", self._stage_ws)
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None
        self.bound_port: int | None = None
        self._sockets: set[web.WebSocketResponse] = set()

    @property
    def base_url(self) -> str | None:
        if self.bound_port is None:
            return None
        return f"http://{self.host}:{self.bound_port}"

    async def start(self) -> None:
        if self._runner is not None:
            return
        runner = web.AppRunner(self._app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, self.host, self.port)
        await site.start()
        self._runner = runner
        self._site = site
        server = getattr(site, "_server", None)
        sockets = getattr(server, "sockets", None) or ()
        if sockets:
            self.bound_port = int(sockets[0].getsockname()[1])
        else:
            self.bound_port = self.port
        self.hub.set_local_base_url(self.base_url)
        log.info("VC Live Stage listening on %s", self.base_url)

    async def stop(self) -> None:
        for ws in list(self._sockets):
            with contextlib.suppress(Exception):
                await ws.close()
        self._sockets.clear()
        if self._runner is not None:
            await self._runner.cleanup()
        self._runner = None
        self._site = None
        self.bound_port = None
        self.hub.set_local_base_url(None)

    def _parse_guild(self, request: web.Request) -> int:
        raw = request.match_info.get("guild_id", "")
        if not raw.isdigit():
            raise web.HTTPBadRequest(text="Invalid guild_id")
        return int(raw)

    async def _index(self, _request: web.Request) -> web.Response:
        items = "".join(
            f'<li><a href="/stage/{s.guild_id}">Guild {s.guild_id} — '
            f"{s.activity} ({s.phase})</a></li>"
            for s in self.hub.active_guilds()
        )
        empty = "<li>No active VC stages yet — open /stage/&lt;guild_id&gt;</li>"
        body = (
            "<!doctype html><html><body style='font-family:sans-serif;"
            "background:#12101a;color:#f7f4ee;padding:32px'>"
            "<h1>📺 Capyslop Live VC Stages</h1>"
            f"<ul>{items or empty}</ul>"
            "</body></html>"
        )
        return web.Response(text=body, content_type="text/html")

    async def _stage_page(self, request: web.Request) -> web.Response:
        guild_id = self._parse_guild(request)
        html = STAGE_HTML_TEMPLATE.replace("__GUILD_ID__", str(guild_id))
        return web.Response(text=html, content_type="text/html")

    async def _stage_api(self, request: web.Request) -> web.Response:
        guild_id = self._parse_guild(request)
        snap = self.hub.current(guild_id)
        return web.Response(text=snap.to_json(), content_type="application/json")

    async def _stage_ws(self, request: web.Request) -> web.WebSocketResponse:
        guild_id = self._parse_guild(request)
        ws = web.WebSocketResponse(heartbeat=25.0)
        await ws.prepare(request)
        self._sockets.add(ws)
        queue = self.hub.subscribe(guild_id)

        async def _sender() -> None:
            try:
                while not ws.closed:
                    snap = await queue.get()
                    await ws.send_str(snap.to_json())
            except (asyncio.CancelledError, ConnectionResetError, RuntimeError):
                pass

        sender_task = asyncio.create_task(_sender())
        try:
            async for _msg in ws:
                pass
        finally:
            sender_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await sender_task
            self.hub.unsubscribe(guild_id, queue)
            self._sockets.discard(ws)
        return ws
