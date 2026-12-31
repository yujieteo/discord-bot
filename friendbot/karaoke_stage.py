from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aiohttp
from aiohttp import WSMsgType, web

from friendbot.karaoke_dsp import LyricLine
from friendbot.karaoke_ir import KaraokeDocument
from friendbot.karaoke_search import KaraokeSearchIndex
from friendbot.voice_mixer import MixerClockSnapshot

log = logging.getLogger(__name__)

FRAME_MS = 20.0
DEFAULT_STAGE_HOST = "127.0.0.1"
DEFAULT_STAGE_PORT = 8765
HTML_PATH = Path(__file__).with_name("karaoke_stage.html")


@dataclass(slots=True)
class KaraokeBeamSession:
    guild_id: int
    track_id: str
    title: str
    duration_ms: float
    lines: list[dict[str, object]] = field(default_factory=list)
    emitted_music_frame: int = 0
    server_monotonic_ms: float = field(
        default_factory=lambda: time.monotonic() * 1000.0
    )
    paused: bool = False
    karaoke_muted: bool = False
    active: bool = True
    backend: str = "dsp"
    alignment_offset_ms: float = 0.0
    mode: str = "vc"
    audio_ogg: bytes | None = None
    doc: KaraokeDocument | None = None
    doc_version: int = 1
    lyric_offset_sec: float = 0.0

    @classmethod
    def from_document(
        cls,
        *,
        guild_id: int,
        doc: KaraokeDocument,
        karaoke_muted: bool = False,
        backend: str = "dsp",
        alignment_offset_sec: float = 0.0,
        lyric_offset_sec: float = 0.0,
        mode: str = "vc",
        audio_ogg: bytes | None = None,
    ) -> KaraokeBeamSession:
        return cls(
            guild_id=guild_id,
            track_id=doc.track_id,
            title=doc.title,
            duration_ms=round(doc.duration_sec * 1000.0, 1),
            lines=doc.to_stage_lines(offset_sec=lyric_offset_sec),
            emitted_music_frame=0,
            server_monotonic_ms=time.monotonic() * 1000.0,
            paused=mode != "vc",
            karaoke_muted=karaoke_muted,
            active=True,
            backend=backend,
            alignment_offset_ms=round(alignment_offset_sec * 1000.0, 1),
            mode=mode,
            audio_ogg=audio_ogg,
            doc=doc,
            doc_version=doc.version,
            lyric_offset_sec=lyric_offset_sec,
        )

    @classmethod
    def from_lines(
        cls,
        *,
        guild_id: int,
        track_id: str,
        title: str,
        duration_sec: float,
        lines: Sequence[LyricLine],
        karaoke_muted: bool = False,
        backend: str = "dsp",
        alignment_offset_sec: float = 0.0,
        mode: str = "vc",
        audio_ogg: bytes | None = None,
    ) -> KaraokeBeamSession:
        return cls(
            guild_id=guild_id,
            track_id=track_id,
            title=title,
            duration_ms=round(duration_sec * 1000.0, 1),
            lines=[ln.to_dict() for ln in lines],
            emitted_music_frame=0,
            server_monotonic_ms=time.monotonic() * 1000.0,
            paused=mode != "vc",
            karaoke_muted=karaoke_muted,
            active=True,
            backend=backend,
            alignment_offset_ms=round(alignment_offset_sec * 1000.0, 1),
            mode=mode,
            audio_ogg=audio_ogg,
        )

    def to_state_payload(self) -> dict[str, object]:
        return {
            "type": "state",
            "guild_id": self.guild_id,
            "track_id": self.track_id,
            "title": self.title,
            "duration_ms": self.duration_ms,
            "frame_ms": FRAME_MS,
            "emitted_music_frame": self.emitted_music_frame,
            "server_monotonic_ms": round(self.server_monotonic_ms, 3),
            "paused": self.paused,
            "karaoke_muted": self.karaoke_muted,
            "active": self.active,
            "backend": self.backend,
            "alignment_offset_ms": self.alignment_offset_ms,
            "mode": self.mode,
            "has_browser_audio": bool(self.audio_ogg),
            "audio_url": f"/audio/karaoke/{self.guild_id}.ogg?t={self.track_id}"
            if self.audio_ogg
            else "",
            "doc_version": self.doc_version,
            "fold_groups": (
                {gid: list(indices) for gid, indices in self.doc.fold_groups.items()}
                if self.doc is not None
                else {}
            ),
            "lines": self.lines,
        }

    def to_patch_payload(self, touched_lines: Sequence[int]) -> dict[str, object]:
        patched: dict[str, object] = {}
        for idx in touched_lines:
            if 0 <= idx < len(self.lines):
                patched[str(idx)] = self.lines[idx]
        return {
            "type": "patch",
            "guild_id": self.guild_id,
            "track_id": self.track_id,
            "doc_version": self.doc_version,
            "touched_lines": list(touched_lines),
            "lines_patch": patched,
            "fold_groups": (
                {gid: list(indices) for gid, indices in self.doc.fold_groups.items()}
                if self.doc is not None
                else {}
            ),
        }

    def to_clock_payload(self) -> dict[str, object]:
        return {
            "type": "clock",
            "guild_id": self.guild_id,
            "track_id": self.track_id,
            "frame_ms": FRAME_MS,
            "emitted_music_frame": self.emitted_music_frame,
            "server_monotonic_ms": round(self.server_monotonic_ms, 3),
            "paused": self.paused,
            "karaoke_muted": self.karaoke_muted,
            "active": self.active,
        }


class ClockSyncClient:
    """Cristian/NTP RTT clock-offset estimator + frame-locked audio position tracker.

    Mirrors the exact interpolation algorithm running at 60 fps inside
    ``karaoke_stage.html`` so automated harnesses verify the live sync math.
    """

    def __init__(self, *, window_size: int = 8) -> None:
        self._samples: deque[tuple[float, float]] = deque(maxlen=max(3, window_size))
        self.clock_offset_ms: float = 0.0
        self.best_rtt_ms: float = 0.0
        self.anchor_frame: int = 0
        self.anchor_server_ms: float = 0.0
        self.paused: bool = True
        self.has_anchor: bool = False

    def record_pong(
        self, t0_client_ms: float, t1_client_ms: float, server_ms: float
    ) -> float:
        rtt = max(0.0, t1_client_ms - t0_client_ms)
        midpoint = t0_client_ms + 0.5 * rtt
        offset = server_ms - midpoint
        self._samples.append((rtt, offset))
        # Use median of lowest-RTT half to reject asymmetric network jitter spikes
        by_rtt = sorted(self._samples, key=lambda item: item[0])
        keep_n = max(1, (len(by_rtt) + 1) // 2)
        offsets = sorted(off for _, off in by_rtt[:keep_n])
        self.clock_offset_ms = offsets[len(offsets) // 2]
        self.best_rtt_ms = by_rtt[0][0]
        return self.clock_offset_ms

    def apply_anchor(
        self,
        *,
        emitted_music_frame: int,
        server_monotonic_ms: float,
        paused: bool,
        frame_ms: float = FRAME_MS,
    ) -> None:
        if not self.has_anchor or paused != self.paused:
            self.anchor_frame = emitted_music_frame
            self.anchor_server_ms = server_monotonic_ms
            self.paused = paused
            self.has_anchor = True
            return

        # Compute predicted audio ms at the anchor's server timestamp
        predicted_ms = self.anchor_frame * frame_ms + max(
            0.0, server_monotonic_ms - self.anchor_server_ms
        )
        measured_ms = emitted_music_frame * frame_ms
        err = measured_ms - predicted_ms
        if abs(err) >= 45.0:
            # Hard snap on seek, stall recovery, or initial lock
            self.anchor_frame = emitted_music_frame
            self.anchor_server_ms = server_monotonic_ms
        else:
            # Gentle phase-locked adjustment to eliminate frame quantization jitter
            blended_ms = predicted_ms + 0.35 * err
            self.anchor_frame = emitted_music_frame
            self.anchor_server_ms = server_monotonic_ms + (measured_ms - blended_ms)

    def estimate_audio_ms(
        self,
        now_client_ms: float,
        *,
        playout_latency_ms: float = 0.0,
        frame_ms: float = FRAME_MS,
    ) -> float:
        if not self.has_anchor:
            return 0.0
        base_ms = self.anchor_frame * frame_ms
        if self.paused:
            return max(0.0, base_ms - playout_latency_ms)
        est_server_now = now_client_ms + self.clock_offset_ms
        elapsed_since_anchor = max(0.0, est_server_now - self.anchor_server_ms)
        return max(0.0, base_ms + elapsed_since_anchor - playout_latency_ms)


def active_word_at(
    lines: Sequence[dict[str, Any]], audio_ms: float
) -> tuple[int, int, float]:
    """Return ``(line_index, word_index, word_progress_0_to_1)`` for ``audio_ms``."""
    for li, ln in enumerate(lines):
        words = ln.get("words") or []
        for wi, w in enumerate(words):
            s = float(w.get("start_ms", 0.0))
            e = float(w.get("end_ms", s + 1.0))
            if s <= audio_ms <= e:
                prog = (audio_ms - s) / max(1.0, e - s)
                return li, wi, max(0.0, min(1.0, prog))
        ls = float(ln.get("start_ms", 0.0))
        le = float(ln.get("end_ms", ls))
        if ls <= audio_ms <= le:
            # Between words inside this line: report the last started word
            last_wi = -1
            for wi, w in enumerate(words):
                if float(w.get("start_ms", 0.0)) <= audio_ms:
                    last_wi = wi
            return li, last_wi, 1.0 if last_wi >= 0 else 0.0
    return -1, -1, 0.0


class KaraokeBeamServer:
    """Lightweight aiohttp WebSocket + SSE server for clock-synced lyric beaming."""

    def __init__(
        self,
        *,
        host: str | None = None,
        port: int | None = None,
        public_base_url: str | None = None,
        search_index: KaraokeSearchIndex | None = None,
    ) -> None:
        self.host = host or os.environ.get("KARAOKE_STAGE_HOST", DEFAULT_STAGE_HOST)
        env_port = os.environ.get("KARAOKE_STAGE_PORT", "").strip()
        if port is not None:
            self.port = port
        elif env_port.isdigit():
            self.port = int(env_port)
        else:
            self.port = DEFAULT_STAGE_PORT
        self._public_base_url = (
            public_base_url
            if public_base_url is not None
            else os.environ.get("KARAOKE_STAGE_PUBLIC_URL", "").strip() or None
        )
        self.search_index = search_index
        self._sessions: dict[int, KaraokeBeamSession] = {}
        self._ws_clients: dict[int, set[web.WebSocketResponse]] = {}
        self._sse_queues: dict[int, set[asyncio.Queue[str]]] = {}
        self._bg_tasks: set[asyncio.Task[None]] = set()
        self._app = web.Application()
        self._app.router.add_get("/karaoke/{guild_id}", self._page_handler)
        self._app.router.add_get("/api/karaoke/search", self._search_handler)
        self._app.router.add_get("/api/karaoke/{guild_id}", self._api_handler)
        self._app.router.add_post("/api/karaoke/{guild_id}/edit", self._edit_handler)
        self._app.router.add_post(
            "/api/karaoke/{guild_id}/override", self._override_handler
        )
        self._app.router.add_post("/api/karaoke/{guild_id}/fold", self._fold_handler)
        self._app.router.add_get("/audio/karaoke/{guild_id}.ogg", self._audio_handler)
        self._app.router.add_get("/ws/karaoke/{guild_id}", self._ws_handler)
        self._app.router.add_get("/sse/karaoke/{guild_id}", self._sse_handler)
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self.bound_port: int | None = None

    @property
    def is_running(self) -> bool:
        return self._runner is not None

    @property
    def base_url(self) -> str | None:
        if self._public_base_url:
            return self._public_base_url.rstrip("/")
        if self.bound_port is None:
            return None
        return f"http://{self.host}:{self.bound_port}"

    def url_for(self, guild_id: int) -> str | None:
        base = self.base_url
        if not base:
            return None
        return f"{base}/karaoke/{guild_id}"

    async def start(self) -> None:
        if self._runner is not None:
            return
        self._loop = asyncio.get_running_loop()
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
        log.info("Karaoke beam server listening on %s", self.base_url)

    async def stop(self) -> None:
        bg_tasks = [t for t in self._bg_tasks if not t.done()]
        self._bg_tasks.clear()
        for t in bg_tasks:
            t.cancel()
        if bg_tasks:
            await asyncio.gather(*bg_tasks, return_exceptions=True)
        for clients in list(self._ws_clients.values()):
            for ws in list(clients):
                with contextlib.suppress(Exception):
                    await ws.close()
        self._ws_clients.clear()
        self._sse_queues.clear()
        if self._runner is not None:
            await self._runner.cleanup()
        self._runner = None
        self._site = None
        self.bound_port = None
        self._loop = None

    def current_session(self, guild_id: int) -> KaraokeBeamSession | None:
        return self._sessions.get(guild_id)

    def set_session(self, session: KaraokeBeamSession) -> None:
        self._sessions[session.guild_id] = session
        payload = json.dumps(
            session.to_state_payload(), ensure_ascii=False, separators=(",", ":")
        )
        self._broadcast_threadsafe(session.guild_id, payload)

    def broadcast_document_patch(
        self,
        guild_id: int,
        touched_lines: Sequence[int],
        *,
        lyric_offset_sec: float | None = None,
    ) -> dict[str, object] | None:
        """Refresh touched lines from ``session.doc`` and broadcast a WS patch."""
        session = self._sessions.get(guild_id)
        if session is None or session.doc is None:
            return None
        if lyric_offset_sec is not None:
            session.lyric_offset_sec = lyric_offset_sec
        session.doc_version = session.doc.version
        session.lines = session.doc.to_stage_lines(offset_sec=session.lyric_offset_sec)
        patch_obj = session.to_patch_payload(touched_lines)
        payload = json.dumps(patch_obj, ensure_ascii=False, separators=(",", ":"))
        self._broadcast_threadsafe(guild_id, payload)
        return patch_obj

    def update_clock(self, guild_id: int, snapshot: MixerClockSnapshot) -> None:
        """Thread-safe update called directly from VoiceMixer.read() clock hook."""
        session = self._sessions.get(guild_id)
        if session is None:
            return
        session.emitted_music_frame = snapshot.music_frames
        session.server_monotonic_ms = snapshot.monotonic_ms
        session.paused = snapshot.paused
        session.karaoke_muted = snapshot.karaoke_muted
        session.active = snapshot.has_music and snapshot.karaoke_active
        payload = json.dumps(
            session.to_clock_payload(), ensure_ascii=False, separators=(",", ":")
        )
        self._broadcast_threadsafe(guild_id, payload)

    def clear_session(self, guild_id: int) -> None:
        session = self._sessions.pop(guild_id, None)
        if session is None:
            return
        session.active = False
        session.paused = True
        session.server_monotonic_ms = time.monotonic() * 1000.0
        payload = json.dumps(
            session.to_clock_payload(), ensure_ascii=False, separators=(",", ":")
        )
        self._broadcast_threadsafe(guild_id, payload)

    def _broadcast_threadsafe(self, guild_id: int, payload: str) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            self._schedule_broadcast(guild_id, payload)
        else:
            loop.call_soon_threadsafe(self._schedule_broadcast, guild_id, payload)

    def _schedule_broadcast(self, guild_id: int, payload: str) -> None:
        for queue in list(self._sse_queues.get(guild_id, ())):
            if queue.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                queue.put_nowait(payload)

        clients = list(self._ws_clients.get(guild_id, ()))
        if clients:
            task = asyncio.create_task(self._send_ws_all(guild_id, clients, payload))
            self._bg_tasks.add(task)
            task.add_done_callback(self._bg_tasks.discard)

    async def _send_ws_all(
        self,
        guild_id: int,
        clients: list[web.WebSocketResponse],
        payload: str,
    ) -> None:
        dead: list[web.WebSocketResponse] = []
        for ws in clients:
            if ws.closed:
                dead.append(ws)
                continue
            try:
                await ws.send_str(payload)
            except (OSError, RuntimeError, aiohttp.ClientError):
                dead.append(ws)
        if dead:
            group = self._ws_clients.get(guild_id)
            if group is not None:
                for ws in dead:
                    group.discard(ws)

    def _parse_guild(self, request: web.Request) -> int:
        raw = request.match_info.get("guild_id", "")
        if not raw.isdigit():
            raise web.HTTPBadRequest(text="Invalid guild_id")
        return int(raw)

    def _idle_payload(self, guild_id: int) -> dict[str, object]:
        return {
            "type": "state",
            "guild_id": guild_id,
            "track_id": "",
            "title": "Waiting for ?karaoke",
            "duration_ms": 0.0,
            "frame_ms": FRAME_MS,
            "emitted_music_frame": 0,
            "server_monotonic_ms": round(time.monotonic() * 1000.0, 3),
            "paused": True,
            "karaoke_muted": False,
            "active": False,
            "backend": "idle",
            "alignment_offset_ms": 0.0,
            "mode": "idle",
            "has_browser_audio": False,
            "audio_url": "",
            "lines": [],
        }

    async def _audio_handler(self, request: web.Request) -> web.Response:
        guild_id = self._parse_guild(request)
        session = self._sessions.get(guild_id)
        if session is None or not session.audio_ogg:
            raise web.HTTPNotFound(text="No browser karaoke audio available")
        data = session.audio_ogg
        total = len(data)
        range_hdr = request.headers.get("Range", "")
        if range_hdr.startswith("bytes="):
            spec = range_hdr.removeprefix("bytes=").split(",")[0].strip()
            start_s, _, end_s = spec.partition("-")
            start = int(start_s) if start_s.isdigit() else 0
            end = int(end_s) if end_s.isdigit() else total - 1
            start = max(0, min(start, total - 1))
            end = max(start, min(end, total - 1))
            return web.Response(
                status=206,
                body=data[start : end + 1],
                headers={
                    "Content-Type": "audio/ogg",
                    "Accept-Ranges": "bytes",
                    "Content-Range": f"bytes {start}-{end}/{total}",
                    "Cache-Control": "no-store",
                },
            )
        return web.Response(
            body=data,
            headers={
                "Content-Type": "audio/ogg",
                "Accept-Ranges": "bytes",
                "Cache-Control": "no-store",
            },
        )

    async def _page_handler(self, request: web.Request) -> web.Response:
        guild_id = self._parse_guild(request)
        html = HTML_PATH.read_text(encoding="utf-8").replace(
            "__GUILD_ID__", str(guild_id)
        )
        return web.Response(text=html, content_type="text/html")

    async def _api_handler(self, request: web.Request) -> web.Response:
        guild_id = self._parse_guild(request)
        session = self._sessions.get(guild_id)
        data = (
            session.to_state_payload()
            if session is not None
            else self._idle_payload(guild_id)
        )
        return web.Response(
            text=json.dumps(data, ensure_ascii=False, separators=(",", ":")),
            content_type="application/json",
        )

    async def _search_handler(self, request: web.Request) -> web.Response:
        t0 = time.perf_counter()
        q = request.query.get("q", "").strip()
        seq_raw = request.query.get("seq", "0")
        seq = int(seq_raw) if seq_raw.isdigit() else 0
        hits_data: list[dict[str, object]] = []
        if q and self.search_index is not None:
            for h in self.search_index.search(q, limit=10):
                hits_data.append(
                    {
                        "track_id": h.track.track_id,
                        "title": h.track.title,
                        "artist": h.track.artist,
                        "score": h.score,
                        "match_kind": h.match_kind,
                    }
                )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return web.Response(
            text=json.dumps(
                {
                    "seq": seq,
                    "query": q,
                    "elapsed_ms": elapsed_ms,
                    "hits": hits_data,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            content_type="application/json",
        )

    async def _edit_handler(self, request: web.Request) -> web.Response:
        guild_id = self._parse_guild(request)
        session = self._sessions.get(guild_id)
        if session is None or session.doc is None:
            raise web.HTTPNotFound(text="No active editable karaoke document")
        try:
            body = await request.json()
        except Exception as exc:
            raise web.HTTPBadRequest(text="Invalid JSON") from exc
        line_index = int(body.get("line_index", -1))
        text = str(body.get("text", "")).strip()
        propagate_fold = bool(body.get("propagate_fold", False))
        if not text:
            raise web.HTTPBadRequest(text="Lyric text cannot be empty")
        try:
            patch = session.doc.edit_line(
                line_index, text, propagate_fold=propagate_fold
            )
        except IndexError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if self.search_index is not None:
            self.search_index.upsert_document(session.doc)
        patch_payload = self.broadcast_document_patch(guild_id, patch.touched_lines)
        return web.Response(
            text=json.dumps(
                {
                    "ok": True,
                    "summary": patch.summary,
                    "reanalyzed_phrases": patch.reanalyzed_phrases,
                    "preserved_overrides": patch.preserved_overrides,
                    "patch": patch_payload,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            content_type="application/json",
        )

    async def _override_handler(self, request: web.Request) -> web.Response:
        guild_id = self._parse_guild(request)
        session = self._sessions.get(guild_id)
        if session is None or session.doc is None:
            raise web.HTTPNotFound(text="No active editable karaoke document")
        try:
            body = await request.json()
        except Exception as exc:
            raise web.HTTPBadRequest(text="Invalid JSON") from exc
        line_index = int(body.get("line_index", -1))
        token_ref = body.get("token_ref", 0)
        reading = str(body.get("reading", "")).strip()
        romaji = body.get("romaji")
        propagate_fold = bool(body.get("propagate_fold", True))
        if not reading:
            raise web.HTTPBadRequest(text="Reading cannot be empty")
        try:
            patch = session.doc.override_token_reading(
                line_index,
                token_ref,
                reading,
                str(romaji) if romaji else None,
                propagate_fold=propagate_fold,
            )
        except (IndexError, KeyError) as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        if self.search_index is not None:
            self.search_index.upsert_document(session.doc)
        patch_payload = self.broadcast_document_patch(guild_id, patch.touched_lines)
        return web.Response(
            text=json.dumps(
                {
                    "ok": True,
                    "summary": patch.summary,
                    "patch": patch_payload,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            content_type="application/json",
        )

    async def _fold_handler(self, request: web.Request) -> web.Response:
        guild_id = self._parse_guild(request)
        session = self._sessions.get(guild_id)
        if session is None or session.doc is None:
            raise web.HTTPNotFound(text="No active editable karaoke document")
        try:
            body = await request.json()
        except Exception as exc:
            raise web.HTTPBadRequest(text="Invalid JSON") from exc
        fold_group = str(body.get("fold_group", "")).strip()
        try:
            patch = session.doc.toggle_fold_group(fold_group)
        except KeyError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        patch_payload = self.broadcast_document_patch(guild_id, patch.touched_lines)
        return web.Response(
            text=json.dumps(
                {"ok": True, "summary": patch.summary, "patch": patch_payload},
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            content_type="application/json",
        )

    async def _ws_handler(self, request: web.Request) -> web.WebSocketResponse:
        guild_id = self._parse_guild(request)
        ws = web.WebSocketResponse(heartbeat=25.0)
        await ws.prepare(request)
        self._ws_clients.setdefault(guild_id, set()).add(ws)
        try:
            session = self._sessions.get(guild_id)
            initial = (
                session.to_state_payload()
                if session is not None
                else self._idle_payload(guild_id)
            )
            await ws.send_str(
                json.dumps(initial, ensure_ascii=False, separators=(",", ":"))
            )

            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                with contextlib.suppress(ValueError, TypeError):
                    req = json.loads(msg.data)
                    if isinstance(req, dict) and req.get("type") == "ping":
                        cur = self._sessions.get(guild_id)
                        pong = {
                            "type": "pong",
                            "t0": req.get("t0", 0.0),
                            "server_monotonic_ms": round(time.monotonic() * 1000.0, 3),
                            "emitted_music_frame": cur.emitted_music_frame
                            if cur
                            else 0,
                            "paused": cur.paused if cur else True,
                        }
                        await ws.send_str(
                            json.dumps(pong, ensure_ascii=False, separators=(",", ":"))
                        )
        finally:
            group = self._ws_clients.get(guild_id)
            if group is not None:
                group.discard(ws)
                if not group:
                    self._ws_clients.pop(guild_id, None)
        return ws

    async def _sse_handler(self, request: web.Request) -> web.StreamResponse:
        guild_id = self._parse_guild(request)
        resp = web.StreamResponse(
            status=200,
            reason="OK",
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )
        await resp.prepare(request)
        queue: asyncio.Queue[str] = asyncio.Queue(maxsize=32)
        self._sse_queues.setdefault(guild_id, set()).add(queue)
        try:
            session = self._sessions.get(guild_id)
            initial = (
                session.to_state_payload()
                if session is not None
                else self._idle_payload(guild_id)
            )
            init_str = json.dumps(initial, ensure_ascii=False, separators=(",", ":"))
            await resp.write(f"data: {init_str}\n\n".encode())
            while True:
                try:
                    payload = await asyncio.wait_for(queue.get(), timeout=15.0)
                    await resp.write(f"data: {payload}\n\n".encode())
                except TimeoutError:
                    await resp.write(b": keepalive\n\n")
        except (asyncio.CancelledError, ConnectionResetError, RuntimeError):
            pass
        finally:
            queues = self._sse_queues.get(guild_id)
            if queues is not None:
                queues.discard(queue)
                if not queues:
                    self._sse_queues.pop(guild_id, None)
        return resp
