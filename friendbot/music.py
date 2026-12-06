import asyncio
import json
import logging
import os
from collections import deque
from dataclasses import dataclass, field
from typing import Any, override
from urllib.parse import urlparse

import discord
from discord.ext import commands

from friendbot import ui
from friendbot.tts import TTS, guild_voice_client
from friendbot.voice_mixer import GuildAudioHub

log = logging.getLogger(__name__)

MAX_QUEUE = 20
MAX_TRACK_SECONDS = 20 * 60
EXTRACT_TIMEOUT = 25.0
BLOCKED_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})


class MusicError(RuntimeError):
    pass


@dataclass(frozen=True)
class Track:
    title: str
    webpage_url: str
    stream_url: str
    duration: int
    requester: str
    http_headers: dict[str, str] = field(default_factory=dict)


@dataclass
class GuildMusic:
    queue: deque[Track] = field(default_factory=deque)
    current: Track | None = None
    worker: asyncio.Task[None] | None = None
    track_done: asyncio.Event | None = None


def format_duration(seconds: int) -> str:
    if seconds <= 0:
        return "?:??"
    mins, secs = divmod(seconds, 60)
    hours, mins = divmod(mins, 60)
    if hours:
        return f"{hours}:{mins:02d}:{secs:02d}"
    return f"{mins}:{secs:02d}"


def sanitize_query(raw: str) -> str:
    cleaned = " ".join(raw.split()).strip()
    if not cleaned:
        msg = "Give me a song name or YouTube URL to play."
        raise MusicError(msg)
    if "://" in cleaned:
        parsed = urlparse(cleaned)
        if parsed.scheme not in {"http", "https"}:
            msg = "Only http:// and https:// links are allowed."
            raise MusicError(msg)
        host = (parsed.hostname or "").casefold()
        if not host or host in BLOCKED_HOSTS or host.endswith(".local"):
            msg = "That URL host is not allowed."
            raise MusicError(msg)
        return cleaned
    return f"ytsearch1:{cleaned}"


def parse_ytdlp_json(raw_json: str, requester: str) -> Track:
    data: Any = json.loads(raw_json)
    if not isinstance(data, dict):
        msg = "Could not find a playable track."
        raise MusicError(msg)
    if "entries" in data and isinstance(data["entries"], list):
        entries = [e for e in data["entries"] if isinstance(e, dict)]
        if not entries:
            msg = "No matching tracks found."
            raise MusicError(msg)
        data = entries[0]
    if data.get("is_live") is True:
        msg = "Livestreams are not supported — try a regular video or song."
        raise MusicError(msg)
    duration = int(data.get("duration") or 0)
    if duration > MAX_TRACK_SECONDS:
        msg = f"Keep tracks under {MAX_TRACK_SECONDS // 60} minutes."
        raise MusicError(msg)
    stream_url = str(data.get("url") or "")
    if not stream_url:
        formats = data.get("formats") or []
        audio_only = [
            f
            for f in formats
            if isinstance(f, dict)
            and f.get("url")
            and f.get("acodec") not in (None, "none")
        ]
        if audio_only:
            stream_url = str(audio_only[-1]["url"])
    if not stream_url:
        msg = "Could not extract an audio stream for that track."
        raise MusicError(msg)
    title = str(data.get("title") or "Untitled track")[:120]
    webpage_url = str(data.get("webpage_url") or data.get("original_url") or "")
    raw_headers = data.get("http_headers")
    headers: dict[str, str] = {}
    if isinstance(raw_headers, dict):
        for key in ("User-Agent", "Referer", "Accept", "Accept-Language"):
            val = raw_headers.get(key)
            if isinstance(val, str) and "\r" not in val and "\n" not in val:
                headers[key] = val
    return Track(
        title=title,
        webpage_url=webpage_url,
        stream_url=stream_url,
        duration=duration,
        requester=requester,
        http_headers=headers,
    )


async def extract_track(
    query: str, requester: str, *, ytdlp: str | None = None
) -> Track:
    target = sanitize_query(query)
    binary = ytdlp or os.environ.get("YTDLP_BIN", "yt-dlp")
    try:
        proc = await asyncio.create_subprocess_exec(
            binary,
            "--no-playlist",
            "--no-warnings",
            "--ignore-config",
            "-f",
            "bestaudio/best",
            "--dump-single-json",
            "--",
            target,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError as exc:
        msg = "yt-dlp is not installed on this bot host."
        raise MusicError(msg) from exc
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), EXTRACT_TIMEOUT)
    except TimeoutError as exc:
        proc.kill()
        await proc.communicate()
        msg = "Searching for that track timed out. Try again."
        raise MusicError(msg) from exc
    if proc.returncode != 0 or not stdout:
        detail = stderr.decode("utf-8", "replace").strip().splitlines()
        log.warning(
            "yt-dlp failed (%s): %s", proc.returncode, detail[-1] if detail else ""
        )
        msg = "Could not load audio for that track."
        raise MusicError(msg)
    try:
        return parse_ytdlp_json(stdout.decode("utf-8", "replace"), requester)
    except (ValueError, KeyError, TypeError) as exc:
        msg = "Could not parse track details from yt-dlp."
        raise MusicError(msg) from exc


def build_ffmpeg_source(
    track: Track, *, ffmpeg: str | None = None
) -> discord.FFmpegPCMAudio:
    before = [
        "-reconnect",
        "1",
        "-reconnect_streamed",
        "1",
        "-reconnect_delay_max",
        "5",
    ]
    if track.http_headers:
        header_blob = "".join(f"{k}: {v}\r\n" for k, v in track.http_headers.items())
        before.extend(["-headers", header_blob])
    before_str = " ".join(
        f'"{part}"' if (" " in part or "\r" in part) else part for part in before
    )
    exe = ffmpeg or os.environ.get("KOKORO_FFMPEG", "ffmpeg")
    return discord.FFmpegPCMAudio(
        track.stream_url,
        executable=exe,
        before_options=before_str,
        options="-vn",
    )


def music_actions(*, paused: bool = False) -> tuple[ui.Action, ...]:
    return (
        ui.Action("▶️ Resume" if paused else "⏸️ Pause", "pause", main=True),
        ui.Action("⏭️ Skip", "skip"),
        ui.Action("📜 Queue", "queue"),
        ui.Action("⏹️ Stop", "stop"),
    )


class Music(commands.Cog):
    def __init__(self, tts: TTS, hub: GuildAudioHub) -> None:
        super().__init__()
        self.tts = tts
        self.hub = hub
        self.guilds: dict[int, GuildMusic] = {}

    def _state(self, guild_id: int) -> GuildMusic:
        state = self.guilds.get(guild_id)
        if state is None:
            state = GuildMusic()
            self.guilds[guild_id] = state
        return state

    def _ensure_worker(self, guild: discord.Guild) -> None:
        state = self._state(guild.id)
        if state.worker is None or state.worker.done():
            state.worker = asyncio.create_task(self._play_loop(guild, state))

    async def _play_loop(self, guild: discord.Guild, state: GuildMusic) -> None:
        loop = asyncio.get_running_loop()
        try:
            while state.queue:
                vc = guild_voice_client(guild)
                if vc is None or not vc.is_connected():
                    state.queue.clear()
                    return
                track = state.queue.popleft()
                state.current = track
                done = asyncio.Event()
                state.track_done = done
                try:
                    source = build_ffmpeg_source(track)
                    self.hub.play_music(
                        guild.id,
                        vc,
                        source,
                        on_done=lambda ev=done: loop.call_soon_threadsafe(ev.set),
                    )
                    log.info(
                        "Music playing guild=%s title=%r duration=%ds",
                        guild.id,
                        track.title,
                        track.duration,
                    )
                    await done.wait()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    log.exception("Music playback error for %r", track.title)
                finally:
                    state.current = None
                    state.track_done = None
        finally:
            state.current = None
            state.track_done = None

    def skip_track(self, guild: discord.Guild, clear_all: bool = False) -> bool:
        state = self.guilds.get(guild.id)
        if state is None:
            return False
        had_work = state.current is not None or bool(state.queue)
        if clear_all:
            state.queue.clear()
        mixer = self.hub.mixer_for(guild.id)
        stopped = mixer.stop_music()
        if state.track_done is not None:
            state.track_done.set()
        return had_work or stopped

    def stop_guild(self, guild: discord.Guild) -> None:
        state = self.guilds.pop(guild.id, None)
        if state is not None:
            state.queue.clear()
            state.current = None
            if state.track_done is not None:
                state.track_done.set()
            if state.worker is not None and not state.worker.done():
                state.worker.cancel()
        self.hub.mixer_for(guild.id).stop_music()

    async def play_track(self, ctx: commands.Context[commands.Bot], query: str) -> None:
        guild = ctx.guild
        if guild is None:
            return
        vc = await self.tts.ensure_voice(ctx)
        if vc is None:
            return
        state = self._state(guild.id)
        if len(state.queue) >= MAX_QUEUE:
            await ui.show(
                ctx,
                ui.card(f"Music queue is full (max {MAX_QUEUE} tracks).", ui.CAPY),
            )
            return
        async with ctx.typing():
            try:
                track = await extract_track(query, ctx.author.display_name)
            except MusicError as exc:
                await ui.show(ctx, ui.card(f"🎵 {exc}", ui.CAPY))
                return
        position = len(state.queue) + (1 if state.current is not None else 0)
        state.queue.append(track)
        self._ensure_worker(guild)
        dur = format_duration(track.duration)
        link = (
            f"[{track.title}]({track.webpage_url})"
            if track.webpage_url
            else track.title
        )
        if position == 0:
            body = (
                f"🎵 **Now playing:** {link} (`{dur}`)\n"
                f"-# Requested by {track.requester}"
            )
        else:
            body = (
                f"🎵 **Queued #{position}:** {link} (`{dur}`)\n"
                f"-# Requested by {track.requester}"
            )
        mixer = self.hub.mixer_for(guild.id)
        await ui.show(
            ctx,
            ui.card(body, ui.CAPY, actions=music_actions(paused=mixer.music_paused)),
        )

    @commands.command(
        aliases=("q", "np", "nowplaying"),
        help="Show the current song and upcoming music queue.",
    )
    @commands.guild_only()
    async def queue(self, ctx: commands.Context[commands.Bot]) -> None:
        guild = ctx.guild
        if guild is None:
            return
        state = self.guilds.get(guild.id)
        mixer = self.hub.mixer_for(guild.id)
        if state is None or (state.current is None and not state.queue):
            await ui.show(
                ctx,
                ui.card(
                    "🎵 Nothing is in the music queue. Use `?play <song or URL>`!",
                    ui.CAPY,
                    actions=(
                        ui.Action(
                            "🎵 Play a Song",
                            "play",
                            (ui.Field("Song name or URL", "lofi hip hop radio"),),
                            main=True,
                        ),
                    ),
                ),
            )
            return
        lines: list[str] = []
        if state.current is not None:
            status = "⏸️ Paused" if mixer.music_paused else "▶️ Playing"
            dur = format_duration(state.current.duration)
            lines.append(
                f"{status}: **{state.current.title}** (`{dur}`) — "
                f"{state.current.requester}"
            )
        if state.queue:
            lines.append("")
            lines.append("**Up next:**")
            for idx, item in enumerate(list(state.queue)[:10], start=1):
                lines.append(
                    f"`{idx}.` {item.title} (`{format_duration(item.duration)}`) — "
                    f"{item.requester}"
                )
            extra = len(state.queue) - 10
            if extra > 0:
                lines.append(f"-# …and {extra} more in queue")
        await ui.show(
            ctx,
            ui.card(
                "\n".join(lines),
                ui.CAPY,
                actions=music_actions(paused=mixer.music_paused),
            ),
        )

    @commands.command(
        aliases=("resume", "unpause"),
        help="Pause or resume the currently playing song.",
    )
    @commands.guild_only()
    async def pause(self, ctx: commands.Context[commands.Bot]) -> None:
        guild = ctx.guild
        if guild is None:
            return
        mixer = self.hub.mixer_for(guild.id)
        invoked = (ctx.invoked_with or "pause").casefold()
        if invoked in {"resume", "unpause"}:
            if not mixer.set_music_paused(paused=False):
                await ui.show(ctx, ui.card("No song is playing right now.", ui.CAPY))
                return
            paused = False
        else:
            paused = mixer.toggle_music_pause()
            if paused is None:
                await ui.show(ctx, ui.card("No song is playing right now.", ui.CAPY))
                return
        state = self.guilds.get(guild.id)
        title = state.current.title if state and state.current else "current track"
        body = f"⏸️ Paused **{title}**." if paused else f"▶️ Resumed **{title}**."
        await ui.show(ctx, ui.card(body, ui.CAPY, actions=music_actions(paused=paused)))

    @commands.command(
        help="Stop music playback and clear the music queue.",
    )
    @commands.guild_only()
    async def stop(self, ctx: commands.Context[commands.Bot]) -> None:
        guild = ctx.guild
        if guild is None:
            return
        had_music = self.hub.mixer_for(guild.id).has_music or bool(
            self.guilds.get(guild.id) and self.guilds[guild.id].queue
        )
        self.stop_guild(guild)
        body = (
            "⏹️ Stopped music and cleared the queue."
            if had_music
            else "No music is playing right now."
        )
        await ui.show(ctx, ui.card(body, ui.CAPY))

    @override
    async def cog_unload(self) -> None:
        for state in list(self.guilds.values()):
            state.queue.clear()
            if state.track_done is not None:
                state.track_done.set()
            if state.worker is not None and not state.worker.done():
                state.worker.cancel()
        tasks = [
            s.worker
            for s in self.guilds.values()
            if s.worker is not None and not s.worker.done()
        ]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self.guilds.clear()
