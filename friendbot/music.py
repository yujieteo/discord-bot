import asyncio
import contextlib
import json
import logging
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, override
from urllib.parse import urlparse

import discord
from discord.ext import commands

from friendbot import ui
from friendbot.limits import can_post
from friendbot.tts import TTS, guild_voice_client
from friendbot.vc_stage import VCStageHub
from friendbot.voice_mixer import GuildAudioHub, VoiceMixer

log = logging.getLogger(__name__)

MAX_QUEUE = 20
MAX_TRACK_SECONDS = 20 * 60
EXTRACT_TIMEOUT = 25.0
STREAM_URL_TTL = 20 * 60.0
PREFETCH_LEAD_SECONDS = 25.0
CONTROLLER_TIMEOUT = 3600.0
PROGRESS_WIDTH = 12
MUSIC_LOUDNORM_FILTER = (
    "loudnorm=I=-16:TP=-1.5:LRA=11,"
    "alimiter=limit=0.85:attack=5:release=50:level=false:latency=true"
)
BLOCKED_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})


class MusicError(RuntimeError):
    pass


@dataclass(frozen=True)
class SearchCandidate:
    title: str
    url: str
    duration: int
    channel: str = ""


@dataclass(frozen=True)
class Track:
    title: str
    webpage_url: str
    stream_url: str
    duration: int
    requester: str
    http_headers: dict[str, str] = field(default_factory=dict)
    fetched_at: float = field(default_factory=time.monotonic)


@dataclass
class GuildMusic:
    queue: deque[Track] = field(default_factory=deque)
    current: Track | None = None
    worker: asyncio.Task[None] | None = None
    track_done: asyncio.Event | None = None
    skip_requested: bool = False
    stop_requested: bool = False
    prefetched: Track | None = None
    prefetch_task: asyncio.Task[None] | None = None
    controller_msg: discord.Message | None = None
    controller_view: "MusicPlayerView | None" = None
    channel: discord.abc.Messageable | None = None
    last_notice: str = ""
    last_track_ended_at: float = 0.0


def format_duration(seconds: int) -> str:
    if seconds <= 0:
        return "?:??"
    mins, secs = divmod(seconds, 60)
    hours, mins = divmod(mins, 60)
    if hours:
        return f"{hours}:{mins:02d}:{secs:02d}"
    return f"{mins}:{secs:02d}"


def format_progress_bar(elapsed: float, duration: int) -> str:
    elapsed_i = max(0, int(elapsed))
    if duration <= 0:
        return f"`{format_duration(elapsed_i)}`"
    clamped = min(elapsed_i, duration)
    ratio = clamped / duration
    pos = min(PROGRESS_WIDTH - 1, int(ratio * PROGRESS_WIDTH))
    bar = "━" * pos + "●" + "─" * (PROGRESS_WIDTH - 1 - pos)
    return f"`{format_duration(clamped)}` {bar} `{format_duration(duration)}`"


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


def pick_playable_search_candidates(raw_json: str) -> list[SearchCandidate]:
    data: Any = json.loads(raw_json)
    if not isinstance(data, dict):
        return []
    entries = data.get("entries")
    if not isinstance(entries, list):
        return []
    found: list[SearchCandidate] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        if entry.get("is_live") is True or entry.get("live_status") == "is_live":
            continue
        dur_raw = entry.get("duration")
        dur = int(dur_raw) if isinstance(dur_raw, int | float) and dur_raw > 0 else 0
        if dur > MAX_TRACK_SECONDS:
            continue
        url = str(entry.get("webpage_url") or entry.get("url") or "").strip()
        if not url:
            continue
        if "://" not in url and entry.get("id"):
            url = f"https://www.youtube.com/watch?v={entry['id']}"
        title = str(entry.get("title") or "").strip()
        channel = str(entry.get("channel") or entry.get("uploader") or "").strip()
        found.append(
            SearchCandidate(title=title, url=url, duration=dur, channel=channel)
        )
    return found


def pick_playable_search_urls(raw_json: str) -> list[str]:
    return [c.url for c in pick_playable_search_candidates(raw_json)]


async def search_track_candidates(
    query: str, *, limit: int = 8, ytdlp: str | None = None
) -> list[SearchCandidate]:
    """Return lightweight YouTube search candidates with titles, channels, durations."""
    cleaned = " ".join(query.split()).strip()
    if not cleaned or "://" in cleaned:
        return []
    n = max(1, min(12, limit))
    try:
        flat = await _run_ytdlp(
            [
                "--flat-playlist",
                "--no-warnings",
                "--ignore-config",
                "--dump-single-json",
                "--",
                f"ytsearch{n}:{cleaned}",
            ],
            ytdlp=ytdlp,
        )
        return pick_playable_search_candidates(flat.decode("utf-8", "replace"))
    except (MusicError, ValueError, KeyError, TypeError):
        return []


def pick_playable_search_url(raw_json: str) -> str | None:
    urls = pick_playable_search_urls(raw_json)
    return urls[0] if urls else None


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
        fetched_at=time.monotonic(),
    )


async def _run_ytdlp(args: list[str], *, ytdlp: str | None = None) -> bytes:
    binary = ytdlp or os.environ.get("YTDLP_BIN", "yt-dlp")
    try:
        proc = await asyncio.create_subprocess_exec(
            binary,
            *args,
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
    return stdout


async def extract_track(
    query: str, requester: str, *, ytdlp: str | None = None
) -> Track:
    target = sanitize_query(query)
    candidates: list[str] = [target]
    if target.startswith("ytsearch1:"):
        search_terms = target.removeprefix("ytsearch1:")
        with contextlib.suppress(MusicError, ValueError, KeyError, TypeError):
            flat = await _run_ytdlp(
                [
                    "--flat-playlist",
                    "--no-warnings",
                    "--ignore-config",
                    "--dump-single-json",
                    "--",
                    f"ytsearch5:{search_terms}",
                ],
                ytdlp=ytdlp,
            )
            picked = pick_playable_search_urls(flat.decode("utf-8", "replace"))
            if picked:
                candidates = picked[:3]
    last_err: MusicError | None = None
    for candidate in candidates:
        try:
            stdout = await _run_ytdlp(
                [
                    "--no-playlist",
                    "--no-warnings",
                    "--ignore-config",
                    "-f",
                    "bestaudio/best",
                    "--dump-single-json",
                    "--",
                    candidate,
                ],
                ytdlp=ytdlp,
            )
            return parse_ytdlp_json(stdout.decode("utf-8", "replace"), requester)
        except MusicError as exc:
            last_err = exc
        except (ValueError, KeyError, TypeError) as exc:
            last_err = MusicError("Could not parse track details from yt-dlp.")
            log.debug("yt-dlp JSON parse error for %s: %s", candidate, exc)
    if last_err is not None:
        raise last_err
    msg = "Could not load audio for that track."
    raise MusicError(msg)


async def refresh_track(track: Track, *, ytdlp: str | None = None) -> Track:
    if not track.webpage_url:
        return track
    return await extract_track(track.webpage_url, track.requester, ytdlp=ytdlp)


def build_ffmpeg_source(
    track: Track, *, ffmpeg: str | None = None, normalize: bool = True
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
    opts = f"-vn -af {MUSIC_LOUDNORM_FILTER}" if normalize else "-vn"
    return discord.FFmpegPCMAudio(
        track.stream_url,
        executable=exe,
        before_options=before_str,
        options=opts,
    )


def render_controller_text(state: GuildMusic, mixer: VoiceMixer) -> str:
    lines: list[str] = []
    if state.current is not None:
        status = "⏸️ **Paused**" if mixer.music_paused else "▶️ **Now Playing**"
        link = (
            f"[{state.current.title}]({state.current.webpage_url})"
            if state.current.webpage_url
            else state.current.title
        )
        progress = format_progress_bar(
            mixer.music_elapsed_seconds, state.current.duration
        )
        lines.append(f"{status}: {link}")
        lines.append(f"{progress} · requested by **{state.current.requester}**")
    elif state.queue:
        lines.append("🎵 **Loading next track…**")
    else:
        lines.append("🎵 **Music Player** — nothing is playing right now.")
    if state.queue:
        lines.append("")
        lines.append(f"**Up next ({len(state.queue)}):**")
        for idx, item in enumerate(list(state.queue)[:8], start=1):
            lines.append(
                f"`{idx}.` {item.title} (`{format_duration(item.duration)}`) — "
                f"{item.requester}"
            )
        extra = len(state.queue) - 8
        if extra > 0:
            lines.append(f"-# …and {extra} more in queue")
    if state.last_notice:
        lines.append("")
        lines.append(f"-# {state.last_notice}")
    return "\n".join(lines)


def music_actions(*, paused: bool = False) -> tuple[ui.Action, ...]:
    return (
        ui.Action("▶️ Resume" if paused else "⏸️ Pause", "pause", main=True),
        ui.Action("⏭️ Skip", "skip"),
        ui.Action("📜 Queue", "queue"),
        ui.Action("⏹️ Stop", "stop"),
    )


class AddSongModal(discord.ui.Modal, title="Add Song to Queue"):
    query: discord.ui.TextInput["AddSongModal"] = discord.ui.TextInput(
        label="Song name or YouTube URL",
        placeholder="lofi hip hop or https://youtu.be/...",
        max_length=200,
    )

    def __init__(self, music: "Music", guild: discord.Guild) -> None:
        super().__init__(timeout=180.0)
        self.music = music
        self.guild = guild

    @override
    async def on_submit(self, interaction: discord.Interaction) -> None:
        raw = self.query.value.strip()
        if not raw:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Give me a song name or URL.", ephemeral=True
                )
            return
        try:
            await interaction.response.defer(ephemeral=True)
        except (discord.NotFound, discord.HTTPException):
            return
        err = await self.music.enqueue_from_interaction(interaction, self.guild, raw)
        with contextlib.suppress(discord.HTTPException):
            if err:
                await interaction.followup.send(err, ephemeral=True)
            else:
                await interaction.followup.send(
                    f"🎵 Added **{raw[:80]}**!", ephemeral=True
                )


class QueueRemoveSelect(discord.ui.Select["MusicPlayerView"]):
    def __init__(self, music: "Music", guild: discord.Guild, tracks: list[Track]):
        options = [
            discord.SelectOption(
                label=f"{idx}. {track.title[:80]}",
                description=f"{format_duration(track.duration)} · {track.requester}"[
                    :100
                ],
                value=str(idx - 1),
            )
            for idx, track in enumerate(tracks[:15], start=1)
        ]
        super().__init__(
            placeholder="🗑️ Remove a queued track…",
            options=options,
            row=1,
        )
        self.music = music
        self.guild = guild

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        idx = int(self.values[0])
        removed = self.music.remove_queued_track(self.guild, idx)
        state = self.music._state(self.guild.id)
        if removed is not None:
            state.last_notice = f"🗑️ Removed **{removed.title}** from queue."
        await self.music.edit_controller_interaction(interaction, self.guild)


class MusicPlayerView(discord.ui.View):
    """Single live per-guild controller using direct in-place interaction edits."""

    def __init__(self, music: "Music", guild: discord.Guild) -> None:
        super().__init__(timeout=CONTROLLER_TIMEOUT)
        self.music = music
        self.guild = guild
        self.sync_items()

    def sync_items(self) -> None:
        self.clear_items()
        state = self.music._state(self.guild.id)
        mixer = self.music.hub.mixer_for(self.guild.id)
        active = state.current is not None or bool(state.queue)

        pause_btn: discord.ui.Button[MusicPlayerView] = discord.ui.Button(
            label="▶️ Resume" if mixer.music_paused else "⏸️ Pause",
            style=discord.ButtonStyle.primary,
            disabled=state.current is None,
            row=0,
        )

        async def on_pause(interaction: discord.Interaction) -> None:
            mixer_now = self.music.hub.mixer_for(self.guild.id)
            paused = mixer_now.toggle_music_pause()
            st = self.music._state(self.guild.id)
            if paused is not None:
                st.last_notice = "⏸️ Paused." if paused else "▶️ Resumed."
            await self.music.edit_controller_interaction(interaction, self.guild)

        pause_btn.callback = on_pause
        self.add_item(pause_btn)

        skip_btn: discord.ui.Button[MusicPlayerView] = discord.ui.Button(
            label="⏭️ Skip",
            style=discord.ButtonStyle.secondary,
            disabled=not active,
            row=0,
        )

        async def on_skip(interaction: discord.Interaction) -> None:
            self.music.skip_track(self.guild, clear_all=False)
            st = self.music._state(self.guild.id)
            st.last_notice = "⏭️ Skipped track."
            await self.music.edit_controller_interaction(interaction, self.guild)

        skip_btn.callback = on_skip
        self.add_item(skip_btn)

        stop_btn: discord.ui.Button[MusicPlayerView] = discord.ui.Button(
            label="⏹️ Stop",
            style=discord.ButtonStyle.danger,
            disabled=not active,
            row=0,
        )

        async def on_stop(interaction: discord.Interaction) -> None:
            self.music.stop_guild(self.guild, retire_controller=False)
            st = self.music._state(self.guild.id)
            st.last_notice = "⏹️ Stopped playback and cleared the queue."
            await self.music.edit_controller_interaction(interaction, self.guild)

        stop_btn.callback = on_stop
        self.add_item(stop_btn)

        add_btn: discord.ui.Button[MusicPlayerView] = discord.ui.Button(
            label="🎵 Add Song",
            style=discord.ButtonStyle.secondary,
            row=0,
        )

        async def on_add(interaction: discord.Interaction) -> None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_modal(
                    AddSongModal(self.music, self.guild)
                )

        add_btn.callback = on_add
        self.add_item(add_btn)

        refresh_btn: discord.ui.Button[MusicPlayerView] = discord.ui.Button(
            label="🔄",
            style=discord.ButtonStyle.secondary,
            row=0,
        )

        async def on_refresh(interaction: discord.Interaction) -> None:
            await self.music.edit_controller_interaction(interaction, self.guild)

        refresh_btn.callback = on_refresh
        self.add_item(refresh_btn)

        if state.queue:
            self.add_item(QueueRemoveSelect(self.music, self.guild, list(state.queue)))

    @override
    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        return can_post(interaction.channel)


class Music(commands.Cog):
    def __init__(
        self,
        tts: TTS,
        hub: GuildAudioHub,
        *,
        stage: VCStageHub | None = None,
    ) -> None:
        super().__init__()
        self.tts = tts
        self.hub = hub
        self.stage = stage
        self.guilds: dict[int, GuildMusic] = {}
        self._cleanup_tasks: set[asyncio.Task[None]] = set()

    def _publish_stage(self, guild_id: int) -> None:
        if self.stage is None:
            return
        state = self.guilds.get(guild_id)
        if state is None or state.current is None:
            self.stage.publish(
                guild_id,
                activity="music",
                phase="idle",
                title="Music Player",
                subtitle="Queue empty — use ?play <song> to start listening!",
                payload={
                    "track": "",
                    "requester": "",
                    "elapsed": 0.0,
                    "duration": 0,
                    "paused": False,
                    "queue": [],
                },
            )
            return
        mixer = self.hub.mixer_for(guild_id)
        paused = mixer.music_paused
        self.stage.publish(
            guild_id,
            activity="music",
            phase="paused" if paused else "playing",
            title="Music Player",
            subtitle=state.last_notice or ("Paused" if paused else "Live in VC"),
            payload={
                "track": state.current.title,
                "requester": state.current.requester,
                "elapsed": round(mixer.music_elapsed_seconds, 2),
                "duration": state.current.duration,
                "paused": paused,
                "queue": [t.title for t in list(state.queue)[:8]],
            },
        )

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

    def _cancel_prefetch(self, state: GuildMusic) -> None:
        if state.prefetch_task is not None and not state.prefetch_task.done():
            state.prefetch_task.cancel()
        state.prefetch_task = None

    def _schedule_prefetch(self, state: GuildMusic, current_duration: int) -> None:
        self._cancel_prefetch(state)
        if not state.queue:
            return
        upcoming = state.queue[0]
        if not upcoming.webpage_url:
            return
        delay = max(0.0, current_duration - PREFETCH_LEAD_SECONDS)

        async def _prefetch() -> None:
            try:
                if delay > 0:
                    await asyncio.sleep(delay)
                if (
                    not state.queue
                    or state.queue[0].webpage_url != upcoming.webpage_url
                ):
                    return
                age = time.monotonic() - state.queue[0].fetched_at
                if age < STREAM_URL_TTL * 0.5 and state.queue[0].stream_url:
                    state.prefetched = state.queue[0]
                    return
                refreshed = await refresh_track(state.queue[0])
                state.prefetched = refreshed
                log.info("Music prefetched fresh stream for %r", refreshed.title)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.warning("Speculative music prefetch failed", exc_info=True)

        state.prefetch_task = asyncio.create_task(_prefetch())

    async def _retire_controller(self, state: GuildMusic) -> None:
        old_view = state.controller_view
        old_msg = state.controller_msg
        state.controller_view = None
        state.controller_msg = None
        if old_view is not None:
            old_view.stop()
        if old_msg is not None:
            with contextlib.suppress(discord.HTTPException):
                await old_msg.edit(view=None)

    async def refresh_controller(self, guild: discord.Guild) -> None:
        self._publish_stage(guild.id)
        state = self.guilds.get(guild.id)
        if state is None or state.controller_msg is None:
            return
        mixer = self.hub.mixer_for(guild.id)
        if state.controller_view is None:
            state.controller_view = MusicPlayerView(self, guild)
        else:
            state.controller_view.sync_items()
        content = render_controller_text(state, mixer)
        try:
            await state.controller_msg.edit(
                content=content,
                view=state.controller_view,
                allowed_mentions=ui.NONE,
            )
        except discord.HTTPException:
            log.debug("Controller message edit failed in guild %s", guild.id)

    async def edit_controller_interaction(
        self, interaction: discord.Interaction, guild: discord.Guild
    ) -> None:
        self._publish_stage(guild.id)
        state = self._state(guild.id)
        mixer = self.hub.mixer_for(guild.id)
        view = state.controller_view or MusicPlayerView(self, guild)
        view.sync_items()
        state.controller_view = view
        content = render_controller_text(state, mixer)
        if interaction.response.is_done():
            if state.controller_msg is not None:
                with contextlib.suppress(discord.HTTPException):
                    await state.controller_msg.edit(
                        content=content, view=view, allowed_mentions=ui.NONE
                    )
        else:
            await interaction.response.edit_message(
                content=content, view=view, allowed_mentions=ui.NONE
            )

    async def post_controller(
        self,
        ctx: commands.Context[commands.Bot],
        guild: discord.Guild,
    ) -> None:
        state = self._state(guild.id)
        state.channel = ctx.channel
        await self._retire_controller(state)
        mixer = self.hub.mixer_for(guild.id)
        view = MusicPlayerView(self, guild)
        content = render_controller_text(state, mixer)
        msg = await ctx.reply(
            content,
            view=view,
            allowed_mentions=ui.NONE,
            suppress_embeds=True,
        )
        state.controller_msg = msg
        state.controller_view = view
        self._publish_stage(guild.id)

    def remove_queued_track(self, guild: discord.Guild, index: int) -> Track | None:
        state = self.guilds.get(guild.id)
        if state is None or index < 0 or index >= len(state.queue):
            return None
        items = list(state.queue)
        removed = items.pop(index)
        state.queue = deque(items)
        if (
            state.prefetched is not None
            and state.prefetched.webpage_url == removed.webpage_url
        ):
            state.prefetched = None
        return removed

    async def enqueue_from_interaction(
        self,
        interaction: discord.Interaction,
        guild: discord.Guild,
        query: str,
    ) -> str | None:
        member = interaction.user
        vc = guild_voice_client(guild)
        if vc is None or not vc.is_connected():
            voice_state = getattr(member, "voice", None)
            channel = getattr(voice_state, "channel", None)
            if channel is None:
                return "Join a voice channel first!"
            vc = await self.tts._connect_channel(guild, channel)
            if vc is None:
                return "Could not join your voice channel."
        state = self._state(guild.id)
        if len(state.queue) >= MAX_QUEUE:
            return f"Music queue is full (max {MAX_QUEUE} tracks)."
        try:
            track = await extract_track(query, member.display_name)
        except MusicError as exc:
            return f"🎵 {exc}"
        state.queue.append(track)
        state.last_notice = f"🎵 Added **{track.title}** ({member.display_name})."
        self._ensure_worker(guild)
        await self.refresh_controller(guild)
        return None

    async def _play_single_attempt(
        self,
        guild: discord.Guild,
        vc: discord.VoiceClient,
        state: GuildMusic,
        track: Track,
    ) -> tuple[float, int | None]:
        loop = asyncio.get_running_loop()
        done = asyncio.Event()
        state.track_done = done
        state.skip_requested = False
        source = build_ffmpeg_source(track)
        handoff_ms = (
            (time.perf_counter() - state.last_track_ended_at) * 1000
            if state.last_track_ended_at > 0
            else 0.0
        )
        self.hub.play_music(
            guild.id,
            vc,
            source,
            on_done=lambda ev=done: loop.call_soon_threadsafe(ev.set),
        )
        log.info(
            "Music playing guild=%s title=%r duration=%ds handoff_ms=%.1f",
            guild.id,
            track.title,
            track.duration,
            handoff_ms,
        )
        await self.refresh_controller(guild)
        self._schedule_prefetch(state, track.duration)
        await done.wait()
        self._cancel_prefetch(state)
        mixer = self.hub.mixer_for(guild.id)
        elapsed = mixer.music_elapsed_seconds
        proc = getattr(source, "_process", None)
        returncode = getattr(proc, "returncode", None)
        return elapsed, returncode if isinstance(returncode, int) else None

    async def _play_loop(self, guild: discord.Guild, state: GuildMusic) -> None:
        try:
            while state.queue:
                vc = guild_voice_client(guild)
                if vc is None or not vc.is_connected():
                    state.queue.clear()
                    break
                track = state.queue.popleft()
                state.stop_requested = False
                if (
                    state.prefetched is not None
                    and state.prefetched.webpage_url == track.webpage_url
                ):
                    track = state.prefetched
                    state.prefetched = None
                elif track.webpage_url and (
                    not track.stream_url
                    or time.monotonic() - track.fetched_at > STREAM_URL_TTL
                ):
                    try:
                        track = await refresh_track(track)
                    except MusicError as exc:
                        state.last_notice = f"⚠️ Could not load **{track.title}**: {exc}"
                        await self.refresh_controller(guild)
                        continue
                state.current = track
                state.last_notice = ""
                try:
                    for attempt in range(2):
                        elapsed, rc = await self._play_single_attempt(
                            guild, vc, state, track
                        )
                        premature = (
                            not state.skip_requested
                            and not state.stop_requested
                            and vc.is_connected()
                            and (
                                (rc not in (None, 0))
                                or (
                                    track.duration >= 15
                                    and elapsed < min(track.duration - 5, 5.0)
                                )
                            )
                        )
                        if not premature:
                            break
                        if attempt == 0 and track.webpage_url:
                            log.warning(
                                "Music track %r exited prematurely "
                                "(elapsed=%.1fs rc=%s); refreshing URL and retrying",
                                track.title,
                                elapsed,
                                rc,
                            )
                            try:
                                track = await refresh_track(track)
                                state.current = track
                                continue
                            except MusicError:
                                pass
                        log.warning(
                            "Music track %r failed playback (elapsed=%.1fs rc=%s)",
                            track.title,
                            elapsed,
                            rc,
                        )
                        state.last_notice = (
                            f"⚠️ Playback failed for **{track.title}** — skipped."
                        )
                        break
                except asyncio.CancelledError:
                    raise
                except Exception:
                    log.exception("Music playback error for %r", track.title)
                    state.last_notice = (
                        f"⚠️ Playback error for **{track.title}** — skipped."
                    )
                finally:
                    state.last_track_ended_at = time.perf_counter()
                    state.current = None
                    state.track_done = None
                    state.skip_requested = False
        finally:
            self._cancel_prefetch(state)
            state.current = None
            state.track_done = None
            state.last_track_ended_at = 0.0
            await self.refresh_controller(guild)

    def skip_track(self, guild: discord.Guild, clear_all: bool = False) -> bool:
        state = self.guilds.get(guild.id)
        if state is None:
            return False
        had_work = state.current is not None or bool(state.queue)
        state.skip_requested = True
        if clear_all:
            state.queue.clear()
            state.prefetched = None
        mixer = self.hub.mixer_for(guild.id)
        stopped = mixer.stop_music()
        if state.track_done is not None:
            state.track_done.set()
        return had_work or stopped

    def stop_guild(
        self, guild: discord.Guild, *, retire_controller: bool = True
    ) -> None:
        state = self.guilds.get(guild.id)
        if state is not None:
            state.stop_requested = True
            state.queue.clear()
            state.current = None
            state.prefetched = None
            self._cancel_prefetch(state)
            if state.track_done is not None:
                state.track_done.set()
            if state.worker is not None and not state.worker.done():
                state.worker.cancel()
            if retire_controller:
                old_msg = state.controller_msg
                if state.controller_view is not None:
                    state.controller_view.stop()
                state.controller_view = None
                state.controller_msg = None
                self.guilds.pop(guild.id, None)
                if old_msg is not None:
                    with contextlib.suppress(RuntimeError):
                        loop = asyncio.get_running_loop()
                        task = loop.create_task(self._clear_message_view(old_msg))
                        self._cleanup_tasks.add(task)
                        task.add_done_callback(self._cleanup_tasks.discard)
        self.hub.mixer_for(guild.id).stop_music()

    async def _clear_message_view(self, msg: discord.Message) -> None:
        with contextlib.suppress(discord.HTTPException):
            await msg.edit(view=None)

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
        if position > 0:
            state.last_notice = f"🎵 Queued #{position}: **{track.title}**"
        else:
            state.last_notice = ""
        self._ensure_worker(guild)
        await self.post_controller(ctx, guild)

    @commands.command(
        aliases=("q", "np", "nowplaying"),
        help="Show the live music player, progress bar, and upcoming queue.",
    )
    @commands.guild_only()
    async def queue(self, ctx: commands.Context[commands.Bot]) -> None:
        guild = ctx.guild
        if guild is None:
            return
        await self.post_controller(ctx, guild)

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
        state = self._state(guild.id)
        title = state.current.title if state.current else "current track"
        state.last_notice = (
            f"⏸️ Paused **{title}**." if paused else f"▶️ Resumed **{title}**."
        )
        if state.controller_msg is not None:
            await self.refresh_controller(guild)
            with contextlib.suppress(discord.HTTPException):
                await ctx.message.add_reaction("⏸️" if paused else "▶️")
        else:
            await self.post_controller(ctx, guild)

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
        state = self.guilds.get(guild.id)
        self.stop_guild(guild, retire_controller=False)
        if state is not None and state.controller_msg is not None:
            state.last_notice = (
                "⏹️ Stopped music and cleared the queue."
                if had_music
                else "No music is playing right now."
            )
            await self.refresh_controller(guild)
            with contextlib.suppress(discord.HTTPException):
                await ctx.message.add_reaction("⏹️")
            return
        body = (
            "⏹️ Stopped music and cleared the queue."
            if had_music
            else "No music is playing right now."
        )
        await ui.show(ctx, ui.card(body, ui.CAPY))

    @override
    async def cog_unload(self) -> None:
        for state in list(self.guilds.values()):
            self._cancel_prefetch(state)
            state.queue.clear()
            if state.controller_view is not None:
                state.controller_view.stop()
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
