from __future__ import annotations

import contextlib
import secrets
from collections.abc import Awaitable, Callable, Mapping
from typing import Protocol, override

import discord

from friendbot import ui
from friendbot.limits import can_post
from friendbot.music_models import GuildMusic
from friendbot.storage_voice import (
    MAX_PLAYLIST_TRACKS,
    MusicPlaylist,
    PlaylistTrackRecord,
    VoiceStorage,
)


class PlaylistHost(Protocol):
    @property
    def store(self) -> VoiceStorage | None: ...

    @property
    def guilds(self) -> Mapping[int, GuildMusic]: ...

    def save_current_queue_as_playlist(
        self,
        guild: discord.Guild,
        name: str,
        *,
        owner_id: int,
        owner_name: str,
    ) -> str: ...

    def add_current_track_to_playlist(
        self,
        guild: discord.Guild,
        name: str,
        *,
        actor_id: int,
        actor_name: str,
    ) -> str: ...

    async def add_query_to_playlist(
        self,
        guild: discord.Guild,
        name: str,
        query: str,
        *,
        actor_id: int,
        actor_name: str,
    ) -> str: ...

    async def play_saved_playlist_from_interaction(
        self,
        interaction: discord.Interaction,
        guild: discord.Guild,
        name: str,
        *,
        shuffle: bool = False,
    ) -> str | None: ...


PLAYLIST_VIEW_TIMEOUT = 600.0
PLAYLIST_PAGE_SIZE = 15


def _fmt_dur(seconds: int) -> str:
    if seconds <= 0:
        return "?:??"
    mins, secs = divmod(seconds, 60)
    hours, mins = divmod(mins, 60)
    return f"{hours}:{mins:02d}:{secs:02d}" if hours else f"{mins}:{secs:02d}"


def _can_manage_playlist(
    member: discord.User | discord.Member, playlist: MusicPlaylist
) -> bool:
    if member.id == playlist.owner_id:
        return True
    perms = getattr(member, "guild_permissions", None)
    return bool(
        perms is not None
        and (
            getattr(perms, "manage_guild", False)
            or getattr(perms, "administrator", False)
        )
    )


class SaveQueueAsPlaylistModal(discord.ui.Modal, title="Save Queue as Playlist"):
    playlist_name: discord.ui.TextInput[SaveQueueAsPlaylistModal] = (
        discord.ui.TextInput(
            label="Playlist name",
            placeholder="Late Night Classical",
            max_length=64,
        )
    )

    def __init__(
        self,
        music: PlaylistHost,
        guild: discord.Guild,
        *,
        on_saved: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        super().__init__(timeout=180.0)
        self.music = music
        self.guild = guild
        self._on_saved = on_saved

    @override
    async def on_submit(self, interaction: discord.Interaction) -> None:
        msg = self.music.save_current_queue_as_playlist(
            self.guild,
            self.playlist_name.value.strip(),
            owner_id=interaction.user.id,
            owner_name=interaction.user.display_name,
        )
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.send_message(msg, ephemeral=True)
        if self._on_saved is not None:
            with contextlib.suppress(Exception):
                await self._on_saved()

    @override
    async def on_error(
        self, interaction: discord.Interaction, error: Exception, /
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            message="⚠️ Could not save that playlist — try again.",
        )


class CreatePlaylistModal(discord.ui.Modal, title="Create Playlist"):
    playlist_name: discord.ui.TextInput[CreatePlaylistModal] = discord.ui.TextInput(
        label="Playlist name",
        placeholder="Study Piano",
        max_length=64,
    )
    initial_item: discord.ui.TextInput[CreatePlaylistModal] = discord.ui.TextInput(
        label="Optional first song or YouTube playlist URL",
        placeholder="Leave empty or paste a song / YouTube playlist link",
        required=False,
        max_length=250,
    )

    def __init__(self, music: PlaylistHost, guild: discord.Guild) -> None:
        super().__init__(timeout=180.0)
        self.music = music
        self.guild = guild

    @override
    async def on_submit(self, interaction: discord.Interaction) -> None:
        store = self.music.store
        if store is None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Playlist storage is unavailable right now.", ephemeral=True
                )
            return
        name = self.playlist_name.value.strip()
        seed = self.initial_item.value.strip()
        try:
            await interaction.response.defer(ephemeral=True)
        except (discord.NotFound, discord.HTTPException):
            return
        try:
            pl = store.create_playlist(
                self.guild.id, name, interaction.user.id, interaction.user.display_name
            )
        except ValueError as exc:
            with contextlib.suppress(discord.HTTPException):
                await interaction.followup.send(f"📚 {exc}", ephemeral=True)
            return
        detail = f"📚 Created playlist **{pl.name}**!"
        if seed:
            add_msg = await self.music.add_query_to_playlist(
                self.guild,
                pl.name,
                seed,
                actor_id=interaction.user.id,
                actor_name=interaction.user.display_name,
            )
            detail = f"{detail}\n{add_msg}"
        view = PlaylistDetailView(self.music, self.guild, pl.id, notice=detail)
        with contextlib.suppress(discord.HTTPException):
            await interaction.followup.send(
                view.render_text(), view=view, ephemeral=True
            )

    @override
    async def on_error(
        self, interaction: discord.Interaction, error: Exception, /
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            message="⚠️ Could not create that playlist — try again.",
        )


class AddTrackToPlaylistModal(discord.ui.Modal, title="Add Song or YouTube Playlist"):
    query: discord.ui.TextInput[AddTrackToPlaylistModal] = discord.ui.TextInput(
        label="Song name, YouTube URL, or YouTube playlist",
        placeholder="chopin ballade 4 or https://youtube.com/playlist?list=…",
        max_length=250,
    )

    def __init__(
        self,
        music: PlaylistHost,
        guild: discord.Guild,
        playlist_name: str,
        playlist_id: int,
    ) -> None:
        super().__init__(timeout=180.0)
        self.music = music
        self.guild = guild
        self.playlist_name = playlist_name
        self.playlist_id = playlist_id

    @override
    async def on_submit(self, interaction: discord.Interaction) -> None:
        raw = self.query.value.strip()
        if not raw:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Enter a song name or URL to add.", ephemeral=True
                )
            return
        try:
            await interaction.response.defer(ephemeral=True)
        except (discord.NotFound, discord.HTTPException):
            return
        notice = await self.music.add_query_to_playlist(
            self.guild,
            self.playlist_name,
            raw,
            actor_id=interaction.user.id,
            actor_name=interaction.user.display_name,
        )
        view = PlaylistDetailView(
            self.music, self.guild, self.playlist_id, notice=notice
        )
        with contextlib.suppress(discord.HTTPException):
            await interaction.followup.send(
                view.render_text(), view=view, ephemeral=True
            )

    @override
    async def on_error(
        self, interaction: discord.Interaction, error: Exception, /
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            message="⚠️ Could not add that song to the playlist — try again.",
        )


class PlaylistDetailView(discord.ui.View):
    """Interactive view for inspecting, playing, and editing a single saved playlist."""

    def __init__(
        self,
        music: PlaylistHost,
        guild: discord.Guild,
        playlist_id: int,
        *,
        page: int = 0,
        notice: str = "",
    ) -> None:
        super().__init__(timeout=PLAYLIST_VIEW_TIMEOUT)
        self.music = music
        self.guild = guild
        self.playlist_id = playlist_id
        self.page = max(0, page)
        self.notice = notice
        self._cid = secrets.token_hex(5)
        self.message: discord.Message | None = None
        self.sync_items()

    def _load(self) -> tuple[MusicPlaylist | None, list[PlaylistTrackRecord]]:
        store = self.music.store
        if store is None:
            return None, []
        pl = store.get_playlist_by_id(self.guild.id, self.playlist_id)
        return (None, []) if pl is None else (pl, store.playlist_tracks(pl.id))

    def render_text(self) -> str:
        pl, tracks = self._load()
        if pl is None:
            return "📚 That playlist no longer exists."
        total_pages = max(
            1, (len(tracks) + PLAYLIST_PAGE_SIZE - 1) // PLAYLIST_PAGE_SIZE
        )
        self.page = max(0, min(self.page, total_pages - 1))
        dur_txt = _fmt_dur(pl.total_duration) if pl.total_duration > 0 else "0:00"
        lines = [
            f"## 📚 Playlist: {pl.name}",
            (
                f"-# {len(tracks)}/{MAX_PLAYLIST_TRACKS} track(s) · {dur_txt} · "
                f"played {pl.play_count}x · by **{pl.owner_name or 'Friend'}**"
            ),
        ]
        if not tracks:
            lines.extend(
                [
                    "",
                    "*This playlist is empty — click **Add Current** or "
                    "**🎵 Add Song/URL** below.*",
                ]
            )
        else:
            lines.append("")
            start = self.page * PLAYLIST_PAGE_SIZE
            for offset, item in enumerate(
                tracks[start : start + PLAYLIST_PAGE_SIZE], start=start + 1
            ):
                lines.append(
                    f"`{offset}.` [{item.title}](<{item.webpage_url}>) "
                    f"(`{_fmt_dur(item.duration)}`)"
                )
            if total_pages > 1:
                lines.append(f"-# Page {self.page + 1}/{total_pages}")
        if self.notice:
            lines.extend(["", f"-# {self.notice}"])
        return "\n".join(lines)

    async def _open_hub(
        self, interaction: discord.Interaction, *, notice: str = ""
    ) -> None:
        hub = PlaylistHubView(self.music, self.guild, notice=notice)
        hub.message = self.message or interaction.message
        self.stop()
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.edit_message(content=hub.render_text(), view=hub)

    def _add_btn(
        self,
        label: str,
        style: discord.ButtonStyle,
        suffix: str,
        row: int,
        handler: Callable[[discord.Interaction], Awaitable[None]],
        *,
        disabled: bool = False,
    ) -> None:
        btn: discord.ui.Button[PlaylistDetailView] = discord.ui.Button(
            label=label,
            style=style,
            disabled=disabled,
            custom_id=f"pld:{self._cid}:{suffix}",
            row=row,
        )

        async def on_click(interaction: discord.Interaction) -> None:
            await handler(interaction)

        btn.callback = on_click
        self.add_item(btn)

    async def _play_playlist(
        self, interaction: discord.Interaction, name: str, *, shuffle: bool
    ) -> None:
        try:
            await interaction.response.defer(ephemeral=True)
        except (discord.NotFound, discord.HTTPException):
            return
        err = await self.music.play_saved_playlist_from_interaction(
            interaction, self.guild, name, shuffle=shuffle
        )
        verb = "🔀 Shuffled & loaded" if shuffle else "▶️ Loaded"
        with contextlib.suppress(discord.HTTPException):
            await interaction.followup.send(
                err or f"{verb} playlist **{name}** into VC!", ephemeral=True
            )

    def _add_primary_row(
        self, pl: MusicPlaylist, tracks: list[PlaylistTrackRecord]
    ) -> None:
        cur_state = self.music.guilds.get(self.guild.id)
        has_current = cur_state is not None and cur_state.current is not None

        async def on_play(interaction: discord.Interaction) -> None:
            await self._play_playlist(interaction, pl.name, shuffle=False)

        async def on_shuf(interaction: discord.Interaction) -> None:
            await self._play_playlist(interaction, pl.name, shuffle=True)

        async def on_add_cur(interaction: discord.Interaction) -> None:
            self.notice = self.music.add_current_track_to_playlist(
                self.guild,
                pl.name,
                actor_id=interaction.user.id,
                actor_name=interaction.user.display_name,
            )
            await self.refresh_interaction(interaction)

        async def on_add_song(interaction: discord.Interaction) -> None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_modal(
                    AddTrackToPlaylistModal(self.music, self.guild, pl.name, pl.id)
                )

        self._add_btn(
            "▶️ Play",
            discord.ButtonStyle.success,
            "play",
            0,
            on_play,
            disabled=not tracks,
        )
        self._add_btn(
            "🔀 Shuffle Play",
            discord.ButtonStyle.primary,
            "shuf",
            0,
            on_shuf,
            disabled=len(tracks) < 2,
        )
        self._add_btn(
            "➕ Add Current",  # noqa: RUF001
            discord.ButtonStyle.secondary,
            "addcur",
            0,
            on_add_cur,
            disabled=not has_current,
        )
        self._add_btn(
            "🎵 Add Song/URL", discord.ButtonStyle.secondary, "addsong", 0, on_add_song
        )

    def _add_nav_row(self, pl: MusicPlaylist, total_pages: int) -> None:
        async def on_back(interaction: discord.Interaction) -> None:
            await self._open_hub(interaction)

        self._add_btn(
            "◀️ All Playlists", discord.ButtonStyle.secondary, "back", 1, on_back
        )
        if total_pages > 1:

            async def on_prev(interaction: discord.Interaction) -> None:
                self.page = max(0, self.page - 1)
                self.notice = ""
                await self.refresh_interaction(interaction)

            async def on_next(interaction: discord.Interaction) -> None:
                self.page = min(total_pages - 1, self.page + 1)
                self.notice = ""
                await self.refresh_interaction(interaction)

            self._add_btn(
                "◀️ Prev",
                discord.ButtonStyle.secondary,
                "prev",
                1,
                on_prev,
                disabled=self.page <= 0,
            )
            self._add_btn(
                "Next ▶️",
                discord.ButtonStyle.secondary,
                "next",
                1,
                on_next,
                disabled=self.page >= total_pages - 1,
            )

        async def on_del(interaction: discord.Interaction) -> None:
            if not _can_manage_playlist(interaction.user, pl):
                with contextlib.suppress(discord.NotFound, discord.HTTPException):
                    owner_lbl = pl.owner_name or "the creator"
                    await interaction.response.send_message(
                        f"Only **{owner_lbl}** or a server manager can "
                        f"delete **{pl.name}**.",
                        ephemeral=True,
                    )
                return
            if self.music.store is not None:
                self.music.store.delete_playlist(self.guild.id, pl.slug)
            await self._open_hub(
                interaction, notice=f"🗑️ Deleted playlist **{pl.name}**."
            )

        self._add_btn("🗑️ Delete", discord.ButtonStyle.danger, "del", 1, on_del)

    def _add_remove_select(
        self, pl: MusicPlaylist, tracks: list[PlaylistTrackRecord]
    ) -> None:
        start = self.page * PLAYLIST_PAGE_SIZE
        page_tracks = tracks[start : start + PLAYLIST_PAGE_SIZE]
        if not page_tracks:
            return
        options = [
            discord.SelectOption(
                label=f"{start + i + 1}. {item.title[:80]}",
                description=(
                    f"{_fmt_dur(item.duration)} · "
                    f"added by {item.added_by_name or 'Friend'}"
                )[:100],
                value=str(start + i),
            )
            for i, item in enumerate(page_tracks[:25])
        ]
        rm_select: discord.ui.Select[PlaylistDetailView] = discord.ui.Select(
            placeholder="🗑️ Remove a track from this playlist…",
            options=options,
            custom_id=f"pld:{self._cid}:rm",
            row=2,
        )

        async def on_rm(interaction: discord.Interaction) -> None:
            store = self.music.store
            if store is None:
                await ui.deny_interaction(
                    interaction, "Playlist storage is unavailable right now."
                )
                return
            removed = store.remove_playlist_track(pl.id, int(rm_select.values[0]))
            if removed is not None:
                self.notice = f"🗑️ Removed **{removed.title}**."
            await self.refresh_interaction(interaction)

        rm_select.callback = on_rm
        self.add_item(rm_select)

    def sync_items(self) -> None:
        self.clear_items()
        pl, tracks = self._load()
        if pl is None:

            async def on_back_missing(interaction: discord.Interaction) -> None:
                await self._open_hub(interaction)

            self._add_btn(
                "◀️ All Playlists",
                discord.ButtonStyle.secondary,
                "back",
                0,
                on_back_missing,
            )
            return
        total_pages = max(
            1, (len(tracks) + PLAYLIST_PAGE_SIZE - 1) // PLAYLIST_PAGE_SIZE
        )
        self.page = max(0, min(self.page, total_pages - 1))
        self._add_primary_row(pl, tracks)
        self._add_nav_row(pl, total_pages)
        self._add_remove_select(pl, tracks)

    async def refresh_interaction(self, interaction: discord.Interaction) -> None:
        self.sync_items()
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.edit_message(
                content=self.render_text(), view=self
            )

    @override
    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if not can_post(interaction.channel):
            return await ui.deny_interaction(
                interaction, "Capyslop isn't enabled in this channel."
            )
        return True

    @override
    async def on_error(
        self,
        interaction: discord.Interaction,
        error: Exception,
        item: discord.ui.Item[PlaylistDetailView],
        /,
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            item,
            message="⚠️ That playlist action hit a snag — try again.",
        )

    @override
    async def on_timeout(self) -> None:
        await ui.expire_view(self)


class PlaylistHubView(discord.ui.View):
    """Guild-wide interactive playlist browser & quick launcher."""

    def __init__(
        self, music: PlaylistHost, guild: discord.Guild, *, notice: str = ""
    ) -> None:
        super().__init__(timeout=PLAYLIST_VIEW_TIMEOUT)
        self.music = music
        self.guild = guild
        self.notice = notice
        self._cid = secrets.token_hex(5)
        self.message: discord.Message | None = None
        self.sync_items()

    def _playlists(self) -> list[MusicPlaylist]:
        return (
            []
            if self.music.store is None
            else self.music.store.list_playlists(self.guild.id)
        )

    def render_text(self) -> str:
        playlists = self._playlists()
        lines = ["## 📚 Server Playlists"]
        if not playlists:
            lines.append(
                "No saved playlists yet! Click **💾 Save Current Queue** or "
                "**New Playlist** below, or run `?playlist save <name>`."
            )
        else:
            for idx, pl in enumerate(playlists[:20], start=1):
                dur = _fmt_dur(pl.total_duration) if pl.total_duration > 0 else "0:00"
                lines.append(
                    f"`{idx}.` **{pl.name}** — {pl.track_count} track(s) "
                    f"(`{dur}`) · {pl.play_count}x played · by "
                    f"{pl.owner_name or 'Friend'}"
                )
            if len(playlists) > 20:
                lines.append(f"-# …and {len(playlists) - 20} more playlists")
        lines.append(
            "-# Commands: `?pl play <name>`, `?pl save <name>`, "
            "`?pl add <name> [song]`, `?pl import <name> <yt-playlist>`"
        )
        if self.notice:
            lines.extend(["", f"-# {self.notice}"])
        return "\n".join(lines)

    def _add_playlist_selects(self, playlists: list[MusicPlaylist]) -> None:
        if not playlists:
            return
        open_sel: discord.ui.Select[PlaylistHubView] = discord.ui.Select(
            placeholder="📂 Inspect or edit a playlist…",
            options=[
                discord.SelectOption(
                    label=pl.name[:100],
                    description=(
                        f"{pl.track_count} tracks · {_fmt_dur(pl.total_duration)} · "
                        f"by {pl.owner_name or 'Friend'}"
                    )[:100],
                    value=str(pl.id),
                )
                for pl in playlists[:25]
            ],
            custom_id=f"plh:{self._cid}:open",
            row=0,
        )

        async def on_open(interaction: discord.Interaction) -> None:
            detail = PlaylistDetailView(self.music, self.guild, int(open_sel.values[0]))
            detail.message = self.message or interaction.message
            self.stop()
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.edit_message(
                    content=detail.render_text(), view=detail
                )

        open_sel.callback = on_open
        self.add_item(open_sel)
        playable = [pl for pl in playlists if pl.track_count > 0][:25]
        if not playable:
            return
        play_sel: discord.ui.Select[PlaylistHubView] = discord.ui.Select(
            placeholder="▶️ Quick-play a playlist in VC…",
            options=[
                discord.SelectOption(
                    label=f"▶️ {pl.name}"[:100],
                    description=(
                        f"{pl.track_count} tracks · {_fmt_dur(pl.total_duration)}"
                    )[:100],
                    value=pl.name[:100],
                )
                for pl in playable
            ],
            custom_id=f"plh:{self._cid}:play",
            row=1,
        )

        async def on_quick_play(interaction: discord.Interaction) -> None:
            chosen = play_sel.values[0]
            try:
                await interaction.response.defer(ephemeral=True)
            except (discord.NotFound, discord.HTTPException):
                return
            err = await self.music.play_saved_playlist_from_interaction(
                interaction, self.guild, chosen, shuffle=False
            )
            with contextlib.suppress(discord.HTTPException):
                await interaction.followup.send(
                    err or f"▶️ Loaded playlist **{chosen}** into VC!", ephemeral=True
                )

        play_sel.callback = on_quick_play
        self.add_item(play_sel)

    def _add_hub_buttons(self) -> None:
        cur_state = self.music.guilds.get(self.guild.id)
        has_tracks = cur_state is not None and (
            cur_state.current is not None or bool(cur_state.queue)
        )

        async def on_save(interaction: discord.Interaction) -> None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_modal(
                    SaveQueueAsPlaylistModal(self.music, self.guild)
                )

        async def on_new(interaction: discord.Interaction) -> None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_modal(
                    CreatePlaylistModal(self.music, self.guild)
                )

        async def on_ref(interaction: discord.Interaction) -> None:
            self.notice = ""
            self.sync_items()
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.edit_message(
                    content=self.render_text(), view=self
                )

        specs = [
            (
                "💾 Save Current Queue",
                discord.ButtonStyle.primary,
                not has_tracks,
                "save",
                on_save,
            ),
            ("📚 New Playlist", discord.ButtonStyle.secondary, False, "new", on_new),
            ("🔄 Refresh", discord.ButtonStyle.secondary, False, "ref", on_ref),
        ]
        for label, style, disabled, suffix, handler in specs:
            btn: discord.ui.Button[PlaylistHubView] = discord.ui.Button(
                label=label,
                style=style,
                disabled=disabled,
                custom_id=f"plh:{self._cid}:{suffix}",
                row=2,
            )
            btn.callback = handler
            self.add_item(btn)

    def sync_items(self) -> None:
        self.clear_items()
        self._add_playlist_selects(self._playlists())
        self._add_hub_buttons()

    @override
    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if not can_post(interaction.channel):
            return await ui.deny_interaction(
                interaction, "Capyslop isn't enabled in this channel."
            )
        return True

    @override
    async def on_error(
        self,
        interaction: discord.Interaction,
        error: Exception,
        item: discord.ui.Item[PlaylistHubView],
        /,
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            item,
            message="⚠️ That playlist action hit a snag — try again.",
        )

    @override
    async def on_timeout(self) -> None:
        await ui.expire_view(self)
