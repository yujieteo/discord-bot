from __future__ import annotations

import contextlib
import secrets
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Protocol, override

import discord

from friendbot import ui
from friendbot.limits import can_post
from friendbot.storage_voice import MAX_PLAYLIST_TRACKS, MusicPlaylist, VoiceStorage


class PlaylistHost(Protocol):
    @property
    def store(self) -> VoiceStorage | None: ...

    @property
    def guilds(self) -> Mapping[int, Any]: ...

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
    if hours:
        return f"{hours}:{mins:02d}:{secs:02d}"
    return f"{mins}:{secs:02d}"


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
        name = self.playlist_name.value.strip()
        msg = self.music.save_current_queue_as_playlist(
            self.guild,
            name,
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
                self.guild.id,
                name,
                interaction.user.id,
                interaction.user.display_name,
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

    def _load(self) -> tuple[MusicPlaylist | None, list[Any]]:
        store = self.music.store
        if store is None:
            return None, []
        pl = store.get_playlist_by_id(self.guild.id, self.playlist_id)
        if pl is None:
            return None, []
        return pl, store.playlist_tracks(pl.id)

    def render_text(self) -> str:
        pl, tracks = self._load()
        if pl is None:
            return "📚 That playlist no longer exists."
        total_pages = max(
            1, (len(tracks) + PLAYLIST_PAGE_SIZE - 1) // PLAYLIST_PAGE_SIZE
        )
        self.page = max(0, min(self.page, total_pages - 1))
        dur_txt = _fmt_dur(pl.total_duration) if pl.total_duration > 0 else "0:00"
        owner = pl.owner_name or "Friend"
        lines = [
            f"## 📚 Playlist: {pl.name}",
            (
                f"-# {len(tracks)}/{MAX_PLAYLIST_TRACKS} track(s) · {dur_txt} · "
                f"played {pl.play_count}x · by **{owner}**"
            ),
        ]
        if not tracks:
            lines.append("")
            lines.append(
                "*This playlist is empty — click **Add Now Playing** or "
                "**🎵 Add Song/URL** below.*"
            )
        else:
            lines.append("")
            start = self.page * PLAYLIST_PAGE_SIZE
            slice_tracks = tracks[start : start + PLAYLIST_PAGE_SIZE]
            for offset, item in enumerate(slice_tracks, start=start + 1):
                lines.append(
                    f"`{offset}.` [{item.title}](<{item.webpage_url}>) "
                    f"(`{_fmt_dur(item.duration)}`)"
                )
            if total_pages > 1:
                lines.append(f"-# Page {self.page + 1}/{total_pages}")
        if self.notice:
            lines.append("")
            lines.append(f"-# {self.notice}")
        return "\n".join(lines)

    def sync_items(self) -> None:
        self.clear_items()
        pl, tracks = self._load()
        if pl is None:
            back_btn: discord.ui.Button[PlaylistDetailView] = discord.ui.Button(
                label="◀️ All Playlists",
                style=discord.ButtonStyle.secondary,
                custom_id=f"pld:{self._cid}:back",
                row=0,
            )

            async def on_back_missing(interaction: discord.Interaction) -> None:
                hub = PlaylistHubView(self.music, self.guild)
                hub.message = self.message or interaction.message
                self.stop()
                with contextlib.suppress(discord.NotFound, discord.HTTPException):
                    await interaction.response.edit_message(
                        content=hub.render_text(), view=hub
                    )

            back_btn.callback = on_back_missing
            self.add_item(back_btn)
            return

        total_pages = max(
            1, (len(tracks) + PLAYLIST_PAGE_SIZE - 1) // PLAYLIST_PAGE_SIZE
        )
        self.page = max(0, min(self.page, total_pages - 1))

        play_btn: discord.ui.Button[PlaylistDetailView] = discord.ui.Button(
            label="▶️ Play",
            style=discord.ButtonStyle.success,
            disabled=not tracks,
            custom_id=f"pld:{self._cid}:play",
            row=0,
        )

        async def on_play(interaction: discord.Interaction) -> None:
            try:
                await interaction.response.defer(ephemeral=True)
            except (discord.NotFound, discord.HTTPException):
                return
            err = await self.music.play_saved_playlist_from_interaction(
                interaction, self.guild, pl.name, shuffle=False
            )
            msg = err or f"▶️ Loaded playlist **{pl.name}** into VC!"
            with contextlib.suppress(discord.HTTPException):
                await interaction.followup.send(msg, ephemeral=True)

        play_btn.callback = on_play
        self.add_item(play_btn)

        shuf_btn: discord.ui.Button[PlaylistDetailView] = discord.ui.Button(
            label="🔀 Shuffle Play",
            style=discord.ButtonStyle.primary,
            disabled=len(tracks) < 2,
            custom_id=f"pld:{self._cid}:shuf",
            row=0,
        )

        async def on_shuf(interaction: discord.Interaction) -> None:
            try:
                await interaction.response.defer(ephemeral=True)
            except (discord.NotFound, discord.HTTPException):
                return
            err = await self.music.play_saved_playlist_from_interaction(
                interaction, self.guild, pl.name, shuffle=True
            )
            msg = err or f"🔀 Shuffled & loaded playlist **{pl.name}** into VC!"
            with contextlib.suppress(discord.HTTPException):
                await interaction.followup.send(msg, ephemeral=True)

        shuf_btn.callback = on_shuf
        self.add_item(shuf_btn)

        cur_state = self.music.guilds.get(self.guild.id)
        has_current = cur_state is not None and cur_state.current is not None
        add_cur_btn: discord.ui.Button[PlaylistDetailView] = discord.ui.Button(
            label="Add Now Playing",
            emoji="🎵",
            style=discord.ButtonStyle.secondary,
            disabled=not has_current,
            custom_id=f"pld:{self._cid}:addcur",
            row=0,
        )

        async def on_add_cur(interaction: discord.Interaction) -> None:
            self.notice = self.music.add_current_track_to_playlist(
                self.guild,
                pl.name,
                actor_id=interaction.user.id,
                actor_name=interaction.user.display_name,
            )
            await self.refresh_interaction(interaction)

        add_cur_btn.callback = on_add_cur
        self.add_item(add_cur_btn)

        add_song_btn: discord.ui.Button[PlaylistDetailView] = discord.ui.Button(
            label="🎵 Add Song/URL",
            style=discord.ButtonStyle.secondary,
            custom_id=f"pld:{self._cid}:addsong",
            row=0,
        )

        async def on_add_song(interaction: discord.Interaction) -> None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_modal(
                    AddTrackToPlaylistModal(self.music, self.guild, pl.name, pl.id)
                )

        add_song_btn.callback = on_add_song
        self.add_item(add_song_btn)

        back_btn2: discord.ui.Button[PlaylistDetailView] = discord.ui.Button(
            label="◀️ All Playlists",
            style=discord.ButtonStyle.secondary,
            custom_id=f"pld:{self._cid}:back",
            row=1,
        )

        async def on_back(interaction: discord.Interaction) -> None:
            hub = PlaylistHubView(self.music, self.guild)
            hub.message = self.message or interaction.message
            self.stop()
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.edit_message(
                    content=hub.render_text(), view=hub
                )

        back_btn2.callback = on_back
        self.add_item(back_btn2)

        if total_pages > 1:
            prev_btn: discord.ui.Button[PlaylistDetailView] = discord.ui.Button(
                label="◀️ Prev",
                style=discord.ButtonStyle.secondary,
                disabled=self.page <= 0,
                custom_id=f"pld:{self._cid}:prev",
                row=1,
            )

            async def on_prev(interaction: discord.Interaction) -> None:
                self.page = max(0, self.page - 1)
                self.notice = ""
                await self.refresh_interaction(interaction)

            prev_btn.callback = on_prev
            self.add_item(prev_btn)

            next_btn: discord.ui.Button[PlaylistDetailView] = discord.ui.Button(
                label="Next ▶️",
                style=discord.ButtonStyle.secondary,
                disabled=self.page >= total_pages - 1,
                custom_id=f"pld:{self._cid}:next",
                row=1,
            )

            async def on_next(interaction: discord.Interaction) -> None:
                self.page = min(total_pages - 1, self.page + 1)
                self.notice = ""
                await self.refresh_interaction(interaction)

            next_btn.callback = on_next
            self.add_item(next_btn)

        del_btn: discord.ui.Button[PlaylistDetailView] = discord.ui.Button(
            label="🗑️ Delete",
            style=discord.ButtonStyle.danger,
            custom_id=f"pld:{self._cid}:del",
            row=1,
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
            store = self.music.store
            if store is not None:
                store.delete_playlist(self.guild.id, pl.slug)
            hub = PlaylistHubView(
                self.music, self.guild, notice=f"🗑️ Deleted playlist **{pl.name}**."
            )
            hub.message = self.message or interaction.message
            self.stop()
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.edit_message(
                    content=hub.render_text(), view=hub
                )

        del_btn.callback = on_del
        self.add_item(del_btn)

        start = self.page * PLAYLIST_PAGE_SIZE
        page_tracks = tracks[start : start + PLAYLIST_PAGE_SIZE]
        if page_tracks:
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
                idx = int(rm_select.values[0])
                removed = store.remove_playlist_track(pl.id, idx)
                if removed is not None:
                    self.notice = f"🗑️ Removed **{removed.title}**."
                await self.refresh_interaction(interaction)

            rm_select.callback = on_rm
            self.add_item(rm_select)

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
        self,
        music: PlaylistHost,
        guild: discord.Guild,
        *,
        notice: str = "",
    ) -> None:
        super().__init__(timeout=PLAYLIST_VIEW_TIMEOUT)
        self.music = music
        self.guild = guild
        self.notice = notice
        self._cid = secrets.token_hex(5)
        self.message: discord.Message | None = None
        self.sync_items()

    def _playlists(self) -> list[MusicPlaylist]:
        store = self.music.store
        if store is None:
            return []
        return store.list_playlists(self.guild.id)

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
                owner_lbl = pl.owner_name or "Friend"
                lines.append(
                    f"`{idx}.` **{pl.name}** — {pl.track_count} track(s) "
                    f"(`{dur}`) · {pl.play_count}x played · by {owner_lbl}"
                )
            if len(playlists) > 20:
                lines.append(f"-# …and {len(playlists) - 20} more playlists")
        lines.append(
            "-# Commands: `?pl play <name>`, `?pl save <name>`, "
            "`?pl add <name> [song]`, `?pl import <name> <yt-playlist>`"
        )
        if self.notice:
            lines.append("")
            lines.append(f"-# {self.notice}")
        return "\n".join(lines)

    def sync_items(self) -> None:
        self.clear_items()
        playlists = self._playlists()
        if playlists:
            open_opts = [
                discord.SelectOption(
                    label=pl.name[:100],
                    description=(
                        f"{pl.track_count} tracks · {_fmt_dur(pl.total_duration)} · "
                        f"by {pl.owner_name or 'Friend'}"
                    )[:100],
                    value=str(pl.id),
                )
                for pl in playlists[:25]
            ]
            open_sel: discord.ui.Select[PlaylistHubView] = discord.ui.Select(
                placeholder="📂 Inspect or edit a playlist…",
                options=open_opts,
                custom_id=f"plh:{self._cid}:open",
                row=0,
            )

            async def on_open(interaction: discord.Interaction) -> None:
                pl_id = int(open_sel.values[0])
                detail = PlaylistDetailView(self.music, self.guild, pl_id)
                detail.message = self.message or interaction.message
                self.stop()
                with contextlib.suppress(discord.NotFound, discord.HTTPException):
                    await interaction.response.edit_message(
                        content=detail.render_text(), view=detail
                    )

            open_sel.callback = on_open
            self.add_item(open_sel)

            playable = [pl for pl in playlists if pl.track_count > 0][:25]
            if playable:
                play_opts = [
                    discord.SelectOption(
                        label=f"▶️ {pl.name}"[:100],
                        description=(
                            f"{pl.track_count} tracks · {_fmt_dur(pl.total_duration)}"
                        )[:100],
                        value=pl.name[:100],
                    )
                    for pl in playable
                ]
                play_sel: discord.ui.Select[PlaylistHubView] = discord.ui.Select(
                    placeholder="▶️ Quick-play a playlist in VC…",
                    options=play_opts,
                    custom_id=f"plh:{self._cid}:play",
                    row=1,
                )

                async def on_quick_play(interaction: discord.Interaction) -> None:
                    chosen_name = play_sel.values[0]
                    try:
                        await interaction.response.defer(ephemeral=True)
                    except (discord.NotFound, discord.HTTPException):
                        return
                    err = await self.music.play_saved_playlist_from_interaction(
                        interaction, self.guild, chosen_name, shuffle=False
                    )
                    msg = err or f"▶️ Loaded playlist **{chosen_name}** into VC!"
                    with contextlib.suppress(discord.HTTPException):
                        await interaction.followup.send(msg, ephemeral=True)

                play_sel.callback = on_quick_play
                self.add_item(play_sel)

        cur_state = self.music.guilds.get(self.guild.id)
        has_tracks = cur_state is not None and (
            cur_state.current is not None or bool(cur_state.queue)
        )
        save_btn: discord.ui.Button[PlaylistHubView] = discord.ui.Button(
            label="💾 Save Current Queue",
            style=discord.ButtonStyle.primary,
            disabled=not has_tracks,
            custom_id=f"plh:{self._cid}:save",
            row=2,
        )

        async def on_save(interaction: discord.Interaction) -> None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_modal(
                    SaveQueueAsPlaylistModal(self.music, self.guild)
                )

        save_btn.callback = on_save
        self.add_item(save_btn)

        new_btn: discord.ui.Button[PlaylistHubView] = discord.ui.Button(
            label="New Playlist",
            emoji="📚",
            style=discord.ButtonStyle.secondary,
            custom_id=f"plh:{self._cid}:new",
            row=2,
        )

        async def on_new(interaction: discord.Interaction) -> None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_modal(
                    CreatePlaylistModal(self.music, self.guild)
                )

        new_btn.callback = on_new
        self.add_item(new_btn)

        ref_btn: discord.ui.Button[PlaylistHubView] = discord.ui.Button(
            label="🔄 Refresh",
            style=discord.ButtonStyle.secondary,
            custom_id=f"plh:{self._cid}:ref",
            row=2,
        )

        async def on_ref(interaction: discord.Interaction) -> None:
            self.notice = ""
            self.sync_items()
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.edit_message(
                    content=self.render_text(), view=self
                )

        ref_btn.callback = on_ref
        self.add_item(ref_btn)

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
