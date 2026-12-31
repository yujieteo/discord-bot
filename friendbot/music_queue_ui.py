from __future__ import annotations

import contextlib
import secrets
from typing import override

import discord

from friendbot import ui
from friendbot.music_modals_ui import (
    AddSongModal,
    ChapterJumpView,
    SeekModal,
    SkipHistoryView,
    TrackDisambiguateView,
)
from friendbot.music_models import (
    VOICE_STUDIO_TIMEOUT,
    GuildMusic,
    Track,
    format_duration,
)
from friendbot.music_playlists import PlaylistHubView, SaveQueueAsPlaylistModal
from friendbot.music_search import (
    Chapter,
    ScoredCandidate,
    parse_music_query,
    rank_scored_candidates,
)
from friendbot.music_ui import MusicCogProtocol


class QueueManagerView(discord.ui.View):
    """Ephemeral queue manager: bump to Play Next, remove, clear, or save playlist."""

    PAGE_SIZE = 20

    def __init__(
        self,
        music: MusicCogProtocol,
        guild: discord.Guild,
        *,
        page: int = 0,
        notice: str = "",
    ) -> None:
        super().__init__(timeout=VOICE_STUDIO_TIMEOUT)
        self.music = music
        self.guild = guild
        self.page = max(0, page)
        self.notice = notice
        self._cid = secrets.token_hex(5)
        self.sync_items()

    def render_text(self) -> str:
        state = self.music._state(self.guild.id)
        tracks = list(state.queue)
        total_pages = max(1, (len(tracks) + self.PAGE_SIZE - 1) // self.PAGE_SIZE)
        self.page = max(0, min(self.page, total_pages - 1))
        total_dur = sum(t.duration for t in tracks if t.duration > 0)
        lines = [
            f"## 📌 Queue Manager ({len(tracks)} queued · {format_duration(total_dur)})"
        ]
        if state.current is not None:
            cur_t = state.current.title[:80]
            lines.append(f"-# Now playing: **{cur_t}** ({state.current.requester})")
        if not tracks:
            lines.extend(["", "*Upcoming queue is empty.*"])
        else:
            lines.append("")
            start = self.page * self.PAGE_SIZE
            for idx, t in enumerate(
                tracks[start : start + self.PAGE_SIZE], start=start + 1
            ):
                dur_s = format_duration(t.duration)
                lines.append(f"`{idx}.` {t.title[:80]} (`{dur_s}`) — {t.requester}")
            if total_pages > 1:
                lines.append(f"-# Page {self.page + 1}/{total_pages}")
        if self.notice:
            lines.extend(["", f"-# {self.notice}"])
        return "\n".join(lines)

    def _add_bump_select(
        self, state: GuildMusic, page_tracks: list[Track], start: int, total: int
    ) -> None:
        if total < 2 or not page_tracks:
            return
        bump_opts = [
            discord.SelectOption(
                label=f"⬆️ #{start + i + 1}: {t.title[:78]}",
                description=(
                    f"Move to Play Next · {format_duration(t.duration)} · {t.requester}"
                )[:100],
                value=str(start + i),
            )
            for i, t in enumerate(page_tracks[:25])
            if start + i > 0
        ]
        if not bump_opts:
            return
        bump_sel: discord.ui.Select[QueueManagerView] = discord.ui.Select(
            placeholder="⬆️ Bump a track to Play Next (#1)…",
            options=bump_opts,
            custom_id=f"qm:{self._cid}:bump",
            row=0,
        )

        async def on_bump(interaction: discord.Interaction) -> None:
            moved = self.music.bump_queued_track(self.guild, int(bump_sel.values[0]))
            if moved is not None:
                self.notice = f"⬆️ Moved **{moved.title[:70]}** to Play Next (#1)."
                actor = interaction.user.display_name
                state.last_notice = f"⬆️ **{actor}** moved **{moved.title[:70]}** to #1."
            await self.refresh_interaction(interaction)
            await self.music.refresh_controller(self.guild)

        bump_sel.callback = on_bump
        self.add_item(bump_sel)

    def _add_remove_select(
        self, state: GuildMusic, page_tracks: list[Track], start: int
    ) -> None:
        if not page_tracks:
            return
        rm_opts = [
            discord.SelectOption(
                label=f"🗑️ #{start + i + 1}: {t.title[:78]}",
                description=f"{format_duration(t.duration)} · {t.requester}"[:100],
                value=str(start + i),
            )
            for i, t in enumerate(page_tracks[:25])
        ]
        rm_sel: discord.ui.Select[QueueManagerView] = discord.ui.Select(
            placeholder="🗑️ Remove a queued track…",
            options=rm_opts,
            custom_id=f"qm:{self._cid}:rm",
            row=1,
        )

        async def on_rm(interaction: discord.Interaction) -> None:
            removed = self.music.remove_queued_track(self.guild, int(rm_sel.values[0]))
            if removed is not None:
                self.notice = f"🗑️ Removed **{removed.title[:70]}**."
                actor = interaction.user.display_name
                state.last_notice = (
                    f"🗑️ **{actor}** removed **{removed.title[:70]}** from queue."
                )
            await self.refresh_interaction(interaction)
            await self.music.refresh_controller(self.guild)

        rm_sel.callback = on_rm
        self.add_item(rm_sel)

    def _add_pager_buttons(self, total_pages: int) -> None:
        if total_pages <= 1:
            return
        prev_btn: discord.ui.Button[QueueManagerView] = discord.ui.Button(
            label="◀️ Prev",
            style=discord.ButtonStyle.secondary,
            disabled=self.page <= 0,
            custom_id=f"qm:{self._cid}:prev",
            row=2,
        )

        async def on_prev(interaction: discord.Interaction) -> None:
            self.page = max(0, self.page - 1)
            await self.refresh_interaction(interaction)

        prev_btn.callback = on_prev
        self.add_item(prev_btn)

        next_btn: discord.ui.Button[QueueManagerView] = discord.ui.Button(
            label="Next ▶️",
            style=discord.ButtonStyle.secondary,
            disabled=self.page >= total_pages - 1,
            custom_id=f"qm:{self._cid}:next",
            row=2,
        )

        async def on_next(interaction: discord.Interaction) -> None:
            self.page = min(total_pages - 1, self.page + 1)
            await self.refresh_interaction(interaction)

        next_btn.callback = on_next
        self.add_item(next_btn)

    def _add_action_buttons(self, state: GuildMusic, tracks: list[Track]) -> None:
        clear_btn: discord.ui.Button[QueueManagerView] = discord.ui.Button(
            label="🧹 Clear Upcoming",
            style=discord.ButtonStyle.danger,
            disabled=not tracks,
            custom_id=f"qm:{self._cid}:clear",
            row=2,
        )

        async def on_clear(interaction: discord.Interaction) -> None:
            cleared = self.music.clear_queue_only(self.guild)
            self.notice = f"🧹 Cleared **{cleared}** upcoming track(s)."
            actor = interaction.user.display_name
            state.last_notice = (
                f"🧹 **{actor}** cleared **{cleared}** upcoming track(s)."
            )
            await self.refresh_interaction(interaction)
            await self.music.refresh_controller(self.guild)

        clear_btn.callback = on_clear
        self.add_item(clear_btn)

        save_btn: discord.ui.Button[QueueManagerView] = discord.ui.Button(
            label="💾 Save as Playlist",
            style=discord.ButtonStyle.primary,
            disabled=(state.current is None and not tracks),
            custom_id=f"qm:{self._cid}:save",
            row=2,
        )

        async def on_save(interaction: discord.Interaction) -> None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_modal(
                    SaveQueueAsPlaylistModal(self.music, self.guild)
                )

        save_btn.callback = on_save
        self.add_item(save_btn)

    def sync_items(self) -> None:
        self.clear_items()
        state = self.music._state(self.guild.id)
        tracks = list(state.queue)
        total_pages = max(1, (len(tracks) + self.PAGE_SIZE - 1) // self.PAGE_SIZE)
        self.page = max(0, min(self.page, total_pages - 1))
        start = self.page * self.PAGE_SIZE
        page_tracks = tracks[start : start + self.PAGE_SIZE]
        self._add_bump_select(state, page_tracks, start, len(tracks))
        self._add_remove_select(state, page_tracks, start)
        self._add_pager_buttons(total_pages)
        self._add_action_buttons(state, tracks)

    async def refresh_interaction(self, interaction: discord.Interaction) -> None:
        self.sync_items()
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.edit_message(
                content=self.render_text(), view=self
            )

    @override
    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if not self.music.can_post_in(interaction.channel):
            return await ui.deny_interaction(
                interaction, "Capyslop isn't enabled in this channel."
            )
        return True

    @override
    async def on_error(
        self,
        interaction: discord.Interaction,
        error: Exception,
        item: discord.ui.Item[QueueManagerView],
        /,
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            item,
            message="⚠️ That queue action hit a snag — try again.",
        )

    @override
    async def on_timeout(self) -> None:
        await ui.expire_view(self)


class QueueRemoveSelect(discord.ui.Select[discord.ui.View]):
    def __init__(
        self,
        music: MusicCogProtocol,
        guild: discord.Guild,
        tracks: list[Track],
        *,
        custom_id: str | None = None,
        row: int = 3,
    ) -> None:
        options = [
            discord.SelectOption(
                label=f"{idx}. {track.title[:80]}",
                description=f"{format_duration(track.duration)} · {track.requester}"[
                    :100
                ],
                value=str(idx - 1),
            )
            for idx, track in enumerate(tracks[:25], start=1)
        ]
        super().__init__(
            placeholder="🗑️ Remove a queued track…",
            options=options,
            row=row,
            custom_id=custom_id or discord.utils.MISSING,
        )
        self.music = music
        self.guild = guild

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        removed = self.music.remove_queued_track(self.guild, int(self.values[0]))
        state = self.music._state(self.guild.id)
        if removed is not None:
            actor = interaction.user.display_name
            state.last_notice = f"🗑️ **{actor}** removed **{removed.title}** from queue."
        await self.music.edit_controller_interaction(interaction, self.guild)


class ChapterQuickSelect(discord.ui.Select[discord.ui.View]):
    """Direct on-controller movement/chapter jump selector for multi-movement works."""

    def __init__(
        self,
        music: MusicCogProtocol,
        guild: discord.Guild,
        chapters: tuple[Chapter, ...],
        *,
        custom_id: str | None = None,
        row: int = 3,
    ) -> None:
        options = [
            discord.SelectOption(
                label=f"{idx}. {ch.title[:80]}",
                description=f"Jump to {format_duration(int(ch.start_time))}",
                value=str(idx - 1),
            )
            for idx, ch in enumerate(chapters[:25], start=1)
        ]
        super().__init__(
            placeholder="📑 Jump to movement / chapter…",
            options=options,
            row=row,
            custom_id=custom_id or discord.utils.MISSING,
        )
        self.music = music
        self.guild = guild
        self.chapters = chapters

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        idx = int(self.values[0])
        if idx < 0 or idx >= len(self.chapters):
            return
        chap = self.chapters[idx]
        applied = self.music.seek_track(self.guild, chap.start_time)
        state = self.music._state(self.guild.id)
        if applied is not None:
            state.last_notice = (
                f"📑 **{interaction.user.display_name}** jumped to "
                f"**{chap.title}** (`{format_duration(int(chap.start_time))}`)."
            )
        await self.music.edit_controller_interaction(interaction, self.guild)


def _base_overflow_options(state: GuildMusic) -> list[discord.SelectOption]:
    options: list[discord.SelectOption] = [
        discord.SelectOption(
            label="📚 Playlists",
            value="playlists",
            description="Browse, play, create, or manage saved server playlists",
        ),
        discord.SelectOption(
            label="🔍 Search & pick version",
            value="search_pick",
            description="Search YouTube and choose from top ranked matches",
        ),
        discord.SelectOption(
            label="⏭️ Play a song next",
            value="play_next",
            description="Insert a song at the very front of the queue",
        ),
    ]
    if len(state.last_search_candidates) >= 2:
        options.insert(
            0,
            discord.SelectOption(
                label="🔁 Wrong track? Switch version",
                value="switch_version",
                description=(
                    f"Pick another match for '{state.last_search_query[:55]}'"
                )[:100],
            ),
        )
    if state.queue:
        options.append(
            discord.SelectOption(
                label=f"📌 Manage queue ({len(state.queue)} tracks)",
                value="queue_manage",
                description="Bump to Play Next, remove tracks, or clear queue",
            )
        )
    return options


def _contextual_overflow_options(state: GuildMusic) -> list[discord.SelectOption]:
    options: list[discord.SelectOption] = []
    if state.current is not None and len(state.current.chapters) >= 2:
        options.append(
            discord.SelectOption(
                label=f"📑 Movements / Chapters ({len(state.current.chapters)})",
                value="chapters",
                description="Jump directly to any movement in this recording",
            )
        )
    if state.current is not None:
        options.extend(
            [
                discord.SelectOption(
                    label="⏩ Seek / Jump to time",
                    value="seek",
                    description="Jump to a timestamp like 1:30, +30, or -15",
                ),
                discord.SelectOption(
                    label="⏮️ Replay from start",
                    value="replay",
                    description="Restart the current track at 0:00",
                ),
            ]
        )
    if state.current is not None or state.queue:
        options.append(
            discord.SelectOption(
                label="💾 Save queue as playlist",
                value="save_playlist",
                description="Save now playing + queue as a reusable playlist",
            )
        )
    if state.last_embedded_playlist_url:
        options.append(
            discord.SelectOption(
                label="📋 Queue full YouTube playlist",
                value="import_embedded_pl",
                description="Queue remaining tracks from the last playlist link",
            )
        )
    if state.skip_history:
        last_sk = state.skip_history[-1]
        sk_who = last_sk.skipped_by or "Someone"
        options.append(
            discord.SelectOption(
                label=f"🕵️ Skip log ({len(state.skip_history)})",
                value="skip_log",
                description=(f"Last: {sk_who} skipped {last_sk.track.title[:45]}")[
                    :100
                ],
            )
        )
    return options


def _build_overflow_options(state: GuildMusic) -> list[discord.SelectOption]:
    return (_base_overflow_options(state) + _contextual_overflow_options(state))[:25]


class MusicOverflowSelect(discord.ui.Select[discord.ui.View]):
    """Clean, categorized overflow menu on ?play for all power controls."""

    def __init__(
        self,
        music: MusicCogProtocol,
        guild: discord.Guild,
        state: GuildMusic,
        *,
        custom_id: str | None = None,
        row: int = 2,
    ) -> None:
        super().__init__(
            placeholder=(
                "⚙️ More controls (Playlists · Switch Track · Queue · Seek · Skips)…"
            ),
            options=_build_overflow_options(state),
            row=row,
            custom_id=custom_id or discord.utils.MISSING,
        )
        self.music = music
        self.guild = guild

    async def _handle_switch_version(
        self, interaction: discord.Interaction, state: GuildMusic
    ) -> None:
        cands = list(state.last_search_candidates)
        if not cands:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "No recent search alternatives to switch from.", ephemeral=True
                )
            return
        scored = rank_scored_candidates(state.last_search_query or "track", cands)
        if not scored:
            scored = [
                ScoredCandidate(
                    candidate=c, score=1.0, confidence=0.7, anchor_coverage=1.0
                )
                for c in cands
            ]
        target_url = state.last_search_target_url or (
            state.current.webpage_url if state.current else ""
        )
        pq = parse_music_query(state.last_search_query)
        view = TrackDisambiguateView(
            self.music,
            self.guild,
            state.last_search_query or "last search",
            scored,
            requester_id=interaction.user.id,
            reason="Pick another recording or version to replace it",
            requested_movement=pq.movement,
            replace_target_url=target_url or "__CURRENT__",
            ephemeral=True,
        )
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.send_message(
                view.render_text(), view=view, ephemeral=True
            )

    async def _handle_import_embedded(
        self, interaction: discord.Interaction, state: GuildMusic
    ) -> None:
        pl_url = state.last_embedded_playlist_url
        if not pl_url:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "No YouTube playlist URL pending.", ephemeral=True
                )
            return
        try:
            await interaction.response.defer(ephemeral=True)
        except (discord.NotFound, discord.HTTPException):
            return
        state.last_embedded_playlist_url = ""
        err = await self.music.enqueue_from_interaction(
            interaction, self.guild, pl_url, allow_disambiguate=False
        )
        msg = err or (state.last_notice or "📋 Queued tracks from YouTube playlist!")
        with contextlib.suppress(discord.HTTPException):
            await interaction.followup.send(msg, ephemeral=True)

    async def _open_modal_action(
        self, interaction: discord.Interaction, action: str
    ) -> bool:
        modals: dict[str, discord.ui.Modal] = {
            "save_playlist": SaveQueueAsPlaylistModal(self.music, self.guild),
            "search_pick": AddSongModal(self.music, self.guild, force_picker=True),
            "play_next": AddSongModal(self.music, self.guild, play_next=True),
            "seek": SeekModal(self.music, self.guild),
        }
        modal = modals.get(action)
        if modal is None:
            return False
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.send_modal(modal)
        return True

    async def _open_ephemeral_view(
        self, interaction: discord.Interaction, action: str, state: GuildMusic
    ) -> bool:
        if action == "playlists":
            hub = PlaylistHubView(self.music, self.guild)
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    hub.render_text(), view=hub, ephemeral=True
                )
            return True
        if action == "queue_manage":
            qm = QueueManagerView(self.music, self.guild)
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    qm.render_text(), view=qm, ephemeral=True
                )
            return True
        if action == "chapters":
            if state.current is None or not state.current.chapters:
                with contextlib.suppress(discord.NotFound, discord.HTTPException):
                    await interaction.response.send_message(
                        "Current track does not have chapters.", ephemeral=True
                    )
                return True
            cv = ChapterJumpView(self.music, self.guild, state.current)
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    cv.render_text(), view=cv, ephemeral=True
                )
            return True
        if action == "skip_log":
            sv = SkipHistoryView(self.music, self.guild)
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    sv.render_text(), view=sv, ephemeral=True
                )
            return True
        return False

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        action = self.values[0]
        state = self.music._state(self.guild.id)
        if await self._open_modal_action(interaction, action):
            return
        if await self._open_ephemeral_view(interaction, action, state):
            return
        if action == "switch_version":
            await self._handle_switch_version(interaction, state)
        elif action == "replay":
            applied = self.music.seek_track(self.guild, 0.0)
            if applied is not None:
                state.last_notice = (
                    f"⏮️ **{interaction.user.display_name}** restarted the track."
                )
            await self.music.edit_controller_interaction(interaction, self.guild)
        elif action == "import_embedded_pl":
            await self._handle_import_embedded(interaction, state)
