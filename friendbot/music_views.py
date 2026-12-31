from __future__ import annotations

import contextlib
import secrets
from typing import override

import discord

from friendbot import ui
from friendbot.limits import can_use_super
from friendbot.music_modals_ui import (
    AddSongModal,
    ChapterJumpView,
    SeekModal,
    SkipHistoryView,
    TrackDisambiguateView,
)
from friendbot.music_models import CONTROLLER_TIMEOUT, GuildMusic, LoopMode
from friendbot.music_playlists import PlaylistHubView
from friendbot.music_queue_ui import (
    ChapterQuickSelect,
    MusicOverflowSelect,
    QueueManagerView,
    QueueRemoveSelect,
)
from friendbot.music_ui import (
    MusicCogProtocol,
    _edit_controller_message,
    _format_candidate_option_desc,
    music_actions,
    render_controller_text,
)
from friendbot.music_voice_ui import (
    QuickFilterSelect,
    QuickSpeakModal,
    QuickVoiceSelect,
    QuickVoiceStudioView,
)
from friendbot.vc_arbiter import SetOwnerPaused

__all__ = [
    "AddSongModal",
    "ChapterJumpView",
    "ChapterQuickSelect",
    "MusicOverflowSelect",
    "MusicPlayerView",
    "QueueManagerView",
    "QueueRemoveSelect",
    "QuickFilterSelect",
    "QuickSpeakModal",
    "QuickVoiceSelect",
    "QuickVoiceStudioView",
    "SeekModal",
    "SkipHistoryView",
    "TrackDisambiguateView",
    "_edit_controller_message",
    "_format_candidate_option_desc",
    "music_actions",
    "render_controller_text",
]


class MusicPlayerView(discord.ui.View):
    """Single live per-guild controller using direct in-place interaction edits."""

    def __init__(self, music: MusicCogProtocol, guild: discord.Guild) -> None:
        super().__init__(timeout=CONTROLLER_TIMEOUT)
        self.music = music
        self.guild = guild
        self._cid = secrets.token_hex(6)
        self._last_sig: tuple[object, ...] | None = None
        self.message: discord.Message | None = None
        self.sync_items(force=True)

    def _compute_signature(self) -> tuple[object, ...]:
        state = self.music._state(self.guild.id)
        mixer = self.music.hub.mixer_for(self.guild.id)
        active = state.current is not None or bool(state.queue)
        queue_sig = tuple((t.title, t.webpage_url) for t in list(state.queue)[:25])
        chaps_sig = (
            tuple((c.title, int(c.start_time)) for c in state.current.chapters[:25])
            if state.current is not None and len(state.current.chapters) >= 2
            else ()
        )
        return (
            bool(mixer.music_paused),
            state.current is not None,
            active,
            state.loop_mode,
            bool(state.shuffle),
            bool(can_use_super(self.guild.id)),
            queue_sig,
            chaps_sig,
            len(state.last_search_candidates) >= 2,
            state.last_search_query[:40],
            bool(state.last_embedded_playlist_url),
            len(state.skip_history),
        )

    async def _on_pause(self, interaction: discord.Interaction) -> None:
        mixer_now = self.music.hub.mixer_for(self.guild.id)
        now_paused = mixer_now.toggle_music_pause()
        st = self.music._state(self.guild.id)
        if now_paused is not None:
            self.music.arbiter.apply(self.guild.id, SetOwnerPaused("music", now_paused))
            actor = interaction.user.display_name
            st.last_notice = (
                f"⏸️ **{actor}** paused playback."
                if now_paused
                else f"▶️ **{actor}** resumed playback."
            )
        await self.music.edit_controller_interaction(interaction, self.guild)

    async def _on_skip(self, interaction: discord.Interaction) -> None:
        skipped = self.music.skip_track(
            self.guild,
            clear_all=False,
            skipped_by=interaction.user.display_name,
            skipped_by_id=interaction.user.id,
            via="Skip button",
        )
        await self.music.edit_controller_interaction(interaction, self.guild)
        if skipped:
            ev = self.music.last_skip_event(self.guild.id)
            if ev is not None:
                raw_ch = interaction.channel
                announce_ch = (
                    raw_ch
                    if isinstance(raw_ch, discord.abc.Messageable)
                    else self.music._state(self.guild.id).channel
                )
                await self.music._announce_skip(announce_ch, ev)

    async def _on_stop(self, interaction: discord.Interaction) -> None:
        self.music.stop_guild(self.guild, retire_controller=False)
        st = self.music._state(self.guild.id)
        st.last_notice = (
            f"⏹️ **{interaction.user.display_name}** stopped playback "
            "and cleared the queue."
        )
        await self.music.edit_controller_interaction(interaction, self.guild)

    async def _on_add(self, interaction: discord.Interaction) -> None:
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.send_modal(AddSongModal(self.music, self.guild))

    async def _on_refresh(self, interaction: discord.Interaction) -> None:
        await self.music.edit_controller_interaction(interaction, self.guild)

    def _add_transport_row(self, state: GuildMusic, paused: bool, active: bool) -> None:
        specs = [
            (
                "▶️ Resume" if paused else "⏸️ Pause",
                discord.ButtonStyle.primary,
                state.current is None,
                "pause",
                self._on_pause,
            ),
            (
                "⏭️ Skip",
                discord.ButtonStyle.secondary,
                not active,
                "skip",
                self._on_skip,
            ),
            (
                "⏹️ Stop",
                discord.ButtonStyle.danger,
                not active,
                "stop",
                self._on_stop,
            ),
            (
                "🎵 Add Song",
                discord.ButtonStyle.secondary,
                False,
                "add",
                self._on_add,
            ),
            (
                "🔄 Refresh",
                discord.ButtonStyle.secondary,
                False,
                "refresh",
                self._on_refresh,
            ),
        ]
        for label, style, disabled, suffix, handler in specs:
            btn: discord.ui.Button[MusicPlayerView] = discord.ui.Button(
                label=label,
                style=style,
                disabled=disabled,
                custom_id=f"mp:{self._cid}:{suffix}",
                row=0,
            )
            btn.callback = handler
            self.add_item(btn)

    async def _on_loop_single(self, interaction: discord.Interaction) -> None:
        st = self.music._state(self.guild.id)
        target: LoopMode = "off" if st.loop_mode == "single" else "single"
        self.music.set_loop_mode(self.guild, target)
        await self.music.edit_controller_interaction(interaction, self.guild)

    async def _on_loop_all(self, interaction: discord.Interaction) -> None:
        st = self.music._state(self.guild.id)
        target: LoopMode = "off" if st.loop_mode == "all" else "all"
        self.music.set_loop_mode(self.guild, target)
        await self.music.edit_controller_interaction(interaction, self.guild)

    async def _on_shuffle(self, interaction: discord.Interaction) -> None:
        self.music.toggle_shuffle(self.guild)
        await self.music.edit_controller_interaction(interaction, self.guild)

    async def _on_voice_studio(self, interaction: discord.Interaction) -> None:
        studio = QuickVoiceStudioView(self.music.tts, self.guild, interaction.user.id)
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.send_message(
                studio.render_text(), view=studio, ephemeral=True
            )

    async def _on_playlists(self, interaction: discord.Interaction) -> None:
        hub = PlaylistHubView(self.music, self.guild)
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.send_message(
                hub.render_text(), view=hub, ephemeral=True
            )

    def _add_mode_and_studio_row(self, state: GuildMusic) -> None:
        loop_single_on = state.loop_mode == "single"
        loop_all_on = state.loop_mode == "all"
        specs = [
            (
                "🔂 Loop 1: ON" if loop_single_on else "🔂 Loop 1",
                discord.ButtonStyle.success
                if loop_single_on
                else discord.ButtonStyle.secondary,
                "loop_single",
                self._on_loop_single,
            ),
            (
                "🔁 Loop All: ON" if loop_all_on else "🔁 Loop All",
                discord.ButtonStyle.success
                if loop_all_on
                else discord.ButtonStyle.secondary,
                "loop_all",
                self._on_loop_all,
            ),
            (
                "🔀 Shuffle: ON" if state.shuffle else "🔀 Shuffle",
                discord.ButtonStyle.success
                if state.shuffle
                else discord.ButtonStyle.secondary,
                "shuffle",
                self._on_shuffle,
            ),
            (
                "🎙️ Voice & Super",
                discord.ButtonStyle.primary,
                "voice",
                self._on_voice_studio,
            ),
            (
                "📚 Playlists",
                discord.ButtonStyle.secondary,
                "playlists",
                self._on_playlists,
            ),
        ]
        for label, style, suffix, handler in specs:
            btn: discord.ui.Button[MusicPlayerView] = discord.ui.Button(
                label=label,
                style=style,
                custom_id=f"mp:{self._cid}:{suffix}",
                row=1,
            )
            btn.callback = handler
            self.add_item(btn)

    def sync_items(self, *, force: bool = False) -> bool:
        """Rebuild controller components only when structural state changes."""
        sig = self._compute_signature()
        if not force and sig == self._last_sig and self.children:
            return False
        self._last_sig = sig
        self.clear_items()
        state = self.music._state(self.guild.id)
        mixer = self.music.hub.mixer_for(self.guild.id)
        active = state.current is not None or bool(state.queue)
        self._add_transport_row(state, mixer.music_paused, active)
        self._add_mode_and_studio_row(state)
        self.add_item(
            MusicOverflowSelect(
                self.music,
                self.guild,
                state,
                custom_id=f"mp:{self._cid}:more",
                row=2,
            )
        )
        if state.current is not None and len(state.current.chapters) >= 2:
            self.add_item(
                ChapterQuickSelect(
                    self.music,
                    self.guild,
                    state.current.chapters,
                    custom_id=f"mp:{self._cid}:chap",
                    row=3,
                )
            )
        elif state.queue:
            self.add_item(
                QueueRemoveSelect(
                    self.music,
                    self.guild,
                    list(state.queue),
                    custom_id=f"mp:{self._cid}:rm",
                    row=3,
                )
            )
        return True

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
        item: discord.ui.Item[MusicPlayerView],
        /,
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            item,
            message="⚠️ That music control hit a snag — try again.",
        )

    @override
    async def on_timeout(self) -> None:
        state = self.music.guilds.get(self.guild.id)
        if state is None or state.controller_view is not self:
            return
        msg = state.controller_msg
        state.controller_view = None
        if msg is not None:
            with contextlib.suppress(discord.HTTPException):
                await _edit_controller_message(msg, view=None)
