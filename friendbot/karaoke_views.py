from __future__ import annotations

import asyncio
import contextlib
import uuid
from collections.abc import Sequence
from typing import override

import discord

from friendbot import ui
from friendbot.karaoke_dsp import format_pitch_shift, format_sync_offset
from friendbot.karaoke_models import (
    MAX_PITCH_SEMITONES,
    MIN_PITCH_SEMITONES,
    PICKER_TIMEOUT_SEC,
    SYNC_NUDGE_STEP_SEC,
    LrcCandidate,
    QueuedKaraokeTrack,
    clamp_semitones,
    fmt_mmss,
)
from friendbot.karaoke_protocols_ui import KaraokeViewCogProtocol
from friendbot.limits import can_post
from friendbot.vc_arbiter import SetOwnerPaused
from friendbot.voice_mixer import VoiceMixer


class KaraokeVersionPickerView(discord.ui.View):
    """Disambiguation dropdown when a song has multiple artists/versions."""

    def __init__(
        self,
        candidates: Sequence[LrcCandidate],
        *,
        requester_id: int,
    ) -> None:
        super().__init__(timeout=PICKER_TIMEOUT_SEC)
        self.candidates = list(candidates[:8])
        self.requester_id = requester_id
        self.selected: LrcCandidate | None = None
        self.cancelled = False
        self.done_event = asyncio.Event()
        self.message: discord.Message | None = None
        self.add_item(self._build_select())
        self.add_item(self._build_auto_button())
        self.add_item(self._build_cancel_button())

    def _build_select(self) -> discord.ui.Select[KaraokeVersionPickerView]:
        options: list[discord.SelectOption] = []
        for idx, cand in enumerate(self.candidates):
            dur_txt = fmt_mmss(cand.duration_sec) if cand.duration_sec > 0 else "?:??"
            sync_tag = "synced" if cand.has_synced else "plain lyrics"
            label = f"{cand.artist_name or 'Unknown'} - {cand.track_name}"[:100]
            desc_parts = [dur_txt, sync_tag]
            if cand.album_name:
                desc_parts.append(cand.album_name)
            options.append(
                discord.SelectOption(
                    label=label,
                    value=str(idx),
                    description=" · ".join(desc_parts)[:100],
                )
            )
        select: discord.ui.Select[KaraokeVersionPickerView] = discord.ui.Select(
            placeholder="Pick the exact artist / version to sing…",
            options=options,
            row=0,
        )

        async def on_pick(interaction: discord.Interaction) -> None:
            choice = int(select.values[0])
            self.selected = self.candidates[choice]
            self.done_event.set()
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.defer()
            self.stop()

        select.callback = on_pick
        return select

    def _build_auto_button(self) -> discord.ui.Button[KaraokeVersionPickerView]:
        auto_btn: discord.ui.Button[KaraokeVersionPickerView] = discord.ui.Button(
            label="⚡ Pick Top Match",
            style=discord.ButtonStyle.primary,
            row=1,
        )

        async def on_auto(interaction: discord.Interaction) -> None:
            self.selected = self.candidates[0]
            self.done_event.set()
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.defer()
            self.stop()

        auto_btn.callback = on_auto
        return auto_btn

    def _build_cancel_button(self) -> discord.ui.Button[KaraokeVersionPickerView]:
        cancel_btn: discord.ui.Button[KaraokeVersionPickerView] = discord.ui.Button(
            label="Cancel",
            style=discord.ButtonStyle.secondary,
            row=1,
        )

        async def on_cancel(interaction: discord.Interaction) -> None:
            self.cancelled = True
            self.done_event.set()
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.edit_message(
                    content="🎤 Karaoke cancelled.", view=None
                )
            self.stop()

        cancel_btn.callback = on_cancel
        return cancel_btn

    @override
    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if not can_post(interaction.channel):
            return await ui.deny_interaction(
                interaction, "Capyslop isn't enabled in this channel."
            )
        if self.requester_id and interaction.user.id != self.requester_id:
            return await ui.deny_interaction(
                interaction,
                "Only the person who started this karaoke search can pick a version.",
            )
        return True

    @override
    async def on_error(
        self,
        interaction: discord.Interaction,
        error: Exception,
        item: discord.ui.Item[KaraokeVersionPickerView],
        /,
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            item,
            message="⚠️ That karaoke version picker hit a snag — try again.",
        )

    @override
    async def on_timeout(self) -> None:
        self.cancelled = True
        self.done_event.set()
        if self.message is not None:
            with contextlib.suppress(discord.HTTPException):
                await self.message.edit(
                    content="🎤 Version picker timed out — run `?karaoke` again.",
                    view=None,
                )


class KaraokeQueueModal(discord.ui.Modal, title="Add Song to Karaoke Queue"):
    query: discord.ui.TextInput[KaraokeQueueModal] = discord.ui.TextInput(
        label="Song name or YouTube URL",
        placeholder="Blinding Lights or https://youtu.be/…",
        max_length=200,
    )
    pitch: discord.ui.TextInput[KaraokeQueueModal] = discord.ui.TextInput(
        label="Optional pitch shift (-12 to +12)",
        placeholder="0 (leave blank for original key)",
        required=False,
        max_length=8,
    )

    def __init__(self, cog: KaraokeViewCogProtocol, guild: discord.Guild) -> None:
        super().__init__(timeout=180.0)
        self.cog = cog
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
        pitch_val = 0
        raw_pitch = self.pitch.value.strip()
        if raw_pitch:
            try:
                pitch_val = clamp_semitones(round(float(raw_pitch)))
            except ValueError:
                with contextlib.suppress(discord.NotFound, discord.HTTPException):
                    await interaction.response.send_message(
                        "Pitch must be a number between -12 and +12.", ephemeral=True
                    )
                return
        try:
            await interaction.response.defer(ephemeral=True)
        except (discord.NotFound, discord.HTTPException):
            return
        reply_text = await self.cog.enqueue_from_interaction(
            interaction, self.guild, raw, pitch_semitones=pitch_val
        )
        with contextlib.suppress(discord.HTTPException):
            await interaction.followup.send(reply_text, ephemeral=True)

    @override
    async def on_error(
        self, interaction: discord.Interaction, error: Exception, /
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            message="⚠️ Could not queue that karaoke song — try again.",
        )


class KaraokeQueueRemoveSelect(discord.ui.Select["KaraokeControlView"]):
    def __init__(
        self,
        cog: KaraokeViewCogProtocol,
        guild: discord.Guild,
        entries: Sequence[QueuedKaraokeTrack],
        *,
        custom_id: str | None = None,
    ) -> None:
        options: list[discord.SelectOption] = []
        for idx, entry in enumerate(entries[:25], start=1):
            pitch_txt = format_pitch_shift(entry.parsed.pitch_semitones)
            options.append(
                discord.SelectOption(
                    label=f"{idx}. {entry.title[:80]}",
                    description=f"{entry.requester} · {pitch_txt}"[:100],
                    value=str(idx - 1),
                )
            )
        super().__init__(
            placeholder="🗑️ Remove a queued karaoke song…",
            options=options,
            row=2,
            custom_id=custom_id if custom_id is not None else discord.utils.MISSING,
        )
        self.cog = cog
        self.guild = guild

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        idx = int(self.values[0])
        self.cog.remove_queued_track(self.guild.id, idx)
        view = self.view
        if view is not None:
            view.sync_items()
        await self.cog.refresh_controller_interaction(interaction, self.guild)


class KaraokeControlView(discord.ui.View):
    """Live VC karaoke controller with clear pitch & lyrics-timing buttons."""

    def __init__(self, cog: KaraokeViewCogProtocol, guild: discord.Guild) -> None:
        super().__init__(timeout=3600.0)
        self.cog = cog
        self.guild = guild
        self._cid = uuid.uuid4().hex[:12]
        self.message: discord.Message | None = None
        self.sync_items()

    def _add_playback_row(self, mixer: VoiceMixer, paused: bool, semi: int) -> None:
        pause_btn: discord.ui.Button[KaraokeControlView] = discord.ui.Button(
            label="▶️ Resume" if paused else "⏸️ Pause",
            style=(
                discord.ButtonStyle.primary if paused else discord.ButtonStyle.secondary
            ),
            custom_id=f"kc:{self._cid}:pause",
            row=0,
        )

        async def on_pause(interaction: discord.Interaction) -> None:
            paused_now = mixer.toggle_music_pause()
            if paused_now is not None:
                self.cog.arbiter.apply(
                    self.guild.id, SetOwnerPaused("karaoke", paused_now)
                )
            self.sync_items()
            await self.cog.refresh_controller_interaction(interaction, self.guild)

        pause_btn.callback = on_pause
        self.add_item(pause_btn)

        self._add_pitch_button(
            label="🔽 Pitch -1",
            suffix="pdown",
            disabled=semi <= MIN_PITCH_SEMITONES,
            delta=-1,
        )
        self._add_pitch_button(
            label="🎹 Key: 0" if semi == 0 else f"🎹 Reset ({semi:+d})",
            suffix="preset",
            disabled=semi == 0,
            target=0,
        )
        self._add_pitch_button(
            label="🔼 Pitch +1",
            suffix="pup",
            disabled=semi >= MAX_PITCH_SEMITONES,
            delta=+1,
        )

        stop_btn: discord.ui.Button[KaraokeControlView] = discord.ui.Button(
            label="⏹️ Stop",
            style=discord.ButtonStyle.danger,
            custom_id=f"kc:{self._cid}:stop",
            row=0,
        )
        stop_btn.callback = self._on_stop
        self.add_item(stop_btn)

    def _add_pitch_button(
        self,
        *,
        label: str,
        suffix: str,
        disabled: bool,
        delta: int | None = None,
        target: int | None = None,
    ) -> None:
        btn: discord.ui.Button[KaraokeControlView] = discord.ui.Button(
            label=label,
            style=discord.ButtonStyle.secondary,
            disabled=disabled,
            custom_id=f"kc:{self._cid}:{suffix}",
            row=0,
        )

        async def on_click(interaction: discord.Interaction) -> None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.defer()
            await self.cog.adjust_pitch_live(
                self.guild,
                delta=delta,
                target=target,
                actor=interaction.user,
                channel=interaction.channel,
            )

        btn.callback = on_click
        self.add_item(btn)

    async def _on_stop(self, interaction: discord.Interaction) -> None:
        st = self.cog.sessions.get(self.guild.id)
        if st is not None:
            st.controller_msg = None
        self.cog.stop_guild(self.guild.id)
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.edit_message(
                content="🎤 Karaoke session stopped.", view=None
            )

    def _add_sync_and_queue_row(self, off: float) -> None:
        self._add_sync_button(
            label="⏪ Sync -0.25s",
            suffix="earlier",
            delta=-SYNC_NUDGE_STEP_SEC,
        )
        self._add_sync_button(
            label=(
                "🎯 Sync: 0s"
                if abs(off) < 0.01
                else f"🎯 Reset ({format_sync_offset(off)})"
            ),
            suffix="sreset",
            disabled=abs(off) < 0.01,
            target=0.0,
        )
        self._add_sync_button(
            label="⏩ Sync +0.25s",
            suffix="later",
            delta=+SYNC_NUDGE_STEP_SEC,
        )

        skip_btn: discord.ui.Button[KaraokeControlView] = discord.ui.Button(
            label="⏭️ Skip",
            style=discord.ButtonStyle.secondary,
            custom_id=f"kc:{self._cid}:skip",
            row=1,
        )
        skip_btn.callback = self._on_skip
        self.add_item(skip_btn)

        add_btn: discord.ui.Button[KaraokeControlView] = discord.ui.Button(
            label="🎤 Queue",
            style=discord.ButtonStyle.primary,
            custom_id=f"kc:{self._cid}:add",
            row=1,
        )
        add_btn.callback = self._on_add
        self.add_item(add_btn)

    def _add_sync_button(
        self,
        *,
        label: str,
        suffix: str,
        disabled: bool = False,
        delta: float | None = None,
        target: float | None = None,
    ) -> None:
        btn: discord.ui.Button[KaraokeControlView] = discord.ui.Button(
            label=label,
            style=discord.ButtonStyle.secondary,
            disabled=disabled,
            custom_id=f"kc:{self._cid}:{suffix}",
            row=1,
        )

        async def on_click(interaction: discord.Interaction) -> None:
            if target is not None:
                self.cog.set_lyric_offset(self.guild.id, target)
            elif delta is not None:
                self.cog.nudge_lyric_offset(self.guild.id, delta)
            self.sync_items()
            await self.cog.refresh_controller_interaction(interaction, self.guild)

        btn.callback = on_click
        self.add_item(btn)

    async def _on_skip(self, interaction: discord.Interaction) -> None:
        has_more = bool(self.cog.queues.get(self.guild.id))
        if not has_more:
            st = self.cog.sessions.get(self.guild.id)
            if st is not None:
                st.controller_msg = None
        self.cog.skip_track(self.guild.id)
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            if has_more:
                await interaction.response.defer()
            else:
                await interaction.response.edit_message(
                    content="⏭️ Skipped karaoke song.", view=None
                )

    async def _on_add(self, interaction: discord.Interaction) -> None:
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.send_modal(
                KaraokeQueueModal(self.cog, self.guild)
            )

    def sync_items(self) -> None:
        self.clear_items()
        mixer = self.cog.hub.mixer_for(self.guild.id)
        paused = mixer.music_paused
        state = self.cog.sessions.get(self.guild.id)
        semi = state.pitch_semitones if state is not None else 0
        off = state.lyric_offset_sec if state is not None else 0.0
        self._add_playback_row(mixer, paused, semi)
        self._add_sync_and_queue_row(off)
        queued = self.cog.queues.get(self.guild.id)
        if queued:
            self.add_item(
                KaraokeQueueRemoveSelect(
                    self.cog,
                    self.guild,
                    list(queued),
                    custom_id=f"kc:{self._cid}:rm",
                )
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
        item: discord.ui.Item[KaraokeControlView],
        /,
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            item,
            message="⚠️ That karaoke control hit a snag — try again.",
        )

    @override
    async def on_timeout(self) -> None:
        state = self.cog.sessions.get(self.guild.id)
        if state is None or state.controller_view is not self:
            return
        msg = state.controller_msg
        state.controller_view = None
        if msg is not None:
            with contextlib.suppress(discord.HTTPException):
                await msg.edit(view=None)


class KaraokeTextView(discord.ui.View):
    """Controls for a karaoke video session in a regular text channel."""

    def __init__(self, cog: KaraokeViewCogProtocol, session_key: int) -> None:
        super().__init__(timeout=3600.0)
        self.cog = cog
        self.session_key = session_key
        self.message: discord.Message | None = None
        self._add_primary_buttons()
        self._add_sync_buttons()

    def _add_primary_buttons(self) -> None:
        join_btn: discord.ui.Button[KaraokeTextView] = discord.ui.Button(
            label="🎙️ Sing Live in VC",
            style=discord.ButtonStyle.success,
            row=0,
        )
        join_btn.callback = self._on_join_vc
        self.add_item(join_btn)

        self._add_rerender_button("🔽 Pitch -1", row=0, pitch_delta=-1, with_actor=True)
        self._add_rerender_button("🔼 Pitch +1", row=0, pitch_delta=+1, with_actor=True)

        stop_btn: discord.ui.Button[KaraokeTextView] = discord.ui.Button(
            label="⏹️ Clear",
            style=discord.ButtonStyle.danger,
            row=0,
        )
        stop_btn.callback = self._on_clear
        self.add_item(stop_btn)

    def _add_sync_buttons(self) -> None:
        self._add_rerender_button(
            "⏪ Lyrics Earlier (-0.25s)",
            row=1,
            offset_delta=-SYNC_NUDGE_STEP_SEC,
        )
        self._add_rerender_button(
            "⏩ Lyrics Later (+0.25s)",
            row=1,
            offset_delta=+SYNC_NUDGE_STEP_SEC,
        )

    def _add_rerender_button(
        self,
        label: str,
        *,
        row: int,
        pitch_delta: int | None = None,
        offset_delta: float | None = None,
        with_actor: bool = False,
    ) -> None:
        btn: discord.ui.Button[KaraokeTextView] = discord.ui.Button(
            label=label,
            style=discord.ButtonStyle.secondary,
            row=row,
        )

        async def on_click(interaction: discord.Interaction) -> None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.defer()
            err = await self.cog.rerender_text_session(
                self.session_key,
                pitch_delta=pitch_delta,
                offset_delta=offset_delta,
                channel=interaction.channel,
                actor=interaction.user if with_actor else None,
            )
            if err:
                with contextlib.suppress(discord.NotFound, discord.HTTPException):
                    await interaction.followup.send(err, ephemeral=True)

        btn.callback = on_click
        self.add_item(btn)

    async def _on_join_vc(self, interaction: discord.Interaction) -> None:
        guild = interaction.guild
        if guild is None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Join a server voice channel to sing live in VC!",
                    ephemeral=True,
                )
            return
        voice_state = getattr(interaction.user, "voice", None)
        channel = getattr(voice_state, "channel", None)
        if not isinstance(channel, (discord.VoiceChannel, discord.StageChannel)):
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Join a voice channel first, then click **Sing Live in VC**!",
                    ephemeral=True,
                )
            return
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.defer()
        err = await self.cog.promote_text_session_to_vc(
            guild, channel, interaction.message
        )
        if err:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.followup.send(err, ephemeral=True)

    async def _on_clear(self, interaction: discord.Interaction) -> None:
        self.cog.stop_guild(self.session_key)
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.edit_message(
                content="🎤 Karaoke session cleared.", view=None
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
        item: discord.ui.Item[KaraokeTextView],
        /,
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            item,
            message="⚠️ That karaoke control hit a snag — try again.",
        )

    @override
    async def on_timeout(self) -> None:
        state = self.cog.sessions.get(self.session_key)
        msg = self.message
        if state is not None and state.controller_view is self and state.mode == "text":
            if msg is None:
                msg = state.controller_msg
            state.controller_msg = None
            state.controller_view = None
            self.cog.stop_guild(self.session_key)
        await ui.expire_view(self, msg)
