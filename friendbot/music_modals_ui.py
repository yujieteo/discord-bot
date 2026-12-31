from __future__ import annotations

import contextlib
import secrets
from typing import override

import discord

from friendbot import ui
from friendbot.music_models import (
    DISAMBIGUATE_TIMEOUT,
    VOICE_STUDIO_TIMEOUT,
    Track,
    format_duration,
    parse_timestamp,
)
from friendbot.music_search import ScoredCandidate
from friendbot.music_ui import (
    MusicCogProtocol,
    _edit_controller_message,
    _format_candidate_option_desc,
)


class AddSongModal(discord.ui.Modal, title="Add Song to Queue"):
    query: discord.ui.TextInput[AddSongModal] = discord.ui.TextInput(
        label="Song name, YouTube URL, or playlist",
        placeholder="chopin ballade 4 or https://youtu.be/…",
        max_length=250,
    )

    def __init__(
        self,
        music: MusicCogProtocol,
        guild: discord.Guild,
        *,
        play_next: bool = False,
        force_picker: bool = False,
    ) -> None:
        super().__init__(
            title=(
                "Search & Pick Exact Version"
                if force_picker
                else ("Play Song Next" if play_next else "Add Song to Queue")
            ),
            timeout=180.0,
        )
        self.music = music
        self.guild = guild
        self.play_next = play_next
        self.force_picker = force_picker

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
        err = await self.music.enqueue_from_interaction(
            interaction,
            self.guild,
            raw,
            play_next=self.play_next,
            allow_disambiguate=True,
            force_picker=self.force_picker,
        )
        with contextlib.suppress(discord.HTTPException):
            if err == "__DISAMBIGUATE_SHOWN__":
                return
            if err:
                await interaction.followup.send(err, ephemeral=True)
            else:
                st = self.music._state(self.guild.id)
                confirm = st.last_notice or f"🎵 Added **{raw[:80]}**!"
                await interaction.followup.send(confirm, ephemeral=True)

    @override
    async def on_error(
        self, interaction: discord.Interaction, error: Exception, /
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            message="⚠️ Could not add that song — try again.",
        )


class SeekModal(discord.ui.Modal, title="Seek / Jump to Timestamp"):
    timestamp: discord.ui.TextInput[SeekModal] = discord.ui.TextInput(
        label="Timestamp or offset",
        placeholder="1:30, 8:53, +30, -15, or 0",
        max_length=32,
    )

    def __init__(self, music: MusicCogProtocol, guild: discord.Guild) -> None:
        super().__init__(timeout=180.0)
        self.music = music
        self.guild = guild

    @override
    async def on_submit(self, interaction: discord.Interaction) -> None:
        raw = self.timestamp.value.strip()
        state = self.music.guilds.get(self.guild.id)
        if state is None or state.current is None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "No song is playing right now.", ephemeral=True
                )
            return
        mixer = self.music.hub.mixer_for(self.guild.id)
        cur_elapsed = state.current_seek_offset + mixer.music_elapsed_seconds
        target = parse_timestamp(raw, current_elapsed=cur_elapsed)
        if target is None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Try a timestamp like `1:30`, `8:53`, `+30`, `-15`, or `0`.",
                    ephemeral=True,
                )
            return
        applied = self.music.seek_track(self.guild, target)
        if applied is None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "No song is playing right now.", ephemeral=True
                )
            return
        actor = interaction.user.display_name
        state.last_notice = (
            f"⏩ **{actor}** seeked to `{format_duration(int(applied))}`."
        )
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.send_message(
                f"⏩ Seeked to `{format_duration(int(applied))}`.", ephemeral=True
            )
        await self.music.refresh_controller(self.guild)

    @override
    async def on_error(
        self, interaction: discord.Interaction, error: Exception, /
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            message="⚠️ Could not seek to that timestamp — try again.",
        )


class TrackDisambiguateView(discord.ui.View):
    """Interactive track disambiguation & version-switcher view for ?play."""

    def __init__(
        self,
        music: MusicCogProtocol,
        guild: discord.Guild,
        query: str,
        scored: list[ScoredCandidate],
        *,
        requester_id: int,
        reason: str = "",
        play_next: bool = False,
        requested_movement: int | None = None,
        replace_target_url: str = "",
        ephemeral: bool = False,
    ) -> None:
        super().__init__(timeout=DISAMBIGUATE_TIMEOUT)
        self.music = music
        self.guild = guild
        self.query = query
        self.scored = list(scored[:8])
        self.requester_id = requester_id
        self.reason = reason
        self.play_next = play_next
        self.requested_movement = requested_movement
        self.replace_target_url = replace_target_url
        self.ephemeral = ephemeral
        self._cid = secrets.token_hex(5)
        self.message: discord.Message | None = None
        self._build_items()

    def render_text(self) -> str:
        header = (
            f"## 🔁 Switch version for `{self.query[:80]}`"
            if self.replace_target_url
            else f"## 🔍 Pick the exact match for `{self.query[:80]}`"
        )
        lines = [header]
        if self.reason:
            lines.append(f"-# Why I asked: {self.reason}")
        lines.append("")
        for idx, sc in enumerate(self.scored, start=1):
            cand = sc.candidate
            badge_str = f" [{' · '.join(sc.badges[:2])}]" if sc.badges else ""
            ch = f" — {cand.channel}" if cand.channel else ""
            lines.append(
                f"`{idx}.` **{cand.title[:90]}** (`{format_duration(cand.duration)}`)"
                f"{ch}{badge_str}"
            )
        return "\n".join(lines)

    def _build_items(self) -> None:
        self.clear_items()
        options = [
            discord.SelectOption(
                label=f"{idx}. {sc.candidate.title[:85]}",
                description=_format_candidate_option_desc(sc.candidate, sc),
                value=str(idx - 1),
            )
            for idx, sc in enumerate(self.scored[:8], start=1)
        ]
        if options:
            sel: discord.ui.Select[TrackDisambiguateView] = discord.ui.Select(
                placeholder="🎵 Pick the exact track / recording…",
                options=options,
                custom_id=f"dis:{self._cid}:pick",
                row=0,
            )

            async def on_pick(interaction: discord.Interaction) -> None:
                await self._choose(interaction, int(sel.values[0]))

            sel.callback = on_pick
            self.add_item(sel)

            top_btn: discord.ui.Button[TrackDisambiguateView] = discord.ui.Button(
                label="⚡ Play #1",
                style=discord.ButtonStyle.primary,
                custom_id=f"dis:{self._cid}:top",
                row=1,
            )

            async def on_top(interaction: discord.Interaction) -> None:
                await self._choose(interaction, 0)

            top_btn.callback = on_top
            self.add_item(top_btn)

        cancel_btn: discord.ui.Button[TrackDisambiguateView] = discord.ui.Button(
            label="❌ Cancel",
            style=discord.ButtonStyle.secondary,
            custom_id=f"dis:{self._cid}:cancel",
            row=1,
        )

        async def on_cancel(interaction: discord.Interaction) -> None:
            self.stop()
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.edit_message(
                    content="🎵 Track selection cancelled.", view=None
                )

        cancel_btn.callback = on_cancel
        self.add_item(cancel_btn)

    async def _choose(self, interaction: discord.Interaction, idx: int) -> None:
        if idx < 0 or idx >= len(self.scored):
            return
        chosen = self.scored[idx].candidate
        alts = tuple(sc.candidate for sc in self.scored)
        self.stop()
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.edit_message(
                content=f"⏳ Loading **{chosen.title[:90]}**…", view=None
            )
        if self.replace_target_url:
            err = await self.music.replace_track_from_interaction(
                interaction,
                self.guild,
                self.replace_target_url,
                chosen,
                alternatives=alts,
                query=self.query,
                requested_movement=self.requested_movement,
            )
        else:
            err = await self.music.enqueue_candidate_from_interaction(
                interaction,
                self.guild,
                chosen,
                alternatives=alts,
                query=self.query,
                play_next=self.play_next,
                requested_movement=self.requested_movement,
            )
        final_msg = (
            err
            if err
            else (
                f"🔁 Switched to **{chosen.title[:90]}**!"
                if self.replace_target_url
                else f"🎵 Selected **{chosen.title[:90]}**!"
            )
        )
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.edit_original_response(content=final_msg, view=None)

    @override
    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if not self.music.can_post_in(interaction.channel):
            return await ui.deny_interaction(
                interaction, "Capyslop isn't enabled in this channel."
            )
        if self.requester_id and interaction.user.id != self.requester_id:
            return await ui.deny_interaction(
                interaction,
                "Only the person who ran this search can pick from this menu.",
            )
        return True

    @override
    async def on_error(
        self,
        interaction: discord.Interaction,
        error: Exception,
        item: discord.ui.Item[TrackDisambiguateView],
        /,
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            item,
            message="⚠️ That track picker hit a snag — try again.",
        )

    @override
    async def on_timeout(self) -> None:
        if self.message is not None:
            with contextlib.suppress(discord.HTTPException):
                await _edit_controller_message(
                    self.message,
                    content="🎵 Track picker expired.",
                    view=None,
                )


class ChapterJumpView(discord.ui.View):
    """Ephemeral chapter/movement navigator for multi-movement recordings."""

    def __init__(
        self, music: MusicCogProtocol, guild: discord.Guild, track: Track
    ) -> None:
        super().__init__(timeout=VOICE_STUDIO_TIMEOUT)
        self.music = music
        self.guild = guild
        self.track = track
        self._cid = secrets.token_hex(5)
        self._build_items()

    def render_text(self) -> str:
        lines = [f"## 📑 Movements / Chapters — {self.track.title[:80]}"]
        for idx, ch in enumerate(self.track.chapters[:25], start=1):
            lines.append(
                f"`{idx}.` `{format_duration(int(ch.start_time))}` — {ch.title}"
            )
        if len(self.track.chapters) > 25:
            lines.append(f"-# …and {len(self.track.chapters) - 25} more chapters")
        return "\n".join(lines)

    def _build_items(self) -> None:
        options = [
            discord.SelectOption(
                label=f"{idx}. {ch.title[:80]}",
                description=f"Starts at {format_duration(int(ch.start_time))}",
                value=str(idx - 1),
            )
            for idx, ch in enumerate(self.track.chapters[:25], start=1)
        ]
        if not options:
            return
        sel: discord.ui.Select[ChapterJumpView] = discord.ui.Select(
            placeholder="📑 Jump directly to a movement / chapter…",
            options=options,
            custom_id=f"ch:{self._cid}:jump",
            row=0,
        )

        async def on_jump(interaction: discord.Interaction) -> None:
            idx = int(sel.values[0])
            if idx < 0 or idx >= len(self.track.chapters):
                return
            chap = self.track.chapters[idx]
            applied = self.music.seek_track(self.guild, chap.start_time)
            if applied is None:
                with contextlib.suppress(discord.NotFound, discord.HTTPException):
                    await interaction.response.send_message(
                        "No song is playing right now.", ephemeral=True
                    )
                return
            st = self.music._state(self.guild.id)
            ts_str = format_duration(int(chap.start_time))
            st.last_notice = (
                f"📑 **{interaction.user.display_name}** jumped to "
                f"**{chap.title}** (`{ts_str}`)."
            )
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    f"📑 Jumped to **{chap.title}** (`{ts_str}`).",
                    ephemeral=True,
                )
            await self.music.refresh_controller(self.guild)

        sel.callback = on_jump
        self.add_item(sel)

    @override
    async def on_error(
        self,
        interaction: discord.Interaction,
        error: Exception,
        item: discord.ui.Item[ChapterJumpView],
        /,
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            item,
            message="⚠️ Could not jump to that chapter — try again.",
        )

    @override
    async def on_timeout(self) -> None:
        await ui.expire_view(self)


class SkipHistoryView(discord.ui.View):
    """Shows who skipped recent tracks and lets anyone re-queue them in 1 click."""

    def __init__(self, music: MusicCogProtocol, guild: discord.Guild) -> None:
        super().__init__(timeout=VOICE_STUDIO_TIMEOUT)
        self.music = music
        self.guild = guild
        self._cid = secrets.token_hex(5)
        self._events = list(reversed(self.music._state(guild.id).skip_history))[:15]
        self.message: discord.Message | None = None
        self._build_items()

    def render_text(self) -> str:
        lines = ["## 🕵️ Recent Skips"]
        if not self._events:
            lines.append("*No songs have been skipped in this session yet.*")
            return "\n".join(lines)
        for idx, ev in enumerate(self._events[:12], start=1):
            who = ev.skipped_by or "Someone"
            el_s = format_duration(int(ev.elapsed_s))
            dur_s = format_duration(ev.track.duration)
            at_str = f"`{el_s}/{dur_s}`"
            via = f" · via {ev.via}" if ev.via else ""
            cleared = f" (+{ev.cleared_count} cleared)" if ev.cleared_count else ""
            lines.append(
                f"`{idx}.` **{who}** skipped **{ev.track.title[:75]}** "
                f"at {at_str} (requested by **{ev.track.requester}**{via}{cleared})"
            )
        return "\n".join(lines)

    def _build_items(self) -> None:
        if not self._events:
            return
        options = [
            discord.SelectOption(
                label=f"↩️ {ev.track.title[:82]}",
                description=(
                    f"Skipped by {ev.skipped_by or 'Someone'} · "
                    f"{format_duration(ev.track.duration)}"
                )[:100],
                value=str(idx),
            )
            for idx, ev in enumerate(self._events[:15])
        ]
        sel: discord.ui.Select[SkipHistoryView] = discord.ui.Select(
            placeholder="↩️ Re-queue a skipped track…",
            options=options,
            custom_id=f"skh:{self._cid}:requeue",
            row=0,
        )

        async def on_requeue(interaction: discord.Interaction) -> None:
            idx = int(sel.values[0])
            if idx < 0 or idx >= len(self._events):
                return
            ev = self._events[idx]
            try:
                await interaction.response.defer(ephemeral=True)
            except (discord.NotFound, discord.HTTPException):
                return
            err = await self.music.enqueue_from_interaction(
                interaction,
                self.guild,
                ev.track.webpage_url or ev.track.title,
                play_next=False,
                allow_disambiguate=False,
            )
            msg = err or f"↩️ Re-queued **{ev.track.title[:80]}**!"
            with contextlib.suppress(discord.HTTPException):
                await interaction.followup.send(msg, ephemeral=True)

        sel.callback = on_requeue
        self.add_item(sel)

    @override
    async def on_error(
        self,
        interaction: discord.Interaction,
        error: Exception,
        item: discord.ui.Item[SkipHistoryView],
        /,
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            item,
            message="⚠️ Could not re-queue that skipped track — try again.",
        )

    @override
    async def on_timeout(self) -> None:
        await ui.expire_view(self)
