from __future__ import annotations

import contextlib
import secrets
from typing import cast, override

import discord

from friendbot import ui
from friendbot.gemini_live import needs_live_delivery
from friendbot.limits import can_use_super
from friendbot.music_models import VOICE_STUDIO_TIMEOUT
from friendbot.music_ui import MusicTTSProtocol
from friendbot.tts_presets import (
    PRESETS,
    VoiceTarget,
    guild_voice_client,
    resolve_voice,
)
from friendbot.voice_filters import VOICE_FILTERS


class QuickSpeakModal(discord.ui.Modal, title="Speak in Voice"):
    line: discord.ui.TextInput[QuickSpeakModal] = discord.ui.TextInput(
        label="What should Capyslop say?",
        placeholder="Wait mate—no way!",
        style=discord.TextStyle.paragraph,
        max_length=400,
    )

    def __init__(self, tts: MusicTTSProtocol, guild: discord.Guild) -> None:
        super().__init__(timeout=180.0)
        self.tts = tts
        self.guild = guild

    async def _ensure_connected_vc(
        self, interaction: discord.Interaction
    ) -> discord.VoiceClient | None:
        vc = guild_voice_client(self.guild)
        if vc is not None and vc.is_connected():
            return vc
        vstate = getattr(interaction.user, "voice", None)
        ch = getattr(vstate, "channel", None)
        if ch is None:
            with contextlib.suppress(discord.HTTPException):
                await interaction.followup.send(
                    "Join a voice channel first!", ephemeral=True
                )
            return None
        vc = await self.tts._connect_channel(self.guild, cast(VoiceTarget, ch))
        if vc is None:
            with contextlib.suppress(discord.HTTPException):
                await interaction.followup.send(
                    "Could not join your voice channel.", ephemeral=True
                )
        return vc

    @override
    async def on_submit(self, interaction: discord.Interaction) -> None:
        raw = self.line.value.strip()
        if not raw:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Type something to say!", ephemeral=True
                )
            return
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.defer(ephemeral=True)
        if await self._ensure_connected_vc(interaction) is None:
            return
        member = interaction.user
        _, voice = self.tts.voice_for(self.guild.id, member.id)
        use_super = self.tts._effective_super(self.guild.id, member.id, explicit=False)
        active_filter = self.tts.filter_for(self.guild.id, member.id)
        await self.tts.speak_now(
            self.guild,
            raw,
            voice=voice,
            use_super=use_super,
            filter_name=active_filter,
        )
        badge = " ✨ (Gemini 4 Live)" if use_super else ""
        with contextlib.suppress(discord.HTTPException):
            await interaction.followup.send(
                f"🗣️ Spoke{badge}: *{raw[:80]}*", ephemeral=True
            )

    @override
    async def on_error(
        self, interaction: discord.Interaction, error: Exception, /
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            message="⚠️ Could not speak that line — try again.",
        )


class QuickVoiceSelect(discord.ui.Select["QuickVoiceStudioView"]):
    def __init__(
        self,
        tts: MusicTTSProtocol,
        guild: discord.Guild,
        user_id: int,
        *,
        custom_id: str | None = None,
    ) -> None:
        current_label, _ = tts.voice_for(guild.id, user_id)
        options = [
            discord.SelectOption(
                label=preset.label[:100],
                value=preset.key,
                description=(
                    (
                        f"Gemini 4 Live ({preset.voice.language_code})"
                        if preset.voice.language_code
                        else "Gemini 4 Live · caricature"
                    )
                    if needs_live_delivery(preset.voice)
                    else "Local Kokoro / Gemini Live"
                )[:100],
                default=preset.label == current_label,
            )
            for preset in PRESETS[:25]
        ]
        super().__init__(
            placeholder="🎙️ Choose your voice…",
            options=options,
            row=0,
            custom_id=custom_id or discord.utils.MISSING,
        )
        self.tts = tts
        self.guild = guild
        self.user_id = user_id

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        key = self.values[0]
        found = resolve_voice(key)
        if found is not None:
            self.tts.voices[(self.guild.id, interaction.user.id)] = found
            if self.tts.store is not None:
                self.tts.store.set_voice_key(self.guild.id, interaction.user.id, key)
            _, chosen_voice = found
            if (
                can_use_super(self.guild.id)
                and needs_live_delivery(chosen_voice)
                and not self.tts.super_default_for(self.guild.id, interaction.user.id)
            ):
                self.tts.set_super_pref(
                    self.guild.id, interaction.user.id, enabled=True
                )
        view = self.view
        if view is not None:
            await view.refresh_interaction(interaction)


class QuickFilterSelect(discord.ui.Select["QuickVoiceStudioView"]):
    def __init__(
        self,
        tts: MusicTTSProtocol,
        guild: discord.Guild,
        user_id: int,
        *,
        custom_id: str | None = None,
    ) -> None:
        current_filter = tts.filter_for(guild.id, user_id)
        options = [
            discord.SelectOption(
                label="Clean (no filter)",
                value="clean",
                default=not current_filter,
            )
        ] + [
            discord.SelectOption(
                label=f"--{spec.key}",
                description=spec.label[:100],
                value=spec.key,
                default=spec.key == current_filter,
            )
            for spec in VOICE_FILTERS[:24]
        ]
        super().__init__(
            placeholder="🎛️ Choose voice filter…",
            options=options,
            row=1,
            custom_id=custom_id or discord.utils.MISSING,
        )
        self.tts = tts
        self.guild = guild
        self.user_id = user_id

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        val = "" if self.values[0] == "clean" else self.values[0]
        self.tts.set_filter_pref(self.guild.id, interaction.user.id, val)
        view = self.view
        if view is not None:
            await view.refresh_interaction(interaction)


class QuickVoiceStudioView(discord.ui.View):
    """Per-user ephemeral Voice + Filter + Gemini 4 Live studio launched from ?play."""

    def __init__(
        self, tts: MusicTTSProtocol, guild: discord.Guild, user_id: int
    ) -> None:
        super().__init__(timeout=VOICE_STUDIO_TIMEOUT)
        self.tts = tts
        self.guild = guild
        self.user_id = user_id
        self._cid = secrets.token_hex(6)
        self.sync_items()

    def render_text(self) -> str:
        label, voice = self.tts.voice_for(self.guild.id, self.user_id)
        flt = self.tts.filter_for(self.guild.id, self.user_id)
        super_allowed = can_use_super(self.guild.id)
        saved_super = self.tts.super_default_for(self.guild.id, self.user_id)
        calibrated = needs_live_delivery(voice)
        autotts_on = (self.guild.id, self.user_id) in self.tts.autotts_users
        lines = [
            "## 🎙️ Your Voice & Gemini 4 Live Studio",
            f"- **Voice:** **{label}**"
            + (" *(Gemini 4 Live calibrated)*" if calibrated else ""),
            f"- **Filter:** `{f'--{flt}' if flt else 'clean'}`",
        ]
        if super_allowed:
            if saved_super:
                super_status = "**ON ✨**"
            elif calibrated:
                super_status = "**OFF** *(voice uses Gemini 4 Live calibrated)*"
            else:
                super_status = "**OFF**"
            lines.append(f"- **Gemini 4 Live (Super):** {super_status}")
        lines.append(f"- **Auto-TTS (VC chat):** **{'ON 🎙️' if autotts_on else 'OFF'}**")
        return "\n".join(lines)

    def _add_super_button(self) -> None:
        if not can_use_super(self.guild.id):
            return
        super_on = self.tts.super_default_for(self.guild.id, self.user_id)
        btn: discord.ui.Button[QuickVoiceStudioView] = discord.ui.Button(
            label="✨ Super: ON" if super_on else "✨ Super: OFF",
            style=(
                discord.ButtonStyle.success
                if super_on
                else discord.ButtonStyle.secondary
            ),
            custom_id=f"vs:{self._cid}:super",
            row=2,
        )

        async def on_super(interaction: discord.Interaction) -> None:
            cur = self.tts.super_default_for(self.guild.id, interaction.user.id)
            self.tts.set_super_pref(self.guild.id, interaction.user.id, enabled=not cur)
            await self.refresh_interaction(interaction)

        btn.callback = on_super
        self.add_item(btn)

    async def _toggle_autotts(self, interaction: discord.Interaction) -> None:
        key = (self.guild.id, interaction.user.id)
        if key in self.tts.autotts_users:
            self.tts.autotts_users.pop(key, None)
            await self.refresh_interaction(interaction)
            return
        vstate = getattr(interaction.user, "voice", None)
        ch = getattr(vstate, "channel", None)
        if ch is None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Join a voice channel first to enable Auto-TTS!",
                    ephemeral=True,
                )
            return
        if not interaction.response.is_done():
            try:
                await interaction.response.defer()
            except (discord.NotFound, discord.HTTPException):
                return
        vc = await self.tts._connect_channel(self.guild, cast(VoiceTarget, ch))
        if vc is None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.followup.send(
                    "Could not join your voice channel right now.",
                    ephemeral=True,
                )
            return
        self.tts._ensure_worker(self.guild)
        use_super = self.tts._effective_super(
            self.guild.id, interaction.user.id, explicit=False
        )
        self.tts.autotts_users[key] = use_super
        await self.refresh_interaction(interaction)

    def _add_autotts_and_speak_buttons(self) -> None:
        autotts_on = (self.guild.id, self.user_id) in self.tts.autotts_users
        auto_btn: discord.ui.Button[QuickVoiceStudioView] = discord.ui.Button(
            label="🎙️ Auto-TTS: ON" if autotts_on else "🎙️ Auto-TTS: OFF",
            style=(
                discord.ButtonStyle.primary
                if autotts_on
                else discord.ButtonStyle.secondary
            ),
            custom_id=f"vs:{self._cid}:autotts",
            row=2,
        )
        auto_btn.callback = self._toggle_autotts
        self.add_item(auto_btn)

        speak_btn: discord.ui.Button[QuickVoiceStudioView] = discord.ui.Button(
            label="🗣️ Speak",
            style=discord.ButtonStyle.primary,
            custom_id=f"vs:{self._cid}:speak",
            row=2,
        )

        async def on_speak(interaction: discord.Interaction) -> None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_modal(
                    QuickSpeakModal(self.tts, self.guild)
                )

        speak_btn.callback = on_speak
        self.add_item(speak_btn)

    def sync_items(self) -> None:
        self.clear_items()
        self.add_item(
            QuickVoiceSelect(
                self.tts,
                self.guild,
                self.user_id,
                custom_id=f"vs:{self._cid}:voice",
            )
        )
        self.add_item(
            QuickFilterSelect(
                self.tts,
                self.guild,
                self.user_id,
                custom_id=f"vs:{self._cid}:filter",
            )
        )
        self._add_super_button()
        self._add_autotts_and_speak_buttons()

    async def refresh_interaction(self, interaction: discord.Interaction) -> None:
        self.user_id = interaction.user.id
        self.sync_items()
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            if interaction.response.is_done():
                await interaction.edit_original_response(
                    content=self.render_text(), view=self
                )
            else:
                await interaction.response.edit_message(
                    content=self.render_text(), view=self
                )

    @override
    async def on_error(
        self,
        interaction: discord.Interaction,
        error: Exception,
        item: discord.ui.Item[QuickVoiceStudioView],
        /,
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            item,
            message="⚠️ That voice studio control hit a snag — try again.",
        )

    @override
    async def on_timeout(self) -> None:
        await ui.expire_view(self)
