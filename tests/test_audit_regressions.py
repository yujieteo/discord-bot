import asyncio
import unittest
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import discord

from friendbot import karaoke
from friendbot.limits import TEXACKERS
from friendbot.music import (
    Music,
    MusicPlayerView,
    QuickVoiceStudioView,
    Track,
)
from friendbot.tts import TTS, resolve_voice
from friendbot.voice_mixer import GuildAudioHub


def _fake_not_found() -> discord.NotFound:
    resp = SimpleNamespace(status=404, reason="Not Found")
    return discord.NotFound(
        cast(Any, resp), {"code": 10062, "message": "Unknown interaction"}
    )


def _make_guild(guild_id: int = TEXACKERS) -> discord.Guild:
    return cast(
        discord.Guild,
        SimpleNamespace(
            id=guild_id,
            name="TeXackers",
            voice_client=None,
            me=SimpleNamespace(id=999),
        ),
    )


class ControllerViewRegressionTests(unittest.IsolatedAsyncioTestCase):
    async def test_music_player_view_preserves_custom_ids_across_sync(self) -> None:
        hub = GuildAudioHub()
        tts = TTS(MagicMock(), hub=hub)
        music = Music(tts, hub)
        guild = _make_guild()
        state = music._state(guild.id)
        state.queue.append(
            Track(
                title="Song A",
                webpage_url="https://example.com/a",
                stream_url="https://example.com/a.opus",
                duration=120,
                requester="alice",
            )
        )
        view = MusicPlayerView(music, guild)
        ids_before = [
            getattr(child, "custom_id", None)
            for child in view.children
            if getattr(child, "custom_id", None) is not None
        ]
        view.sync_items()
        ids_after = [
            getattr(child, "custom_id", None)
            for child in view.children
            if getattr(child, "custom_id", None) is not None
        ]
        assert ids_before == ids_after
        assert len(set(ids_after)) == len(ids_after)

    async def test_edit_controller_interaction_falls_back_on_unknown_interaction(
        self,
    ) -> None:
        hub = GuildAudioHub()
        tts = TTS(MagicMock(), hub=hub)
        music = Music(tts, hub)
        guild = _make_guild()
        state = music._state(guild.id)
        msg = MagicMock()
        msg.edit = AsyncMock()
        state.controller_msg = msg
        state.controller_view = MusicPlayerView(music, guild)

        interaction = MagicMock()
        interaction.response.is_done.return_value = False
        interaction.response.edit_message = AsyncMock(side_effect=_fake_not_found())

        await music.edit_controller_interaction(interaction, guild)
        msg.edit.assert_awaited_once()

    async def test_karaoke_control_view_preserves_custom_ids_and_falls_back(
        self,
    ) -> None:
        hub = GuildAudioHub()
        tts = TTS(MagicMock(), hub=hub)
        cog = karaoke.Karaoke(tts, hub)
        guild = _make_guild()

        view = karaoke.KaraokeControlView(cog, guild)
        ids_before = [getattr(c, "custom_id", None) for c in view.children]
        view.sync_items()
        ids_after = [getattr(c, "custom_id", None) for c in view.children]
        assert ids_before == ids_after
        assert len(set(ids_after)) == len(ids_after)

        analysis = SimpleNamespace(duration_sec=180.0, lines=[], backend="test")
        state = karaoke.GuildKaraokeState(
            guild_id=guild.id,
            track_id="t1",
            title="Test Song",
            analysis=cast(Any, analysis),
            done_event=asyncio.Event(),
        )
        msg = MagicMock()
        msg.edit = AsyncMock()
        state.controller_msg = msg
        state.controller_view = view
        cog.sessions[guild.id] = state

        interaction = MagicMock()
        interaction.response.is_done.return_value = False
        interaction.response.edit_message = AsyncMock(side_effect=_fake_not_found())

        await cog.refresh_controller_interaction(interaction, guild)
        msg.edit.assert_awaited_once()

    async def test_quick_voice_studio_consistent_super_and_autotts_feedback(
        self,
    ) -> None:
        hub = GuildAudioHub()
        gemini = MagicMock()
        gemini.available.return_value = True
        tts = TTS(MagicMock(), gemini=gemini, hub=hub)
        guild = _make_guild()
        uid = 42
        brit = resolve_voice("brit")
        assert brit is not None
        tts.voices[(guild.id, uid)] = brit
        tts.set_super_pref(guild.id, uid, enabled=False)

        studio = QuickVoiceStudioView(tts, guild, uid)
        text = studio.render_text()
        assert "OFF" in text and "calibrated" in text.casefold()

        # Clicking Auto-TTS while not in VC gives ephemeral feedback
        auto_btn = next(
            c
            for c in studio.children
            if isinstance(c, discord.ui.Button)
            and c.label is not None
            and "Auto-TTS" in c.label
        )
        interaction = MagicMock()
        interaction.user = SimpleNamespace(id=uid, voice=None)
        interaction.response.is_done.return_value = False
        interaction.response.send_message = AsyncMock()
        interaction.response.edit_message = AsyncMock()

        await auto_btn.callback(interaction)
        interaction.response.send_message.assert_awaited_once()
        assert interaction.response.send_message.await_args.kwargs.get("ephemeral")
