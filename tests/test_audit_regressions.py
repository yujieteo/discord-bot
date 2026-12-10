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


class VoiceLifecycleRegressionTests(unittest.IsolatedAsyncioTestCase):
    async def test_skip_skips_music_when_tts_queue_exists_but_idle(self) -> None:
        hub = GuildAudioHub()
        tts = TTS(MagicMock(), hub=hub)
        music = Music(tts, hub)
        tts.music_skip = music.skip_track

        guild = _make_guild()
        # Simulate prior TTS usage: queue state exists, but nothing is speaking
        tts._queue(guild.id)

        mstate = music._state(guild.id)
        mstate.current = Track(
            title="Active Song",
            webpage_url="https://example.com/song",
            stream_url="https://example.com/song.opus",
            duration=180,
            requester="alice",
        )
        mstate.track_done = asyncio.Event()

        ctx = MagicMock()
        ctx.guild = guild
        ctx.invoked_with = "skip"
        ctx.message = MagicMock()
        ctx.message.add_reaction = AsyncMock()
        ctx.send = AsyncMock()
        ctx.reply = AsyncMock()

        await tts.skip.callback(tts, ctx, "")
        assert mstate.skip_requested is True
        assert mstate.track_done.is_set() is True

    async def test_shutdown_guild_clears_autotts_and_stops_karaoke_and_gameshow(
        self,
    ) -> None:
        from friendbot import gameshow

        hub = GuildAudioHub()
        tts = TTS(MagicMock(), hub=hub)
        karaoke_cog = karaoke.Karaoke(tts, hub)
        gs = gameshow.GameShow(tts, MagicMock(), MagicMock())
        tts.karaoke_stop = karaoke_cog.stop_guild
        tts.gameshow_stop = gs.stop_guild

        guild = _make_guild()
        tts.autotts_users[(guild.id, 101)] = True
        tts.autotts_users[(999999, 101)] = True  # other guild must stay untouched

        analysis = SimpleNamespace(duration_sec=120.0, lines=[], backend="test")
        karaoke_cog.sessions[guild.id] = karaoke.GuildKaraokeState(
            guild_id=guild.id,
            track_id="k1",
            title="Karaoke Track",
            analysis=cast(Any, analysis),
            done_event=asyncio.Event(),
        )
        gs_task = asyncio.create_task(asyncio.sleep(60))
        gs.active[guild.id] = gs_task

        await tts._shutdown_guild(guild, disconnect=False)
        await asyncio.sleep(0)

        assert (guild.id, 101) not in tts.autotts_users
        assert (999999, 101) in tts.autotts_users
        assert guild.id not in karaoke_cog.sessions
        assert guild.id not in gs.active
        assert gs_task.cancelled()

    async def test_app_wires_vc_stop_hooks_and_mutual_exclusion(self) -> None:
        import os
        import tempfile
        from pathlib import Path

        from friendbot import app

        with tempfile.TemporaryDirectory() as tmp:
            old_db = os.environ.get("DISCORD_BOT_DB")
            os.environ["DISCORD_BOT_DB"] = str(Path(tmp) / "hook_test.db")
            try:
                bot = app.build_bot()
                bot.tree.sync = AsyncMock(return_value=[])
                try:
                    await bot.setup_hook()
                    tts_cog = cast(TTS, bot.get_cog("TTS"))
                    music_cog = cast(Music, bot.get_cog("Music"))
                    assert tts_cog.karaoke_stop is not None
                    assert tts_cog.gameshow_stop is not None
                    assert music_cog.karaoke_stop is not None
                finally:
                    await bot.close()
            finally:
                if old_db is None:
                    os.environ.pop("DISCORD_BOT_DB", None)
                else:
                    os.environ["DISCORD_BOT_DB"] = old_db
