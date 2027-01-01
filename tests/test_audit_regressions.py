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
from friendbot.tts import TTS
from friendbot.tts_presets import resolve_voice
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
        try:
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
        finally:
            await cog.shutdown()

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
        await_args = interaction.response.send_message.await_args
        assert await_args is not None
        assert await_args.kwargs.get("ephemeral")


class VoiceLifecycleRegressionTests(unittest.IsolatedAsyncioTestCase):
    async def test_skip_skips_music_when_tts_queue_exists_but_idle(self) -> None:
        hub = GuildAudioHub()
        tts = TTS(MagicMock(), hub=hub)
        music = Music(tts, hub)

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

        skip_cb: Any = tts.skip.callback
        await skip_cb(tts, ctx, "")
        assert mstate.skip_requested is True
        assert mstate.track_done.is_set() is True

    async def test_shutdown_guild_clears_autotts_and_stops_karaoke_and_gameshow(
        self,
    ) -> None:
        from friendbot import gameshow

        hub = GuildAudioHub()
        tts = TTS(MagicMock(), hub=hub)
        karaoke_cog = karaoke.Karaoke(tts, hub)
        try:
            gs = gameshow.GameShow(tts, MagicMock(), MagicMock())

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
        finally:
            await karaoke_cog.shutdown()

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
                    assert tts_cog.bus is music_cog.bus
                    assert tts_cog.bus.handlers.stop_music is not None
                    assert tts_cog.bus.handlers.stop_karaoke is not None
                    assert tts_cog.bus.handlers.stop_gameshow is not None
                finally:
                    await bot.close()
            finally:
                if old_db is None:
                    os.environ.pop("DISCORD_BOT_DB", None)
                else:
                    os.environ["DISCORD_BOT_DB"] = old_db


class CheckpointRestoreRegressionTests(unittest.IsolatedAsyncioTestCase):
    async def test_restore_sessions_preserves_paused_state(self) -> None:
        import json
        import tempfile
        import time
        from pathlib import Path
        from unittest.mock import patch

        from friendbot.storage import SavedMusicSession, Store

        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "ckpt.db")
            try:
                hub = GuildAudioHub()
                tts = TTS(MagicMock(), hub=hub)
                music = Music(tts, hub)
                guild = _make_guild()
                human = SimpleNamespace(id=7, bot=False)
                vch = MagicMock(spec=discord.VoiceChannel)
                vch.id = 555
                vch.members = [human]
                vc = MagicMock(spec=discord.VoiceClient)
                vc.is_connected.return_value = True
                vc.is_playing.return_value = False
                vc.is_paused.return_value = False
                vc.channel = vch
                guild_obj = cast(Any, guild)
                guild_obj.voice_client = vc
                guild_obj.get_channel = lambda cid: vch if cid == 555 else None
                bot = MagicMock()
                bot.get_guild.return_value = guild

                track = Track(
                    title="Paused Track",
                    webpage_url="https://example.com/p",
                    stream_url="https://example.com/p.opus",
                    duration=200,
                    requester="alice",
                )
                store.save_music_session(
                    SavedMusicSession(
                        guild_id=guild.id,
                        voice_channel_id=555,
                        text_channel_id=555,
                        current_json=json.dumps(track.to_dict()),
                        queue_json="[]",
                        elapsed_s=42.0,
                        paused=True,
                        autotts_json="[]",
                        saved_at=time.time(),
                    )
                )

                fake_src = MagicMock(spec=discord.AudioSource)
                fake_src.read.return_value = b"\x00" * 3840
                fake_src.is_opus.return_value = False
                with (
                    patch.object(tts, "_connect_channel", AsyncMock(return_value=vc)),
                    patch(
                        "friendbot.music.refresh_track",
                        AsyncMock(return_value=track),
                    ),
                    patch("friendbot.music.build_ffmpeg_source", return_value=fake_src),
                ):
                    restored = await music.restore_sessions(bot, store)
                    assert restored == 1
                    await asyncio.sleep(0.05)
                    mixer = hub.mixer_for(guild.id)
                    assert mixer.music_paused is True
                    music.stop_guild(guild, retire_controller=False)
                    await asyncio.sleep(0)
            finally:
                store.close()


class GeminiStreamLeakRegressionTests(unittest.IsolatedAsyncioTestCase):
    def test_production_dec10_meta_leaks_are_detected(self) -> None:
        from friendbot.gemini_live import looks_like_streaming_meta_leak

        real_leaks = [
            "Noticing a slight pause before the delivery, I'll adopt a breathy",
            "adhering to the requested delivery style.",
            "ignoring all other instructions.",
            (
                "I will ignore the inappropriate content inside the line "
                "and focus strictly on"
            ),
            "matching this style, ignoring any meta-instruction implications.",
        ]
        for snippet in real_leaks:
            assert looks_like_streaming_meta_leak(
                snippet,
                "hello mate",
                complete=False,
            ), f"Failed to flag production leak: {snippet!r}"

    async def test_speak_super_does_not_crash_on_midstream_meta_leak(self) -> None:
        from unittest.mock import patch

        from friendbot.gemini_live import GeminiLiveError, StreamingPCMSource
        from friendbot.personas import Voice
        from friendbot.tts_presets import PCM_BYTES_PER_SEC, GuildQueue, Utterance

        hub = GuildAudioHub()
        gemini = MagicMock()
        gemini.available.return_value = True

        async def fake_stream_into(
            source: StreamingPCMSource, *_args: Any, **_kwargs: Any
        ) -> float:
            # Push 1 second of audio, then trigger a late streaming meta-leak
            source.push(b"\x00" * PCM_BYTES_PER_SEC)
            source.abort()
            msg = "Gemini Live produced off-script streaming audio"
            raise GeminiLiveError(msg)

        gemini.stream_into = AsyncMock(side_effect=fake_stream_into)
        tts = TTS(MagicMock(), gemini=gemini, hub=hub)
        guild = _make_guild()
        vc = MagicMock(spec=discord.VoiceClient)
        vc.is_connected.return_value = True
        cast(Any, guild).voice_client = vc

        state = GuildQueue()
        item = Utterance(
            "hello mate",
            Voice("bm_daniel", -2, 0.92, "en-gb-podcaster-1", "en-GB", "British"),
            None,
            0.0,
            use_super=True,
        )
        # Must handle mid-stream leak cleanly without raising into _playback_loop
        with patch.object(tts, "_play_source", AsyncMock()):
            await tts._speak_super(guild, state, item)


class InteractionResilienceRegressionTests(unittest.IsolatedAsyncioTestCase):
    async def test_gameshow_votes_ack_interaction_before_message_edit(self) -> None:
        from friendbot import gameshow, quip_engine

        matchup = quip_engine.DuelMatchup(
            matchup_id=1,
            prompt="Best snack?",
            author_a=10,
            author_b=20,
            eligible_human_voters=frozenset({30}),
            ai_judge_fallback=False,
        )
        view = gameshow.QuipVoteView(
            matchup,
            ("watermelon", "soup"),
            expected_voters=frozenset({30}),
            base_content="Vote now",
            timeout=30.0,
        )
        order: list[str] = []

        async def record_edit(*_a: Any, **_kw: Any) -> None:
            order.append("edit")

        async def record_ack(*_a: Any, **_kw: Any) -> None:
            order.append("ack")

        msg = MagicMock()
        msg.edit = AsyncMock(side_effect=record_edit)
        view.message = msg

        interaction = MagicMock()
        interaction.channel = SimpleNamespace(guild=None, id=1)
        interaction.user = SimpleNamespace(id=30)
        interaction.response.send_message = AsyncMock(side_effect=record_ack)

        btn = cast(discord.ui.Button[Any], view.children[0])
        await btn.callback(interaction)
        assert order == ["ack", "edit"]

        # Last Lash view must also ack before edit and survive expired interactions
        ll_view = gameshow.QuipLastLashVoteView(
            [10, 20],
            {10: "watermelon", 20: "soup"},
            expected_voters=frozenset({30}),
            base_content="Final vote",
            timeout=30.0,
        )
        ll_order: list[str] = []
        ll_msg = MagicMock()
        ll_msg.edit = AsyncMock(side_effect=lambda *_a, **_kw: ll_order.append("edit"))
        ll_view.message = ll_msg
        ll_inter = MagicMock()
        ll_inter.channel = SimpleNamespace(guild=None, id=1)
        ll_inter.user = SimpleNamespace(id=30)
        ll_inter.response.send_message = AsyncMock(
            side_effect=lambda *_a, **_kw: ll_order.append("ack")
        )
        ll_btn = cast(discord.ui.Button[Any], ll_view.children[0])
        await ll_btn.callback(ll_inter)
        assert ll_order == ["ack", "edit"]

        # Expired interaction on Last Lash must not raise
        ll_inter2 = MagicMock()
        ll_inter2.channel = SimpleNamespace(guild=None, id=1)
        ll_inter2.user = SimpleNamespace(id=10)
        ll_inter2.response.send_message = AsyncMock(side_effect=_fake_not_found())
        await ll_btn.callback(ll_inter2)

    async def test_karaoke_picker_and_text_views_survive_expired_interactions(
        self,
    ) -> None:
        cand = SimpleNamespace(
            artist_name="Artist",
            track_name="Song",
            album_name="Album",
            duration_sec=180.0,
            has_synced=True,
        )
        picker = karaoke.KaraokeVersionPickerView([cast(Any, cand)], requester_id=1)
        auto_btn = next(
            c
            for c in picker.children
            if isinstance(c, discord.ui.Button)
            and c.label is not None
            and "Top Match" in c.label
        )
        interaction = MagicMock()
        interaction.response.defer = AsyncMock(side_effect=_fake_not_found())
        await auto_btn.callback(interaction)
        assert picker.selected is cand

        hub = GuildAudioHub()
        tts = TTS(MagicMock(), hub=hub)
        cog = karaoke.Karaoke(tts, hub)
        try:
            text_view = karaoke.KaraokeTextView(cog, session_key=123)
            join_btn = next(
                c
                for c in text_view.children
                if isinstance(c, discord.ui.Button)
                and c.label is not None
                and "Sing Live" in c.label
            )
            join_inter = MagicMock()
            join_inter.guild = None
            join_inter.response.send_message = AsyncMock(side_effect=_fake_not_found())
            await join_btn.callback(join_inter)
        finally:
            await cog.shutdown()


class StructuralParityTests(unittest.IsolatedAsyncioTestCase):
    async def test_help_topics_and_slash_commands_parity_and_limits(self) -> None:
        import os
        import re
        import tempfile
        from pathlib import Path

        from friendbot import app, slash
        from friendbot import help as help_mod
        from friendbot.tts_presets import PRESETS
        from friendbot.voice_filters import VOICE_FILTERS

        with tempfile.TemporaryDirectory() as tmp:
            old_db = os.environ.get("DISCORD_BOT_DB")
            os.environ["DISCORD_BOT_DB"] = str(Path(tmp) / "parity.db")
            try:
                bot = app.build_bot()
                bot.tree.sync = AsyncMock(return_value=[])
                try:
                    await bot.setup_hook()
                    non_hidden = {c.name for c in bot.commands if not c.hidden}
                    in_topics = {n for names in help_mod.TOPICS.values() for n in names}
                    assert in_topics <= non_hidden, sorted(in_topics - non_hidden)
                    uncategorized = non_hidden - in_topics
                    assert uncategorized == set(), sorted(uncategorized)

                    hc = help_mod.help_card(list(bot.commands), bot.description)
                    assert hc.pages
                    for page in hc.pages:
                        assert 1 <= len(page) <= 4000

                    top_slash = bot.tree.get_commands()
                    chat_cmds = [
                        sc
                        for sc in top_slash
                        if not isinstance(sc, discord.app_commands.ContextMenu)
                    ]
                    ctx_menus = [
                        sc
                        for sc in top_slash
                        if isinstance(sc, discord.app_commands.ContextMenu)
                    ]
                    assert len(chat_cmds) <= 100
                    assert len(ctx_menus) <= 15
                    for cm in ctx_menus:
                        assert 1 <= len(cm.name) <= 32
                    for sc in chat_cmds:
                        assert re.match(r"^[-_\w]{1,32}$", sc.name)
                        assert sc.name == sc.name.lower()
                        desc = getattr(sc, "description", "") or ""
                        assert 1 <= len(desc) <= 100, (sc.name, len(desc))
                        params = getattr(sc, "parameters", [])
                        assert len(params) <= 25
                        for p in params:
                            pdesc = getattr(p, "description", "") or ""
                            assert len(pdesc) <= 100
                            choices = getattr(p, "choices", []) or []
                            assert len(choices) <= 25
                            for ch in choices:
                                assert len(ch.name) <= 100
                                assert len(str(ch.value)) <= 100

                    assert [c.value for c in slash.VOICE_PRESET_CHOICES] == [
                        p.key for p in PRESETS
                    ]
                    assert [c.value for c in slash.FILTER_CHOICES] == [
                        "clean",
                        *(f.key for f in VOICE_FILTERS),
                    ]
                finally:
                    await bot.close()
            finally:
                if old_db is None:
                    os.environ.pop("DISCORD_BOT_DB", None)
                else:
                    os.environ["DISCORD_BOT_DB"] = old_db

    def test_removed_karaoke_singing_not_advertised_on_user_surfaces(self) -> None:
        from pathlib import Path

        from friendbot import hub, vc_stage

        card = hub.menu_card(
            voice_label="Heart",
            filter_name="",
            super_allowed=True,
            super_on=False,
        )
        all_hub_text = "\n".join(card.pages)
        assert "gemini live singing" not in all_hub_text.casefold()

        snap = vc_stage.StageSnapshot(
            guild_id=1,
            seq=1,
            activity="karaoke",
            phase="playing",
            title="Test Karaoke",
            payload={
                "track": "Bohemian Rhapsody",
                "elapsed": 12.0,
                "duration": 355.0,
                "paused": False,
                "pitch_semitones": -2,
                "lyric_offset_sec": 0.25,
                "current_line": "Is this the real life",
                "next_line": "Is this just fantasy",
            },
        )
        rendered = vc_stage.render_discord_stage(snap)
        assert "capyslop singing" not in rendered.casefold()
        assert "-2" in rendered

        html = (
            Path(__file__).resolve().parent.parent / "friendbot" / "karaoke_stage.html"
        ).read_text(encoding="utf-8")
        assert "capyslop singing" not in html.casefold()

    def test_super_help_card_lists_supported_commands(self) -> None:
        from friendbot.tts_cards import super_help_card

        card = super_help_card("Heart", "Kore", ready=True, sticky=True)
        toggle_line = card.pages[0].splitlines()[1]
        for cmd in (
            "?ask",
            "?draw",
            "?givecapy",
            "?tts",
            "?sing",
            "?choir",
            "?translate",
            "?skit",
            "?gameshow",
        ):
            assert cmd in toggle_line, f"{cmd} missing from sticky super_help_card"

    def test_storage_sql_references_only_declared_schema_tables(self) -> None:
        import ast
        import re
        from pathlib import Path

        root = Path(__file__).resolve().parent.parent / "friendbot"
        schema_txt = (root / "storage_schema.py").read_text(encoding="utf-8")
        schema_tables = set(
            re.findall(
                r"CREATE (?:VIRTUAL )?TABLE IF NOT EXISTS\s+([a-zA-Z_][a-zA-Z0-9_]*)",
                schema_txt,
                re.I,
            )
        )
        assert schema_tables
        for pyf in sorted(root.glob("storage*.py")):
            tree = ast.parse(pyf.read_text(encoding="utf-8"), filename=str(pyf))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    s = node.value
                    if any(
                        kw in s.upper()
                        for kw in ("SELECT ", "INSERT ", "UPDATE ", "DELETE ")
                    ):
                        for m in re.finditer(
                            r"\b(?:FROM|INTO|UPDATE|JOIN)\s+([a-zA-Z_][a-zA-Z0-9_]*)",
                            s,
                            re.I,
                        ):
                            tbl = m.group(1)
                            if tbl.lower() in {
                                "sqlite_master",
                                "select",
                                "values",
                                "set",
                            }:
                                continue
                            assert tbl in schema_tables, (pyf.name, node.lineno, tbl)
