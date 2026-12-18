import asyncio
import json
import random
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import discord
from discord.ext import commands

from friendbot import gameshow, sfx, skit, voice_filters
from friendbot.ask import Ask
from friendbot.capy import Capy
from friendbot.gemini_live import (
    DEFAULT_CHOIR_STYLE,
    GeminiQuotaError,
    extract_style_cue,
    looks_like_meta_leak,
)
from friendbot.limits import GENERAL_VOICE, TEXACKERS
from friendbot.music import (
    MUSIC_LOUDNORM_FILTER,
    Music,
    MusicError,
    Track,
    format_duration,
    format_progress_bar,
    parse_ytdlp_json,
    pick_playable_search_url,
    sanitize_query,
)
from friendbot.speech import Clip
from friendbot.storage import Store
from friendbot.tts import TTS, parse_super_command, resolve_targets
from friendbot.voice_mixer import FRAME_BYTES, SILENCE_FRAME, GuildAudioHub, VoiceMixer
from tests.test_super import make_ctx
from tests.test_tts import FakeVoiceClient, make_sine_wav


class FakeFrameSource(discord.AudioSource):
    def __init__(self, frames: list[bytes]) -> None:
        self._frames = list(frames)
        self.cleaned = False

    def read(self) -> bytes:
        return self._frames.pop(0) if self._frames else b""

    def is_opus(self) -> bool:
        return False

    def cleanup(self) -> None:
        self.cleaned = True


class VoiceFilterAndSfxTests(unittest.IsolatedAsyncioTestCase):
    def test_parse_voice_flags_and_aliases(self) -> None:
        p1 = voice_filters.parse_voice_flags("--megaphone --note hello everyone")
        assert p1.filter_name == "megaphone"
        assert p1.mode == "note"
        assert p1.text == "hello everyone"

        p2 = voice_filters.parse_voice_flags("--radio --both --super (excited) hi")
        assert p2.filter_name == "walkie"
        assert p2.mode == "both"
        assert p2.force_super is True
        assert p2.text == "(excited) hi"

        p3 = voice_filters.parse_voice_flags("--filter cave hello --vc")
        assert p3.filter_name == "cavern"
        assert p3.mode == "vc"
        assert p3.text == "hello"

        p4 = voice_filters.parse_voice_flags("--unknown-flag keep me")
        assert p4.filter_name == ""
        assert p4.text == "--unknown-flag keep me"

    def test_all_filters_have_valid_chains(self) -> None:
        for flt in voice_filters.VOICE_FILTERS:
            assert voice_filters.build_filter_chain(flt.key, 24000)
            assert voice_filters.build_filter_chain(flt.key, 48000)

    async def test_ffmpeg_filter_wav_roundtrip(self) -> None:
        if shutil.which("ffmpeg") is None:
            self.skipTest("ffmpeg not installed")
        wav = make_sine_wav(8000, seconds=0.2, rate=24000)
        for name in ("megaphone", "cavern", "chipmunk", "choir"):
            out = await voice_filters.apply_filter_wav(wav, name)
            assert out.startswith(b"RIFF")
            assert len(out) > 44

    def test_choir_style_cue_extraction_and_meta_leak_guard(self) -> None:
        style, lyrics = extract_style_cue(
            "(sea shanty) A pirate's life for me yohoho",
            default=DEFAULT_CHOIR_STYLE,
        )
        assert style == "sea shanty"
        assert lyrics == "A pirate's life for me yohoho"
        assert looks_like_meta_leak(
            "Tuning vocal output to the requested sea shanty arrangement.",
            "A pirate's life for me yohoho",
        )
        assert not looks_like_meta_leak(
            "🎵 A pirate's life for me yo ho ho 🎵",
            "A pirate's life for me yohoho",
        )

    def test_sfx_clips_are_valid_aligned_pcm(self) -> None:
        for fn in (
            sfx.intro_fanfare,
            sfx.correct_chime,
            sfx.wrong_buzzer,
            sfx.tick_tock,
            sfx.drumroll,
            sfx.victory_fanfare,
        ):
            pcm = fn()
            assert len(pcm) >= FRAME_BYTES
            assert len(pcm) % FRAME_BYTES == 0


class VoiceMixerTests(unittest.TestCase):
    def test_mixer_ducks_music_under_speech_and_supports_pause(self) -> None:
        mixer = VoiceMixer()
        music_frame = (b"\x00\x20") * (FRAME_BYTES // 2)
        speech_frame = (b"\x00\x10") * (FRAME_BYTES // 2)
        music_done: list[bool] = []
        speech_done: list[bool] = []

        mixer.set_music(
            FakeFrameSource([music_frame, music_frame, music_frame]),
            on_done=lambda: music_done.append(True),
        )
        # Music alone plays scaled
        f1 = mixer.read()
        assert len(f1) == FRAME_BYTES
        assert f1 != SILENCE_FRAME

        # Pause holds silence without ending music
        assert mixer.toggle_music_pause() is True
        assert mixer.read() == SILENCE_FRAME
        assert music_done == []

        # Speech plays even while music is paused
        mixer.set_speech(
            FakeFrameSource([speech_frame]),
            on_done=lambda: speech_done.append(True),
        )
        assert mixer.read() == speech_frame

        # Resume music and play another speech frame -> ducked mix!
        assert mixer.toggle_music_pause() is False
        mixer.set_speech(FakeFrameSource([speech_frame]))
        mixed = mixer.read()
        assert len(mixed) == FRAME_BYTES
        assert mixed != music_frame
        assert mixed != speech_frame

        # Drain remaining frames -> on_done fires
        _ = mixer.read()
        _ = mixer.read()
        assert music_done == [True]
        assert mixer.read() == b""

    def test_hub_on_after_does_not_skip_newly_queued_music_or_speech(self) -> None:
        hub = GuildAudioHub()
        frame = (b"\x00\x15") * (FRAME_BYTES // 2)
        started_calls: list[object] = []

        class RacingVC:
            def __init__(self) -> None:
                self._playing = False
                self.last_after: object = None

            def is_connected(self) -> bool:
                return True

            def is_playing(self) -> bool:
                return self._playing

            def is_paused(self) -> bool:
                return False

            def play(
                self, source: object, *, after: object = None, **_kw: object
            ) -> None:
                started_calls.append(source)
                self._playing = True
                self.last_after = after

        vc = RacingVC()
        mixer = hub.mixer_for(TEXACKERS)
        mixer.set_speech(FakeFrameSource([frame]))
        hub.ensure_playing(TEXACKERS, cast(discord.VoiceClient, vc))
        assert len(started_calls) == 1

        # Simulate old AudioPlayer finishing while a brand-new song just attached
        old_after = vc.last_after
        assert callable(old_after)
        vc._playing = False
        done_flag: list[bool] = []
        mixer.set_music(
            FakeFrameSource([frame]), on_done=lambda: done_flag.append(True)
        )
        old_after(None)

        # Old on_after MUST NOT stop the new song — it restarts playback instead!
        assert done_flag == []
        assert mixer.has_music is True
        assert len(started_calls) == 2

        # Grace period keeps mixer alive across brief back-to-back clip gaps
        grace_mixer = VoiceMixer(idle_grace_frames=2)
        grace_mixer.set_speech(FakeFrameSource([frame]))
        assert grace_mixer.read() == frame
        assert grace_mixer.read() == SILENCE_FRAME
        assert grace_mixer.read() == SILENCE_FRAME
        assert grace_mixer.read() == b""

        # stop_music_if / stop_speech_if never clobber a different active source
        src_a = FakeFrameSource([frame])
        src_b = FakeFrameSource([frame])
        mixer.set_music(src_a)
        assert mixer.stop_music_if(src_b) is False
        assert mixer.has_music is True
        assert mixer.stop_music_if(src_a) is True
        assert mixer.has_music is False

        # Never spawns a second AudioPlayer while old _player thread is still alive
        vc._playing = False
        vc._player = SimpleNamespace(is_alive=lambda: True)  # type: ignore[attr-defined]
        before = len(started_calls)
        mixer.set_music(FakeFrameSource([frame]))
        hub.ensure_playing(TEXACKERS, cast(discord.VoiceClient, vc))
        assert len(started_calls) == before
        vc._player = SimpleNamespace(is_alive=lambda: False)  # type: ignore[attr-defined]
        hub.ensure_playing(TEXACKERS, cast(discord.VoiceClient, vc))
        assert len(started_calls) == before + 1

    def test_smooth_ducking_holds_between_clauses_and_recovers(self) -> None:
        mixer = VoiceMixer()
        music_frame = (b"\x00\x20") * (FRAME_BYTES // 2)
        speech_frame = (b"\x00\x10") * (FRAME_BYTES // 2)
        mixer.set_music(FakeFrameSource([music_frame] * 40))
        mixer.set_speech(FakeFrameSource([speech_frame] * 4))

        # Speech ducks music smoothly down to DUCK_MUSIC_VOLUME
        for _ in range(4):
            _ = mixer.read()
        assert mixer._current_music_gain <= 0.20

        # Next frame (speech finished) stays ducked during hold — no pumping!
        _ = mixer.read()
        assert mixer._current_music_gain <= 0.20

        # After hold + release frames, music smoothly returns to full volume
        for _ in range(30):
            _ = mixer.read()
        assert abs(mixer._current_music_gain - 0.86) < 1e-6
        assert mixer.has_music is True

    def test_concurrent_play_speech_serializes_without_cutting_off_reading(
        self,
    ) -> None:
        async def run() -> None:
            hub = GuildAudioHub()
            frame = (b"\x00\x10") * (FRAME_BYTES // 2)
            music_frame = (b"\x00\x20") * (FRAME_BYTES // 2)
            vc = SimpleNamespace(
                is_connected=lambda: True,
                is_playing=lambda: True,
                is_paused=lambda: False,
            )
            mixer = hub.mixer_for(TEXACKERS)
            mixer.set_music(FakeFrameSource([music_frame] * 20))

            s1 = FakeFrameSource([frame, frame])
            s2 = FakeFrameSource([frame])
            order: list[str] = []

            async def play1() -> None:
                await hub.play_speech(TEXACKERS, cast(discord.VoiceClient, vc), s1)
                order.append("first")

            async def play2() -> None:
                await hub.play_speech(TEXACKERS, cast(discord.VoiceClient, vc), s2)
                order.append("second")

            t1 = asyncio.create_task(play1())
            await asyncio.sleep(0)
            t2 = asyncio.create_task(play2())
            await asyncio.sleep(0)

            # While t1 is reading, t2 MUST NOT overwrite s1
            assert mixer._speech is s1
            # Drain s1 (2 frames + EOF) -> t1 finishes, then t2 acquires lock
            for _ in range(3):
                _ = mixer.read()
                await asyncio.sleep(0)
            await asyncio.wait_for(t1, timeout=1.0)
            await asyncio.sleep(0)
            assert mixer._speech is s2
            for _ in range(3):
                _ = mixer.read()
                await asyncio.sleep(0)
            await asyncio.wait_for(t2, timeout=1.0)
            assert order == ["first", "second"]
            # Music kept playing untouched the entire time!
            assert mixer.has_music is True

        asyncio.run(run())


class StorageAndSkitTests(unittest.TestCase):
    def test_vc_intro_crud(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            store = Store(Path(folder) / "bot.db")
            assert store.vc_intro(TEXACKERS, 42) is None
            store.set_vc_intro(
                TEXACKERS, 42, "behold the capy", use_super=True, filter_name="cavern"
            )
            saved = store.vc_intro(TEXACKERS, 42)
            assert saved is not None
            assert saved.text == "behold the capy"
            assert saved.use_super is True
            assert saved.filter_name == "cavern"
            assert store.clear_vc_intro(TEXACKERS, 42) is True
            assert store.clear_vc_intro(TEXACKERS, 42) is False
            store.close()

    def test_skit_cast_and_parser(self) -> None:
        cast_found = skit.pick_skit_cast(
            "Karen inspecting Pip's toaster", random.Random(1)
        )
        assert "karen" in cast_found
        assert "young_male" in cast_found
        lines = skit.parse_skit(
            "Karen: this toaster is 2 degrees below regulation!\n"
            "Pip: i added three extra gears so it launches toast.",
            cast_found,
        )
        assert len(lines) == 2
        assert lines[0].speaker == "Karen"
        assert lines[1].speaker == "Pip"

    def test_parse_super_command_new_modes(self) -> None:
        assert parse_super_command("?choir happy birthday") == (
            "choir",
            "happy birthday",
        )
        assert parse_super_command("?skit space ducks") == ("skit", "space ducks")
        assert parse_super_command("?intro (dramatic) hello") == (
            "intro",
            "(dramatic) hello",
        )
        assert parse_super_command("?autotts") == ("autotts", "")
        assert parse_super_command("?gameshow trivia 3") == ("gameshow", "trivia 3")
        assert parse_super_command("host quip") == ("gameshow", "quip")


class MusicParserAndCogTests(unittest.IsolatedAsyncioTestCase):
    def test_sanitize_query_and_parse_json(self) -> None:
        assert sanitize_query("never gonna give you up") == (
            "ytsearch1:never gonna give you up"
        )
        assert sanitize_query("https://youtu.be/dQw4w9WgXcQ") == (
            "https://youtu.be/dQw4w9WgXcQ"
        )
        with self.assertRaises(MusicError):
            sanitize_query("file:///etc/passwd")
        with self.assertRaises(MusicError):
            sanitize_query("http://127.0.0.1:8080/secret")
        assert format_duration(125) == "2:05"
        assert format_duration(3661) == "1:01:01"

        payload = json.dumps(
            {
                "entries": [
                    {
                        "title": "Capybara Song",
                        "webpage_url": "https://youtu.be/abc",
                        "url": "https://cdn.example/audio.webm",
                        "duration": 95,
                        "http_headers": {"User-Agent": "TestAgent"},
                    }
                ]
            }
        )
        track = parse_ytdlp_json(payload, "Alice")
        assert track.title == "Capybara Song"
        assert track.duration == 95
        assert track.http_headers == {"User-Agent": "TestAgent"}

        with self.assertRaises(MusicError):
            parse_ytdlp_json(json.dumps({"is_live": True, "url": "x"}), "Alice")
        with self.assertRaises(MusicError):
            parse_ytdlp_json(json.dumps({"duration": 25000, "url": "x"}), "Alice")

        # Smart flat-playlist picker skips livestreams and 6-hour compilations
        flat_json = json.dumps(
            {
                "entries": [
                    {"live_status": "is_live", "url": "https://youtu.be/live1"},
                    {"duration": 22000, "url": "https://youtu.be/long1"},
                    {"duration": 213, "url": "https://youtu.be/good1"},
                ]
            }
        )
        assert pick_playable_search_url(flat_json) == "https://youtu.be/good1"
        assert "1:24" in format_progress_bar(84.0, 225)
        assert "3:45" in format_progress_bar(84.0, 225)
        assert "soxr" in MUSIC_LOUDNORM_FILTER
        assert "alimiter=" not in MUSIC_LOUDNORM_FILTER

    async def test_play_overloads_game_vs_music_and_pause_queue_stop(self) -> None:
        hub = GuildAudioHub()
        worker = MagicMock()
        worker.start = AsyncMock()
        tts = TTS(worker, hub=hub)
        music = Music(tts, hub)
        tts.music_skip = music.skip_track
        tts.music_stop = music.stop_guild

        channel = SimpleNamespace(
            id=GENERAL_VOICE,
            name="General",
            guild=SimpleNamespace(id=TEXACKERS),
            members=[],
            permissions_for=lambda _m: SimpleNamespace(
                view_channel=True, connect=True, speak=True
            ),
        )
        vc = FakeVoiceClient(channel, hold_play=True)
        channel.connect = AsyncMock(return_value=vc)

        ctx = make_ctx(voice_channel=channel)
        member = MagicMock(spec=discord.Member)
        member.id = 42
        member.bot = False
        member.display_name = "Alice"
        member.voice = SimpleNamespace(channel=channel)
        ctx.author = member
        ctx.guild.voice_client = vc

        # Return a distinct mock message on each ctx.reply so we can verify retirement
        sent_msgs: list[Any] = []

        async def make_sent(*_a: object, **_kw: object) -> Any:
            m = SimpleNamespace(
                id=3000 + len(sent_msgs),
                edit=AsyncMock(),
                channel=ctx.channel,
            )
            sent_msgs.append(m)
            return m

        ctx.reply = AsyncMock(side_effect=make_sent)

        fake_track = Track(
            title="Capybara Lo-Fi",
            webpage_url="https://youtu.be/capy",
            stream_url="https://cdn.example/capy.opus",
            duration=180,
            requester="Alice",
        )
        fake_src = FakeFrameSource([(b"\x01\x00" * (FRAME_BYTES // 2))] * 10)
        with (
            patch(
                "friendbot.music.extract_track", new=AsyncMock(return_value=fake_track)
            ),
            patch("friendbot.music.build_ffmpeg_source", return_value=fake_src),
        ):
            await music.play_track(ctx, "capybara lofi")
            await asyncio.sleep(0.05)
            assert len(sent_msgs) == 1
            first_ctrl = sent_msgs[0]

            # ?queue retires previous controller so only ONE active controller exists
            await music.queue.callback(music, ctx)
            assert len(sent_msgs) == 2
            assert "Capybara Lo-Fi" in str(ctx.reply.await_args.args[0])
            first_ctrl.edit.assert_awaited()
            assert first_ctrl.edit.await_args.kwargs.get("view") is None

            # ?pause / ?resume / ?stop edit the live controller in place (0 new cards!)
            replies_before = len(sent_msgs)
            ctx.invoked_with = "pause"
            await music.pause.callback(music, ctx)
            assert hub.mixer_for(TEXACKERS).music_paused is True
            assert len(sent_msgs) == replies_before

            ctx.invoked_with = "resume"
            await music.pause.callback(music, ctx)
            assert hub.mixer_for(TEXACKERS).music_paused is False
            assert len(sent_msgs) == replies_before

            await music.stop.callback(music, ctx)
            assert hub.mixer_for(TEXACKERS).has_music is False
            assert len(sent_msgs) == replies_before

        # Verify Capy.play routes empty query -> minigame and non-empty -> music
        with tempfile.TemporaryDirectory() as folder:
            store = Store(Path(folder) / "bot.db")
            ask = Ask(rng=random.Random(1))
            bot = SimpleNamespace(get_guild=lambda _gid: None)
            capy = Capy(cast(commands.Bot, bot), store, random.Random(1), ask)
            capy.play_game = AsyncMock()  # type: ignore[method-assign]
            capy.music_play = AsyncMock()
            capy.music_menu = AsyncMock()
            # In VC, bare ?play opens the live Music & Voice controller
            await capy.play.callback(capy, ctx, query="")
            assert capy.music_menu.await_count == 1
            # Explicit `?play capy` starts the capy mini-game even in VC
            await capy.play.callback(capy, ctx, query="capy")
            assert capy.play_game.await_count == 1
            # Non-empty query plays music
            await capy.play.callback(capy, ctx, query="rick astley")
            assert capy.music_play.await_count == 1
            await ask.cog_unload()
            store.close()
        await music.cog_unload()
        await tts.cog_unload()

    async def test_frame_clock_skip_isolation_and_expired_url_retry(self) -> None:
        hub = GuildAudioHub()
        mixer = hub.mixer_for(TEXACKERS)
        frame = (b"\x01\x00") * (FRAME_BYTES // 2)

        # Exact frame-counted clock freezes across pause/resume
        mixer.set_music(FakeFrameSource([frame] * 25))
        for _ in range(10):
            _ = mixer.read()
        assert abs(mixer.music_elapsed_seconds - 0.20) < 1e-6
        mixer.set_music_paused(paused=True)
        for _ in range(10):
            _ = mixer.read()
        assert abs(mixer.music_elapsed_seconds - 0.20) < 1e-6
        mixer.set_music_paused(paused=False)
        for _ in range(5):
            _ = mixer.read()
        assert abs(mixer.music_elapsed_seconds - 0.30) < 1e-6

        # Skipping music on Music cog NEVER interrupts active TTS speech!
        worker = MagicMock()
        worker.start = AsyncMock()
        tts = TTS(worker, hub=hub)
        music = Music(tts, hub)
        speech_src = FakeFrameSource([frame] * 10)
        mixer.set_speech(speech_src)
        state = music._state(TEXACKERS)
        state.current = Track("Song", "https://youtu.be/s", "https://cdn/s", 120, "A")
        guild_stub = cast(discord.Guild, SimpleNamespace(id=TEXACKERS))
        assert music.skip_track(guild_stub) is True
        assert mixer.has_music is False
        assert mixer.has_speech is True
        mixer.stop_speech()

        # Premature FFmpeg exit (expired URL) automatically refreshes once and retries
        channel = SimpleNamespace(
            id=GENERAL_VOICE,
            name="General",
            guild=SimpleNamespace(id=TEXACKERS),
            members=[],
            permissions_for=lambda _m: SimpleNamespace(
                view_channel=True, connect=True, speak=True
            ),
        )
        vc = FakeVoiceClient(channel, hold_play=False)
        ctx = make_ctx(voice_channel=channel)
        ctx.guild.voice_client = vc

        stale_track = Track(
            title="Expired Song",
            webpage_url="https://youtu.be/expired",
            stream_url="https://cdn.example/old",
            duration=180,
            requester="Alice",
        )
        fresh_track = Track(
            title="Expired Song",
            webpage_url="https://youtu.be/expired",
            stream_url="https://cdn.example/fresh",
            duration=180,
            requester="Alice",
        )
        dead_src = FakeFrameSource([])
        dead_src._process = SimpleNamespace(returncode=1)  # type: ignore[attr-defined]
        ok_src = FakeFrameSource([frame] * 5)
        ok_src._process = SimpleNamespace(returncode=0)  # type: ignore[attr-defined]

        # Simulate instant playback draining on play_music
        def instant_play(
            _gid: int,
            _vc: discord.VoiceClient,
            src: discord.AudioSource,
            on_done: Any = None,
        ) -> None:
            mixer.set_music(src, on_done=on_done)
            while mixer.has_music:
                _ = mixer.read()

        with (
            patch.object(hub, "play_music", side_effect=instant_play),
            patch(
                "friendbot.music.build_ffmpeg_source",
                side_effect=[dead_src, ok_src],
            ) as mock_build,
            patch(
                "friendbot.music.refresh_track",
                new=AsyncMock(return_value=fresh_track),
            ) as mock_refresh,
        ):
            st = music._state(TEXACKERS)
            st.queue.append(stale_track)
            await music._play_loop(ctx.guild, st)
            assert mock_refresh.await_count == 1
            assert mock_build.call_count == 2
            assert mock_build.call_args_list[1].args[0].stream_url == (
                "https://cdn.example/fresh"
            )

        # If retry ALSO fails, failure is surfaced visibly in state.last_notice
        dead_1 = FakeFrameSource([])
        dead_1._process = SimpleNamespace(returncode=1)  # type: ignore[attr-defined]
        dead_2 = FakeFrameSource([])
        dead_2._process = SimpleNamespace(returncode=1)  # type: ignore[attr-defined]
        with (
            patch.object(hub, "play_music", side_effect=instant_play),
            patch("friendbot.music.build_ffmpeg_source", side_effect=[dead_1, dead_2]),
            patch(
                "friendbot.music.refresh_track",
                new=AsyncMock(return_value=fresh_track),
            ),
        ):
            st2 = music._state(TEXACKERS)
            st2.queue.append(stale_track)
            await music._play_loop(ctx.guild, st2)
            assert "Playback failed" in st2.last_notice

        await music.cog_unload()
        await tts.cog_unload()


class TextChatVoiceNotesIntroAutoTtsTests(unittest.IsolatedAsyncioTestCase):
    async def test_tts_sing_translate_choir_skit_in_text_chat_upload_ogg(self) -> None:
        clip_local = Clip(b"OggSlocal", 1.1, b"\x40" * 16)
        clip_super = Clip(b"OggSsuper", 1.5, b"\x60" * 16)
        worker = MagicMock()
        worker.start = AsyncMock()
        worker.synthesize_tts_ogg = AsyncMock(return_value=clip_local)
        worker.synthesize_sing_ogg = AsyncMock(return_value=clip_local)
        worker.synthesize_multi_ogg = AsyncMock(return_value=clip_local)

        gemini = MagicMock()
        gemini.available.return_value = True
        gemini.synthesize_ogg = AsyncMock(return_value=clip_super)
        gemini.synthesize_multi_ogg = AsyncMock(return_value=clip_super)
        gemini.close = AsyncMock()

        ask = Ask(rng=random.Random(1))
        ask.request = AsyncMock(  # type: ignore[method-assign]
            side_effect=[
                "こんにちはみんな",
                "Grandpa: my knees hurt.\nKaren: call the manager!",
            ]
        )
        tts = TTS(worker, gemini=gemini, ask=ask, rng=random.Random(1))

        # Not in any VC -> normal text channel automatically sends .ogg voice messages!
        ctx = make_ctx(content="?tts --megaphone hello")
        with patch("friendbot.tts.upload", new=AsyncMock()) as up_mock:
            await tts.tts.callback(tts, ctx, text="--megaphone hello")
            assert up_mock.await_count == 1
            assert (
                worker.synthesize_tts_ogg.await_args.kwargs["filter_name"]
                == "megaphone"
            )

            await tts.sing.callback(tts, ctx, text="pop la la la")
            assert up_mock.await_count == 2

            await tts.translate.callback(tts, ctx, text="japanese hello everyone")
            assert up_mock.await_count == 3
            assert "こんにちは" in worker.synthesize_tts_ogg.await_args.args[0]

            await tts.super_voice.callback(
                tts, ctx, text="?choir --cavern happy birthday"
            )
            assert up_mock.await_count == 4
            assert gemini.synthesize_ogg.await_args.kwargs["choir"] is True
            assert gemini.synthesize_ogg.await_args.kwargs["filter_name"] == "cavern"

            await tts.skit.callback(tts, ctx, topic="hot spring drama")
            assert up_mock.await_count == 5
            assert worker.synthesize_multi_ogg.await_count == 1

            # ?super ?choir quota fallback -> local singing .ogg
            gemini.synthesize_ogg = AsyncMock(side_effect=GeminiQuotaError("429"))
            await tts.super_voice.callback(tts, ctx, text="?choir fallback hymn")
            assert up_mock.await_count == 6
            assert worker.synthesize_sing_ogg.await_count == 2

        # Resolve targets matrix
        assert resolve_targets(None, "auto") == (False, True)
        dummy_vc = cast(discord.VoiceChannel, SimpleNamespace(id=1))
        assert resolve_targets(dummy_vc, "auto") == (True, False)
        assert resolve_targets(dummy_vc, "note") == (False, True)
        assert resolve_targets(dummy_vc, "both") == (True, True)
        await ask.cog_unload()
        await tts.cog_unload()

    async def test_intro_and_autotts_in_vc(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            store = Store(Path(folder) / "bot.db")
            worker = MagicMock()
            worker.start = AsyncMock()
            worker.synthesize_pcm = AsyncMock(return_value=b"\x01\x00" * FRAME_BYTES)
            tts = TTS(worker, store=store, idle_seconds=5.0)

            vc_channel = SimpleNamespace(
                id=GENERAL_VOICE,
                name="General",
                guild=SimpleNamespace(id=TEXACKERS),
                members=[],
                permissions_for=lambda _m: SimpleNamespace(
                    view_channel=True, connect=True, speak=True
                ),
            )
            vc = FakeVoiceClient(vc_channel)
            vc_channel.connect = AsyncMock(return_value=vc)

            member = MagicMock(spec=discord.Member)
            member.id = 42
            member.bot = False
            member.display_name = "Alice"
            member.guild = SimpleNamespace(
                id=TEXACKERS,
                me=SimpleNamespace(id=999),
                voice_client=vc,
            )
            member.voice = SimpleNamespace(channel=vc_channel)
            vc_channel.members = [member]

            ctx = make_ctx(voice_channel=vc_channel)
            ctx.author = member
            ctx.guild.voice_client = vc

            # Set ?intro and trigger join event
            await tts.intro.callback(tts, ctx, text="the capy queen arrives")
            assert store.vc_intro(TEXACKERS, 42) is not None
            before = SimpleNamespace(channel=None)
            after = SimpleNamespace(channel=vc_channel)
            await tts.on_voice_state_update(
                member,
                cast(discord.VoiceState, before),
                cast(discord.VoiceState, after),
            )
            await asyncio.sleep(0.12)
            assert worker.synthesize_pcm.await_count == 1

            # Toggle ?autotts ON and send a plain message in VC text chat
            await tts.autotts.callback(tts, ctx, mode="")
            assert (TEXACKERS, 42) in tts.autotts_users

            plain_msg = SimpleNamespace(
                author=member,
                guild=member.guild,
                channel=vc_channel,
                content="hello without typing tts",
            )
            await tts.on_message(cast(discord.Message, plain_msg))
            await asyncio.sleep(0.12)
            assert worker.synthesize_pcm.await_count == 2

            # Command message is ignored by autotts
            cmd_msg = SimpleNamespace(
                author=member,
                guild=member.guild,
                channel=vc_channel,
                content="?skip",
            )
            await tts.on_message(cast(discord.Message, cmd_msg))
            await asyncio.sleep(0.05)
            assert worker.synthesize_pcm.await_count == 2

            # Leaving VC automatically clears autotts
            await tts.on_voice_state_update(
                member,
                cast(discord.VoiceState, SimpleNamespace(channel=vc_channel)),
                cast(discord.VoiceState, SimpleNamespace(channel=None)),
            )
            assert (TEXACKERS, 42) not in tts.autotts_users
            await tts.cog_unload()
            store.close()


class GameShowTests(unittest.IsolatedAsyncioTestCase):
    def test_parsers(self) -> None:
        assert gameshow.parse_gameshow_args("") == ("menu", 3, "")
        assert gameshow.parse_gameshow_args("trivia 12 space") == (
            "trivia",
            12,
            "space",
        )
        assert gameshow.parse_gameshow_args("trivia 99") == ("trivia", 20, "")
        assert gameshow.parse_gameshow_args("quiplash 2") == ("quip", 2, "")
        assert gameshow.parse_gameshow_args("stop") == ("stop", 0, "")
        parsed = gameshow.parse_trivia_reply(
            "QUESTION: What is 2+2?\n"
            "A: 3\nB: 4\nC: 5\nD: 6\n"
            "ANSWER: B\nEXPLANATION: Basic math."
        )
        assert parsed is not None
        assert parsed.answer_index == 1
        assert parsed.choices[1] == "4"

        # Fuzzy duplicate detector catches exact, paraphrased, and same-answer repeats
        history = [
            ("Which planet in our solar system has the most known moons?", "Saturn")
        ]
        paraphrase = gameshow.TriviaQuestion(
            "What planet in the solar system has the most moons?",
            ("Jupiter", "Saturn", "Mars", "Venus"),
            1,
            "Saturn leads.",
        )
        same_answer = gameshow.TriviaQuestion(
            "Which ringed gas giant is famous for its hexagonal storm?",
            ("Uranus", "The Saturn", "Neptune", "Jupiter"),
            1,
            "Saturn has a polar hexagon.",
        )
        fresh = gameshow.TriviaQuestion(
            "Which country invented the modern crossword puzzle?",
            ("France", "United States", "Japan", "Brazil"),
            1,
            "Arthur Wynne published it in 1913.",
        )
        assert gameshow.is_duplicate_trivia(paraphrase, history) is True
        assert gameshow.is_duplicate_trivia(same_answer, history) is True
        assert gameshow.is_duplicate_trivia(fresh, history) is False

    async def test_trivia_and_wyr_live_rounds(self) -> None:
        worker = MagicMock()
        worker.start = AsyncMock()
        tts = TTS(worker)
        tts.ensure_voice = AsyncMock(return_value=MagicMock())  # type: ignore[method-assign]
        tts.play_sfx = AsyncMock()  # type: ignore[method-assign]
        tts.speak_now = AsyncMock()  # type: ignore[method-assign]
        prefetched_pcm = b"\x02\x00" * (FRAME_BYTES // 2)
        tts.prepare_speech = AsyncMock(return_value=prefetched_pcm)  # type: ignore[method-assign]

        ask = Ask(rng=random.Random(1))
        ask.request = AsyncMock(  # type: ignore[method-assign]
            return_value=(
                "QUESTION: Biggest rodent?\n"
                "A: Mouse\nB: Capybara\nC: Hamster\nD: Squirrel\n"
                "ANSWER: B\nEXPLANATION: Capybaras reign supreme."
            )
        )
        show = gameshow.GameShow(tts, ask, random.Random(1))
        ctx = make_ctx()
        bg_stops: list[bool] = []
        tts.start_background_pcm = MagicMock(  # type: ignore[method-assign]
            side_effect=lambda _g, _pcm: lambda: bg_stops.append(True)
        )
        with (
            patch("friendbot.gameshow.asyncio.sleep", new=AsyncMock()),
            patch(
                "friendbot.gameshow.sfx.trivia_waiting_music",
                new=AsyncMock(return_value=b"\x01\x00" * (FRAME_BYTES // 2)),
            ) as mock_wait_music,
        ):
            await show.start_show(ctx, "trivia 1", use_super=False)
            task = show.active.get(TEXACKERS)
            if task is not None:
                await task
            assert mock_wait_music.await_count == 1
            assert tts.start_background_pcm.call_count == 1
            assert len(bg_stops) == 1
            assert tts.play_sfx.await_count >= 3
            assert tts.speak_now.await_count >= 3
            # Speculative TTS prepared both question and answer reveal ahead of time
            assert tts.prepare_speech.await_count >= 2
            assert any(
                call.kwargs.get("prepared_pcm") == prefetched_pcm
                for call in tts.speak_now.call_args_list
            )
            assert len(show.recent_trivia.get(TEXACKERS, ())) == 1

            tts.play_sfx.reset_mock()
            tts.speak_now.reset_mock()
            mock_wait_music.reset_mock()
            await show.start_show(ctx, "wyr 1", use_super=False)
            task2 = show.active.get(TEXACKERS)
            if task2 is not None:
                await task2
            assert mock_wait_music.await_count == 1
            assert tts.play_sfx.await_count >= 3
            assert tts.speak_now.await_count >= 3

        # Verify fallback bitcrushed waiting music & file decode path
        with tempfile.TemporaryDirectory() as folder:
            missing = Path(folder) / "nope.ogg"
            fb = await sfx.trivia_waiting_music(1.0, path=missing)
            assert len(fb) >= FRAME_BYTES
            assert len(fb) % FRAME_BYTES == 0
            if shutil.which("ffmpeg") is not None:
                wav_path = Path(folder) / "sample.wav"
                wav_path.write_bytes(make_sine_wav(8000, seconds=0.5, rate=24000))
                decoded = await sfx.trivia_waiting_music(1.0, path=wav_path)
                assert len(decoded) >= FRAME_BYTES
                assert len(decoded) % FRAME_BYTES == 0

        await show.cog_unload()
        await ask.cog_unload()
        await tts.cog_unload()


if __name__ == "__main__":
    unittest.main()
