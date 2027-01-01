import math
import subprocess
import tempfile
import unittest
from array import array
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import discord

from friendbot import speech
from friendbot.gemini_live import (
    build_setup_payload,
    gemini_delivery_cue_for,
    gemini_language_for,
    gemini_voice_for,
    looks_like_meta_leak,
    looks_like_streaming_meta_leak,
    needs_live_delivery,
)
from friendbot.limits import TEXACKERS
from friendbot.music import (
    MUSIC_AUDIO_FILTER,
    Music,
    MusicPlayerView,
    QuickVoiceStudioView,
    SearchCandidate,
    Track,
    build_ffmpeg_source,
    rank_search_candidates,
    sanitize_query,
)
from friendbot.storage import Store
from friendbot.tts import TTS
from friendbot.tts_presets import (
    CHARACTER_PRESETS,
    KOKORO_VOICES,
    PRESETS,
    PRESETS_BY_KEY,
    preset_key_for,
    resolve_voice,
)
from friendbot.voice_mixer import GuildAudioHub, _sync_opus_signal_type
from tests.test_tts import FakeVoiceClient


class CrispAudioAndOpusTests(unittest.TestCase):
    def test_music_audio_filter_preserves_highs_and_crest_factor_without_clipping(
        self,
    ) -> None:
        # 1.5 s stereo 44.1 kHz test signal: 440 Hz fundamental + 12 kHz crisp overtone
        # with realistic dynamic envelope (loud transient + quiet tail)
        sr = 44100
        n = int(sr * 1.5)
        pcm = array("h", (0,)) * (n * 2)
        for i in range(n):
            t = i / sr
            env = 0.72 if (0.25 <= t <= 0.65) else 0.14
            v = env * (
                0.55 * math.sin(2.0 * math.pi * 440.0 * t)
                + 0.35 * math.sin(2.0 * math.pi * 12000.0 * t)
            )
            s = max(-32767, min(32767, round(v * 32767.0)))
            pcm[2 * i] = s
            pcm[2 * i + 1] = s
        raw_in = pcm.tobytes()

        def run_chain(af: str) -> array[int]:
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "s16le",
                    "-ar",
                    str(sr),
                    "-ac",
                    "2",
                    "-i",
                    "pipe:0",
                    "-af",
                    af,
                    "-f",
                    "s16le",
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    "pipe:1",
                ],
                input=raw_in,
                capture_output=True,
                check=True,
            )
            out = array("h")
            out.frombytes(proc.stdout)
            return out

        new_out = run_chain(MUSIC_AUDIO_FILTER)
        assert len(new_out) > 48000 * 2
        clipped = sum(1 for v in new_out if v <= -32767 or v >= 32767)
        assert clipped == 0

        # Measure 12 kHz Goertzel power and crest factor (peak / RMS) in loud window
        left = new_out[0::2]
        seg = left[int(0.35 * 48000) : int(0.35 * 48000) + 4096]
        rms = math.sqrt(sum(x * x for x in seg) / len(seg))
        peak = max(abs(x) for x in seg)
        assert rms > 4000.0
        assert peak / rms > 1.35  # dynamics preserved, not brickwalled

        def goertzel_mag(freq: float) -> float:
            re_s = 0.0
            im_s = 0.0
            for idx, x in enumerate(seg):
                w = 0.5 * (1.0 - math.cos(2.0 * math.pi * idx / len(seg)))
                ang = 2.0 * math.pi * freq * idx / 48000.0
                re_s += x * w * math.cos(ang)
                im_s += x * w * math.sin(ang)
            return math.hypot(re_s, im_s)

        p440 = goertzel_mag(440.0)
        p12k = goertzel_mag(12000.0)
        # Input ratio was 0.35/0.55 = 0.636; new filter retains > 0.55 (no HF rolloff)
        assert (p12k / p440) > 0.55

    def test_sync_opus_tunes_music_for_crispness(self) -> None:
        encoder = MagicMock()
        vc = SimpleNamespace(
            encoder=encoder,
            channel=SimpleNamespace(bitrate=256000),
        )
        _sync_opus_signal_type(vc, music_active=True)  # type: ignore[arg-type]
        encoder.set_signal_type.assert_called_with("music")
        encoder.set_bandwidth.assert_called_with("full")
        encoder.set_fec.assert_called_with(False)
        encoder.set_expected_packet_loss_percent.assert_called_with(0.0)
        encoder.set_bitrate.assert_called_with(256)

        # 64 kbps and 128 kbps channels both encode music at >=192 kbps
        # unconstrained VBR so libopus never attenuates 16-20 kHz highs
        encoder_64 = MagicMock()
        vc_64 = SimpleNamespace(
            encoder=encoder_64,
            channel=SimpleNamespace(bitrate=64000),
        )
        _sync_opus_signal_type(vc_64, music_active=True)  # type: ignore[arg-type]
        encoder_64.set_bitrate.assert_called_with(192)


class MusicResilienceAndSearchTests(unittest.IsolatedAsyncioTestCase):
    def test_sanitize_query_strips_youtube_radio_mix(self) -> None:
        raw = (
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=RDdQw4w9WgXcQ"
            "&start_radio=1&index=4"
        )
        cleaned = sanitize_query(raw)
        assert cleaned == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

    def test_rank_search_candidates_rejects_unrelated_random_song(self) -> None:
        cands = [
            SearchCandidate(
                title="Golden Sparrow - Video Song | Dhanush | Priyanka Mohan",
                url="https://www.youtube.com/watch?v=random1",
                duration=258,
                channel="Wunderbar Films",
            ),
            SearchCandidate(
                title="Tom Odell - Black Friday (Official Music Video)",
                url="https://www.youtube.com/watch?v=real1",
                duration=220,
                channel="Tom Odell",
            ),
        ]
        ranked = rank_search_candidates("Tom Odell Black Friday", cands)
        assert len(ranked) == 1
        assert ranked[0].url == "https://www.youtube.com/watch?v=real1"

    def test_build_ffmpeg_source_includes_reconnect_and_seek(self) -> None:
        track = Track(
            title="Test",
            webpage_url="https://www.youtube.com/watch?v=abc",
            stream_url="https://example.com/audio.webm",
            duration=219,
            requester="Alice",
        )
        with patch("friendbot.music.discord.FFmpegPCMAudio") as ff_cls:
            build_ffmpeg_source(track, seek_seconds=80.25)
            kwargs = ff_cls.call_args.kwargs
            before = kwargs["before_options"]
            assert "-reconnect_on_network_error 1" in before
            assert "-reconnect_on_http_error 4xx,5xx" in before
            assert "-rw_timeout 15000000" in before
            assert "-ss 80.25" in before
            assert "loudnorm" not in kwargs["options"]
            assert "soxr" in kwargs["options"]

    async def test_mid_song_drop_past_5s_refreshes_and_resumes_with_seek(self) -> None:
        worker = MagicMock()
        worker.start = AsyncMock()
        hub = GuildAudioHub()
        tts = TTS(worker, hub=hub)
        music = Music(tts, hub)

        channel = SimpleNamespace(
            id=846677253761007616,
            name="General",
            guild=SimpleNamespace(id=TEXACKERS),
            members=[],
        )
        vc = FakeVoiceClient(channel)
        guild = SimpleNamespace(id=TEXACKERS, voice_client=vc)

        track = Track(
            title="Michael Bublé - White Christmas",
            webpage_url="https://www.youtube.com/watch?v=wc1",
            stream_url="https://example.com/old.webm",
            duration=219,
            requester="Alice",
        )
        refreshed = Track(
            title=track.title,
            webpage_url=track.webpage_url,
            stream_url="https://example.com/fresh.webm",
            duration=219,
            requester="Alice",
        )

        seen_seeks: list[float] = []
        # Attempt 1 drops at 81s with rc=0 (mid-song TLS EOF); Attempt 2 finishes 139s
        attempt_returns = [(81.0, 0), (139.0, 0)]

        async def fake_attempt(_g, _vc, _st, _tr, *, seek_seconds: float = 0.0):
            seen_seeks.append(seek_seconds)
            return attempt_returns.pop(0)

        state = music._state(TEXACKERS)
        state.queue.append(track)
        with (
            patch.object(music, "_play_single_attempt", side_effect=fake_attempt),
            patch(
                "friendbot.music.refresh_track", new=AsyncMock(return_value=refreshed)
            ) as refresh_mock,
            patch.object(music, "refresh_controller", new=AsyncMock()),
        ):
            await music._play_loop(guild, state)  # type: ignore[arg-type]

        assert seen_seeks == [0.0, 80.0]
        assert refresh_mock.await_count == 1
        await tts.cog_unload()


class SuperAutottsMenuAndRestartTests(unittest.IsolatedAsyncioTestCase):
    async def test_super_toggle_updates_active_autotts_and_live_voices(self) -> None:
        worker = MagicMock()
        worker.start = AsyncMock()
        gemini = MagicMock()
        gemini.available.return_value = True
        gemini.close = AsyncMock()
        with tempfile.TemporaryDirectory() as folder:
            store = Store(Path(folder) / "bot.db")
            tts = TTS(worker, gemini=gemini, store=store)
            key = (TEXACKERS, 777)
            tts.autotts_users[key] = False
            assert not tts.super_default_for(TEXACKERS, 777)

            # Toggling Super ON must immediately upgrade active Auto-TTS too
            tts.set_super_pref(TEXACKERS, 777, enabled=True)
            assert tts.autotts_users[key] is True
            assert tts._effective_super(TEXACKERS, 777, explicit=False) is True

            # Even with Super OFF, picking a Gemini-4-Live calibrated preset uses Live
            tts.set_super_pref(TEXACKERS, 777, enabled=False)
            assert tts.autotts_users[key] is False
            tts.voices[key] = resolve_voice("paris") or (
                "",
                PRESETS_BY_KEY["paris"].voice,
            )
            assert tts._effective_super(TEXACKERS, 777, explicit=False) is True

            await tts.cog_unload()
            store.close()

    async def test_play_controller_has_voice_and_super_controls_when_idle(self) -> None:
        worker = MagicMock()
        worker.start = AsyncMock()
        hub = GuildAudioHub()
        tts = TTS(worker, hub=hub)
        music = Music(tts, hub)
        guild = SimpleNamespace(id=TEXACKERS)
        view = MusicPlayerView(music, guild)  # type: ignore[arg-type]
        labels = [getattr(item, "label", "") for item in view.children]
        assert "🎙️ Voice & Super" in labels
        assert "📚 Playlists" in labels
        assert "🔄 Refresh" in labels
        assert "✨ Toggle Super" not in labels
        assert "🎵 Add Song" in labels

        studio = QuickVoiceStudioView(tts, guild, user_id=42)  # type: ignore[arg-type]
        assert "Voice & Gemini 4 Live Studio" in studio.render_text()
        await tts.cog_unload()

    async def test_music_session_checkpoint_and_restore_roundtrip(self) -> None:
        worker = MagicMock()
        worker.start = AsyncMock()
        hub = GuildAudioHub()
        with tempfile.TemporaryDirectory() as folder:
            store = Store(Path(folder) / "bot.db")
            tts = TTS(worker, hub=hub, store=store)
            music = Music(tts, hub)

            human = SimpleNamespace(id=42, bot=False)
            vch = MagicMock(spec=discord.VoiceChannel)
            vch.id = 846677253761007616
            vch.members = [human]
            vc = FakeVoiceClient(vch)
            guild = SimpleNamespace(
                id=TEXACKERS,
                voice_client=vc,
                get_channel=lambda cid: vch if cid == vch.id else None,
            )
            bot = SimpleNamespace(
                guilds=[guild],
                get_guild=lambda gid: guild if gid == TEXACKERS else None,
            )

            state = music._state(TEXACKERS)
            state.current = Track(
                title="Song One",
                webpage_url="https://www.youtube.com/watch?v=one",
                stream_url="https://example.com/one.webm",
                duration=200,
                requester="Alice",
            )
            state.current_seek_offset = 45.0
            state.queue.append(
                Track(
                    title="Song Two",
                    webpage_url="https://www.youtube.com/watch?v=two",
                    stream_url="https://example.com/two.webm",
                    duration=180,
                    requester="Bob",
                )
            )
            tts.autotts_users[(TEXACKERS, 42)] = True

            saved = music.save_sessions(bot, store)  # type: ignore[arg-type]
            assert saved == 1

            # Simulate fresh bot startup
            tts2 = TTS(worker, hub=GuildAudioHub(), store=store)
            tts2._connect_channel = AsyncMock(return_value=vc)  # type: ignore[method-assign]
            music2 = Music(tts2, tts2.hub)
            music2._ensure_worker = MagicMock()  # type: ignore[method-assign]
            restored = await music2.restore_sessions(bot, store)  # type: ignore[arg-type]
            assert restored == 1
            st2 = music2._state(TEXACKERS)
            assert len(st2.queue) == 2
            assert st2.queue[0].title == "Song One"
            assert st2.queue[0].start_at == 43.5
            assert st2.queue[1].title == "Song Two"
            assert tts2.autotts_users[(TEXACKERS, 42)] is True

            await tts.cog_unload()
            await tts2.cog_unload()
            store.close()

    def test_pruned_orthogonal_spotlight_roster_and_caricatures(self) -> None:
        assert [p.key for p in PRESETS] == [
            "adam",
            "brit",
            "scot",
            "ital",
            "paris",
            "desi",
            "oz",
            "cn",
            "jp",
            "kr",
            "george",
            "german",
        ]
        assert len(PRESETS_BY_KEY) == 12
        assert len(CHARACTER_PRESETS) == 11
        for preset in PRESETS:
            assert len(preset.label) <= 100
            assert len(preset.key) <= 100
            assert preset_key_for(preset.voice) == preset.key

        # Kept benchmarks: adam (baseline) and brit (sexy British male)
        adam = resolve_voice("adam")
        assert adam is not None
        assert not needs_live_delivery(adam[1])
        assert adam[1].name == "am_adam"
        assert resolve_voice("default") == adam

        expected = {
            "brit": (
                "en-gb-podcaster-1",
                "en-GB",
                ("alistair", "british", "sexybrit", "uk"),
            ),
            "scot": ("en-gb-podcaster-5", "en-GB", ("callum", "scottish", "glasgow")),
            "ital": (
                "it-it-storyteller-2",
                "",
                ("lorenzo", "italian", "mario", "chef", "don"),
            ),
            "paris": (
                "fr-fr-assistant-6",
                "",
                ("colette", "french", "parisian", "snobby"),
            ),
            "desi": ("en-in-csagent-2", "en-IN", ("priya", "indian", "auntie", "guru")),
            "oz": (
                "en-au-training-1",
                "en-AU",
                ("shazza", "aussie", "australian", "bogan"),
            ),
            "cn": (
                "yue-hk-advisor-1",
                "",
                ("mei", "auntiemei", "chinese", "cantonese", "mandarin", "hk"),
            ),
            "jp": (
                "ja-jp-csagent-10",
                "",
                ("kenji", "japanese", "japan", "anime", "tokyo"),
            ),
            "kr": (
                "ko-kr-csagent-2",
                "",
                ("minho", "korean", "korea", "konglish", "busan"),
            ),
            "george": (
                "en-us-commercial-17",
                "en-US",
                ("atlanta", "barbershop", "soul"),
            ),
            "german": (
                "de-de-assistant-7",
                "",
                ("helga", "de", "deutsch", "klaus", "professor", "herzog"),
            ),
        }
        for key, (gem_voice, lang, aliases) in expected.items():
            resolved = resolve_voice(key)
            assert resolved is not None, key
            _, voice = resolved
            assert voice.name in KOKORO_VOICES
            assert gemini_voice_for(voice) == gem_voice
            assert gemini_language_for(voice) == lang
            assert gemini_delivery_cue_for(voice)
            assert needs_live_delivery(voice)
            for alias in aliases:
                assert resolve_voice(alias) == resolved, alias

            setup = build_setup_payload(
                "models/gemini-4-live",
                gemini_voice_for(voice),
                language_code=gemini_language_for(voice),
                delivery_cue=gemini_delivery_cue_for(voice),
            )
            speech_cfg = setup["setup"]["generationConfig"]["speechConfig"]
            if lang:
                assert speech_cfg["languageCode"] == lang
            else:
                assert "languageCode" not in speech_cfg
            assert (
                speech_cfg["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"]
                == gem_voice
            )
            tr_setup = build_setup_payload(
                "models/gemini-4-live",
                gemini_voice_for(voice),
                translate_to="Japanese",
                language_code=gemini_language_for(voice),
                delivery_cue=gemini_delivery_cue_for(voice),
            )
            assert (
                "languageCode"
                not in tr_setup["setup"]["generationConfig"]["speechConfig"]
            )

        # Bloated/overlapping presets were pruned from the spotlight menu
        for removed in (
            "heart",
            "atten",
            "dublin",
            "noir",
            "belle",
            "cape",
            "britf",
            "nyau",
            "auscn",
            "jason",
            "trump",
        ):
            assert resolve_voice(removed) is None, removed

        assert not looks_like_meta_leak(
            "<speaker:effect_voice>Listen folks, believe me.</speaker:effect_voice>",
            "Listen folks, believe me.",
        )

    def test_slang_conditioning_and_production_leak_guard(self) -> None:
        out = speech.speech_text(
            "tbh ngl he had too much fun irl idk smh imo fyi brb", {}
        )
        assert "to be honest" in out
        assert "not gonna lie" in out
        assert "in real life" in out
        assert "I don't know" in out
        assert "shaking my head" in out
        assert "in my opinion" in out
        assert "for your information" in out
        assert "be right back" in out

        untouched = speech.speech_text("a girl in a whirlwind kingdom", {})
        assert untouched == "a girl in a whirlwind kingdom"

        # Valid dialogue wrapped in <line> tags in outputAudioTranscription
        # must not trigger a false-positive leak abort
        assert not looks_like_meta_leak(
            "<line>Mate, seriously?</line>", "Mate, seriously?"
        )
        assert not looks_like_streaming_meta_leak(
            "<line>i mean you ", "i mean you really gave capy a nuke", complete=False
        )
        # Real production leaks observed in Gemini 4 Live logs must be blocked
        assert looks_like_meta_leak(
            "Produced by speech-to-text algorithm.", "big oily man"
        )
        assert looks_like_meta_leak(
            "on the cadence and breathy, unhurried delivery.",
            "Wait darling, you really gave capy a proof?",
        )
        assert looks_like_streaming_meta_leak(
            "Based on your instructions, the performance will be calm.",
            "guilty death penalty",
            complete=False,
        )

    async def test_voice_telemetry_and_random_rotation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "bot.db")
            try:
                store.record_voice_play(TEXACKERS, "brit", 4200, skipped=False, now=100)
                store.record_voice_play(TEXACKERS, "brit", 3800, skipped=True, now=110)
                store.record_voice_play(
                    TEXACKERS, "paris", 5000, skipped=False, now=120
                )
                store.record_voice_play(
                    TEXACKERS, "paris", 5000, skipped=False, now=130
                )
                store.record_voice_play(
                    TEXACKERS, "paris", 5000, skipped=False, now=140
                )

                rows = store.voice_stats(TEXACKERS)
                assert [r.preset_key for r in rows] == ["paris", "brit"]
                assert rows[0].plays == 3
                assert rows[0].completion_rate == 1.0
                assert rows[1].plays == 2
                assert rows[1].skips == 1
                assert rows[1].completion_rate == 0.5

                tts = TTS(AsyncMock(), store=store)
                stats_text = tts._voice_stats_text(TEXACKERS)
                assert "Colette · judgmental Parisian snob" in stats_text
                assert "100% finished" in stats_text
                assert "Alistair · 2am velvet British seducer** ⭐" in stats_text
                assert "50% finished" in stats_text

                # ?voice random rotates away from the user's current voice
                guild = SimpleNamespace(id=TEXACKERS)
                author = SimpleNamespace(id=777)
                ctx = SimpleNamespace(
                    guild=guild, author=author, channel=SimpleNamespace()
                )
                tts.voices[(TEXACKERS, 777)] = (
                    PRESETS_BY_KEY["brit"].label,
                    PRESETS_BY_KEY["brit"].voice,
                )
                with patch("friendbot.tts.ui.show", new=AsyncMock()) as show_mock:
                    await tts.voice.callback(tts, ctx, name="random")  # type: ignore[arg-type]
                    assert show_mock.await_count == 1
                new_label, new_voice = tts.voice_for(TEXACKERS, 777)
                assert preset_key_for(new_voice) != "brit"
                assert needs_live_delivery(new_voice)
                assert new_label
                await tts.cog_unload()
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
