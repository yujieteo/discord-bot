from __future__ import annotations

import array
import asyncio
import base64
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import discord
from aiohttp import web

from friendbot import help as help_mod
from friendbot import kokoro_audio, parody, parody_studio, slash, ui
from friendbot.personas import Voice
from friendbot.tts import TTS


def _make_voice_like_wav(
    f0_hz: float,
    seconds: float,
    *,
    rate: int = 24000,
    words: int = 1,
) -> bytes:
    """Synthesize a clean harmonic voice-like mono WAV with natural word gaps."""
    n = max(1, round(rate * seconds))
    samps = array.array("h", (0,)) * n
    word_len = max(1, n // max(1, words))
    gap = min(word_len // 6, round(rate * 0.045))
    for i in range(n):
        in_word = i % word_len
        if words > 1 and in_word >= word_len - gap:
            samps[i] = 0
            continue
        t = i / rate
        # Glottal-like harmonic stack (F0 + 2F0 + 3F0 + 4F0) for sharp YIN/GCI locking
        val = (
            0.55 * math.sin(2.0 * math.pi * f0_hz * t)
            + 0.28 * math.sin(4.0 * math.pi * f0_hz * t)
            + 0.14 * math.sin(6.0 * math.pi * f0_hz * t)
            + 0.07 * math.sin(8.0 * math.pi * f0_hz * t)
        )
        env = 1.0
        if in_word < 120:
            env = in_word / 120.0
        elif in_word > word_len - gap - 120:
            env = max(0.0, (word_len - gap - in_word) / 120.0)
        samps[i] = max(-32768, min(32767, round(val * env * 14000.0)))
    if sys.byteorder != "little":
        samps.byteswap()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(samps.tobytes())
    return buf.getvalue()


class FakeParodyWorker:
    """Minimal Kokoro worker stand-in returning synthetic voiced WAVs."""

    encoder = "ffmpeg"

    def __init__(self, f0_hz: float = 150.0, *, fail: bool = False) -> None:
        self.f0_hz = f0_hz
        self.fail = fail
        self.calls: list[tuple[str, str]] = []

    async def start(self) -> None:
        return None

    async def synthesize_pcm(self, text: str, voice: Voice) -> bytes:
        del text, voice
        return b"\x00" * kokoro_audio.VOICE_FRAME_BYTES

    async def synthesize_sing_pcm(
        self,
        text: str,
        voice: Voice,
        style: Any,
        notes: Any = None,
    ) -> bytes:
        del text, voice, style, notes
        return b"\x00" * kokoro_audio.VOICE_FRAME_BYTES

    async def request_wav(
        self,
        text: str,
        voice: str,
        speed: float = 1.0,
        *,
        lang: str | None = None,
    ) -> dict[str, Any]:
        del speed, lang
        self.calls.append((text, voice))
        if self.fail:
            raise RuntimeError("worker offline")
        n_words = max(1, len(text.split()))
        wav = _make_voice_like_wav(
            self.f0_hz,
            seconds=max(0.55, 0.24 * n_words),
            words=n_words,
        )
        return {
            "ok": True,
            "wav_base64": base64.b64encode(wav).decode("ascii"),
        }


def _make_fake_ctx(
    *,
    in_vc: bool = True,
    can_speak: bool = True,
    invoked_with: str = "parody",
    guild_id: int = 101,
) -> tuple[Any, Any, Any]:
    guild = MagicMock(spec=discord.Guild)
    guild.id = guild_id
    guild.me = MagicMock(spec=discord.Member)
    guild.voice_client = None

    vc_channel = MagicMock(spec=discord.VoiceChannel)
    vc_channel.id = 55501
    vc_channel.guild = guild
    vc_channel.bitrate = 96000
    perms = MagicMock()
    perms.view_channel = can_speak
    perms.connect = can_speak
    perms.speak = can_speak
    vc_channel.permissions_for.return_value = perms

    vc = MagicMock(spec=discord.VoiceClient)
    vc.guild = guild
    vc.channel = vc_channel
    vc.is_connected.return_value = True
    vc.is_playing.return_value = False
    vc.is_paused.return_value = False
    vc.disconnect = AsyncMock()
    vc.move_to = AsyncMock()

    async def _connect(**_kwargs: Any) -> Any:
        guild.voice_client = vc
        return vc

    vc_channel.connect = AsyncMock(side_effect=_connect)

    author = MagicMock(spec=discord.Member)
    author.id = 42
    author.display_name = "Tester"
    author.voice = SimpleNamespace(channel=vc_channel) if in_vc else None

    text_channel = MagicMock(spec=discord.TextChannel)
    text_channel.id = 77701
    text_channel.guild = guild
    t_perms = MagicMock()
    t_perms.attach_files = True
    t_perms.send_voice_messages = True
    text_channel.permissions_for.return_value = t_perms
    text_channel.send = AsyncMock()

    typing_cm = MagicMock()
    typing_cm.__aenter__ = AsyncMock(return_value=None)
    typing_cm.__aexit__ = AsyncMock(return_value=False)

    message = MagicMock(spec=discord.Message)
    message.id = 99901
    message.add_reaction = AsyncMock()

    ctx = MagicMock()
    ctx.guild = guild
    ctx.author = author
    ctx.channel = text_channel
    ctx.message = message
    ctx.invoked_with = invoked_with
    ctx.typing.return_value = typing_cm
    ctx.send = AsyncMock()
    ctx.reply = AsyncMock()
    return ctx, vc_channel, vc


class ParodyScoreTests(unittest.TestCase):
    def test_all_thirty_songs_are_strictly_diatonic_on_key(self) -> None:
        self.assertEqual(
            {s.key for s in parody.PARODY_SONGS},
            {
                "clubhouse",
                "iloveyou",
                "barney",
                "spongebob",
                "babyshark",
                "wheels",
                "bob",
                "oldmacdonald",
                "phineas",
                "pokemon",
                "dora",
                "letitgo",
                "twinkle",
                "pawpatrol",
                "thomas",
                "bluey",
                "peppa",
                "rowboat",
                "happy",
                "bingo",
                "scooby",
                "teentitans",
                "arthur",
                "billnye",
                "hakuna",
                "adventuretime",
                "underthesea",
                "hokeypokey",
                "headshoulders",
                "spider",
            },
        )
        for song in parody.PARODY_SONGS:
            for phrase in song.phrases:
                for word in phrase.words:
                    self.assertTrue(
                        word.notes, f"Empty notes in {song.key}:{word.text}"
                    )
                    for note in word.notes:
                        self.assertGreater(note.beats, 0.0)
                        if note.midi > 0:
                            self.assertIn(
                                note.midi % 12,
                                song.scale_pcs,
                                f"{song.key} MIDI {note.midi} not in {song.key_name}",
                            )
            for bar in song.chords:
                for m in (*bar.chord_midi, bar.bass_midi, bar.bass_alt_midi):
                    self.assertIn(
                        m % 12,
                        song.scale_pcs,
                        f"{song.key} chord/bass MIDI {m} out of {song.key_name}",
                    )

    def test_phrases_are_non_overlapping_and_within_duration(self) -> None:
        for song in parody.PARODY_SONGS:
            prev_end = 0.0
            for phrase in song.phrases:
                self.assertGreaterEqual(
                    phrase.start_beat,
                    prev_end - 1e-6,
                    f"Overlapping phrases in {song.key}: {phrase.display_line}",
                )
                self.assertLessEqual(
                    phrase.end_beat,
                    song.total_beats + 1e-6,
                    f"Phrase exceeds total_beats in {song.key}",
                )
                prev_end = phrase.end_beat

    def test_parody_lyrics_replace_originals_with_capy_and_capyslop(self) -> None:
        club_text = parody.CLUBHOUSE_SONG.lyrics_block.casefold()
        self.assertIn("capyslop", club_text)
        self.assertIn("c-a-p-y", club_text)
        self.assertIn("s-l-o-p", club_text)
        self.assertNotIn("mickey", club_text)

        ily_text = parody.ILOVEYOU_SONG.lyrics_block.casefold()
        self.assertIn("capy", ily_text)
        self.assertNotIn("barney", ily_text)

        barney_text = parody.BARNEY_THEME_SONG.lyrics_block.casefold()
        self.assertIn("capy", barney_text)
        self.assertIn("capyslop", barney_text)
        self.assertNotIn("barney", barney_text)

        sponge_text = parody.SPONGEBOB_SONG.lyrics_block.casefold()
        self.assertIn("capyslop", sponge_text)
        self.assertIn("pondpants", sponge_text)
        self.assertNotIn("spongebob", sponge_text)

        shark_text = parody.BABYSHARK_SONG.lyrics_block.casefold()
        self.assertIn("capy", shark_text)
        self.assertIn("doo-doo", shark_text)
        self.assertNotIn("baby shark", shark_text)

        wheels_text = parody.WHEELS_SONG.lyrics_block.casefold()
        self.assertIn("capy", wheels_text)
        self.assertIn("splash", wheels_text)

        bob_text = parody.BOB_SONG.lyrics_block.casefold()
        self.assertIn("pip", bob_text)
        self.assertIn("capy", bob_text)
        self.assertNotIn("bob the builder", bob_text)

        mac_text = parody.OLDMACDONALD_SONG.lyrics_block.casefold()
        self.assertIn("capyslop", mac_text)
        self.assertIn("e-i-e-i-o", mac_text)
        self.assertNotIn("macdonald", mac_text)

        phineas_text = parody.PHINEAS_SONG.lyrics_block.casefold()
        self.assertIn("capy", phineas_text)
        self.assertIn("capyslop", phineas_text)
        self.assertNotIn("phineas", phineas_text)

        poke_text = parody.POKEMON_SONG.lyrics_block.casefold()
        self.assertIn("capyslop", poke_text)
        self.assertIn("boop", poke_text)
        self.assertNotIn("pokemon", poke_text)

        dora_text = parody.DORA_SONG.lyrics_block.casefold()
        self.assertIn("capyslop", dora_text)
        self.assertNotIn("dora", dora_text)

        letitgo_text = parody.LETITGO_SONG.lyrics_block.casefold()
        self.assertIn("capyslop", letitgo_text)
        self.assertIn("let it soak", letitgo_text)
        self.assertNotIn("elsa", letitgo_text)

        twinkle_text = parody.TWINKLE_SONG.lyrics_block.casefold()
        self.assertIn("capyslop", twinkle_text)
        self.assertIn("twinkle", twinkle_text)

        for song in (
            parody.PAWPATROL_SONG,
            parody.THOMAS_SONG,
            parody.BLUEY_SONG,
            parody.PEPPA_SONG,
            parody.ROWBOAT_SONG,
            parody.HAPPY_SONG,
            parody.BINGO_SONG,
            parody.SCOOBY_SONG,
            parody.TEENTITANS_SONG,
            parody.ARTHUR_SONG,
            parody.BILLNYE_SONG,
            parody.HAKUNA_SONG,
            parody.ADVENTURETIME_SONG,
            parody.UNDERTHESEA_SONG,
            parody.HOKEYPOKEY_SONG,
            parody.HEADSHOULDERS_SONG,
            parody.SPIDER_SONG,
        ):
            self.assertIn("capy", song.lyrics_block.casefold())

    def test_resolve_song_aliases_and_flags(self) -> None:
        self.assertIs(parody.resolve_parody_song("clubhouse"), parody.CLUBHOUSE_SONG)
        self.assertIs(parody.resolve_parody_song("mickey"), parody.CLUBHOUSE_SONG)
        self.assertIs(parody.resolve_parody_song("iloveyou"), parody.ILOVEYOU_SONG)
        self.assertIs(parody.resolve_parody_song("ily"), parody.ILOVEYOU_SONG)
        self.assertIs(parody.resolve_parody_song("I Love You"), parody.ILOVEYOU_SONG)
        self.assertIs(parody.resolve_parody_song("barney"), parody.BARNEY_THEME_SONG)
        self.assertIs(
            parody.resolve_parody_song("barney theme"), parody.BARNEY_THEME_SONG
        )
        self.assertIs(parody.resolve_parody_song("spongebob"), parody.SPONGEBOB_SONG)
        self.assertIs(
            parody.resolve_parody_song("SpongeBob SquarePants"), parody.SPONGEBOB_SONG
        )
        self.assertIs(parody.resolve_parody_song("baby shark"), parody.BABYSHARK_SONG)
        self.assertIs(parody.resolve_parody_song("doodoo"), parody.BABYSHARK_SONG)
        self.assertIs(
            parody.resolve_parody_song("wheels on the bus"), parody.WHEELS_SONG
        )
        self.assertIs(parody.resolve_parody_song("bob the builder"), parody.BOB_SONG)
        self.assertIs(parody.resolve_parody_song("pip"), parody.BOB_SONG)
        self.assertIs(
            parody.resolve_parody_song("old macdonald"), parody.OLDMACDONALD_SONG
        )
        self.assertIs(parody.resolve_parody_song("eieio"), parody.OLDMACDONALD_SONG)
        self.assertIs(
            parody.resolve_parody_song("phineas and ferb"), parody.PHINEAS_SONG
        )
        self.assertIs(parody.resolve_parody_song("pokemon"), parody.POKEMON_SONG)
        self.assertIs(parody.resolve_parody_song("pikachu"), parody.POKEMON_SONG)
        self.assertIs(
            parody.resolve_parody_song("dora the explorer"), parody.DORA_SONG
        )
        self.assertIs(parody.resolve_parody_song("frozen"), parody.LETITGO_SONG)
        self.assertIs(parody.resolve_parody_song("let it go"), parody.LETITGO_SONG)
        self.assertIs(
            parody.resolve_parody_song("twinkle twinkle"), parody.TWINKLE_SONG
        )
        self.assertIs(parody.resolve_parody_song("paw patrol"), parody.PAWPATROL_SONG)
        self.assertIs(parody.resolve_parody_song("thomas"), parody.THOMAS_SONG)
        self.assertIs(parody.resolve_parody_song("bluey"), parody.BLUEY_SONG)
        self.assertIs(parody.resolve_parody_song("peppa pig"), parody.PEPPA_SONG)
        self.assertIs(parody.resolve_parody_song("row your boat"), parody.ROWBOAT_SONG)
        self.assertIs(parody.resolve_parody_song("happy"), parody.HAPPY_SONG)
        self.assertIs(parody.resolve_parody_song("bingo"), parody.BINGO_SONG)
        self.assertIs(parody.resolve_parody_song("scooby doo"), parody.SCOOBY_SONG)
        self.assertIs(parody.resolve_parody_song("teen titans"), parody.TEENTITANS_SONG)
        self.assertIs(parody.resolve_parody_song("arthur"), parody.ARTHUR_SONG)
        self.assertIs(parody.resolve_parody_song("bill nye"), parody.BILLNYE_SONG)
        self.assertIs(parody.resolve_parody_song("hakuna matata"), parody.HAKUNA_SONG)
        self.assertIs(
            parody.resolve_parody_song("adventure time"), parody.ADVENTURETIME_SONG
        )
        self.assertIs(
            parody.resolve_parody_song("under the sea"), parody.UNDERTHESEA_SONG
        )
        self.assertIs(
            parody.resolve_parody_song("hokey pokey"), parody.HOKEYPOKEY_SONG
        )
        self.assertIs(
            parody.resolve_parody_song("head shoulders"), parody.HEADSHOULDERS_SONG
        )
        self.assertIs(
            parody.resolve_parody_song("itsy bitsy spider"), parody.SPIDER_SONG
        )
        self.assertIsNone(parody.resolve_parody_song("nonexistent"))

        parsed = parody.parse_parody_input("--note --megaphone ily")
        self.assertIs(parsed.song, parody.ILOVEYOU_SONG)
        self.assertEqual(parsed.flags.mode, "note")
        self.assertEqual(parsed.flags.filter_name, "megaphone")


class ParodyAcousticOracleTests(unittest.TestCase):
    def setUp(self) -> None:
        parody.clear_parody_cache()
        self._empty_dir = tempfile.TemporaryDirectory()
        self._orig_env = os.environ.get("CAPY_PARODY_DIR")
        os.environ["CAPY_PARODY_DIR"] = self._empty_dir.name

    def tearDown(self) -> None:
        if self._orig_env is None:
            os.environ.pop("CAPY_PARODY_DIR", None)
        else:
            os.environ["CAPY_PARODY_DIR"] = self._orig_env
        self._empty_dir.cleanup()

    def test_studio_ogg_asset_loads_and_passes_through_without_reencode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            asset = Path(tmp) / "clubhouse.ogg"
            wav = _make_voice_like_wav(220.0, seconds=0.5, rate=24000)
            enc = subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    "pipe:0",
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    "-c:a",
                    "libopus",
                    "-b:a",
                    "96k",
                    "-f",
                    "ogg",
                    str(asset),
                ],
                input=wav,
                capture_output=True,
                check=True,
            )
            del enc
            raw_bytes = asset.read_bytes()

            async def _run() -> tuple[parody.RenderedParody, Any]:
                rendered = await parody.render_parody_song(
                    parody.CLUBHOUSE_SONG,
                    Voice("am_adam", 0, 1.0),
                    audio_dir=Path(tmp),
                )
                clip = await parody.encode_parody_clip(rendered)
                return rendered, clip

            rendered, clip = asyncio.run(_run())
            self.assertEqual(rendered.source, "studio")
            self.assertTrue(rendered.has_vocals)
            self.assertEqual(len(rendered.pcm48) % kokoro_audio.VOICE_FRAME_BYTES, 0)
            self.assertGreater(len(rendered.pcm48), 0)
            self.assertEqual(clip.data, raw_bytes)

    def test_rendered_vocals_track_target_melody_on_key(self) -> None:
        """External F0 oracle: verify TD-PSOLA vocals lock within 35 cents of key."""
        for song in parody.PARODY_SONGS:
            phrase = song.phrases[0]
            for base_f0 in (140.0, 215.0):
                spoken = _make_voice_like_wav(
                    base_f0,
                    seconds=max(0.8, phrase.beats * song.sec_per_beat * 0.75),
                    words=len(phrase.words),
                )
                tuned = parody.render_phrase_vocal_wav(
                    spoken, phrase, song.sec_per_beat
                )
                err_cents = parody.measure_phrase_pitch_error_cents(
                    tuned, phrase, song.sec_per_beat
                )
                self.assertLess(
                    err_cents,
                    35.0,
                    f"{song.key} (f0={base_f0}) err {err_cents:.1f} cents >= 35",
                )

    def test_mastered_opus_telemetry_via_ffprobe_and_ebur128(self) -> None:
        """External ffprobe + ffmpeg ebur128 oracle on rendered Opus clips."""
        worker = FakeParodyWorker(f0_hz=155.0)
        voice = Voice("am_adam", 0, 1.0)

        async def _run() -> list[tuple[parody.ParodySong, parody.RenderedParody, Any]]:
            out = []
            for song in parody.PARODY_SONGS:
                rendered = await parody.render_parody_song(song, voice, worker=worker)
                clip = await parody.encode_parody_clip(rendered)
                out.append((song, rendered, clip))
            return out

        results = asyncio.run(_run())
        for song, rendered, clip in results:
            self.assertTrue(rendered.has_vocals)
            self.assertEqual(len(rendered.pcm48) % kokoro_audio.VOICE_FRAME_BYTES, 0)
            self.assertTrue(clip.data.startswith(b"OggS"))
            self.assertGreater(clip.duration, 10.0)

            probe = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "a:0",
                    "-show_entries",
                    "stream=codec_name,sample_rate,channels",
                    "-of",
                    "json",
                    "pipe:0",
                ],
                input=clip.data,
                capture_output=True,
                check=True,
            )
            stream = json.loads(probe.stdout)["streams"][0]
            self.assertEqual(stream["codec_name"], "opus")
            self.assertEqual(int(stream["sample_rate"]), 48000)
            self.assertEqual(int(stream["channels"]), 2)

            ebur = subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-i",
                    "pipe:0",
                    "-af",
                    "ebur128=peak=true",
                    "-f",
                    "null",
                    "-",
                ],
                input=rendered.wav48,
                capture_output=True,
                check=True,
            )
            stderr = ebur.stderr.decode("utf-8", errors="replace")
            lufs_matches = re.findall(r"I:\s+(-?\d+(?:\.\d+)?)\s+LUFS", stderr)
            tp_matches = re.findall(r"Peak:\s+(-?\d+(?:\.\d+)?)\s+dBFS", stderr)
            self.assertTrue(
                lufs_matches, f"Missing LUFS in ebur128 output for {song.key}"
            )
            self.assertTrue(
                tp_matches, f"Missing True Peak in ebur128 output for {song.key}"
            )
            lufs = float(lufs_matches[-1])
            true_peak = float(tp_matches[-1])
            self.assertGreaterEqual(lufs, -16.5, f"{song.key} too quiet: {lufs} LUFS")
            self.assertLessEqual(lufs, -12.0, f"{song.key} too loud: {lufs} LUFS")
            self.assertLessEqual(
                true_peak, -0.5, f"{song.key} true peak too hot: {true_peak} dBTP"
            )


class ParodyCommandTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        parody.clear_parody_cache()
        self._empty_dir = tempfile.TemporaryDirectory()
        self._orig_env = os.environ.get("CAPY_PARODY_DIR")
        os.environ["CAPY_PARODY_DIR"] = self._empty_dir.name

    def tearDown(self) -> None:
        if self._orig_env is None:
            os.environ.pop("CAPY_PARODY_DIR", None)
        else:
            os.environ["CAPY_PARODY_DIR"] = self._orig_env
        self._empty_dir.cleanup()

    async def test_parody_no_args_shows_picker_card(self) -> None:
        tts = TTS(FakeParodyWorker())
        ctx, _, _ = _make_fake_ctx(in_vc=True)
        with patch.object(ui, "show", new=AsyncMock()) as show_mock:
            await tts._run_parody(ctx, "")
        show_mock.assert_awaited_once()
        card = show_mock.call_args.args[1]
        text = "\n".join(card.pages)
        for song in parody.PARODY_SONGS:
            self.assertIn(song.key, text)
        for page_btns in card.page_actions:
            self.assertLessEqual(len(page_btns) + 2, 25)

    async def test_clubhouse_alias_plays_in_vc_and_encourages_join(self) -> None:
        worker = FakeParodyWorker()
        tts = TTS(worker)
        ctx, vc_channel, _ = _make_fake_ctx(in_vc=True, invoked_with="clubhouse")
        played_chunks: list[bytes] = []

        async def _fake_play_pcm(_vc: Any, pcm: bytes) -> None:
            played_chunks.append(pcm)

        with (
            patch.object(tts, "_play_pcm", side_effect=_fake_play_pcm),
            patch.object(ui, "show", new=AsyncMock()) as show_mock,
        ):
            await tts.parody.callback(tts, ctx, text="")
            task = tts._parody_tasks.get(ctx.guild.id)
            if task is not None:
                await task

        self.assertEqual(len(played_chunks), 1)
        self.assertGreater(len(played_chunks[0]), 0)
        ctx.message.add_reaction.assert_awaited_once()
        show_mock.assert_awaited_once()
        card_text = show_mock.call_args.args[1].pages[0]
        self.assertIn("Capyslop Clubhouse", card_text)
        self.assertIn(f"<#{vc_channel.id}>", card_text)
        self.assertIn("Capyslop", card_text)

    async def test_outside_vc_uploads_voice_note_and_posts_cta(self) -> None:
        worker = FakeParodyWorker()
        tts = TTS(worker)
        ctx, _, _ = _make_fake_ctx(in_vc=False)
        with (
            patch("friendbot.tts.upload", new=AsyncMock()) as upload_mock,
            patch.object(ui, "show", new=AsyncMock()) as show_mock,
        ):
            await tts._run_parody(ctx, "iloveyou")
        upload_mock.assert_awaited_once()
        clip = upload_mock.call_args.args[1]
        self.assertTrue(clip.data.startswith(b"OggS"))
        show_mock.assert_awaited_once()
        self.assertIn("I Love You (Capy Edition)", show_mock.call_args.args[1].pages[0])

    async def test_vc_flag_outside_vc_gives_actionable_error(self) -> None:
        tts = TTS(FakeParodyWorker())
        ctx, _, _ = _make_fake_ctx(in_vc=False)
        with patch.object(ui, "show", new=AsyncMock()) as show_mock:
            await tts._run_parody(ctx, "--vc barney")
        show_mock.assert_awaited_once()
        self.assertIn("Join a voice channel", show_mock.call_args.args[1].pages[0])

    async def test_double_trigger_and_skip_cancel_cleanly(self) -> None:
        tts = TTS(FakeParodyWorker())
        ctx, _, _ = _make_fake_ctx(in_vc=True)
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def _blocking_play(_vc: Any, _pcm: bytes) -> None:
            started.set()
            try:
                await asyncio.sleep(30.0)
            except asyncio.CancelledError:
                cancelled.set()
                raise

        with (
            patch.object(tts, "_play_pcm", side_effect=_blocking_play),
            patch.object(ui, "show", new=AsyncMock()),
        ):
            await tts._run_parody(ctx, "barney")
            await asyncio.wait_for(started.wait(), timeout=2.0)
            first_task = tts._parody_tasks.get(ctx.guild.id)
            self.assertIsNotNone(first_task)

            # Skip should cancel the running parody cleanly
            await tts.skip.callback(tts, ctx, mode="")
            await asyncio.wait_for(cancelled.wait(), timeout=2.0)
            if first_task is not None:
                with self.assertRaises(asyncio.CancelledError):
                    await first_task

    async def test_worker_failure_falls_back_to_instrumental_gracefully(self) -> None:
        tts = TTS(FakeParodyWorker(fail=True))
        ctx, _, _ = _make_fake_ctx(in_vc=True)
        played: list[bytes] = []

        async def _fake_play_pcm(_vc: Any, pcm: bytes) -> None:
            played.append(pcm)

        with (
            patch.object(tts, "_play_pcm", side_effect=_fake_play_pcm),
            patch.object(ui, "show", new=AsyncMock()) as show_mock,
        ):
            await tts._run_parody(ctx, "barney")
            task = tts._parody_tasks.get(ctx.guild.id)
            if task is not None:
                await task

        self.assertEqual(len(played), 1)
        self.assertIn("Instrumental melody", show_mock.call_args.args[1].pages[0])

    async def test_help_and_slash_registration(self) -> None:
        self.assertIn("parody", help_mod.TOPICS["🔊 Voice"])
        self.assertTrue(hasattr(slash.Slash, "slash_parody"))
        cmd = cast(Any, slash.Slash.slash_parody)
        self.assertEqual(cmd.name, "parody")
        default_choices = await slash.parody_song_autocomplete(MagicMock(), "")
        self.assertLessEqual(len(default_choices), 25)
        self.assertEqual(default_choices[0].value, "random")
        nye_choices = await slash.parody_song_autocomplete(MagicMock(), "science")
        self.assertIn("billnye", {c.value for c in nye_choices})
        hakuna_choices = await slash.parody_song_autocomplete(MagicMock(), "lion")
        self.assertIn("hakuna", {c.value for c in hakuna_choices})


class ParodyStudioTests(unittest.IsolatedAsyncioTestCase):
    def test_all_studio_prompts_are_ip_clean_and_registered(self) -> None:
        self.assertEqual(
            set(parody_studio.STUDIO_PROMPTS),
            {
                "spongebob",
                "babyshark",
                "wheels",
                "bob",
                "oldmacdonald",
                "phineas",
                "pokemon",
                "dora",
                "letitgo",
                "twinkle",
                "pawpatrol",
                "thomas",
                "bluey",
                "peppa",
                "rowboat",
                "happy",
                "bingo",
                "scooby",
                "teentitans",
                "arthur",
                "billnye",
                "hakuna",
                "adventuretime",
                "underthesea",
                "hokeypokey",
                "headshoulders",
                "spider",
            },
        )
        for key, spec in parody_studio.STUDIO_PROMPTS.items():
            self.assertIn(key, parody.PARODY_BY_KEY)
            self.assertEqual(
                parody_studio.check_prompt_ip_clean(spec.prompt),
                [],
                f"Studio prompt {key!r} leaked copyrighted terms",
            )
            self.assertIn("Lyrics:", spec.prompt)
            self.assertIn("capy", spec.prompt.casefold())

    async def test_multi_key_failover_and_two_pass_loudnorm_mastering(self) -> None:
        # Build a quiet 26s 44.1 kHz WAV so the mastering pass must both boost
        # loudness to -14 LUFS and resample 44.1 kHz -> 48 kHz stereo Opus.
        wav44 = _make_voice_like_wav(196.0, seconds=26.0, rate=44100, words=8)
        audio_b64 = base64.b64encode(wav44).decode("ascii")
        seen_keys: list[str] = []

        async def _handler(request: web.Request) -> web.Response:
            self.assertEqual(
                request.headers.get("Api-Revision"), parody_studio.API_REVISION
            )
            key = request.headers.get("x-goog-api-key", "")
            seen_keys.append(key)
            if key == "free-key":
                return web.json_response(
                    {
                        "error": {
                            "message": "Rate limit exceeded (limit: 0 on Free Tier)."
                        }
                    },
                    status=429,
                )
            if key == "busy-paid-key":
                return web.json_response(
                    {"error": {"message": "Quota exceeded"}},
                    status=429,
                    headers={"Retry-After": "15"},
                )
            return web.json_response(
                {
                    "id": "int_test_spongebob",
                    "status": "completed",
                    "steps": [
                        {
                            "type": "model_output",
                            "content": [
                                {
                                    "type": "text",
                                    "text": "[Chorus]\nCapyslop Pondpants!",
                                },
                                {
                                    "type": "audio",
                                    "mime_type": "audio/wav",
                                    "data": audio_b64,
                                },
                            ],
                        }
                    ],
                }
            )

        app = web.Application()
        app.router.add_post("/v1beta/interactions", _handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        try:
            sockets = site._server.sockets  # type: ignore[union-attr]
            port = sockets[0].getsockname()[1]
            url = f"http://127.0.0.1:{port}/v1beta/interactions"
            pool = parody_studio.PaidKeyPool(
                ["free-key", "busy-paid-key", "healthy-paid-key"]
            )
            with tempfile.TemporaryDirectory() as tmp:
                out_path, generated, metrics = (
                    await parody_studio.generate_and_install_song(
                        "spongebob",
                        pool,
                        audio_dir=Path(tmp),
                        interactions_url=url,
                    )
                )
                self.assertEqual(
                    seen_keys, ["free-key", "busy-paid-key", "healthy-paid-key"]
                )
                self.assertEqual(generated.key_index, 2)
                self.assertIn("Capyslop Pondpants", generated.returned_lyrics)
                self.assertTrue(out_path.is_file())
                self.assertTrue((Path(tmp) / "spongebob.lyrics.txt").is_file())
                self.assertEqual(metrics.codec_name, "opus")
                self.assertEqual(metrics.sample_rate, 48000)
                self.assertEqual(metrics.channels, 2)
                self.assertGreaterEqual(metrics.integrated_lufs, -15.5)
                self.assertLessEqual(metrics.integrated_lufs, -12.5)
                self.assertLessEqual(metrics.true_peak_db, -1.0)
        finally:
            await runner.cleanup()


if __name__ == "__main__":
    unittest.main()
