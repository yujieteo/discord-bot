from __future__ import annotations

import io
import math
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from friendbot import karaoke, karaoke_dsp, karaoke_synth, midi_score
from friendbot.karaoke_dsp import F0Contour, LyricLine, WordTiming
from friendbot.karaoke_synth import KaraokePhrase
from friendbot.midi_score import (
    NOTE_TYPE_ATTACK,
    NOTE_TYPE_REST,
    NOTE_TYPE_SLUR,
    ScoreSegment,
    build_midi_bytes_from_segment,
    compute_octave_shift,
    detect_score_language,
    parse_inline_score,
    parse_midi_bytes,
    segments_from_rosvot_and_lyrics,
)
from friendbot.singer_worker import SoulXSingerClient
from friendbot.speech import Clip
from friendbot.tts import TTS


def _make_sine_wav(freq_hz: float, dur_sec: float, sr: int = 24000) -> bytes:
    n = max(1, round(dur_sec * sr))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n):
            val = round(0.45 * 32767 * math.sin(2.0 * math.pi * freq_hz * i / sr))
            frames.extend(int(val).to_bytes(2, "little", signed=True))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


class MidiScoreTests(unittest.TestCase):
    def test_inline_score_parses_bpm_notes_slurs_and_rests(self) -> None:
        seg, bpm, has_explicit = parse_inline_score(
            "bpm=120 C4/0.5:hap D4/0.5:py E4-D4-C4/1.5:love R/0.5 G4/1:you"
        )
        self.assertEqual(bpm, 120.0)
        self.assertTrue(has_explicit)
        self.assertEqual(seg.language, "English")

        # Leading + trailing <SP> pads plus explicit rest & 3-note melisma
        pitches = [n.pitch for n in seg.notes]
        types = [n.note_type for n in seg.notes]
        texts = [n.text for n in seg.notes]
        self.assertEqual(pitches, [0, 60, 62, 64, 62, 60, 0, 67, 0])
        self.assertEqual(
            types,
            [
                NOTE_TYPE_REST,
                NOTE_TYPE_ATTACK,
                NOTE_TYPE_ATTACK,
                NOTE_TYPE_ATTACK,
                NOTE_TYPE_SLUR,
                NOTE_TYPE_SLUR,
                NOTE_TYPE_REST,
                NOTE_TYPE_ATTACK,
                NOTE_TYPE_REST,
            ],
        )
        self.assertEqual(
            texts,
            ["<SP>", "hap", "py", "love", "love", "love", "<SP>", "you", "<SP>"],
        )

        meta = seg.to_soulx_metadata()
        self.assertEqual(len(str(meta["duration"]).split()), len(seg.notes))
        self.assertEqual(len(str(meta["note_pitch"]).split()), len(seg.notes))
        self.assertEqual(len(str(meta["note_type"]).split()), len(seg.notes))
        self.assertGreater(len(str(meta["f0"]).split()), 10)

    def test_language_detection_english_mandarin_cantonese(self) -> None:
        self.assertEqual(detect_score_language("hello world"), "English")
        self.assertEqual(detect_score_language("我想你"), "Mandarin")
        self.assertEqual(detect_score_language("我喺度等你嘅"), "Cantonese")
        self.assertEqual(detect_score_language("hello", "zh"), "Mandarin")
        self.assertEqual(detect_score_language("hello", "yue"), "Cantonese")

    def test_midi_smf_roundtrip_preserves_pitches_slurs_and_timing(self) -> None:
        seg, bpm, _ = parse_inline_score(
            "bpm=120 C4/0.5:do D4/0.5:re E4-G4/1.0:mi R/0.5 C5/1.0:high"
        )
        raw_midi = build_midi_bytes_from_segment(seg, bpm=bpm)
        self.assertTrue(raw_midi.startswith(b"MThd"))
        parsed = parse_midi_bytes(raw_midi)
        self.assertEqual(len(parsed), 1)
        out = parsed[0]
        sung = [n for n in out.notes if n.note_type != NOTE_TYPE_REST]
        self.assertEqual([n.pitch for n in sung], [60, 62, 64, 67, 72])
        self.assertEqual(
            [n.note_type for n in sung],
            [
                NOTE_TYPE_ATTACK,
                NOTE_TYPE_ATTACK,
                NOTE_TYPE_ATTACK,
                NOTE_TYPE_SLUR,
                NOTE_TYPE_ATTACK,
            ],
        )
        self.assertEqual([n.text for n in sung], ["do", "re", "mi", "mi", "high"])

    def test_octave_shift_is_always_integer_octave_locked(self) -> None:
        for song_midi in (36, 48, 55, 60, 65, 74, 84):
            shift = compute_octave_shift([song_midi], 65.0)
            self.assertEqual(shift % 12, 0)
            shifted = song_midi + shift
            self.assertGreaterEqual(shifted, 43.0)
            self.assertLessEqual(shifted, 84.0)
        # 55 (G3) shifted toward 65 (F4) should go up +12 (G4=67), never +10!
        self.assertEqual(compute_octave_shift([55], 65.0), 12)
        # 60 (C4) shifted toward 65 (F4) stays at 0 (dist 5 < dist 7)
        self.assertEqual(compute_octave_shift([60], 65.0), 0)

    def test_rosvot_to_lyrics_creates_melismas_and_preserves_spans(self) -> None:
        rosvot_notes = [
            (1.00, 1.30, 60),
            (1.30, 1.55, 62),
            (1.55, 1.90, 64),
            (2.20, 2.70, 67),
        ]
        lyric_lines = [
            (
                "love you",
                1.00,
                2.70,
                [
                    ("love", 1.00, 1.90),  # spans 3 ROSVOT notes -> attack + 2 slurs!
                    ("you", 2.20, 2.70),  # gap 0.30s -> explicit <SP> rest
                ],
            )
        ]
        segs = segments_from_rosvot_and_lyrics(rosvot_notes, lyric_lines)
        self.assertEqual(len(segs), 1)
        sung = [n for n in segs[0].notes if n.note_type != NOTE_TYPE_REST]
        self.assertEqual([n.pitch for n in sung], [60, 62, 64, 67])
        self.assertEqual(
            [n.note_type for n in sung],
            [NOTE_TYPE_ATTACK, NOTE_TYPE_SLUR, NOTE_TYPE_SLUR, NOTE_TYPE_ATTACK],
        )
        self.assertEqual([n.text for n in sung], ["love", "love", "love", "you"])
        rests = [n for n in segs[0].notes if n.note_type == NOTE_TYPE_REST]
        # Leading pad + mid-gap rest + trailing pad
        self.assertEqual(len(rests), 3)


class SoulXClientAndWiringTests(unittest.IsolatedAsyncioTestCase):
    async def test_client_json_lines_ipc_roundtrip(self) -> None:
        mock_script = (
            "import base64, io, json, sys, wave\n"
            "buf = io.BytesIO()\n"
            "with wave.open(buf, 'wb') as wf:\n"
            "    wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(24000)\n"
            "    wf.writeframes(b'\\x00\\x00' * 4800)\n"
            "wav_b64 = base64.b64encode(buf.getvalue()).decode('ascii')\n"
            "banner = {'ready': True, 'device': 'cpu', 'n_steps': 8}\n"
            "sys.stdout.write(json.dumps(banner) + '\\n')\n"
            "sys.stdout.flush()\n"
            "for line in sys.stdin:\n"
            "    req = json.loads(line)\n"
            "    act = req.get('action')\n"
            "    if act == 'ping':\n"
            "        resp = {'ok': True, 'device': 'cpu', 'peak_rss_mb': 123.0}\n"
            "    elif act == 'synthesize_score':\n"
            "        resp = {'ok': True, 'wav_base64': wav_b64, 'sample_rate': 24000, "
            "'duration_sec': 0.2, 'pitch_shift': req.get('pitch_shift', 0)}\n"
            "    elif act == 'preprocess_karaoke':\n"
            "        resp = {'ok': True, 'backend': 'soulx-roformer+rmvpe', "
            "'instrumental_path': '/tmp/inst.wav', 'vocal_path': '/tmp/vox.wav', "
            "'duration_sec': 1.0, 'f0_hop_sec': 0.02, 'f0_hz': [261.6]*50, "
            "'rosvot_notes': [[0.1, 0.5, 60]]}\n"
            "    else:\n"
            "        resp = {'ok': False, 'error': 'bad'}\n"
            "    resp['id'] = req.get('id')\n"
            "    sys.stdout.write(json.dumps(resp) + '\\n')\n"
            "    sys.stdout.flush()\n"
        )
        client = SoulXSingerClient(command=[sys.executable, "-c", mock_script])
        self.assertTrue(client.available())
        try:
            pong = await client.ping()
            self.assertTrue(pong["ok"])

            seg, _, _ = parse_inline_score("C4/0.5:test")
            wav_bytes, meta = await client.synthesize_score_wav([seg], pitch_shift=12)
            self.assertTrue(wav_bytes.startswith(b"RIFF"))
            self.assertEqual(meta["pitch_shift"], 12)

            prep = await client.preprocess_karaoke(
                Path("/tmp/in.wav"), Path("/tmp/out")
            )
            self.assertEqual(prep.backend, "soulx-roformer+rmvpe")
            self.assertEqual(prep.rosvot_notes, ((0.1, 0.5, 60),))
        finally:
            await client.close()

    async def test_karaoke_phrase_soulx_enforces_octave_lock_and_exact_frame(
        self,
    ) -> None:
        calls: list[dict[str, object]] = []

        class FakeSoulX:
            def available(self) -> bool:
                return True

            async def synthesize_score_wav(
                self,
                segments: list[ScoreSegment] | tuple[ScoreSegment, ...],
                *,
                voice: str = "en",
                control: str = "score",
                auto_shift: bool = False,
                pitch_shift: int = 0,
                octave_lock: bool = False,
                n_steps: int | None = None,
                cfg: float = 3.0,
            ) -> tuple[bytes, dict[str, object]]:
                calls.append(
                    {
                        "segments": segments,
                        "control": control,
                        "auto_shift": auto_shift,
                        "pitch_shift": pitch_shift,
                        "octave_lock": octave_lock,
                    }
                )
                return _make_sine_wav(261.63, 1.2), {"ok": True}

        line = LyricLine(
            text="blinding lights",
            start_sec=10.0,
            end_sec=11.0,
            words=(
                WordTiming("blinding", 10.0, 10.5),
                WordTiming("lights", 10.5, 11.0),
            ),
        )
        phrase = KaraokePhrase(
            phrase_index=2, start_sec=10.0, end_sec=11.0, lines=(line,)
        )
        f0 = F0Contour(hop_sec=0.02, hz=(261.63,) * 600, rate=24000)
        clip = await karaoke_synth.synthesize_karaoke_phrase_soulx(
            FakeSoulX(),  # type: ignore[arg-type]
            phrase,
            f0,
            [(10.0, 10.5, 60), (10.5, 11.0, 58)],
            pitch_shift=12,
            octave_lock=True,
        )
        self.assertIsNotNone(clip)
        assert clip is not None
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["control"], "score")
        self.assertFalse(calls[0]["auto_shift"])
        self.assertEqual(calls[0]["pitch_shift"], 12)
        # Rebased near frame 0 while scheduled around t=9.84s (10.0 - 0.16s pad)
        rebased = calls[0]["segments"][0]  # type: ignore[index]
        assert isinstance(rebased, ScoreSegment)
        self.assertLess(rebased.start_ms, 20)
        self.assertEqual(
            clip.start_frame, round((10.0 - midi_score.PAD_REST_SEC) / 0.02)
        )
        self.assertEqual(len(clip.pcm48_stereo) % karaoke_synth.FRAME_BYTES, 0)

    def test_karaoke_args_parses_gemini_flag(self) -> None:
        parsed = karaoke.parse_karaoke_args("Blinding Lights --gemini --text")
        self.assertEqual(parsed.query, "Blinding Lights")
        self.assertTrue(parsed.use_gemini_flag)
        self.assertTrue(parsed.text_only)

    async def test_sing_routes_mid_attachment_to_soulx_singer(self) -> None:
        seg, _, _ = parse_inline_score("bpm=120 C4/0.5:hi E4/0.5:there")
        raw_mid = build_midi_bytes_from_segment(seg, bpm=120.0)

        fake_worker = SimpleNamespace(
            start=AsyncMock(),
            synthesize_pcm=AsyncMock(return_value=b"\x00" * 3840),
            synthesize_sing_pcm=AsyncMock(return_value=b"\x00" * 3840),
            synthesize_sing_ogg=AsyncMock(
                return_value=Clip(b"ogg", duration=1.0, waveform=b"\x01")
            ),
        )
        soulx_calls: list[dict[str, object]] = []

        class FakeSoulX:
            def available(self) -> bool:
                return True

            async def synthesize_score_pcm(self, segments, **kwargs):
                soulx_calls.append({"mode": "pcm", "segments": segments, **kwargs})
                return b"\x00" * 3840

            async def synthesize_score_ogg(self, segments, **kwargs):
                soulx_calls.append({"mode": "ogg", "segments": segments, **kwargs})
                return Clip(b"soulx-ogg", duration=1.0, waveform=b"\x02")

            async def close(self) -> None:
                return None

        tts = TTS(fake_worker, singer=FakeSoulX())  # type: ignore[arg-type]
        sent_clips: list[Clip] = []

        async def fake_send_note(_ctx, make_clip, *, fallback=None):
            _ = fallback
            sent_clips.append(await make_clip())
            return True

        tts._send_voice_note = fake_send_note  # type: ignore[method-assign]

        att = SimpleNamespace(
            filename="melody.mid",
            size=len(raw_mid),
            read=AsyncMock(return_value=raw_mid),
        )
        ctx = SimpleNamespace(
            guild=SimpleNamespace(id=1, voice_client=None),
            channel=SimpleNamespace(id=7),
            author=SimpleNamespace(id=42, voice=None),
            message=SimpleNamespace(id=99, attachments=[att], mentions=[]),
        )
        await tts._run_sing(ctx, "")  # type: ignore[arg-type]
        self.assertEqual(len(soulx_calls), 1)
        self.assertEqual(soulx_calls[0]["mode"], "ogg")
        self.assertEqual(soulx_calls[0]["control"], "score")
        self.assertFalse(soulx_calls[0]["auto_shift"])
        self.assertEqual(len(sent_clips), 1)
        self.assertEqual(sent_clips[0].data, b"soulx-ogg")

    def test_build_analysis_from_stems_preserves_rosvot_and_rmvpe(self) -> None:
        vox = _make_sine_wav(261.63, 2.0, sr=24000)
        with tempfile.TemporaryDirectory() as td:
            _ = td
            # Stereo 48 kHz instrumental stub
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(48000)
                wf.writeframes(b"\x00\x00\x00\x00" * 96000)
            inst = buf.getvalue()
        f0 = F0Contour(hop_sec=0.02, hz=(261.63,) * 100, rate=24000)
        analysis = karaoke_dsp.build_analysis_from_stems(
            vox,
            inst,
            2.0,
            "[00:00.20] hello world\n[00:01.20] sing along",
            f0=f0,
            rosvot_notes=[(0.2, 1.0, 60), (1.2, 1.9, 64)],
            backend="soulx-roformer+rmvpe+rosvot",
        )
        self.assertEqual(analysis.backend, "soulx-roformer+rmvpe+rosvot")
        self.assertEqual(analysis.rosvot_notes, ((0.2, 1.0, 60), (1.2, 1.9, 64)))
        self.assertEqual(len(analysis.f0.hz), 100)
        self.assertEqual(len(analysis.lines), 2)

    def test_worker_seq_parsers_handle_str_and_mutated_lists(self) -> None:
        from singer import worker as singer_worker_mod

        self.assertEqual(
            singer_worker_mod._parse_float_seq("0.16 0.25 0.50"),
            [0.16, 0.25, 0.50],
        )
        self.assertEqual(
            singer_worker_mod._parse_float_seq([0.16, 0.25, 0.50]),
            [0.16, 0.25, 0.50],
        )
        self.assertEqual(singer_worker_mod._parse_int_seq("1 2 3"), [1, 2, 3])
        self.assertEqual(singer_worker_mod._parse_int_seq([1, 2, 3]), [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
