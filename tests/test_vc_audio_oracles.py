from __future__ import annotations

import asyncio
import base64
import io
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import unittest
import wave
from array import array
from typing import cast
from unittest.mock import patch

import discord
from aiohttp import web

from friendbot import (
    autotune,
    gemini_live,
    kokoro,
    kokoro_audio,
    sfx,
    speech,
    tts,
    voice_filters,
)
from friendbot.personas import Voice
from friendbot.voice_mixer import (
    FRAME_BYTES,
    GuildAudioHub,
    NonBlockingAudioSource,
    VoiceMixer,
)
from speech import worker as speech_worker

FFMPEG = os.environ.get("KOKORO_FFMPEG", "ffmpeg")
FFPROBE = os.environ.get("KOKORO_FFPROBE", "ffprobe")


def _make_speech_like_wav(
    seconds: float = 1.6,
    rate: int = 24000,
    base_f0: float = 175.0,
    amp: float = 0.38,
) -> bytes:
    """Multi-syllable speech-like signal with vowel formants and pitch contour."""
    n = int(rate * seconds)
    samples = array("h", (0,)) * n
    phase = 0.0
    for i in range(n):
        t = i / rate
        syll_pos = (t * 2.5) % 1.0
        if syll_pos > 0.82:
            env = 0.0
        elif syll_pos < 0.06:
            env = syll_pos / 0.06
        elif syll_pos > 0.74:
            env = (0.82 - syll_pos) / 0.08
        else:
            env = 1.0
        f0 = base_f0 * (1.0 + 0.12 * math.sin(2.0 * math.pi * 0.7 * t))
        phase += 2.0 * math.pi * f0 / rate
        val = 0.0
        for h in range(1, 14):
            freq = h * f0
            if freq >= rate * 0.45:
                break
            g1 = math.exp(-0.5 * ((freq - 520.0) / 180.0) ** 2)
            g2 = 0.7 * math.exp(-0.5 * ((freq - 1480.0) / 260.0) ** 2)
            g3 = 0.35 * math.exp(-0.5 * ((freq - 2650.0) / 350.0) ** 2)
            w = (0.15 + g1 + g2 + g3) / (h**0.65)
            val += w * math.sin(h * phase)
        samples[i] = max(-32768, min(32767, round(val * env * amp * 16000.0)))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        audio.writeframes(samples.tobytes())
    return buf.getvalue()


def _ebur128(
    pcm_bytes: bytes, *, rate: int = 48000, channels: int = 2
) -> tuple[float, float, int]:
    proc = subprocess.run(
        [
            FFMPEG,
            "-hide_banner",
            "-f",
            "s16le",
            "-ar",
            str(rate),
            "-ac",
            str(channels),
            "-i",
            "pipe:0",
            "-af",
            "ebur128=peak=true",
            "-f",
            "null",
            "-",
        ],
        input=pcm_bytes,
        capture_output=True,
        check=True,
    )
    err = proc.stderr.decode("utf-8", errors="replace")
    lufs_vals = re.findall(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", err)
    tp_vals = re.findall(r"Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS", err)
    lufs = float(lufs_vals[-1])
    tp = float(tp_vals[-1])
    samps = array("h")
    samps.frombytes(pcm_bytes)
    clipped = sum(1 for v in samps if v <= -32767 or v >= 32767)
    return lufs, tp, clipped


class BroadcastLoudnessAndDspOracles(unittest.IsolatedAsyncioTestCase):
    async def test_all_filters_voice_notes_and_sfx_hit_broadcast_lufs_and_true_peak(
        self,
    ) -> None:
        if shutil.which(FFMPEG) is None or shutil.which(FFPROBE) is None:
            self.skipTest("ffmpeg/ffprobe not installed")
        wav = _make_speech_like_wav(seconds=1.6)
        dry_pcm = kokoro_audio.to_voice_pcm(wav)
        dry_lufs, dry_tp, dry_clip = _ebur128(dry_pcm)
        assert -19.0 <= dry_lufs <= -17.0
        assert dry_tp <= -1.0
        assert dry_clip == 0

        for flt in voice_filters.VOICE_FILTERS:
            fwav = await voice_filters.apply_filter_wav(wav, flt.key, FFMPEG)
            fpcm = kokoro_audio.to_voice_pcm(fwav)
            lufs, tp, clipped = _ebur128(fpcm)
            assert -19.0 <= lufs <= -17.0, f"{flt.key} LUFS out of range: {lufs}"
            assert tp <= -1.0, f"{flt.key} true peak exceeded -1 dBTP: {tp}"
            assert clipped == 0, f"{flt.key} clipped {clipped} samples"
            if flt.key == "cavern":
                assert len(fpcm) > len(dry_pcm) + 48000 * 4 * 0.5

        # Voice note (.ogg Opus) bitstream validation + loudness check
        clip = await kokoro.encode(wav, FFMPEG)
        with tempfile.NamedTemporaryFile(suffix=".ogg") as tmp:
            tmp.write(clip.data)
            tmp.flush()
            probe = subprocess.run(
                [
                    FFPROBE,
                    "-v",
                    "error",
                    "-show_entries",
                    "stream=codec_name,sample_rate,channels:format=duration",
                    "-of",
                    "json",
                    tmp.name,
                ],
                capture_output=True,
                check=True,
            )
        info = json.loads(probe.stdout.decode("utf-8"))
        stream = info["streams"][0]
        assert stream["codec_name"] == "opus"
        assert int(stream["sample_rate"]) == 48000
        assert int(stream["channels"]) == 1
        ff_dur = float(info["format"]["duration"])
        assert abs(ff_dur - clip.duration) < 0.08

        dec = subprocess.run(
            [
                FFMPEG,
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                "pipe:0",
                "-f",
                "s16le",
                "-ar",
                "48000",
                "-ac",
                "1",
                "pipe:1",
            ],
            input=clip.data,
            capture_output=True,
            check=True,
        )
        vn_lufs, vn_tp, vn_clip = _ebur128(dec.stdout, rate=48000, channels=1)
        assert -19.0 <= vn_lufs <= -17.0
        assert vn_tp <= -1.0
        assert vn_clip == 0

        # SFX calibration check
        for fn in (
            sfx.intro_fanfare,
            sfx.correct_chime,
            sfx.wrong_buzzer,
            sfx.drumroll,
            sfx.victory_fanfare,
        ):
            s_lufs, s_tp, s_clip = _ebur128(fn())
            assert -19.0 <= s_lufs <= -17.0
            assert s_tp <= -1.0
            assert s_clip == 0

    def test_polyphase_upsampler_rejects_aliasing_by_over_60_db(self) -> None:
        rate = 24000
        n = 4800
        mono = array(
            "h",
            (
                round(14000 * math.sin(2.0 * math.pi * 10000.0 * i / rate))
                for i in range(n)
            ),
        )
        pcm48 = kokoro_audio.raw_mono_to_voice_pcm(mono.tobytes(), rate)
        samps = array("h")
        samps.frombytes(pcm48)
        left = samps[0::2]
        win_n = 4096
        seg = left[512 : 512 + win_n]

        def goertzel_db(freq: float) -> float:
            re_s = 0.0
            im_s = 0.0
            for idx, x in enumerate(seg):
                w = 0.5 * (1.0 - math.cos(2.0 * math.pi * idx / win_n))
                ang = 2.0 * math.pi * freq * idx / 48000.0
                re_s += x * w * math.cos(ang)
                im_s += x * w * math.sin(ang)
            return 20.0 * math.log10(max(math.hypot(re_s, im_s), 1e-9))

        rejection = goertzel_db(14000.0) - goertzel_db(10000.0)
        assert rejection < -60.0, (
            f"expected < -60 dB image rejection, got {rejection:.1f} dB"
        )

        # Stateful streaming converter also stays clean across 100 ms chunks
        conv = kokoro_audio.StreamingPcmConverter(24000, fixed_gain=1.0)
        raw = mono.tobytes()
        streamed = b"".join(
            conv.convert_chunk(raw[i : i + 2400], 24000)
            for i in range(0, len(raw), 2400)
        )
        assert len(streamed) == len(raw) * 4


class RealTimeVoiceMixerOracles(unittest.IsolatedAsyncioTestCase):
    async def test_mixer_never_blocks_on_stalling_speech_or_blocking_music(
        self,
    ) -> None:
        loop = asyncio.get_running_loop()
        mixer = VoiceMixer(idle_grace_frames=10)

        class SlowMusic(discord.AudioSource):
            def __init__(self) -> None:
                self.i = 0

            def read(self) -> bytes:
                # Simulate occasional 15 ms FFmpeg pipe jitter
                if self.i % 4 == 0:
                    time.sleep(0.015)
                out = array("h", (0,)) * 1920
                for s in range(960):
                    v = round(
                        20000 * math.sin(2.0 * math.pi * 310.0 * self.i / 48000.0)
                    )
                    out[2 * s] = out[2 * s + 1] = v
                    self.i += 1
                return out.tobytes()

            def is_opus(self) -> bool:
                return False

        nb_music = NonBlockingAudioSource(SlowMusic(), max_frames=16)
        await asyncio.sleep(0.08)  # allow producer ring buffer to prime
        mixer.set_music(nb_music)

        stalling_speech = gemini_live.StreamingPCMSource(loop)
        # Push 1 frame of 713 Hz (non-integer cycles -> non-zero cut amplitude!)
        sp = array("h", (0,)) * 1920
        for s in range(960):
            v = round(22000 * math.sin(2.0 * math.pi * 713.0 * s / 48000.0))
            sp[2 * s] = sp[2 * s + 1] = v
        stalling_speech.push(sp.tobytes())
        mixer.set_speech(stalling_speech)

        read_ms: list[float] = []
        captured = bytearray()
        for _ in range(10):
            t0 = time.perf_counter()
            captured.extend(mixer.read())
            read_ms.append((time.perf_counter() - t0) * 1000.0)

        stalling_speech.abort()
        mixer.close()

        assert max(read_ms) < 5.0, (
            f"VoiceMixer.read() stalled: max={max(read_ms):.2f} ms"
        )
        if shutil.which(FFMPEG):
            _, tp, clipped = _ebur128(bytes(captured))
            assert clipped == 0
            assert tp <= -1.0

    def test_mid_peak_speech_skip_ramps_smoothly_without_hard_step_click(self) -> None:
        mixer = VoiceMixer(idle_grace_frames=5)

        class PeakSpeech(discord.AudioSource):
            def read(self) -> bytes:
                # Constant high DC (22000) -> hard cut jumps by 0.67 full scale
                return (array("h", [22000, 22000]) * 960).tobytes()

            def is_opus(self) -> bool:
                return False

        mixer.set_speech(PeakSpeech())
        f1 = mixer.read()
        mixer.stop_speech()
        f2 = mixer.read()
        mixer.close()

        s1 = array("h")
        s1.frombytes(f1)
        s2 = array("h")
        s2.frombytes(f2)
        # Boundary step between last sample of f1 and first sample of f2 must be tiny!
        boundary_step = abs(s2[0] - s1[-2]) / 32768.0
        assert boundary_step < 0.02, f"hard skip click detected: {boundary_step:.4f}"
        # And tail decays cleanly to ~0 within the frame
        assert abs(s2[-2]) < 10

    def test_hub_dynamically_switches_opus_signal_type(self) -> None:
        hub = GuildAudioHub()
        signals: list[str] = []

        class FakeEncoder:
            def set_signal_type(self, sig: str) -> None:
                signals.append(sig)

        class FakeVC:
            def __init__(self) -> None:
                self.encoder = FakeEncoder()
                self._playing = False

            def is_connected(self) -> bool:
                return True

            def is_playing(self) -> bool:
                return self._playing

            def is_paused(self) -> bool:
                return False

            def play(
                self, source: object, *, after: object = None, signal_type: str = "auto"
            ) -> None:
                signals.append(signal_type)
                self._playing = True

        vc = FakeVC()
        frame = b"\x00\x10" * (FRAME_BYTES // 2)

        class OneFrame(discord.AudioSource):
            def __init__(self) -> None:
                self.done = False

            def read(self) -> bytes:
                if self.done:
                    return b""
                self.done = True
                return frame

            def is_opus(self) -> bool:
                return False

        mixer = hub.mixer_for(42)
        mixer.set_speech(OneFrame())
        hub.ensure_playing(42, cast(discord.VoiceClient, vc))
        assert signals[-1] == "voice"

        # Music starts while AudioPlayer runs -> switches encoder to "music"
        hub.play_music(42, cast(discord.VoiceClient, vc), OneFrame())
        assert signals[-1] == "music"
        hub.shutdown_guild(42)

    def test_ducked_speech_over_music_maintains_12_db_separation(self) -> None:
        if shutil.which(FFMPEG) is None:
            self.skipTest("ffmpeg not installed")
        wav = _make_speech_like_wav(seconds=2.0)
        speech_pcm = kokoro_audio.to_voice_pcm(wav)
        # Simulated -16 LUFS music bed (1.26x louder than -18 LUFS speech)
        music_mono = kokoro_audio.raw_mono_to_voice_pcm(
            kokoro_audio.pcm(wav)[1],
            24000,
            target_lufs=-16.0 - kokoro_audio.DUAL_MONO_LUFS_OFFSET,
        )
        # Measure ducked music alone (at DUCK_MUSIC_VOLUME = 0.18) vs speech alone
        mixer = VoiceMixer()

        class BufSrc(discord.AudioSource):
            def __init__(self, data: bytes) -> None:
                self.data = data
                self.pos = 0

            def read(self) -> bytes:
                if self.pos >= len(self.data):
                    return b""
                chunk = self.data[self.pos : self.pos + FRAME_BYTES]
                self.pos += FRAME_BYTES
                return chunk

            def is_opus(self) -> bool:
                return False

        mixer.set_music(BufSrc(music_mono))
        mixer._current_music_gain = 0.18
        mixer._duck_hold_frames = 200
        ducked_music = b"".join(iter(mixer.read, b""))

        sp_lufs, _, _ = _ebur128(speech_pcm)
        mu_lufs, _, _ = _ebur128(ducked_music)
        separation = sp_lufs - mu_lufs
        assert separation >= 12.0, (
            f"expected >= 12 dB speech-over-music separation, got {separation:.1f} dB"
        )


class MultilingualAndNormalizationOracles(unittest.TestCase):
    def test_kokoro_worker_routes_all_language_prefixes_and_explicit_lang(self) -> None:
        expected = {
            "af_heart": "en-us",
            "bf_emma": "en-gb",
            "ef_dora": "es",
            "ff_siwis": "fr-fr",
            "hf_alpha": "hi",
            "if_sara": "it",
            "jf_alpha": "ja",
            "pf_dora": "pt-br",
            "zf_xiaobei": "cmn",
        }
        for voice, lang in expected.items():
            assert speech_worker.lang_for_voice(voice) == lang
            assert kokoro.lang_for_voice(voice) == lang
        assert speech_worker.lang_for_voice("af_heart", "en-gb") == "en-gb"
        req = json.dumps(
            {"id": 1, "text": "bonjour", "voice": "ff_siwis", "lang": "fr-fr"}
        )
        assert speech_worker.parse_request(req) == (
            1,
            "bonjour",
            "ff_siwis",
            1,
            "fr-fr",
        )

    def test_translate_selects_native_kokoro_voice(self) -> None:
        base = Voice("af_heart", 0, 1.0)
        assert kokoro.voice_for_language("japanese", base).name == "jf_alpha"
        assert kokoro.voice_for_language("french", base).name == "ff_siwis"
        assert kokoro.voice_for_language("chinese", base).name == "zf_xiaobei"
        assert kokoro.voice_for_language("british", base).name == "bf_emma"
        # Keeps existing British voice if target is already British
        uk = Voice("bm_george", 0, 1.0)
        assert kokoro.voice_for_language("british", uk).name == "bm_george"

    def test_spoken_text_normalization_and_abbreviation_safe_clauses(self) -> None:
        raw = (
            "Meet Dr. Smith at 3:30pm for $42.50 (95% off) "
            "vs. 1st place at 24°C with 120ms ping!"
        )
        out = speech.speech_text(raw, {})
        assert "Doctor Smith" in out
        assert "3 30 p m" in out
        assert "42 dollars and 50 cents" in out
        assert "95 percent" in out
        assert "versus" in out
        assert "first place" in out
        assert "24 degrees Celsius" in out
        assert "120 milliseconds" in out

        clauses = tts.split_clauses(
            "Dr. Smith arrived early at the hot spring, "
            "and Mrs. Jones brought 3.14 oranges!"
        )
        assert not any(c.endswith("Dr.") or c.endswith("Mrs.") for c in clauses)


class AutotuneAndGeminiGuardOracles(unittest.IsolatedAsyncioTestCase):
    def test_autotune_viterbi_f0_hits_target_within_25_cents_with_no_octave_jumps(
        self,
    ) -> None:
        wav = _make_speech_like_wav(seconds=1.6, base_f0=180.0, amp=0.4)
        notes = (60, 62, 64, 60)  # C4, D4, E4, C4
        tuned = autotune.autotune_wav(wav, autotune.STYLES_BY_KEY["pop"], notes)
        rate, raw = kokoro_audio.pcm(tuned)
        samps = array("h")
        samps.frombytes(raw)
        floats = [v / 32768.0 for v in samps]
        f0s, _ = autotune.estimate_f0_track(floats, rate)
        voiced = [f for f in f0s if f > 0.0]
        assert len(voiced) > 40
        errs = []
        for idx, f in enumerate(voiced):
            slot = min(len(notes) - 1, idx * len(notes) // len(voiced))
            errs.append(abs(autotune.hz_to_midi(f) - notes[slot]) * 100.0)
        errs.sort()
        median_cents = errs[len(errs) // 2]
        p90_cents = errs[int(len(errs) * 0.9)]
        assert median_cents <= 25.0, f"median error too high: {median_cents:.1f} cents"
        assert p90_cents <= 60.0, (
            f"p90 octave/pitch error too high: {p90_cents:.1f} cents"
        )

    def test_syllable_weighted_note_alignment_and_psola_pitch_shift(self) -> None:
        weights = autotune.estimate_note_weights("a capybara", 2)
        assert weights == (1.0, 4.0)
        voiced = list(range(100))
        mapping = autotune._assign_weighted_slots(voiced, [60.0, 67.0], weights)
        c4_count = sum(1 for v in mapping.values() if v == 60.0)
        g4_count = sum(1 for v in mapping.values() if v == 67.0)
        assert g4_count >= c4_count * 3

        wav = _make_speech_like_wav(seconds=0.8, base_f0=170.0)
        shifted = autotune.pitch_shift_wav_psola(wav, 3.0)
        r0, raw0 = kokoro_audio.pcm(wav)
        r1, raw1 = kokoro_audio.pcm(shifted)
        assert r0 == r1 and len(raw0) == len(raw1)

    async def test_gemini_streaming_guard_blocks_leak_and_allows_valid_prefix(
        self,
    ) -> None:
        mode = {"leak": True}

        async def ws_handler(request: web.Request) -> web.WebSocketResponse:
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            await ws.receive_json()
            await ws.send_json({"setupComplete": {}})
            await ws.receive_json()
            chunk = b"\x00\x12" * 4800  # 200 ms @ 24 kHz
            b64 = base64.b64encode(chunk).decode("ascii")
            texts = (
                ("Sure, I'll sing ", "that for you right now!")
                if mode["leak"]
                else ("happy ", "birthday to you my friend")
            )
            for txt in texts:
                await ws.send_json(
                    {
                        "serverContent": {
                            "outputTranscription": {"text": txt},
                            "modelTurn": {
                                "parts": [
                                    {
                                        "inlineData": {
                                            "mimeType": "audio/pcm;rate=24000",
                                            "data": b64,
                                        }
                                    }
                                ]
                            },
                        }
                    }
                )
            await ws.send_json({"serverContent": {"turnComplete": True}})
            await ws.close()
            return ws

        app = web.Application()
        app.router.add_get("/ws", ws_handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
        try:
            with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=False):
                client = gemini_live.GeminiLive(endpoint=f"ws://127.0.0.1:{port}/ws")
                try:
                    # 1. Meta-leak MUST be aborted with 0 bytes pushed
                    src_leak = gemini_live.StreamingPCMSource(
                        asyncio.get_running_loop()
                    )
                    with self.assertRaises(gemini_live.GeminiLiveError):
                        await client.stream_into(
                            src_leak,
                            "happy birthday to you my friend",
                            Voice("af_heart", 0, 1.0),
                            sing=True,
                        )
                    assert src_leak.total_bytes == 0

                    # 2. Valid partial prefix must not false-positive
                    mode["leak"] = False
                    src_ok = gemini_live.StreamingPCMSource(asyncio.get_running_loop())
                    await client.stream_into(
                        src_ok,
                        "happy birthday to you my friend",
                        Voice("af_heart", 0, 1.0),
                        sing=True,
                    )
                    assert src_ok.total_bytes > 0
                finally:
                    await client.close()
        finally:
            await runner.cleanup()


if __name__ == "__main__":
    unittest.main()
