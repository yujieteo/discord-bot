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
import threading
import time
import unittest
import wave
from array import array
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import discord
from aiohttp import web
from discord.oggparse import OggStream

from friendbot import (
    autotune,
    gemini_live,
    kokoro,
    kokoro_audio,
    music,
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
    PrecisionAudioPlayer,
    VoiceMixer,
    _sync_opus_signal_type,
    read_opus_encoder_ctls,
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


class PlayAudioPipelineOracles(unittest.TestCase):
    """External oracles for ?play Opus passthrough, loudness, CTLs, and pacing."""

    @staticmethod
    def _ebur128_full(pcm_bytes: bytes) -> tuple[float, float, float]:
        proc = subprocess.run(
            [
                FFMPEG,
                "-hide_banner",
                "-f",
                "s16le",
                "-ar",
                "48000",
                "-ac",
                "2",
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
        lufs = float(re.findall(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", err)[-1])
        lra_matches = re.findall(r"LRA:\s*(-?\d+(?:\.\d+)?)\s*LU", err)
        lra = float(lra_matches[-1]) if lra_matches else 0.0
        tp = float(re.findall(r"Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS", err)[-1])
        return lufs, lra, tp

    @staticmethod
    def _make_calibrated_music_webm(
        path: Path, *, seconds: float, target_lufs: float
    ) -> list[bytes]:
        sr = 48000
        n = int(sr * seconds)
        freqs_l = (65.4, 130.8, 261.6, 392.0, 1046.5, 4186.0, 12500.0, 17200.0)
        freqs_r = (65.4, 130.8, 261.6, 392.0, 1318.5, 5274.0, 13100.0, 17800.0)
        amps = (0.28, 0.22, 0.16, 0.12, 0.08, 0.05, 0.04, 0.03)
        raw = [0.0] * (n * 2)
        for i in range(n):
            t = i / sr
            beat = (t * 2.0) % 1.0
            env = 0.35 + 0.65 * math.exp(-beat * 3.5)
            macro = 0.45 if (int(t) % 4 < 2) else 1.0
            lv = 0.0
            rv = 0.0
            for fl, fr, a in zip(freqs_l, freqs_r, amps, strict=True):
                lv += a * math.sin(2.0 * math.pi * fl * t)
                rv += a * math.sin(2.0 * math.pi * fr * t + 0.3)
            raw[2 * i] = lv * env * macro
            raw[2 * i + 1] = rv * env * macro

        probe = array("h", (max(-32767, min(32767, round(v * 16000.0))) for v in raw))
        probe_lufs, _, _ = PlayAudioPipelineOracles._ebur128_full(probe.tobytes())
        scale = 16000.0 * (10.0 ** ((target_lufs - probe_lufs) / 20.0))
        peak = max(abs(v) for v in raw) * scale
        if peak > 32000.0:
            pcm = array(
                "h",
                (
                    max(
                        -32400,
                        min(32400, round(32400.0 * math.tanh((v * scale) / 32400.0))),
                    )
                    for v in raw
                ),
            )
        else:
            pcm = array("h", (max(-32767, min(32767, round(v * scale))) for v in raw))

        subprocess.run(
            [
                FFMPEG,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "s16le",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-i",
                "pipe:0",
                "-c:a",
                "libopus",
                "-b:a",
                "140k",
                "-vbr",
                "on",
                "-frame_duration",
                "20",
                "-application",
                "audio",
                str(path),
            ],
            input=pcm.tobytes(),
            check=True,
        )
        proc = subprocess.Popen(
            [
                FFMPEG,
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(path),
                "-vn",
                "-c:a",
                "copy",
                "-f",
                "ogg",
                "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        assert proc.stdout is not None
        try:
            pkts = [
                p
                for p in OggStream(proc.stdout).iter_packets()
                if not p.startswith((b"OpusHead", b"OpusTags"))
            ]
        finally:
            proc.stdout.close()
            proc.wait()
        return pkts

    def test_libopus_ctls_match_channel_bitrate_and_disable_music_fec(self) -> None:
        for ch_bps, expected_kbps in (
            (64000, 192),
            (96000, 192),
            (128000, 192),
            (256000, 256),
        ):
            enc = discord.opus.Encoder()
            vc = SimpleNamespace(encoder=enc, channel=SimpleNamespace(bitrate=ch_bps))
            _sync_opus_signal_type(vc, music_active=True)  # type: ignore[arg-type]
            ctls = read_opus_encoder_ctls(enc)
            assert ctls["bitrate"] == expected_kbps * 1024
            assert ctls["inband_fec"] == 0
            assert ctls["packet_loss_perc"] == 0
            assert ctls["vbr"] == 1
            assert ctls["vbr_constraint"] == 0
            assert ctls["complexity"] == 10
            assert ctls["signal"] == 3002  # OPUS_SIGNAL_MUSIC
            assert ctls["bandwidth"] == 1105  # OPUS_BANDWIDTH_FULLBAND

    def test_loudness_extraction_and_passthrough_deadband(self) -> None:
        assert (
            music.extract_loudness_lufs(
                {"loudnessDb": -4.71, "trackAbsoluteLoudnessLkfs": -18.71}
            )
            == -18.71
        )
        assert (
            music.extract_loudness_lufs({"loudnessDb": 5.5, "loudnessTargetLkfs": -14})
            == -8.5
        )
        # Within ±1.0 LU of -14.0 LUFS -> 0.0 dB (bit-exact Opus passthrough)
        assert music.compute_track_gain_db(-14.7) == 0.0
        assert music.compute_track_gain_db(-13.2) == 0.0
        # Outside deadband -> exact static correction clamped to [-18, +9] dB
        assert music.compute_track_gain_db(-19.2) == 5.2
        assert music.compute_track_gain_db(-7.0) == -7.0
        assert music.compute_track_gain_db(-30.0) == 9.0

        # Studio-master (- Topic / Official Audio) ranks above music videos & live rips
        cands = [
            music.SearchCandidate(
                title="Tori Kelly - Paper Hearts (Live)",
                url="https://youtu.be/live",
                duration=215,
                channel="Random",
            ),
            music.SearchCandidate(
                title="Tori Kelly - Paper Hearts (Official Video)",
                url="https://youtu.be/vid",
                duration=199,
                channel="Tori Kelly",
            ),
            music.SearchCandidate(
                title="Paper Hearts",
                url="https://youtu.be/topic",
                duration=198,
                channel="Tori Kelly - Topic",
            ),
        ]
        ranked = music.rank_search_candidates("Tori Kelly Paper Hearts", cands)
        assert ranked[0].url == "https://youtu.be/topic"
        assert ranked[-1].url == "https://youtu.be/live"

    def test_cross_track_loudness_and_bit_exact_opus_passthrough(self) -> None:
        from tests.loopback import loopback_tcp_available

        use_http = loopback_tcp_available()
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            httpd: ThreadingHTTPServer | None = None
            port = 0
            if use_http:

                class QuietHandler(SimpleHTTPRequestHandler):
                    def __init__(self, *args, **kwargs):
                        super().__init__(*args, directory=str(td_path), **kwargs)

                    def log_message(self, format, *args):
                        pass

                httpd = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
                port = httpd.server_address[1]
                threading.Thread(target=httpd.serve_forever, daemon=True).start()
            try:
                cases = [
                    ("quiet_acoustic", -20.5, False),
                    ("calibrated_std", -14.3, True),
                    ("normal_pop", -11.0, False),
                    ("loud_edm", -7.5, False),
                ]
                for label, target_lufs, expect_bit_exact in cases:
                    webm = td_path / f"{label}.webm"
                    src_pkts = self._make_calibrated_music_webm(
                        webm, seconds=4.5, target_lufs=target_lufs
                    )
                    dec_ref = discord.opus.Decoder()
                    ref_pcm = b"".join(dec_ref.decode(p, fec=False) for p in src_pkts)
                    ref_lufs, ref_lra, _ = self._ebur128_full(ref_pcm)

                    stream_url = (
                        f"http://127.0.0.1:{port}/{label}.webm"
                        if use_http
                        else str(webm)
                    )
                    track = music.Track(
                        title=label,
                        webpage_url=f"https://youtu.be/{label}",
                        stream_url=stream_url,
                        duration=5,
                        requester="oracle",
                        acodec="opus",
                        sample_rate=48000,
                        channels=2,
                        bitrate_kbps=140.0,
                        loudness_lufs=ref_lufs,
                    )
                    src = music.build_ffmpeg_source(track)
                    assert isinstance(src, music.OpusCopyAudioSource)
                    nb = NonBlockingAudioSource(src, max_frames=350)
                    nb.wait_preroll(3, 1.0)
                    # Wait for producer to finish local HTTP copy before unpaced drain
                    deadline = time.monotonic() + 10.0
                    while not nb._eof and time.monotonic() < deadline:
                        time.sleep(0.005)

                    enc = discord.opus.Encoder()
                    vc = SimpleNamespace(
                        encoder=enc, channel=SimpleNamespace(bitrate=128000)
                    )
                    _sync_opus_signal_type(vc, music_active=True)  # type: ignore[arg-type]

                    mixer = VoiceMixer(idle_grace_frames=0)
                    gain_db = music.compute_track_gain_db(track.loudness_lufs)
                    mixer.set_music(nb, gain_db=gain_db)

                    wire_pkts: list[bytes] = []
                    while True:
                        chunk = mixer.read()
                        if not chunk:
                            break
                        if mixer.is_opus():
                            wire_pkts.append(chunk)
                        else:
                            wire_pkts.append(enc.encode(chunk, enc.SAMPLES_PER_FRAME))

                    assert mixer.music_underruns == 0
                    if expect_bit_exact:
                        assert wire_pkts == src_pkts
                        assert mixer.opus_passthrough_frames == len(src_pkts)
                        assert mixer.pcm_mixed_frames == 0
                    else:
                        assert mixer.pcm_mixed_frames == len(src_pkts)

                    dec_out = discord.opus.Decoder()
                    out_pcm = b"".join(dec_out.decode(p, fec=False) for p in wire_pkts)
                    out_lufs, out_lra, out_tp = self._ebur128_full(out_pcm)

                    assert abs(out_lufs - music.MUSIC_TARGET_LUFS) <= 1.0, (
                        f"{label}: expected {music.MUSIC_TARGET_LUFS}±1.0 LUFS, "
                        f"got {out_lufs}"
                    )
                    if not expect_bit_exact:
                        assert out_tp <= -1.0, (
                            f"{label}: true peak {out_tp:.2f} dBTP exceeded -1.0 dBTP"
                        )
                    assert abs(out_lra - ref_lra) <= 0.6, (
                        f"{label}: LRA drifted ref={ref_lra:.2f} out={out_lra:.2f}"
                    )
                    toc = music.parse_opus_toc(wire_pkts[len(wire_pkts) // 2])
                    assert toc["mode"] == "CELT"
                    assert toc["bandwidth"] == "FB"
                    assert toc["frame_ms"] == 20
                    assert toc["stereo"] is True
                    times = sorted(mixer.read_times_ms)
                    p50_ms = times[len(times) // 2]
                    p99_ms = times[int(len(times) * 0.99)]
                    assert p50_ms < 0.5, (
                        f"{label}: VoiceMixer.read() p50={p50_ms:.3f}ms"
                    )
                    assert p99_ms < 2.5, (
                        f"{label}: VoiceMixer.read() p99={p99_ms:.3f}ms"
                    )
            finally:
                if httpd is not None:
                    httpd.shutdown()
                    httpd.server_close()

    def test_passthrough_to_tts_ducking_handoff_and_audioplayer_pacing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            webm = Path(td) / "sine440.webm"
            # Pure 440 Hz stereo sine calibrated to -18 LUFS so any click stands out
            sr = 48000
            n = sr * 4
            sine = array("h", (0,)) * (n * 2)
            for i in range(n):
                s = round(0.18 * math.sin(2.0 * math.pi * 440.0 * i / sr) * 32767.0)
                sine[2 * i] = s
                sine[2 * i + 1] = s
            subprocess.run(
                [
                    FFMPEG,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "s16le",
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    "-i",
                    "pipe:0",
                    "-c:a",
                    "libopus",
                    "-b:a",
                    "140k",
                    "-vbr",
                    "on",
                    "-frame_duration",
                    "20",
                    "-application",
                    "audio",
                    str(webm),
                ],
                input=sine.tobytes(),
                check=True,
            )
            proc = subprocess.Popen(
                [
                    FFMPEG,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(webm),
                    "-vn",
                    "-c:a",
                    "copy",
                    "-f",
                    "ogg",
                    "pipe:1",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            assert proc.stdout is not None
            try:
                src_pkts = [
                    p
                    for p in OggStream(proc.stdout).iter_packets()
                    if not p.startswith((b"OpusHead", b"OpusTags"))
                ]
            finally:
                proc.stdout.close()
                proc.wait()

            class MemOpusSrc(discord.AudioSource):
                def __init__(self, pkts: list[bytes]) -> None:
                    self._it = iter(pkts)

                def read(self) -> bytes:
                    return next(self._it, b"")

                def is_opus(self) -> bool:
                    return True

            class SilenceSpeechSrc(discord.AudioSource):
                """Zero-amplitude speech burst to isolate music ducking steps."""

                def __init__(self, frames: int) -> None:
                    self._rem = frames

                def read(self) -> bytes:
                    if self._rem <= 0:
                        return b""
                    self._rem -= 1
                    return b"\x00" * FRAME_BYTES

                def is_opus(self) -> bool:
                    return False

            enc = discord.opus.Encoder()
            send_times: list[float] = []
            wire_pkts: list[bytes] = []
            encode_flags: list[bool] = []

            class SinkVC:
                timeout = 1.0
                channel = SimpleNamespace(bitrate=128000)

                def __init__(self) -> None:
                    self.encoder = enc
                    _sync_opus_signal_type(self, music_active=True)  # type: ignore[arg-type]

                def is_connected(self) -> bool:
                    return True

                def send_audio_packet(
                    self, data: bytes, *, encode: bool = True
                ) -> None:
                    send_times.append(time.perf_counter())
                    encode_flags.append(encode)
                    wire_pkts.append(
                        enc.encode(data, enc.SAMPLES_PER_FRAME) if encode else data
                    )

            mixer = VoiceMixer(idle_grace_frames=0)
            mixer.set_encode_primer(lambda p: enc.encode(p, enc.SAMPLES_PER_FRAME))
            mixer.set_music(MemOpusSrc(src_pkts), gain_db=0.0)
            mixer.reset_opus_flag()

            done_ev = threading.Event()
            sink_vc = SinkVC()
            player = PrecisionAudioPlayer(
                mixer, sink_vc, after=lambda _e: done_ev.set()
            )  # type: ignore[arg-type]
            player._speak = lambda *_a, **_kw: None  # type: ignore[method-assign]
            player.send_silence = lambda *_a, **_kw: None  # type: ignore[method-assign]
            player.start()

            # Trigger mid-song TTS ducking at ~1.0s for 0.6s, then recover
            time.sleep(1.0)
            mixer.set_speech(SilenceSpeechSrc(30))
            assert done_ev.wait(timeout=12.0)

            assert mixer.music_underruns == 0
            assert encode_flags.count(False) > 40  # passthrough before & after ducking
            assert encode_flags.count(True) >= 30  # PCM mixed during ducking + release

            # Decode wire packets with an independent Decoder and check for clicks
            rx_dec = discord.opus.Decoder()
            rx_pcm = b"".join(rx_dec.decode(p, fec=False) for p in wire_pkts)
            samps = array("h")
            samps.frombytes(rx_pcm)
            left = samps[0::2]
            # Expected max slope for 0.18 full-scale 440Hz sine is ~340; allow generous
            # headroom for CELT transition while catching any hard click (> 1600)
            max_step = max(
                abs(left[i + 1] - left[i]) for i in range(960, len(left) - 960)
            )
            assert max_step < 1600, (
                f"Detected boundary click spike: max_step={max_step}"
            )

            # Check 20 ms PrecisionAudioPlayer jitter (p99 <= 2.0 ms) & read p99
            jitter_ms = sorted(
                abs(((send_times[i] - send_times[i - 1]) * 1000.0) - 20.0)
                for i in range(2, len(send_times))
            )
            p99_jitter = jitter_ms[int(len(jitter_ms) * 0.99)]
            assert p99_jitter <= 2.0, f"20ms pacing jitter p99={p99_jitter:.3f}ms"
            times = sorted(mixer.read_times_ms)
            p99_read = times[int(len(times) * 0.99)]
            assert p99_read < 1.0, f"VoiceMixer.read() p99={p99_read:.3f}ms"


if __name__ == "__main__":
    unittest.main()
