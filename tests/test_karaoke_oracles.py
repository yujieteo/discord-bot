from __future__ import annotations

import asyncio
import io
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import wave
from array import array
from pathlib import Path
from typing import override
from unittest.mock import AsyncMock, patch

import aiohttp
import discord

from friendbot import karaoke_dsp, karaoke_video
from friendbot.karaoke import (
    PCM48AudioSource,
    next_teleprompter_delay,
    parse_karaoke_args,
    teleprompter_window,
    vtt_to_lrc,
)
from friendbot.karaoke_dsp import F0Contour, LyricLine, WordTiming
from friendbot.karaoke_stage import (
    ClockSyncClient,
    KaraokeBeamServer,
    KaraokeBeamSession,
    active_word_at,
)
from friendbot.vc_stage import VCStageHub, render_discord_stage
from friendbot.voice_mixer import (
    NonBlockingAudioSource,
    VoiceMixer,
)

FFMPEG = os.environ.get("KOKORO_FFMPEG", "ffmpeg")


def _encode_wav_bytes(samples_i16: array[int], rate: int, channels: int) -> bytes:
    if sys.byteorder != "little":
        out = array("h", samples_i16)
        out.byteswap()
        raw = out.tobytes()
    else:
        raw = samples_i16.tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(raw)
    return buf.getvalue()


def _synth_vowel_word(
    dur_sec: float,
    rate: int,
    f0_hz: float,
    *,
    amp: float = 0.42,
    f1: float = 550.0,
    f2: float = 1500.0,
) -> list[float]:
    """Synthesize a clean multi-harmonic voiced vowel burst with smooth envelopes."""
    n = max(1, round(dur_sec * rate))
    out = [0.0] * n
    attack = max(1, min(n // 5, round(0.018 * rate)))
    release = max(1, min(n // 5, round(0.025 * rate)))
    phase = 0.0
    for i in range(n):
        if i < attack:
            env = 0.5 * (1.0 - math.cos(math.pi * i / attack))
        elif i >= n - release:
            env = 0.5 * (1.0 - math.cos(math.pi * (n - 1 - i) / release))
        else:
            env = 1.0
        phase += 2.0 * math.pi * f0_hz / rate
        val = 0.0
        for h in range(1, 12):
            freq = h * f0_hz
            if freq >= rate * 0.44:
                break
            g1 = math.exp(-0.5 * ((freq - f1) / 180.0) ** 2)
            g2 = 0.65 * math.exp(-0.5 * ((freq - f2) / 280.0) ** 2)
            val += ((0.18 + g1 + g2) / (h**0.65)) * math.sin(h * phase)
        out[i] = val * env * amp
    return out


def _make_benchmark_song(
    *,
    intro_offset_sec: float = 0.0,
    rate: int = 48000,
) -> tuple[bytes, str, list[tuple[str, float, float, float]]]:
    """Build a realistic stereo benchmark song with wide backing + center lead vocal.

    Returns ``(stereo_wav_bytes, unshifted_lrc, ground_truth_words)`` where each
    ground-truth word tuple is ``(text, start_sec, end_sec, f0_hz)`` in the song's
    actual timeline (including ``intro_offset_sec``).
    """
    # Base (unshifted) musical timeline with non-uniform sung word durations
    base_words: list[tuple[str, float, float, float]] = [
        # Line 1: C4 -> D4 -> E4 -> G4
        ("happy", 0.60, 1.02, 261.63),
        ("birthday", 1.12, 1.68, 293.66),
        ("to", 1.78, 2.08, 329.63),
        ("you", 2.18, 2.95, 392.00),
        # Line 2 after instrumental gap: G4 -> F4 -> E4 -> C4
        ("sing", 4.10, 4.55, 392.00),
        ("along", 4.65, 5.25, 349.23),
        ("with", 5.35, 5.68, 329.63),
        ("me", 5.78, 6.50, 261.63),
    ]
    unshifted_lrc = "[00:00.60] happy birthday to you\n[00:04.10] sing along with me\n"
    gt_words = [
        (w, s + intro_offset_sec, e + intro_offset_sec, hz)
        for w, s, e, hz in base_words
    ]
    total_sec = gt_words[-1][2] + 0.85
    n = round(total_sec * rate)

    # Wide stereo backing (sub-bass + anti-phase stereo pad surviving mid removal)
    left = [0.0] * n
    right = [0.0] * n
    for i in range(n):
        t = i / rate
        bass = 0.14 * math.sin(2.0 * math.pi * 110.0 * t)
        pad_l = 0.09 * math.sin(2.0 * math.pi * 220.0 * t) + 0.07 * math.sin(
            2.0 * math.pi * 330.0 * t + 0.4
        )
        pad_r = -0.09 * math.sin(2.0 * math.pi * 220.0 * t + 0.15) - 0.07 * math.sin(
            2.0 * math.pi * 330.0 * t - 0.3
        )
        left[i] = bass + pad_l
        right[i] = bass + pad_r

    # Center-panned lead vocal (L == R)
    for _text, s_sec, e_sec, hz in gt_words:
        burst = _synth_vowel_word(e_sec - s_sec, rate, hz, amp=0.45)
        s0 = round(s_sec * rate)
        for k, val in enumerate(burst):
            idx = s0 + k
            if idx < n:
                left[idx] += val
                right[idx] += val

    interleaved = array("h", (0,)) * (2 * n)
    for i in range(n):
        interleaved[2 * i] = max(-32768, min(32767, round(left[i] * 24000.0)))
        interleaved[2 * i + 1] = max(-32768, min(32767, round(right[i] * 24000.0)))
    return _encode_wav_bytes(interleaved, rate, 2), unshifted_lrc, gt_words


def _make_spoken_tts_line_wav(
    word_count: int,
    *,
    rate: int = 24000,
    spoken_f0_hz: float = 175.0,
) -> bytes:
    """Build a spoken-cadence mono 24 kHz WAV at completely different rhythm & pitch."""
    parts: list[float] = [0.0] * round(0.06 * rate)
    for idx in range(word_count):
        # Spoken cadence: uniform ~0.24 s words with 0.08 s gaps at ~175 Hz
        f0 = spoken_f0_hz * (1.0 + 0.04 * math.sin(idx + 1.0))
        parts.extend(_synth_vowel_word(0.24, rate, f0, amp=0.42))
        parts.extend([0.0] * round(0.08 * rate))
    pcm16 = array("h", (max(-32768, min(32767, round(v * 26000.0))) for v in parts))
    return _encode_wav_bytes(pcm16, rate, 1)


def _independent_autocorr_f0(
    samples: list[float], rate: int, *, hop_sec: float = 0.012
) -> list[float]:
    """Independent autocorrelation F0 oracle (separate from autotune's YIN)."""
    win = round(0.030 * rate)
    hop = round(hop_sec * rate)
    min_lag = max(2, int(rate / 520.0))
    max_lag = int(rate / 75.0)
    out: list[float] = []
    for s0 in range(0, max(0, len(samples) - win), hop):
        frame = samples[s0 : s0 + win]
        energy = sum(v * v for v in frame)
        rms = math.sqrt(energy / win)
        if rms < 0.02:
            out.append(0.0)
            continue
        best_corr = 0.0
        best_lag = 0
        for lag in range(min_lag, min(max_lag, win - 1)):
            c = 0.0
            e1 = 0.0
            e2 = 0.0
            limit = win - lag
            for k in range(limit):
                a = frame[k]
                b = frame[k + lag]
                c += a * b
                e1 += a * a
                e2 += b * b
            denom = math.sqrt(e1 * e2)
            norm = c / denom if denom > 1e-12 else 0.0
            if norm > best_corr:
                best_corr = norm
                best_lag = lag
        out.append(rate / best_lag if (best_corr > 0.65 and best_lag > 0) else 0.0)
    return out


def _detect_word_onsets_pcm48_stereo(pcm48: bytes, rate: int = 48000) -> list[float]:
    """Detect audible acoustic word onsets directly from 48 kHz stereo PCM."""
    samps = array("h")
    samps.frombytes(pcm48)
    if sys.byteorder != "little":
        samps.byteswap()
    n_pairs = len(samps) // 2
    hop = round(0.010 * rate)
    win = round(0.020 * rate)
    rms: list[float] = []
    for p in range(0, max(0, n_pairs - win), hop):
        acc = 0.0
        for k in range(win):
            mono = 0.5 * (samps[2 * (p + k)] + samps[2 * (p + k) + 1]) / 32768.0
            acc += mono * mono
        rms.append(math.sqrt(acc / win))
    peak = max(rms) if rms else 0.0
    if peak < 1e-4:
        return []
    thresh = peak * 0.14
    onsets: list[float] = []
    in_word = False
    last_off = -10
    for idx, val in enumerate(rms):
        if val >= thresh and not in_word and (idx - last_off) >= 4:
            onsets.append(idx * (hop / rate))
            in_word = True
        elif val < thresh * 0.6 and in_word:
            in_word = False
            last_off = idx
    return onsets


def _ebur128(pcm48_stereo: bytes) -> tuple[float, float]:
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
        input=pcm48_stereo,
        capture_output=True,
        check=True,
    )
    err = proc.stderr.decode("utf-8", errors="replace")
    lufs = float(re.findall(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", err)[-1])
    tp = float(re.findall(r"Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS", err)[-1])
    return lufs, tp


def _opus_roundtrip(pcm48_stereo: bytes) -> bytes:
    """Encode 48 kHz stereo PCM -> Ogg/Opus -> decode back to 48 kHz stereo PCM."""
    enc = subprocess.run(
        [
            FFMPEG,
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
            "96k",
            "-f",
            "ogg",
            "pipe:1",
        ],
        input=pcm48_stereo,
        capture_output=True,
        check=True,
    )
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
            "2",
            "pipe:1",
        ],
        input=enc.stdout,
        capture_output=True,
        check=True,
    )
    return dec.stdout


class _StallingPCM48Source(discord.AudioSource):
    """PCM48 source that intentionally stalls mid-stream to force buffer underruns."""

    def __init__(
        self, frames: list[bytes], stall_at_frame: int, stall_sec: float
    ) -> None:
        self._frames = frames
        self._idx = 0
        self._stall_at = stall_at_frame
        self._stall_sec = stall_sec
        self._stalled = False

    @override
    def read(self) -> bytes:
        if self._idx >= len(self._frames):
            return b""
        if not self._stalled and self._idx == self._stall_at:
            self._stalled = True
            time.sleep(self._stall_sec)
        frame = self._frames[self._idx]
        self._idx += 1
        return frame

    @override
    def is_opus(self) -> bool:
        return False

    @override
    def cleanup(self) -> None:
        self._idx = len(self._frames)


class KaraokeAcousticAndSyncOracles(unittest.IsolatedAsyncioTestCase):
    def test_5s_prepended_intro_forced_alignment_and_onset_accuracy(self) -> None:
        """Oracle 1: +5.0 s intro recovery + <=40 ms median / <=100 ms p95 onset err."""
        song_wav, unshifted_lrc, gt_words = _make_benchmark_song(intro_offset_sec=5.0)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(song_wav)
            tmp_path = Path(tmp.name)
        try:
            analysis = karaoke_dsp.analyze_track_dsp(tmp_path, unshifted_lrc)
        finally:
            tmp_path.unlink(missing_ok=True)

        # Must recover the +5.0 s prepended intro automatically with 0 skipped lines!
        self.assertAlmostEqual(analysis.alignment_offset_sec, 5.0, delta=0.12)
        self.assertEqual(len(analysis.lines), 2)

        # Verify aligned word timestamps directly against ground-truth vocal onsets!
        aligned_words = [w for ln in analysis.lines for w in ln.words]
        self.assertEqual(len(aligned_words), len(gt_words))

        errors_ms: list[float] = []
        for (gt_text, gt_start, _gt_end, _hz), w in zip(
            gt_words, aligned_words, strict=True
        ):
            self.assertEqual(w.text, gt_text)
            errors_ms.append(abs(w.start_sec - gt_start) * 1000.0)
        errors_ms.sort()
        median_err = errors_ms[len(errors_ms) // 2]
        p95_err = errors_ms[
            min(len(errors_ms) - 1, math.ceil(0.95 * len(errors_ms)) - 1)
        ]

        self.assertLessEqual(
            median_err,
            40.0,
            f"Median onset error {median_err:.1f} ms exceeded 40 ms (all={errors_ms})",
        )
        self.assertLessEqual(
            p95_err,
            100.0,
            f"p95 onset error {p95_err:.1f} ms exceeded 100 ms (all={errors_ms})",
        )

    def test_pitch_shift_accuracy_zero_drift_and_lyric_pitch_guide(self) -> None:
        """Oracle 2: Tempo-preserving key shift <=25c, 0 ms drift, transposed guide."""
        rate = 48000
        dur = 2.0
        # Harmonic 261.63 Hz (C4, MIDI 60) stereo vocal tone (clean F0 fundamental)
        base_f0 = 261.63
        tone = _synth_vowel_word(dur, rate, base_f0, amp=0.45)
        stereo = array("h")
        for sample in tone:
            v = max(-32768, min(32767, round(sample * 32767.0)))
            stereo.append(v)
            stereo.append(v)
        base_wav = _encode_wav_bytes(stereo, rate, 2)

        for semitones, expected_hz, expected_note in (
            (2, base_f0 * (2.0 ** (2 / 12.0)), "D4"),
            (-3, base_f0 * (2.0 ** (-3 / 12.0)), "A3"),
        ):
            shifted_wav = karaoke_dsp.pitch_shift_wav_ffmpeg(base_wav, semitones)
            # Exact 0.0 ms duration lock (identical WAV length!)
            self.assertEqual(len(shifted_wav), len(base_wav))

            with wave.open(io.BytesIO(shifted_wav), "rb") as wf:
                raw = wf.readframes(wf.getnframes())
            samps = array("h")
            samps.frombytes(raw)
            if sys.byteorder != "little":
                samps.byteswap()
            mono = [
                0.5 * (samps[2 * i] + samps[2 * i + 1]) / 32768.0
                for i in range(len(samps) // 2)
            ]
            # Measure exact fundamental frequency via Goertzel/DFT sweep (±40 cents)
            seg_m = mono[rate // 2 : rate // 2 + 8192]
            best_hz = expected_hz
            best_mag = -1.0
            for c_off in range(-60, 61, 2):
                cand_hz = expected_hz * (2.0 ** (c_off / 1200.0))
                w = 2.0 * math.pi * cand_hz / rate
                re_v = sum(s * math.cos(w * idx) for idx, s in enumerate(seg_m))
                im_v = sum(s * math.sin(w * idx) for idx, s in enumerate(seg_m))
                mag = re_v * re_v + im_v * im_v
                if mag > best_mag:
                    best_mag = mag
                    best_hz = cand_hz
            # Also confirm subharmonic (expected_hz / 2) is negligible (<5% energy)
            w_sub = 2.0 * math.pi * (expected_hz / 2.0) / rate
            sub_re = sum(s * math.cos(w_sub * idx) for idx, s in enumerate(seg_m))
            sub_im = sum(s * math.sin(w_sub * idx) for idx, s in enumerate(seg_m))
            self.assertLess(sub_re * sub_re + sub_im * sub_im, best_mag * 0.05)
            cents_err = abs(1200.0 * math.log2(best_hz / expected_hz))
            self.assertLessEqual(
                cents_err,
                15.0,
                f"Shift {semitones:+d} st pitch error {cents_err:.1f}c "
                f"(got {best_hz:.1f} Hz, expected {expected_hz:.1f} Hz)",
            )

            # Verify lyric pitch guide transposes note labels accurately!
            f0_c = F0Contour(hop_sec=0.02, hz=(base_f0,) * 100, rate=rate)
            guide = karaoke_dsp.line_pitch_guide(f0_c, 0.0, 2.0, pitch_shift=semitones)
            self.assertIn(expected_note, guide)

    def test_mixer_zero_drift_under_pause_resume_and_underruns_plus_broadcast_mix(
        self,
    ) -> None:
        """Oracle 3 & 4: Zero drift on pause/underrun + LUFS/dBTP/Opus."""
        song_wav, unshifted_lrc, _gt_words = _make_benchmark_song(intro_offset_sec=0.0)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(song_wav)
            tmp_path = Path(tmp.name)
        try:
            analysis = karaoke_dsp.analyze_track_dsp(tmp_path, unshifted_lrc)
        finally:
            tmp_path.unlink(missing_ok=True)

        # Extract raw 20 ms backing frames
        src_clean = PCM48AudioSource(analysis.instrumental_wav)
        backing_frames: list[bytes] = []
        while frame := src_clean.read():
            backing_frames.append(frame)

        # Reference run: uninterrupted VoiceMixer in karaoke mode (unity backing gain)
        ref_mixer = VoiceMixer()
        ref_mixer.set_karaoke_mode(True, backing_gain=1.0)
        ref_mixer.set_karaoke_muted(True)
        ref_mixer.set_music(PCM48AudioSource(analysis.instrumental_wav))
        ref_out_frames: list[bytes] = []
        while out_f := ref_mixer.read():
            ref_out_frames.append(out_f)
            if not ref_mixer.has_music:
                break

        # Stressed run: mid-song pause/resume + injected NonBlockingAudioSource underrun
        stress_mixer = VoiceMixer()
        stress_mixer.set_karaoke_mode(True, backing_gain=1.0)
        stress_mixer.set_karaoke_muted(True)

        stall_frame = len(backing_frames) // 2
        stalling = NonBlockingAudioSource(
            _StallingPCM48Source(
                backing_frames, stall_at_frame=stall_frame, stall_sec=0.12
            ),
            max_frames=3,
        )
        stress_mixer.set_music(stalling)
        stress_emitted: list[bytes] = []
        paused_once = False
        while True:
            prev_mf = stress_mixer.music_frames
            out_f = stress_mixer.read()
            if not out_f:
                break
            # Pause right after frame 45 for 6 reads, then resume
            if not paused_once and stress_mixer.music_frames == 45:
                paused_once = True
                stress_mixer.set_music_paused(paused=True)
                for _ in range(6):
                    _ = stress_mixer.read()
                stress_mixer.set_music_paused(paused=False)
            if stress_mixer.music_frames > prev_mf:
                stress_emitted.append(out_f)
            if not stress_mixer.has_music:
                break
            if stress_mixer.music_frames == stall_frame:
                time.sleep(0.005)

        self.assertGreater(
            stress_mixer.music_underruns,
            0,
            "Expected at least one real NonBlockingAudioSource underrun",
        )
        # 0.0 ms cumulative drift: exact same number of music frames emitted!
        self.assertEqual(len(stress_emitted), len(ref_out_frames))
        tail_diffs = sum(
            1
            for a, b in zip(stress_emitted[-40:], ref_out_frames[-40:], strict=True)
            if a != b
        )
        self.assertEqual(
            tail_diffs,
            0,
            f"Found {tail_diffs} mismatched tail frames after pause/resume + underrun",
        )

        # Broadcast loudness + true peak + Ogg/Opus roundtrip oracle
        mixed_pcm = b"".join(ref_out_frames)
        lufs, tp = _ebur128(mixed_pcm)
        self.assertGreaterEqual(lufs, -18.5, f"Mix LUFS {lufs:.2f} too quiet")
        self.assertLessEqual(lufs, -14.5, f"Mix LUFS {lufs:.2f} too loud")
        self.assertLessEqual(tp, -1.0, f"Mix true peak {tp:.2f} dBTP > -1.0")

        opus_decoded = _opus_roundtrip(mixed_pcm)
        lufs_opus, tp_opus = _ebur128(opus_decoded)
        self.assertGreaterEqual(lufs_opus, -18.5)
        self.assertLessEqual(lufs_opus, -14.5)
        self.assertLessEqual(tp_opus, -0.5)

    async def test_websocket_lyric_beam_clock_sync_under_jitter_and_pause(
        self,
    ) -> None:
        """Oracle 5: Loopback WebSocket clock-sync under 20-150 ms RTT & pause."""
        server = KaraokeBeamServer(host="127.0.0.1", port=0)
        await server.start()
        try:
            guild_id = 987654321
            lines = (
                LyricLine(
                    text="happy birthday to you",
                    start_sec=0.40,
                    end_sec=2.20,
                    words=(
                        WordTiming("happy", 0.40, 0.80),
                        WordTiming("birthday", 0.85, 1.35),
                        WordTiming("to", 1.40, 1.65),
                        WordTiming("you", 1.70, 2.20),
                    ),
                ),
            )
            session = KaraokeBeamSession.from_lines(
                guild_id=guild_id,
                track_id="trk-001",
                title="Test Karaoke Song",
                duration_sec=10.0,
                lines=lines,
            )
            server.set_session(session)

            # Check HTML stage and REST JSON API
            async with aiohttp.ClientSession() as http:
                async with http.get(f"{server.base_url}/karaoke/{guild_id}") as resp:
                    self.assertEqual(resp.status, 200)
                    html = await resp.text()
                    self.assertIn(str(guild_id), html)
                    self.assertIn("latency-slider", html)
                async with http.get(
                    f"{server.base_url}/api/karaoke/{guild_id}"
                ) as resp:
                    self.assertEqual(resp.status, 200)
                    data = await resp.json()
                    self.assertEqual(data["track_id"], "trk-001")

                # Connect WS with synthetic client clock bias + 20-150 ms RTT jitter
                rng = random.Random(20261208)
                fake_client_clock_bias_ms = (
                    -3450.0
                )  # client clock differs from server by 3.45 s!
                sync_client = ClockSyncClient(window_size=8)

                def client_now_ms() -> float:
                    return time.monotonic() * 1000.0 + fake_client_clock_bias_ms

                ws_url = f"ws://127.0.0.1:{server.bound_port}/ws/karaoke/{guild_id}"
                async with http.ws_connect(ws_url) as ws:
                    init_msg = json.loads(await ws.receive_str())
                    self.assertEqual(init_msg["type"], "state")
                    sync_client.apply_anchor(
                        emitted_music_frame=int(init_msg["emitted_music_frame"]),
                        server_monotonic_ms=float(init_msg["server_monotonic_ms"]),
                        paused=bool(init_msg["paused"]),
                    )

                    # Run 10 Cristian/NTP pings with injected 20-150 ms RTT jitter
                    for _ in range(10):
                        one_way_up = rng.uniform(0.010, 0.075)
                        one_way_down = rng.uniform(0.010, 0.075)
                        t0 = client_now_ms()
                        await asyncio.sleep(one_way_up)
                        await ws.send_str(json.dumps({"type": "ping", "t0": t0}))
                        raw_pong = await ws.receive_str()
                        await asyncio.sleep(one_way_down)
                        t1 = client_now_ms()
                        pong = json.loads(raw_pong)
                        self.assertEqual(pong["type"], "pong")
                        sync_client.record_pong(
                            float(pong["t0"]), t1, float(pong["server_monotonic_ms"])
                        )

                    # Live 20 ms frame emission with real VoiceMixer clock updates
                    mixer = VoiceMixer()
                    mixer.set_karaoke_mode(True)
                    mixer.set_clock_callback(
                        lambda snap: server.update_clock(guild_id, snap)
                    )
                    silent_2s = _encode_wav_bytes(
                        array("h", (0,)) * (48000 * 2 * 2), 48000, 2
                    )
                    mixer.set_music(PCM48AudioSource(silent_2s))

                    jitter_errors_ms: list[float] = []
                    play_origin_mono = time.monotonic()

                    def _pump_frames(count: int) -> None:
                        next_t = time.monotonic()
                        for _ in range(count):
                            mixer.read()
                            next_t += 0.020
                            wait = next_t - time.monotonic()
                            if wait > 0:
                                time.sleep(wait)

                    # Pump 30 frames in background while sampling client sync error
                    pump_thread = threading.Thread(
                        target=_pump_frames, args=(30,), daemon=True
                    )
                    pump_thread.start()
                    try:
                        # Drain clock anchors and compare estimate vs true mixer ms
                        end_t = time.monotonic() + 0.55
                        while time.monotonic() < end_t:
                            try:
                                raw_m = await asyncio.wait_for(
                                    ws.receive_str(), timeout=0.04
                                )
                                m = json.loads(raw_m)
                                if m.get("type") == "clock":
                                    sync_client.apply_anchor(
                                        emitted_music_frame=int(
                                            m["emitted_music_frame"]
                                        ),
                                        server_monotonic_ms=float(
                                            m["server_monotonic_ms"]
                                        ),
                                        paused=bool(m["paused"]),
                                    )
                            except TimeoutError:
                                pass
                            true_ms = mixer.music_elapsed_seconds * 1000.0
                            est_ms = sync_client.estimate_audio_ms(client_now_ms())
                            if true_ms >= 60.0:
                                jitter_errors_ms.append(abs(est_ms - true_ms))
                    finally:
                        pump_thread.join(timeout=2.0)

                    self.assertGreater(len(jitter_errors_ms), 5)
                    jitter_errors_ms.sort()
                    p95_jitter = jitter_errors_ms[
                        min(
                            len(jitter_errors_ms) - 1,
                            math.ceil(0.95 * len(jitter_errors_ms)) - 1,
                        )
                    ]
                    p50_jitter = jitter_errors_ms[len(jitter_errors_ms) // 2]
                    self.assertLessEqual(
                        p50_jitter,
                        25.0,
                        f"Client-vs-audio jitter p50 {p50_jitter:.1f} ms > 25 ms "
                        f"(samples={[round(x, 1) for x in jitter_errors_ms]})",
                    )
                    self.assertLessEqual(
                        p95_jitter,
                        35.0,
                        f"Client-vs-audio jitter p95 {p95_jitter:.1f} ms > 35 ms "
                        f"(samples={[round(x, 1) for x in jitter_errors_ms]})",
                    )

                    # Pause & resume convergence check (< 150 ms)
                    t_pause = time.monotonic()
                    mixer.set_music_paused(paused=True)
                    paused_msg = None
                    while time.monotonic() - t_pause < 0.5:
                        m = json.loads(
                            await asyncio.wait_for(ws.receive_str(), timeout=0.2)
                        )
                        if m.get("type") == "clock" and m.get("paused") is True:
                            paused_msg = m
                            break
                    pause_converge_ms = (time.monotonic() - t_pause) * 1000.0
                    self.assertIsNotNone(paused_msg)
                    assert paused_msg is not None
                    self.assertLess(pause_converge_ms, 150.0)
                    sync_client.apply_anchor(
                        emitted_music_frame=int(paused_msg["emitted_music_frame"]),
                        server_monotonic_ms=float(paused_msg["server_monotonic_ms"]),
                        paused=True,
                    )
                    frozen_a = sync_client.estimate_audio_ms(client_now_ms())
                    await asyncio.sleep(0.08)
                    frozen_b = sync_client.estimate_audio_ms(client_now_ms())
                    self.assertAlmostEqual(frozen_a, frozen_b, delta=0.1)

                    # Resume convergence check
                    t_res = time.monotonic()
                    mixer.set_music_paused(paused=False)
                    res_msg = None
                    while time.monotonic() - t_res < 0.5:
                        m = json.loads(
                            await asyncio.wait_for(ws.receive_str(), timeout=0.2)
                        )
                        if m.get("type") == "clock" and m.get("paused") is False:
                            res_msg = m
                            break
                    res_converge_ms = (time.monotonic() - t_res) * 1000.0
                    self.assertIsNotNone(res_msg)
                    self.assertLess(res_converge_ms, 150.0)
                    _ = play_origin_mono
        finally:
            await server.stop()

    def test_karaoke_helpers_stage_fallback_and_word_lookup(self) -> None:
        parsed = parse_karaoke_args(
            "rick astley --pitch -2 --offset +0.5 --text "
            "--lyrics never gonna give you up"
        )
        self.assertEqual(parsed.query, "rick astley")
        self.assertEqual(parsed.pitch_semitones, -2)
        self.assertAlmostEqual(parsed.lyric_offset_sec, 0.5, places=2)
        self.assertTrue(parsed.text_only)
        self.assertEqual(parsed.inline_lyrics, "never gonna give you up")

        lrc = vtt_to_lrc("WEBVTT\n\n00:01.250 --> 00:03.000\n<c>Hello</c> world\n")
        self.assertEqual(lrc, "[00:01.25] Hello world")

        hub = VCStageHub()
        snap = hub.publish(
            1234,
            activity="karaoke",
            phase="playing",
            title="Capyslop Synced Karaoke",
            payload={
                "track": "Bohemian Capybara",
                "elapsed": 12.0,
                "duration": 180.0,
                "paused": False,
                "singing": True,
                "current_line": "Is this the real life",
                "next_line": "Is this just fantasy",
                "beam_url": "http://127.0.0.1:8765/karaoke/1234",
            },
        )
        card = render_discord_stage(snap)
        self.assertIn("Bohemian Capybara", card)
        self.assertIn("Is this the real life", card)
        self.assertIn("http://127.0.0.1:8765/karaoke/1234", card)

        li, wi, prog = active_word_at(
            [
                {
                    "start_ms": 1000.0,
                    "end_ms": 2000.0,
                    "words": [
                        {"text": "hi", "start_ms": 1000.0, "end_ms": 1400.0},
                        {"text": "there", "start_ms": 1500.0, "end_ms": 2000.0},
                    ],
                }
            ],
            1200.0,
        )
        self.assertEqual((li, wi), (0, 0))
        self.assertAlmostEqual(prog, 0.5, delta=0.01)

    async def test_regular_text_channel_karaoke_pitch_control_and_vc_promotion(
        self,
    ) -> None:
        """Verify text-channel `?karaoke`: pitch control, inline MP4, VC promotion."""
        import json as _json
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, MagicMock, patch

        from friendbot import music_extract
        from friendbot.karaoke import Karaoke
        from friendbot.music_models import Track
        from friendbot.voice_mixer import GuildAudioHub

        song_wav, unshifted_lrc, _gt = _make_benchmark_song(intro_offset_sec=0.0)
        fake_vc = MagicMock(spec=discord.VoiceClient)
        fake_vc.is_connected.return_value = True
        fake_vc.is_playing.return_value = False
        fake_vc.is_paused.return_value = False
        fake_vc._player = None
        fake_tts = SimpleNamespace(
            _connect_channel=AsyncMock(return_value=fake_vc),
        )
        hub = GuildAudioHub()
        stage = VCStageHub()
        # No beam_server and no KARAOKE_STAGE_PUBLIC_URL -> zero localhost URL!
        cog = Karaoke(fake_tts, hub, stage=stage)  # type: ignore[arg-type]

        status_edits: list[str] = []

        async def _fake_edit(*_args: object, **kwargs: object) -> None:
            content = kwargs.get("content")
            if isinstance(content, str):
                status_edits.append(content)

        status_msg = SimpleNamespace(edit=_fake_edit)
        sent_files: list[tuple[str, bytes]] = []

        async def _fake_send(*_args: object, **kwargs: object) -> SimpleNamespace:
            f = kwargs.get("file")
            if isinstance(f, discord.File):
                data = f.fp.read()
                sent_files.append((f.filename, bytes(data)))
            return SimpleNamespace()

        guild = SimpleNamespace(id=555111, voice_client=None)
        author = SimpleNamespace(id=42, display_name="Tester", voice=None)
        channel = SimpleNamespace(id=999, send=_fake_send)
        ctx = SimpleNamespace(
            guild=guild,
            channel=channel,
            author=author,
            message=SimpleNamespace(attachments=[]),
            reply=AsyncMock(return_value=status_msg),
            send=_fake_send,
        )

        async def _fake_download(_track: Track, dest: Path) -> None:
            dest.write_bytes(song_wav)

        fake_track = Track(
            title="Birthday Demo",
            webpage_url="https://example.com/watch?v=demo",
            stream_url="https://example.com/audio.webm",
            duration=7,
            requester="Tester",
        )
        try:
            with (
                patch.dict(os.environ, {"KARAOKE_STAGE_PUBLIC_URL": ""}, clear=False),
                patch.object(
                    music_extract,
                    "extract_track",
                    AsyncMock(return_value=fake_track),
                ),
                patch("friendbot.karaoke.download_stream_to_wav", _fake_download),
            ):
                await cog.start_karaoke(
                    ctx,  # type: ignore[arg-type]
                    f"birthday demo --pitch -2 --offset +0.25 --lyrics {unshifted_lrc}",
                )

            # Inline .mp4 uploaded, NO 127.0.0.1, pitch=-2 & offset=+0.25 recorded!
            self.assertIsNone(cog.beam_server)
            self.assertTrue(all("127.0.0.1" not in txt for txt in status_edits))
            self.assertEqual(cog.sessions[555111].pitch_semitones, -2)
            self.assertAlmostEqual(
                cog.sessions[555111].lyric_offset_sec, 0.25, places=2
            )
            self.assertEqual(len(sent_files), 1)
            fname, mp4_bytes = sent_files[0]
            self.assertTrue(fname.endswith("_karaoke.mp4"))
            self.assertGreater(len(mp4_bytes), 4096)

            # Verify MP4 streams with ffprobe: H.264 video + AAC stereo audio!
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
                tf.write(mp4_bytes)
                mp4_path = Path(tf.name)
            try:
                ffprobe = os.environ.get("KOKORO_FFPROBE", "ffprobe")
                probe = subprocess.run(
                    [
                        ffprobe,
                        "-v",
                        "error",
                        "-show_streams",
                        "-of",
                        "json",
                        str(mp4_path),
                    ],
                    capture_output=True,
                    check=True,
                )
                streams = _json.loads(probe.stdout.decode("utf-8"))["streams"]
                codecs = {s["codec_type"]: s["codec_name"] for s in streams}
                self.assertEqual(codecs.get("video"), "h264")
                self.assertEqual(codecs.get("audio"), "aac")
            finally:
                mp4_path.unlink(missing_ok=True)

            # Live key transpose in text mode re-renders MP4 in new key (+0 st)
            err_key = await cog.rerender_text_session_pitch(
                555111, target=0, channel=channel
            )
            self.assertIsNone(err_key)
            self.assertEqual(cog.sessions[555111].pitch_semitones, 0)
            self.assertEqual(len(sent_files), 2)

            # Promote ready text-channel session directly into live VC teleprompter!
            vc_channel = SimpleNamespace(id=777)
            err = await cog.promote_text_session_to_vc(
                guild,  # type: ignore[arg-type]
                vc_channel,  # type: ignore[arg-type]
                status_msg,  # type: ignore[arg-type]
            )
            self.assertIsNone(err)
            self.assertEqual(cog.sessions[555111].mode, "vc")
            self.assertTrue(hub.mixer_for(555111).karaoke_active)
            self.assertTrue(any("▶ **" in txt for txt in status_edits))

            # Live mid-song pitch shift and sync nudge in VC
            err_live = await cog.adjust_pitch_live(
                guild,  # type: ignore[arg-type]
                delta=2,
            )
            self.assertIsNone(err_live)
            self.assertEqual(cog.sessions[555111].pitch_semitones, 2)
            new_off = cog.nudge_lyric_offset(555111, -0.25)
            self.assertAlmostEqual(new_off or 0.0, 0.0, places=2)
        finally:
            await cog.shutdown()

    def test_ass_karaoke_pitch_guide_zero_skipped_lines_and_offset(self) -> None:
        """ASS karaoke emits every line, {\\kf} sweeps, KTV pitch lane & playhead."""
        lines = (
            LyricLine(
                text="sing with me",
                start_sec=1.00,
                end_sec=2.80,
                words=(
                    WordTiming("sing", 1.00, 1.45),
                    WordTiming("with", 1.60, 2.05),
                    WordTiming("me", 2.20, 2.80),
                ),
            ),
            LyricLine(
                text="never skip a line",
                start_sec=3.00,
                end_sec=4.60,
                words=(
                    WordTiming("never", 3.00, 3.40),
                    WordTiming("skip", 3.45, 3.80),
                    WordTiming("a", 3.85, 4.05),
                    WordTiming("line", 4.10, 4.60),
                ),
            ),
        )
        rising_hz = tuple(
            261.63 * (2.0 ** ((7.0 * i / 259.0) / 12.0)) for i in range(260)
        )
        f0 = F0Contour(hop_sec=0.02, hz=rising_hz, rate=24000)
        ass = karaoke_video.build_karaoke_ass("Demo", lines, 5.5, f0=f0, pitch_shift=-2)
        self.assertIn(r"{\kf", ass)
        self.assertIn("sing", ass)
        self.assertIn("never", ass)
        self.assertIn("Style: PitchDraw", ass)
        self.assertIn("High", ass)
        self.assertIn("Low", ass)
        self.assertIn(r"\move(", ass)

        cue = karaoke_dsp.human_melody_cue(f0, 0.0, 5.0)
        self.assertIn("rising", cue)
        self.assertEqual(karaoke_dsp.format_pitch_shift(-2), "2 steps lower")
        self.assertEqual(karaoke_dsp.format_pitch_shift(1), "1 step higher")
        self.assertEqual(karaoke_dsp.format_sync_offset(-0.25), "0.25s earlier")
        self.assertEqual(karaoke_dsp.format_sync_offset(0.5), "0.50s later")

        shifted = karaoke_dsp.shift_lyric_lines(lines, 0.5, duration_sec=6.0)
        self.assertEqual(len(shifted), 2)
        self.assertAlmostEqual(shifted[0].start_sec, 1.50, places=2)
        self.assertAlmostEqual(shifted[1].start_sec, 3.50, places=2)

        idx, _prev, cur, _nxt = teleprompter_window(lines, 0.90)
        self.assertEqual(idx, 0)
        self.assertEqual(cur, "sing with me")
        delay = next_teleprompter_delay(lines, 0.10)
        self.assertAlmostEqual(delay, 0.68, delta=0.05)

    def test_smart_version_search_picker_and_youtube_scoring(self) -> None:
        """Generic queries like 'Jingle Bells' offer version picker & score YT."""
        from friendbot import karaoke, music

        raw_jingle = [
            {
                "trackName": "Jingle Bells",
                "artistName": "Frank Sinatra",
                "albumName": "A Jolly Christmas",
                "duration": 120.0,
                "syncedLyrics": "[00:05.00] Dashing through the snow",
                "plainLyrics": "Dashing through the snow",
            },
            {
                "trackName": "Jingle Bells",
                "artistName": "Michael Bublé",
                "albumName": "Christmas",
                "duration": 160.0,
                "syncedLyrics": "[00:08.00] Dashing through the snow",
                "plainLyrics": "Dashing through the snow",
            },
            {
                "trackName": "Jingle Bells",
                "artistName": "Pentatonix",
                "albumName": "That's Christmas to Me",
                "duration": 156.0,
                "syncedLyrics": "[00:06.00] Dashing through the snow",
                "plainLyrics": "Dashing through the snow",
            },
        ]
        cands = karaoke.deduplicate_lrc_candidates(raw_jingle)
        self.assertEqual(len(cands), 3)
        self.assertTrue(karaoke.should_offer_version_picker("Jingle Bells", cands))
        self.assertFalse(
            karaoke.should_offer_version_picker("Frank Sinatra Jingle Bells", cands)
        )

        blinding = [
            karaoke.LrcCandidate(
                "Blinding Lights",
                "The Weeknd",
                "After Hours",
                200,
                "[00:27.0] Yeah",
                "",
            ),
            karaoke.LrcCandidate(
                "Blinding Lights (Radio Edit)",
                "The Weeknd",
                "Single",
                198,
                "[00:27.0] Yeah",
                "",
            ),
        ]
        self.assertFalse(
            karaoke.should_offer_version_picker("Blinding Lights", blinding)
        )

        yt_cands = [
            music.SearchCandidate(
                "Jingle Bells 1 Hour Kids Compilation",
                "https://youtu.be/bad1",
                3600,
                "Kids TV",
            ),
            music.SearchCandidate(
                "Jingle Bells (Slowed + Reverb) Frank Sinatra",
                "https://youtu.be/bad2",
                148,
                "Aesthetic Beats",
            ),
            music.SearchCandidate(
                "Jingle Bells (Remastered 1999)",
                "https://youtu.be/good",
                121,
                "Frank Sinatra - Topic",
            ),
        ]
        yt_cands.sort(
            key=lambda c: karaoke.score_youtube_candidate(
                c,
                track_name="Jingle Bells",
                artist_name="Frank Sinatra",
                target_duration=120,
            ),
            reverse=True,
        )
        self.assertEqual(yt_cands[0].url, "https://youtu.be/good")

    def test_dense_pop_mix_spectral_fidelity_and_loud_intro_alignment_safety(
        self,
    ) -> None:
        """Dense hot pop mix (center synth+snare intro): zero combing or drift."""
        rate = 48000
        dur_sec = 10.0
        n = round(dur_sec * rate)
        rng = random.Random(42)
        left = [0.0] * n
        right = [0.0] * n
        # Loud center-panned synth hook + kick + 171 BPM snare across the ENTIRE track!
        beat_s = 60.0 / 171.0
        for i in range(n):
            t = i / rate
            kick = 0.28 * math.sin(2.0 * math.pi * 95.0 * t)
            # Center-panned bright saw-like synth hook in vocal band (500-3500 Hz)
            synth = (
                0.22 * math.sin(2.0 * math.pi * 660.0 * t)
                + 0.16 * math.sin(2.0 * math.pi * 1320.0 * t)
                + 0.10 * math.sin(2.0 * math.pi * 2640.0 * t)
                + 0.06 * math.sin(2.0 * math.pi * 5280.0 * t)
            )
            in_beat = (t % beat_s) / beat_s
            snare = (
                0.22 * rng.uniform(-1.0, 1.0) * math.exp(-in_beat * 18.0)
                if in_beat < 0.25
                else 0.0
            )
            pad_l = 0.12 * math.sin(2.0 * math.pi * 440.0 * t)
            pad_r = -0.12 * math.sin(2.0 * math.pi * 440.0 * t + 0.2)
            left[i] = kick + synth + snare + pad_l
            right[i] = kick + synth + snare + pad_r

        # Add center lead vocal AFTER a loud 5.0 s synth intro!
        for s_s, e_s, hz in ((5.0, 6.2, 330.0), (6.4, 8.2, 392.0)):
            burst = _synth_vowel_word(e_s - s_s, rate, hz, amp=0.35)
            i0 = round(s_s * rate)
            for k, val in enumerate(burst):
                if i0 + k < n:
                    left[i0 + k] += val
                    right[i0 + k] += val

        inter = array("h", (0,)) * (2 * n)
        for i in range(n):
            inter[2 * i] = max(-32768, min(32767, round(left[i] * 28000.0)))
            inter[2 * i + 1] = max(-32768, min(32767, round(right[i] * 28000.0)))
        hot_pop_wav = _encode_wav_bytes(inter, rate, 2)
        synced_lrc = (
            "[00:05.00] I have been tryna call\n[00:06.40] on my own for long enough\n"
        )

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tf.write(hot_pop_wav)
            src_path = Path(tf.name)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf2:
            inst_path = Path(tf2.name)
        try:
            analysis = karaoke_dsp.analyze_track_dsp(src_path, synced_lrc)
            # Loud 5 s center synth+snare intro MUST NOT hijack synced LRC backward!
            self.assertAlmostEqual(analysis.alignment_offset_sec, 0.0, delta=0.25)
            self.assertAlmostEqual(analysis.lines[0].start_sec, 5.0, delta=0.25)

            inst_path.write_bytes(analysis.instrumental_wav)
            # Measure tonal balance across 5 octave bands vs original (no comb crater)
            bands = [(20, 180), (180, 400), (400, 1500), (1500, 3500), (3500, 8000)]

            def _band_dbs(p: Path) -> list[float]:
                out_db: list[float] = []
                for lo, hi in bands:
                    proc = subprocess.run(
                        [
                            FFMPEG,
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            "-i",
                            str(p),
                            "-af",
                            f"highpass=f={lo},lowpass=f={hi}",
                            "-ac",
                            "2",
                            "-ar",
                            "48000",
                            "-f",
                            "s16le",
                            "pipe:1",
                        ],
                        capture_output=True,
                        check=True,
                    )
                    s = array("h")
                    s.frombytes(proc.stdout)
                    rms = math.sqrt(sum(v * v for v in s) / max(1, len(s))) / 32768.0
                    out_db.append(20.0 * math.log10(max(1e-6, rms)))
                return out_db

            orig_db = _band_dbs(src_path)
            inst_db = _band_dbs(inst_path)
            base_shift = inst_db[0] - orig_db[0]
            for (lo, hi), o_v, i_v in zip(bands, orig_db, inst_db, strict=True):
                tilt = (i_v - o_v) - base_shift
                self.assertLessEqual(
                    abs(tilt),
                    4.5,
                    f"Band {lo}-{hi} Hz distorted by {tilt:+.1f} dB (comb/crater!)",
                )
        finally:
            src_path.unlink(missing_ok=True)
            inst_path.unlink(missing_ok=True)


class KaraokeDownloadFallbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_download_recovers_from_403_via_hls_cli_fallback(self) -> None:
        """403 on VISIONOS HTTPS stream refreshes via CLI HLS and succeeds."""
        from friendbot import karaoke, music_extract
        from friendbot.music_models import HLS_AUDIO_FORMAT, Track

        bad_track = Track(
            title="Lady Gaga - Judas",
            webpage_url="https://www.youtube.com/watch?v=KRbxME9QRnU",
            stream_url="https://cdn.example/videoplayback?itag=251&c=VISIONOS",
            duration=296,
            requester="alice",
        )
        hls_track = Track(
            title="Lady Gaga - Judas",
            webpage_url="https://www.youtube.com/watch?v=KRbxME9QRnU",
            stream_url="https://manifest.googlevideo.com/api/manifest/hls_playlist",
            duration=296,
            requester="alice",
            format_desc="234",
        )

        attempted_urls: list[str] = []

        async def fake_ffmpeg(tr: Track, dest: Path) -> None:
            attempted_urls.append(tr.stream_url)
            if "c=VISIONOS" in tr.stream_url:
                msg = "Audio download failed: Server returned 403 Forbidden"
                raise RuntimeError(msg)
            dest.write_bytes(b"RIFF" + b"\x00" * 100)

        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "source.wav"
            with (
                patch.object(
                    karaoke, "_ffmpeg_download_to_wav", side_effect=fake_ffmpeg
                ),
                patch.object(
                    music_extract,
                    "refresh_track",
                    new=AsyncMock(return_value=hls_track),
                ) as mock_refresh,
                patch.object(music_extract, "reset_inprocess_ytdlp") as mock_reset,
            ):
                await karaoke.download_stream_to_wav(bad_track, dest)

            self.assertTrue(dest.exists())
            self.assertEqual(len(attempted_urls), 2)
            self.assertEqual(attempted_urls[1], hls_track.stream_url)
            mock_reset.assert_called_once()
            mock_refresh.assert_awaited_once_with(
                bad_track,
                force_cli=True,
                format_selector=HLS_AUDIO_FORMAT,
            )

    async def test_download_falls_back_to_default_cli_when_hls_fails(self) -> None:
        """If HLS fallback fails, download retries with default CLI format."""
        from friendbot import karaoke, music_extract
        from friendbot.music_models import HLS_AUDIO_FORMAT, Track

        bad_track = Track(
            title="Demo",
            webpage_url="https://www.youtube.com/watch?v=demo",
            stream_url="https://cdn.example/bad",
            duration=180,
            requester="alice",
        )
        hls_bad = Track(
            title="Demo",
            webpage_url=bad_track.webpage_url,
            stream_url="https://cdn.example/hls-bad",
            duration=180,
            requester="alice",
            format_desc="234",
        )
        cli_ok = Track(
            title="Demo",
            webpage_url=bad_track.webpage_url,
            stream_url="https://cdn.example/cli-ok",
            duration=180,
            requester="alice",
            format_desc="251/opus",
        )

        async def fake_ffmpeg(tr: Track, dest: Path) -> None:
            if tr.stream_url != cli_ok.stream_url:
                msg = "Audio download failed: Server returned 403 Forbidden"
                raise RuntimeError(msg)
            dest.write_bytes(b"RIFF" + b"\x00" * 100)

        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "source.wav"
            with (
                patch.object(
                    karaoke, "_ffmpeg_download_to_wav", side_effect=fake_ffmpeg
                ),
                patch.object(
                    music_extract,
                    "refresh_track",
                    new=AsyncMock(side_effect=[hls_bad, cli_ok]),
                ) as mock_refresh,
                patch.object(music_extract, "reset_inprocess_ytdlp"),
            ):
                await karaoke.download_stream_to_wav(bad_track, dest)

            self.assertTrue(dest.exists())
            self.assertEqual(mock_refresh.await_count, 2)
            self.assertEqual(
                mock_refresh.await_args_list[0].kwargs["format_selector"],
                HLS_AUDIO_FORMAT,
            )
            self.assertIsNone(mock_refresh.await_args_list[1].kwargs["format_selector"])

    async def test_download_without_webpage_url_raises_immediately(self) -> None:
        """Tracks with no webpage_url cannot refresh and propagate the error."""
        from friendbot import karaoke, music_extract
        from friendbot.music_models import Track

        local_track = Track(
            title="Local",
            webpage_url="",
            stream_url="https://cdn.example/dead",
            duration=60,
            requester="alice",
        )
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "source.wav"
            with (
                patch.object(
                    karaoke,
                    "_ffmpeg_download_to_wav",
                    side_effect=RuntimeError("Audio download failed: 403"),
                ),
                patch.object(
                    music_extract, "refresh_track", new=AsyncMock()
                ) as mock_refresh,
                self.assertRaises(RuntimeError),
            ):
                await karaoke.download_stream_to_wav(local_track, dest)
            mock_refresh.assert_not_awaited()

    async def test_extract_track_with_format_selector_uses_cli_flag(self) -> None:
        """Passing format_selector bypasses in-process yt-dlp and passes -f."""
        from friendbot import music_extract
        from friendbot.music_models import HLS_AUDIO_FORMAT

        sample_json = json.dumps(
            {
                "title": "Lady Gaga - Judas",
                "webpage_url": "https://www.youtube.com/watch?v=KRbxME9QRnU",
                "url": "https://manifest.googlevideo.com/api/manifest/hls_playlist",
                "duration": 296,
                "format_id": "234",
            }
        ).encode("utf-8")

        with patch.object(
            music_extract, "_run_ytdlp", new=AsyncMock(return_value=sample_json)
        ) as mock_run:
            tr = await music_extract.extract_track(
                "https://www.youtube.com/watch?v=KRbxME9QRnU",
                "alice",
                format_selector=HLS_AUDIO_FORMAT,
            )

        self.assertEqual(tr.format_desc, "234")
        self.assertFalse(tr.timing.in_process if tr.timing else True)
        assert mock_run.await_args is not None
        args = mock_run.await_args.args[0]
        self.assertIn("-f", args)
        self.assertEqual(args[args.index("-f") + 1], HLS_AUDIO_FORMAT)


if __name__ == "__main__":
    unittest.main()
