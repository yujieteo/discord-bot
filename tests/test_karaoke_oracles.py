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

import aiohttp
import discord

from friendbot import autotune, karaoke_dsp, karaoke_synth, karaoke_video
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
    FRAME_BYTES,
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

        # Must recover the +5.0 s prepended intro automatically!
        self.assertAlmostEqual(analysis.alignment_offset_sec, 5.0, delta=0.12)
        self.assertEqual(len(analysis.lines), 2)

        # Render both lines from monotone spoken TTS WAV and place onto exact frames
        total_frames = math.ceil(analysis.duration_sec / 0.02) + 5
        vocal_bus = bytearray(total_frames * FRAME_BYTES)
        for line_idx, line in enumerate(analysis.lines):
            spoken_wav = _make_spoken_tts_line_wav(len(line.words))
            rendered = karaoke_synth.render_karaoke_line_from_wav(
                spoken_wav, line, analysis.f0, line_index=line_idx, reverb=0.0
            )
            byte_off = rendered.start_frame * FRAME_BYTES
            end_off = min(len(vocal_bus), byte_off + len(rendered.pcm48_stereo))
            vocal_bus[byte_off:end_off] = rendered.pcm48_stereo[: end_off - byte_off]

        # Measure real acoustic word onsets in Capyslop's rendered 48 kHz vocal stream
        detected_onsets = _detect_word_onsets_pcm48_stereo(bytes(vocal_bus))
        self.assertGreaterEqual(len(detected_onsets), len(gt_words))

        errors_ms: list[float] = []
        for _text, gt_start, _gt_end, _hz in gt_words:
            nearest = min(detected_onsets, key=lambda t: abs(t - gt_start))
            errors_ms.append(abs(nearest - gt_start) * 1000.0)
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

    def test_independent_f0_pitch_contour_oracle(self) -> None:
        """Oracle 2: Independent autocorrelation F0 <=35 cents & voicing F1 >=0.80."""
        # Reference contour with 4 musical notes (C4, E4, G4, A4)
        hop_sec = 0.012
        words = (
            WordTiming("one", 0.04, 0.52),
            WordTiming("two", 0.62, 1.12),
            WordTiming("three", 1.22, 1.72),
            WordTiming("four", 1.82, 2.36),
        )
        notes_hz = (261.63, 329.63, 392.00, 440.00)
        total_sec = 2.45
        n_hops = math.ceil(total_sec / hop_sec) + 1
        ref_hz = [0.0] * n_hops
        for w, hz in zip(words, notes_hz, strict=True):
            i0 = round(w.start_sec / hop_sec)
            i1 = round(w.end_sec / hop_sec)
            for i in range(max(0, i0), min(n_hops, i1)):
                ref_hz[i] = hz
        contour = F0Contour(hop_sec=hop_sec, hz=tuple(ref_hz), rate=24000)
        line = LyricLine(
            text="one two three four",
            start_sec=words[0].start_sec,
            end_sec=words[-1].end_sec,
            words=words,
        )

        # Spoken source at monotone 185 Hz (different octave/pitch & fast timing)
        spoken_wav = _make_spoken_tts_line_wav(4, rate=24000, spoken_f0_hz=185.0)
        rendered = karaoke_synth.render_karaoke_line_from_wav(
            spoken_wav, line, contour, reverb=0.0, glide_ms=6.0
        )

        # Decode 48 kHz stereo PCM -> mono floats and run independent F0 tracker
        samps = array("h")
        samps.frombytes(rendered.pcm48_stereo)
        if sys.byteorder != "little":
            samps.byteswap()
        mono = [
            0.5 * (samps[2 * i] + samps[2 * i + 1]) / 32768.0
            for i in range(len(samps) // 2)
        ]
        est_f0 = _independent_autocorr_f0(mono, 48000, hop_sec=hop_sec)

        # Octave-normalize reference into singer's tessitura (same octave shift allowed)
        transposed_ref, _ = autotune.transpose_contour_to_voice(ref_hz, 185.0)
        origin_offset = rendered.start_frame * 0.02

        cent_errors: list[float] = []
        tp = fp = fn = 0
        for idx, est_hz in enumerate(est_f0):
            t_abs = origin_offset + idx * hop_sec
            ref_idx = round(t_abs / hop_sec)
            r_hz = (
                transposed_ref[ref_idx] if 0 <= ref_idx < len(transposed_ref) else 0.0
            )
            est_voiced = est_hz > 0.0
            ref_voiced = r_hz > 0.0
            if est_voiced and ref_voiced:
                tp += 1
                # Octave-folded cents error
                cents = abs(1200.0 * math.log2(est_hz / r_hz))
                cents = min(cents, abs(cents - 1200.0))
                cent_errors.append(cents)
            elif est_voiced and not ref_voiced:
                fp += 1
            elif not est_voiced and ref_voiced:
                fn += 1

        self.assertGreater(len(cent_errors), 40)
        cent_errors.sort()
        median_cents = cent_errors[len(cent_errors) // 2]
        f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)

        self.assertLessEqual(
            median_cents,
            35.0,
            f"Median F0 error {median_cents:.1f} cents exceeded 35 cents",
        )
        self.assertGreaterEqual(
            f1,
            0.80,
            f"Voicing overlap F1 {f1:.3f} below 0.80 (tp={tp}, fp={fp}, fn={fn})",
        )

    def test_mixer_zero_drift_under_pause_resume_and_underruns_plus_broadcast_mix(
        self,
    ) -> None:
        """Oracle 3 & 4: Zero drift on pause/underrun + LUFS/dBTP/ducking/Opus."""
        song_wav, unshifted_lrc, _gt_words = _make_benchmark_song(intro_offset_sec=0.0)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(song_wav)
            tmp_path = Path(tmp.name)
        try:
            analysis = karaoke_dsp.analyze_track_dsp(tmp_path, unshifted_lrc)
        finally:
            tmp_path.unlink(missing_ok=True)

        # Render vocal clips
        clips: list[tuple[int, bytes]] = []
        for idx, line in enumerate(analysis.lines):
            spoken_wav = _make_spoken_tts_line_wav(len(line.words))
            rendered = karaoke_synth.render_karaoke_line_from_wav(
                spoken_wav, line, analysis.f0, line_index=idx
            )
            clips.append((rendered.start_frame, rendered.pcm48_stereo))

        # Extract raw 20 ms backing frames
        src_clean = PCM48AudioSource(analysis.instrumental_wav)
        backing_frames: list[bytes] = []
        while frame := src_clean.read():
            backing_frames.append(frame)

        # Reference run: uninterrupted VoiceMixer in karaoke mode
        ref_mixer = VoiceMixer()
        ref_mixer.set_karaoke_mode(True)
        for sf, pcm_b in clips:
            ref_mixer.schedule_karaoke_clip(sf, pcm_b)
        ref_mixer.set_music(PCM48AudioSource(analysis.instrumental_wav))
        ref_out_frames: list[bytes] = []
        while out_f := ref_mixer.read():
            ref_out_frames.append(out_f)
            if not ref_mixer.has_music:
                break

        # Stressed run: mid-song pause/resume + injected NonBlockingAudioSource underrun
        stress_mixer = VoiceMixer()
        stress_mixer.set_karaoke_mode(True)
        for sf, pcm_b in clips:
            stress_mixer.schedule_karaoke_clip(sf, pcm_b)

        stall_frame = min(len(backing_frames) // 2, clips[0][0] + 15)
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
        # 0.0 ms cumulative drift: exact same number of music+vocal frames emitted!
        self.assertEqual(len(stress_emitted), len(ref_out_frames))
        # Compare final 40 frames (after pause + underrun): identical sample alignment!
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
        self.assertGreaterEqual(lufs, -17.5, f"Mix LUFS {lufs:.2f} too quiet")
        self.assertLessEqual(lufs, -14.5, f"Mix LUFS {lufs:.2f} too loud")
        self.assertLessEqual(tp, -1.0, f"Mix true peak {tp:.2f} dBTP > -1.0")

        opus_decoded = _opus_roundtrip(mixed_pcm)
        lufs_opus, tp_opus = _ebur128(opus_decoded)
        self.assertGreaterEqual(lufs_opus, -17.5)
        self.assertLessEqual(lufs_opus, -14.5)
        self.assertLessEqual(tp_opus, -0.5)

        # Verify backing ducking during Capyslop singing is <= 3.0 dB (not -15 dB!)
        backing_gain_ratio = (
            ref_mixer._karaoke_pocket_gain / ref_mixer._karaoke_backing_gain
        )
        duck_db = abs(20.0 * math.log10(max(1e-6, backing_gain_ratio)))
        self.assertLessEqual(
            duck_db, 3.0, f"Karaoke backing dip {duck_db:.2f} dB > 3 dB"
        )

        # Verify mid-phrase mute produces zero harsh click spikes
        mute_mixer = VoiceMixer()
        mute_mixer.set_karaoke_mode(True)
        mute_mixer.schedule_karaoke_clip(0, clips[0][1])
        mute_mixer.set_music(PCM48AudioSource(analysis.instrumental_wav))
        mute_frames: list[bytes] = []
        for i in range(40):
            if i == 20:
                mute_mixer.set_karaoke_muted(True)
            mute_frames.append(mute_mixer.read())
        # Check max sample-to-sample jump right across frame 19 -> 20 mute boundary
        boundary = mute_frames[19][-8:] + mute_frames[20][:8]
        bs = array("h")
        bs.frombytes(boundary)
        if sys.byteorder != "little":
            bs.byteswap()
        max_jump = max(abs(bs[i + 2] - bs[i]) for i in range(len(bs) - 2))
        self.assertLess(
            max_jump,
            18000,
            f"Mute cut boundary produced sharp click discontinuity ({max_jump})",
        )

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
                    self.assertLessEqual(
                        p95_jitter,
                        25.0,
                        f"Client-vs-audio jitter p95 {p95_jitter:.1f} ms > 25 ms "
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
            "rick astley --backing-only --voice pip --lyrics never gonna give you up"
        )
        self.assertEqual(parsed.query, "rick astley")
        self.assertTrue(parsed.backing_only)
        self.assertEqual(parsed.voice_key, "pip")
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

    async def test_regular_text_channel_karaoke_setup_and_browser_audio_serving(
        self,
    ) -> None:
        """Verify text-channel `?karaoke`: Gemini, inline MP4, no 127.0.0.1."""
        import json as _json
        from types import SimpleNamespace
        from unittest.mock import AsyncMock, MagicMock, patch

        from friendbot import music
        from friendbot.karaoke import Karaoke
        from friendbot.voice_mixer import GuildAudioHub

        song_wav, unshifted_lrc, _gt = _make_benchmark_song(intro_offset_sec=0.0)
        # Simulated Gemini 24 kHz mono singing clip (with leading & trailing silence)
        gem_parts: list[float] = [0.0] * round(0.45 * 24000)
        for dur, f0 in ((0.50, 261.63), (0.60, 293.66), (0.35, 329.63), (0.85, 392.0)):
            gem_parts.extend(_synth_vowel_word(dur, 24000, f0, amp=0.45))
            gem_parts.extend([0.0] * round(0.10 * 24000))
        gem_parts.extend([0.0] * round(0.40 * 24000))
        gem_i16 = array(
            "h", (max(-32768, min(32767, round(v * 24000.0))) for v in gem_parts)
        )
        if sys.byteorder != "little":
            gem_i16.byteswap()
        gem_pcm_bytes = gem_i16.tobytes()

        fake_worker = SimpleNamespace(
            start=AsyncMock(),
            request_wav=AsyncMock(side_effect=AssertionError("Kokoro must not run")),
        )
        fake_gemini = SimpleNamespace(
            available=lambda: True,
            synthesize_karaoke_phrase_pcm=AsyncMock(
                return_value=(gem_pcm_bytes, 24000, "happy birthday to you")
            ),
        )
        fake_vc = MagicMock(spec=discord.VoiceClient)
        fake_vc.is_connected.return_value = True
        fake_vc.is_playing.return_value = False
        fake_vc.is_paused.return_value = False
        fake_vc._player = None
        fake_tts = SimpleNamespace(
            worker=fake_worker,
            gemini=fake_gemini,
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
        ctx = SimpleNamespace(
            guild=guild,
            channel=SimpleNamespace(id=999),
            author=author,
            message=SimpleNamespace(attachments=[]),
            reply=AsyncMock(return_value=status_msg),
            send=_fake_send,
        )

        async def _fake_download(_track: music.Track, dest: Path) -> None:
            dest.write_bytes(song_wav)

        fake_track = music.Track(
            title="Birthday Demo",
            webpage_url="https://example.com/watch?v=demo",
            stream_url="https://example.com/audio.webm",
            duration=7,
            requester="Tester",
        )
        try:
            with (
                patch.dict(os.environ, {"KARAOKE_STAGE_PUBLIC_URL": ""}, clear=False),
                patch(
                    "friendbot.music.extract_track", AsyncMock(return_value=fake_track)
                ),
                patch("friendbot.karaoke.download_stream_to_wav", _fake_download),
            ):
                await cog.start_karaoke(
                    ctx,  # type: ignore[arg-type]
                    f"birthday demo --lyrics {unshifted_lrc}",
                )

            # Gemini Live used (Kokoro untouched!), inline .mp4 uploaded, NO 127.0.0.1!
            self.assertGreaterEqual(
                fake_gemini.synthesize_karaoke_phrase_pcm.call_count, 1
            )
            self.assertIsNone(cog.beam_server)
            self.assertTrue(all("127.0.0.1" not in txt for txt in status_edits))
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
        finally:
            await cog.shutdown()

    def test_gemini_dtw_wsola_cadence_lock_preserves_pitch_and_locks_timing(
        self,
    ) -> None:
        """DTW/WSOLA strips silence, locks cadence to reference, keeps pitch."""
        rate = 24000
        ref_gt = [(0.0, 0.45, 293.66), (0.60, 1.05, 329.63), (1.20, 1.80, 392.0)]
        n_ref = round(1.80 * rate)
        ref_sig = [0.0] * n_ref
        for s_s, e_s, hz in ref_gt:
            burst = _synth_vowel_word(e_s - s_s, rate, hz, amp=0.45)
            i0 = round(s_s * rate)
            for k, v in enumerate(burst):
                if i0 + k < n_ref:
                    ref_sig[i0 + k] += v
        ref_i16 = array(
            "h", (max(-32768, min(32767, round(v * 24000.0))) for v in ref_sig)
        )
        ref_wav = _encode_wav_bytes(ref_i16, rate, 1)

        # Simulated Gemini: 0.55 s dead intro, 1.35x slower tempo, 0.4 s tail
        gem_sig: list[float] = [0.0] * round(0.55 * rate)
        for s_s, e_s, hz in ref_gt:
            burst = _synth_vowel_word((e_s - s_s) * 1.35, rate, hz, amp=0.45)
            gem_sig.extend(burst)
            gem_sig.extend([0.0] * round(0.18 * rate))
        gem_sig.extend([0.0] * round(0.40 * rate))
        gem_i16 = array(
            "h", (max(-32768, min(32767, round(v * 24000.0))) for v in gem_sig)
        )
        if sys.byteorder != "little":
            gem_i16.byteswap()

        phrase = karaoke_synth.KaraokePhrase(
            phrase_index=0,
            start_sec=1.00,
            end_sec=2.80,
            lines=(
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
            ),
        )
        rendered = karaoke_synth.lock_sung_cadence_to_reference(
            gem_i16.tobytes(), rate, ref_wav, phrase
        )
        self.assertEqual(rendered.start_frame, 50)
        onsets = _detect_word_onsets_pcm48_stereo(rendered.pcm48_stereo)
        self.assertGreaterEqual(len(onsets), 3)
        self.assertLessEqual(onsets[0] * 1000.0, 45.0)
        errs = [min(abs(o - gt_s) * 1000.0 for o in onsets) for gt_s, _, _ in ref_gt]
        errs.sort()
        self.assertLessEqual(errs[len(errs) // 2], 45.0)

        ass = karaoke_video.build_karaoke_ass("Demo", phrase.lines, 5.0)
        self.assertIn(r"{\kf", ass)
        idx, _prev, cur, _nxt = teleprompter_window(phrase.lines, 0.90)
        self.assertEqual(idx, 0)
        self.assertEqual(cur, "sing with me")
        delay = next_teleprompter_delay(phrase.lines, 0.10)
        self.assertAlmostEqual(delay, 0.68, delta=0.05)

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


if __name__ == "__main__":
    unittest.main()
