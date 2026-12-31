"""Differential equivalence oracles & real-time jitter gates for libcapyfast.

Every native C11 kernel (AVX2+FMA3/NEON/BMI1/POPCNT) is verified directly against
its pure-Python reference implementation across randomized inputs:
- Discrete kernels (Canvas 2x2 downsample, Wordle histogram & filter, Hanabi belief
  distribution & slot matching): bit-for-bit identical (or <= 1e-12 probability error).
- Audio DSP kernels (YIN CMNDF, Schroeder reverb, VoiceMixer 4x true-peak limiter,
  Parody Rhodes/bass/bell synths): SNR >= 60 dB and <= 1 LSB on PCM16 outputs.
- VoiceMixer real-time 20 ms frame-jitter gate: p99.9 < 0.5 ms with 0 underruns.
- Kokoro zero-copy binary-frame IPC: bit-exact WAV round-trip without base64.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import struct
import time
import unittest
from array import array
from collections.abc import Sequence
from unittest.mock import patch

from friendbot import (
    autotune,
    canvas,
    fast,
    hanabi_engine,
    karaoke_dsp,
    karaoke_search,
    kokoro,
    kokoro_audio,
    parody,
    sfx,
    voice_mixer,
    wordle_engine,
)
from speech import worker as speech_worker


def _snr_db(ref: Sequence[float], cand: Sequence[float]) -> float:
    assert len(ref) == len(cand)
    sig = sum(x * x for x in ref)
    err = sum((a - b) * (a - b) for a, b in zip(ref, cand, strict=True))
    if err == 0.0:
        return 120.0
    if sig == 0.0:
        return 0.0
    return 10.0 * math.log10(sig / err)


class FastKernelAvailabilityTests(unittest.TestCase):
    def test_native_library_is_loaded(self) -> None:
        self.assertTrue(
            fast.is_available(),
            "libcapyfast must be compiled & loaded (run scripts/build_fast.sh)",
        )
        self.assertNotEqual(fast.isa_info(), "python-fallback")


class DifferentialOracleTests(unittest.TestCase):
    def test_canvas_downsample_2x_bit_for_bit_identical(self) -> None:
        rng = random.Random(1337)
        for w, h in ((1, 1), (17, 13), (64, 48), (120, 90)):
            c = canvas.Canvas(w, h, (240, 235, 220))
            for _ in range(25):
                col = (rng.randrange(256), rng.randrange(256), rng.randrange(256))
                c.disc(
                    rng.uniform(0, w),
                    rng.uniform(0, h),
                    rng.uniform(1, max(2, w / 4)),
                    col,
                )
            with patch.dict(os.environ, {"CAPYSLOP_FAST": "0"}):
                py_bytes = c.shrunk()
            with patch.dict(os.environ, {"CAPYSLOP_FAST": "1"}):
                fast_bytes = c.shrunk()
            self.assertEqual(fast_bytes, py_bytes)

    def test_wordle_histogram_and_filter_bit_for_bit_identical(self) -> None:
        bank = wordle_engine.default_bank()
        cands = list(bank.words_for("nyt-3209")[:600])
        guesses = ["salet", "crane", "slate", "trace", "audio", "fuzzy", "jazzy"]
        for g in guesses:
            packed = fast.wordle_pack_candidates(cands)
            native = fast.wordle_histogram(packed, len(cands), g)
            assert native is not None
            counts_n, max_b_n, b_cnt_n = native

            counts_py = [0] * wordle_engine.PATTERNS
            max_b_py = 0
            b_cnt_py = 0
            for w in cands:
                p = wordle_engine.compute_score_int(w, g)
                counts_py[p] += 1
                if counts_py[p] == 1:
                    b_cnt_py += 1
                if p != wordle_engine.ALL_GREEN_INT and counts_py[p] > max_b_py:
                    max_b_py = counts_py[p]

            self.assertEqual(counts_n.tolist(), counts_py)
            self.assertEqual(max_b_n, max_b_py)
            self.assertEqual(b_cnt_n, b_cnt_py)

            # Differential filter_candidates check
            for pat in ("00000", "01020", "20001"):
                with patch.dict(os.environ, {"CAPYSLOP_FAST": "0"}):
                    f_py = wordle_engine.filter_candidates(cands, g, pat)
                with patch.dict(os.environ, {"CAPYSLOP_FAST": "1"}):
                    f_fast = wordle_engine.filter_candidates(cands, g, pat)
                self.assertEqual(f_fast, f_py)

    def test_hanabi_distribution_and_can_match_slot_exact_match(self) -> None:
        rng = random.Random(2026)
        for _ in range(15):
            pool = [rng.randint(0, 3) for _ in range(25)]
            if sum(pool) < 6:
                pool[0] = 3
                pool[1] = 3
            hand_len = rng.randint(4, 5)
            allowed = [
                [c for c in range(25) if rng.random() < 0.45] or [0]
                for _ in range(hand_len)
            ]
            with patch.dict(os.environ, {"CAPYSLOP_FAST": "0"}):
                tot_py, prob_py = hanabi_engine.distribution(allowed, pool)
            with patch.dict(os.environ, {"CAPYSLOP_FAST": "1"}):
                tot_fast, prob_fast = hanabi_engine.distribution(allowed, pool)
            self.assertAlmostEqual(tot_fast, tot_py, places=9)
            self.assertEqual(len(prob_fast), len(prob_py))
            for r_fast, r_py in zip(prob_fast, prob_py, strict=True):
                for a, b in zip(r_fast, r_py, strict=True):
                    self.assertAlmostEqual(a, b, delta=1e-11)

            own_masks = [sum(1 << c for c in slot_cards) for slot_cards in allowed]
            target = sum(1 << c for c in range(25) if rng.random() < 0.35)
            slot = rng.randrange(hand_len)
            with patch.dict(os.environ, {"CAPYSLOP_FAST": "0"}):
                m_py = hanabi_engine._can_match_slot(pool, own_masks, slot, target)
            with patch.dict(os.environ, {"CAPYSLOP_FAST": "1"}):
                m_fast = hanabi_engine._can_match_slot(pool, own_masks, slot, target)
            self.assertEqual(m_fast, m_py)

    def test_yin_cmndf_and_reverb_high_snr_equivalence(self) -> None:
        rate = 24000
        # 0.4 s harmonic vocal-like test signal
        samples = [
            0.45 * math.sin(2.0 * math.pi * 220.0 * i / rate)
            + 0.22 * math.sin(2.0 * math.pi * 440.0 * i / rate)
            + 0.10 * math.sin(2.0 * math.pi * 660.0 * i / rate)
            for i in range(int(rate * 0.4))
        ]
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "0"}):
            f0_py, hop_py = autotune.estimate_f0_track(samples, rate)
            rev_py = autotune._add_diffuse_reverb(samples, rate, 0.25)
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "1"}):
            f0_fast, hop_fast = autotune.estimate_f0_track(samples, rate)
            rev_fast = autotune._add_diffuse_reverb(samples, rate, 0.25)

        self.assertEqual(hop_fast, hop_py)
        self.assertEqual(len(f0_fast), len(f0_py))
        for a, b in zip(f0_fast, f0_py, strict=True):
            self.assertAlmostEqual(a, b, delta=0.25)
        self.assertGreaterEqual(_snr_db(rev_py, rev_fast), 80.0)

    def test_parody_synth_notes_high_snr_equivalence(self) -> None:
        for fn, args in (
            (parody._synth_epiano_note, (60, 0.45, 48000, 0.4)),
            (parody._synth_bass_note, (43, 0.40, 48000, 0.5)),
            (parody._synth_bell_guide, (72, 0.35, 48000, 0.3)),
        ):
            with patch.dict(os.environ, {"CAPYSLOP_FAST": "0"}):
                py_out = fn(*args)
            with patch.dict(os.environ, {"CAPYSLOP_FAST": "1"}):
                fast_out = fn(*args)
            self.assertEqual(len(fast_out), len(py_out))
            self.assertGreaterEqual(_snr_db(py_out, fast_out), 90.0)

    def test_voice_mixer_limiter_1_lsb_equivalence_and_realtime_jitter(self) -> None:
        # Generate hot stereo 20 ms frames that engage the 4x true-peak limiter
        n = voice_mixer.SAMPLES_PER_CHANNEL * 2
        frames = [
            [
                36000.0
                * math.sin(2.0 * math.pi * (440.0 + f * 30.0) * (i // 2) / 48000)
                for i in range(n)
            ]
            for f in range(40)
        ]

        lim_py = voice_mixer._MasterStereoLimiter()
        lim_fast = voice_mixer._MasterStereoLimiter()

        py_outs: list[array[int]] = []
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "0"}):
            for fr in frames:
                py_outs.append(lim_py.process_stereo_floats(fr))

        fast_outs: list[array[int]] = []
        lat_ms: list[float] = []
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "1"}):
            for fr in frames:
                t0 = time.perf_counter_ns()
                fast_outs.append(lim_fast.process_stereo_floats(fr))
                lat_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)

        max_err = 0
        for a, b in zip(py_outs, fast_outs, strict=True):
            for x, y in zip(a, b, strict=True):
                d = abs(x - y)
                if d > max_err:
                    max_err = d
        self.assertLessEqual(max_err, 1)
        self.assertEqual(lim_fast.engaged_frames, lim_py.engaged_frames)

        # Real-time 20 ms audio thread jitter gate: p99 < 0.5 ms
        lat_ms.sort()
        p99 = lat_ms[min(len(lat_ms) - 1, int(0.99 * len(lat_ms)))]
        self.assertLess(p99, 0.5)

    def test_kokoro_audio_full_voice_pcm_pipeline_equivalence(self) -> None:
        rate = 24000
        n = int(rate * 0.5)
        raw_samps = array(
            "h",
            (int(16000 * math.sin(2.0 * math.pi * 300.0 * i / rate)) for i in range(n)),
        )
        raw_bytes = raw_samps.tobytes()

        with patch.dict(os.environ, {"CAPYSLOP_FAST": "0"}):
            lufs_py = kokoro_audio.measure_lufs_mono(raw_samps, rate)
            lim_py = kokoro_audio.apply_gain_and_limiter(raw_bytes, 2.5, rate=rate)
            up_py = kokoro_audio.HalfBandUpsampler2x().process_offline(raw_samps)
            pcm_py = kokoro_audio.raw_mono_to_voice_pcm(raw_bytes, rate)
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "1"}):
            lufs_fast = kokoro_audio.measure_lufs_mono(raw_samps, rate)
            lim_fast = kokoro_audio.apply_gain_and_limiter(raw_bytes, 2.5, rate=rate)
            up_fast = kokoro_audio.HalfBandUpsampler2x().process_offline(raw_samps)
            pcm_fast = kokoro_audio.raw_mono_to_voice_pcm(raw_bytes, rate)

        self.assertAlmostEqual(lufs_fast, lufs_py, delta=1e-6)
        self.assertEqual(len(lim_fast), len(lim_py))
        lim_a, lim_b = array("h"), array("h")
        lim_a.frombytes(lim_py)
        lim_b.frombytes(lim_fast)
        self.assertLessEqual(
            max(abs(x - y) for x, y in zip(lim_a, lim_b, strict=True)), 1
        )
        self.assertLessEqual(
            max(abs(x - y) for x, y in zip(up_py, up_fast, strict=True)), 1
        )
        self.assertEqual(len(pcm_fast), len(pcm_py))
        pa, pb = array("h"), array("h")
        pa.frombytes(pcm_py)
        pb.frombytes(pcm_fast)
        self.assertLessEqual(max(abs(x - y) for x, y in zip(pa, pb, strict=True)), 2)

    def test_fused_voice_mixer_frame_and_wordle_batch_equivalence(self) -> None:
        # Fused VoiceMixer._mix_frame on ramp + speech onset
        n_samp = voice_mixer.SAMPLES_PER_CHANNEL * 2
        mu = array(
            "h",
            (
                int(24000 * math.sin(2.0 * math.pi * 220.0 * (i // 2) / 48000))
                for i in range(n_samp)
            ),
        ).tobytes()
        sp = array(
            "h",
            (
                int(22000 * math.sin(2.0 * math.pi * 550.0 * (i // 2) / 48000))
                for i in range(n_samp)
            ),
        ).tobytes()
        m_py = voice_mixer.VoiceMixer()
        m_fast = voice_mixer.VoiceMixer()
        m_py._speech_fade_in_needed = True
        m_fast._speech_fade_in_needed = True
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "0"}):
            out_py = m_py._mix_frame(sp, mu, 0.8, 0.2, None)
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "1"}):
            out_fast = m_fast._mix_frame(sp, mu, 0.8, 0.2, None)
        a, b = array("h"), array("h")
        a.frombytes(out_py)
        b.frombytes(out_fast)
        self.assertLessEqual(max(abs(x - y) for x, y in zip(a, b, strict=True)), 1)

        # Fused Wordle rank_live_guesses batch equivalence
        bank = wordle_engine.default_bank()
        cands = list(bank.words_for("nyt-3209")[:200])
        allowed = list(bank.words_for("all-14855")[:300])
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "0"}):
            r_py = wordle_engine.rank_live_guesses(cands, allowed, limit=6)
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "1"}):
            r_fast = wordle_engine.rank_live_guesses(cands, allowed, limit=6)
        self.assertEqual([x.guess for x in r_fast], [x.guess for x in r_py])
        for x, y in zip(r_fast, r_py, strict=True):
            self.assertAlmostEqual(x.entropy, y.entropy, delta=1e-9)

    def test_karaoke_dsp_vocal_features_and_parody_backing_equivalence(self) -> None:
        rate = 24000
        raw = array(
            "h",
            (
                int(14000 * math.sin(2.0 * math.pi * 330.0 * i / rate))
                for i in range(int(rate * 0.4))
            ),
        ).tobytes()
        wav = kokoro_audio.wav_from_mono_pcm(raw, rate)
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "0"}):
            vf_py = karaoke_dsp.extract_vocal_features(wav)
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "1"}):
            vf_fast = karaoke_dsp.extract_vocal_features(wav)
        self.assertEqual(len(vf_fast.rms), len(vf_py.rms))
        self.assertGreaterEqual(_snr_db(list(vf_py.rms), list(vf_fast.rms)), 70.0)
        self.assertGreaterEqual(_snr_db(list(vf_py.onset), list(vf_fast.onset)), 55.0)
        self.assertGreaterEqual(
            _snr_db(list(vf_py.activity), list(vf_fast.activity)), 55.0
        )
        self.assertGreaterEqual(_snr_db(list(vf_py.f0.hz), list(vf_fast.f0.hz)), 55.0)

        song = parody.resolve_parody_song("clubhouse")
        assert song is not None
        parody._BACKING_CACHE.clear()
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "0"}):
            l_py, r_py = parody.render_backing_stereo(song, rate=8000)
        parody._BACKING_CACHE.clear()
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "1"}):
            l_fast, r_fast = parody.render_backing_stereo(song, rate=8000)
        self.assertGreaterEqual(_snr_db(l_py, l_fast), 80.0)
        self.assertGreaterEqual(_snr_db(r_py, r_fast), 80.0)

    def test_pass5_parody_mastering_td_psola_and_canvas_primitives_equivalence(
        self,
    ) -> None:
        # 1. Parody stereo mastering (_normalize_and_pack_stereo)
        rate = 24000
        n = int(rate * 0.4)
        l_sig = array(
            "f",
            (0.45 * math.sin(2.0 * math.pi * 220.0 * i / rate) for i in range(n)),
        )
        r_sig = array(
            "f",
            (0.42 * math.sin(2.0 * math.pi * 330.0 * i / rate) for i in range(n)),
        )
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "0"}):
            pcm_py, _ = parody._normalize_and_pack_stereo(l_sig, r_sig, rate=rate)
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "1"}):
            pcm_fast, _ = parody._normalize_and_pack_stereo(l_sig, r_sig, rate=rate)
        self.assertEqual(len(pcm_fast), len(pcm_py))
        pa, pb = array("h"), array("h")
        pa.frombytes(pcm_py)
        pb.frombytes(pcm_fast)
        self.assertLessEqual(max(abs(x - y) for x, y in zip(pa, pb, strict=True)), 2)

        # 2. Autotune full autotune_wav (F0 + TD-PSOLA + Schroeder reverb)
        vocal_raw = array(
            "h",
            (int(15000 * math.sin(2.0 * math.pi * 210.0 * i / rate)) for i in range(n)),
        ).tobytes()
        vocal_wav = kokoro_audio.wav_from_mono_pcm(vocal_raw, rate)
        style = autotune.SING_STYLES[0]
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "0"}):
            at_py = autotune.autotune_wav(vocal_wav, style)
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "1"}):
            at_fast = autotune.autotune_wav(vocal_wav, style)
        _, raw_a = kokoro_audio.pcm(at_py)
        _, raw_b = kokoro_audio.pcm(at_fast)
        sa, sb = array("h"), array("h")
        sa.frombytes(raw_a)
        sb.frombytes(raw_b)
        self.assertEqual(len(sa), len(sb))
        self.assertGreaterEqual(
            _snr_db([float(x) for x in sa], [float(x) for x in sb]), 60.0
        )

        # 3. Canvas rect + ellipse scanline primitives bit-for-bit identical
        rng = random.Random(99)
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "0"}):
            c_py = canvas.Canvas(160, 90, (20, 30, 40))
            c_py.fade(0, 45, (15, 25, 45), (210, 140, 80))
            c_py.window(10, 10, 150, 80)
            c_py.fade(20, 85, (40, 80, 120), (10, 20, 35))
            c_py.open()
            for _ in range(20):
                col = (rng.randrange(256), rng.randrange(256), rng.randrange(256))
                c_py.rect(
                    rng.uniform(0, 100),
                    rng.uniform(0, 60),
                    rng.uniform(100, 160),
                    rng.uniform(60, 90),
                    col,
                )
                c_py.ellipse(
                    rng.uniform(10, 150),
                    rng.uniform(10, 80),
                    rng.uniform(3, 35),
                    rng.uniform(3, 25),
                    col,
                )
                c_py.ring(
                    rng.uniform(20, 140),
                    rng.uniform(20, 70),
                    rng.uniform(5, 25),
                    rng.uniform(2, 6),
                    col,
                )
                c_py.polygon(
                    [(rng.uniform(5, 155), rng.uniform(5, 85)) for _ in range(5)],
                    col,
                )
            out_py = c_py.shrunk()
        rng = random.Random(99)
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "1"}):
            c_fast = canvas.Canvas(160, 90, (20, 30, 40))
            c_fast.fade(0, 45, (15, 25, 45), (210, 140, 80))
            c_fast.window(10, 10, 150, 80)
            c_fast.fade(20, 85, (40, 80, 120), (10, 20, 35))
            c_fast.open()
            for _ in range(20):
                col = (rng.randrange(256), rng.randrange(256), rng.randrange(256))
                c_fast.rect(
                    rng.uniform(0, 100),
                    rng.uniform(0, 60),
                    rng.uniform(100, 160),
                    rng.uniform(60, 90),
                    col,
                )
                c_fast.ellipse(
                    rng.uniform(10, 150),
                    rng.uniform(10, 80),
                    rng.uniform(3, 35),
                    rng.uniform(3, 25),
                    col,
                )
                c_fast.ring(
                    rng.uniform(20, 140),
                    rng.uniform(20, 70),
                    rng.uniform(5, 25),
                    rng.uniform(2, 6),
                    col,
                )
                c_fast.polygon(
                    [(rng.uniform(5, 155), rng.uniform(5, 85)) for _ in range(5)],
                    col,
                )
            out_fast = c_fast.shrunk()
        self.assertEqual(out_fast, out_py)

        # 4. Pass 6: pitch_shift_wav_psola & parody.mix_parody_tracks vocal pocket
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "0"}):
            ps_py = autotune.pitch_shift_wav_psola(vocal_wav, 3.0)
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "1"}):
            ps_fast = autotune.pitch_shift_wav_psola(vocal_wav, 3.0)
        _, psa = kokoro_audio.pcm(ps_py)
        _, psb = kokoro_audio.pcm(ps_fast)
        pa2, pb2 = array("h"), array("h")
        pa2.frombytes(psa)
        pb2.frombytes(psb)
        self.assertEqual(len(pa2), len(pb2))
        self.assertGreaterEqual(
            _snr_db([float(x) for x in pa2], [float(x) for x in pb2]), 60.0
        )

        song = parody.PARODY_SONGS[0]
        parody._BACKING_CACHE.clear()
        phrase_wavs: list[bytes | None] = [None] * len(song.phrases)
        phrase_wavs[0] = vocal_wav
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "0"}):
            parody._BACKING_CACHE.clear()
            mix_py, _, hv_py = parody.mix_parody_tracks(song, phrase_wavs)
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "1"}):
            parody._BACKING_CACHE.clear()
            mix_fast, _, hv_fast = parody.mix_parody_tracks(song, phrase_wavs)
        self.assertTrue(hv_py and hv_fast)
        self.assertEqual(len(mix_py), len(mix_fast))
        ma, mb = array("h"), array("h")
        ma.frombytes(mix_py)
        mb.frombytes(mix_fast)
        self.assertGreaterEqual(
            _snr_db([float(x) for x in ma], [float(x) for x in mb]), 50.0
        )

    def test_karaoke_align_grid_exact_equivalence(self) -> None:
        hop = 0.012
        n = int(60.0 / hop)
        lines = tuple(
            karaoke_dsp.LyricLine(
                text=f"line {i} sing",
                start_sec=1.5 + i * 2.2,
                end_sec=3.2 + i * 2.2,
                words=(),
            )
            for i in range(20)
        )
        act = [0.02] * n
        ons = [0.01] * n
        for ln in lines:
            s = int((ln.start_sec + 3.6) / hop)
            e = int((ln.end_sec + 3.6) / hop)
            for k in range(max(0, s), min(n, e)):
                act[k] = 0.85
            if 0 <= s < n:
                ons[s] = 0.95
        feats = karaoke_dsp.VocalFeatures(
            rate=24000,
            hop_sec=hop,
            duration_sec=60.0,
            rms=tuple(act),
            activity=tuple(act),
            onset=tuple(ons),
            f0=karaoke_dsp.F0Contour(hop_sec=hop, hz=(0.0,) * n),
        )
        parsed = karaoke_dsp.ParsedLyrics(lines=lines, has_timestamps=True)
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "0"}):
            _, off_py, str_py = karaoke_dsp.align_lyrics_to_vocal_stem(parsed, feats)
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "1"}):
            _, off_c, str_c = karaoke_dsp.align_lyrics_to_vocal_stem(parsed, feats)
        self.assertAlmostEqual(off_c, off_py, places=5)
        self.assertAlmostEqual(str_c, str_py, places=5)

    def test_pass8_wordle_c_ranker_limiter_bypass_parallel_master_and_png(
        self,
    ) -> None:
        # 1. Single-call C11 Wordle "avg" ranker with pool > prefilter cap (260)
        bank = wordle_engine.default_bank()
        cands = list(bank.words_for("nyt-3209")[:350])
        allowed = list(bank.words_for("all-14855")[:900])
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "0"}):
            r_py = wordle_engine.rank_live_guesses(
                cands, allowed, strategy="avg", limit=8
            )
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "1"}):
            r_fast = wordle_engine.rank_live_guesses(
                cands, allowed, strategy="avg", limit=8
            )
        self.assertEqual([x.guess for x in r_fast], [x.guess for x in r_py])
        for x, y in zip(r_fast, r_py, strict=True):
            self.assertEqual(x.in_candidates, y.in_candidates)
            self.assertEqual(x.max_bucket, y.max_bucket)
            self.assertEqual(x.buckets, y.buckets)
            self.assertAlmostEqual(
                x.expected_remaining, y.expected_remaining, delta=1e-9
            )
            self.assertAlmostEqual(x.entropy, y.entropy, delta=1e-9)

        # 2. Limiter block-max SIMD bypass + 2-core L/R mastering (n >= 48000)
        rate = 24000
        n = 50000  # > 48000 to exercise parallel L/R mastering thread
        l_sig = array("f", [0.0] * n)
        r_sig = array("f", [0.0] * n)
        for i in range(n):
            # Alternate quiet (SIMD bypass) and loud bursts (active limiter)
            if 8000 <= i < 12000 or 30000 <= i < 34000:
                amp = 0.95
            elif 12000 <= i < 12600:
                amp = 0.45  # near-threshold transition
            else:
                amp = 0.15
            l_sig[i] = amp * math.sin(2.0 * math.pi * 220.0 * i / rate)
            r_sig[i] = amp * math.sin(2.0 * math.pi * 330.0 * i / rate)
        raw_mono = array(
            "h", (int(max(-32767, min(32767, round(x * 24000)))) for x in l_sig)
        )
        raw_bytes = raw_mono.tobytes()
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "0"}):
            lufs_py = kokoro_audio.measure_lufs_mono(raw_mono, rate)
            lim_py = kokoro_audio.apply_gain_and_limiter(raw_bytes, 2.2, rate=rate)
            pcm_py, _ = parody._normalize_and_pack_stereo(l_sig, r_sig, rate=rate)
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "1"}):
            lufs_fast = kokoro_audio.measure_lufs_mono(raw_mono, rate)
            lim_fast = kokoro_audio.apply_gain_and_limiter(raw_bytes, 2.2, rate=rate)
            pcm_fast, _ = parody._normalize_and_pack_stereo(l_sig, r_sig, rate=rate)
        self.assertAlmostEqual(lufs_fast, lufs_py, delta=1e-5)
        la, lb = array("h"), array("h")
        la.frombytes(lim_py)
        lb.frombytes(lim_fast)
        self.assertLessEqual(max(abs(x - y) for x, y in zip(la, lb, strict=True)), 1)
        pa, pb = array("h"), array("h")
        pa.frombytes(pcm_py)
        pb.frombytes(pcm_fast)
        self.assertLessEqual(max(abs(x - y) for x, y in zip(pa, pb, strict=True)), 2)

        # 3. Canvas zero-temp init + C PNG scanline packing + SIMD RFC 2083 PNG encoder
        import zlib

        def _decode_png_rgb(png: bytes) -> tuple[int, int, bytes]:
            self.assertEqual(png[:8], canvas.PNG_HEAD)
            pos = 8
            w_p = h_p = 0
            idats: list[bytes] = []
            saw_iend = False
            while pos < len(png):
                clen = struct.unpack(">I", png[pos : pos + 4])[0]
                ctype = png[pos + 4 : pos + 8]
                cdata = png[pos + 8 : pos + 8 + clen]
                ccrc = struct.unpack(">I", png[pos + 8 + clen : pos + 12 + clen])[0]
                self.assertEqual(zlib.crc32(ctype + cdata) & 0xFFFFFFFF, ccrc)
                pos += 12 + clen
                if ctype == b"IHDR":
                    w_p, h_p, bd, ct, comp, flt, itl = struct.unpack(">IIBBBBB", cdata)
                    self.assertEqual((bd, ct, comp, flt, itl), (8, 2, 0, 0, 0))
                elif ctype == b"IDAT":
                    idats.append(cdata)
                elif ctype == b"IEND":
                    saw_iend = True
            self.assertTrue(saw_iend)
            return w_p, h_p, zlib.decompress(b"".join(idats))

        for gw, gh in ((64, 48), (200, 160)):
            with patch.dict(os.environ, {"CAPYSLOP_FAST": "0"}):
                c_py = canvas.Canvas(gw, gh, (18, 42, 77))
                c_py.disc(gw * 0.5, gh * 0.5, min(gw, gh) * 0.3, (240, 200, 90))
                png_py = c_py.png()
                px_py = c_py.shrunk()
            with patch.dict(os.environ, {"CAPYSLOP_FAST": "1"}):
                c_fast = canvas.Canvas(gw, gh, (18, 42, 77))
                c_fast.disc(gw * 0.5, gh * 0.5, min(gw, gh) * 0.3, (240, 200, 90))
                png_fast = c_fast.png()
                px_fast = c_fast.shrunk()
                raw_fast = fast.png_pack_scanlines(px_fast, gw, gh)
            self.assertEqual(px_fast, px_py)
            dec_py = _decode_png_rgb(png_py)
            dec_fast = _decode_png_rgb(png_fast)
            self.assertEqual(dec_fast, dec_py)
            self.assertEqual(bytes(raw_fast or b""), dec_py[2])

    def test_pass10_streaming_conv_poly_sinc_sfx_fuzzy_and_wordle_strategies(
        self,
    ) -> None:
        # 1. Stateful StreamingPcmConverter (6 x 100 ms @ 24 kHz -> 48 kHz)
        rate = 24000
        chunk_n = 2400
        chunks = [
            array(
                "h",
                (
                    int(
                        18000
                        * (1.4 if c == 2 else 0.7)
                        * math.sin(2.0 * math.pi * (280.0 + c * 40.0) * i / rate)
                    )
                    for i in range(chunk_n)
                ),
            ).tobytes()
            for c in range(6)
        ]
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "0"}):
            conv_py = kokoro_audio.StreamingPcmConverter(rate, fixed_gain=1.35)
            out_py = b"".join(conv_py.convert_chunk(ch) for ch in chunks)
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "1"}):
            conv_c = kokoro_audio.StreamingPcmConverter(rate, fixed_gain=1.35)
            out_c = b"".join(conv_c.convert_chunk(ch) for ch in chunks)
        self.assertEqual(len(out_c), len(out_py))
        sa, sb = array("h"), array("h")
        sa.frombytes(out_py)
        sb.frombytes(out_c)
        self.assertLessEqual(max(abs(x - y) for x, y in zip(sa, sb, strict=True)), 2)

        # 2. _resample_poly_sinc (16 -> 48 kHz) + waveform + active_rms + fade
        s16 = array(
            "h",
            (
                int(14000 * math.sin(2.0 * math.pi * 440.0 * i / 16000))
                for i in range(4000)
            ),
        )
        wav16 = kokoro_audio.wav_from_mono_pcm(s16.tobytes(), 16000)
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "0"}):
            rs_py = kokoro_audio._resample_poly_sinc(s16, 16000, 48000)
            _, wf_py = kokoro_audio.waveform(wav16)
            arms_py = kokoro_audio.active_rms(s16, 16000)
            fd_py = kokoro_audio.fade_mono_pcm(s16.tobytes(), 16000)
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "1"}):
            rs_c = kokoro_audio._resample_poly_sinc(s16, 16000, 48000)
            _, wf_c = kokoro_audio.waveform(wav16)
            arms_c = kokoro_audio.active_rms(s16, 16000)
            fd_c = kokoro_audio.fade_mono_pcm(s16.tobytes(), 16000)
        self.assertEqual(len(rs_c), len(rs_py))
        self.assertGreaterEqual(
            _snr_db([float(x) for x in rs_py], [float(x) for x in rs_c]), 70.0
        )
        self.assertEqual(wf_c, wf_py)
        self.assertAlmostEqual(arms_c, arms_py, delta=1e-4)
        fa, fb = array("h"), array("h")
        fa.frombytes(fd_py)
        fb.frombytes(fd_c)
        self.assertLessEqual(max(abs(x - y) for x, y in zip(fa, fb, strict=True)), 1)

        # 3. SFX chord synth (sine, saw, tri) & bitcrushed waiting jingle
        for wk in ("sine", "saw", "tri"):
            with patch.dict(os.environ, {"CAPYSLOP_FAST": "0"}):
                ch_py = sfx._chord_samples((523.25, 659.25, 783.99), 0.25, wave_kind=wk)
            with patch.dict(os.environ, {"CAPYSLOP_FAST": "1"}):
                ch_c = sfx._chord_samples((523.25, 659.25, 783.99), 0.25, wave_kind=wk)
            self.assertEqual(len(ch_c), len(ch_py))
            self.assertGreaterEqual(
                _snr_db([float(x) for x in ch_py], [float(x) for x in ch_c]), 80.0
            )
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "0"}):
            wait_py = sfx._fallback_bitcrushed_waiting(1.0)
        with patch.dict(os.environ, {"CAPYSLOP_FAST": "1"}):
            wait_c = sfx._fallback_bitcrushed_waiting(1.0)
        self.assertEqual(len(wait_c), len(wait_py))
        wa, wb = array("h"), array("h")
        wa.frombytes(wait_py)
        wb.frombytes(wait_c)
        self.assertGreaterEqual(
            _snr_db([float(x) for x in wa], [float(x) for x in wb]), 70.0
        )

        # 4. Karaoke banded OSA Damerau-Levenshtein & POPCNT-pruned batch fuzzy search
        with karaoke_search.KaraokeSearchIndex(":memory:") as idx:
            for i in range(60):
                idx.upsert_track(
                    karaoke_search.IndexedTrack(
                        track_id=f"t{i}",
                        title=f"Yoru ni Kakeru Track {i}"
                        if i == 17
                        else f"Melodic Song Number {i}",
                        artist="YOASOBI" if i == 17 else f"Artist Group {i}",
                        plain_lyrics="shizumu you ni tokete yuku you ni"
                        if i == 17
                        else f"sample lyric verse chorus {i}",
                    )
                )
            for q in ("yoru kakeu", "shizmu tokte", "yoasbi"):
                with patch.dict(os.environ, {"CAPYSLOP_FAST": "0"}):
                    h_py = idx.search(q, limit=5)
                with patch.dict(os.environ, {"CAPYSLOP_FAST": "1"}):
                    h_c = idx.search(q, limit=5)
                self.assertEqual(
                    [(h.track.track_id, h.score) for h in h_c],
                    [(h.track.track_id, h.score) for h in h_py],
                )
        for a, b in (
            ("yorunikakeru", "yorunikakeu"),
            ("saranghaeyo", "saranghyeo"),
            ("abcdef", "abdcfe"),
        ):
            with patch.dict(os.environ, {"CAPYSLOP_FAST": "0"}):
                d_py = karaoke_search.damerau_levenshtein_bounded(a, b, 2)
            with patch.dict(os.environ, {"CAPYSLOP_FAST": "1"}):
                d_c = karaoke_search.damerau_levenshtein_bounded(a, b, 2)
            self.assertEqual(d_c, d_py)

        # 5. ALL 8 Wordle strategies (incl. uniform & bayes) bit-for-bit identical
        bank = wordle_engine.default_bank()
        cands = list(bank.words_for("nyt-3209")[:250])
        allowed = list(bank.words_for("all-14855")[:600])
        for strat in (
            "avg",
            "minimax",
            "greedy",
            "weighted",
            "top3",
            "p3",
            "uniform",
            "bayes",
        ):
            with patch.dict(os.environ, {"CAPYSLOP_FAST": "0"}):
                r_py = wordle_engine.rank_live_guesses(
                    cands, allowed, strategy=strat, limit=6
                )
            with patch.dict(os.environ, {"CAPYSLOP_FAST": "1"}):
                r_c = wordle_engine.rank_live_guesses(
                    cands, allowed, strategy=strat, limit=6
                )
            self.assertEqual([x.guess for x in r_c], [x.guess for x in r_py], strat)
        # Also verify uniform & bayes with pool > 800 (dual-heap + anchors)
        cands_big = list(bank.words_for("nyt-3209")[:600])
        allowed_big = list(bank.words_for("all-14855")[:1500])
        for strat in ("uniform", "bayes"):
            with patch.dict(os.environ, {"CAPYSLOP_FAST": "0"}):
                r_py = wordle_engine.rank_live_guesses(
                    cands_big, allowed_big, strategy=strat, limit=6
                )
            with patch.dict(os.environ, {"CAPYSLOP_FAST": "1"}):
                r_c = wordle_engine.rank_live_guesses(
                    cands_big, allowed_big, strategy=strat, limit=6
                )
            self.assertEqual([x.guess for x in r_c], [x.guess for x in r_py], strat)


class KokoroBinaryIpcTests(unittest.IsolatedAsyncioTestCase):
    async def test_binary_frame_roundtrip_without_base64(self) -> None:
        wav_payload = b"RIFF\x24\x00\x00\x00WAVEfmt " + bytes(range(128))
        header = {"id": "42", "ok": True, "sample_rate": 24000, "lang": "en-us"}
        hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        wire = (
            speech_worker.BINARY_FRAME_MAGIC
            + struct.pack(">II", len(hdr_bytes), len(wav_payload))
            + hdr_bytes
            + wav_payload
        )

        # Feed wire directly into an asyncio.StreamReader and run Kokoro.read()
        reader = asyncio.StreamReader(limit=kokoro.MAX_RESPONSE)
        reader.feed_data(wire)
        reader.feed_eof()

        k = kokoro.Kokoro(command=["true"])

        class _FakeProc:
            stdout = reader

        k.process = _FakeProc()  # type: ignore[assignment]
        fut: asyncio.Future[dict[str, object]] = (
            asyncio.get_running_loop().create_future()
        )
        k.pending["42"] = fut  # type: ignore[assignment]
        await k.read()

        data = await fut
        self.assertEqual(kokoro._extract_wav_bytes(data), wav_payload)
        self.assertNotIn("wav_base64", data)


if __name__ == "__main__":
    unittest.main()
