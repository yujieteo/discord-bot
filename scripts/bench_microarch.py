#!/usr/bin/env python3
"""Before/after microarchitectural benchmark harness for libcapyfast kernels.

Measures pure-Python baseline (`CAPYSLOP_FAST=0`) vs native C11 SIMD/bit-parallel
kernels (`CAPYSLOP_FAST=1`) on the exact hot workloads of capyslop.

Run on desktop (pinned to physical core 0):
    taskset -c 0 nix develop -c python3 scripts/bench_microarch.py
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from friendbot import (  # noqa: E402
    art,
    autotune,
    canvas,
    fast,
    hanabi_engine,
    karaoke_dsp,
    karaoke_search,
    kokoro_audio,
    parody,
    sfx,
    voice_mixer,
    wordle_engine,
)


def _median_ms(fn, repeats: int = 7) -> float:
    # Warm up cache & branch predictors
    fn()
    samples: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns() - t0) / 1_000_000.0)
    samples.sort()
    return samples[len(samples) // 2]


def bench_all() -> dict[str, object]:
    results: dict[str, object] = {
        "isa": fast.isa_info(),
        "available": fast.is_available(),
        "kernels": {},
    }
    kernels: dict[str, dict[str, float]] = {}

    # 1. YIN + Schroeder reverb (0.6 s vocal clip @ 24 kHz)
    rate = 24000
    vocal = [
        0.45 * math.sin(2.0 * math.pi * 220.0 * i / rate)
        + 0.20 * math.sin(2.0 * math.pi * 440.0 * i / rate)
        for i in range(int(rate * 0.6))
    ]
    os.environ["CAPYSLOP_FAST"] = "0"
    yin_py = _median_ms(lambda: autotune.estimate_f0_track(vocal, rate), repeats=3)
    rev_py = _median_ms(
        lambda: autotune._add_diffuse_reverb(vocal, rate, 0.25), repeats=5
    )
    os.environ["CAPYSLOP_FAST"] = "1"
    yin_c = _median_ms(lambda: autotune.estimate_f0_track(vocal, rate), repeats=5)
    rev_c = _median_ms(
        lambda: autotune._add_diffuse_reverb(vocal, rate, 0.25), repeats=7
    )
    kernels["autotune_yin_f0_track"] = {
        "python_ms": round(yin_py, 3),
        "native_ms": round(yin_c, 3),
        "speedup_x": round(yin_py / max(0.001, yin_c), 1),
    }
    kernels["autotune_schroeder_reverb"] = {
        "python_ms": round(rev_py, 3),
        "native_ms": round(rev_c, 3),
        "speedup_x": round(rev_py / max(0.001, rev_c), 1),
    }

    # 2. VoiceMixer 4x True-Peak Stereo Limiter (50 x 20 ms = 1.0 s real-time audio)
    n_frame = voice_mixer.SAMPLES_PER_CHANNEL * 2
    hot_frame = [
        36000.0 * math.sin(2.0 * math.pi * 440.0 * (i // 2) / 48000)
        for i in range(n_frame)
    ]

    def _run_limiter() -> None:
        lim = voice_mixer._MasterStereoLimiter()
        for _ in range(50):
            lim.process_stereo_floats(hot_frame)

    os.environ["CAPYSLOP_FAST"] = "0"
    lim_py = _median_ms(_run_limiter, repeats=5)
    os.environ["CAPYSLOP_FAST"] = "1"
    lim_c = _median_ms(_run_limiter, repeats=7)
    kernels["voice_mixer_limiter_1s_audio"] = {
        "python_ms": round(lim_py, 3),
        "native_ms": round(lim_c, 3),
        "speedup_x": round(lim_py / max(0.001, lim_c), 1),
        "per_20ms_frame_native_ms": round(lim_c / 50.0, 4),
    }

    # 3. Canvas 2x2 downsample (400x300 output = 800x600 supersampled = 1.44 MB)
    c = canvas.Canvas(400, 300, (240, 235, 220))
    c.disc(200, 150, 120, (40, 90, 140))
    os.environ["CAPYSLOP_FAST"] = "0"
    can_py = _median_ms(c.shrunk, repeats=3)
    os.environ["CAPYSLOP_FAST"] = "1"
    can_c = _median_ms(c.shrunk, repeats=7)
    kernels["canvas_downsample_400x300"] = {
        "python_ms": round(can_py, 3),
        "native_ms": round(can_c, 3),
        "speedup_x": round(can_py / max(0.001, can_c), 1),
    }

    # 4. Wordle live solver ranking (800 candidates x 260 guess pool)
    bank = wordle_engine.default_bank()
    cands = list(bank.words_for("nyt-3209")[:800])
    allowed = list(bank.words_for("all-14855")[:1200])
    os.environ["CAPYSLOP_FAST"] = "0"
    wrd_py = _median_ms(
        lambda: wordle_engine.rank_live_guesses(cands, allowed, limit=5), repeats=3
    )
    os.environ["CAPYSLOP_FAST"] = "1"
    wrd_c = _median_ms(
        lambda: wordle_engine.rank_live_guesses(cands, allowed, limit=5), repeats=5
    )
    kernels["wordle_rank_live_guesses"] = {
        "python_ms": round(wrd_py, 3),
        "native_ms": round(wrd_c, 3),
        "speedup_x": round(wrd_py / max(0.001, wrd_c), 1),
    }

    # 5. Hanabi exact belief DP (50 calls)
    rng = random.Random(42)
    pool = [3, 2, 2, 2, 1] * 5
    allowed_h = [[i for i in range(25) if (i + slot) % 2 == 0] for slot in range(5)]

    def _run_hanabi() -> None:
        for _ in range(50):
            hanabi_engine.distribution(allowed_h, pool)

    os.environ["CAPYSLOP_FAST"] = "0"
    han_py = _median_ms(_run_hanabi, repeats=5)
    os.environ["CAPYSLOP_FAST"] = "1"
    han_c = _median_ms(_run_hanabi, repeats=7)
    kernels["hanabi_exact_belief_50x"] = {
        "python_ms": round(han_py, 3),
        "native_ms": round(han_c, 3),
        "speedup_x": round(han_py / max(0.001, han_c), 1),
    }

    # 6. Parody Rhodes electric piano synth (10 notes x 0.5 s @ 48 kHz = 240K samples)
    def _run_parody() -> None:
        for midi in (60, 64, 67, 71, 62, 65, 69, 72, 60, 67):
            parody._synth_epiano_note(midi, 0.5, 48000, 0.35)

    os.environ["CAPYSLOP_FAST"] = "0"
    par_py = _median_ms(_run_parody, repeats=3)
    os.environ["CAPYSLOP_FAST"] = "1"
    par_c = _median_ms(_run_parody, repeats=7)
    kernels["parody_epiano_10_notes"] = {
        "python_ms": round(par_py, 3),
        "native_ms": round(par_c, 3),
        "speedup_x": round(par_py / max(0.001, par_c), 1),
    }

    # 7. Pure C kernel isolation (without Python list boxing) for YIN + Wordle + Kokoro
    import base64
    import ctypes
    import json
    import struct
    from array import array

    lib = fast._load()
    if lib is not None:
        ds_arr = array("f", vocal[::4])
        cm_arr = array("d", [0.0]) * 85
        rms_c = ctypes.c_double(0.0)
        ds_p = ctypes.cast(ds_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_float))
        cm_p = ctypes.cast(cm_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_double))

        def _pure_yin_40_frames() -> None:
            for st_i in range(0, 40 * 72, 72):
                lib.capy_yin_diff_cmndf(
                    ds_p, len(ds_arr), st_i, 150, 80, cm_p, ctypes.byref(rms_c)
                )

        yin_pure_c = _median_ms(_pure_yin_40_frames, repeats=9)
        kernels["pure_c_yin_40_frames"] = {
            "python_ms": round(yin_py, 3),
            "native_kernel_ms": round(yin_pure_c, 3),
            "kernel_speedup_x": round(yin_py / max(0.001, yin_pure_c), 1),
        }

        packed = fast.wordle_pack_candidates(cands)
        cnt_arr = array("i", [0]) * 243
        st_arr = array("d", [0.0]) * 13
        c_ptr = ctypes.cast(ctypes.c_char_p(packed), ctypes.POINTER(ctypes.c_uint8))
        cnt_p = ctypes.cast(cnt_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_int32))
        st_p = ctypes.cast(st_arr.buffer_info()[0], ctypes.POINTER(ctypes.c_double))
        pool_b = [w.encode("ascii") for w in allowed[:260]]

        def _pure_wordle_260() -> None:
            for gb in pool_b:
                g_p = ctypes.cast(ctypes.c_char_p(gb), ctypes.POINTER(ctypes.c_uint8))
                lib.capy_wordle_eval_stats(c_ptr, len(cands), g_p, cnt_p, st_p)

        wrd_pure_c = _median_ms(_pure_wordle_260, repeats=7)
        kernels["pure_c_wordle_260x800"] = {
            "python_ms": round(wrd_py, 3),
            "native_kernel_ms": round(wrd_pure_c, 3),
            "kernel_speedup_x": round(wrd_py / max(0.001, wrd_pure_c), 1),
        }

        packed_pool = b"".join(pool_b)
        wrd_soa_c = _median_ms(
            lambda: fast.wordle_eval_batch(
                packed, len(cands), packed_pool, len(pool_b)
            ),
            repeats=11,
        )
        kernels["pure_c_wordle_soa_simd_260x800"] = {
            "python_ms": round(wrd_py, 3),
            "native_kernel_ms": round(wrd_soa_c, 3),
            "kernel_speedup_x": round(wrd_py / max(0.001, wrd_soa_c), 1),
        }

    # 8. Kokoro Audio full TTS post-processing pipeline (2 s @ 24 kHz -> 48 kHz stereo)
    tts_samps = array(
        "h",
        (
            int(14000 * math.sin(2.0 * math.pi * 260.0 * i / 24000))
            for i in range(48000)
        ),
    )
    tts_raw = tts_samps.tobytes()
    os.environ["CAPYSLOP_FAST"] = "0"
    ka_py = _median_ms(
        lambda: kokoro_audio.raw_mono_to_voice_pcm(tts_raw, 24000), repeats=3
    )
    os.environ["CAPYSLOP_FAST"] = "1"
    ka_c = _median_ms(
        lambda: kokoro_audio.raw_mono_to_voice_pcm(tts_raw, 24000), repeats=7
    )
    kernels["kokoro_audio_2s_to_voice_pcm"] = {
        "python_ms": round(ka_py, 3),
        "native_ms": round(ka_c, 3),
        "speedup_x": round(ka_py / max(0.001, ka_c), 1),
    }

    # 9. Karaoke DSP vocal feature extraction (2 s vocal @ 24 kHz)
    kar_wav = kokoro_audio.wav_from_mono_pcm(tts_raw, 24000)
    os.environ["CAPYSLOP_FAST"] = "0"
    kd_py = _median_ms(lambda: karaoke_dsp.extract_vocal_features(kar_wav), repeats=3)
    os.environ["CAPYSLOP_FAST"] = "1"
    kd_c = _median_ms(lambda: karaoke_dsp.extract_vocal_features(kar_wav), repeats=5)
    kernels["karaoke_dsp_2s_vocal_features"] = {
        "python_ms": round(kd_py, 3),
        "native_ms": round(kd_c, 3),
        "speedup_x": round(kd_py / max(0.001, kd_c), 1),
    }

    # 10. Parody full song backing track synthesis (24 kHz stereo)
    song = parody.resolve_parody_song("clubhouse")
    assert song is not None

    def _run_backing() -> None:
        parody._BACKING_CACHE.clear()
        parody.render_backing_stereo(song, rate=24000)

    os.environ["CAPYSLOP_FAST"] = "0"
    pb_py = _median_ms(_run_backing, repeats=2)
    os.environ["CAPYSLOP_FAST"] = "1"
    pb_c = _median_ms(_run_backing, repeats=5)
    kernels["parody_full_backing_24k"] = {
        "python_ms": round(pb_py, 3),
        "native_ms": round(pb_c, 3),
        "speedup_x": round(pb_py / max(0.001, pb_c), 1),
    }

    # 11. Fused VoiceMixer._mix_frame (50 x 20 ms ramp+onset+hot frames = 1 s audio)
    mu_b = array(
        "h",
        (
            int(24000 * math.sin(2.0 * math.pi * 220.0 * (i // 2) / 48000))
            for i in range(n_frame)
        ),
    ).tobytes()
    sp_b = array(
        "h",
        (
            int(22000 * math.sin(2.0 * math.pi * 550.0 * (i // 2) / 48000))
            for i in range(n_frame)
        ),
    ).tobytes()

    def _run_mix_frame_50() -> None:
        vm = voice_mixer.VoiceMixer()
        for _ in range(50):
            vm._speech_fade_in_needed = True
            vm._mix_frame(sp_b, mu_b, 0.8, 0.2, None)

    os.environ["CAPYSLOP_FAST"] = "0"
    vm_py = _median_ms(_run_mix_frame_50, repeats=3)
    os.environ["CAPYSLOP_FAST"] = "1"
    vm_c = _median_ms(_run_mix_frame_50, repeats=7)
    kernels["voice_mixer_fused_mix_1s"] = {
        "python_ms": round(vm_py, 3),
        "native_ms": round(vm_c, 3),
        "speedup_x": round(vm_py / max(0.001, vm_c), 1),
        "per_20ms_frame_native_ms": round(vm_c / 50.0, 4),
    }

    # 12. Parody stereo mastering (_normalize_and_pack_stereo 2s @ 24k -> 48k stereo)
    l_2s = array(
        "f",
        (0.45 * math.sin(2.0 * math.pi * 220.0 * i / 24000) for i in range(48000)),
    )
    r_2s = array(
        "f",
        (0.42 * math.sin(2.0 * math.pi * 330.0 * i / 24000) for i in range(48000)),
    )
    os.environ["CAPYSLOP_FAST"] = "0"
    pm_py = _median_ms(
        lambda: parody._normalize_and_pack_stereo(l_2s, r_2s, rate=24000), repeats=2
    )
    os.environ["CAPYSLOP_FAST"] = "1"
    pm_c = _median_ms(
        lambda: parody._normalize_and_pack_stereo(l_2s, r_2s, rate=24000), repeats=5
    )
    kernels["parody_master_stereo_2s"] = {
        "python_ms": round(pm_py, 3),
        "native_ms": round(pm_c, 3),
        "speedup_x": round(pm_py / max(0.001, pm_c), 1),
    }

    # 13. Full autotune_wav (0.6 s vocal: F0 + TD-PSOLA + Schroeder reverb)
    voc_raw = array("h", (int(15000 * v) for v in vocal)).tobytes()
    voc_wav = kokoro_audio.wav_from_mono_pcm(voc_raw, rate)
    pop_style = autotune.SING_STYLES[0]
    os.environ["CAPYSLOP_FAST"] = "0"
    at_py = _median_ms(lambda: autotune.autotune_wav(voc_wav, pop_style), repeats=3)
    os.environ["CAPYSLOP_FAST"] = "1"
    at_c = _median_ms(lambda: autotune.autotune_wav(voc_wav, pop_style), repeats=5)
    kernels["autotune_full_wav_0.6s"] = {
        "python_ms": round(at_py, 3),
        "native_ms": round(at_c, 3),
        "speedup_x": round(at_py / max(0.001, at_c), 1),
    }

    # 13b. Full parody mix_parody_tracks (backing + vocal pocket + 48k master)
    phrase_wavs: list[bytes | None] = [None] * len(song.phrases)
    phrase_wavs[0] = voc_wav

    def _run_mix() -> bytes:
        parody._BACKING_CACHE.clear()
        pcm_out, _, _ = parody.mix_parody_tracks(song, phrase_wavs)
        return pcm_out

    os.environ["CAPYSLOP_FAST"] = "0"
    mx_py = _median_ms(_run_mix, repeats=2)
    os.environ["CAPYSLOP_FAST"] = "1"
    mx_c = _median_ms(_run_mix, repeats=3)
    kernels["parody_full_song_mix_and_master"] = {
        "python_ms": round(mx_py, 3),
        "native_ms": round(mx_c, 3),
        "speedup_x": round(mx_py / max(0.001, mx_c), 1),
    }

    # 13c. Full procedural capybara art render + 2x2 downsample + PNG encode
    art_style = next(iter(art.STYLES))
    os.environ["CAPYSLOP_FAST"] = "0"
    art_py = _median_ms(
        lambda: art.paint_art(art_style, "sunset forest capy"), repeats=3
    )
    os.environ["CAPYSLOP_FAST"] = "1"
    art_c = _median_ms(
        lambda: art.paint_art(art_style, "sunset forest capy"), repeats=5
    )
    kernels["art_paint_capy_png"] = {
        "python_ms": round(art_py, 3),
        "native_ms": round(art_c, 3),
        "speedup_x": round(art_py / max(0.001, art_c), 1),
    }

    # 13d. O(N + G*L) prefix-sum karaoke forced-alignment grid (120 s, 40 lines)
    k_hop = 0.012
    k_n = int(120.0 / k_hop)
    k_lines = tuple(
        karaoke_dsp.LyricLine(
            text=f"line {i} singing now",
            start_sec=2.0 + i * 2.4,
            end_sec=3.9 + i * 2.4,
            words=(),
        )
        for i in range(40)
    )
    k_act = [0.02] * k_n
    k_ons = [0.01] * k_n
    for ln in k_lines:
        s_i = int((ln.start_sec + 4.8) / k_hop)
        e_i = int((ln.end_sec + 4.8) / k_hop)
        for idx_k in range(max(0, s_i), min(k_n, e_i)):
            k_act[idx_k] = 0.85
        if 0 <= s_i < k_n:
            k_ons[s_i] = 0.95
    k_feats = karaoke_dsp.VocalFeatures(
        rate=24000,
        hop_sec=k_hop,
        duration_sec=120.0,
        rms=tuple(k_act),
        activity=tuple(k_act),
        onset=tuple(k_ons),
        f0=karaoke_dsp.F0Contour(hop_sec=k_hop, hz=(0.0,) * k_n),
    )
    k_parsed = karaoke_dsp.ParsedLyrics(lines=k_lines, has_timestamps=True)
    os.environ["CAPYSLOP_FAST"] = "0"
    ka_py = _median_ms(
        lambda: karaoke_dsp.align_lyrics_to_vocal_stem(k_parsed, k_feats), repeats=2
    )
    os.environ["CAPYSLOP_FAST"] = "1"
    ka_c = _median_ms(
        lambda: karaoke_dsp.align_lyrics_to_vocal_stem(k_parsed, k_feats), repeats=7
    )
    kernels["karaoke_align_120s_40_lines"] = {
        "python_ms": round(ka_py, 3),
        "native_ms": round(ka_c, 3),
        "speedup_x": round(ka_py / max(0.001, ka_c), 1),
    }

    # 13e. Autotune word segmentation windowed RMS (3 s @ 24 kHz, 10 words)
    seg_rate = 24000
    seg_n = seg_rate * 3
    seg_samps = array(
        "f",
        (
            0.4
            * math.sin(2.0 * math.pi * 180.0 * i / seg_rate)
            * (0.2 + 0.8 * (math.sin(2.0 * math.pi * 3.0 * i / seg_rate) > 0.0))
            for i in range(seg_n)
        ),
    )
    os.environ["CAPYSLOP_FAST"] = "1"
    seg_f0s, seg_hop = autotune.estimate_f0_track(seg_samps, seg_rate)
    seg_words = [
        "never",
        "gonna",
        "give",
        "you",
        "up",
        "never",
        "gonna",
        "let",
        "you",
        "down",
    ]
    os.environ["CAPYSLOP_FAST"] = "0"
    sw_py = _median_ms(
        lambda: autotune.segment_spoken_words(
            seg_samps, seg_rate, seg_words, f0s=seg_f0s, hop=seg_hop
        ),
        repeats=5,
    )
    os.environ["CAPYSLOP_FAST"] = "1"
    sw_c = _median_ms(
        lambda: autotune.segment_spoken_words(
            seg_samps, seg_rate, seg_words, f0s=seg_f0s, hop=seg_hop
        ),
        repeats=15,
    )
    kernels["autotune_segment_words_3s"] = {
        "python_ms": round(sw_py, 3),
        "native_ms": round(sw_c, 3),
        "speedup_x": round(sw_py / max(0.001, sw_c), 1),
    }

    # 14. Kokoro IPC serialization: JSON+base64 vs zero-copy binary frame (300 KB WAV)
    wav_300k = bytes(range(256)) * 1200

    def _ipc_b64() -> bytes:
        line = json.dumps(
            {"id": "1", "ok": True, "wav_base64": base64.b64encode(wav_300k).decode()}
        ).encode("utf-8")
        parsed = json.loads(line)
        return base64.b64decode(parsed["wav_base64"], validate=True)

    def _ipc_bin() -> bytes:
        hdr = json.dumps({"id": "1", "ok": True}, separators=(",", ":")).encode()
        wire = b"\x00CAPYBIN\n" + struct.pack(">II", len(hdr), len(wav_300k)) + hdr
        hlen, wlen = struct.unpack(">II", wire[9:17])
        _ = json.loads(wire[17 : 17 + hlen])
        return wav_300k[:wlen]

    b64_ms = _median_ms(_ipc_b64, repeats=15)
    bin_ms = _median_ms(_ipc_bin, repeats=15)
    kernels["kokoro_ipc_300kb_wav"] = {
        "json_base64_ms": round(b64_ms, 3),
        "binary_frame_ms": round(bin_ms, 3),
        "speedup_x": round(b64_ms / max(0.001, bin_ms), 1),
        "wire_bytes_saved_pct": 25.0,
    }

    # 15. Pass 10: StreamingPcmConverter (10 x 100 ms chunks = 1 s live Gemini audio)
    st_chunks = [
        array(
            "h",
            (
                int(16000 * math.sin(2.0 * math.pi * (240.0 + c * 25.0) * i / 24000))
                for i in range(2400)
            ),
        ).tobytes()
        for c in range(10)
    ]

    def _run_stream_conv() -> None:
        conv = kokoro_audio.StreamingPcmConverter(24000, fixed_gain=1.25)
        for ch in st_chunks:
            conv.convert_chunk(ch)

    os.environ["CAPYSLOP_FAST"] = "0"
    sc_py = _median_ms(_run_stream_conv, repeats=3)
    os.environ["CAPYSLOP_FAST"] = "1"
    sc_c = _median_ms(_run_stream_conv, repeats=9)
    kernels["streaming_pcm_conv_1s_live"] = {
        "python_ms": round(sc_py, 3),
        "native_ms": round(sc_c, 3),
        "speedup_x": round(sc_py / max(0.001, sc_c), 1),
    }

    # 16. Pass 10: Arbitrary-rate Blackman-sinc resampler (0.5 s 16 kHz -> 48 kHz)
    s16_arr = array(
        "h",
        (int(14000 * math.sin(2.0 * math.pi * 440.0 * i / 16000)) for i in range(8000)),
    )
    os.environ["CAPYSLOP_FAST"] = "0"
    rs_py = _median_ms(
        lambda: kokoro_audio._resample_poly_sinc(s16_arr, 16000, 48000), repeats=2
    )
    os.environ["CAPYSLOP_FAST"] = "1"
    rs_c = _median_ms(
        lambda: kokoro_audio._resample_poly_sinc(s16_arr, 16000, 48000), repeats=9
    )
    kernels["resample_poly_sinc_16k_to_48k"] = {
        "python_ms": round(rs_py, 3),
        "native_ms": round(rs_c, 3),
        "speedup_x": round(rs_py / max(0.001, rs_c), 1),
    }

    # 17. Pass 10: SFX 5 s bitcrushed waiting jingle synthesis (cold)
    os.environ["CAPYSLOP_FAST"] = "0"
    sfx_py = _median_ms(lambda: sfx._fallback_bitcrushed_waiting(5.0), repeats=2)
    os.environ["CAPYSLOP_FAST"] = "1"
    sfx_c = _median_ms(lambda: sfx._fallback_bitcrushed_waiting(5.0), repeats=9)
    kernels["sfx_waiting_jingle_5s"] = {
        "python_ms": round(sfx_py, 3),
        "native_ms": round(sfx_c, 3),
        "speedup_x": round(sfx_py / max(0.001, sfx_c), 1),
    }

    # 18. Pass 10: Karaoke local catalog fuzzy search (250 tracks, typo query)
    k_idx = karaoke_search.KaraokeSearchIndex(":memory:")
    for ti in range(250):
        k_idx.upsert_track(
            karaoke_search.IndexedTrack(
                track_id=f"tr{ti}",
                title="Yoru ni Kakeru" if ti == 123 else f"Acoustic Ballad Song {ti}",
                artist="YOASOBI" if ti == 123 else f"Performer Band {ti}",
                plain_lyrics=(
                    "shizumu you ni tokete yuku you ni futari dake no sora"
                    if ti == 123
                    else f"midnight melody harmony rhythm chorus verse {ti} alpha beta"
                ),
            )
        )
    os.environ["CAPYSLOP_FAST"] = "0"
    ks_py = _median_ms(lambda: k_idx.search("shizmu tokte yuku", limit=5), repeats=3)
    os.environ["CAPYSLOP_FAST"] = "1"
    ks_c = _median_ms(lambda: k_idx.search("shizmu tokte yuku", limit=5), repeats=9)
    kernels["karaoke_fuzzy_search_250_tracks"] = {
        "python_ms": round(ks_py, 3),
        "native_ms": round(ks_c, 3),
        "speedup_x": round(ks_py / max(0.001, ks_c), 1),
    }

    # 19. Pass 10: Wordle minimax strategy end-to-end (800 cands x 1200 allowed)
    os.environ["CAPYSLOP_FAST"] = "0"
    wm_py = _median_ms(
        lambda: wordle_engine.rank_live_guesses(
            cands, allowed, strategy="minimax", limit=5
        ),
        repeats=2,
    )
    os.environ["CAPYSLOP_FAST"] = "1"
    wm_c = _median_ms(
        lambda: wordle_engine.rank_live_guesses(
            cands, allowed, strategy="minimax", limit=5
        ),
        repeats=7,
    )
    kernels["wordle_rank_minimax_strategy"] = {
        "python_ms": round(wm_py, 3),
        "native_ms": round(wm_c, 3),
        "speedup_x": round(wm_py / max(0.001, wm_c), 1),
    }

    # 20. Pass 11: Wordle adversarial Bayes strategy end-to-end (800 x 1200)
    os.environ["CAPYSLOP_FAST"] = "0"
    wb_py = _median_ms(
        lambda: wordle_engine.rank_live_guesses(
            cands, allowed, strategy="bayes", limit=5
        ),
        repeats=2,
    )
    os.environ["CAPYSLOP_FAST"] = "1"
    wb_c = _median_ms(
        lambda: wordle_engine.rank_live_guesses(
            cands, allowed, strategy="bayes", limit=5
        ),
        repeats=7,
    )
    kernels["wordle_rank_bayes_strategy"] = {
        "python_ms": round(wb_py, 3),
        "native_ms": round(wb_c, 3),
        "speedup_x": round(wb_py / max(0.001, wb_c), 1),
    }

    results["kernels"] = kernels
    _ = rng
    return results


if __name__ == "__main__":
    print(json.dumps(bench_all(), indent=2))
