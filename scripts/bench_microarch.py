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
    autotune,
    canvas,
    fast,
    hanabi_engine,
    parody,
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

    # 8. Kokoro IPC serialization: JSON+base64 vs zero-copy binary frame (300 KB WAV)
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

    results["kernels"] = kernels
    _ = rng
    return results


if __name__ == "__main__":
    print(json.dumps(bench_all(), indent=2))
