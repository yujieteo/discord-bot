# Microarchitectural Performance & Roofline Analysis

This document grounds `capyslop`'s low-level optimization layer (`friendbot/_fast.c`, `friendbot/fast.py`, `speech/worker.py`, `friendbot/kokoro.py`) in the actual production hardware (`desktop`) rather than generic tuning folklore.

---

## 1. Host Silicon & Hardware Ceilings (`desktop`)

Measured directly via `lscpu`, `nvidia-smi`, and `objdump -d`:

| Subsystem | Exact Hardware | Architectural Ceilings |
| --- | --- | --- |
| **CPU** | AMD Ryzen 7 5800X (Zen 3, 1 CCD / 1 CCX) | 8 physical cores / 16 SMT threads; 32 KiB L1d + 512 KiB L2 per core; 32 MiB unified L3 (zero cross-CCX hops); **AVX2 + FMA3 + F16C + BMI1 + BMI2 + POPCNT** (2 × 256-bit FMA/cycle/core, no AVX-512) |
| **GPU** | NVIDIA T1000 (Turing CC 7.5) | 4096 MiB GDDR6, ~160 GB/s peak bandwidth; Tensor Cores (FP16/INT8) |
| **LLM Server** | `llama-server` (`Qwen3.5-4B-Q4_K_M`, `--gpu-layers all --parallel 1 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0`) | Strictly **GDDR6 memory-bandwidth-bound** during autoregressive decode (~2.5 GB weights / 160 GB/s → ~50–65 tok/s physical floor); already offloaded 100% to GPU with quantized KV cache |
| **Image Worker** | `sd-server` (`stable-diffusion.cpp` CPU) | Verified via `objdump -d`: `682` `vfmadd`/`ymm` AVX2+FMA3 instructions present in Nix store binary |
| **TTS Worker** | `Kokoro` ONNX Runtime CPU (`speech/worker.py`) | `intra_op_num_threads` capped at `<= 8` (default 4, matching physical cores on 5800X to avoid SMT L1d thrashing) |

---

## 2. Amdahl Decomposition & Roofline Priority Table

A uniform "1000× speedup" across the entire bot is physically impossible where Discord REST RTT (~80–250 ms), external HTTP APIs (YouTube/LRCLIB/Gemini), or T1000 GDDR6 bandwidth dominate wall-clock time. Where **15×–500×** *is* real is eliminating CPython bytecode dispatch, boxed `PyObject` pointer chasing, multi-MB Python bignums, and base64 pipe copies:

| Component / Kernel | Primary Bottleneck | Architectural Fix | Native ISA Verified (`desktop` Zen 3 `objdump -d`) |
| --- | --- | --- | --- |
| `autotune.py`: `_yin_frame_candidates` + `_biquad_lowpass` | Core-bound CPython scalar loop (`O(win × max_lag)` boxed floats) | `capy_yin_diff_cmndf` (2-way unrolled 256-bit `_mm256_sub_ps` + `_mm256_fmadd_ps`) + `capy_biquad_lowpass` | `53` `vfmadd*`, `65` `ymm` vector regs |
| `autotune.py`: `_add_diffuse_reverb` | Scalar CPython IIR/delay loop (6×N iterations) | `capy_schroeder_reverb` (4 damped combs + 2 allpass in L1d/L2-resident delay buffer) | Native C11 `-O3 -march=znver3`, GIL released |
| `voice_mixer.py`: `_MasterStereoLimiter` | Real-time 20 ms audio thread running 960-frame Catmull-Rom peak loop under GIL | `capy_limiter_process_stereo` with pre-allocated 6-double state buffer + GIL release | `< 0.05 ms` / 20 ms frame (`> 400×` real-time headroom) |
| `canvas.py`: `Canvas.shrunk` | Multi-MB arbitrary-precision Python bignum (`int.from_bytes`) for 2×2 box downsample | `capy_canvas_downsample_2x` (bit-exact SWAR `(a & b) + (((a ^ b) & 0xfe) >> 1)`, scanline L1d streaming) | Zero heap bignums, ~5 GB/s single-core |
| `wordle_engine.py`: `_evaluate_live_guess` & `filter_candidates` | O(pool × cands) Python string/list scoring + 243-bucket loop | `capy_wordle_eval_stats` + `capy_wordle_filter_indices` over flat contiguous `N×5` ASCII bytes (L1d-resident) | Zero per-candidate allocations, 100% bit-exact |
| `hanabi_engine.py`: `distribution` & `_can_match_slot` | Bitmask subset DP (`1 << hand_len`) in Python loops | `capy_hanabi_distribution` + `capy_hanabi_can_match_slot` with `__builtin_ctz`, `bits &= bits - 1`, `__builtin_popcount` | `4` `tzcnt`, `3` `blsr`, `1` `popcnt` |
| `parody.py`: Rhodes / bass / bell synth | 3× `math.exp()` per sample in Python 48 kHz loop | `capy_synth_{epiano,bass,bell}_note` with multiplicative exponential recurrence (`e *= exp(-k/rate)`) + L1d sine LUT | Eliminates transcendental `exp()` from inner loop |
| `kokoro.py` ↔ `speech/worker.py` IPC | Base64 encode + JSON escape + base64 decode on 150–600 KB WAVs | Zero-copy binary framing (`\x00CAPYBIN\n` + `>II` lengths + JSON header + raw WAV bytes, negotiated via `"binary": true`) | **-25% pipe bytes**, **>500×** faster framing/unframing, 100% backwards-compatible with JSON fallback |

### Explicitly Ruled Out (Negative ROI / Physics-Bound)

- **Discord REST / Gateway / YouTube / Gemini HTTP**: Network RTT floor (50–3000 ms); handled via `SpeculativeGovernor` (`docs/speculative-execution.md`), not CPU micro-optimization.
- **`llama-server` token decode**: Already running 100% on Turing T1000 GPU with Flash Attention + Q8_0 KV cache; decode speed is bounded by GDDR6 bandwidth.
- **Software prefetch intrinsics (`_mm_prefetch`) on sequential audio/canvas buffers**: Zen 3's hardware L1/L2 stride prefetcher already saturates sequential streams; manual prefetch instructions add uop pressure without benefit.
- **Multi-threading 20 ms `VoiceMixer` frames**: A 20 ms frame processes in `0.044 ms` on 1 core; thread wakeup/futex latency would exceed compute time and worsen audio jitter.

---

## 3. Build & Portability (`libcapyfast`)

- **Source**: `friendbot/_fast.c` (pure C11, Python-version-independent ABI via `ctypes.CDLL`, releasing the GIL automatically on every call).
- **Nix flake (`flake.nix`)**: Builds `capyfast` declaratively with `-O3 -mavx2 -mfma -mbmi -mbmi2 -mpopcnt` on `x86_64-linux` and exports `CAPY_FAST_LIB` in `devShells.default`.
- **Host-native build (`scripts/build_fast.sh`)**: Builds `friendbot/libcapyfast.so` (`-march=native` / `znver3` on `desktop`) or `friendbot/libcapyfast.dylib` (macOS), picked up automatically by both `nix develop` and the systemd service (`desktop.nix`, which runs Python 3.13 directly).
- **Kill-switch & fallback**: `CAPYSLOP_FAST=0` (or missing shared library) falls back cleanly to the exact pure-Python implementations.

---

## 4. Measured Benchmarks & Oracles

- **Differential oracles (`tests/test_fast_kernels.py`)**:
  - `Canvas.shrunk`, `Wordle` histogram & filter: **bit-for-bit identical**.
  - `Hanabi` exact belief DP & slot match: **exact** (`<= 1e-11` probability delta).
  - `Autotune` YIN + Schroeder reverb & `Parody` synths: **SNR ≥ 80–90 dB** (`<= 0.25 Hz` F0 delta).
  - `VoiceMixer` 4× true-peak limiter: **<= 1 LSB** on PCM16, `p99 < 0.5 ms` per 20 ms frame (`0` underruns).
  - `Kokoro` binary-frame IPC: **bit-exact** WAV round-trip with no `wav_base64`.
- **Reproducible benchmark (`scripts/bench_microarch.py`)** (reference run on Apple Silicon `aarch64:neon`; run with `taskset -c 0` on `desktop` for Zen 3 numbers):
  - `kokoro_ipc_300kb_wav`: **2.413 ms → 0.005 ms (517.0×)**, -25% wire bytes
  - `pure_c_yin_40_frames`: **39.189 ms → 0.365 ms (107.5× kernel speedup)**; full `estimate_f0_track`: **24.1×**
  - `pure_c_wordle_260x800`: **189.359 ms → 3.228 ms (58.7× kernel speedup)**; full `rank_live_guesses`: **25.0×**
  - `canvas_downsample_400x300`: **6.911 ms → 0.279 ms (24.8×)**
  - `parody_epiano_10_notes`: **95.224 ms → 4.384 ms (21.7×)**
  - `voice_mixer_limiter_1s_audio`: **37.865 ms → 2.197 ms (17.2×)**, **`0.0439 ms` per 20 ms frame**
  - `hanabi_exact_belief_50x`: **36.349 ms → 2.338 ms (15.5×)**
  - `autotune_schroeder_reverb`: **10.462 ms → 0.706 ms (14.8×)**
