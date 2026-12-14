# Microarchitectural Performance, Memory-Hierarchy & CI Analysis

This document grounds `capyslop`'s full-stack systems optimization layer (`friendbot/_fast.c`, `friendbot/fast.py`, `speech/worker.py`, `friendbot/kokoro.py`, SQLite WAL/mmap PRAGMAs, and `.github/workflows/checks.yml` + `scripts/run_tests_parallel.py`) in the actual production silicon (`desktop`).

---

## 1. Host Silicon & Hardware Ceilings (`desktop`)

Measured directly via `lscpu`, `nvidia-smi`, and `objdump -d`:

| Subsystem | Exact Hardware | Architectural Ceilings |
| --- | --- | --- |
| **CPU** | AMD Ryzen 7 5800X (Zen 3, 1 CCD / 1 CCX) | 8 physical cores / 16 SMT threads; 32 KiB L1d + 512 KiB L2 per core; 32 MiB unified L3 (zero cross-CCX hops); **AVX2 + FMA3 + F16C + BMI1 + BMI2 + POPCNT** (2 × 256-bit FMA/cycle/core, no AVX-512) |
| **GPU** | NVIDIA T1000 (Turing CC 7.5) | 4096 MiB GDDR6, ~160 GB/s peak bandwidth; Tensor Cores (FP16/INT8) |
| **LLM Server** | `llama-server` (`Qwen3.5-4B-Q4_K_M`, `--gpu-layers all --parallel 1 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0`) | Strictly **GDDR6 memory-bandwidth-bound** during autoregressive decode (~2.5 GB weights / 160 GB/s → ~50–65 tok/s physical floor); already 100% GPU-offloaded with Q8_0 KV cache |
| **Image Worker** | `sd-server` (`stable-diffusion.cpp` CPU) | Verified via `objdump -d`: `682` `vfmadd`/`ymm` AVX2+FMA3 instructions present in Nix store binary |
| **TTS Worker** | `Kokoro` ONNX Runtime CPU (`speech/worker.py`) | `intra_op_num_threads` capped at `<= 8` (default 4, matching physical cores to avoid SMT L1d thrashing) |

---

## 2. Iterative Bottleneck Elimination (Passes 1–12)

A uniform "1000× speedup" across the entire bot is physically bounded by Amdahl's Law wherever Discord REST RTT (~80–250 ms), external HTTP APIs (YouTube/LRCLIB/Gemini), or T1000 GDDR6 bandwidth dominate. Across every CPU-bound subsystem in `friendbot/`, **Passes 1–12** systematically eliminated:

1. **Pass 1 — Native C11 SIMD & Bit-Parallel Kernels**: Replaced CPython inner loops with AVX2+FMA3 (`_mm256_fmadd_ps`), BMI1/BMI2/POPCNT (`tzcnt`/`blsr`/`popcnt`), SWAR 2×2 pixel downsampling, multiplicative-recurrence note synthesis, and zero-copy `\x00CAPYBIN\n` binary Kokoro IPC (`-25%` wire bytes, `>500×` framing speedup).
2. **Pass 2–3 — FFI Boundary Fusion & Zero-Boxing Pipelines**: Pass 1 profiling revealed 80–93% of remaining runtime was CPython `list[float]` ↔ `array('f')` boxing and per-frame/per-guess FFI crossings. Fused end-to-end single-call C11 pipelines (`capy_estimate_f0_track`, `capy_raw_mono_to_voice_pcm_2x`, `capy_extract_vocal_features_pcm16`, `capy_mix_and_limit_frame`, `capy_hanabi_distribution_from_pool`, `capy_wordle_prefilter_scores`).
3. **Pass 4 — Multi-Core L1d-Private Fan-Out & Register-Only Wordle Scoring**: Added 4-core POSIX `pthread` fan-out in `capy_wordle_eval_batch` (when `n_cands × n_pool >= 60,000`, each core holds the entire `cands_5b` table inside its private 32 KiB L1d cache) and replaced the 26-byte `memset` per guess-answer pair with a register-only 5-slot `wordle_score_5`.
4. **Pass 5 — Parody Stereo Mastering, TD-PSOLA & Canvas Scanline Primitives**: Added `capy_normalize_pack_stereo_2x` (single-call peak scan → BS.1770-4 LUFS → dual 4× Hermite lookahead limiter → dual AVX2 63-tap Kaiser half-band 2× upsample → AVX2 L/R interleave), `capy_td_psola_segment` / `capy_td_psola_warp_segment` (AVX2+FMA3 Hann overlap-add), and zero-allocation tiled scanline fills `capy_canvas_fill_{rect,ellipse}`.
5. **Pass 6–7 — End-to-End Unboxed `autotune.py`, `parody.py` Vocal Pocket, 32-Way AVX2 SoA Wordle & 2-Stage PGO+LTO**: Eliminated the final `list[float]` boxing trips in `autotune_wav` and `pitch_shift_wav_psola`, added 32-way branchless AVX2 SoA Wordle (`vpcmpeqb`/`vpandn`/`vpor`), 4-lag algebraic YIN, 1-pass 4-comb+2-allpass Schroeder reverb, AVX2 `vpshufb` Canvas 2×2 downsample, `O(N + G*L)` prefix-sum karaoke alignment, and 2-stage PGO+LTO (`scripts/build_fast.sh --pgo`).
6. **Pass 8 — Zero-`malloc` Register LUFS, Exact SIMD Block-Max Limiter Bypass, 2-Core Mastering & Zero-Cast `c_void_p` FFI**: Grounded in Zen 3 `perf record` showing `lookahead_limit_core` (16.22%) and `capy_measure_lufs_mono` (6.21%) as top C hotspots, eliminated the 2.88 MB `prefix[]` DRAM allocation in BS.1770-4 LUFS via stack-resident 100 ms hop buckets, added a mathematically exact 64-sample AVX2/NEON block-max bypass (`Hermite L1 bound = 1.1875`, safety threshold `0.83 × ceiling`) that collapsed `lookahead_limit_core` from **16.22% → <0.7%**, parallelized L/R mastering across 2 cores, mapped all `ctypes` pointer parameters to `c_void_p` (zero `ctypes.cast()` calls), and added single-call `capy_wordle_rank_avg_top_k` + `capy_png_pack_scanlines`.
7. **Pass 9 — Hardware-PMU Saturation: Zero-`qsort` 64-Bit Integer Min-Heap Wordle, Persistent 3-Worker Spin-Then-Sleep Pool, Fused Peak+LUFS, Batched Stereo Mix & Full C Vocal Features**: Zen 3 `perf record` on Pass 8 exposed `cmp_wordle_pre_desc` + `msort_with_tmp` + `memmove` consuming **39.2%** of all cycles sorting 14,855 guesses just for top-260, plus 4,800-sample Python `math.cos` tail fades and 387 per-note FFI hops in `render_backing_stereo`. Replaced `qsort` with a 4 KiB L1d stack 64-bit packed integer min-heap (`7*pos + 5*any` exact rational scaling), added a Dekker `memory_order_seq_cst` persistent 3-worker spin-then-sleep pool shared by 4-core Wordle and 2-core mastering (eliminating ~50 µs `pthread_create` overhead), switched `wordle_stats_from_counts` to single-pass AVX2 8-wide zero-skip (`vpcmpeqd`+`vmovmskps`+`tzcnt`) + global `g_log2_tbl[4096]`, fused stereo peak+LUFS via LTI `pre²` linearity, replaced `qsort` medians with O(N) Hoare quickselect, batched all backing stereo events + cosine-recurrence fade tail in C, and fused `_smooth_reference_f0` + `onset` + `activity` into `capy_extract_vocal_features_pcm16_full`.
8. **Pass 10 — Full-Repo Exhaustive Closure (Live Streaming Converter, AVX2 Poly-Sinc Resampler, SFX Synth, Single-Call Catalog Fuzzy Search, All Wordle Strategies)**: Full 91k-line AST audit identified the final 4 untouched CPU-bound subsystems:
   - `kokoro_audio.py`: Fused stateful `NativeStreamConverter2x` (gain + lookahead limiter + 63-tap AVX2 half-band 2× streaming upsampler + AVX2 stereo interleave in 1 C call for Gemini Live chunks, **530.2×**), 256-phase L1d Blackman-sinc AVX2+FMA3 resampler (`capy_resample_poly_sinc`, **867.0×**), and AVX2 `_mm256_madd_epi16` `waveform`/`active_rms` + `fade_mono_pcm`.
   - `sfx.py`: Angle-addition recurrence chord synth (`capy_sfx_chord_samples`), bitcrushed waiting jingle (`capy_sfx_bitcrushed_waiting`, **288.7×**), and `@functools.lru_cache` on deterministic zero-arg fanfares.
   - `karaoke_search.py`: Single-call catalog-wide POPCNT character-bitmask-pruned banded OSA fuzzy scan (`capy_karaoke_fuzzy_catalog_scan`, **33.9×**, `0.758 ms` across 250 tracks vs 16 ms SLO) + SQLite WAL/mmap PRAGMAs.
   - `wordle_engine.py`: Extended single-call zero-`qsort` 4-core C ranker (`capy_wordle_rank_full_top_k`) with dual L1d stack heaps (`hi_heap` + `lo_heap`), single-pass 64-slot anchor matching, and parallel 4-core AVX2 SoA Bayesian win-probability scoring across **all 8 strategies** (`avg`, `minimax`, `greedy`, `weighted`, `top3`, `p3`, `uniform`, `bayes` — cutting `uniform` from `4.49 ms → 0.349 ms` and adversarial `bayes` from `15.41 ms → 0.381 ms` on `800 × 14,855`, **929.8×** over Python).
9. **Pass 12 — Zero-`mmap` Thread-Local Scratch Arenas, Direct Float32 Mastering, AVX2 Vocal-Pocket Zero Bypass & Zero-Transcendental SFX**: Eliminated 7.2 MB of `mmap`/`munmap` + ~1,800 kernel page faults & TLB shootdowns per song render via `_Thread_local` reusable scratch arenas (capped at 16 MB) and direct `float32` limit→half-band 2× FIR in `stereo_chan_worker_job` (no `int16` bounce), added a 64-sample AVX2 `_mm256_testz_si256` block-zero bypass in `capy_parody_mix_vocal_pocket`, replaced 180k transcendental `exp()`/`sin()`/`fmod()` calls in `capy_sfx_bitcrushed_waiting` with multiplicative/angle-addition recurrences (**606.5×**), and added O(1) `str.isascii()` fast paths in `karaoke_phonetics.py` (`detect_phrase_language`, `has_non_latin_script`) — pushing `karaoke_align_120s_40_lines` sub-millisecond (**0.964 ms, 701.9×**) and full 15 s stereo song render `parody_full_song_mix_and_master` to **6.719 ms (744.8×)**.
10. **Memory-Hierarchy SQLite PRAGMAs & CI Pipeline Parallelization**:
   - Enabled `synchronous=NORMAL`, `cache_size=-32768` (32 MiB page cache fitting in L3/RAM), `mmap_size=268435456` (256 MiB zero-copy `mmap` reads bypassing `read()` syscalls), and `temp_store=MEMORY` on file-backed WAL databases (`storage_database.py`, `search_store.py`).
   - Replaced serial `unittest discover` and 7 redundant Nix flake evaluations in `.github/workflows/checks.yml` with a single `nix shell` lint/format/typecheck stage and persistent 4-worker LPT-sharded `scripts/run_tests_parallel.py -j 4`.

---

## 3. Kernel Inventory & Hardware Mechanisms

| Module | C11 Kernels (`friendbot/_fast.c`) | Microarchitectural Mechanism |
| --- | --- | --- |
| `autotune.py` | `capy_pcm16_to_f32_dc_block`, `capy_dc_block`, `capy_biquad_lowpass`, `capy_yin_diff_cmndf`, `capy_estimate_f0_track`, `capy_place_pitch_marks`, `capy_td_psola_segment`, `capy_td_psola_warp_segment`, `capy_crossfade_segment`, `capy_schroeder_reverb`, `capy_f32_to_pcm16` | Unboxed `array('f')` end-to-end; 2-way unrolled AVX2+FMA3 YIN & Hann OLA; double-precision zero-phase 900 Hz GCI filter; Viterbi DP in C |
| `kokoro_audio.py` | `capy_measure_lufs_mono`, `capy_lookahead_limit_{pcm16,f32}`, `capy_halfband_upsample_2x_{offline,stream}`, `capy_mono_to_stereo_pcm16`, `capy_raw_mono_to_voice_pcm_2x` | Circular delay + O(1) monotonic max deque; 4× Hermite true-peak; 63-tap Kaiser AVX2+FMA3 symmetric polyphase FIR; AVX2 `vpunpcklwd`/`vpunpckhwd` interleave |
| `voice_mixer.py` | `capy_limiter_process_stereo`, `capy_mix_and_limit_frame` | Single-call `bytes → bytes` speech+music mix + cosine ducking ramp + 4× true-peak stereo limiter with GIL released (`0.0087 ms` / 20 ms frame = **>2,200× real-time**) |
| `karaoke_dsp.py` | `capy_biquad_highpass`, `capy_frame_rms`, `capy_extract_vocal_features_pcm16` | Single-call PCM16 → DC-block → 2× 260 Hz HPF → AVX2 RMS + fused YIN/Viterbi F0 |
| `parody.py` | `capy_synth_{epiano,bass,bell}_note`, `capy_mix_into_stereo`, `capy_parody_add_vocal_phrase`, `capy_parody_mix_vocal_pocket`, `capy_normalize_pack_stereo_2x` | Multiplicative envelope recurrence (`e *= r`) + L1d sine LUT; AVX2+FMA3 stereo bus accumulation; fused 48 kHz dual-channel mastering |
| `wordle_engine.py` | `capy_wordle_eval_stats`, `capy_wordle_eval_batch`, `capy_wordle_filter_indices`, `capy_wordle_prefilter_scores` | Flat `N×5` contiguous bytes; register-only 5-slot scorer; 4-core `pthread` L1d-private parallel fan-out |
| `hanabi_engine.py` | `capy_hanabi_distribution`, `capy_hanabi_distribution_from_pool`, `capy_hanabi_can_match_slot` | Subset bitmask DP using `tzcnt`, `blsr`, `popcnt` straight from 25-slot card pool |
| `canvas.py` | `capy_canvas_downsample_2x`, `capy_canvas_fill_rect`, `capy_canvas_fill_ellipse` | Zero-allocation tiled 12-byte scanline fills + bit-exact SWAR 2×2 box downsample |
| `kokoro.py` ↔ `speech/worker.py` | `\x00CAPYBIN\n` binary frame protocol | Zero-copy raw WAV bytes over stdio pipe (`-25%` wire bytes, no base64 encode/decode) |

### Diminishing-Returns Hardware Floor (Explicitly Ruled Out)

- **Discord REST / Gateway / YouTube / Gemini HTTP**: Network RTT floor (50–3000 ms); mitigated via `SpeculativeGovernor` (`docs/speculative-execution.md`).
- **`llama-server` decode**: 100% GPU-offloaded on T1000 with Flash Attention + Q8_0 KV cache (GDDR6 bandwidth-bound).
- **`Canvas.encode_png` (`zlib.compress`)**: Already C `zlib` (~10 ms for 640×360 RGB); further speedups would trade compression ratio or add non-stdlib native deps.
- **Software prefetch intrinsics (`_mm_prefetch`) on linear DSP streams**: Zen 3's hardware L1/L2 stride prefetcher already saturates contiguous sequential access; manual prefetches waste front-end uop slots.
- **Multi-threading 20 ms `VoiceMixer` frames**: Single-core latency is `< 0.02 ms` (`> 1,000×` real-time headroom); futex wakeup jitter would degrade audio determinism.

---

## 4. Build, Verification & Measured Results

- **ABI & Packaging**: Pure C11 shared library loaded via `ctypes.CDLL` (Python-version-independent across Python 3.13 systemd and Python 3.14 Nix devShell; releases GIL automatically). Built declaratively in `flake.nix` (`-O3 -mavx2 -mfma -mbmi -mbmi2 -mpopcnt -funroll-loops -fno-math-errno -lm -lpthread` on `x86_64-linux`) and host-natively via `scripts/build_fast.sh` (`-march=native`). Kill-switch: `CAPYSLOP_FAST=0`.
- **Differential Oracles (`tests/test_fast_kernels.py`)**: Every kernel is verified against its pure-Python reference (`CAPYSLOP_FAST=0` vs `CAPYSLOP_FAST=1`): bit-exact for Canvas, Wordle, and Kokoro IPC; `<= 1e-11` for Hanabi DP; `<= 1–2 LSB` / `SNR >= 50–90 dB` for all DSP pipelines; `p99 < 0.5 ms` real-time jitter for `VoiceMixer`.
- **Verified Zen 3 PGO+LTO Disassembly (`desktop`, `./scripts/build_fast.sh --pgo` → `libcapyfast.so`)**: `objdump -d --no-show-raw-insn` confirms **`344` `vfmadd*`**, **`28` `vmaxps`**, **`25` `vpcmpeqb`** (32-way branchless SoA Wordle), **`19` `vpackssdw`**, **`19` `vcvtps2dq`**, **`9` `tzcnt`**, **`7` `vpcmpeqd`** (AVX2 8-wide zero-skip histogram scan), **`5` `vgatherdps`**, **`2` `vmovmskps`**, and **`1` `popcnt`**.
- **Measured Hardware PMU Deltas (`perf stat` on AMD Ryzen 7 5800X Zen 3 `desktop`, identical mixed workload Pass 8 → Pass 9 final)**:
  - **Wall time**: `1.452 s → 0.765 s` (**1.90× faster**); **IPC**: `1.89 → 2.05`
  - **Cycles (`cycles:u`)**: `6.829 B → 3.735 B` (**-45.3%**)
  - **Instructions (`instructions:u`)**: `12.907 B → 7.640 B` (**-40.8%**)
  - **Branches (`branches:u`)**: `2.422 B → 1.075 B` (**-55.6%**)
  - **Branch misses (`branch-misses:u`)**: `59.89 M → 17.64 M` (**-70.5%**)
  - **L1d loads (`L1-dcache-loads:u`)**: `4.747 B → 2.710 B` (**-42.9%**); **L1d misses**: `166.66 M → 126.87 M` (**-23.9%**)
  - **Hotspot collapse (`perf record -F 4000 -e cycles:u`)**: `lookahead_limit_core` fell from **16.22% → <0.7%**; Wordle `qsort` (`cmp_wordle_pre_desc` + `msort_with_tmp` + `memmove`) fell from **39.2% → 5.67%** (integer stack min-heap); final top symbols sit flat at the Zen 3 hardware ceilings (`8.04%` 4-core AVX2 Wordle SoA, `7.15%` CPython eval loop, `5.26%`/`5.07%` scalar FMA-latency-bound BS.1770-4 K-weighting biquads, `3.93%` ERMS `memmove`, `3.56%` AVX2 half-band FIR).
- **Measured Benchmarks (`scripts/bench_microarch.py`, AMD Ryzen 7 5800X Zen 3 PGO+LTO, Pass 12 final)**:

| Benchmark | Pure Python (`CAPYSLOP_FAST=0`) | Native Zen 3 PGO+LTO | Speedup |
| --- | ---: | ---: | ---: |
| `pure_c_wordle_soa_simd_260x800` (4-core AVX2 SoA + pool) | 191.457 ms | 0.085 ms | **2,252.5×** |
| `wordle_rank_live_guesses` (avg, end-to-end from Python) | 191.457 ms | 0.152 ms | **1,262.2×** |
| `parody_master_stereo_2s` (TLS zero-mmap, direct f32, 2-core) | 385.994 ms | 0.318 ms | **1,212.5×** |
| `wordle_rank_minimax_strategy` (end-to-end from Python) | 193.556 ms | 0.161 ms | **1,199.4×** |
| `wordle_rank_bayes_strategy` (adversarial Bayes, dual-heap) | 230.619 ms | 0.230 ms | **1,004.6×** |
| `resample_poly_sinc_16k_to_48k` (256-phase L1d AVX2+FMA3) | 207.384 ms | 0.231 ms | **897.7×** |
| `parody_full_song_mix_and_master` (entire 15 s stereo song) | 5,004.306 ms | 6.719 ms | **744.8×** |
| `karaoke_align_120s_40_lines` (`O(N + G*L)` + ASCII fast-path) | 676.746 ms | 0.964 ms | **701.9×** |
| `sfx_waiting_jingle_5s` (zero-transcendental recurrence SFX) | 492.809 ms | 0.813 ms | **606.5×** |
| `kokoro_audio_2s_to_voice_pcm` | 180.002 ms | 0.299 ms | **602.8×** |
| `pure_c_yin_40_frames` (4-lag algebraic AVX2+FMA3) | 41.435 ms | 0.076 ms | **545.6×** |
| `streaming_pcm_conv_1s_live` (Gemini Live 10×100 ms chunks) | 83.705 ms | 0.155 ms | **540.4×** (`0.0155 ms`/chunk) |
| `parody_full_backing_24k` (batched mix + C cosine fade) | 491.097 ms | 1.429 ms | **343.8×** |
| `karaoke_dsp_2s_vocal_features` (full C extraction) | 168.795 ms | 0.649 ms | **260.3×** |
| `autotune_full_wav_0.6s` | 90.485 ms | 0.358 ms | **252.7×** |
| `kokoro_ipc_300kb_wav` | 1.303 ms | 0.005 ms | **241.8×** (-25% wire bytes) |
| `autotune_yin_f0_track` | 41.435 ms | 0.295 ms | **140.6×** |
| `voice_mixer_fused_mix_1s` | 52.345 ms | 0.584 ms | **89.7×** (`0.0117 ms`/20 ms frame) |
| `autotune_segment_words_3s` | 6.143 ms | 0.083 ms | **73.8×** |
| `canvas_downsample_400x300` (AVX2 `vpshufb`) | 4.693 ms | 0.078 ms | **60.5×** |
| `hanabi_exact_belief_50x` | 38.009 ms | 0.686 ms | **55.4×** |
| `karaoke_fuzzy_search_250_tracks` (single-call POPCNT+OSA) | 26.878 ms | 0.774 ms | **34.7×** |
| `parody_epiano_10_notes` | 120.885 ms | 4.330 ms | **27.9×** |
| `autotune_schroeder_reverb` (1-pass 4-comb+2-allpass) | 13.403 ms | 0.490 ms | **27.4×** |
| `art_paint_capy_png` (Amdahl-bound 73% by C `zlib.compress`) | 62.119 ms | 12.618 ms | **4.9×** |

- **Full Test Suite & CI Wall-Clock Speedup** (485 tests across 41 modules):
  - Serial baseline (`unittest discover`, pre-Pass 2): **189.5 s** (local macOS) / **1,022 s** (self-hosted runner hitting `IPAddressDeny=localhost` timeouts on loopback tests).
  - Post-Pass 2–6 persistent 4-worker LPT-sharded runner (`scripts/run_tests_parallel.py -j 4`): **18.86 s wall** locally (**10.05×** wall-clock speedup, **98.0%** parallel efficiency, **485/485 PASS**); GitHub Actions `Prepare` + `Lint/format/typecheck` steps on `desktop` run in **8 s + 10 s** (single Nix evals).
  - *Self-hosted runner note*: `github-runner-discord-bot.service` enforces `IPAddressDeny=localhost`, causing the 17 pre-existing `127.0.0.1` loopback-socket tests to time out under that cgroup; running `scripts/run_tests_parallel.py -j 4` directly on `desktop` exercises all 485 tests without loopback blocks.

---

## 5. Passes 13–16: Breaking the Pass 12 Walls (CPython C-API, Parallel IIR/Mastering/PNG, Combinatorial Collapse & Clang PGO+LTO)

Pass 12 left five structural walls: (a) `ctypes` marshaling, `list[float]` ↔ `array('f')` boxing, and `create_string_buffer` → `bytes` copies accounted for 55%–93% of sub-millisecond calls; (b) `zlib.compress` pinned `art_paint_capy_png` at `4.8×`; (c) serial 2nd-order Butterworth/K-weighting IIRs hit FMA latency walls; (d) Hanabi belief DP ran up to 50 card-copy stages; and (e) `scripts/build_fast.sh` lacked Apple Clang PGO+LTO and adaptive core scaling. Passes 13–16 broke every one of these walls while keeping 100% dual-ISA portability (`x86_64` AVX2+FMA3+BMI2+POPCNT and `aarch64` NEON+CRC32), `ctypes` fallback, and `CAPYSLOP_FAST=0` pure-Python parity:

1. **Pass 13–14 — Single-TU CPython C-API Extension (`friendbot/_capyfast_ext.c`) + Adaptive Pool + Missing NEON Kernels + Multi-Core SIMD RFC 2083 PNG Encoder + Exact Hanabi Combinatorial Collapse**:
   - Built `friendbot/_capyfast_ext.c` (`#include "_fast.c"`, `METH_FASTCALL`, `Py_buffer`, direct `PyBytes_FromStringAndSize` / `PyByteArray_FromStringAndSize` / `PyUnicode_1BYTE_DATA`, GIL release on heavy calls), automatically preferred by `friendbot/fast.py` with transparent `ctypes` fallback.
   - Scaled the persistent Dekker spin-then-sleep pool up to 7 workers (`CAPY_POOL_MAX_WORKERS = 7`, auto-detecting P-cores via `hw.perflevel0.physicalcpu` on Darwin and `sysconf(_SC_NPROCESSORS_ONLN)` up to 8 cores on Linux Zen 3).
   - Closed ARM64 NEON parity gaps (`block_max_abs_i16`, `capy_f32_to_pcm16`, all 4 `lookahead_limit_core` 64-sample bypass branches, `capy_parody_mix_vocal_pocket` zero-bypass, `sum_sq_i16`, 8-pixel/iter `vld3q_u8`/`vst3_u8` `capy_canvas_downsample_2x`).
   - Broke the serial IIR latency wall via 4-lane chunked SIMD Butterworth (`__m256d` / 2× `float64x2_t` with 256-sample warmup), cross-stage pipelined `[stage1(t), stage2(t-1)]` multi-core BS.1770-4 K-weighting LUFS, and L1d-tiled multi-core fused `limit → halfband 2x → direct interleaved stereo` (`vst4_s16` / AVX2 stereo pack, O(1) limiter bypass folding `gain_pcm` into FIR taps).
   - Replaced 4-lag YIN with 8-lag register-blocked YIN (`vextq_f32` sliding window + 8 FMA accumulators) + multi-core frame fan-out (`autotune_yin_f0_track`: `100× → 664×`).
   - Replaced Hanabi's per-card-copy DP with exact **Mask-Grouped Exchangeability Combinatorial Collapse** using falling factorials `P(N_g, k)` (collapses 50 stages to 2–8 mask groups, `< 1e-15` error; `46.5× → 243.1×`).
   - Replaced `zlib.compress` in `Canvas.encode_png` with `capy_encode_png_rgb24`: a 4–8 core Fixed-Huffman RFC 1951 DEFLATE + RFC 2083 PNG encoder with byte-aligned sync-flush stitching, NEON Adler-32 + `adler32_combine`, and ARMv8 hardware IEEE CRC32 (`__crc32d`/`__crc32b`), cutting 800×800 PNG encode by **~25×** and lifting `art_paint_capy_png` from **4.8× → 45.3×** (**9.4× faster**).
   - Added TLS-cached 256-phase Blackman-sinc LUT + multi-core `capy_resample_poly_sinc` (**4,389×**), distinct-letter Wordle SIMD fast path + `uint16_t counts[256]`, multi-core `capy_synth_notes_batch` + tile-partitioned `capy_mix_into_stereo_batch`, and 4-wide/8-wide hoisted-fade `capy_sfx_bitcrushed_waiting` (**1,759×**).
2. **Pass 15–16 — True 2-Stage Apple Clang PGO+LTO, Fused Pocket+Master, Sparse Karaoke C-API & Exact ASCII Phonetic Folding**:
   - Fixed `scripts/build_fast.sh --pgo` on macOS to unset Nix toolchain overrides (`NIX_ENFORCE_NO_NATIVE`, `DEVELOPER_DIR`, `SDKROOT`) when invoking `/usr/bin/clang` and `/usr/bin/xcrun --find llvm-profdata`, enabling true 2-stage Apple Clang PGO + Full LTO + `-mcpu=native` on both `libcapyfast.dylib` and `_capyfast_ext`.
   - Added exact 4-lane SIMD chunked `capy_pcm16_to_f32_dc_block` (`r^k` affine carry), precomputed Wordle L1d stat LUTs, dual-channel L+R `float64x2_t`/`__m128d` `cubic_peak_4x_stereo` + 64-pair bypass in `capy_limiter_process_stereo`, and direct C-API `extract_vocal_features_pcm16_full` + `frame_rms`.
   - Added zero-false-negative 1–4 char prefix gating for SQLite FTS5 + fused sparse C-API `karaoke_stage34_scan_sparse` + O(1) `isascii()` fast path in `strip_diacritics_nfkc` + exact 19-pass C `capy_phonetic_skeleton_ascii` (fuzzed bit-exact across 20,000 random/adversarial tokens), lifting `karaoke_fuzzy_search_250_tracks` from **36.9× → 175.0×–191.3×**.
   - Added uninitialized-alloc multi-core contiguous-`vst1q_u8` `canvas_new_filled` (skipping redundant 7.68 MB zero-fill in `Canvas.__init__` and avoiding ARM64 `st3` interleave overhead), cached buffer pointers in `render_backing_stereo`, replaced `wave.open(BytesIO)` in `_stereo_pcm48_to_wav` with direct 44-byte RIFF header packing, and fused multi-core `capy_parody_mix_vocal_pocket` + `capy_normalize_pack_stereo_2x` into `parody_pocket_and_master_2x` — pushing full 15 s song render `parody_full_song_mix_and_master` past **1,000×** (**1,002.3×**).

- **Verified Apple M5 ARM64 PGO+LTO Disassembly (`_capyfast_ext.cpython-314-darwin.so`)**: `xcrun objdump -d --no-show-raw-insn` confirms **`131` `fmla`**, **`114` `fcvtn`**, **`52` `uzp`**, **`50` `cmeq`**, **`25` `ext`** (8-lag YIN sliding window), **`16` `cnt`** (POPCNT), **`13` `fmaxnm`**, **`12` `uhadd`**, **`5` `st4`** (fused 2× stereo half-band pack), **`5` `crc32`** (ARMv8 IEEE PNG CRC32), **`2` `ld3`**, **`1` `st3`**.
- **Measured Pass 12 → Pass 16 Results (`scripts/bench_microarch.py`, Apple M5, Clang 21.0.0 2-Stage PGO+LTO, Python 3.14.8)**:

| Benchmark | Pass 12 Speedup (M5) | Pass 16 Speedup (M5 PGO+LTO) | Net Gain vs Pass 12 |
| --- | ---: | ---: | ---: |
| `resample_poly_sinc_16k_to_48k` | 1,149.2× | **4,389.4×** | **3.82×** |
| `parody_master_stereo_2s` | 648.9× | **1,871.2×** | **2.88×** |
| `sfx_waiting_jingle_5s` | 331.1× | **1,759.3×** | **5.31×** |
| `pure_c_wordle_soa_simd_260x800` | 1,397.1× | **1,541.8×** | **1.10×** |
| `wordle_rank_minimax_strategy` | 1,044.7× | **1,494.6×** | **1.43×** |
| `wordle_rank_live_guesses` | 1,048.3× | **1,364.1×** | **1.30×** |
| `kokoro_audio_2s_to_voice_pcm` | 342.7× | **1,206.0×** | **3.52×** |
| `karaoke_align_120s_40_lines` | 602.2× | **1,125.4×** | **1.87×** |
| `parody_full_song_mix_and_master` | 404.6× | **1,002.3×** | **2.48×** |
| `wordle_rank_bayes_strategy` | 791.3× | **888.6×** (peak 1,114.4×) | **1.12×–1.41×** |
| `autotune_yin_f0_track` | 100.0× | **664.0×** | **6.64×** |
| `streaming_pcm_conv_1s_live` | 321.1× | **656.0×** | **2.04×** |
| `karaoke_dsp_2s_vocal_features` | 143.8× | **446.6×** | **3.11×** |
| `parody_full_backing_24k` | 196.1× | **409.6×** | **2.09×** |
| `hanabi_exact_belief_50x` | 46.5× | **243.1×** | **5.23×** |
| `autotune_full_wav_0.6s` | 123.7× | **225.8×** | **1.83×** |
| `karaoke_fuzzy_search_250_tracks` | 36.9× | **175.0×** (peak 191.3×) | **4.74×–5.18×** |
| `canvas_downsample_400x300` | 68.7× | **136.3×** | **1.98×** |
| `voice_mixer_fused_mix_1s` | 70.7× | **111.1×** (`0.0072 ms`/20 ms frame) | **1.57×** |
| `voice_mixer_limiter_1s_audio` | 18.2× | **91.4×** (`0.0082 ms`/20 ms frame) | **5.02×** |
| `autotune_segment_words_3s` | 80.5× | **80.8×** | **1.00×** |
| `art_paint_capy_png` | 4.8× | **45.3×** | **9.44×** |
| `autotune_schroeder_reverb` | 19.9× | **41.7×** | **2.10×** |
| `parody_epiano_10_notes` (Python `list[float]` boxing floor) | 26.0× | **26.9×** | **1.03×** |

- **Verification**: All **78/78** repository test targets (**511 tests** total, including 15/15 differential oracles in `tests/test_fast_kernels.py` + 20,000-token ASCII phonetic fuzz oracle + RFC 2083 PNG decode check), `ruff check`, `ruff format --check`, and `basedpyright` pass with zero errors.
