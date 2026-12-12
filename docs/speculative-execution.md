# Speculative Execution & Prefetching Architecture

`capyslop` runs on a single constrained host (`desktop.nix`):

- **1-slot local GPU LLM**: `llama-cpp` (`Qwen3.5-4B-Q4_K_M`, 1 slot) on a 4 GiB T1000 GPU shared with Hyprland.
- **Single-pipe CPU TTS**: `Kokoro` worker over one stdin/stdout pipe (`docs/kokoro-worker.md`).
- **CPU image worker**: `sd-server` (SD-Turbo, ~4 GiB RAM, ~11 s/image, `docs/image-worker.md`).
- **Sandboxed math compilers**: XeLaTeX / Typst / `pdftoppm` with OS `RLIMIT_CPU`, `RLIMIT_AS`, and `RAYON_NUM_THREADS` caps (`friendbot/math_engine.py`, `friendbot/search_math.py`).
- **Single-writer SQLite**: `bot.db` and `search.db`.
- **Rate-limited / expiring / billed externals**: Discord API (3 s interaction ACK + route buckets), YouTube/`yt-dlp` signed stream URLs (TTL + IP 429s), Gemini Live/TTS quota, LRCLIB, and Tier-B search APIs.

Because of these hard serialization bottlenecks, speculative execution is treated as an **admission-controlled, priority-scheduled economic decision** governed by a single runtime (`friendbot/speculate.py`), never as ad-hoc per-cog `asyncio.create_task` prefetchers.

---

## Core Invariants (`friendbot/speculate.py`)

1. **Strict `FOREGROUND > SPECULATIVE` Priority (`PriorityResourceGate`):**
   - Speculative work is **idle-gated**: if any foreground request is active or waiting on a resource gate (`llama_cpp`, `kokoro`, `sd_server`, `math_compiler`, `yt_dlp`, `adventure_art`, `gemini`, `search_http`), speculative admission is immediately shed (`SpeculationShed`).
   - On preemptible slots (`llama_cpp`, `kokoro`, `sd_server`, `math_compiler`), arriving foreground requests immediately cancel an active speculative holder so foreground tail latency does not suffer head-of-line blocking.
   - Re-entrancy is tracked per task via `ContextVar` (`_CURRENT_PRIORITY`, `_HELD_GATES`).
2. **No Side Effects Before Commit:**
   - Speculative tasks must be pure / read-only: no SQLite writes, no Discord message posts/edits, no state-machine mutations, and no consumption of durable leases or cooldowns.
3. **Monotonic Epoch Fencing & Scope Isolation:**
   - Every speculative job is tagged with `(scope, key, epoch)`. Mutations bump/cancel only their own scope (`cancel_scope(scope)`), eliminating cross-guild cancellation hazards (e.g., Guild A cancelling Guild B's karaoke picker) and squashing stale completions before cache insertion or consumption.
4. **End-to-End Cancellation Propagation:**
   - Child subprocesses (`math_engine.py`, `search_math.py`, `music.py`, `karaoke.py`, `karaoke_worker.py`, `kokoro.py`) run in dedicated process groups (`start_new_session=True` or `os.setsid()`) and are terminated via `kill_process_group()` on `asyncio.CancelledError` or `TimeoutError`, leaving zero orphan workers.
5. **Bounded Memory, TTL & Adaptive Circuit Breaker:**
   - Cache is strictly bounded (`max_entries=256`, `max_bytes=48 MiB`) with per-entry TTL eviction.
   - Each trigger tracks EWMA hit rate, saved latency, wasted compute, and consecutive errors. Triggers whose EWMA hit rate drops below `0.25` (after 8 resolved outcomes) or hit 5 consecutive errors enter exponential cooldown (`30 s → 300 s`) with single-request half-open probes.
   - Global kill-switch: `CAPYSLOP_SPECULATE=0` disables speculation cleanly for A/B benchmarking and equivalence verification.
6. **Stage-Level Telemetry (`SpanRecorder`):**
   - Records monotonic `perf_counter_ns()` stage spans (`dispatch`, `queue_wait`, `backend_io`, `compute`) in a bounded ring buffer and optional JSONL file (`CAPYSLOP_SPAN_LOG`).

---

## Feature-by-Feature Decision Matrix

Expected net gain model:
$$\mathbb{E}[\Delta L] = p_{\text{hit}} \cdot L_{\text{saved}} - (1 - p_{\text{hit}}) \cdot C_{\text{miss}}$$
where $C_{\text{miss}}$ includes CPU/GPU/API waste and any foreground queueing delay.

### Enabled Positive-EV Speculative Triggers

| Trigger | Feature & File | Critical-Path Wait | Think-Time Window | Resource Gate | Predictability & Cost | Epoch Fence & Safety |
| --- | --- | --- | --- | --- | --- | --- |
| `music.next_track` | Music queue stream URL refresh (`friendbot/music.py`) | 1.5–4 s (`yt-dlp` refresh) | Last `PREFETCH_LEAD_SECONDS` of current song | `yt_dlp` (idle-gated) | Very high ($p_{\text{hit}} \ge 0.85$ when queue steady); TTL = `STREAM_URL_TTL * 0.5` | `scope=music:{guild_id}`, monotonic `state.prefetch_epoch` bumped on skip/shuffle/loop/remove/clear/stop |
| `karaoke.version_top1` | Karaoke version-picker top-1 YouTube resolve (`friendbot/karaoke.py`, `karaoke_search.py`) | 2–5 s (`yt-dlp` match) | 3–15 s while user picks version | `yt_dlp` (idle-gated) | High ($p_{\text{hit}} \approx 0.65\text{–}0.80$); cancelled per-session on alternate pick/cancel | `scope=karaoke:picker:{session_key}` (isolated per guild/channel — never cancels other guilds) |
| `karaoke.next_queue` | Karaoke queued next-track stream refresh (`friendbot/karaoke.py`) | 1.5–4 s (`yt-dlp` refresh) | Duration of currently singing track | `yt_dlp` (idle-gated) | High ($p_{\text{hit}} \ge 0.80$); avoids stale signed URLs after long songs; **no** CPU stem separation while VC audio plays | `scope=karaoke:queue:{guild_id}`, fenced by `_queue_gen[guild_id]`, cancelled on remove/clear/stop |
| `gameshow.host_tts` | Live GameShow host banter/reveal/question TTS (`friendbot/gameshow.py`) | 0.8–3 s (Kokoro/Gemini TTS) | 15–45 s human answer/vote window | `kokoro` (preemptible) / `gemini` | Very high ($p_{\text{hit}} \ge 0.90$); foreground `?tts`/`?say` preempts local Kokoro immediately | `scope=gameshow:tts:{guild_id}`, cancelled when round stops |
| `gameshow.bot_quips` | Quiplash AI contestant answers (`friendbot/gameshow.py`) | 2–8 s (1-slot `llama-cpp` / Gemini) | 45 s human typing window | `llama_cpp` (preemptible) / `gemini` | High; foreground `?ask` preempts/sheds local GPU bot quips, falling back seamlessly to `bot.fallback_quips` with 0 ms human wait | `scope=gameshow:quip:{guild_id}:{round}`, pure text generation |
| `adventure.next_frame` | Visual CYOA next choice/combat PNG frame (`friendbot/adventure.py`) | 40–180 ms (PIL render) | 5–30 s human reading window | `adventure_art` (bounded CPU thread pool) | Deterministic seeded state (`adventure_engine.py`); 100% hit on any valid choice/move | `scope=adventure:{slot_id}`, epoch `(lease_gen << 20) \| turn`; **zero SQLite writes before commit** |
| `search.page_math` | `SearchCard` next/current page Typst PNG (`friendbot/search.py`, `search_math.py`) | 0.5–3 s (Typst compile) | 5–60 s while user reads search hit | `math_compiler` (`cap=2, max_spec=1`, preemptible) | At most 1 upcoming page pre-rendered; disk-cached; foreground `?tex`/`?typst` preempts immediately; UI state unchanged until user clicks **Render Math** | `scope=search_card:{id}`, cancelled on card timeout |
| `math.toolchain_prewarm` | Cold-start `resolve_render_toolchain()` (`friendbot/search.py`, `app.py`) | 2–10 s (first `nix develop` probe) | Startup idle window | None (one-shot cached) | Near-certain hit on first math command; runs once per process | `scope=math:toolchain`, cancelled on shutdown |

---

### Explicitly Excluded Features (Negative-EV, Unpreemptible, or Stateful)

| Feature / Cog | Why Excluded |
| --- | --- |
| `?ask` / `?review` / `?court` / `?fortune` / `?aura` (`ask.py`, `review.py`, `court.py`, `fortune.py`, `aura.py`) | Free-form user prompts have near-zero predictability ($p_{\text{hit}} \approx 0$); local `llama-cpp` has **1 GPU slot** so any speculative prompt generation wastes GPU and risks head-of-line blocking. |
| `?draw` (`imagegen.py`, `image_worker.py`) | CPU SD-Turbo takes ~11 s and ~4 GiB RAM per prompt with unpredictable user prompts ($p_{\text{hit}} \approx 0$). Gated via `sd_server` foreground gate instead. |
| Karaoke ML stem separation (`karaoke_worker.py`, `karaoke_dsp.py`) for queued tracks | Heavy CPU/DSP burn during an active VC song risks starving `VoiceMixer`'s 20 ms real-time Opus frame clock; only lightweight `yt-dlp` URL refresh is speculated. |
| Search slash autocomplete → Tier-B remote HTTP (`search.py`, `search_sources.py`) | Local SQLite FTS5 autocomplete already completes in `< 5 ms`. Firing external HTTP requests (Wikipedia, arXiv, zbMATH, DLMF, Loogle) on half-typed keystrokes burns external rate limits with low $p_{\text{hit}}$. |
| `MathDebugView` Visual Overlay (`math_debug_ui.py`) | Visual overlay forces `bypass_cache=True` and full XeLaTeX/Typst re-compilation (~0.5–3 s CPU), while most debug sessions inspect diagnostics/logs without clicking Visual Overlay ($p_{\text{hit}} \approx 0.2$, negative EV). |
| `MathRenderCard` all-18-theme pre-render (`search.py`) | 18 themes × multi-page XeLaTeX/Typst compiles would thrash `math_compiler` CPU/RAM for a low per-theme click probability ($\approx 1/18$). |
| Local deterministic games & commands (`wordle.py`, `hanabi.py`, `tabletop.py`, `arcade.py`, `party.py`, `art.py`, `capy.py`, `clips.py`, `profiles.py`, `awards.py`, `purge.py`, `about.py`) | Pure in-memory/SQLite operations already complete in `< 10 ms` (well below Discord's network RTT), or directly mutate durable SQLite state (`capy_state`, `awards`, `clips`) where pre-commit execution violates side-effect isolation. |

---

## Verification & Benchmarks

- **Equivalence, race-oracle, preemption & zero-leak tests**: `tests/test_speculate.py`
  - Verifies identical user-visible output and SQLite state with speculation ON vs. OFF across forced hits, misses, mid-flight cancellations, stale-epoch arrivals, and concurrent foreground collisions.
  - Verifies `0` leaked asyncio tasks, `0` orphan OS subprocesses, bounded cache bytes, and `< 50 ms` foreground preemption latency on single-slot gates (`llama_cpp`, `kokoro`, `sd_server`).
- **Reproducible before/after benchmark harness**: `scripts/bench_speculate.py`
  - Runs identical workloads with `enabled=False` vs. `enabled=True` (including foreground collision bursts) and reports hit-path p50/p95 speedup, foreground p99 non-regression, wasted-work ratio, and preemption stats.
