# SoulX-Singer Exact-MIDI Singing Backend (`?sing` & `?karaoke`)

Capyslop uses [`Soul-AILab/SoulX-Singer`](https://github.com/Soul-AILab/SoulX-Singer)
(`control="score"`) for exact symbolic MIDI singing synthesis across both `?sing`
and `?karaoke`, running inside an isolated subprocess worker (`singer/run.sh` →
`singer/worker.py`) over stdin/stdout JSON-lines pipes (requiring zero extra
loopback TCP ports inside `discord-bot.service`).

## Pipeline Architecture

1. **Canonical MIDI-score IR (`friendbot/midi_score.py`):**
   - Matches SoulX-Singer's native metadata schema (`note_text`, `note_pitch`,
     `note_dur`, `note_type`: `1=<SP>` rest, `2=attack`, `3=slur`, plus
     language-aware G2P for English, Mandarin, and Cantonese).
   - Accepts attached Standard MIDI Files (`.mid` / `.midi`) and inline `?sing`
     score syntax:
     - Tempo: `bpm=120` or `@120` or `--bpm 120`
     - Notes & durations (in beats): `C4/0.5:hap`, `E4/1:day`
     - Melismatic slurs: `E4-D4-C4/1.5:love`
     - Rests: `R/0.5` or `<SP>/0.5`
2. **Audio-to-MIDI Karaoke Preprocessing (`?karaoke`):**
   - Runs **Mel-Band RoFormer** vocal separation (plus optional dereverberation
     when VRAM permits) on the raw track to produce a studio-clean `-16.5 LUFS`
     instrumental backing and a dry 24 kHz vocal stem.
   - Extracts frame-level F0 via **RMVPE** and transcribes note boundaries via
     **ROSVOT** (falling back to median-smoothed RMVPE quantization if ROSVOT
     is unavailable).
   - Attaches canonical lyrics onto the transcribed MIDI notes and computes a
     single song-wide **integer-octave shift** (`-12, 0, +12` semitones) so
     Capyslop stays harmonically key-locked to the backing track (`auto_shift=False`).
3. **Sequential Memory Management & Zero-Warp Playback:**
   - `singer/worker.py` unloads each heavy stage before loading the next
     (RoFormer → unload → RMVPE → unload → ROSVOT → unload → SoulX-Singer) and
     auto-selects CPU whenever free CUDA VRAM is `< 2.6 GiB` (protecting
     co-located `llama-server` on 4 GB GPUs).
   - Rendered exact-duration phrase WAVs are resampled cleanly to 48 kHz stereo
     and scheduled directly onto `VoiceMixer` frames without `atempo` warping,
     driving inline ASS `\kf` `.mp4` videos in text channels and the
     event-driven in-Discord teleprompter in VC.

## Assets & Environment Variables

Default assets directory (mounted inside `BindPaths=/home/yj/.local/share/discord-bot`):

- `SOULX_HOME` (default `~/.local/share/discord-bot/soulx-singer`)
  - `.venv/bin/python` — Python 3.10 virtualenv with SoulX-Singer dependencies
  - `repo/` — `Soul-AILab/SoulX-Singer` clone + `pretrained_models/`
  - `nltk_data/` — offline `cmudict` & `averaged_perceptron_tagger_eng`
- `SOULX_ENABLED` (`1` default; set `0` to disable and fall back to Gemini/Kokoro)
- `SOULX_DEVICE` (`auto` default; `cpu` or `cuda:0`)
- `SOULX_N_STEPS` (default `16` on CPU, `32` on CUDA)
- `SOULX_PROMPTS_DIR` (optional directory of `<voice>.wav` + `<voice>.json` prompts)
- `SOULX_WORKER_URL` / `SOULX_WORKER_TOKEN` (optional remote HTTP worker mode)
