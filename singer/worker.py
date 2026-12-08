#!/usr/bin/env python3
"""Memory-managed SoulX-Singer worker for Capyslop (?sing and ?karaoke).

Speaks JSON-lines over stdin/stdout (zero loopback TCP ports needed inside
systemd sandboxes) and sequentially loads/unloads heavy models so hosts with
tight VRAM (e.g., 4 GB GPU shared with llama-cpp) never OOM.
"""

from __future__ import annotations

import argparse
import base64
import gc
import io
import json
import logging
import os
import resource
import sys
import time
import wave
from pathlib import Path
from typing import Any

log = logging.getLogger("soulx-worker")

DEFAULT_ASSETS_DIR = Path.home() / ".local/share/discord-bot/soulx-singer"


def _peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def _select_device(requested: str = "auto") -> str:
    import torch  # type: ignore[import-not-found]

    req = requested.strip().lower()
    if req == "cpu":
        return "cpu"
    if req.startswith("cuda") and torch.cuda.is_available():
        return req
    if req == "auto" and torch.cuda.is_available():
        try:
            free_bytes, _total = torch.cuda.mem_get_info()
            if free_bytes >= int(2.6 * 1024**3):
                return "cuda:0"
        except Exception:
            pass
    return "cpu"


def _release_memory() -> None:
    gc.collect()
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _parse_float_seq(val: Any) -> list[float]:
    if isinstance(val, (list, tuple)):
        return [float(x) for x in val]
    return [float(x) for x in str(val or "").split()]


def _parse_int_seq(val: Any) -> list[int]:
    if isinstance(val, (list, tuple)):
        return [int(x) for x in val]
    return [int(x) for x in str(val or "").split()]


def _float32_to_wav_bytes(audio: Any, sample_rate: int) -> bytes:
    import numpy as np  # type: ignore[import-not-found]

    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    arr = np.clip(arr, -1.0, 1.0)
    pcm16 = (arr * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


class SoulXSingerWorker:
    """Sequential stage-unloading wrapper around Soul-AILab/SoulX-Singer."""

    def __init__(
        self,
        repo_dir: Path,
        *,
        device: str = "auto",
        n_steps: int | None = None,
        cpu_threads: int = 8,
    ) -> None:
        self.repo_dir = repo_dir.resolve()
        if str(self.repo_dir) not in sys.path:
            sys.path.insert(0, str(self.repo_dir))

        import torch  # type: ignore[import-not-found]

        self.device = _select_device(device)
        if self.device == "cpu":
            torch.set_num_threads(max(1, min(cpu_threads, os.cpu_count() or 4)))
        self.use_fp16 = self.device.startswith("cuda")
        self.default_n_steps = (
            n_steps if n_steps is not None else (32 if self.use_fp16 else 8)
        )

        self.models_dir = self.repo_dir / "pretrained_models"
        self.svs_model_path = self.models_dir / "SoulX-Singer" / "model.pt"
        self.config_path = self.repo_dir / "soulxsinger/config/soulxsinger.yaml"
        self.phoneset_path = self.repo_dir / "soulxsinger/utils/phoneme/phone_set.json"

        self._svs_model: Any = None
        self._svs_config: Any = None
        self._data_processor: Any = None
        self._prompt_cache: dict[str, tuple[Any, float]] = {}

    def _unload_svs(self) -> None:
        if self._svs_model is not None:
            self._svs_model = None
            self._data_processor = None
            self._prompt_cache.clear()
            _release_memory()

    def _ensure_svs(self) -> tuple[Any, Any, Any]:
        if self._svs_model is not None:
            return self._svs_model, self._svs_config, self._data_processor

        from cli.inference import build_model  # type: ignore[import-not-found]
        from soulxsinger.utils.data_processor import (  # type: ignore[import-not-found]
            DataProcessor,
        )
        from soulxsinger.utils.file_utils import (  # type: ignore[import-not-found]
            load_config,
        )

        cfg = load_config(str(self.config_path))
        model = build_model(
            model_path=str(self.svs_model_path),
            config=cfg,
            device=self.device,
            use_fp16=self.use_fp16,
        )
        processor = DataProcessor(
            hop_size=cfg.audio.hop_size,
            sample_rate=cfg.audio.sample_rate,
            phoneset_path=str(self.phoneset_path),
            device=self.device,
        )
        self._svs_model = model
        self._svs_config = cfg
        self._data_processor = processor
        return model, cfg, processor

    def _resolve_prompt(self, voice_key: str, language: str) -> tuple[Path, Path]:
        prompts_env = os.environ.get("SOULX_PROMPTS_DIR", "").strip()
        if prompts_env and voice_key:
            p_dir = Path(prompts_env)
            for ext in (".wav", ".mp3", ".flac"):
                cand_wav = p_dir / f"{voice_key}{ext}"
                cand_json = p_dir / f"{voice_key}.json"
                if cand_wav.exists() and cand_json.exists():
                    return cand_wav, cand_json
        ex = self.repo_dir / "example/audio"
        if language in ("Mandarin", "Cantonese") or voice_key.lower().startswith("z"):
            return ex / "zh_prompt.mp3", ex / "zh_prompt.json"
        return ex / "en_prompt.mp3", ex / "en_prompt.json"

    def _get_prompt_data(self, voice_key: str, language: str) -> tuple[Any, float]:
        wav_path, meta_path = self._resolve_prompt(voice_key, language)
        cache_key = f"{wav_path}|{meta_path}"
        if cache_key in self._prompt_cache:
            return self._prompt_cache[cache_key]
        _, _, processor = self._ensure_svs()
        prompt_list = json.loads(meta_path.read_text(encoding="utf-8"))
        prompt_meta = prompt_list[0]
        pitches = [
            int(x) for x in str(prompt_meta.get("note_pitch", "")).split() if int(x) > 0
        ]
        pitches.sort()
        med_midi = float(pitches[len(pitches) // 2]) if pitches else 64.0
        prompt_data = processor.process(prompt_meta, str(wav_path))
        self._prompt_cache[cache_key] = (prompt_data, med_midi)
        return prompt_data, med_midi

    def _g2p_words(self, words: list[str], language: str) -> list[str]:
        from preprocess.tools.g2p import g2p_transform  # type: ignore[import-not-found]

        return [str(p) for p in g2p_transform(words, language)]

    def handle_synthesize_score(self, req: dict[str, Any]) -> dict[str, Any]:
        import numpy as np  # type: ignore[import-not-found]
        import torch  # type: ignore[import-not-found]

        t0 = time.perf_counter()
        segments = req.get("segments") or []
        if not segments:
            msg = "No score segments provided"
            raise ValueError(msg)

        voice_key = str(req.get("voice") or "en")
        control = str(req.get("control") or "score")
        if control not in ("score", "melody"):
            control = "score"
        auto_shift = bool(req.get("auto_shift", False))
        pitch_shift = int(req.get("pitch_shift", 0))
        octave_lock = bool(req.get("octave_lock", False))
        n_steps = int(req.get("n_steps") or self.default_n_steps)
        cfg_scale = float(req.get("cfg") or 3.0)

        model, cfg, processor = self._ensure_svs()
        sr = int(cfg.audio.sample_rate)
        first_lang = str(segments[0].get("language") or "English")
        prompt_data, prompt_med_midi = self._get_prompt_data(voice_key, first_lang)

        # Compute integer-octave shift when harmonic key lock is requested (?karaoke)
        if octave_lock and not auto_shift and pitch_shift == 0:
            all_pitches: list[int] = []
            for seg in segments:
                for p_s in str(seg.get("note_pitch", "")).split():
                    p_val = int(p_s)
                    if p_val > 0:
                        all_pitches.append(p_val)
            if all_pitches:
                all_pitches.sort()
                med = float(all_pitches[len(all_pitches) // 2])
                best_semi = 0
                best_dist = 1e9
                for oct_k in (-2, -1, 0, 1, 2):
                    cand = med + oct_k * 12
                    if 43.0 <= cand <= 84.0 and abs(cand - prompt_med_midi) < best_dist:
                        best_dist = abs(cand - prompt_med_midi)
                        best_semi = oct_k * 12
                pitch_shift = best_semi

        total_ms = max(int(seg["time"][1]) for seg in segments)
        total_len = max(1, round(total_ms / 1000.0 * sr))
        merged = np.zeros(total_len, dtype=np.float32)

        for seg in segments:
            seg_copy = dict(seg)
            # Capture durations/types BEFORE processor.process mutates seg_copy in-place
            durs_s = _parse_float_seq(seg_copy.get("duration"))
            types_i = _parse_int_seq(seg_copy.get("note_type"))
            lang = str(seg_copy.get("language") or "English")
            # Populate exact SoulX-Singer phonemes via official g2p_transform
            raw_words = str(seg_copy.get("text") or "").split()
            raw_phones = str(seg_copy.get("phoneme") or "").split()
            needs_g2p = (not raw_phones) or any(
                p != "<SP>" and not p.startswith(("en_", "zh_", "yue_"))
                for p in raw_phones
            )
            if needs_g2p and raw_words:
                seg_copy["phoneme"] = " ".join(self._g2p_words(raw_words, lang))

            target_data = processor.process(seg_copy, None)
            infer_data = {"prompt": prompt_data, "target": target_data}
            with torch.no_grad():
                gen = model.infer(
                    infer_data,
                    auto_shift=auto_shift,
                    pitch_shift=pitch_shift,
                    n_steps=n_steps,
                    cfg=cfg_scale,
                    control=control,
                    use_fp16=self.use_fp16,
                )
            audio_np = gen.squeeze().detach().cpu().numpy().astype(np.float32)
            # Gently gate interior of explicit long <SP> rests (middle 50%, 25 ms ramp)
            # so breath noise never exceeds -40 dBFS during written rests.
            cur_s = 0.0
            ramp = max(1, round(0.025 * sr))
            for d_val, t_val in zip(durs_s, types_i, strict=False):
                if t_val == 1 and d_val >= 0.25:
                    i0 = max(0, round((cur_s + 0.25 * d_val) * sr))
                    i1 = min(len(audio_np), round((cur_s + 0.75 * d_val) * sr))
                    if i1 > i0 + 2 * ramp:
                        audio_np[i0 : i0 + ramp] *= np.linspace(
                            1.0, 0.02, ramp, dtype=np.float32
                        )
                        audio_np[i0 + ramp : i1 - ramp] *= 0.02
                        audio_np[i1 - ramp : i1] *= np.linspace(
                            0.02, 1.0, ramp, dtype=np.float32
                        )
                cur_s += d_val
            s_idx = max(0, round(int(seg_copy["time"][0]) / 1000.0 * sr))
            copy_n = min(len(audio_np), max(0, len(merged) - s_idx))
            if copy_n > 0:
                merged[s_idx : s_idx + copy_n] = audio_np[:copy_n]

        wav_bytes = _float32_to_wav_bytes(merged, sr)
        out_path = req.get("output_wav_path")
        resp: dict[str, Any] = {
            "ok": True,
            "sample_rate": sr,
            "duration_sec": round(len(merged) / float(sr), 4),
            "pitch_shift": pitch_shift,
            "prompt_median_midi": prompt_med_midi,
            "device": self.device,
            "n_steps": n_steps,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "peak_rss_mb": _peak_rss_mb(),
        }
        if out_path:
            Path(str(out_path)).write_bytes(wav_bytes)
            resp["output_wav_path"] = str(out_path)
        else:
            resp["wav_base64"] = base64.b64encode(wav_bytes).decode("ascii")
        return resp

    def handle_preprocess_karaoke(self, req: dict[str, Any]) -> dict[str, Any]:
        """Sequential Mel-Band RoFormer separation + RMVPE F0 + ROSVOT MIDI notes."""
        import librosa  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]
        import soundfile as sf  # type: ignore[import-not-found]

        t0 = time.perf_counter()
        audio_path = Path(str(req["audio_path"])).resolve()
        out_dir = Path(str(req["out_dir"])).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        run_rosvot = bool(req.get("transcribe_notes", True))

        prep_root = self.models_dir / "SoulX-Singer-Preprocess"
        sep_model_path = (
            prep_root
            / "mel-band-roformer-karaoke/mel_band_roformer_karaoke_becruily.ckpt"
        )
        sep_cfg_path = (
            prep_root / "mel-band-roformer-karaoke/config_karaoke_becruily.yaml"
        )
        der_dir = prep_root / "dereverb_mel_band_roformer"
        der_model_path = der_dir / "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt"
        der_cfg_path = der_dir / "dereverb_mel_band_roformer_anvuew.yaml"
        rmvpe_path = prep_root / "rmvpe/rmvpe.pt"
        rosvot_path = prep_root / "rosvot/rosvot/model.pt"
        rwbd_path = prep_root / "rosvot/rwbd/model.pt"

        src_info = sf.info(str(audio_path))
        cpu_roformer_max = float(os.environ.get("SOULX_CPU_ROFORMER_MAX_SEC", "20"))
        use_roformer = (
            self.device.startswith("cuda")
            or bool(req.get("force_roformer", False))
            or src_info.duration <= cpu_roformer_max
        )

        # Stage 1: Vocal separation
        # Use Mel-Band RoFormer on CUDA or short clips; for full-length songs on CPU,
        # use clean linear-gain backing + center vocal extraction (~1 s vs ~15 min)
        # while still running neural RMVPE F0 extraction (~3-4 s for a full song).
        if use_roformer:
            self._unload_svs()
            from preprocess.tools.vocal_separation.model import (  # type: ignore[import-not-found]
                VocalSeparator,
            )

            use_der = (
                bool(req["use_dereverb"])
                if "use_dereverb" in req and req["use_dereverb"] is not None
                else self.use_fp16
            )
            separator = VocalSeparator(
                sep_model_path=str(sep_model_path),
                sep_config_path=str(sep_cfg_path),
                der_model_path=str(der_model_path),
                der_config_path=str(der_cfg_path),
                use_der=use_der,
                device=self.device,
                verbose=False,
            )
            if self.device == "cpu":
                separator.sep_model = separator.sep_model.float()
                if hasattr(separator.sep_config, "training"):
                    separator.sep_config.training.use_amp = False
                if separator.dereverb_model is not None:
                    separator.dereverb_model = separator.dereverb_model.float()
                    if hasattr(separator.dereverb_config, "training"):
                        separator.dereverb_config.training.use_amp = False
            sep_res = separator.process(str(audio_path), verbose=False)
            vocal_np = sep_res.vocals_dereverbed.T
            acc_np = sep_res.accompaniment.T
            sep_sr = int(sep_res.sample_rate)
            del separator
            _release_memory()
            sep_tag = "roformer"
        else:
            raw_audio, sep_sr = sf.read(str(audio_path), dtype="float32")
            if raw_audio.ndim == 1:
                vocal_np = raw_audio
                acc_np = np.stack([raw_audio, raw_audio], axis=1)
            else:
                vocal_np = raw_audio.mean(axis=1)
                acc_np = raw_audio[:, :2].copy()
            sep_tag = "fast"

        # Save 24 kHz mono dry vocal stem and 48 kHz stereo instrumental backing
        vocal_mono = (
            vocal_np.mean(axis=1) if vocal_np.ndim == 2 else np.asarray(vocal_np)
        )
        vocal_24k = librosa.resample(
            vocal_mono.astype(np.float32), orig_sr=sep_sr, target_sr=24000
        )
        vocal_path = out_dir / "vocal_dereverb_24k.wav"
        sf.write(str(vocal_path), vocal_24k, 24000, subtype="PCM_16")

        if acc_np.ndim == 1:
            acc_stereo = np.stack([acc_np, acc_np], axis=1)
        else:
            acc_stereo = acc_np[:, :2]
        if sep_sr != 48000:
            acc_l = librosa.resample(
                acc_stereo[:, 0].astype(np.float32), orig_sr=sep_sr, target_sr=48000
            )
            acc_r = librosa.resample(
                acc_stereo[:, 1].astype(np.float32), orig_sr=sep_sr, target_sr=48000
            )
            acc_48k = np.stack([acc_l, acc_r], axis=1)
        else:
            acc_48k = acc_stereo.astype(np.float32)

        # Normalize instrumental cleanly to -16.5 LUFS with -1.5 dBTP headroom
        import pyloudnorm as pyln  # type: ignore[import-not-found]

        meter = pyln.Meter(48000)
        loudness = meter.integrated_loudness(acc_48k)
        if np.isfinite(loudness):
            gain_db = max(-24.0, min(12.0, -16.5 - float(loudness)))
            acc_48k = acc_48k * float(10.0 ** (gain_db / 20.0))
        peak = float(np.max(np.abs(acc_48k))) if len(acc_48k) else 0.0
        if peak > 0.84:
            acc_48k = acc_48k * (0.84 / peak)

        inst_path = out_dir / "instrumental_48k.wav"
        sf.write(str(inst_path), acc_48k, 48000, subtype="PCM_16")
        duration_sec = len(acc_48k) / 48000.0

        # Stage 2: RMVPE F0 extraction on dry vocal stem
        from preprocess.tools.f0_extraction import (  # type: ignore[import-not-found]
            F0Extractor,
        )

        f0_extractor = F0Extractor(
            model_path=str(rmvpe_path),
            device=self.device,
            verbose=False,
        )
        f0_npy_path = out_dir / "vocal_f0.npy"
        f0_arr = np.asarray(
            f0_extractor.process(str(vocal_path), f0_path=str(f0_npy_path)),
            dtype=np.float32,
        ).reshape(-1)
        del f0_extractor
        _release_memory()

        f0_hop_sec = duration_sec / float(max(1, len(f0_arr))) if len(f0_arr) else 0.02

        # Stage 3: MIDI note transcription (ROSVOT when word_durs provided, else RMVPE)
        rosvot_notes: list[list[float | int]] = []
        backend_tag = f"soulx-{sep_tag}+rmvpe"
        word_durs_req = req.get("word_durs")
        if run_rosvot and word_durs_req and rosvot_path.exists() and rwbd_path.exists():
            try:
                from preprocess.tools.note_transcription.model import (  # type: ignore[import-not-found]
                    NoteTranscriber,
                )

                transcriber = NoteTranscriber(
                    rosvot_model_path=str(rosvot_path),
                    rwbd_model_path=str(rwbd_path),
                    device=self.device,
                    verbose=False,
                )
                item = {
                    "item_name": "track_0",
                    "wav_fn": vocal_24k.astype(np.float32),
                    "words": list(req.get("words") or []),
                    "word_durs": [float(d) for d in word_durs_req],
                    "language": str(req.get("language") or "English"),
                }
                r_out = transcriber.process(
                    item,
                    segment_info=None,
                    apply_rwbd=False,
                    verbose=False,
                )
                pitches = r_out.get("note_pitch") or []
                durs = r_out.get("note_dur") or []
                cur_t = 0.0
                for p_val, d_val in zip(pitches, durs, strict=False):
                    dur_f = max(0.0, float(d_val))
                    pitch_i = round(float(p_val))
                    if pitch_i > 0 and dur_f >= 0.04:
                        rosvot_notes.append(
                            [round(cur_t, 4), round(cur_t + dur_f, 4), pitch_i]
                        )
                    cur_t += dur_f
                del transcriber
                _release_memory()
                if rosvot_notes:
                    backend_tag = "soulx-roformer+rmvpe+rosvot"
                else:
                    rosvot_notes = _quantize_f0_to_midi_notes(f0_arr, f0_hop_sec)
            except Exception:
                log.warning(
                    "ROSVOT failed; falling back to RMVPE MIDI quantization",
                    exc_info=True,
                )
                rosvot_notes = _quantize_f0_to_midi_notes(f0_arr, f0_hop_sec)
        else:
            rosvot_notes = _quantize_f0_to_midi_notes(f0_arr, f0_hop_sec)

        return {
            "ok": True,
            "backend": backend_tag,
            "instrumental_path": str(inst_path),
            "vocal_path": str(vocal_path),
            "duration_sec": round(duration_sec, 4),
            "f0_hop_sec": round(f0_hop_sec, 6),
            "f0_hz": [round(float(v), 2) for v in f0_arr.tolist()],
            "rosvot_notes": rosvot_notes,
            "device": self.device,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "peak_rss_mb": _peak_rss_mb(),
        }


def _quantize_f0_to_midi_notes(
    f0_arr: Any, hop_sec: float, *, min_note_sec: float = 0.06
) -> list[list[float | int]]:
    """Quantize clean RMVPE F0 track into median-smoothed MIDI note segments."""
    import math

    n = len(f0_arr)
    if n == 0 or hop_sec <= 0.0:
        return []
    midis: list[int] = []
    for i in range(n):
        hz = float(f0_arr[i])
        if hz >= 70.0:
            midis.append(round(69.0 + 12.0 * math.log2(hz / 440.0)))
        else:
            midis.append(0)
    # 5-frame median smoothing to suppress vibrato boundary jitter
    smooth = list(midis)
    for i in range(n):
        if midis[i] <= 0:
            continue
        win = sorted(m for m in midis[max(0, i - 2) : min(n, i + 3)] if m > 0)
        if win:
            smooth[i] = win[len(win) // 2]

    notes: list[list[float | int]] = []
    cur_p = 0
    start_i = 0
    for i, p in enumerate(smooth):
        if p != cur_p:
            if cur_p > 0 and (i - start_i) * hop_sec >= min_note_sec:
                notes.append(
                    [round(start_i * hop_sec, 4), round(i * hop_sec, 4), cur_p]
                )
            cur_p = p
            start_i = i
    if cur_p > 0 and (n - start_i) * hop_sec >= min_note_sec:
        notes.append([round(start_i * hop_sec, 4), round(n * hop_sec, 4), cur_p])
    return notes


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Capyslop SoulX-Singer JSON-lines worker"
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path(os.environ.get("SOULX_REPO", str(DEFAULT_ASSETS_DIR / "repo"))),
    )
    parser.add_argument("--device", default=os.environ.get("SOULX_DEVICE", "auto"))
    parser.add_argument(
        "--n-steps",
        type=int,
        default=int(os.environ["SOULX_N_STEPS"])
        if os.environ.get("SOULX_N_STEPS")
        else None,
    )
    args = parser.parse_args()

    # Keep real stdout for JSON-lines IPC so upstream prints never corrupt it.
    json_out = sys.stdout
    sys.stdout = sys.stderr
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    worker = SoulXSingerWorker(args.repo, device=args.device, n_steps=args.n_steps)
    json_out.write(
        json.dumps(
            {
                "ready": True,
                "device": worker.device,
                "svs_exists": worker.svs_model_path.exists(),
                "n_steps": worker.default_n_steps,
            }
        )
        + "\n"
    )
    json_out.flush()

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        req_id: Any = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            action = str(req.get("action") or "")
            if action == "ping":
                resp: dict[str, Any] = {
                    "ok": True,
                    "device": worker.device,
                    "svs_exists": worker.svs_model_path.exists(),
                    "peak_rss_mb": _peak_rss_mb(),
                }
            elif action == "synthesize_score":
                resp = worker.handle_synthesize_score(req)
            elif action == "preprocess_karaoke":
                resp = worker.handle_preprocess_karaoke(req)
            else:
                resp = {"ok": False, "error": f"Unknown action: {action!r}"}
        except Exception as exc:
            log.exception("SoulX worker request failed")
            resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        resp["id"] = req_id
        json_out.write(json.dumps(resp, ensure_ascii=False) + "\n")
        json_out.flush()


if __name__ == "__main__":
    main()
