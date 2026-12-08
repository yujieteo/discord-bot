#!/usr/bin/env python3
"""Raw audio & transport oracle audit for Capyslop VC/TTS pipeline.

Measures real 48 kHz stereo PCM and Ogg/Opus bitstreams using ffmpeg ebur128,
astats, ffprobe, spectral imaging DFT, discontinuity click detection, real-time
20 ms VoiceMixer stall injection, F0 pitch tracking, and Gemini streaming guard.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import wave
from array import array
from pathlib import Path
from typing import Any

from aiohttp import web

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from friendbot import (  # noqa: E402
    autotune,
    gemini_live,
    karaoke_dsp,
    karaoke_synth,
    kokoro,
    kokoro_audio,
    sfx,
    speech,
    voice_filters,
)
from friendbot.karaoke import PCM48AudioSource  # noqa: E402
from friendbot.personas import Voice  # noqa: E402
from friendbot.voice_mixer import VoiceMixer  # noqa: E402

FFMPEG = os.environ.get("KOKORO_FFMPEG", "ffmpeg")
FFPROBE = os.environ.get("KOKORO_FFPROBE", "ffprobe")


def make_speech_like_wav(
    seconds: float = 2.0,
    rate: int = 24000,
    base_f0: float = 160.0,
    amp: float = 0.35,
) -> bytes:
    """Multi-syllable speech-like signal (formants + pitch glide + fricatives)."""
    n = int(rate * seconds)
    samples = array("h", (0,)) * n
    phase = 0.0
    for i in range(n):
        t = i / rate
        # 4 syllables per second with brief inter-syllable dips
        syll_pos = (t * 2.5) % 1.0
        if syll_pos > 0.82:
            env = 0.0
        elif syll_pos < 0.06:
            env = syll_pos / 0.06
        elif syll_pos > 0.74:
            env = (0.82 - syll_pos) / 0.08
        else:
            env = 1.0
        # Slight natural intonation contour
        f0 = base_f0 * (1.0 + 0.12 * math.sin(2.0 * math.pi * 0.7 * t))
        phase += 2.0 * math.pi * f0 / rate
        # Glottal harmonic stack shaped like vowel formants (F1/F2/F3)
        val = 0.0
        for h in range(1, 16):
            freq = h * f0
            if freq >= rate * 0.45:
                break
            g1 = math.exp(-0.5 * ((freq - 520.0) / 180.0) ** 2)
            g2 = 0.7 * math.exp(-0.5 * ((freq - 1480.0) / 260.0) ** 2)
            g3 = 0.35 * math.exp(-0.5 * ((freq - 2650.0) / 350.0) ** 2)
            w = (0.15 + g1 + g2 + g3) / (h**0.65)
            val += w * math.sin(h * phase)
        samples[i] = max(-32768, min(32767, round(val * env * amp * 16000.0)))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        audio.writeframes(samples.tobytes())
    return buf.getvalue()


def measure_pcm_ebur128(
    pcm_bytes: bytes, *, rate: int = 48000, channels: int = 2
) -> dict[str, float]:
    """Run ffmpeg ebur128=peak=true + astats on raw s16le PCM."""
    cmd = [
        FFMPEG,
        "-hide_banner",
        "-f",
        "s16le",
        "-ar",
        str(rate),
        "-ac",
        str(channels),
        "-i",
        "pipe:0",
        "-af",
        "ebur128=peak=true,astats=metadata=0:reset=0",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, input=pcm_bytes, capture_output=True, check=False)
    err = proc.stderr.decode("utf-8", errors="replace")

    lufs = float("nan")
    true_peak = float("nan")
    m_all = re.findall(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", err)
    if m_all:
        lufs = float(m_all[-1])
    tp_all = re.findall(r"Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS", err)
    if tp_all:
        true_peak = float(tp_all[-1])

    # Count full-scale clipped samples directly from PCM16
    samps = array("h")
    samps.frombytes(pcm_bytes)
    clipped = sum(1 for v in samps if v <= -32767 or v >= 32767)
    peak_lin = max((abs(v) for v in samps), default=0) / 32768.0
    peak_dbfs = 20.0 * math.log10(peak_lin) if peak_lin > 0 else -120.0
    return {
        "lufs": lufs,
        "true_peak_dbtp": true_peak,
        "sample_peak_dbfs": peak_dbfs,
        "clipped_samples": float(clipped),
        "duration_s": len(pcm_bytes) / (rate * channels * 2),
    }


def measure_ogg(ogg_bytes: bytes) -> dict[str, Any]:
    """Probe Ogg/Opus voice note with ffprobe (via temp file) and ebur128."""
    with tempfile.NamedTemporaryFile(suffix=".ogg") as tmp:
        tmp.write(ogg_bytes)
        tmp.flush()
        probe = subprocess.run(
            [
                FFPROBE,
                "-v",
                "error",
                "-show_entries",
                "stream=codec_name,sample_rate,channels:format=duration",
                "-of",
                "json",
                tmp.name,
            ],
            capture_output=True,
            check=False,
        )
    info = json.loads(probe.stdout.decode("utf-8", errors="replace") or "{}")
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
            "1",
            "pipe:1",
        ],
        input=ogg_bytes,
        capture_output=True,
        check=False,
    )
    metrics = measure_pcm_ebur128(dec.stdout, rate=48000, channels=1)
    stream = (info.get("streams") or [{}])[0]
    fmt = info.get("format") or {}
    return {
        "codec": stream.get("codec_name"),
        "sample_rate": stream.get("sample_rate"),
        "channels": stream.get("channels"),
        "ffprobe_duration": float(fmt.get("duration") or 0.0),
        **metrics,
    }


def max_click_step(pcm_stereo_48k: bytes, start_frame: int, end_frame: int) -> float:
    """Measure max sample-to-sample discontinuity (left channel) in a frame window."""
    samps = array("h")
    samps.frombytes(pcm_stereo_48k)
    left = samps[0::2]
    lo = max(1, start_frame * 960)
    hi = min(len(left) - 1, end_frame * 960)
    if hi <= lo:
        return 0.0
    # Second difference highlights sharp impulses/clicks vs smooth waveforms
    worst = 0.0
    for i in range(lo, hi):
        d2 = abs(left[i + 1] - 2 * left[i] + left[i - 1]) / 32768.0
        if d2 > worst:
            worst = d2
    return worst


def measure_upsample_aliasing_db() -> float:
    """Feed 10 kHz tone at 24 kHz -> 48 kHz; measure 14 kHz mirror image."""
    rate = 24000
    n = 4800
    f_sig = 10000.0
    mono = array(
        "h",
        (round(14000 * math.sin(2.0 * math.pi * f_sig * i / rate)) for i in range(n)),
    )
    pcm48 = kokoro_audio.raw_mono_to_voice_pcm(mono.tobytes(), rate)
    samps = array("h")
    samps.frombytes(pcm48)
    left = samps[0::2]
    # Use middle window with Hann weighting to compute DFT power at 10 kHz and 14 kHz
    win_n = 4096
    seg = left[512 : 512 + win_n]

    def goertzel_db(freq: float) -> float:
        re_s = 0.0
        im_s = 0.0
        for idx, x in enumerate(seg):
            w = 0.5 * (1.0 - math.cos(2.0 * math.pi * idx / win_n))
            ang = 2.0 * math.pi * freq * idx / 48000.0
            re_s += x * w * math.cos(ang)
            im_s += x * w * math.sin(ang)
        mag = math.hypot(re_s, im_s)
        return 20.0 * math.log10(max(mag, 1e-9))

    p_sig = goertzel_db(10000.0)
    p_img = goertzel_db(14000.0)
    return p_img - p_sig  # lower (more negative) is better; -60 dB+ is clean


async def audit_mixer_realtime() -> dict[str, Any]:
    """Test VoiceMixer.read() latency under a 600 ms stall and ducking/skip clicks."""
    loop = asyncio.get_running_loop()
    mixer = VoiceMixer(idle_grace_frames=10)

    # Constant 300 Hz stereo music source
    class MusicTone:
        def __init__(self) -> None:
            self.i = 0

        def read(self) -> bytes:
            out = array("h", (0,)) * 1920
            for s in range(960):
                v = round(22000 * math.sin(2.0 * math.pi * 300.0 * self.i / 48000.0))
                out[2 * s] = v
                out[2 * s + 1] = v
                self.i += 1
            return out.tobytes()

        def is_opus(self) -> bool:
            return False

        def cleanup(self) -> None:
            return None

    mixer.set_music(MusicTone())  # type: ignore[arg-type]

    # Speech StreamingPCMSource that starts with 2 frames then stalls 600ms
    stream = gemini_live.StreamingPCMSource(loop)
    # Push 2 frames of 700 Hz speech for stall test, then active speech for skip test
    sp = array("h", (0,)) * (1920 * 2)
    for s in range(960 * 2):
        v = round(24000 * math.sin(2.0 * math.pi * 700.0 * s / 48000.0))
        sp[2 * s] = v
        sp[2 * s + 1] = v
    stream.push(sp.tobytes())

    class ActiveSpeech:
        def __init__(self) -> None:
            self.i = 0

        def read(self) -> bytes:
            out = array("h", (0,)) * 1920
            for s in range(960):
                v = round(24000 * math.sin(2.0 * math.pi * 700.0 * self.i / 48000.0))
                out[2 * s] = v
                out[2 * s + 1] = v
                self.i += 1
            return out.tobytes()

        def is_opus(self) -> bool:
            return False

        def cleanup(self) -> None:
            return None

    read_times_ms: list[float] = []
    captured = bytearray()

    def run_reads() -> None:
        # 5 frames music only (0..4)
        for _ in range(5):
            t0 = time.perf_counter()
            captured.extend(mixer.read())
            read_times_ms.append((time.perf_counter() - t0) * 1000.0)
        # Attach stalling speech (frames 5..9: frame 7 hits stall!)
        mixer.set_speech(stream)
        for _ in range(5):
            t0 = time.perf_counter()
            captured.extend(mixer.read())
            read_times_ms.append((time.perf_counter() - t0) * 1000.0)
        stream.abort()
        # Attach continuous loud speech (frames 10..12) then hard-skip at frame 13!
        mixer.set_speech(ActiveSpeech())  # type: ignore[arg-type]
        for _ in range(3):
            t0 = time.perf_counter()
            captured.extend(mixer.read())
            read_times_ms.append((time.perf_counter() - t0) * 1000.0)
        mixer.stop_speech()
        for _ in range(5):
            t0 = time.perf_counter()
            captured.extend(mixer.read())
            read_times_ms.append((time.perf_counter() - t0) * 1000.0)
        mixer.close()

    await asyncio.to_thread(run_reads)
    read_times_ms.sort()
    p99 = read_times_ms[min(len(read_times_ms) - 1, int(len(read_times_ms) * 0.99))]
    duck_click = max_click_step(bytes(captured), 4, 8)
    skip_click = max_click_step(bytes(captured), 12, 15)
    mix_metrics = measure_pcm_ebur128(bytes(captured))
    return {
        "max_read_ms": round(max(read_times_ms), 2),
        "p99_read_ms": round(p99, 2),
        "duck_click_d2": round(duck_click, 4),
        "skip_click_d2": round(skip_click, 4),
        "clipped_samples": int(mix_metrics["clipped_samples"]),
        "true_peak_dbtp": mix_metrics["true_peak_dbtp"],
    }


async def audit_gemini_stream_leak() -> dict[str, Any]:
    """Check whether GeminiLive.stream_into leaks meta-commentary into VC."""

    async def ws_handler(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.receive_json()  # setup
        await ws.send_json({"setupComplete": {}})
        await ws.receive_json()  # turn
        # Emit meta-leak transcript + 0.6s of audio chunks
        fake_pcm = b"\x00\x10" * 4800  # 200ms at 24kHz
        b64 = base64.b64encode(fake_pcm).decode("ascii")
        for text_chunk in ("Sure, I'll sing ", "that for you right now!"):
            await ws.send_json(
                {
                    "serverContent": {
                        "outputTranscription": {"text": text_chunk},
                        "modelTurn": {
                            "parts": [
                                {
                                    "inlineData": {
                                        "mimeType": "audio/pcm;rate=24000",
                                        "data": b64,
                                    }
                                }
                            ]
                        },
                    }
                }
            )
            await asyncio.sleep(0.01)
        await ws.send_json({"serverContent": {"turnComplete": True}})
        await ws.close()
        return ws

    app = web.Application()
    app.router.add_get("/ws", ws_handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    try:
        os.environ["GEMINI_API_KEY"] = "test-key"
        client = gemini_live.GeminiLive(endpoint=f"ws://127.0.0.1:{port}/ws")
        source = gemini_live.StreamingPCMSource(asyncio.get_running_loop())
        blocked = False
        try:
            await client.stream_into(
                source, "happy birthday to you", Voice("af_heart", 0, 1.0), sing=True
            )
        except gemini_live.GeminiLiveError:
            blocked = True
        finally:
            await client.close()
        return {"meta_leak_blocked": blocked, "leaked_bytes_pushed": source.total_bytes}
    finally:
        await runner.cleanup()


def audit_autotune_accuracy() -> dict[str, Any]:
    """Measure F0 accuracy in cents on speech-like signal tuned to C4/D4/E4/C4."""
    wav = make_speech_like_wav(seconds=1.6, rate=24000, base_f0=180.0, amp=0.4)
    target_midis = (60, 62, 64, 60)  # C4, D4, E4, C4
    tuned = autotune.autotune_wav(wav, autotune.STYLES_BY_KEY["pop"], target_midis)
    rate, raw = kokoro_audio.pcm(tuned)
    samps = array("h")
    samps.frombytes(raw)
    floats = [v / 32768.0 for v in samps]
    f0s, _ = autotune.estimate_f0_track(floats, rate)
    voiced = [f for f in f0s if f > 0.0]
    errs: list[float] = []
    for idx, f in enumerate(voiced):
        slot = min(
            len(target_midis) - 1, idx * len(target_midis) // max(1, len(voiced))
        )
        target_m = target_midis[slot]
        got_m = autotune.hz_to_midi(f)
        errs.append(abs(got_m - target_m) * 100.0)
    errs.sort()
    med_cents = errs[len(errs) // 2] if errs else float("nan")
    p90_cents = errs[int(len(errs) * 0.9)] if errs else float("nan")
    out_pcm = kokoro_audio.to_voice_pcm(tuned)
    m = measure_pcm_ebur128(out_pcm)
    return {
        "median_cents_err": round(med_cents, 1),
        "p90_cents_err": round(p90_cents, 1),
        "voiced_frames": len(voiced),
        "lufs": m["lufs"],
        "true_peak_dbtp": m["true_peak_dbtp"],
    }


def audit_karaoke_pipeline() -> dict[str, Any]:
    """Audit stem separation, +5 s intro alignment, melody tracking, and karaoke mix."""
    rate = 48000
    intro_s = 5.0
    base_words = [
        ("happy", 0.60, 1.02, 261.63),
        ("birthday", 1.12, 1.68, 293.66),
        ("to", 1.78, 2.08, 329.63),
        ("you", 2.18, 2.95, 392.00),
    ]
    unshifted_lrc = "[00:00.60] happy birthday to you\n"
    gt = [(w, s + intro_s, e + intro_s, hz) for w, s, e, hz in base_words]
    total_s = gt[-1][2] + 0.8
    n = round(total_s * rate)
    left = [0.0] * n
    right = [0.0] * n
    for i in range(n):
        t = i / rate
        bass = 0.14 * math.sin(2.0 * math.pi * 110.0 * t)
        pad_l = 0.09 * math.sin(2.0 * math.pi * 220.0 * t)
        pad_r = -0.09 * math.sin(2.0 * math.pi * 220.0 * t + 0.15)
        left[i] = bass + pad_l
        right[i] = bass + pad_r

    for _w, s_sec, e_sec, hz in gt:
        dur_n = round((e_sec - s_sec) * rate)
        s0 = round(s_sec * rate)
        phase = 0.0
        for k in range(dur_n):
            env = min(1.0, k / 600.0, (dur_n - 1 - k) / 600.0)
            phase += 2.0 * math.pi * hz / rate
            val = (
                sum((0.45 / (h**0.7)) * math.sin(h * phase) for h in range(1, 8)) * env
            )
            if s0 + k < n:
                left[s0 + k] += val
                right[s0 + k] += val

    interleaved = array("h", (0,)) * (2 * n)
    for i in range(n):
        interleaved[2 * i] = max(-32768, min(32767, round(left[i] * 22000.0)))
        interleaved[2 * i + 1] = max(-32768, min(32767, round(right[i] * 22000.0)))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(interleaved.tobytes())

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(buf.getvalue())
        tmp_path = Path(tmp.name)
    try:
        analysis = karaoke_dsp.analyze_track_dsp(tmp_path, unshifted_lrc, ffmpeg=FFMPEG)
    finally:
        tmp_path.unlink(missing_ok=True)

    spoken_wav = make_speech_like_wav(seconds=1.2, rate=24000, base_f0=175.0, amp=0.38)
    rendered = karaoke_synth.render_karaoke_line_from_wav(
        spoken_wav, analysis.lines[0], analysis.f0, reverb=0.1
    )
    mixer = VoiceMixer()
    mixer.set_karaoke_mode(True)
    mixer.schedule_karaoke_clip(rendered.start_frame, rendered.pcm48_stereo)
    mixer.set_music(PCM48AudioSource(analysis.instrumental_wav))
    mixed_chunks: list[bytes] = []
    while frame := mixer.read():
        mixed_chunks.append(frame)
        if not mixer.has_music:
            break
    mix_metrics = measure_pcm_ebur128(b"".join(mixed_chunks))
    duck_db = abs(
        20.0 * math.log10(mixer._karaoke_pocket_gain / mixer._karaoke_backing_gain)
    )
    onset_errs_ms = [
        abs(w.start_sec - gt_s) * 1000.0
        for w, (_t, gt_s, _gt_e, _hz) in zip(analysis.lines[0].words, gt, strict=True)
    ]
    onset_errs_ms.sort()
    return {
        "intro_offset_sec": round(analysis.alignment_offset_sec, 3),
        "intro_offset_err_ms": round(
            abs(analysis.alignment_offset_sec - intro_s) * 1000.0, 1
        ),
        "median_word_onset_err_ms": round(onset_errs_ms[len(onset_errs_ms) // 2], 1),
        "mix_lufs": round(mix_metrics["lufs"], 2),
        "mix_true_peak_dbtp": round(mix_metrics["true_peak_dbtp"], 2),
        "karaoke_backing_duck_db": round(duck_db, 2),
        "karaoke_frames_mixed": mixer.karaoke_frames_mixed,
    }


async def main() -> None:
    report: dict[str, Any] = {}
    base_wav = make_speech_like_wav(seconds=2.0, rate=24000, base_f0=165.0, amp=0.35)

    # 1. Dry + all 11 voice filters loudness & true peak
    dry_pcm = kokoro_audio.to_voice_pcm(base_wav)
    filter_metrics: dict[str, Any] = {"dry": measure_pcm_ebur128(dry_pcm)}
    for flt in voice_filters.VOICE_FILTERS:
        fwav = await voice_filters.apply_filter_wav(base_wav, flt.key, FFMPEG)
        fpcm = kokoro_audio.to_voice_pcm(fwav)
        filter_metrics[flt.key] = measure_pcm_ebur128(fpcm)
    lufs_vals = [v["lufs"] for v in filter_metrics.values() if math.isfinite(v["lufs"])]
    report["filters"] = {
        "lufs_min": round(min(lufs_vals), 2),
        "lufs_max": round(max(lufs_vals), 2),
        "lufs_spread_lu": round(max(lufs_vals) - min(lufs_vals), 2),
        "max_true_peak_dbtp": round(
            max(v["true_peak_dbtp"] for v in filter_metrics.values()), 2
        ),
        "total_clipped_samples": int(
            sum(v["clipped_samples"] for v in filter_metrics.values())
        ),
        "cavern_duration_s": round(filter_metrics["cavern"]["duration_s"], 3),
        "dry_duration_s": round(filter_metrics["dry"]["duration_s"], 3),
        "per_filter": {
            k: {
                "lufs": round(v["lufs"], 2),
                "tp": round(v["true_peak_dbtp"], 2),
                "clipped": int(v["clipped_samples"]),
            }
            for k, v in filter_metrics.items()
        },
    }

    # 2. Voice note (.ogg Opus)
    clip = await kokoro.encode(base_wav, FFMPEG)
    report["voice_note_ogg"] = measure_ogg(clip.data)

    # 3. SFX loudness spread
    sfx_metrics = {
        name: measure_pcm_ebur128(fn())
        for name, fn in (
            ("intro", sfx.intro_fanfare),
            ("correct", sfx.correct_chime),
            ("wrong", sfx.wrong_buzzer),
            ("drumroll", sfx.drumroll),
            ("victory", sfx.victory_fanfare),
        )
    }
    report["sfx"] = {
        k: {"lufs": round(v["lufs"], 2), "tp": round(v["true_peak_dbtp"], 2)}
        for k, v in sfx_metrics.items()
    }

    # 4. Upsampling spectral imaging (aliasing)
    report["upsample_aliasing_db"] = round(measure_upsample_aliasing_db(), 2)

    # 5. VoiceMixer real-time & stall isolation
    report["mixer_realtime"] = await audit_mixer_realtime()

    # 6. Gemini streaming meta-leak guard
    report["gemini_stream_leak"] = await audit_gemini_stream_leak()

    # 7. Autotune F0 accuracy
    report["autotune"] = audit_autotune_accuracy()

    # 8. Synced karaoke pipeline audit
    report["karaoke"] = audit_karaoke_pipeline()

    # 9. Text normalization sample
    sample_txt = "Meet Dr. Smith at 3:30pm for $42.50 (95% off) vs. 1st place!"
    report["text_norm_sample"] = speech.speech_text(sample_txt, {})

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
