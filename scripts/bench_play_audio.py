#!/usr/bin/env python3
"""Reproducible before/after audio fidelity, loudness, Opus wire, and TTFA benchmark
for Capyslop's ?play YouTube-to-Discord pipeline.

Run inside the Nix devShell:
    nix develop -c bash -c \
      'PYTHONPATH=".:${PYTHONPATH:-}" python scripts/bench_play_audio.py'
    nix develop -c bash -c \
      'PYTHONPATH=".:${PYTHONPATH:-}" python scripts/bench_play_audio.py --live'
"""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import re
import subprocess
import tempfile
import threading
import time
from array import array
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import discord
from discord.oggparse import OggStream
from discord.player import AudioPlayer

from friendbot.music import (
    Track,
    _run_ytdlp,
    build_ffmpeg_source,
    compute_track_gain_db,
    extract_track,
    parse_opus_toc,
)
from friendbot.voice_mixer import (
    NonBlockingAudioSource,
    PrecisionAudioPlayer,
    VoiceMixer,
    _sync_opus_signal_type,
    read_opus_encoder_ctls,
)

FFMPEG = os.environ.get("KOKORO_FFMPEG", "ffmpeg")

# Legacy filter string for side-by-side before/after comparison
LEGACY_FFMPEG_FILTER = (
    "aresample=48000:resampler=soxr:precision=28:dither_method=triangular,"
    "alimiter=limit=0.95:attack=2:release=40:level=false:latency=true"
)


def ebur128_metrics(pcm: bytes, sr: int = 48000, ch: int = 2) -> dict[str, float]:
    proc = subprocess.run(
        [
            FFMPEG,
            "-hide_banner",
            "-f",
            "s16le",
            "-ar",
            str(sr),
            "-ac",
            str(ch),
            "-i",
            "pipe:0",
            "-af",
            "ebur128=peak=true",
            "-f",
            "null",
            "-",
        ],
        input=pcm,
        capture_output=True,
        check=True,
    )
    err = proc.stderr.decode("utf-8", "replace")
    i_vals = re.findall(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", err)
    lra_vals = re.findall(r"LRA:\s*(-?\d+(?:\.\d+)?)\s*LU", err)
    tp_vals = re.findall(r"Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS", err)
    return {
        "lufs": float(i_vals[-1]),
        "lra": float(lra_vals[-1]) if lra_vals else 0.0,
        "true_peak_dbtp": float(tp_vals[-1]),
    }


def make_music_pcm(seconds: float, target_lufs: float) -> bytes:
    """Synthesize broadband stereo music (65 Hz..17.8 kHz) at target_lufs."""
    sr = 48000
    n = int(sr * seconds)
    freqs_l = (65.4, 130.8, 261.6, 329.6, 392.0, 1046.5, 4186.0, 12500.0, 17200.0)
    freqs_r = (65.4, 130.8, 261.6, 329.6, 392.0, 1318.5, 5274.0, 13100.0, 17800.0)
    amps = (0.28, 0.22, 0.16, 0.13, 0.11, 0.07, 0.05, 0.04, 0.03)
    raw = [0.0] * (n * 2)
    for i in range(n):
        t = i / sr
        beat = (t * 2.0) % 1.0
        env = 0.35 + 0.65 * math.exp(-beat * 3.5)
        macro = 0.45 if (int(t) % 4 < 2) else 1.0
        lv = 0.0
        rv = 0.0
        for fl, fr, a in zip(freqs_l, freqs_r, amps, strict=True):
            lv += a * math.sin(2.0 * math.pi * fl * t)
            rv += a * math.sin(2.0 * math.pi * fr * t + 0.3)
        raw[2 * i] = lv * env * macro
        raw[2 * i + 1] = rv * env * macro

    # Measure unity-gain LUFS on a quick s16le render, then scale cleanly to target_lufs
    probe = array("h", (max(-32767, min(32767, round(v * 16000.0))) for v in raw))
    probe_lufs = ebur128_metrics(probe.tobytes())["lufs"]
    scale = 16000.0 * (10.0 ** ((target_lufs - probe_lufs) / 20.0))
    # Soft-clip guard only if target_lufs is extremely hot (-7 LUFS EDM master)
    peak = max(abs(v) for v in raw) * scale
    if peak > 32000.0:
        # Soft-saturate like a real loud master while preserving target loudness
        out = array(
            "h",
            (
                max(
                    -32400,
                    min(32400, round(32400.0 * math.tanh((v * scale) / 32400.0))),
                )
                for v in raw
            ),
        )
    else:
        out = array(
            "h",
            (max(-32767, min(32767, round(v * scale))) for v in raw),
        )
    return out.tobytes()


def encode_webm_opus(pcm: bytes, path: Path, bitrate: str = "140k") -> None:
    subprocess.run(
        [
            FFMPEG,
            "-y",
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
            bitrate,
            "-vbr",
            "on",
            "-frame_duration",
            "20",
            "-application",
            "audio",
            str(path),
        ],
        input=pcm,
        check=True,
    )


def extract_source_opus_packets(webm: Path) -> list[bytes]:
    proc = subprocess.Popen(
        [
            FFMPEG,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(webm),
            "-vn",
            "-c:a",
            "copy",
            "-f",
            "ogg",
            "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdout is not None
    try:
        pkts = [
            p
            for p in OggStream(proc.stdout).iter_packets()
            if not p.startswith((b"OpusHead", b"OpusTags"))
        ]
    finally:
        proc.stdout.close()
        proc.wait()
    return pkts


def decode_opus_packets(packets: list[bytes]) -> bytes:
    dec = discord.opus.Decoder()
    return b"".join(dec.decode(p, fec=False) for p in packets)


def band_energy_db(
    pcm: bytes, freqs: tuple[float, ...], sr: int = 48000
) -> dict[float, float]:
    samps = array("h")
    samps.frombytes(pcm)
    left = samps[0::2]
    start = min(len(left) // 3, max(0, len(left) - 16384))
    seg = left[start : start + 16384]
    n = len(seg)
    res: dict[float, float] = {}
    for f in freqs:
        re_s = 0.0
        im_s = 0.0
        w_const = 2.0 * math.pi * f / sr
        for i, x in enumerate(seg):
            w = 0.5 * (1.0 - math.cos(2.0 * math.pi * i / n))
            ang = w_const * i
            re_s += x * w * math.cos(ang)
            im_s += x * w * math.sin(ang)
        mag = math.hypot(re_s, im_s) / n
        res[f] = 20.0 * math.log10(max(mag, 1e-9))
    return res


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(len(ordered) * pct))
    return ordered[idx]


def bench_opus_ctls() -> None:
    print("\n=== 1. LIBOPUS ENCODER CTL VERIFICATION ===")
    for ch_bps in (64000, 96000, 128000, 256000):
        enc = discord.opus.Encoder()
        vc = SimpleNamespace(encoder=enc, channel=SimpleNamespace(bitrate=ch_bps))
        _sync_opus_signal_type(vc, music_active=True)  # type: ignore[arg-type]
        ctls = read_opus_encoder_ctls(enc)
        print(
            f"  VC {ch_bps // 1000:3d} kbps -> "
            f"bitrate={ctls['bitrate'] // 1024:3d}k "
            f"vbr={ctls['vbr']} cvbr={ctls['vbr_constraint']} "
            f"cplx={ctls['complexity']} fec={ctls['inband_fec']} "
            f"plp={ctls['packet_loss_perc']}% "
            f"bw={ctls['bandwidth']} sig={ctls['signal']}"
        )


def bench_corpus_fidelity_and_loudness() -> None:
    print(
        "\n=== 2. CROSS-TRACK LOUDNESS, BIT-EXACT PASSTHROUGH & SPECTRAL FIDELITY ==="
    )
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)

        class QuietHandler(SimpleHTTPRequestHandler):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, directory=str(td_path), **kwargs)

            def log_message(self, format, *args):
                pass

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
        port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            corpus = [
                ("quiet_acoustic", -24.0),
                ("calibrated_std", -18.3),
                ("normal_pop", -14.0),
                ("loud_edm", -7.5),
            ]
            freqs = (130.8, 1046.5, 4186.0, 12500.0, 17200.0)
            for label, target_lufs in corpus:
                src_pcm = make_music_pcm(6.0, target_lufs)
                webm = td_path / f"{label}.webm"
                encode_webm_opus(src_pcm, webm, bitrate="140k")
                src_pkts = extract_source_opus_packets(webm)
                ref_pcm = decode_opus_packets(src_pkts)
                ref_m = ebur128_metrics(ref_pcm)
                ref_b = band_energy_db(ref_pcm, freqs)

                track = Track(
                    title=label,
                    webpage_url=f"https://youtu.be/{label}",
                    stream_url=f"http://127.0.0.1:{port}/{label}.webm",
                    duration=6,
                    requester="bench",
                    acodec="opus",
                    sample_rate=48000,
                    channels=2,
                    bitrate_kbps=140.0,
                    loudness_lufs=ref_m["lufs"],
                )
                gain_db = compute_track_gain_db(track.loudness_lufs)

                t0 = time.perf_counter()
                src = build_ffmpeg_source(track)
                nb = NonBlockingAudioSource(src, max_frames=400)
                nb.wait_preroll(3, 1.0)
                preroll_ms = (time.perf_counter() - t0) * 1000.0
                # Wait for local HTTP copy before unpaced drain (AudioPlayer pulls
                # 1 frame / 20 ms; unpaced passthrough drains 300 frames in 0.3 ms).
                deadline = time.monotonic() + 3.0
                while not nb._eof and time.monotonic() < deadline:
                    time.sleep(0.005)

                enc = discord.opus.Encoder()
                vc = SimpleNamespace(
                    encoder=enc, channel=SimpleNamespace(bitrate=128000)
                )
                _sync_opus_signal_type(vc, music_active=True)  # type: ignore[arg-type]

                mixer = VoiceMixer(idle_grace_frames=0)
                mixer.set_music(nb, gain_db=gain_db)

                wire_pkts: list[bytes] = []
                while True:
                    chunk = mixer.read()
                    if not chunk:
                        break
                    if mixer.is_opus():
                        wire_pkts.append(chunk)
                    else:
                        wire_pkts.append(enc.encode(chunk, enc.SAMPLES_PER_FRAME))

                out_pcm = decode_opus_packets(wire_pkts)
                out_m = ebur128_metrics(out_pcm)
                out_b = band_energy_db(out_pcm, freqs)
                hf_gain_adj = (out_b[17200.0] - ref_b[17200.0]) - (
                    out_m["lufs"] - ref_m["lufs"]
                )
                bit_exact = wire_pkts == src_pkts
                toc = parse_opus_toc(wire_pkts[len(wire_pkts) // 2])
                times = list(mixer.read_times_ms)
                p50_r = percentile(times, 0.50)
                p99_r = percentile(times, 0.99)
                print(
                    f"  [{label:14s}] src={ref_m['lufs']:6.2f} LUFS "
                    f"(LRA {ref_m['lra']:.1f}) -> out={out_m['lufs']:6.2f} LUFS "
                    f"(LRA {out_m['lra']:.1f}, TP {out_m['true_peak_dbtp']:+.2f} dBTP) "
                    f"gain={gain_db:+.2f}dB bit_exact={bit_exact}"
                )
                print(
                    f"    preroll={preroll_ms:.1f}ms read_p50={p50_r:.4f}ms "
                    f"read_p99={p99_r:.4f}ms underruns={mixer.music_underruns} "
                    f"passthrough={mixer.opus_passthrough_frames} "
                    f"pcm={mixer.pcm_mixed_frames} "
                    f"17.2kHz_rel={hf_gain_adj:+.2f}dB "
                    f"TOC={toc['mode']}/{toc['bandwidth']}/{toc['frame_ms']}ms"
                )
        finally:
            httpd.shutdown()
            httpd.server_close()


def bench_realtime_pacing_soak() -> None:
    print("\n=== 3. REAL-TIME AUDIOPLAYER 20ms PACING & TTS DUCKING SOAK ===")
    with tempfile.TemporaryDirectory() as td:
        webm = Path(td) / "soak.webm"
        pcm = make_music_pcm(6.0, -18.0)
        encode_webm_opus(pcm, webm, bitrate="140k")
        src_pkts = extract_source_opus_packets(webm)

        class MemOpusSrc(discord.AudioSource):
            def __init__(self, pkts: list[bytes]) -> None:
                self._it = iter(pkts)

            def read(self) -> bytes:
                return next(self._it, b"")

            def is_opus(self) -> bool:
                return True

        class MemSpeechSrc(discord.AudioSource):
            def __init__(self, n_frames: int) -> None:
                # 440 Hz stereo speech-like burst
                buf = array("h", (0,)) * (960 * 2)
                for i in range(960):
                    s = round(
                        0.35 * math.sin(2.0 * math.pi * 440.0 * i / 48000.0) * 32767
                    )
                    buf[2 * i] = s
                    buf[2 * i + 1] = s
                self._frame = buf.tobytes()
                self._rem = n_frames

            def read(self) -> bytes:
                if self._rem <= 0:
                    return b""
                self._rem -= 1
                return self._frame

            def is_opus(self) -> bool:
                return False

        def run_soak(player_label: str, player_cls: type[AudioPlayer]) -> None:
            enc = discord.opus.Encoder()
            send_times: list[float] = []
            wire_pkts: list[bytes] = []
            encode_flags: list[bool] = []

            class SinkVoiceClient:
                timeout = 1.0
                channel = SimpleNamespace(bitrate=128000)

                def __init__(self) -> None:
                    self.encoder = enc
                    _sync_opus_signal_type(self, music_active=True)  # type: ignore[arg-type]

                def is_connected(self) -> bool:
                    return True

                def send_audio_packet(
                    self, data: bytes, *, encode: bool = True
                ) -> None:
                    send_times.append(time.perf_counter())
                    encode_flags.append(encode)
                    pkt = enc.encode(data, enc.SAMPLES_PER_FRAME) if encode else data
                    wire_pkts.append(pkt)

                async def ws_speak(self, *_a, **_kw) -> None:
                    pass

                ws = SimpleNamespace(speak=lambda *a, **kw: None)
                loop = SimpleNamespace(create_task=lambda *a, **kw: None)

            sink_vc = SinkVoiceClient()
            mixer = VoiceMixer(idle_grace_frames=0)
            mixer.set_encode_primer(lambda p: enc.encode(p, enc.SAMPLES_PER_FRAME))
            mixer.set_music(MemOpusSrc(src_pkts), gain_db=0.0)

            done_ev = threading.Event()
            mixer.reset_opus_flag()
            player = player_cls(mixer, sink_vc, after=lambda _e: done_ev.set())  # type: ignore[arg-type]
            player._speak = lambda *_a, **_kw: None  # type: ignore[method-assign]
            player.send_silence = lambda *_a, **_kw: None  # type: ignore[method-assign]
            player.start()

            # Inject mid-song TTS speech at 1.2s for 0.8s (40 frames)
            time.sleep(1.2)
            mixer.set_speech(MemSpeechSrc(40))
            done_ev.wait(timeout=15.0)

            deltas_ms = [
                (send_times[i] - send_times[i - 1]) * 1000.0
                for i in range(2, len(send_times))
            ]
            jitter_ms = [abs(d - 20.0) for d in deltas_ms]
            times = list(mixer.read_times_ms)
            tocs = {
                (t["mode"], t["bandwidth"], t["frame_ms"], t["stereo"])
                for t in (parse_opus_toc(p) for p in wire_pkts)
            }
            j50 = percentile(jitter_ms, 0.50)
            j95 = percentile(jitter_ms, 0.95)
            j99 = percentile(jitter_ms, 0.99)
            r50 = percentile(times, 0.50)
            r99 = percentile(times, 0.99)
            print(
                f"  [{player_label:20s}] pkts={len(wire_pkts)} "
                f"(passthrough={encode_flags.count(False)}, "
                f"encoded={encode_flags.count(True)}) "
                f"underruns={mixer.music_underruns}"
            )
            print(
                f"    20ms pacing jitter: p50={j50:.3f}ms "
                f"p95={j95:.3f}ms p99={j99:.3f}ms"
            )
            print(
                f"    VoiceMixer.read():  p50={r50:.4f}ms "
                f"p99={r99:.4f}ms max={mixer.max_read_ms:.4f}ms"
            )
            print(f"    Emitted Opus TOC:   {sorted(tocs)}")

        for label, cls in (
            ("Stock AudioPlayer", AudioPlayer),
            ("PrecisionAudioPlayer", PrecisionAudioPlayer),
        ):
            run_soak(label, cls)


def bench_live_youtube() -> None:
    print("\n=== 4. LIVE YOUTUBE TTFA BENCHMARK (SUBPROCESS vs IN-PROCESS) ===")
    url = "https://www.youtube.com/watch?v=aqz-KE-bpKQ"
    query = "Big Buck Bunny 60fps 4K Official Blender"

    async def run() -> None:
        # Baseline: legacy CLI subprocess for URL
        t0 = time.perf_counter()
        await _run_ytdlp(
            [
                "--no-playlist",
                "--no-warnings",
                "--ignore-config",
                "-f",
                "bestaudio[acodec=opus]/bestaudio/best",
                "--dump-single-json",
                "--",
                url,
            ]
        )
        legacy_url_ms = (time.perf_counter() - t0) * 1000.0

        # New in-process: cold URL, warm URL, cold query, warm query
        tr_url_cold = await extract_track(url, "bench")
        tr_url_warm = await extract_track(url, "bench")
        tr_q_cold = await extract_track(query, "bench")
        tr_q_warm = await extract_track(query, "bench")

        # Measure OpusCopyAudioSource preroll (first 3 frames)
        t0 = time.perf_counter()
        src = build_ffmpeg_source(tr_url_warm)
        nb = NonBlockingAudioSource(src)
        buffered = nb.wait_preroll(3, 2.0)
        first_ms = (
            (nb.first_frame_at - t0) * 1000.0 if nb.first_frame_at is not None else 0.0
        )
        preroll_ms = (time.perf_counter() - t0) * 1000.0
        nb.cleanup()

        u_cold = tr_url_cold.timing.total_ms if tr_url_cold.timing else 0.0
        u_warm = tr_url_warm.timing.total_ms if tr_url_warm.timing else 0.0
        qc_tot = tr_q_cold.timing.total_ms if tr_q_cold.timing else 0.0
        qc_s = tr_q_cold.timing.search_ms if tr_q_cold.timing else 0.0
        qc_e = tr_q_cold.timing.extract_ms if tr_q_cold.timing else 0.0
        qw_tot = tr_q_warm.timing.total_ms if tr_q_warm.timing else 0.0
        qw_s = tr_q_warm.timing.search_ms if tr_q_warm.timing else 0.0
        qw_e = tr_q_warm.timing.extract_ms if tr_q_warm.timing else 0.0
        gain_u = compute_track_gain_db(tr_url_cold.loudness_lufs)

        print(f"  Legacy CLI subprocess URL:     {legacy_url_ms:7.1f} ms")
        print(
            f"  New in-process URL (cold):     {u_cold:7.1f} ms "
            f"(lufs={tr_url_cold.loudness_lufs}, gain={gain_u:+.2f}dB, "
            f"passthrough={tr_url_cold.can_opus_passthrough})"
        )
        print(f"  New in-process URL (warm):     {u_warm:7.1f} ms")
        print(
            f"  New in-process query (cold):   {qc_tot:7.1f} ms "
            f"(search={qc_s:.1f}ms + extract={qc_e:.1f}ms)"
        )
        print(
            f"  New in-process query (warm):   {qw_tot:7.1f} ms "
            f"(search={qw_s:.1f}ms + extract={qw_e:.1f}ms)"
        )
        print(
            f"  OpusCopyAudioSource live CDN:  first_frame={first_ms:.1f}ms "
            f"3-frame_preroll={preroll_ms:.1f}ms buffered={buffered} "
            f"cls={type(src).__name__}"
        )

    asyncio.run(run())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Also benchmark live YouTube extraction and CDN stream startup.",
    )
    args = parser.parse_args()
    bench_opus_ctls()
    bench_corpus_fidelity_and_loudness()
    bench_realtime_pacing_soak()
    if args.live:
        bench_live_youtube()


if __name__ == "__main__":
    main()
