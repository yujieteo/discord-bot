from __future__ import annotations

import asyncio
import base64
import io
import math
import subprocess
import sys
import wave
from array import array
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from friendbot import autotune, karaoke_dsp, kokoro_audio, midi_score
from friendbot.karaoke_dsp import F0Contour, LyricLine
from friendbot.midi_score import ScoreSegment
from friendbot.personas import Voice

FRAME_SECONDS = 0.02
FRAME_BYTES = kokoro_audio.VOICE_FRAME_BYTES


class WavSynthesizer(Protocol):
    async def start(self) -> None: ...

    async def request_wav(
        self, text: str, voice: str, speed: float, *, lang: str | None = None
    ) -> dict[str, object]: ...


class GeminiKaraokeSynthesizer(Protocol):
    def available(self) -> bool: ...

    async def synthesize_karaoke_phrase_pcm(
        self,
        lyrics: str,
        voice: Voice,
        *,
        reference_wav: bytes = b"",
        target_duration_sec: float = 3.0,
        style: str = "",
    ) -> tuple[bytes, int, str]: ...


class SoulXKaraokeSynthesizer(Protocol):
    def available(self) -> bool: ...

    async def synthesize_score_wav(
        self,
        segments: Sequence[ScoreSegment | dict[str, object]],
        *,
        voice: str = "en",
        control: str = "score",
        auto_shift: bool = False,
        pitch_shift: int = 0,
        octave_lock: bool = False,
        n_steps: int | None = None,
        cfg: float = 3.0,
    ) -> tuple[bytes, dict[str, object]]: ...


@dataclass(frozen=True)
class KaraokePhrase:
    phrase_index: int
    start_sec: float
    end_sec: float
    lines: tuple[LyricLine, ...]

    @property
    def text(self) -> str:
        return " / ".join(ln.text for ln in self.lines)

    @property
    def spoken_text(self) -> str:
        return ", ".join(ln.text for ln in self.lines)


@dataclass(frozen=True)
class RenderedKaraokeLine:
    line_index: int
    start_frame: int
    start_sec: float
    end_sec: float
    pcm48_stereo: bytes
    text: str

    @property
    def frame_count(self) -> int:
        return len(self.pcm48_stereo) // FRAME_BYTES


def group_lyric_phrases(
    lines: Sequence[LyricLine],
    *,
    max_gap_sec: float = 0.75,
    max_phrase_sec: float = 7.5,
    max_lines: int = 2,
) -> tuple[KaraokePhrase, ...]:
    """Group tight consecutive lyric lines into musical phrases for natural cadence."""
    if not lines:
        return ()
    phrases: list[KaraokePhrase] = []
    buf: list[LyricLine] = [lines[0]]
    for ln in lines[1:]:
        gap = ln.start_sec - buf[-1].end_sec
        combined_dur = ln.end_sec - buf[0].start_sec
        if (
            len(buf) < max_lines
            and gap <= max_gap_sec
            and combined_dur <= max_phrase_sec
        ):
            buf.append(ln)
        else:
            phrases.append(
                KaraokePhrase(
                    phrase_index=len(phrases),
                    start_sec=buf[0].start_sec,
                    end_sec=buf[-1].end_sec,
                    lines=tuple(buf),
                )
            )
            buf = [ln]
    phrases.append(
        KaraokePhrase(
            phrase_index=len(phrases),
            start_sec=buf[0].start_sec,
            end_sec=buf[-1].end_sec,
            lines=tuple(buf),
        )
    )
    return tuple(phrases)


def slice_wav_segment(
    wav_bytes: bytes,
    start_sec: float,
    end_sec: float,
    *,
    pad_sec: float = 0.0,
) -> bytes:
    """Slice ``[start_sec - pad_sec, end_sec + pad_sec]`` from a mono/stereo WAV."""
    if not wav_bytes or end_sec <= start_sec:
        return b""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        rate = wf.getframerate()
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    if rate <= 0 or n_frames == 0:
        return b""
    f0 = max(0, round((start_sec - pad_sec) * rate))
    f1 = min(n_frames, max(f0 + 1, round((end_sec + pad_sec) * rate)))
    frame_stride = channels * width
    sliced = raw[f0 * frame_stride : f1 * frame_stride]
    out = io.BytesIO()
    with wave.open(out, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(width)
        wf.setframerate(rate)
        wf.writeframes(sliced)
    return out.getvalue()


def _pcm16_bytes_to_floats(raw: bytes) -> list[float]:
    if not raw:
        return []
    usable = len(raw) - (len(raw) % 2)
    samps = array("h")
    samps.frombytes(raw[:usable])
    if sys.byteorder != "little":
        samps.byteswap()
    scale = 1.0 / 32768.0
    return [v * scale for v in samps]


def _floats_to_wav_mono(samples: Sequence[float], rate: int) -> bytes:
    pcm16 = array(
        "h",
        (max(-32768, min(32767, round(v * 32767.0))) for v in samples),
    )
    if sys.byteorder != "little":
        pcm16.byteswap()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _formant_rms_envelope(
    samples: Sequence[float], rate: int, *, hop_sec: float = 0.012
) -> tuple[list[float], int]:
    """Compute normalized vocal-formant-band (>=260 Hz) RMS energy envelope."""
    hop = max(16, round(rate * hop_sec))
    win = max(64, round(rate * 0.024))
    if len(samples) < win:
        return [0.0], hop
    hp = karaoke_dsp._biquad_highpass(samples, rate, 260.0)
    env: list[float] = []
    for s0 in range(0, len(hp) - win + 1, hop):
        seg = hp[s0 : s0 + win]
        env.append(math.sqrt(sum(v * v for v in seg) / win))
    if not env:
        return [0.0], hop
    ordered = sorted(env)
    p95 = ordered[int(0.95 * (len(ordered) - 1))]
    scale = max(1e-4, p95)
    return [min(1.5, v / scale) for v in env], hop


def _trim_silence(
    samples: list[float], rate: int, *, pad_sec: float = 0.015
) -> list[float]:
    """Strip leading and trailing dead silence while keeping a tiny natural breath."""
    if not samples:
        return []
    env, hop = _formant_rms_envelope(samples, rate)
    peak = max(env) if env else 0.0
    if peak < 1e-4:
        return samples
    gate = max(0.06, peak * 0.08)
    first_i = next((i for i, v in enumerate(env) if v >= gate), 0)
    last_i = next(
        (i for i in range(len(env) - 1, -1, -1) if env[i] >= gate),
        len(env) - 1,
    )
    pad = round(pad_sec * rate)
    s0 = max(0, first_i * hop - pad)
    s1 = min(len(samples), (last_i + 1) * hop + pad)
    return samples[s0:s1] if s1 > s0 else samples


def _dtw_warp_path(ref_env: Sequence[float], src_env: Sequence[float]) -> list[float]:
    """Sakoe-Chiba constrained DTW mapping each reference frame i -> source frame j."""
    m = len(ref_env)
    n = len(src_env)
    if m <= 1 or n <= 1:
        return [0.0] * max(1, m)

    band = max(10, int(0.38 * max(m, n)))
    inf = 1e18
    dp = [[inf] * n for _ in range(m)]
    bp = [[0] * n for _ in range(m)]  # 0=diag, 1=up (ref adv), 2=left (src adv)
    dp[0][0] = abs(ref_env[0] - src_env[0])

    ratio = (n - 1) / float(max(1, m - 1))
    for i in range(m):
        center = round(i * ratio)
        j_lo = max(0, center - band)
        j_hi = min(n - 1, center + band)
        for j in range(j_lo, j_hi + 1):
            if i == 0 and j == 0:
                continue
            cost = abs(ref_env[i] - src_env[j])
            best = inf
            move = 0
            if i > 0 and j > 0 and dp[i - 1][j - 1] < best:
                best = dp[i - 1][j - 1]
                move = 0
            if i > 0 and dp[i - 1][j] + 0.035 < best:
                best = dp[i - 1][j] + 0.035
                move = 1
            if j > 0 and dp[i][j - 1] + 0.035 < best:
                best = dp[i][j - 1] + 0.035
                move = 2
            dp[i][j] = best + cost
            bp[i][j] = move

    # Backtrack from (m-1, n-1) to (0, 0)
    buckets: list[list[int]] = [[] for _ in range(m)]
    i, j = m - 1, n - 1
    while i > 0 or j > 0:
        buckets[i].append(j)
        move = bp[i][j]
        if move == 0 and i > 0 and j > 0:
            i -= 1
            j -= 1
        elif move == 1 and i > 0:
            i -= 1
        elif j > 0:
            j -= 1
        elif i > 0:
            i -= 1
    buckets[0].append(0)

    raw_map = [
        (sum(b) / len(b)) if b else (idx * ratio) for idx, b in enumerate(buckets)
    ]

    # Smooth with 5-frame moving average while enforcing strict monotonicity
    smoothed: list[float] = []
    for idx in range(m):
        lo = max(0, idx - 2)
        hi = min(m, idx + 3)
        val = sum(raw_map[lo:hi]) / (hi - lo)
        if smoothed and val < smoothed[-1]:
            val = smoothed[-1]
        smoothed.append(min(float(n - 1), max(0.0, val)))
    return smoothed


def _wsola_nonuniform_warp(
    src: Sequence[float],
    rate: int,
    out_len: int,
    ref_to_src_samples: Sequence[float],
    ref_hop: int,
) -> list[float]:
    """Phase-coherent correlation-aligned WSOLA along a monotonic DTW warp path.

    Preserves natural singing pitch, vibrato, and timbre while aligning syllable
    and phrase cadence directly onto the reference song timeline.
    """
    n_src = len(src)
    if out_len <= 0:
        return []
    if n_src == 0:
        return [0.0] * out_len
    if n_src == out_len and len(ref_to_src_samples) <= 1:
        return list(src)

    win = max(128, min(round(rate * 0.028), n_src, out_len))
    hop = max(32, win // 2)
    search_rad = max(16, round(rate * 0.006))
    hann = [0.5 * (1.0 - math.cos(2.0 * math.pi * k / win)) for k in range(win)]

    def _mapped_src(out_sample: int) -> int:
        if not ref_to_src_samples or ref_hop <= 0:
            return round(out_sample * (n_src / float(max(1, out_len))))
        pos = out_sample / float(ref_hop)
        lo = max(0, min(len(ref_to_src_samples) - 1, int(pos)))
        hi = min(len(ref_to_src_samples) - 1, lo + 1)
        frac = pos - lo
        val = ref_to_src_samples[lo] + frac * (
            ref_to_src_samples[hi] - ref_to_src_samples[lo]
        )
        return max(0, min(max(0, n_src - win), round(val)))

    out = [0.0] * out_len
    norm = [0.0] * out_len

    # Seed first grain at sample 0
    prev_src = _mapped_src(0)
    for k in range(win):
        if k < out_len and prev_src + k < n_src:
            w = hann[k]
            out[k] += src[prev_src + k] * w
            norm[k] += w

    out_pos = hop
    while out_pos < out_len:
        ideal = _mapped_src(out_pos)
        nat = prev_src + hop
        best_src = ideal
        # Search +/- 6 ms around ideal source position for phase continuity
        if nat + hop <= n_src:
            ref_overlap = src[nat : nat + hop]
            ref_energy = sum(v * v for v in ref_overlap)
            if ref_energy > 1e-7:
                lo_s = max(0, ideal - search_rad)
                hi_s = min(max(0, n_src - win), ideal + search_rad)
                best_corr = -1e9
                # Stride 2 samples for fast, accurate phase alignment
                for cand in range(lo_s, hi_s + 1, 2):
                    dot = 0.0
                    c_e = 0.0
                    for k in range(0, hop, 2):
                        a = ref_overlap[k]
                        b = src[cand + k]
                        dot += a * b
                        c_e += b * b
                    denom = math.sqrt(ref_energy * c_e) if c_e > 1e-9 else 0.0
                    score = dot / denom if denom > 1e-9 else 0.0
                    if score > best_corr:
                        best_corr = score
                        best_src = cand

        for k in range(win):
            dst_i = out_pos + k
            src_i = best_src + k
            if dst_i < out_len and src_i < n_src:
                w = hann[k]
                out[dst_i] += src[src_i] * w
                norm[dst_i] += w
        prev_src = best_src
        out_pos += hop

    for i in range(out_len):
        if norm[i] > 1e-4:
            out[i] /= norm[i]
    return out


def _atempo_stretch_ffmpeg(
    samples: Sequence[float],
    rate: int,
    tempo: float,
    *,
    ffmpeg: str | None = None,
) -> list[float]:
    """Studio-clean pitch-preserving time-scale modification via ffmpeg atempo."""
    if not samples or abs(tempo - 1.0) < 0.03:
        return list(samples)
    # Chain atempo filters to stay within ffmpeg's clean [0.5, 2.0] per-stage window
    rem = max(0.5, min(2.2, tempo))
    stages: list[str] = []
    while rem > 2.0:
        stages.append("atempo=2.0")
        rem /= 2.0
    while rem < 0.5:
        stages.append("atempo=0.5")
        rem /= 0.5
    stages.append(f"atempo={rem:.6f}")
    af = ",".join(stages)

    pcm16 = array(
        "h",
        (max(-32768, min(32767, round(v * 32767.0))) for v in samples),
    )
    if sys.byteorder != "little":
        pcm16.byteswap()
    binary = ffmpeg or karaoke_dsp.FFMPEG_BIN
    proc = subprocess.run(
        [
            binary,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "s16le",
            "-ar",
            str(rate),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-af",
            af,
            "-f",
            "s16le",
            "-ar",
            str(rate),
            "-ac",
            "1",
            "pipe:1",
        ],
        input=pcm16.tobytes(),
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        return list(samples)
    return _pcm16_bytes_to_floats(proc.stdout)


def lock_sung_cadence_to_reference(
    sung_pcm: bytes,
    sung_rate: int,
    reference_wav: bytes,
    phrase: KaraokePhrase,
    *,
    clean_vocal_stem: bool = False,
) -> RenderedKaraokeLine:
    """Lock Gemini's natural singing onto exact phrase timing without distortion.

    Strips leading/trailing silence, caps runaway repeats, and applies studio-clean
    pitch-preserving ``ffmpeg atempo`` so Gemini's natural singing timbre, vibrato,
    and melody stay crisp (never warped onto background drum hits or synth riffs).
    """
    start_frame = max(0, math.floor(phrase.start_sec / FRAME_SECONDS))
    origin_sec = start_frame * FRAME_SECONDS
    sub_offset_sec = max(0.0, phrase.start_sec - origin_sec)
    phrase_dur = max(0.16, phrase.end_sec - phrase.start_sec)
    total_dur = sub_offset_sec + phrase_dur + 0.02

    sung_samples = autotune._dc_block(_pcm16_bytes_to_floats(sung_pcm), sung_rate)
    trimmed = _trim_silence(sung_samples, sung_rate)
    target_phrase_samples = max(1, round(phrase_dur * sung_rate))

    if not trimmed:
        warped_phrase = [0.0] * target_phrase_samples
    elif clean_vocal_stem and reference_wav:
        src_env, src_hop = _formant_rms_envelope(trimmed, sung_rate)
        ref_samples, ref_rate = karaoke_dsp._decode_mono_floats(reference_wav)
        ref_env, _ = _formant_rms_envelope(ref_samples, ref_rate)
        dtw_frames = _dtw_warp_path(ref_env, src_env)
        ref_to_src_samples = [j * src_hop for j in dtw_frames]
        ref_hop_in_out = max(
            1, round(target_phrase_samples / float(max(1, len(ref_to_src_samples))))
        )
        warped_phrase = _wsola_nonuniform_warp(
            trimmed,
            sung_rate,
            target_phrase_samples,
            ref_to_src_samples,
            ref_hop_in_out,
        )
    else:
        # Guard against runaway extra chorus lines before applying clean atempo.
        # Avoid over-stretching natural shorter phrases into sluggish slow-mo:
        # leave natural breathing space at the end when Gemini finishes cleanly.
        max_trimmed = round(target_phrase_samples * 1.60)
        if len(trimmed) > max_trimmed:
            trimmed = trimmed[:max_trimmed]
            autotune._apply_edge_fades(trimmed, max(64, round(sung_rate * 0.035)))
        tempo = len(trimmed) / float(max(1, target_phrase_samples))
        if tempo > 1.03:
            # Slightly faster to fit phrase window cleanly without overlapping next line
            stretched = _atempo_stretch_ffmpeg(trimmed, sung_rate, min(1.60, tempo))
        elif tempo < 0.72:
            # Gently slow down only if markedly too fast, never dragging past 0.80x
            stretched = _atempo_stretch_ffmpeg(trimmed, sung_rate, max(0.80, tempo))
        else:
            # Already in natural musical pocket (0.72x..1.03x) — keep 100% pristine!
            stretched = list(trimmed)
        if len(stretched) > target_phrase_samples:
            warped_phrase = stretched[:target_phrase_samples]
        elif len(stretched) < target_phrase_samples:
            warped_phrase = stretched + [0.0] * (target_phrase_samples - len(stretched))
        else:
            warped_phrase = stretched

    # Embed exact sub-20 ms onset offset with smooth 10 ms edge fades
    total_samples = max(1, round(total_dur * sung_rate))
    sub_offset_samples = round(sub_offset_sec * sung_rate)
    fade = max(16, round(sung_rate * 0.010))
    autotune._apply_edge_fades(warped_phrase, fade)
    out = [0.0] * total_samples
    for idx, val in enumerate(warped_phrase):
        dst = sub_offset_samples + idx
        if dst < total_samples:
            out[dst] = val

    wav_out = _floats_to_wav_mono(out, sung_rate)
    pcm48 = _pad_to_frame_boundary(kokoro_audio.to_voice_pcm(wav_out))
    return RenderedKaraokeLine(
        line_index=phrase.phrase_index,
        start_frame=start_frame,
        start_sec=phrase.start_sec,
        end_sec=phrase.end_sec,
        pcm48_stereo=pcm48,
        text=phrase.text,
    )


async def synthesize_karaoke_phrase_soulx(
    singer: SoulXKaraokeSynthesizer,
    phrase: KaraokePhrase,
    f0: F0Contour,
    rosvot_notes: Sequence[tuple[float, float, int]],
    *,
    voice_key: str = "en",
    language: str = "",
    pitch_shift: int = 0,
    octave_lock: bool = True,
) -> RenderedKaraokeLine | None:
    """Synthesize a karaoke phrase via SoulX-Singer MIDI score with ZERO atempo warping.

    Maps canonical aligned lyrics onto ROSVOT/RMVPE MIDI notes, enforces
    integer-octave-only harmonic key lock (`auto_shift=False`), and rebases the
    rendered 24 kHz WAV onto exact 20 ms `VoiceMixer` frames.
    """
    lyric_tuples: list[tuple[str, float, float, list[tuple[str, float, float]]]] = []
    all_text_parts: list[str] = []
    for ln in phrase.lines:
        all_text_parts.append(ln.text)
        if ln.words:
            words = [(w.text, w.start_sec, w.end_sec) for w in ln.words]
        else:
            toks = ln.text.split()
            if not toks:
                continue
            step = max(0.05, (ln.end_sec - ln.start_sec) / len(toks))
            words = [
                (t, ln.start_sec + k * step, ln.start_sec + (k + 1) * step)
                for k, t in enumerate(toks)
            ]
        lyric_tuples.append((ln.text, ln.start_sec, ln.end_sec, words))
    if not lyric_tuples:
        return None

    lang = midi_score.detect_score_language(" ".join(all_text_parts), language)
    effective_notes = list(rosvot_notes)
    if not effective_notes and f0.hz and f0.hop_sec > 0.0:
        # Derive quantized MIDI notes directly from F0 contour when ROSVOT is absent
        cur_p = 0
        s_i = 0
        for i, hz in enumerate(f0.hz):
            p = round(69.0 + 12.0 * math.log2(hz / 440.0)) if hz >= 70.0 else 0
            if p != cur_p:
                if cur_p > 0 and (i - s_i) * f0.hop_sec >= 0.05:
                    effective_notes.append((s_i * f0.hop_sec, i * f0.hop_sec, cur_p))
                cur_p = p
                s_i = i
        if cur_p > 0 and (len(f0.hz) - s_i) * f0.hop_sec >= 0.05:
            effective_notes.append((s_i * f0.hop_sec, len(f0.hz) * f0.hop_sec, cur_p))

    segs = midi_score.segments_from_rosvot_and_lyrics(
        effective_notes,
        lyric_tuples,
        language=lang,
        max_segment_sec=28.0,
    )
    if not segs:
        return None

    seg = segs[0]
    start_frame = max(0, math.floor(seg.start_ms / 20.0))
    origin_ms = start_frame * 20
    rebased = ScoreSegment(
        index=f"kar_p{phrase.phrase_index}",
        language=seg.language,
        start_ms=max(0, seg.start_ms - origin_ms),
        end_ms=max(20, seg.end_ms - origin_ms),
        notes=seg.notes,
    )
    wav_bytes, _meta = await singer.synthesize_score_wav(
        [rebased],
        voice=voice_key,
        control="score",
        auto_shift=False,
        pitch_shift=pitch_shift,
        octave_lock=octave_lock and pitch_shift == 0,
    )
    pcm48 = await asyncio.to_thread(
        lambda data: _pad_to_frame_boundary(kokoro_audio.to_voice_pcm(data)),
        wav_bytes,
    )
    return RenderedKaraokeLine(
        line_index=phrase.phrase_index,
        start_frame=start_frame,
        start_sec=origin_ms / 1000.0,
        end_sec=seg.end_ms / 1000.0,
        pcm48_stereo=pcm48,
        text=phrase.text,
    )


async def synthesize_karaoke_phrase_gemini(
    gemini: GeminiKaraokeSynthesizer,
    phrase: KaraokePhrase,
    vocal_stem_wav: bytes,
    voice: Voice,
    *,
    style: str = "",
) -> RenderedKaraokeLine:
    """Synthesize a full musical phrase with Gemini 4 Live + DTW/WSOLA cadence lock."""
    ref_slice = await asyncio.to_thread(
        slice_wav_segment,
        vocal_stem_wav,
        phrase.start_sec,
        phrase.end_sec,
        pad_sec=0.05,
    )
    target_dur = max(0.35, phrase.end_sec - phrase.start_sec)
    raw_pcm, rate, _transcript = await gemini.synthesize_karaoke_phrase_pcm(
        phrase.spoken_text,
        voice,
        reference_wav=ref_slice,
        target_duration_sec=target_dur,
        style=style,
    )
    return await asyncio.to_thread(
        lock_sung_cadence_to_reference,
        raw_pcm,
        rate,
        ref_slice,
        phrase,
    )


def _sample_contour_from_origin(
    contour: F0Contour, origin_sec: float, duration_sec: float
) -> tuple[list[float], float]:
    hop = contour.hop_sec if contour.hop_sec > 0.0 else 0.012
    n_hops = max(1, math.ceil(duration_sec / hop) + 1)
    sampled = [contour.hz_at(origin_sec + i * hop) for i in range(n_hops)]
    return sampled, hop


def _pad_to_frame_boundary(pcm48: bytes) -> bytes:
    rem = len(pcm48) % FRAME_BYTES
    if rem == 0:
        return pcm48
    return pcm48 + b"\x00" * (FRAME_BYTES - rem)


def render_karaoke_line_from_wav(
    spoken_wav: bytes,
    line: LyricLine,
    contour: F0Contour,
    *,
    line_index: int = 0,
    reverb: float = 0.12,
    glide_ms: float = 18.0,
) -> RenderedKaraokeLine:
    """Offline fallback: warp & pitch-lock a spoken WAV onto exact 48 kHz frames."""
    start_frame = max(0, math.floor(line.start_sec / FRAME_SECONDS))
    origin_sec = start_frame * FRAME_SECONDS
    clip_dur = max(0.12, (line.end_sec - origin_sec) + 0.02)

    if line.words:
        words = [w.text for w in line.words]
        rel_spans = [
            (
                max(0.0, w.start_sec - origin_sec),
                max(0.04, w.end_sec - origin_sec),
            )
            for w in line.words
        ]
    else:
        tokens = line.text.split()
        words = tokens or [line.text]
        rel_spans = [
            (
                max(0.0, line.start_sec - origin_sec),
                max(0.08, line.end_sec - origin_sec),
            )
        ] * len(words)

    sampled_f0, hop_sec = _sample_contour_from_origin(contour, origin_sec, clip_dur)
    warped_wav = autotune.warp_and_pitch_wav(
        spoken_wav,
        words,
        rel_spans,
        sampled_f0,
        hop_sec,
        clip_dur,
        reverb=reverb,
        glide_ms=glide_ms,
    )
    pcm48 = _pad_to_frame_boundary(kokoro_audio.to_voice_pcm(warped_wav))
    return RenderedKaraokeLine(
        line_index=line_index,
        start_frame=start_frame,
        start_sec=line.start_sec,
        end_sec=line.end_sec,
        pcm48_stereo=pcm48,
        text=line.text,
    )


async def synthesize_karaoke_line(
    worker: WavSynthesizer,
    line: LyricLine,
    contour: F0Contour,
    voice: Voice,
    *,
    line_index: int = 0,
    lang: str | None = None,
    reverb: float = 0.12,
) -> RenderedKaraokeLine:
    """Offline Kokoro fallback when Gemini Live is unavailable or --local is passed."""
    from friendbot.kokoro import resolve_voice_and_lang

    await worker.start()
    resolved_voice, resolved_lang = resolve_voice_and_lang(line.text, voice, lang)
    sing_speed = max(0.5, min(2.0, resolved_voice.speed * 0.90))
    data = await worker.request_wav(
        line.text, resolved_voice.name, sing_speed, lang=resolved_lang
    )
    wav_b64 = str(data["wav_base64"])
    spoken_wav = base64.b64decode(wav_b64, validate=True)
    return await asyncio.to_thread(
        render_karaoke_line_from_wav,
        spoken_wav,
        line,
        contour,
        line_index=line_index,
        reverb=reverb,
    )
