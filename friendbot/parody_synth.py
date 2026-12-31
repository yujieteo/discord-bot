"""Polyphonic backing synthesizer, vocal-pocket mixer, and BS.1770 masterer."""

from __future__ import annotations

import math
import random
import struct
import sys
from array import array
from collections.abc import Sequence

from friendbot import autotune, fast, kokoro_audio
from friendbot.parody_catalog import ParodySong

SYNTH_RATE = 24000
CONTOUR_HOP_SEC = 0.012
VOCAL_REVERB = 0.14
VOCAL_GLIDE_MS = 16.0
PARODY_TARGET_LUFS = -14.0
PARODY_BACKING_GAIN = 0.44
PARODY_BACKING_POCKET_GAIN = 0.27
PARODY_VOCAL_GAIN = 0.92
PARODY_INSTRUMENTAL_ONLY_GAIN = 0.85

_LUT_SIZE = 4096
_LUT_MASK = _LUT_SIZE - 1
_SINE_LUT: tuple[float, ...] = tuple(
    math.sin(2.0 * math.pi * i / _LUT_SIZE) for i in range(_LUT_SIZE)
)
_SINE_LUT_F32: array[float] = array("f", _SINE_LUT)

_BACKING_CACHE: dict[str, tuple[Sequence[float], Sequence[float]]] = {}
_PERC_CACHE: dict[tuple[str, int, float, int], list[float]] = {}
_PERC_F32_CACHE: dict[tuple[str, int, float, int], array[float]] = {}


def _synth_harmonic(
    kind: str,
    midi: int,
    seconds: float,
    rate: int,
    amp: float,
    *,
    att_sec: float,
    att_div: int,
    rel_sec: float,
    decay_k: float,
    c2: float,
    d2: float = 0.0,
    c3: float = 0.0,
    d3: float = 0.0,
) -> list[float]:
    n = max(1, round(seconds * rate))
    freq = autotune.midi_to_hz(midi)
    native = fast.synth_note(kind, _SINE_LUT_F32, n, rate, freq, seconds, amp)
    if native is not None:
        return native
    step1 = freq * _LUT_SIZE / rate
    step2, step3 = step1 * 2.0, step1 * 3.0
    att = max(1, min(n // att_div, round(rate * att_sec)))
    rel = max(1, min(n // 3, round(rate * rel_sec)))
    lut, mask = _SINE_LUT, _LUT_MASK
    out = [0.0] * n
    p1 = p2 = p3 = 0.0
    for i in range(n):
        t = i / rate
        env = math.exp(-decay_k * t)
        if i < att:
            env *= i / att
        elif i >= n - rel:
            env *= (n - i) / rel
        s = lut[int(p1) & mask] + c2 * lut[int(p2) & mask] * (
            math.exp(-d2 * t) if d2 else 1.0
        )
        if c3:
            s += c3 * lut[int(p3) & mask] * math.exp(-d3 * t)
        out[i] = s * amp * env
        p1 += step1
        p2 += step2
        p3 += step3
    return out


def _synth_epiano_note(midi: int, seconds: float, rate: int, amp: float) -> list[float]:
    """Warm electric-piano / Rhodes-like harmonic tone with smooth ADSR."""
    return _synth_harmonic(
        "epiano",
        midi,
        seconds,
        rate,
        amp,
        att_sec=0.012,
        att_div=8,
        rel_sec=0.08,
        decay_k=2.4 / max(0.25, seconds),
        c2=0.34,
        d2=5.0,
        c3=0.12,
        d3=9.0,
    )


def _synth_bass_note(midi: int, seconds: float, rate: int, amp: float) -> list[float]:
    """Warm punchy upright/electric bass note."""
    return _synth_harmonic(
        "bass",
        midi,
        seconds,
        rate,
        amp,
        att_sec=0.008,
        att_div=8,
        rel_sec=0.045,
        decay_k=2.8,
        c2=0.28,
        d2=6.0,
    )


def _synth_bell_guide(midi: int, seconds: float, rate: int, amp: float) -> list[float]:
    """Soft bell/marimba melody guide that supports the vocal on key."""
    return _synth_harmonic(
        "bell",
        midi,
        seconds,
        rate,
        amp,
        att_sec=0.006,
        att_div=10,
        rel_sec=0.05,
        decay_k=4.2,
        c2=0.18,
    )


def _perc_f32(key: tuple[str, int, float, int], raw: list[float]) -> array[float]:
    cached = _PERC_F32_CACHE.get(key)
    if cached is not None:
        return cached
    arr = array("f", raw)
    _PERC_F32_CACHE[key] = arr
    return arr


def _synth_kick(rate: int, amp: float) -> list[float]:
    key = ("kick", rate, amp, 0)
    cached = _PERC_CACHE.get(key)
    if cached is not None:
        return cached
    n = max(1, round(rate * 0.14))
    out = [0.0] * n
    phase = 0.0
    lut, mask = _SINE_LUT, _LUT_MASK
    for i in range(n):
        t = i / rate
        freq = 54.0 + 96.0 * math.exp(-28.0 * t)
        env = math.exp(-18.0 * t)
        if i < 48:
            env *= i / 48.0
        out[i] = lut[int(phase) & mask] * amp * env
        phase += freq * _LUT_SIZE / rate
    _PERC_CACHE[key] = out
    return out


def _synth_snare(rate: int, amp: float, *, seed: int = 17) -> list[float]:
    key = ("snare", rate, amp, seed)
    cached = _PERC_CACHE.get(key)
    if cached is not None:
        return cached
    rng = random.Random(seed)
    n = max(1, round(rate * 0.11))
    out = [0.0] * n
    phase = 0.0
    lut, mask = _SINE_LUT, _LUT_MASK
    tone_step = 190.0 * _LUT_SIZE / rate
    prev = 0.0
    for i in range(n):
        t = i / rate
        noise = rng.random() * 2.0 - 1.0
        hp = noise - 0.65 * prev
        prev = noise
        body = lut[int(phase) & mask] * math.exp(-32.0 * t)
        phase += tone_step
        env = math.exp(-24.0 * t)
        out[i] = (0.65 * hp * env + 0.35 * body) * amp
    _PERC_CACHE[key] = out
    return out


def _synth_hat(rate: int, amp: float, *, seed: int = 29) -> list[float]:
    key = ("hat", rate, amp, seed)
    cached = _PERC_CACHE.get(key)
    if cached is not None:
        return cached
    rng = random.Random(seed)
    n = max(1, round(rate * 0.04))
    out = [0.0] * n
    prev = 0.0
    for i in range(n):
        t = i / rate
        noise = rng.random() * 2.0 - 1.0
        hp = noise - 0.85 * prev
        prev = noise
        out[i] = hp * amp * math.exp(-75.0 * t)
    _PERC_CACHE[key] = out
    return out


def _mix_into(
    left: list[float] | array[float],
    right: list[float] | array[float],
    buf: Sequence[float],
    offset: int,
    *,
    pan: float = 0.0,
    gain: float = 1.0,
) -> None:
    """Overlap-add a mono buffer into stereo float buffers with constant-power pan."""
    n_total = len(left)
    if offset >= n_total or not buf:
        return
    theta = (max(-1.0, min(1.0, pan)) + 1.0) * (math.pi * 0.25)
    gl = math.cos(theta) * gain
    gr = math.sin(theta) * gain
    if (
        isinstance(left, array)
        and isinstance(right, array)
        and isinstance(buf, array)
        and left.typecode == "f"
        and right.typecode == "f"
        and buf.typecode == "f"
        and fast.mix_into_stereo(left, right, buf, offset, gl, gr)
    ):
        return
    start = max(0, offset)
    end = min(n_total, offset + len(buf))
    src_shift = start - offset
    for idx in range(start, end):
        v = buf[idx - start + src_shift]
        left[idx] += v * gl
        right[idx] += v * gr


class _BackingBuilder:
    def __init__(self, song: ParodySong, rate: int) -> None:
        self.song = song
        self.rate = rate
        self.spb = song.sec_per_beat
        self.total_samples = max(1, round(song.duration_sec * rate))
        self.use_fast = fast.is_available()
        self.left: list[float] | array[float] = (
            array("f", [0.0]) * self.total_samples
            if self.use_fast
            else [0.0] * self.total_samples
        )
        self.right: list[float] | array[float] = (
            array("f", [0.0]) * self.total_samples
            if self.use_fast
            else [0.0] * self.total_samples
        )
        self._note_cache: dict[tuple[str, int, int], list[float] | array[float]] = {}
        self._pending_kinds: array[int] = array("i")
        self._pending_ns: array[int] = array("i")
        self._pending_freqs: array[float] = array("d")
        self._pending_secs: array[float] = array("d")
        self._pending_amps: array[float] = array("d")
        self._pending_ptrs: array[int] = array("Q")
        self._ev_ptrs: array[int] = array("Q")
        self._ev_lens: array[int] = array("i")
        self._ev_offs: array[int] = array("i")
        self._ev_gls: array[float] = array("f")
        self._ev_grs: array[float] = array("f")
        self._pan_cache: dict[float, tuple[float, float]] = {}
        self._ptr_cache: dict[int, tuple[int, int]] = {}

    def queue_mix(self, buf: Sequence[float], offset: int, pan: float = 0.0) -> None:
        if offset >= self.total_samples or not buf:
            return
        if not self.use_fast:
            _mix_into(self.left, self.right, buf, offset, pan=pan)
            return
        bid = id(buf)
        meta = self._ptr_cache.get(bid)
        if meta is None:
            if not (isinstance(buf, array) and buf.typecode == "f"):
                _mix_into(self.left, self.right, buf, offset, pan=pan)
                return
            meta = (buf.buffer_info()[0], len(buf))
            self._ptr_cache[bid] = meta
        gains = self._pan_cache.get(pan)
        if gains is None:
            theta = (max(-1.0, min(1.0, pan)) + 1.0) * (math.pi * 0.25)
            gains = (math.cos(theta), math.sin(theta))
            self._pan_cache[pan] = gains
        self._ev_ptrs.append(meta[0])
        self._ev_lens.append(meta[1])
        self._ev_offs.append(offset)
        self._ev_gls.append(gains[0])
        self._ev_grs.append(gains[1])

    def get_note(
        self, kind: str, midi: int, dur_sec: float, amp: float
    ) -> list[float] | array[float]:
        dur_ms = max(25, round(dur_sec * 1000.0))
        key = (kind, midi, dur_ms)
        hit = self._note_cache.get(key)
        if hit is not None:
            return hit
        if self.use_fast:
            n_samp = max(1, round((dur_ms / 1000.0) * self.rate))
            arr_note = array("f", [0.0]) * n_samp
            kid = 0 if kind == "epiano" else (1 if kind == "bass" else 2)
            self._pending_kinds.append(kid)
            self._pending_ns.append(n_samp)
            self._pending_freqs.append(autotune.midi_to_hz(midi))
            self._pending_secs.append(dur_ms / 1000.0)
            self._pending_amps.append(amp)
            self._pending_ptrs.append(arr_note.buffer_info()[0])
            self._note_cache[key] = arr_note
            return arr_note
        if kind == "epiano":
            hit = _synth_epiano_note(midi, dur_ms / 1000.0, self.rate, amp)
        elif kind == "bass":
            hit = _synth_bass_note(midi, dur_ms / 1000.0, self.rate, amp)
        else:
            hit = _synth_bell_guide(midi, dur_ms / 1000.0, self.rate, amp)
        self._note_cache[key] = hit
        return hit

    def add_chords_and_bass(self) -> None:
        chord_step = 2.0 if self.song.groove == "sway" else 1.0
        for bar in self.song.chords:
            end = bar.start_beat + bar.beats
            b = bar.start_beat
            toggle = False
            while b < end - 1e-6:
                seg_beats = min(chord_step, end - b)
                off = round(b * self.spb * self.rate)
                chord_amp = 0.14 / max(1, len(bar.chord_midi)) ** 0.5
                if self.song.groove == "pop" and toggle:
                    chord_amp *= 0.68
                elif self.song.groove == "march" and toggle:
                    chord_amp *= 0.78
                for idx, m in enumerate(bar.chord_midi):
                    pan = -0.32 + 0.64 * (idx / max(1, len(bar.chord_midi) - 1))
                    buf = self.get_note(
                        "epiano", m, seg_beats * self.spb * 0.96, chord_amp
                    )
                    self.queue_mix(buf, off, pan=pan)
                bass_m = bar.bass_alt_midi if toggle else bar.bass_midi
                bass_buf = self.get_note(
                    "bass", bass_m, seg_beats * self.spb * 0.92, 0.24
                )
                self.queue_mix(bass_buf, off, pan=0.0)
                b += seg_beats
                toggle = not toggle

    def add_percussion(self) -> None:
        groove = self.song.groove
        k_amp = 0.28 if groove == "pop" else 0.20
        s_amp = 0.18 if groove != "sway" else 0.08
        h_amp = 0.075 if groove != "sway" else 0.045
        kick_raw = _synth_kick(self.rate, k_amp)
        snare_raw = _synth_snare(self.rate, s_amp)
        hat_raw = _synth_hat(self.rate, h_amp)
        kick: list[float] | array[float] = (
            _perc_f32(("kick", self.rate, k_amp, 0), kick_raw)
            if self.use_fast
            else kick_raw
        )
        snare: list[float] | array[float] = (
            _perc_f32(("snare", self.rate, s_amp, 17), snare_raw)
            if self.use_fast
            else snare_raw
        )
        hat: list[float] | array[float] = (
            _perc_f32(("hat", self.rate, h_amp, 29), hat_raw)
            if self.use_fast
            else hat_raw
        )
        stop_beat = max(0, int(self.song.total_beats) - 2)
        for b_idx in range(stop_beat):
            off = round(b_idx * self.spb * self.rate)
            half_off = round((b_idx + 0.5) * self.spb * self.rate)
            in_bar = b_idx % 4
            if groove == "pop":
                self.queue_mix(
                    kick if in_bar in (0, 2) else snare,
                    off,
                    pan=0.0 if in_bar in (0, 2) else 0.08,
                )
                self.queue_mix(hat, off, pan=-0.22)
                self.queue_mix(hat, half_off, pan=-0.22)
            elif groove == "march":
                if in_bar in (0, 2):
                    self.queue_mix(kick, off, pan=0.0)
                if in_bar in (1, 3):
                    self.queue_mix(snare, off, pan=0.10)
                self.queue_mix(hat, half_off, pan=-0.18)
            else:
                if in_bar == 0:
                    self.queue_mix(kick, off, pan=0.0)
                elif in_bar == 2:
                    self.queue_mix(snare, off, pan=0.12)
                self.queue_mix(hat, off, pan=0.20)

    def add_melody_guide(self) -> None:
        for phrase in self.song.phrases:
            cursor = phrase.start_beat
            for word in phrase.words:
                for note in word.notes:
                    if note.midi > 0:
                        off = round(cursor * self.spb * self.rate)
                        bell = self.get_note(
                            "bell", note.midi, note.beats * self.spb * 0.92, 0.14
                        )
                        self.queue_mix(bell, off, pan=0.18)
                    cursor += note.beats

    def finish(self) -> tuple[Sequence[float], Sequence[float]]:
        if self.use_fast and self._pending_kinds:
            fast.synth_notes_batch(
                _SINE_LUT_F32,
                self._pending_kinds,
                self._pending_ns,
                self.rate,
                self._pending_freqs,
                self._pending_secs,
                self._pending_amps,
                self._pending_ptrs,
            )
        if (
            self.use_fast
            and self._ev_ptrs
            and isinstance(self.left, array)
            and isinstance(self.right, array)
        ):
            fast.mix_into_stereo_batch(
                self.left,
                self.right,
                self._ev_ptrs,
                self._ev_lens,
                self._ev_offs,
                self._ev_gls,
                self._ev_grs,
            )
        fade_n = min(self.total_samples // 6, round(self.rate * 0.20))
        if fade_n > 1 and (
            not self.use_fast
            or not isinstance(self.left, array)
            or not isinstance(self.right, array)
            or not fast.stereo_cosine_fade_tail(self.left, self.right, fade_n)
        ):
            for k in range(fade_n):
                g = 0.5 * (1.0 + math.cos(math.pi * (k + 1) / fade_n))
                idx = self.total_samples - fade_n + k
                self.left[idx] *= g
                self.right[idx] *= g
        return self.left, self.right


def render_backing_stereo(
    song: ParodySong, *, rate: int = SYNTH_RATE
) -> tuple[Sequence[float], Sequence[float]]:
    """Synthesize and cache the song's stereo backing track at ``rate`` Hz."""
    if rate == SYNTH_RATE:
        cached = _BACKING_CACHE.get(song.key)
        if cached is not None:
            return cached
    builder = _BackingBuilder(song, rate)
    builder.add_chords_and_bass()
    builder.add_percussion()
    builder.add_melody_guide()
    result = builder.finish()
    if rate == SYNTH_RATE:
        _BACKING_CACHE[song.key] = result
    return result


def _wav_to_mono_floats(wav_bytes: bytes) -> tuple[int, list[float]]:
    rate, raw = kokoro_audio.pcm(wav_bytes)
    if not raw:
        return rate, []
    samps = array("h")
    samps.frombytes(raw)
    if sys.byteorder != "little":
        samps.byteswap()
    scale = 1.0 / 32768.0
    return rate, [v * scale for v in samps]


def _resample_linear(
    samples: Sequence[float], src_rate: int, dst_rate: int
) -> list[float]:
    if src_rate == dst_rate or not samples:
        return list(samples)
    out_len = max(1, round(len(samples) * dst_rate / src_rate))
    ratio = src_rate / dst_rate
    n = len(samples)
    out = [0.0] * out_len
    for i in range(out_len):
        pos = i * ratio
        lo = min(n - 1, int(pos))
        hi = min(n - 1, lo + 1)
        frac = pos - lo
        out[i] = samples[lo] + frac * (samples[hi] - samples[lo])
    return out


def _stereo_pcm48_to_wav(pcm48: bytes) -> bytes:
    n = len(pcm48)
    sr = kokoro_audio.VOICE_RATE
    sw = kokoro_audio.PCM_BYTES
    ch = 2
    hdr = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + n,
        b"WAVE",
        b"fmt ",
        16,
        1,
        ch,
        sr,
        sr * ch * sw,
        ch * sw,
        sw * 8,
        b"data",
        n,
    )
    return hdr + pcm48


def _pad_and_wrap_pcm48(
    pcm_bytes: bytes, *, is_silent: bool = False
) -> tuple[bytes, bytes]:
    if is_silent:
        zeros = b"\x00" * kokoro_audio.VOICE_FRAME_BYTES
        return zeros, _stereo_pcm48_to_wav(zeros)
    rem = len(pcm_bytes) % kokoro_audio.VOICE_FRAME_BYTES
    if rem:
        pcm_bytes += b"\x00" * (kokoro_audio.VOICE_FRAME_BYTES - rem)
    return pcm_bytes, _stereo_pcm48_to_wav(pcm_bytes)


def _upsample_channel(scaled: array[int], rate: int) -> array[int]:
    if rate * 2 == kokoro_audio.VOICE_RATE:
        return kokoro_audio.HalfBandUpsampler2x().process_offline(scaled)
    if rate == kokoro_audio.VOICE_RATE:
        return scaled
    return array(
        "h",
        (
            max(-32768, min(32767, round(v)))
            for v in _resample_linear(
                [float(x) for x in scaled], rate, kokoro_audio.VOICE_RATE
            )
        ),
    )


def _normalize_and_pack_stereo(
    left_24k: Sequence[float],
    right_24k: Sequence[float],
    *,
    rate: int = SYNTH_RATE,
    target_lufs: float = PARODY_TARGET_LUFS,
) -> tuple[bytes, bytes]:
    """Loudness-normalize stereo floats, upsample 2x to 48 kHz PCM, and pack WAV."""
    n = min(len(left_24k), len(right_24k))
    if n == 0:
        return b"", b""
    if rate * 2 == kokoro_audio.VOICE_RATE and fast.is_available():
        bq1, bq2 = kokoro_audio._k_weight_biquads(rate)
        fused = fast.normalize_pack_stereo_2x(
            left_24k,
            right_24k,
            n,
            rate,
            target_lufs=target_lufs,
            dual_mono_offset=kokoro_audio.DUAL_MONO_LUFS_OFFSET,
            bq1=bq1,
            bq2=bq2,
            ceiling=kokoro_audio.LIMITER_CEILING,
            hb_taps_f32=kokoro_audio._HB_TAPS_F32,
        )
        if fused is not None:
            rc, pcm_bytes = fused
            return _pad_and_wrap_pcm48(pcm_bytes, is_silent=rc == 1)

    peak = max(
        max((abs(v) for v in left_24k[:n]), default=0.0),
        max((abs(v) for v in right_24k[:n]), default=0.0),
    )
    if peak < 1e-6:
        return _pad_and_wrap_pcm48(b"", is_silent=True)
    pre = min(1.0, 0.85 / peak)
    mono_i16 = array(
        "h",
        (
            max(
                -32768,
                min(32767, round(0.5 * (left_24k[i] + right_24k[i]) * pre * 32767.0)),
            )
            for i in range(n)
        ),
    )
    measured_stereo = (
        kokoro_audio.measure_lufs_mono(mono_i16, rate)
        + kokoro_audio.DUAL_MONO_LUFS_OFFSET
    )
    gain = pre * (10.0 ** (max(-18.0, min(18.0, target_lufs - measured_stereo)) / 20.0))
    lim_l = kokoro_audio.LookaheadLimiter(rate)
    lim_r = kokoro_audio.LookaheadLimiter(rate)
    limited_l = lim_l.process_offline([left_24k[i] * gain * 32767.0 for i in range(n)])
    limited_r = lim_r.process_offline([right_24k[i] * gain * 32767.0 for i in range(n)])
    scaled_l = array("h", (max(-32768, min(32767, round(v))) for v in limited_l))
    scaled_r = array("h", (max(-32768, min(32767, round(v))) for v in limited_r))
    up_l = _upsample_channel(scaled_l, rate)
    up_r = _upsample_channel(scaled_r, rate)
    m = min(len(up_l), len(up_r))
    stereo = array("h", (0,)) * (m * 2)
    stereo[0::2] = up_l[:m]
    stereo[1::2] = up_r[:m]
    if sys.byteorder != "little":
        stereo.byteswap()
    return _pad_and_wrap_pcm48(stereo.tobytes())


def _add_resamp_phrase(
    vocal_bus: list[float] | array[float],
    vocal_env: list[float] | array[float],
    tuned_wav: bytes,
    v_rate: int,
    rate: int,
    off: int,
) -> bool:
    _, v_samples = _wav_to_mono_floats(tuned_wav)
    if not v_samples:
        return False
    if v_rate != rate:
        v_samples = _resample_linear(v_samples, v_rate, rate)
    v_peak = max((abs(v) for v in v_samples), default=0.0)
    if v_peak < 1e-4:
        return False
    norm_g = 0.78 / v_peak
    end = min(len(vocal_bus), off + len(v_samples))
    for idx in range(max(0, off), end):
        val = v_samples[idx - off] * norm_g
        vocal_bus[idx] += val
        if abs(val) > 0.015:
            vocal_env[idx] = 1.0
    return True
