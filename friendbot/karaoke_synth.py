from __future__ import annotations

import asyncio
import base64
import math
from dataclasses import dataclass
from typing import Protocol

from friendbot import autotune, kokoro_audio
from friendbot.karaoke_dsp import F0Contour, LyricLine
from friendbot.personas import Voice

FRAME_SECONDS = 0.02
FRAME_BYTES = kokoro_audio.VOICE_FRAME_BYTES


class WavSynthesizer(Protocol):
    async def start(self) -> None: ...

    async def request_wav(
        self, text: str, voice: str, speed: float, *, lang: str | None = None
    ) -> dict[str, object]: ...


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
    """Warp & pitch-lock a spoken WAV onto exact frame-aligned 48 kHz stereo PCM.

    Anchors the clip to ``floor(line.start_sec / 0.02)`` and embeds the exact
    sub-20 ms offset directly in the sample buffer for sample-accurate onset
    alignment on ``VoiceMixer``.
    """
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
    """Synthesize spoken line via Kokoro and render melody-locked karaoke PCM."""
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
