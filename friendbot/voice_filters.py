import asyncio
import io
import os
import wave
from dataclasses import dataclass
from typing import Literal

from friendbot import kokoro_audio

type OutputMode = Literal["auto", "vc", "note", "both"]

FILTER_TIMEOUT = 30


@dataclass(frozen=True, slots=True)
class VoiceFilter:
    key: str
    label: str
    description: str


VOICE_FILTERS: tuple[VoiceFilter, ...] = (
    VoiceFilter("megaphone", "Megaphone", "crunchy bullhorn announcement"),
    VoiceFilter("walkie", "Walkie-Talkie", "clipped two-way radio static"),
    VoiceFilter("telephone", "Telephone", "narrowband vintage phone line"),
    VoiceFilter("underwater", "Underwater", "muffled bubbly deep-water voice"),
    VoiceFilter("reverb", "Hall Reverb", "warm concert hall echo"),
    VoiceFilter("cavern", "Cavern", "huge booming cave echo"),
    VoiceFilter("chipmunk", "Chipmunk", "high-pitched helium squeak"),
    VoiceFilter("darth", "Darth", "deep booming villain voice"),
    VoiceFilter("8bit", "8-Bit", "retro chiptune bitcrushed voice"),
    VoiceFilter("whisper", "Whisper", "airy hushed radio whisper"),
    VoiceFilter("choir", "Choir", "lush multi-voice chorus with hall reverb"),
)
FILTERS_BY_KEY: dict[str, VoiceFilter] = {f.key: f for f in VOICE_FILTERS}
FILTER_ALIASES: dict[str, str] = {
    "radio": "walkie",
    "phone": "telephone",
    "cave": "cavern",
    "echo": "reverb",
    "helium": "chipmunk",
    "deep": "darth",
    "retro": "8bit",
    "bitcrush": "8bit",
}
MODE_FLAGS: dict[str, OutputMode] = {
    "note": "note",
    "vn": "note",
    "voicenote": "note",
    "ogg": "note",
    "text": "note",
    "vc": "vc",
    "voice": "vc",
    "both": "both",
}


@dataclass(frozen=True, slots=True)
class ParsedVoiceFlags:
    text: str
    mode: OutputMode = "auto"
    filter_name: str = ""
    force_super: bool = False
    clear_filter: bool = False


def resolve_filter_name(raw: str) -> str:
    key = raw.strip().lstrip("-").casefold()
    key = FILTER_ALIASES.get(key, key)
    return key if key in FILTERS_BY_KEY else ""


def parse_voice_flags(raw: str) -> ParsedVoiceFlags:
    mode: OutputMode = "auto"
    filter_name = ""
    force_super = False
    clear_filter = False
    kept: list[str] = []
    tokens = raw.split()
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token.startswith("--") and len(token) > 2:
            flag = token[2:].casefold()
            if flag == "filter" and i + 1 < len(tokens):
                found = resolve_filter_name(tokens[i + 1])
                if found:
                    filter_name = found
                    clear_filter = False
                    i += 2
                    continue
            if flag.startswith("filter="):
                found = resolve_filter_name(flag.split("=", 1)[1])
                if found:
                    filter_name = found
                    clear_filter = False
                    i += 1
                    continue
            if flag in MODE_FLAGS:
                mode = MODE_FLAGS[flag]
                i += 1
                continue
            if flag == "super":
                force_super = True
                i += 1
                continue
            if flag in {"clean", "dry", "nofilter", "raw", "clear", "off", "none"}:
                filter_name = ""
                clear_filter = True
                i += 1
                continue
            found = resolve_filter_name(flag)
            if found:
                filter_name = found
                clear_filter = False
                i += 1
                continue
        kept.append(token)
        i += 1
    return ParsedVoiceFlags(
        text=" ".join(kept).strip(),
        mode=mode,
        filter_name=filter_name,
        force_super=force_super,
        clear_filter=clear_filter,
    )


FILTER_LIMITER = "alimiter=limit=0.85:attack=5:release=50:level=false:latency=true"
TEMPORAL_FILTER_TAILS: dict[str, float] = {
    "reverb": 0.45,
    "cavern": 0.75,
    "choir": 0.45,
    "underwater": 0.20,
    "darth": 0.12,
}


def is_temporal_filter(filter_name: str) -> bool:
    """Return True for echo/reverb filters whose tails should not split mid-sentence."""
    return resolve_filter_name(filter_name) in TEMPORAL_FILTER_TAILS


def build_filter_chain(filter_name: str, sample_rate: int = 24000) -> str:
    key = resolve_filter_name(filter_name)
    tail = TEMPORAL_FILTER_TAILS.get(key, 0.0)
    pad = f"apad=pad_dur={tail:.2f}," if tail > 0.0 else ""
    if key == "megaphone":
        return (
            "highpass=f=600,lowpass=f=2800,"
            "acrusher=bits=8:mode=log:aa=1,"
            "acompressor=threshold=-20dB:ratio=6:attack=5:release=60,"
            f"volume=1.35,{FILTER_LIMITER}"
        )
    if key == "walkie":
        return (
            "highpass=f=500,lowpass=f=2300,"
            "acrusher=bits=6:mode=log:aa=1,"
            "acompressor=threshold=-18dB:ratio=8,"
            f"volume=1.3,{FILTER_LIMITER}"
        )
    if key == "telephone":
        return (
            "highpass=f=320,lowpass=f=3100,"
            "acompressor=threshold=-18dB:ratio=4,"
            f"volume=1.15,{FILTER_LIMITER}"
        )
    if key == "underwater":
        return (
            f"{pad}lowpass=f=440,aecho=0.8:0.75:45:0.45,"
            f"tremolo=f=3.5:d=0.45,volume=1.25,{FILTER_LIMITER}"
        )
    if key == "reverb":
        return f"{pad}aecho=0.8:0.88:55|95:0.45|0.3,{FILTER_LIMITER}"
    if key == "cavern":
        return (
            f"{pad}aecho=0.8:0.9:110|220|330:0.55|0.4|0.25,"
            f"lowpass=f=3800,{FILTER_LIMITER}"
        )
    if key == "chipmunk":
        shifted = round(sample_rate * 1.38)
        return (
            f"asetrate={shifted},aresample={sample_rate}:resampler=soxr:precision=28,"
            f"atempo=0.84,{FILTER_LIMITER}"
        )
    if key == "darth":
        shifted = round(sample_rate * 0.74)
        return (
            f"{pad}asetrate={shifted},aresample={sample_rate}:resampler=soxr:precision=28,"
            f"atempo=1.18,aecho=0.8:0.8:28:0.25,{FILTER_LIMITER}"
        )
    if key == "8bit":
        return (
            f"aresample=8000:resampler=soxr,acrusher=bits=5:mode=lin:aa=0,"
            f"aresample={sample_rate}:resampler=soxr,volume=1.15,{FILTER_LIMITER}"
        )
    if key == "whisper":
        return (
            f"highpass=f=900,lowpass=f=4800,tremolo=f=9:d=0.35,"
            f"volume=1.25,{FILTER_LIMITER}"
        )
    if key == "choir":
        return (
            f"{pad}chorus=0.55:0.9:42|55|68:0.35|0.3|0.25:0.25|0.35|0.2:1.6|2.1|1.4,"
            f"aecho=0.8:0.88:55|95:0.32|0.2,{FILTER_LIMITER}"
        )
    return ""


def wav_sample_rate(wav: bytes) -> int:
    with wave.open(io.BytesIO(wav), "rb") as audio:
        return audio.getframerate()


async def apply_filter_wav(
    wav: bytes, filter_name: str, executable: str | None = None
) -> bytes:
    key = resolve_filter_name(filter_name)
    if not key:
        return wav
    rate = await asyncio.to_thread(wav_sample_rate, wav)
    chain = build_filter_chain(key, rate)
    if not chain:
        return wav
    ffmpeg = executable or os.environ.get("KOKORO_FFMPEG", "ffmpeg")
    process = await asyncio.create_subprocess_exec(
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "wav",
        "-i",
        "pipe:0",
        "-af",
        chain,
        "-ac",
        "1",
        "-ar",
        str(rate),
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        "pipe:1",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, _ = await asyncio.wait_for(process.communicate(wav), FILTER_TIMEOUT)
        if process.returncode or not out:
            msg = f"Voice filter '{key}' failed"
            raise RuntimeError(msg)
        return out
    finally:
        if process.returncode is None:
            process.kill()
            await process.communicate()


async def apply_filter_pcm48_stereo(
    pcm: bytes, filter_name: str, executable: str | None = None
) -> bytes:
    key = resolve_filter_name(filter_name)
    if not key or not pcm:
        return pcm
    chain = build_filter_chain(key, kokoro_audio.VOICE_RATE)
    if not chain:
        return pcm
    ffmpeg = executable or os.environ.get("KOKORO_FFMPEG", "ffmpeg")
    process = await asyncio.create_subprocess_exec(
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "s16le",
        "-ar",
        str(kokoro_audio.VOICE_RATE),
        "-ac",
        "2",
        "-i",
        "pipe:0",
        "-af",
        chain,
        "-ac",
        "2",
        "-ar",
        str(kokoro_audio.VOICE_RATE),
        "-c:a",
        "pcm_s16le",
        "-f",
        "s16le",
        "pipe:1",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, _ = await asyncio.wait_for(process.communicate(pcm), FILTER_TIMEOUT)
        if process.returncode or not out:
            msg = f"Voice filter '{key}' failed on PCM"
            raise RuntimeError(msg)
        rem = len(out) % kokoro_audio.VOICE_FRAME_BYTES
        if rem:
            out += b"\x00" * (kokoro_audio.VOICE_FRAME_BYTES - rem)
        return out
    finally:
        if process.returncode is None:
            process.kill()
            await process.communicate()


def filter_help_text() -> str:
    lines = [
        "🎛️ **Voice Filters & Output Flags**",
        "Add any `--filter` flag to `?tts`, `?sing`, `?translate`, `?intro`, "
        "`?super ?tts`, `?super ?sing`, `?super ?translate`, or `?super ?choir`:",
        *(f"- `--{f.key}` — {f.label} ({f.description})" for f in VOICE_FILTERS),
        "",
        "**Output flags (works in VC and text chat):**",
        "- Default: plays in VC if you are in one, or posts a voice note in text chat.",
        "- `--note` — always send a `.ogg` voice message in text chat",
        "- `--vc` — play in voice channel only",
        "- `--both` — play in voice channel AND post a `.ogg` voice message",
    ]
    return "\n".join(lines)
