import asyncio
import base64
import contextlib
import json
import logging
import math
import os
import shlex
import shutil
import signal
import struct
import time
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from friendbot import autotune, config, conlangs, kokoro_audio, voice_filters
from friendbot.autotune import SingStyle
from friendbot.kokoro_audio import pitch_filters, pitch_options
from friendbot.personas import Voice
from friendbot.speculate import (
    communicate_cancel_safe,
    current_priority,
    default_governor,
)
from friendbot.speech import Clip, Part

PCM_BYTES = kokoro_audio.PCM_BYTES
combine = kokoro_audio.combine
pcm = kokoro_audio.pcm
waveform = kokoro_audio.waveform


log = logging.getLogger(__name__)
TIMEOUT = 120
ENCODE_TIMEOUT = 30
MAX_RESPONSE = 32 * 1024 * 1024
MAX_TEXT = 4000
ROOT = Path(__file__).resolve().parent.parent
MIN_PITCH = -12
MAX_PITCH = 24
DEFAULT_VOICE = "am_onyx"
DEFAULT_PITCH = "-2"
DEFAULT_SPEED = "0.8"
BINARY_FRAME_MAGIC = b"\x00CAPYBIN\n"


def _extract_wav_bytes(data: dict[str, Any]) -> bytes:
    raw = data.get("wav_bytes")
    if isinstance(raw, (bytes, bytearray)):
        return bytes(raw)
    return base64.b64decode(data["wav_base64"], validate=True)


VOICE_LANG_BY_PREFIX: dict[str, str] = {
    "a": "en-us",
    "b": "en-gb",
    "e": "es",
    "f": "fr-fr",
    "h": "hi",
    "i": "it",
    "j": "ja",
    "p": "pt-br",
    "z": "cmn",
}
LANGUAGE_TO_KOKORO_VOICE: dict[str, tuple[str, str]] = {
    "english": ("af_heart", "en-us"),
    "en": ("af_heart", "en-us"),
    "en-us": ("af_heart", "en-us"),
    "british": ("bf_emma", "en-gb"),
    "uk": ("bf_emma", "en-gb"),
    "en-gb": ("bf_emma", "en-gb"),
    "spanish": ("ef_dora", "es"),
    "espanol": ("ef_dora", "es"),
    "es": ("ef_dora", "es"),
    "french": ("ff_siwis", "fr-fr"),
    "francais": ("ff_siwis", "fr-fr"),
    "fr": ("ff_siwis", "fr-fr"),
    "fr-fr": ("ff_siwis", "fr-fr"),
    "hindi": ("hf_alpha", "hi"),
    "hi": ("hf_alpha", "hi"),
    "italian": ("if_sara", "it"),
    "italiano": ("if_sara", "it"),
    "it": ("if_sara", "it"),
    "japanese": ("jf_alpha", "ja"),
    "jp": ("jf_alpha", "ja"),
    "ja": ("jf_alpha", "ja"),
    "portuguese": ("pf_dora", "pt-br"),
    "pt": ("pf_dora", "pt-br"),
    "pt-br": ("pf_dora", "pt-br"),
    "chinese": ("zf_xiaobei", "cmn"),
    "mandarin": ("zf_xiaobei", "cmn"),
    "zh": ("zf_xiaobei", "cmn"),
    "cmn": ("zf_xiaobei", "cmn"),
    "cantonese": ("zf_xiaobei", "yue"),
    "yue": ("zf_xiaobei", "yue"),
    "korean": ("af_heart", "ko"),
    "ko": ("af_heart", "ko"),
    **conlangs.conlang_voice_map(),
}

_CANTONESE_CHARS: frozenset[str] = frozenset(
    "屌撚咗喺唔冇嘅啲畀嘢嗰睇嚟係啩咁佢乜咩冚柒閪嚿啱諗揀搵嗌靚瞓黐"
)
_CANTONESE_PHRASES: tuple[str, ...] = (
    "仆街",
    "老母",
    "家鏟",
    "痴線",
    "邊度",
    "點解",
    "幾多",
    "仲未",
    "好彩",
    "多謝",
    "唔該",
    "飲茶",
)


def _is_hangul(ch: str) -> bool:
    code = ord(ch)
    return (
        0xAC00 <= code <= 0xD7AF or 0x1100 <= code <= 0x11FF or 0x3130 <= code <= 0x318F
    )


def _is_kana(ch: str) -> bool:
    code = ord(ch)
    return (
        0x3040 <= code <= 0x309F
        or 0x30A0 <= code <= 0x30FF
        or 0x31F0 <= code <= 0x31FF
        or 0xFF65 <= code <= 0xFF9F
    )


def _is_han(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0xF900 <= code <= 0xFAFF
        or 0x20000 <= code <= 0x2EBEF
    )


def detect_cjk_language(text: str) -> str | None:
    """Detect dominant CJK language code ('ja', 'ko', 'yue', 'cmn') if present."""
    hangul = 0
    kana = 0
    han = 0
    for ch in text:
        if _is_hangul(ch):
            hangul += 1
        elif _is_kana(ch):
            kana += 1
        elif _is_han(ch):
            han += 1
    if not (hangul or kana or han):
        return None
    if hangul >= kana and hangul >= han and hangul > 0:
        return "ko"
    if kana > 0:
        return "ja"
    if any(ch in _CANTONESE_CHARS for ch in text) or any(
        phrase in text for phrase in _CANTONESE_PHRASES
    ):
        return "yue"
    return "cmn"


def resolve_voice_and_lang(
    text: str, voice: Voice, explicit_lang: str | None = None
) -> tuple[Voice, str]:
    """Select native CJK Kokoro voice and language code when text contains CJK."""
    if explicit_lang and explicit_lang.casefold().startswith("x-"):
        return voice, explicit_lang.casefold()
    base_lang = explicit_lang or lang_for_voice(voice.name)
    detected = detect_cjk_language(text)
    if detected is None:
        return voice, base_lang
    target_lang = explicit_lang or detected
    is_male = len(voice.name) >= 2 and voice.name[1].lower() == "m"
    cjk_count = sum(1 for ch in text if _is_han(ch) or _is_kana(ch) or _is_hangul(ch))
    alnum_count = sum(1 for ch in text if ch.isalnum())
    cjk_dominant = alnum_count > 0 and (cjk_count / alnum_count) >= 0.3
    if cjk_dominant:
        if target_lang in {"cmn", "yue"} and not voice.name.startswith("z"):
            native = "zm_yunxi" if is_male else "zf_xiaobei"
            return Voice(native, voice.pitch, voice.speed), target_lang
        if target_lang == "ja" and not voice.name.startswith("j"):
            native = "jm_kumo" if is_male else "jf_alpha"
            return Voice(native, voice.pitch, voice.speed), target_lang
    return voice, target_lang


def lang_for_voice(voice_name: str) -> str:
    if len(voice_name) >= 2 and voice_name[0].lower() in VOICE_LANG_BY_PREFIX:
        return VOICE_LANG_BY_PREFIX[voice_name[0].lower()]
    return "en-us"


def _language_lookup_key(language: str) -> str:
    cleaned = language.strip().casefold().replace("\u2019", "'").replace("_", "-")
    return "-".join(cleaned.split())


def lang_for_language(language: str) -> str | None:
    """Return Kokoro language code (including x-* conlang tags) for a language name."""
    key = _language_lookup_key(language)
    found = LANGUAGE_TO_KOKORO_VOICE.get(key) or LANGUAGE_TO_KOKORO_VOICE.get(
        key.replace("'", "")
    )
    return found[1] if found is not None else None


def voice_for_language(language: str, fallback: Voice) -> Voice:
    """Select a native Kokoro voice matching target language when available."""
    key = _language_lookup_key(language)
    found = LANGUAGE_TO_KOKORO_VOICE.get(key) or LANGUAGE_TO_KOKORO_VOICE.get(
        key.replace("'", "")
    )
    if found is None:
        return fallback
    voice_name, lang_code = found
    if lang_code.startswith("x-"):
        if fallback.name == voice_name:
            return fallback
        return Voice(voice_name, 0, fallback.speed)
    if lang_for_voice(fallback.name) == lang_for_voice(voice_name):
        return fallback
    return Voice(voice_name, 0, fallback.speed)


async def process_audio(wav: bytes, options: Sequence[str], executable: str) -> bytes:
    process = await asyncio.create_subprocess_exec(
        executable,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "wav",
        "-i",
        "pipe:0",
        *options,
        "pipe:1",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    data, _ = await communicate_cancel_safe(
        process, input_bytes=wav, timeout_s=ENCODE_TIMEOUT
    )
    if process.returncode or not data:
        msg = "Speech audio processing failed"
        raise RuntimeError(msg)
    return data


async def encode(
    wav: bytes,
    executable: str = "ffmpeg",
    *,
    application: str = "voip",
    bitrate: str = "48k",
) -> Clip:
    leveled = await asyncio.to_thread(kokoro_audio.level_wav_for_voice_note, wav)
    duration, levels = await asyncio.to_thread(waveform, leveled)
    data = await process_audio(
        leveled,
        [
            "-ac",
            "1",
            "-ar",
            "48000",
            "-c:a",
            "libopus",
            "-vbr",
            "on",
            "-application",
            application,
            "-b:a",
            bitrate,
            "-f",
            "ogg",
        ],
        executable,
    )
    if not data.startswith(b"OggS"):
        msg = "Speech Opus encoding failed"
        raise RuntimeError(msg)
    return Clip(data, duration, levels)


async def pitch_audio(
    wav: bytes, semitones: float, executable: str = "ffmpeg"
) -> bytes:
    if not math.isfinite(semitones) or not MIN_PITCH <= semitones <= MAX_PITCH:
        msg = "Capybara pitch must be between -12 and 24 semitones"
        raise ValueError(msg)
    if not semitones:
        return wav
    rate, raw = await asyncio.to_thread(pcm, wav)
    filters = pitch_filters(rate, len(raw) // PCM_BYTES, semitones)
    result = await process_audio(
        wav,
        pitch_options(rate, filters),
        executable,
    )
    actual_rate, actual = await asyncio.to_thread(pcm, result)
    if actual_rate != rate or len(actual) != len(raw):
        msg = "Pitch processing changed speech duration"
        raise RuntimeError(msg)
    return result


def default_kokoro_command(root: Path = ROOT) -> list[str]:
    override = os.environ.get("KOKORO_COMMAND", "").strip()
    if override:
        return shlex.split(override)
    assets = config.kokoro_assets()
    threads = config.kokoro_threads()
    worker_script = str(root / "speech/worker.py")
    for candidate in (
        assets / "runtime/bin/python",
        root / "speech/.venv/bin/python",
    ):
        if candidate.is_file():
            return [
                str(candidate),
                worker_script,
                "--assets",
                str(assets),
                "--threads",
                str(threads),
            ]
    launcher = str(root / "speech/run.sh")
    if shutil.which("uv") is not None:
        return [launcher]
    if shutil.which("nix") is not None:
        return ["nix", "develop", f"{root}#speech", "-c", launcher]
    return [launcher]


class Kokoro:
    def __init__(self, command: list[str] | None = None) -> None:
        self.enabled = config.kokoro_enabled()
        self.command = command or default_kokoro_command(ROOT)
        self.voice = os.environ.get("KOKORO_VOICE", DEFAULT_VOICE)
        self.narrator_voice = os.environ.get("KOKORO_NARRATOR_VOICE", "af_heart")
        self.pitch = os.environ.get("KOKORO_PITCH_SEMITONES", DEFAULT_PITCH)
        self.speed = os.environ.get("KOKORO_SPEED", DEFAULT_SPEED)
        self.narrator_speed = os.environ.get("KOKORO_NARRATOR_SPEED", "1")
        self.encoder = config.ffmpeg_bin()
        self.process: asyncio.subprocess.Process | None = None
        self.reader: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._stderr_tail: deque[str] = deque(maxlen=12)
        self.ready: asyncio.Future[None] | None = None
        self.pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self.lock = asyncio.Lock()
        self._write_lock = asyncio.Lock()
        self.serial = 0

    async def _drain_stderr(self, stream: asyncio.StreamReader) -> None:
        try:
            while raw := await stream.readline():
                line = raw.decode("utf-8", errors="replace").strip()
                if line:
                    self._stderr_tail.append(line)
        except asyncio.CancelledError:
            raise
        except OSError:
            return

    def _stderr_summary(self) -> str:
        if not self._stderr_tail:
            return ""
        return " | ".join(list(self._stderr_tail)[-4:])

    async def start(self) -> None:
        async with self.lock:
            if not self.enabled:
                msg = "Kokoro local TTS is disabled via KOKORO_ENABLED=0"
                raise RuntimeError(msg)
            if self.reader is not None and self.reader.done():
                await self.stop()
            if self.process is None:
                self._stderr_tail.clear()
                self.ready = asyncio.get_running_loop().create_future()
                try:
                    self.process = await asyncio.create_subprocess_exec(
                        *self.command,
                        cwd=ROOT,
                        stdin=asyncio.subprocess.PIPE,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                        limit=MAX_RESPONSE,
                        start_new_session=True,
                    )
                except FileNotFoundError as exc:
                    msg = (
                        f"Kokoro launcher not found: {self.command[0]} "
                        "(run ./speech/setup.sh)"
                    )
                    raise RuntimeError(msg) from exc
                if self.process.stderr is not None:
                    self._stderr_task = asyncio.create_task(
                        self._drain_stderr(self.process.stderr)
                    )
                self.reader = asyncio.create_task(self.read())
            if self.ready is not None:
                ready = self.ready
                try:
                    await asyncio.wait_for(asyncio.shield(ready), TIMEOUT)
                except BaseException:
                    await self.stop()
                    if ready.done() and not ready.cancelled():
                        ready.exception()
                    raise

    async def read(self) -> None:
        process = self.process
        if process is None or process.stdout is None:
            return
        try:
            while line := await process.stdout.readline():
                if line == BINARY_FRAME_MAGIC:
                    sizes = await process.stdout.readexactly(8)
                    hdr_len, wav_len = struct.unpack(">II", sizes)
                    if hdr_len + wav_len > MAX_RESPONSE:
                        msg = "Kokoro binary frame exceeds MAX_RESPONSE"
                        raise RuntimeError(msg)
                    hdr_raw = await process.stdout.readexactly(hdr_len)
                    wav_raw = await process.stdout.readexactly(wav_len)
                    data: dict[str, Any] = json.loads(hdr_raw)
                    data["wav_bytes"] = wav_raw
                else:
                    data = json.loads(line)
                if data.get("ready") is True:
                    if self.ready is not None and not self.ready.done():
                        self.ready.set_result(None)
                    log.info("Kokoro ready: startup_secs=%s", data.get("startup_secs"))
                    continue
                future = self.pending.get(str(data.get("id")))
                if future is not None and not future.done():
                    future.set_result(data)
        finally:
            if self._stderr_task is not None and not self._stderr_task.done():
                with contextlib.suppress(TimeoutError, asyncio.CancelledError):
                    await asyncio.wait_for(asyncio.shield(self._stderr_task), 0.2)
            tail = self._stderr_summary()
            detail = (
                f"Kokoro worker stopped or returned invalid data ({tail})"
                if tail
                else "Kokoro worker stopped or returned invalid data"
            )
            error = RuntimeError(detail)
            if self.ready is not None and not self.ready.done():
                self.ready.set_exception(error)
            for future in self.pending.values():
                if not future.done():
                    future.set_exception(error)

    async def synthesize(
        self, parts: str | Sequence[Part], voice: Voice | None = None
    ) -> Clip:
        if isinstance(parts, str):
            parts = (Part(narrator=False, text=parts),)
        if not parts:
            msg = "Speech has no segments"
            raise ValueError(msg)
        await self.start()
        wavs = [await self.synthesize_part(part, voice) for part in parts]
        started = time.perf_counter()
        joined = await asyncio.to_thread(combine, wavs)
        log.info("Speech join_secs=%.6f", time.perf_counter() - started)
        started = time.perf_counter()
        clip = await encode(joined, self.encoder)
        log.info(
            "Speech parts=%s opus_secs=%.6f duration=%.3f",
            len(parts),
            time.perf_counter() - started,
            clip.duration,
        )
        return clip

    async def synthesize_pcm(
        self,
        text: str,
        voice: Voice,
        *,
        filter_name: str = "",
        lang: str | None = None,
        fixed_gain: float | None = None,
    ) -> bytes:
        await self.start()
        started = time.perf_counter()
        resolved_voice, resolved_lang = resolve_voice_and_lang(text, voice, lang)
        data = await self.request_wav(
            text, resolved_voice.name, resolved_voice.speed, lang=resolved_lang
        )
        synth_ms = (time.perf_counter() - started) * 1000
        wav = _extract_wav_bytes(data)
        if resolved_voice.pitch:
            wav = await pitch_audio(wav, resolved_voice.pitch, self.encoder)
        if filter_name:
            wav = await voice_filters.apply_filter_wav(wav, filter_name, self.encoder)
        pcm_start = time.perf_counter()
        out = await asyncio.to_thread(
            kokoro_audio.to_voice_pcm, wav, fixed_gain=fixed_gain
        )
        log.info(
            "TTS pcm voice=%s lang=%s filter=%s synth_ms=%.1f pcm_ms=%.1f bytes=%d",
            resolved_voice.name,
            resolved_lang,
            filter_name or "-",
            synth_ms,
            (time.perf_counter() - pcm_start) * 1000,
            len(out),
        )
        return out

    async def synthesize_sing_pcm(
        self,
        text: str,
        voice: Voice,
        style: SingStyle,
        notes: Sequence[int] | None = None,
        *,
        filter_name: str = "",
    ) -> bytes:
        await self.start()
        started = time.perf_counter()
        resolved_voice, resolved_lang = resolve_voice_and_lang(text, voice)
        sing_speed = max(0.5, min(2.0, resolved_voice.speed * 0.88))
        data = await self.request_wav(
            text, resolved_voice.name, sing_speed, lang=resolved_lang
        )
        synth_ms = (time.perf_counter() - started) * 1000
        wav = _extract_wav_bytes(data)
        dsp_start = time.perf_counter()
        weights = autotune.estimate_note_weights(text, len(notes)) if notes else None
        tuned = await asyncio.to_thread(
            autotune.autotune_wav, wav, style, notes, note_weights=weights
        )
        if filter_name:
            tuned = await voice_filters.apply_filter_wav(
                tuned, filter_name, self.encoder
            )
        out = await asyncio.to_thread(kokoro_audio.to_voice_pcm, tuned)
        log.info(
            "TTS sing voice=%s style=%s filter=%s synth_ms=%.1f dsp_ms=%.1f bytes=%d",
            resolved_voice.name,
            style.key,
            filter_name or "-",
            synth_ms,
            (time.perf_counter() - dsp_start) * 1000,
            len(out),
        )
        return out

    async def synthesize_tts_ogg(
        self,
        text: str,
        voice: Voice,
        *,
        filter_name: str = "",
        lang: str | None = None,
    ) -> Clip:
        await self.start()
        resolved_voice, resolved_lang = resolve_voice_and_lang(text, voice, lang)
        data = await self.request_wav(
            text, resolved_voice.name, resolved_voice.speed, lang=resolved_lang
        )
        wav = _extract_wav_bytes(data)
        if resolved_voice.pitch:
            wav = await pitch_audio(wav, resolved_voice.pitch, self.encoder)
        if filter_name:
            wav = await voice_filters.apply_filter_wav(wav, filter_name, self.encoder)
        return await encode(wav, self.encoder)

    async def synthesize_sing_ogg(
        self,
        text: str,
        voice: Voice,
        style: SingStyle,
        notes: Sequence[int] | None = None,
        *,
        filter_name: str = "",
    ) -> Clip:
        await self.start()
        resolved_voice, resolved_lang = resolve_voice_and_lang(text, voice)
        sing_speed = max(0.5, min(2.0, resolved_voice.speed * 0.88))
        data = await self.request_wav(
            text, resolved_voice.name, sing_speed, lang=resolved_lang
        )
        wav = _extract_wav_bytes(data)
        weights = autotune.estimate_note_weights(text, len(notes)) if notes else None
        tuned = await asyncio.to_thread(
            autotune.autotune_wav, wav, style, notes, note_weights=weights
        )
        if filter_name:
            tuned = await voice_filters.apply_filter_wav(
                tuned, filter_name, self.encoder
            )
        return await encode(tuned, self.encoder, application="audio", bitrate="64k")

    async def synthesize_multi_ogg(
        self,
        segments: Sequence[tuple[str, Voice | None]],
        *,
        filter_name: str = "",
    ) -> Clip:
        if not segments:
            msg = "No skit segments to synthesize"
            raise ValueError(msg)
        await self.start()
        wavs: list[bytes] = []
        for text, voice in segments:
            wav = await self.synthesize_part(Part(narrator=False, text=text), voice)
            wavs.append(wav)
        joined = await asyncio.to_thread(combine, wavs)
        if filter_name:
            joined = await voice_filters.apply_filter_wav(
                joined, filter_name, self.encoder
            )
        return await encode(joined, self.encoder)

    async def synthesize_part(self, part: Part, voice: Voice | None) -> bytes:
        name = self.narrator_voice if part.narrator else self.voice
        speed = self.narrator_speed if part.narrator else self.speed
        pitch = self.pitch
        if voice is not None and not part.narrator:
            name, pitch, speed = voice.name, str(voice.pitch), str(voice.speed)
        resolved_voice, resolved_lang = resolve_voice_and_lang(
            part.text, Voice(name, float(pitch), float(speed))
        )
        data = await self.request_wav(
            part.text, resolved_voice.name, resolved_voice.speed, lang=resolved_lang
        )
        wav = _extract_wav_bytes(data)
        log.info(
            "Speech part: narrator=%s worker_queue=%s synthesis=%s wav=%s",
            part.narrator,
            data.get("queue_secs"),
            data.get("synthesis_secs"),
            data.get("wav_encoding_secs"),
        )
        if not part.narrator:
            started = time.perf_counter()
            wav = await pitch_audio(wav, float(pitch), self.encoder)
            log.info("Speech pitch_secs=%.6f", time.perf_counter() - started)
        return wav

    async def request_wav(
        self,
        text: str,
        voice: str,
        speed: float = 1,
        *,
        lang: str | None = None,
    ) -> dict[str, Any]:
        if not text.strip() or len(text) > MAX_TEXT:
            msg = f"Speech text must contain 1 to {MAX_TEXT} characters"
            raise ValueError(msg)
        gov = default_governor()
        async with gov.gate_current("kokoro", feature="kokoro.request_wav"):
            with gov.spans.span(
                "kokoro.request_wav", "backend_io", priority=current_priority()
            ):
                return await self._request_wav_unlocked(text, voice, speed, lang=lang)

    async def _request_wav_unlocked(
        self,
        text: str,
        voice: str,
        speed: float = 1,
        *,
        lang: str | None = None,
    ) -> dict[str, Any]:
        await self.start()
        process = self.process
        reader = self.reader
        if process is None or process.stdin is None or reader is None or reader.done():
            msg = "Kokoro worker is unavailable"
            raise RuntimeError(msg)
        self.serial += 1
        key = str(self.serial)
        future: asyncio.Future[dict[str, Any]] = (
            asyncio.get_running_loop().create_future()
        )
        self.pending[key] = future
        try:
            request: dict[str, Any] = {
                "id": key,
                "text": text,
                "voice": voice,
                "speed": speed,
                "lang": lang or lang_for_voice(voice),
                "binary": True,
            }
            async with self._write_lock:
                if reader.done():
                    msg = "Kokoro worker stopped before request could be written"
                    raise RuntimeError(msg)
                try:
                    process.stdin.write((json.dumps(request) + "\n").encode())
                    await process.stdin.drain()
                except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                    msg = "Kokoro worker pipe closed"
                    raise RuntimeError(msg) from exc
            data = await asyncio.wait_for(future, TIMEOUT)
            if data.get("ok") is not True:
                msg = f"Kokoro synthesis failed: {data.get('error')}"
                raise RuntimeError(msg)
            return data
        finally:
            self.pending.pop(key, None)

    async def stop(self) -> None:
        process, reader, ready, stderr_task = (
            self.process,
            self.reader,
            self.ready,
            self._stderr_task,
        )
        self.process = None
        self.reader = None
        self.ready = None
        self._stderr_task = None
        if ready is not None and not ready.done():
            ready.cancel()
        if process is not None:
            if process.stdin is not None:
                process.stdin.close()
            try:
                await asyncio.wait_for(process.wait(), ENCODE_TIMEOUT)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                if process.returncode is None:
                    with contextlib.suppress(ProcessLookupError):
                        process.kill()
                await process.wait()
            except BaseException:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                if process.returncode is None:
                    with contextlib.suppress(ProcessLookupError):
                        process.kill()
                with contextlib.suppress(BaseException):
                    await process.wait()
                raise
        if reader is not None:
            await asyncio.gather(reader, return_exceptions=True)
        if stderr_task is not None:
            if not stderr_task.done():
                stderr_task.cancel()
            await asyncio.gather(stderr_task, return_exceptions=True)

    async def close(self) -> None:
        async with self.lock:
            await self.stop()
