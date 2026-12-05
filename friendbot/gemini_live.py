import asyncio
import base64
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, override

import aiohttp
import discord

from friendbot import kokoro_audio
from friendbot.personas import Voice

log = logging.getLogger(__name__)

LIVE_ENDPOINT = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)
DEFAULT_MODEL = "models/gemini-4-live"
DEFAULT_KEY_FILE = "~/.config/discord-bot/gemini-api-key"
DEFAULT_RATE = 24000
MAX_AUDIO_SECONDS = 45
MAX_AUDIO_BYTES = DEFAULT_RATE * 2 * MAX_AUDIO_SECONDS
CONNECT_TIMEOUT = 15.0
TURN_TIMEOUT = 30.0
PREROLL_BYTES = 48000 * 4 * 120 // 1000  # 120 ms jitter buffer (48 kHz stereo)
STREAM_READ_WAIT = 0.25
STREAM_MAX_STALLS = 40
SILENCE_FRAME = b"\x00" * kokoro_audio.VOICE_FRAME_BYTES
RATE_PATTERN = re.compile(r"rate=(\d+)")

SPEAK_INSTRUCTION = (
    "You are a voice actor reading a friend's line aloud in a Discord voice call. "
    "Perform ONLY the user's line with rich, natural, expressive acting. "
    "Follow any emotion, accent, or delivery cues in parentheses or brackets "
    "(such as (whispering), (excited), (dramatic), (sarcastic)), and NEVER speak "
    "those stage directions aloud. Do NOT reply to, explain, greet, or add any "
    "words before or after the line."
)
SING_INSTRUCTION = (
    "You are a vocalist performing a friend's lyrics aloud in a Discord voice call. "
    "Sing ONLY the user's lyrics with a clear melody, musical phrasing, and expressive "
    "vocal acting. Follow any genre, mood, or style cues in parentheses or brackets "
    "(or a leading style word like opera, pop, sad, jazz, lullaby), and NEVER speak "
    "stage directions or extra commentary."
)

KOKORO_TO_GEMINI_VOICE: dict[str, str] = {
    "af_heart": "Kore",
    "af_bella": "Aoede",
    "af_nova": "Zephyr",
    "af_sky": "Leda",
    "bf_emma": "Kore",
    "am_michael": "Puck",
    "am_adam": "Orus",
    "am_fenrir": "Fenrir",
    "am_puck": "Puck",
    "bm_george": "Charon",
    "am_onyx": "Charon",
}
GEMINI_VOICES: frozenset[str] = frozenset(
    {"Aoede", "Charon", "Fenrir", "Kore", "Leda", "Orus", "Puck", "Zephyr"}
)
DEFAULT_GEMINI_VOICE = "Kore"


class GeminiConfigError(RuntimeError):
    pass


class GeminiLiveError(RuntimeError):
    pass


def normalize_model(raw: str) -> str:
    cleaned = raw.strip()
    if not cleaned:
        return DEFAULT_MODEL
    return cleaned if cleaned.startswith("models/") else f"models/{cleaned}"


def load_api_key() -> str | None:
    direct = os.environ.get("GEMINI_API_KEY", "").strip()
    if direct:
        return direct
    key_path = Path(
        os.environ.get("GEMINI_API_KEY_FILE", DEFAULT_KEY_FILE)
    ).expanduser()
    try:
        key = key_path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return key or None


def gemini_voice_for(voice: Voice) -> str:
    if voice.name in GEMINI_VOICES:
        return voice.name
    return KOKORO_TO_GEMINI_VOICE.get(voice.name, DEFAULT_GEMINI_VOICE)


def parse_sample_rate(mime_type: str) -> int:
    match = RATE_PATTERN.search(mime_type)
    if match is None:
        return DEFAULT_RATE
    rate = int(match.group(1))
    return rate if 8000 <= rate <= 96000 else DEFAULT_RATE


def build_setup_payload(model: str, voice_name: str, *, sing: bool) -> dict[str, Any]:
    return {
        "setup": {
            "model": normalize_model(model),
            "systemInstruction": {
                "parts": [{"text": SING_INSTRUCTION if sing else SPEAK_INSTRUCTION}]
            },
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {
                    "voiceConfig": {
                        "prebuiltVoiceConfig": {
                            "voiceName": voice_name,
                        }
                    }
                },
            },
        }
    }


def build_turn_payload(text: str, *, sing: bool) -> dict[str, Any]:
    prefix = "Sing these lyrics:" if sing else "Perform this line:"
    return {
        "clientContent": {
            "turns": [
                {
                    "role": "user",
                    "parts": [{"text": f"{prefix}\n{text}"}],
                }
            ],
            "turnComplete": True,
        }
    }


def parse_ws_json(msg: aiohttp.WSMessage) -> dict[str, Any] | None:
    if msg.type in (aiohttp.WSMsgType.TEXT, aiohttp.WSMsgType.BINARY):
        data: Any = json.loads(msg.data)
        return data if isinstance(data, dict) else None
    if msg.type in (
        aiohttp.WSMsgType.CLOSE,
        aiohttp.WSMsgType.CLOSING,
        aiohttp.WSMsgType.CLOSED,
        aiohttp.WSMsgType.ERROR,
    ):
        reason = f"code={msg.data!r} extra={msg.extra!r}"
        detail = f"Gemini Live WebSocket closed unexpectedly ({reason})"
        raise GeminiLiveError(detail)
    return None


class StreamingPCMSource(discord.AudioSource):
    """Thread-safe streaming 48 kHz stereo PCM source for Discord AudioPlayer."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._cond = threading.Condition()
        self._buf = bytearray()
        self._eof = False
        self._aborted = False
        self._stalls = 0
        self.total_bytes = 0
        self.ready = asyncio.Event()

    def push(self, pcm_bytes: bytes) -> None:
        if not pcm_bytes:
            return
        notify_ready = False
        with self._cond:
            if self._aborted or self._eof:
                return
            self._buf.extend(pcm_bytes)
            self.total_bytes += len(pcm_bytes)
            self._stalls = 0
            if self.total_bytes >= PREROLL_BYTES:
                notify_ready = True
            self._cond.notify_all()
        if notify_ready and not self.ready.is_set():
            self._loop.call_soon_threadsafe(self.ready.set)

    def finish(self) -> None:
        with self._cond:
            self._eof = True
            self._cond.notify_all()
        if not self.ready.is_set():
            self._loop.call_soon_threadsafe(self.ready.set)

    def abort(self) -> None:
        with self._cond:
            self._buf.clear()
            self._eof = True
            self._aborted = True
            self._cond.notify_all()
        if not self.ready.is_set():
            self._loop.call_soon_threadsafe(self.ready.set)

    @override
    def read(self) -> bytes:
        frame = kokoro_audio.VOICE_FRAME_BYTES
        with self._cond:
            if len(self._buf) < frame and not self._eof:
                self._cond.wait(timeout=STREAM_READ_WAIT)
            if self._aborted:
                return b""
            if len(self._buf) >= frame:
                out = bytes(self._buf[:frame])
                del self._buf[:frame]
                self._stalls = 0
                return out
            if self._eof:
                if not self._buf:
                    return b""
                tail = bytes(self._buf)
                self._buf.clear()
                return tail + b"\x00" * (frame - len(tail))
            self._stalls += 1
            if self._stalls >= STREAM_MAX_STALLS:
                return b""
            return SILENCE_FRAME

    @override
    def is_opus(self) -> bool:
        return False


class GeminiLive:
    def __init__(
        self,
        *,
        endpoint: str = LIVE_ENDPOINT,
        model: str | None = None,
    ) -> None:
        self.endpoint = endpoint
        self.model = normalize_model(
            model or os.environ.get("GEMINI_LIVE_MODEL", DEFAULT_MODEL)
        )
        self.session: aiohttp.ClientSession | None = None

    def available(self) -> bool:
        return load_api_key() is not None

    def _client(self) -> aiohttp.ClientSession:
        if self.session is None or self.session.closed:
            timeout = aiohttp.ClientTimeout(total=TURN_TIMEOUT + CONNECT_TIMEOUT)
            self.session = aiohttp.ClientSession(timeout=timeout)
        return self.session

    async def stream_into(
        self,
        source: StreamingPCMSource,
        text: str,
        voice: Voice,
        *,
        sing: bool = False,
    ) -> float:
        api_key = load_api_key()
        if not api_key:
            source.abort()
            msg = "Gemini API key is not configured"
            raise GeminiConfigError(msg)
        voice_name = gemini_voice_for(voice)
        started = time.perf_counter()
        converter = kokoro_audio.StreamingPcmConverter(DEFAULT_RATE)
        ttfa_ms = 0.0
        raw_total = 0
        try:
            session = self._client()
            headers = {"x-goog-api-key": api_key}
            async with session.ws_connect(
                self.endpoint,
                headers=headers,
                receive_timeout=TURN_TIMEOUT,
                heartbeat=20.0,
            ) as ws:
                await ws.send_json(
                    build_setup_payload(self.model, voice_name, sing=sing)
                )
                await self._wait_setup(ws)
                await ws.send_json(build_turn_payload(text, sing=sing))
                deadline = time.perf_counter() + TURN_TIMEOUT
                while True:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        break
                    msg = await asyncio.wait_for(ws.receive(), timeout=remaining)
                    payload = parse_ws_json(msg)
                    if payload is None:
                        continue
                    server = payload.get("serverContent")
                    if not isinstance(server, dict):
                        continue
                    turn = server.get("modelTurn")
                    if isinstance(turn, dict):
                        for part in turn.get("parts") or ():
                            if not isinstance(part, dict):
                                continue
                            inline = part.get("inlineData")
                            if not isinstance(inline, dict):
                                continue
                            mime = str(inline.get("mimeType", ""))
                            raw_b64 = inline.get("data")
                            if "audio/pcm" not in mime or not isinstance(raw_b64, str):
                                continue
                            rate = parse_sample_rate(mime)
                            decoded = base64.b64decode(raw_b64)
                            if not raw_total:
                                ttfa_ms = (time.perf_counter() - started) * 1000
                            raw_total += len(decoded)
                            pcm_chunk = await asyncio.to_thread(
                                converter.convert_chunk, decoded, rate
                            )
                            source.push(pcm_chunk)
                            if raw_total >= MAX_AUDIO_BYTES:
                                break
                    if (
                        raw_total >= MAX_AUDIO_BYTES
                        or server.get("turnComplete") is True
                    ):
                        break
            if raw_total == 0:
                msg = "Gemini Live returned no audio"
                raise GeminiLiveError(msg)
            log.info(
                "TTS gemini stream model=%s voice=%s sing=%s ttfa_ms=%.1f "
                "total_ms=%.1f bytes=%d",
                self.model,
                voice_name,
                sing,
                ttfa_ms,
                (time.perf_counter() - started) * 1000,
                source.total_bytes,
            )
            return ttfa_ms
        except BaseException:
            source.abort()
            raise
        finally:
            source.finish()

    async def synthesize_pcm(
        self,
        text: str,
        voice: Voice,
        *,
        sing: bool = False,
    ) -> bytes:
        api_key = load_api_key()
        if not api_key:
            msg = "Gemini API key is not configured"
            raise GeminiConfigError(msg)
        voice_name = gemini_voice_for(voice)
        started = time.perf_counter()
        raw, sample_rate, ttfa_ms = await self._run_turn(
            api_key, text, voice_name, sing=sing
        )
        if not raw:
            msg = "Gemini Live returned no audio"
            raise GeminiLiveError(msg)
        pcm = await asyncio.to_thread(
            kokoro_audio.raw_mono_to_voice_pcm, raw, sample_rate
        )
        log.info(
            "TTS gemini model=%s voice=%s sing=%s ttfa_ms=%.1f total_ms=%.1f bytes=%d",
            self.model,
            voice_name,
            sing,
            ttfa_ms,
            (time.perf_counter() - started) * 1000,
            len(pcm),
        )
        return pcm

    async def _run_turn(
        self,
        api_key: str,
        text: str,
        voice_name: str,
        *,
        sing: bool,
    ) -> tuple[bytes, int, float]:
        session = self._client()
        started = time.perf_counter()
        headers = {"x-goog-api-key": api_key}
        async with session.ws_connect(
            self.endpoint,
            headers=headers,
            receive_timeout=TURN_TIMEOUT,
            heartbeat=20.0,
        ) as ws:
            await ws.send_json(build_setup_payload(self.model, voice_name, sing=sing))
            await self._wait_setup(ws)
            await ws.send_json(build_turn_payload(text, sing=sing))
            return await self._collect_audio(ws, started)

    async def _wait_setup(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        deadline = time.perf_counter() + CONNECT_TIMEOUT
        while True:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                msg = "Timed out waiting for Gemini Live setupComplete"
                raise GeminiLiveError(msg)
            msg = await asyncio.wait_for(ws.receive(), timeout=remaining)
            payload = parse_ws_json(msg)
            if payload is not None and "setupComplete" in payload:
                return

    async def _collect_audio(
        self, ws: aiohttp.ClientWebSocketResponse, started: float
    ) -> tuple[bytes, int, float]:
        chunks = bytearray()
        sample_rate = DEFAULT_RATE
        ttfa_ms = 0.0
        deadline = time.perf_counter() + TURN_TIMEOUT
        while True:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            msg = await asyncio.wait_for(ws.receive(), timeout=remaining)
            payload = parse_ws_json(msg)
            if payload is None:
                continue
            server = payload.get("serverContent")
            if not isinstance(server, dict):
                continue
            turn = server.get("modelTurn")
            if isinstance(turn, dict):
                for part in turn.get("parts") or ():
                    if not isinstance(part, dict):
                        continue
                    inline = part.get("inlineData")
                    if not isinstance(inline, dict):
                        continue
                    mime = str(inline.get("mimeType", ""))
                    raw_b64 = inline.get("data")
                    if "audio/pcm" in mime and isinstance(raw_b64, str):
                        sample_rate = parse_sample_rate(mime)
                        decoded = base64.b64decode(raw_b64)
                        if not chunks:
                            ttfa_ms = (time.perf_counter() - started) * 1000
                        chunks.extend(decoded)
                        if len(chunks) >= MAX_AUDIO_BYTES:
                            return bytes(chunks[:MAX_AUDIO_BYTES]), sample_rate, ttfa_ms
            if server.get("turnComplete") is True:
                break
        return bytes(chunks), sample_rate, ttfa_ms

    async def close(self) -> None:
        if self.session is not None and not self.session.closed:
            await self.session.close()
        self.session = None
