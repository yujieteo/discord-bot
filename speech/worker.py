# ruff: noqa: RUF001
import argparse
import asyncio
import base64
import importlib
import io
import json
import logging
import math
import os
import re
import struct
import sys
import time
import wave
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

try:
    from speech import conlang_g2p
except ImportError:  # pragma: no cover - direct execution via `python speech/worker.py`
    import conlang_g2p  # type: ignore[import-not-found,no-redef]


def load_engine(assets: Path, threads: int) -> Any:
    runtime = importlib.import_module("onnxruntime")
    kokoro = importlib.import_module("kokoro_onnx")
    options = runtime.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = runtime.InferenceSession(
        str(assets / "kokoro-v1.0.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    return kokoro.Kokoro.from_session(session, str(assets / "voices-v1.0.bin"))


LOGGER = logging.getLogger(__name__)
MAX_TEXT = 4000
MAX_LINE = 32768
MAX_THREADS = 8
MIN_SPEED = 0.5
MAX_SPEED = 2
MAX_PENDING = 4
BINARY_FRAME_MAGIC = b"\x00CAPYBIN\n"
REQUEST_ID_PATTERN = re.compile(r'"id"\s*:\s*(?:"([^"\\]*)"|(-?\d+))')
LANG_PATTERN = re.compile(r"^[a-zA-Z]{1,3}(?:-[a-zA-Z0-9]{2,8})?$")
ESPEAK_LANG_TAG_PATTERN = re.compile(r"\([a-z]{2,3}(?:-[a-z0-9]{2,8})?\)")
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

CANTONESE_MARKERS: frozenset[str] = frozenset(
    "屌撚咗喺唔冇嘅啲畀嘢嗰睇嚟係啩咁佢乜咩冚柒閪嚿啱諗揀搵嗌靚瞓黐"
)
CANTONESE_PHRASES: tuple[str, ...] = (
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

# Common Japanese words/kanji -> hiragana readings so Japanese text with everyday
# kanji reads naturally even in offline Kokoro without a heavy MeCab dictionary.
COMMON_JA_KANJI: tuple[tuple[str, str], ...] = (
    ("ありがとう", "ありがとう"),
    ("晩ご飯", "ばんごはん"),
    ("朝ご飯", "あさごはん"),
    ("昼ご飯", "ひるごはん"),
    ("ご飯", "ごはん"),
    ("大丈夫", "だいじょうぶ"),
    ("お元気", "おげんき"),
    ("元気", "げんき"),
    ("世界", "せかい"),
    ("日本", "にほん"),
    ("今日", "きょう"),
    ("明日", "あした"),
    ("昨日", "きのう"),
    ("本当", "ほんとう"),
    ("時間", "じかん"),
    ("友達", "ともだち"),
    ("家族", "かぞく"),
    ("先生", "せんせい"),
    ("学校", "がっこう"),
    ("仕事", "しごと"),
    ("電車", "でんしゃ"),
    ("夕食", "ゆうしょく"),
    ("好き", "すき"),
    ("食べ", "たべ"),
    ("飲み", "のみ"),
    ("見", "み"),
    ("行", "い"),
    ("来", "き"),
    ("私", "わたし"),
    ("僕", "ぼく"),
    ("俺", "おれ"),
    ("何", "なに"),
    ("誰", "だれ"),
    ("今", "いま"),
    ("人", "ひと"),
    ("猫", "ねこ"),
    ("犬", "いぬ"),
    ("水", "みず"),
    ("火", "ひ"),
    ("木", "き"),
    ("金", "かね"),
    ("山", "やま"),
    ("川", "かわ"),
    ("空", "そら"),
    ("雨", "あめ"),
    ("雪", "ゆき"),
    ("風", "かぜ"),
    ("花", "はな"),
    ("愛", "あい"),
    ("夢", "ゆめ"),
    ("声", "こえ"),
    ("歌", "うた"),
    ("夜", "よる"),
    ("朝", "あさ"),
    ("昼", "ひる"),
    ("一", "いち"),
    ("二", "に"),
    ("三", "さん"),
    ("四", "よん"),
    ("五", "ご"),
    ("六", "ろく"),
    ("七", "なな"),
    ("八", "はち"),
    ("九", "きゅう"),
    ("十", "じゅう"),
)

_KANA_DIGRAPHS: dict[str, str] = {
    "きゃ": "kʲa",
    "きゅ": "kʲɯ",
    "きょ": "kʲo",
    "ぎゃ": "ɡʲa",
    "ぎゅ": "ɡʲɯ",
    "ぎょ": "ɡʲo",
    "しゃ": "ɕa",
    "しゅ": "ɕɯ",
    "しょ": "ɕo",
    "しぇ": "ɕe",
    "じゃ": "ʥa",
    "じゅ": "ʥɯ",
    "じょ": "ʥo",
    "じぇ": "ʥe",
    "ちゃ": "tɕa",
    "ちゅ": "tɕɯ",
    "ちょ": "tɕo",
    "ちぇ": "tɕe",
    "ぢゃ": "ʥa",
    "ぢゅ": "ʥɯ",
    "ぢょ": "ʥo",
    "にゃ": "ɲa",
    "にゅ": "ɲɯ",
    "にょ": "ɲo",
    "ひゃ": "ça",
    "ひゅ": "çɯ",
    "ひょ": "ço",
    "びゃ": "bʲa",
    "びゅ": "bʲɯ",
    "びょ": "bʲo",
    "ぴゃ": "pʲa",
    "ぴゅ": "pʲɯ",
    "ぴょ": "pʲo",
    "みゃ": "mʲa",
    "みゅ": "mʲɯ",
    "みょ": "mʲo",
    "りゃ": "ɾʲa",
    "りゅ": "ɾʲɯ",
    "りょ": "ɾʲo",
    "ふぁ": "ɸa",
    "ふぃ": "ɸi",
    "ふぇ": "ɸe",
    "ふぉ": "ɸo",
    "てぃ": "ti",
    "でぃ": "di",
    "とぅ": "tɯ",
    "どぅ": "dɯ",
    "うぃ": "wi",
    "うぇ": "we",
    "うぉ": "wo",
    "つぁ": "tsa",
    "つぃ": "tsi",
    "つぇ": "tse",
    "つぉ": "tso",
    "ゔぁ": "ba",
    "ゔぃ": "bi",
    "ゔぇ": "be",
    "ゔぉ": "bo",
}

_KANA_MONOGRAPHS: dict[str, str] = {
    "あ": "a",
    "い": "i",
    "う": "ɯ",
    "え": "e",
    "お": "o",
    "ぁ": "a",
    "ぃ": "i",
    "ぅ": "ɯ",
    "ぇ": "e",
    "ぉ": "o",
    "か": "ka",
    "き": "ki",
    "く": "kɯ",
    "け": "ke",
    "こ": "ko",
    "が": "ɡa",
    "ぎ": "ɡi",
    "ぐ": "ɡɯ",
    "げ": "ɡe",
    "ご": "ɡo",
    "さ": "sa",
    "し": "ɕi",
    "す": "sɯ",
    "せ": "se",
    "そ": "so",
    "ざ": "za",
    "じ": "ʥi",
    "ず": "zɯ",
    "ぜ": "ze",
    "ぞ": "zo",
    "た": "ta",
    "ち": "tɕi",
    "つ": "tsɯ",
    "て": "te",
    "と": "to",
    "だ": "da",
    "ぢ": "ʥi",
    "づ": "zɯ",
    "で": "de",
    "ど": "do",
    "な": "na",
    "に": "ɲi",
    "ぬ": "nɯ",
    "ね": "ne",
    "の": "no",
    "は": "ha",
    "ひ": "çi",
    "ふ": "ɸɯ",
    "へ": "he",
    "ほ": "ho",
    "ば": "ba",
    "び": "bi",
    "ぶ": "bɯ",
    "べ": "be",
    "ぼ": "bo",
    "ぱ": "pa",
    "ぴ": "pi",
    "ぷ": "pɯ",
    "ぺ": "pe",
    "ぽ": "po",
    "ま": "ma",
    "み": "mi",
    "む": "mɯ",
    "め": "me",
    "も": "mo",
    "や": "ja",
    "ゆ": "jɯ",
    "よ": "jo",
    "ゃ": "ja",
    "ゅ": "jɯ",
    "ょ": "jo",
    "ら": "ɾa",
    "り": "ɾi",
    "る": "ɾɯ",
    "れ": "ɾe",
    "ろ": "ɾo",
    "わ": "wa",
    "ゐ": "i",
    "ゑ": "e",
    "を": "o",
    "ん": "ɴ",
    "ゔ": "bɯ",
    "っ": "ʔ",
    "ー": "ː",
}

_CJK_PUNCT_MAP: dict[str, str] = {
    "。": ". ",
    "！": "! ",
    "？": "? ",
    "，": ", ",
    "、": ", ",
    "；": "; ",
    "：": ": ",
    "（": " ",
    "）": " ",
    "「": " ",
    "」": " ",
    "『": " ",
    "』": " ",
    "【": " ",
    "】": " ",
    "《": " ",
    "》": " ",
    "　": " ",
}


def _char_script(ch: str) -> str:
    code = ord(ch)
    if (
        0xAC00 <= code <= 0xD7AF
        or 0x1100 <= code <= 0x11FF
        or 0x3130 <= code <= 0x318F
        or 0xA960 <= code <= 0xA97F
        or 0xD7B0 <= code <= 0xD7FF
    ):
        return "hangul"
    if (
        0x3040 <= code <= 0x309F
        or 0x30A0 <= code <= 0x30FF
        or 0x31F0 <= code <= 0x31FF
        or 0xFF65 <= code <= 0xFF9F
    ):
        return "kana"
    if (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0xF900 <= code <= 0xFAFF
        or 0x20000 <= code <= 0x2EBEF
    ):
        return "han"
    if ch in _CJK_PUNCT_MAP or ch in ".,!?;:-—…()[]\"' ":
        return "punct"
    return "other"


def has_cjk(text: str) -> bool:
    return any(_char_script(ch) in {"han", "kana", "hangul"} for ch in text)


def has_kana(text: str) -> bool:
    return any(_char_script(ch) == "kana" for ch in text)


def has_cantonese_markers(text: str) -> bool:
    if any(ch in CANTONESE_MARKERS for ch in text):
        return True
    return any(phrase in text for phrase in CANTONESE_PHRASES)


def katakana_to_hiragana(text: str) -> str:
    chars: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            chars.append(chr(code - 0x60))
        else:
            chars.append(ch)
    return "".join(chars)


def kana_to_ipa(text: str) -> str:
    """Convert Japanese Hiragana/Katakana directly into Kokoro-compatible IPA."""
    hira = katakana_to_hiragana(text)
    out: list[str] = []
    i = 0
    n = len(hira)
    while i < n:
        if i + 1 < n and hira[i : i + 2] in _KANA_DIGRAPHS:
            out.append(_KANA_DIGRAPHS[hira[i : i + 2]])
            i += 2
            continue
        ch = hira[i]
        # Topic particle は in greetings like こんにちは / こんばんは
        if (
            ch == "は"
            and i >= 4
            and hira[i - 4 : i + 1] in {"こんにちは", "こんばんは"}
        ):
            out.append("wa")
        elif ch in _KANA_MONOGRAPHS:
            out.append(_KANA_MONOGRAPHS[ch])
        elif ch in _CJK_PUNCT_MAP:
            out.append(_CJK_PUNCT_MAP[ch])
        i += 1
    return "".join(out)


def replace_common_ja_kanji(text: str) -> str:
    result = text
    for kanji, reading in COMMON_JA_KANJI:
        if kanji in result:
            result = result.replace(kanji, reading)
    return result


def split_script_runs(text: str) -> list[tuple[str, str]]:
    runs: list[tuple[str, str]] = []
    for ch in text:
        script = _char_script(ch)
        if runs and runs[-1][0] == script:
            runs[-1] = (script, runs[-1][1] + ch)
        else:
            runs.append((script, ch))
    return runs


def clean_espeak_ipa(ipa: str, lang: str) -> str:
    """Sanitize espeak-ng IPA for Kokoro's vocabulary (strip tags, fix dots/ä)."""
    cleaned = ESPEAK_LANG_TAG_PATTERN.sub(" ", ipa)
    cleaned = cleaned.replace("ä", "a").replace("\u031e", "")
    if lang == "cmn":
        cleaned = (
            cleaned.replace("ts.h", "ʈʂʰ")
            .replace("ts.", "ʈʂ")
            .replace("s.", "ʂ")
            .replace("z.", "ʐ")
            .replace("i.", "ɨ")
        )
        cleaned = re.sub(r"[1-5]", "", cleaned)
        cleaned = re.sub(r"(?<=[a-zA-Zɑɔɕɛəɨɯɲɳɴɸɹɻɽɾʂʃʈʊʋʌʒχʰʲ])\.", "", cleaned)
    elif lang == "yue":
        cleaned = re.sub(r"[1-6]", "", cleaned)
    return " ".join(cleaned.split())


def phonemize_multilingual(engine: Any, text: str, base_lang: str) -> str:
    """Phonemize mixed/CJK text cleanly into Kokoro IPA without 'chinese letter'."""
    is_ja_context = base_lang == "ja" or has_kana(text)
    prepared = replace_common_ja_kanji(text) if is_ja_context else text
    han_lang = (
        "yue" if (base_lang == "yue" or has_cantonese_markers(prepared)) else "cmn"
    )
    tokenizer = engine.tokenizer
    parts: list[str] = []
    for script, run in split_script_runs(prepared):
        if script == "punct":
            mapped = "".join(_CJK_PUNCT_MAP.get(ch, ch) for ch in run)
            if mapped.strip():
                parts.append(mapped.strip())
            continue
        if script == "kana":
            ipa = kana_to_ipa(run)
            if ipa:
                parts.append(ipa)
            continue
        if script == "hangul":
            raw_ipa = tokenizer.phonemize(run, lang="ko")
            ipa = clean_espeak_ipa(raw_ipa, "ko")
            if ipa:
                parts.append(ipa)
            continue
        if script == "han":
            raw_ipa = tokenizer.phonemize(run, lang=han_lang)
            ipa = clean_espeak_ipa(raw_ipa, han_lang)
            if ipa:
                parts.append(ipa)
            continue
        # Latin/numbers: use non-CJK base_lang so English words read naturally
        other_lang = (
            base_lang if base_lang not in {"cmn", "yue", "ja", "ko"} else "en-us"
        )
        raw_ipa = tokenizer.phonemize(run, lang=other_lang)
        ipa = clean_espeak_ipa(raw_ipa, other_lang)
        if ipa:
            parts.append(ipa)
    return " ".join(parts).strip()


def lang_for_voice(voice: str, explicit_lang: str | None = None) -> str:
    """Resolve kokoro-onnx language code from explicit lang or voice prefix."""
    if explicit_lang:
        cleaned = explicit_lang.strip().lower()
        if LANG_PATTERN.fullmatch(cleaned):
            return cleaned
    if len(voice) >= 2 and voice[0].lower() in VOICE_LANG_BY_PREFIX:
        return VOICE_LANG_BY_PREFIX[voice[0].lower()]
    return "en-us"


class BusyError(Exception):
    pass


class Worker:
    def __init__(self, loader: Callable[[], Any]) -> None:
        self._loader = loader
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._engine: Any = None
        self._pending = 0
        self._closed = False

    async def start(self) -> float:
        started = time.perf_counter()
        loop = asyncio.get_running_loop()
        self._engine = await loop.run_in_executor(self._executor, self._loader)
        return time.perf_counter() - started

    def _synthesize(
        self,
        text: str,
        voice: str,
        speed: float,
        lang: str | None = None,
        *,
        raw_bytes: bool = False,
    ) -> dict[str, object]:
        if self._engine is None:
            msg = "worker is not ready"
            raise RuntimeError(msg)
        resolved_lang = lang_for_voice(voice, lang)
        started = time.perf_counter()
        if conlang_g2p.is_conlang_code(resolved_lang):
            phonemes = conlang_g2p.text_to_kokoro_ipa(text, resolved_lang)
            if phonemes:
                samples, rate = self._engine.create(
                    phonemes,
                    voice=voice,
                    speed=speed,
                    lang="en-us",
                    is_phonemes=True,
                )
            else:
                samples, rate = self._engine.create(
                    text, voice=voice, speed=speed, lang="en-us"
                )
        elif (has_cjk(text) or resolved_lang in {"cmn", "yue", "ja", "ko"}) and hasattr(
            self._engine, "tokenizer"
        ):
            phonemes = phonemize_multilingual(self._engine, text, resolved_lang)
            if phonemes:
                samples, rate = self._engine.create(
                    phonemes,
                    voice=voice,
                    speed=speed,
                    lang=resolved_lang,
                    is_phonemes=True,
                )
            else:
                samples, rate = self._engine.create(
                    text, voice=voice, speed=speed, lang="en-us"
                )
        else:
            try:
                samples, rate = self._engine.create(
                    text, voice=voice, speed=speed, lang=resolved_lang
                )
            except Exception:
                if resolved_lang == "en-us":
                    raise
                LOGGER.warning(
                    "Kokoro lang=%s failed for voice=%s; retrying with en-us",
                    resolved_lang,
                    voice,
                )
                resolved_lang = "en-us"
                samples, rate = self._engine.create(
                    text, voice=voice, speed=speed, lang=resolved_lang
                )
        synthesis = time.perf_counter() - started
        pcm = (samples.clip(-1, 1) * 32767).astype("<i2").tobytes()
        output = io.BytesIO()
        with wave.open(output, "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(rate)
            audio.writeframes(pcm)
        wav_raw = output.getvalue()
        payload: dict[str, object] = (
            {"wav_bytes": wav_raw}
            if raw_bytes
            else {"wav_base64": base64.b64encode(wav_raw).decode("ascii")}
        )
        return {
            **payload,
            "sample_rate": rate,
            "lang": resolved_lang,
            "duration_secs": len(samples) / rate,
            "synthesis_secs": synthesis,
            "wav_encoding_secs": time.perf_counter() - started - synthesis,
        }

    async def synthesize(
        self,
        text: str,
        voice: str = "af_heart",
        speed: float = 1,
        lang: str | None = None,
        *,
        raw_bytes: bool = False,
    ) -> dict[str, object]:
        if self._closed or self._engine is None:
            msg = "worker is not ready"
            raise RuntimeError(msg)
        if not text.strip() or len(text) > MAX_TEXT:
            msg = "text must contain 1 to 4000 characters"
            raise ValueError(msg)
        if not math.isfinite(speed) or not MIN_SPEED <= speed <= MAX_SPEED:
            msg = "speed must be between 0.5 and 2"
            raise ValueError(msg)
        if self._pending >= MAX_PENDING:
            raise BusyError
        self._pending += 1
        queued = time.perf_counter()
        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(
            self._executor,
            self._timed_synthesize,
            text,
            voice,
            speed,
            lang,
            queued,
            raw_bytes,
        )
        future.add_done_callback(self._finished)
        return await asyncio.shield(future)

    def _finished(self, future: asyncio.Future[dict[str, object]]) -> None:
        self._pending -= 1
        if not future.cancelled():
            future.exception()

    def _timed_synthesize(
        self,
        text: str,
        voice: str,
        speed: float,
        lang: str | None,
        queued: float,
        raw_bytes: bool = False,
    ) -> dict[str, object]:
        queue_secs = time.perf_counter() - queued
        result = self._synthesize(text, voice, speed, lang, raw_bytes=raw_bytes)
        result["queue_secs"] = queue_secs
        return result

    async def close(self) -> None:
        self._closed = True
        await asyncio.to_thread(self._executor.shutdown, wait=True)
        self._engine = None


def emit(message: dict[str, object]) -> None:
    line = (json.dumps(message) + "\n").encode("utf-8")
    sys.stdout.buffer.write(line)
    sys.stdout.buffer.flush()


def emit_binary(header: dict[str, object], payload: bytes) -> None:
    """Emit zero-copy binary frame: magic + >II(hdr_len, wav_len) + json + raw wav."""
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    frame_meta = BINARY_FRAME_MAGIC + struct.pack(">II", len(hdr_bytes), len(payload))
    buf = sys.stdout.buffer
    buf.write(frame_meta)
    buf.write(hdr_bytes)
    buf.write(payload)
    buf.flush()


def parse_request(line: str) -> tuple[str | int, str, str, float, str | None]:
    raw: Any = json.loads(line)
    if not isinstance(raw, dict):
        raise TypeError
    candidate = raw.get("id")
    if not isinstance(candidate, (str, int)) or isinstance(candidate, bool):
        raise TypeError
    text = raw.get("text")
    voice = raw.get("voice", "af_heart")
    speed = raw.get("speed", 1)
    lang = raw.get("lang")
    if (
        not isinstance(text, str)
        or not isinstance(voice, str)
        or not isinstance(speed, (int, float))
        or isinstance(speed, bool)
        or (lang is not None and not isinstance(lang, str))
    ):
        raise TypeError
    return candidate, text, voice, speed, lang


def _wants_binary(line: str) -> bool:
    try:
        raw: Any = json.loads(line)
        return isinstance(raw, dict) and bool(raw.get("binary", False))
    except (json.JSONDecodeError, TypeError, ValueError):
        return False


async def respond(worker: Worker, line: str) -> None:
    request_id: str | int | None = None
    try:
        request_id, text, voice, speed, lang = parse_request(line)
        want_binary = _wants_binary(line)
        result = await worker.synthesize(
            text, voice, speed, lang, raw_bytes=want_binary
        )
        wav_raw = result.pop("wav_bytes", None)
        if want_binary and isinstance(wav_raw, (bytes, bytearray)):
            emit_binary({"id": request_id, "ok": True, **result}, bytes(wav_raw))
        else:
            emit({"id": request_id, "ok": True, **result})
    except BusyError:
        emit({"id": request_id, "ok": False, "error": "busy"})
    except (ValueError, TypeError):
        emit({"id": request_id, "ok": False, "error": "invalid_request"})
    except Exception:
        LOGGER.exception("speech synthesis failed")
        emit({"id": request_id, "ok": False, "error": "synthesis_failed"})


def extract_request_id(prefix: str) -> str | int | None:
    match = REQUEST_ID_PATTERN.search(prefix)
    if match is None:
        return None
    if match.group(1) is not None:
        return match.group(1)
    return int(match.group(2))


def read_request_line(
    stream: Any, max_chars: int = MAX_LINE
) -> tuple[str | None, bool]:
    chunk: str = stream.readline(max_chars + 1)
    if not chunk:
        return None, False
    if chunk.endswith("\n"):
        return chunk, len(chunk) > max_chars
    while True:
        rest: str = stream.readline(max_chars)
        if not rest or rest.endswith("\n"):
            break
    return chunk, True


async def serve(assets: Path, threads: int) -> None:
    worker = Worker(lambda: load_engine(assets, threads))
    try:
        startup = await worker.start()
        emit(
            {"ready": True, "startup_secs": startup, "provider": "CPUExecutionProvider"}
        )
        pending: set[asyncio.Task[None]] = set()
        while True:
            line, oversize = await asyncio.to_thread(read_request_line, sys.stdin)
            if line is None:
                break
            if oversize:
                emit(
                    {
                        "id": extract_request_id(line),
                        "ok": False,
                        "error": "request_too_large",
                    }
                )
                continue
            task = asyncio.create_task(respond(worker, line))
            pending.add(task)
            task.add_done_callback(pending.discard)
        if pending:
            await asyncio.gather(*pending)
    finally:
        await worker.close()


def default_threads() -> int:
    raw = os.environ.get("KOKORO_THREADS", "").strip()
    if raw:
        try:
            value = int(raw)
            return max(1, min(MAX_THREADS, value))
        except ValueError:
            pass
    return 2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--assets", type=Path, default=Path.home() / ".local/share/kokoro"
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=default_threads(),
        choices=range(1, MAX_THREADS + 1),
    )
    args = parser.parse_args()
    asyncio.run(serve(args.assets, args.threads))


if __name__ == "__main__":
    main()
