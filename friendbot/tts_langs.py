from __future__ import annotations

import re

from friendbot import conlangs
from friendbot.tts_presets import alias_map

TRANSLATE_LANGUAGES: dict[str, str] = {
    **alias_map(
        {
            "English": "en eng english en-us",
            "British English": "en-gb uk british",
            "Chinese (Mandarin)": "zh zh-cn chinese",
            "Simplified Chinese": "zh-hans",
            "Traditional Chinese": "zh-tw zh-hant",
            "Mandarin Chinese": "cmn mandarin",
            "Cantonese": "yue zh-hk hk cantonese",
            "Japanese": "ja jp jpn japanese",
            "Korean": "ko kr kor korean",
            "Spanish": "es esp spanish espanol español",
            "French": "fr fra fr-fr french francais français",
            "German": "de deu ger german deutsch",
            "Italian": "it ita italian italiano",
            "Portuguese": "pt por portuguese",
            "Brazilian Portuguese": "pt-br",
            "Russian": "ru rus russian",
            "Arabic": "ar ara arabic",
            "Hindi": "hi hin hindi",
            "Thai": "th tha thai",
            "Vietnamese": "vi vie vietnamese",
            "Indonesian": "id ind indonesian",
            "Malay": "ms msa malay",
            "Tagalog": "tl tagalog",
            "Filipino": "fil filipino",
            "Dutch": "nl nld dutch",
            "Polish": "pl pol polish",
            "Turkish": "tr tur turkish",
            "Swedish": "sv swe swedish",
            "Norwegian": "no nor norwegian",
            "Danish": "da dan danish",
            "Finnish": "fi fin finnish",
            "Greek": "el gre greek",
            "Hebrew": "he heb hebrew",
            "Ukrainian": "ukr ukrainian",
            "Czech": "cs cze czech",
            "Romanian": "ro ron romanian",
            "Hungarian": "hu hun hungarian",
            "Tamil": "ta tamil",
            "Bengali": "bn bengali",
            "Urdu": "ur urdu",
            "Persian": "fa persian farsi",
            "Swahili": "sw swahili",
            "Latin": "la latin",
            "Esperanto": "eo esperanto",
            "Pirate": "pirate",
            "Shakespearean English": "shakespeare",
        }
    ),
    **conlangs.conlang_aliases_map(),
}
_MULTIWORD_LANGS = "|".join(re.escape(n) for n in conlangs.multiword_conlang_names())
_LANG_ATOM = (
    rf"(?:{_MULTIWORD_LANGS}|x-[A-Za-z]{{2,10}}|[A-Za-z]{{2,20}}(?:[-'][A-Za-z]{{1,12}})?)"
    if _MULTIWORD_LANGS
    else r"(?:x-[A-Za-z]{2,10}|[A-Za-z]{2,20}(?:[-'][A-Za-z]{1,12})?)"
)
_LANG_PAIR_PATTERN = re.compile(
    rf"^({_LANG_ATOM})\s*(?:->|=>|>|:)\s*({_LANG_ATOM})(?:\s+(.*))?$",
    re.IGNORECASE | re.DOTALL,
)
_FROM_TO_PATTERN = re.compile(
    rf"^(?:from\s+)?({_LANG_ATOM})\s+to\s+({_LANG_ATOM})(?:\s+(.*))?$",
    re.IGNORECASE | re.DOTALL,
)
_TO_LANG_PATTERN = re.compile(
    rf"^to\s+({_LANG_ATOM})(?:\s+(.*))?$",
    re.IGNORECASE | re.DOTALL,
)
_LEADING_MULTIWORD_PATTERN = (
    re.compile(rf"^({_MULTIWORD_LANGS})(?:\s+(.*))?$", re.IGNORECASE | re.DOTALL)
    if _MULTIWORD_LANGS
    else None
)


def _norm_lang_token(token: str) -> str:
    cleaned = token.strip().casefold().replace("\u2019", "'").replace("_", "-")
    return " ".join(cleaned.split())


def is_known_language(token: str) -> bool:
    norm = _norm_lang_token(token)
    return (
        norm in TRANSLATE_LANGUAGES
        or norm.replace(" ", "-") in TRANSLATE_LANGUAGES
        or norm.replace("'", "") in TRANSLATE_LANGUAGES
    )


def canonical_language_name(raw: str) -> str:
    norm = _norm_lang_token(raw)
    return (
        TRANSLATE_LANGUAGES.get(norm)
        or TRANSLATE_LANGUAGES.get(norm.replace(" ", "-"))
        or TRANSLATE_LANGUAGES.get(norm.replace("'", ""))
        or raw.strip()
    )


def _match_explicit_pair(stripped: str) -> tuple[str, str, str] | None:
    pair = _LANG_PAIR_PATTERN.match(stripped)
    if pair is not None:
        src, dst = pair.group(1), pair.group(2)
        if is_known_language(src) or is_known_language(dst):
            return src, dst, (pair.group(3) or "").strip()
    from_to = _FROM_TO_PATTERN.match(stripped)
    if from_to is not None:
        src, dst = from_to.group(1), from_to.group(2)
        if is_known_language(src) and is_known_language(dst):
            return src, dst, (from_to.group(3) or "").strip()
    return None


def parse_translate_spec(raw: str) -> tuple[str, str, str]:
    """Parse all-way translate input into ``(source_lang, target_lang, body)``."""
    stripped = raw.strip()
    if not stripped:
        return "", "", ""
    explicit = _match_explicit_pair(stripped)
    if explicit is not None:
        return explicit
    to_match = _TO_LANG_PATTERN.match(stripped)
    if to_match is not None:
        return "", to_match.group(1), (to_match.group(2) or "").strip()
    if _LEADING_MULTIWORD_PATTERN is not None:
        mw = _LEADING_MULTIWORD_PATTERN.match(stripped)
        if mw is not None:
            return "", mw.group(1), (mw.group(2) or "").strip()
    parts = stripped.split(None, 1)
    if is_known_language(parts[0]):
        return "", parts[0], parts[1].strip() if len(parts) > 1 else ""
    return "", "english", stripped


def parse_translate_input(raw: str) -> tuple[str, str]:
    _, target, body = parse_translate_spec(raw)
    return target, body
