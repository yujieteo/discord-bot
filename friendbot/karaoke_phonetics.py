# ruff: noqa: RUF001
"""Singing-aware G2P romanizer and phonetic folding for Capyslop Karaoke.

Starts from raw phonological rules and morphological lattices rather than
character-by-character lookup tables:
- Korean: Unicode NFD Hangul Jamo decomposition + Korean Standard Pronunciation
  Law (표준발음법) finite-state transducer (palatalization, ㅎ-coalescence and
  deletion, liaison, complex-coda simplification, neutralization, nasalization,
  liquidization, and post-obstruent tensification).
- Japanese: Inline furigana parsing + Viterbi POS-transition morphological
  lattice with explicit singing/poetic heteronym candidates (gikun), contextual
  particle disambiguation (は→wa, へ→e, を→o, 何→nan/nani), and mora-accurate
  Hepburn/phoneme projection.
- Shared folding: Deterministic Unicode NFKC + diacritic/tone stripping +
  cross-script phonetic confusion-class folding used identically by both the
  search index and incoming queries.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReadingCandidate:
    """One plausible sung pronunciation for a token span."""

    reading: str
    romaji: str
    phonemes: str
    weight: float = 1.0
    note: str = ""


@dataclass(frozen=True)
class AnalyzedToken:
    """Span-aligned morphological & phonological analysis of one token."""

    surface: str
    char_start: int
    char_end: int
    reading: str
    romaji: str
    phonemes: str
    mora_count: int
    language: str
    pos: str = "UNK"
    alternatives: tuple[ReadingCandidate, ...] = ()

    @property
    def is_ambiguous(self) -> bool:
        return len(self.alternatives) > 1


@dataclass(frozen=True)
class AnalyzedPhrase:
    """Phonological analysis of a single lyric line or phrase."""

    surface: str
    language: str
    tokens: tuple[AnalyzedToken, ...]
    romaji: str
    phonemes: str
    mora_count: int


@dataclass(frozen=True)
class FoldedQuery:
    """Deterministic multi-key phonetic representation shared by index & query."""

    raw: str
    exact_folded: str
    phonetic_spaced: str
    phonetic_compact: str
    tokens: tuple[str, ...]
    phonetic_tokens: tuple[str, ...]


# ---------------------------------------------------------------------------
# Script detection
# ---------------------------------------------------------------------------


def is_hangul_syllable(ch: str) -> bool:
    code = ord(ch)
    return 0xAC00 <= code <= 0xD7A3


def is_hangul(ch: str) -> bool:
    code = ord(ch)
    return (
        0xAC00 <= code <= 0xD7A3 or 0x1100 <= code <= 0x11FF or 0x3130 <= code <= 0x318F
    )


def is_hiragana(ch: str) -> bool:
    code = ord(ch)
    return 0x3040 <= code <= 0x309F


def is_katakana(ch: str) -> bool:
    code = ord(ch)
    return 0x30A0 <= code <= 0x30FF or 0x31F0 <= code <= 0x31FF


def is_kana(ch: str) -> bool:
    return is_hiragana(ch) or is_katakana(ch)


def is_cjk_ideograph(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or code == 0x3005  # 々 iteration mark
    )


def detect_phrase_language(text: str) -> str:
    """Detect primary karaoke script language ('ja', 'ko', 'en', or 'mixed')."""
    n_hangul = 0
    n_kana = 0
    n_kanji = 0
    n_latin = 0
    for ch in text:
        if is_hangul(ch):
            n_hangul += 1
        elif is_kana(ch):
            n_kana += 1
        elif is_cjk_ideograph(ch):
            n_kanji += 1
        elif ch.isascii() and ch.isalpha():
            n_latin += 1

    if n_hangul > 0 and (n_kana + n_kanji) == 0:
        return "ko" if n_latin == 0 else "mixed"
    if (n_kana + n_kanji) > 0 and n_hangul == 0:
        return "ja" if n_latin == 0 else "mixed"
    if n_hangul > 0 and (n_kana + n_kanji) > 0:
        return "mixed"
    return "en"


def has_non_latin_script(text: str) -> bool:
    return any(is_hangul(c) or is_kana(c) or is_cjk_ideograph(c) for c in text)


# ---------------------------------------------------------------------------
# Korean Singing Phonology FST (표준발음법 from raw NFD Hangul Jamo)
# ---------------------------------------------------------------------------

_KO_LEADS: tuple[str, ...] = (
    "ㄱ",
    "ㄲ",
    "ㄴ",
    "ㄷ",
    "ㄸ",
    "ㄹ",
    "ㅁ",
    "ㅂ",
    "ㅃ",
    "ㅅ",
    "ㅆ",
    "ㅇ",
    "ㅈ",
    "ㅉ",
    "ㅊ",
    "ㅋ",
    "ㅌ",
    "ㅍ",
    "ㅎ",
)
_KO_VOWELS: tuple[str, ...] = (
    "ㅏ",
    "ㅐ",
    "ㅑ",
    "ㅒ",
    "ㅓ",
    "ㅔ",
    "ㅕ",
    "ㅖ",
    "ㅗ",
    "ㅘ",
    "ㅙ",
    "ㅚ",
    "ㅛ",
    "ㅜ",
    "ㅝ",
    "ㅞ",
    "ㅟ",
    "ㅠ",
    "ㅡ",
    "ㅢ",
    "ㅣ",
)
_KO_TAILS: tuple[str, ...] = (
    "",
    "ㄱ",
    "ㄲ",
    "ㄳ",
    "ㄴ",
    "ㄵ",
    "ㄶ",
    "ㄷ",
    "ㄹ",
    "ㄺ",
    "ㄻ",
    "ㄼ",
    "ㄽ",
    "ㄾ",
    "ㄿ",
    "ㅀ",
    "ㅁ",
    "ㅂ",
    "ㅄ",
    "ㅅ",
    "ㅆ",
    "ㅇ",
    "ㅈ",
    "ㅊ",
    "ㅋ",
    "ㅌ",
    "ㅍ",
    "ㅎ",
)
_KO_LEAD_IDX = {ch: i for i, ch in enumerate(_KO_LEADS)}
_KO_VOWEL_IDX = {ch: i for i, ch in enumerate(_KO_VOWELS)}
_KO_TAIL_IDX = {ch: i for i, ch in enumerate(_KO_TAILS)}

_KO_COMPLEX_SPLIT: dict[str, tuple[str, str]] = {
    "ㄳ": ("ㄱ", "ㅅ"),
    "ㄵ": ("ㄴ", "ㅈ"),
    "ㄶ": ("ㄴ", "ㅎ"),
    "ㄺ": ("ㄹ", "ㄱ"),
    "ㄻ": ("ㄹ", "ㅁ"),
    "ㄼ": ("ㄹ", "ㅂ"),
    "ㄽ": ("ㄹ", "ㅅ"),
    "ㄾ": ("ㄹ", "ㅌ"),
    "ㄿ": ("ㄹ", "ㅍ"),
    "ㅀ": ("ㄹ", "ㅎ"),
    "ㅄ": ("ㅂ", "ㅅ"),
}

# Standard coda simplification before consonant or phrase-final (§10-11)
_KO_COMPLEX_SIMPLIFY: dict[str, str] = {
    "ㄳ": "ㄱ",
    "ㄵ": "ㄴ",
    "ㄶ": "ㄴ",
    "ㄺ": "ㄱ",
    "ㄻ": "ㅁ",
    "ㄼ": "ㄹ",
    "ㄽ": "ㄹ",
    "ㄾ": "ㄹ",
    "ㄿ": "ㅂ",
    "ㅀ": "ㄹ",
    "ㅄ": "ㅂ",
}

_KO_NEUTRALIZE: dict[str, str] = {
    "ㄱ": "ㄱ",
    "ㄲ": "ㄱ",
    "ㅋ": "ㄱ",
    "ㄷ": "ㄷ",
    "ㅅ": "ㄷ",
    "ㅆ": "ㄷ",
    "ㅈ": "ㄷ",
    "ㅊ": "ㄷ",
    "ㅌ": "ㄷ",
    "ㅎ": "ㄷ",
    "ㅂ": "ㅂ",
    "ㅍ": "ㅂ",
    "ㄴ": "ㄴ",
    "ㄹ": "ㄹ",
    "ㅁ": "ㅁ",
    "ㅇ": "ㅇ",
    "": "",
}

_KO_ASPIRATE: dict[str, str] = {
    "ㄱ": "ㅋ",
    "ㄷ": "ㅌ",
    "ㅂ": "ㅍ",
    "ㅈ": "ㅊ",
}

_KO_TENSIFY: dict[str, str] = {
    "ㄱ": "ㄲ",
    "ㄷ": "ㄸ",
    "ㅂ": "ㅃ",
    "ㅅ": "ㅆ",
    "ㅈ": "ㅉ",
}

_KO_NASALIZE_OBSTRUENT: dict[str, str] = {
    "ㄱ": "ㅇ",
    "ㄷ": "ㄴ",
    "ㅂ": "ㅁ",
}

_KO_LEAD_ROMAJI: dict[str, str] = {
    "ㄱ": "g",
    "ㄲ": "kk",
    "ㄴ": "n",
    "ㄷ": "d",
    "ㄸ": "tt",
    "ㄹ": "r",
    "ㅁ": "m",
    "ㅂ": "b",
    "ㅃ": "pp",
    "ㅅ": "s",
    "ㅆ": "ss",
    "ㅇ": "",
    "ㅈ": "j",
    "ㅉ": "jj",
    "ㅊ": "ch",
    "ㅋ": "k",
    "ㅌ": "t",
    "ㅍ": "p",
    "ㅎ": "h",
}

_KO_VOWEL_ROMAJI: dict[str, str] = {
    "ㅏ": "a",
    "ㅐ": "ae",
    "ㅑ": "ya",
    "ㅒ": "yae",
    "ㅓ": "eo",
    "ㅔ": "e",
    "ㅕ": "yeo",
    "ㅖ": "ye",
    "ㅗ": "o",
    "ㅘ": "wa",
    "ㅙ": "wae",
    "ㅚ": "oe",
    "ㅛ": "yo",
    "ㅜ": "u",
    "ㅝ": "wo",
    "ㅞ": "we",
    "ㅟ": "wi",
    "ㅠ": "yu",
    "ㅡ": "eu",
    "ㅢ": "ui",
    "ㅣ": "i",
}

_KO_TAIL_ROMAJI: dict[str, str] = {
    "": "",
    "ㄱ": "k",
    "ㄴ": "n",
    "ㄷ": "t",
    "ㄹ": "l",
    "ㅁ": "m",
    "ㅂ": "p",
    "ㅇ": "ng",
}

_KO_LEAD_IPA: dict[str, str] = {
    "ㄱ": "k",
    "ㄲ": "k͈",
    "ㄴ": "n",
    "ㄷ": "t",
    "ㄸ": "t͈",
    "ㄹ": "ɾ",
    "ㅁ": "m",
    "ㅂ": "p",
    "ㅃ": "p͈",
    "ㅅ": "s",
    "ㅆ": "s͈",
    "ㅇ": "",
    "ㅈ": "tɕ",
    "ㅉ": "tɕ͈",
    "ㅊ": "tɕʰ",
    "ㅋ": "kʰ",
    "ㅌ": "tʰ",
    "ㅍ": "pʰ",
    "ㅎ": "h",
}

_KO_VOWEL_IPA: dict[str, str] = {
    "ㅏ": "a",
    "ㅐ": "ɛ",
    "ㅑ": "ja",
    "ㅒ": "jɛ",
    "ㅓ": "ʌ",
    "ㅔ": "e",
    "ㅕ": "jʌ",
    "ㅖ": "je",
    "ㅗ": "o",
    "ㅘ": "wa",
    "ㅙ": "wɛ",
    "ㅚ": "ø",
    "ㅛ": "jo",
    "ㅜ": "u",
    "ㅝ": "wʌ",
    "ㅞ": "we",
    "ㅟ": "y",
    "ㅠ": "ju",
    "ㅡ": "ɯ",
    "ㅢ": "ɰi",
    "ㅣ": "i",
}

_KO_TAIL_IPA: dict[str, str] = {
    "": "",
    "ㄱ": "k̚",
    "ㄴ": "n",
    "ㄷ": "t̚",
    "ㄹ": "l",
    "ㅁ": "m",
    "ㅂ": "p̚",
    "ㅇ": "ŋ",
}


def decompose_hangul_syllable(ch: str) -> tuple[str, str, str]:
    """Decompose a precomposed Hangul syllable (U+AC00..U+D7A3) into (L, V, T)."""
    code = ord(ch) - 0xAC00
    l_idx = code // 588
    v_idx = (code % 588) // 28
    t_idx = code % 28
    return _KO_LEADS[l_idx], _KO_VOWELS[v_idx], _KO_TAILS[t_idx]


def compose_hangul_syllable(lead: str, vowel: str, tail: str) -> str:
    """Recompose (L, V, T) Jamo back into a Hangul syllable."""
    l_idx = _KO_LEAD_IDX[lead]
    v_idx = _KO_VOWEL_IDX[vowel]
    t_idx = _KO_TAIL_IDX[tail]
    return chr(0xAC00 + (l_idx * 21 + v_idx) * 28 + t_idx)


def apply_korean_phonology(hangul_word: str) -> tuple[str, str, str]:
    """Run 표준발음법 FST over a Hangul word.

    Returns ``(pronounced_hangul, singable_romaji, ipa_phonemes)``.
    """
    syls: list[list[str]] = [
        list(decompose_hangul_syllable(ch))
        for ch in hangul_word
        if is_hangul_syllable(ch)
    ]
    if not syls:
        return hangul_word, hangul_word, hangul_word

    n = len(syls)
    # Track explicit post-ㄹ tensification triggers (e.g. 읽고 -> 일꼬)
    force_tensify_next: list[bool] = [False] * n

    # Pass 1: Palatalization (§17), ㅎ-coalescence/deletion (§12), Liaison (§13-14)
    for i in range(n - 1):
        _l1, _v1, t1 = syls[i]
        l2, v2, _t2 = syls[i + 1]
        if not t1:
            continue

        # 1a. Palatalization before 이/히/여
        if t1 in ("ㄷ", "ㅌ") and l2 == "ㅇ" and v2 in ("ㅣ", "ㅕ"):
            syls[i][2] = ""
            syls[i + 1][0] = "ㅈ" if t1 == "ㄷ" else "ㅊ"
            continue
        if t1 == "ㄷ" and l2 == "ㅎ" and v2 == "ㅣ":
            syls[i][2] = ""
            syls[i + 1][0] = "ㅊ"
            continue
        if t1 == "ㄾ" and l2 == "ㅇ" and v2 == "ㅣ":
            syls[i][2] = "ㄹ"
            syls[i + 1][0] = "ㅊ"
            continue

        # 1b. ㅎ / ㄶ / ㅀ coda rules (§12)
        if t1 in ("ㅎ", "ㄶ", "ㅀ"):
            rem = "" if t1 == "ㅎ" else ("ㄴ" if t1 == "ㄶ" else "ㄹ")
            if l2 in ("ㄱ", "ㄷ", "ㅈ"):
                syls[i][2] = rem
                syls[i + 1][0] = _KO_ASPIRATE[l2]
                continue
            if l2 == "ㅅ":
                syls[i][2] = rem
                syls[i + 1][0] = "ㅆ"
                continue
            if l2 == "ㅇ":
                # ㅎ drops before vowel; remaining ㄴ/ㄹ liaises into next onset!
                if rem:
                    syls[i][2] = ""
                    syls[i + 1][0] = rem
                else:
                    syls[i][2] = ""
                continue
            if l2 == "ㄴ":
                syls[i][2] = "ㄴ" if t1 in ("ㅎ", "ㄶ") else "ㄹ"
                continue

        # 1c. Obstruent coda + ㅎ onset aspiration (§12.1)
        if l2 == "ㅎ":
            if t1 in ("ㄱ", "ㅋ", "ㄲ"):
                syls[i][2] = ""
                syls[i + 1][0] = "ㅋ"
                continue
            if t1 in ("ㄷ", "ㅅ", "ㅆ", "ㅌ"):
                syls[i][2] = ""
                syls[i + 1][0] = "ㅌ"
                continue
            if t1 in ("ㅈ", "ㅊ"):
                syls[i][2] = ""
                syls[i + 1][0] = "ㅊ"
                continue
            if t1 in ("ㅂ", "ㅍ"):
                syls[i][2] = ""
                syls[i + 1][0] = "ㅍ"
                continue
            if t1 == "ㄺ":
                syls[i][2] = "ㄹ"
                syls[i + 1][0] = "ㅋ"
                continue
            if t1 == "ㄼ":
                syls[i][2] = "ㄹ"
                syls[i + 1][0] = "ㅍ"
                continue
            if t1 == "ㄵ":
                syls[i][2] = "ㄴ"
                syls[i + 1][0] = "ㅊ"
                continue

        # 1d. Liaison across vowel-initial ㅇ (§13-14)
        if l2 == "ㅇ":
            if t1 == "ㅇ":
                # Velar nasal coda never liaises to onset
                continue
            if t1 in _KO_COMPLEX_SPLIT:
                c1, c2 = _KO_COMPLEX_SPLIT[t1]
                syls[i][2] = c1
                syls[i + 1][0] = "ㅆ" if c2 == "ㅅ" else c2
                continue
            syls[i][2] = ""
            syls[i + 1][0] = t1
            continue

    # Pass 2: Complex coda simplification (§10-11) & coda neutralization (§9)
    for i in range(n):
        t1 = syls[i][2]
        if not t1:
            continue
        l2 = syls[i + 1][0] if i + 1 < n else ""
        if t1 in _KO_COMPLEX_SIMPLIFY:
            # Special rule (§11): ㄺ before ㄱ simplifies to ㄹ + tensifies ㄱ -> ㄲ
            if t1 == "ㄺ" and l2 == "ㄱ":
                syls[i][2] = "ㄹ"
                force_tensify_next[i] = True
            elif t1 == "ㄼ" and syls[i][0] == "ㅂ" and syls[i][1] == "ㅏ":
                # 밟다/밟고 stem exception (§10)
                syls[i][2] = "ㅂ"
            elif t1 == "ㄻ" and l2 in _KO_TENSIFY:
                syls[i][2] = "ㅁ"
                force_tensify_next[i] = True
            else:
                syls[i][2] = _KO_COMPLEX_SIMPLIFY[t1]
        syls[i][2] = _KO_NEUTRALIZE.get(syls[i][2], syls[i][2])

    # Pass 3: Nasalization (§18-19), Liquidization (§20), Tensification (§23)
    for i in range(n - 1):
        t1 = syls[i][2]
        l2 = syls[i + 1][0]
        if not t1:
            continue

        # Obstruent + ㄹ -> nasalized coda + ㄴ (e.g. 국립 -> 궁닙, 협력 -> 혐녁)
        if t1 in _KO_NASALIZE_OBSTRUENT and l2 == "ㄹ":
            syls[i][2] = _KO_NASALIZE_OBSTRUENT[t1]
            syls[i + 1][0] = "ㄴ"
            continue

        # ㅁ/ㅇ + ㄹ -> ㅁ/ㅇ + ㄴ (e.g. 종로 -> 종노, 심리 -> 심니)
        if t1 in ("ㅁ", "ㅇ") and l2 == "ㄹ":
            syls[i + 1][0] = "ㄴ"
            continue

        # Obstruent + ㄴ/ㅁ -> nasalized coda (§18: 없는 -> 엄는, 국민 -> 궁민)
        if t1 in _KO_NASALIZE_OBSTRUENT and l2 in ("ㄴ", "ㅁ"):
            syls[i][2] = _KO_NASALIZE_OBSTRUENT[t1]
            continue

        # Liquidization (§20: 신라 -> 실라, 설날 -> 설랄)
        if (t1 == "ㄴ" and l2 == "ㄹ") or (t1 == "ㄹ" and l2 == "ㄴ"):
            syls[i][2] = "ㄹ"
            syls[i + 1][0] = "ㄹ"
            continue

        # Post-obstruent tensification (§23: 학교 -> 학꾜, 있고 -> 읻꼬, 없다 -> 업따)
        if (t1 in ("ㄱ", "ㄷ", "ㅂ") or force_tensify_next[i]) and l2 in _KO_TENSIFY:
            syls[i + 1][0] = _KO_TENSIFY[l2]

    # Project pronounced Hangul, singable Revised Romanization, and IPA phonemes
    pronounced_chars: list[str] = []
    rom_syls: list[str] = []
    ipa_syls: list[str] = []
    prev_tail = ""
    for l_j, v_j, t_j in syls:
        pronounced_chars.append(compose_hangul_syllable(l_j, v_j, t_j))
        # Lateral geminate ㄹ-ㄹ renders as l-l in Revised Romanization (sil-la)
        onset_rom = "l" if (l_j == "ㄹ" and prev_tail == "ㄹ") else _KO_LEAD_ROMAJI[l_j]
        onset_ipa = "l" if (l_j == "ㄹ" and prev_tail == "ㄹ") else _KO_LEAD_IPA[l_j]
        rom_syls.append(onset_rom + _KO_VOWEL_ROMAJI[v_j] + _KO_TAIL_ROMAJI[t_j])
        ipa_syls.append(onset_ipa + _KO_VOWEL_IPA[v_j] + _KO_TAIL_IPA[t_j])
        prev_tail = t_j

    pronounced = "".join(pronounced_chars)
    romaji = "-".join(rom_syls)
    ipa = ".".join(ipa_syls)
    return pronounced, romaji, ipa


# ---------------------------------------------------------------------------
# Japanese Singing Phonology & Viterbi Morphological Lattice
# ---------------------------------------------------------------------------

_FURIGANA_RE = re.compile(
    r"([\u4e00-\u9fff\u3400-\u4dbf\u3005]+)"
    r"(?:[\(（《\[]([ぁ-んァ-ンー]+)[\)）》\]])"
)

_SMALL_KANA: frozenset[str] = frozenset("ゃゅょぁぃぅぇぉャュョァィゥェォ")

_KANA_DIGRAPH_ROM: dict[str, tuple[str, str]] = {
    "きゃ": ("kya", "kʲa"),
    "きゅ": ("kyu", "kʲɯ"),
    "きょ": ("kyo", "kʲo"),
    "ぎゃ": ("gya", "ɡʲa"),
    "ぎゅ": ("gyu", "ɡʲɯ"),
    "ぎょ": ("gyo", "ɡʲo"),
    "しゃ": ("sha", "ɕa"),
    "しゅ": ("shu", "ɕɯ"),
    "しょ": ("sho", "ɕo"),
    "しぇ": ("she", "ɕe"),
    "じゃ": ("ja", "ʥa"),
    "じゅ": ("ju", "ʥɯ"),
    "じょ": ("jo", "ʥo"),
    "じぇ": ("je", "ʥe"),
    "ちゃ": ("cha", "tɕa"),
    "ちゅ": ("chu", "tɕɯ"),
    "ちょ": ("cho", "tɕo"),
    "ちぇ": ("che", "tɕe"),
    "ぢゃ": ("ja", "ʥa"),
    "ぢゅ": ("ju", "ʥɯ"),
    "ぢょ": ("jo", "ʥo"),
    "にゃ": ("nya", "ɲa"),
    "にゅ": ("nyu", "ɲɯ"),
    "にょ": ("nyo", "ɲo"),
    "ひゃ": ("hya", "ça"),
    "ひゅ": ("hyu", "çɯ"),
    "ひょ": ("hyo", "ço"),
    "びゃ": ("bya", "bʲa"),
    "びゅ": ("byu", "bʲɯ"),
    "びょ": ("byo", "bʲo"),
    "ぴゃ": ("pya", "pʲa"),
    "ぴゅ": ("pyu", "pʲɯ"),
    "ぴょ": ("pyo", "pʲo"),
    "みゃ": ("mya", "mʲa"),
    "みゅ": ("myu", "mʲɯ"),
    "みょ": ("myo", "mʲo"),
    "りゃ": ("rya", "ɾʲa"),
    "りゅ": ("ryu", "ɾʲɯ"),
    "りょ": ("ryo", "ɾʲo"),
    "ふぁ": ("fa", "ɸa"),
    "ふぃ": ("fi", "ɸi"),
    "ふぇ": ("fe", "ɸe"),
    "ふぉ": ("fo", "ɸo"),
    "てぃ": ("ti", "ti"),
    "でぃ": ("di", "di"),
    "とぅ": ("tu", "tɯ"),
    "どぅ": ("du", "dɯ"),
    "うぃ": ("wi", "wi"),
    "うぇ": ("we", "we"),
    "うぉ": ("wo", "wo"),
    "つぁ": ("tsa", "tsa"),
    "つぃ": ("tsi", "tsi"),
    "つぇ": ("tse", "tse"),
    "つぉ": ("tso", "tso"),
    "ゔぁ": ("va", "ba"),
    "ゔぃ": ("vi", "bi"),
    "ゔぇ": ("ve", "be"),
    "ゔぉ": ("vo", "bo"),
}

_KANA_MONO_ROM: dict[str, tuple[str, str]] = {
    "あ": ("a", "a"),
    "い": ("i", "i"),
    "う": ("u", "ɯ"),
    "え": ("e", "e"),
    "お": ("o", "o"),
    "ぁ": ("a", "a"),
    "ぃ": ("i", "i"),
    "ぅ": ("u", "ɯ"),
    "ぇ": ("e", "e"),
    "ぉ": ("o", "o"),
    "か": ("ka", "ka"),
    "き": ("ki", "ki"),
    "く": ("ku", "kɯ"),
    "け": ("ke", "ke"),
    "こ": ("ko", "ko"),
    "が": ("ga", "ɡa"),
    "ぎ": ("gi", "ɡi"),
    "ぐ": ("gu", "ɡɯ"),
    "げ": ("ge", "ɡe"),
    "ご": ("go", "ɡo"),
    "さ": ("sa", "sa"),
    "し": ("shi", "ɕi"),
    "す": ("su", "sɯ"),
    "せ": ("se", "se"),
    "そ": ("so", "so"),
    "ざ": ("za", "za"),
    "じ": ("ji", "ʥi"),
    "ず": ("zu", "zɯ"),
    "ぜ": ("ze", "ze"),
    "ぞ": ("zo", "zo"),
    "た": ("ta", "ta"),
    "ち": ("chi", "tɕi"),
    "つ": ("tsu", "tsɯ"),
    "て": ("te", "te"),
    "と": ("to", "to"),
    "だ": ("da", "da"),
    "ぢ": ("ji", "ʥi"),
    "づ": ("zu", "zɯ"),
    "で": ("de", "de"),
    "ど": ("do", "do"),
    "な": ("na", "na"),
    "に": ("ni", "ɲi"),
    "ぬ": ("nu", "nɯ"),
    "ね": ("ne", "ne"),
    "の": ("no", "no"),
    "は": ("ha", "ha"),
    "ひ": ("hi", "çi"),
    "ふ": ("fu", "ɸɯ"),
    "へ": ("he", "he"),
    "ほ": ("ho", "ho"),
    "ば": ("ba", "ba"),
    "び": ("bi", "bi"),
    "ぶ": ("bu", "bɯ"),
    "べ": ("be", "be"),
    "ぼ": ("bo", "bo"),
    "ぱ": ("pa", "pa"),
    "ぴ": ("pi", "pi"),
    "ぷ": ("pu", "pɯ"),
    "ぺ": ("pe", "pe"),
    "ぽ": ("po", "po"),
    "ま": ("ma", "ma"),
    "み": ("mi", "mi"),
    "む": ("mu", "mɯ"),
    "め": ("me", "me"),
    "も": ("mo", "mo"),
    "や": ("ya", "ja"),
    "ゆ": ("yu", "jɯ"),
    "よ": ("yo", "jo"),
    "ら": ("ra", "ɾa"),
    "り": ("ri", "ɾi"),
    "る": ("ru", "ɾɯ"),
    "れ": ("re", "ɾe"),
    "ろ": ("ro", "ɾo"),
    "わ": ("wa", "wa"),
    "ゐ": ("i", "i"),
    "ゑ": ("e", "e"),
    "を": ("o", "o"),
    "ゔ": ("vu", "bɯ"),
}


def katakana_to_hiragana(text: str) -> str:
    """Convert katakana characters to hiragana while preserving ー elongation."""
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            out.append(chr(code - 0x60))
        else:
            out.append(ch)
    return "".join(out)


def count_kana_morae(kana: str) -> int:
    """Count Japanese singing morae accurately (digraph = 1; っ/ん/ー = 1 each)."""
    hira = katakana_to_hiragana(kana)
    count = 0
    i = 0
    n = len(hira)
    while i < n:
        ch = hira[i]
        if ch in ("っ", "ん", "ー"):
            count += 1
            i += 1
            continue
        if i + 1 < n and hira[i : i + 2] in _KANA_DIGRAPH_ROM:
            count += 1
            i += 2
            continue
        if ch in _KANA_MONO_ROM:
            count += 1
        i += 1
    return max(1, count)


def kana_to_romaji_and_phonemes(kana: str) -> tuple[str, str, int]:
    """Convert hiragana/katakana to (singable_hepburn, ipa_phonemes, mora_count)."""
    hira = katakana_to_hiragana(kana)
    rom_parts: list[str] = []
    ipa_parts: list[str] = []
    morae = 0
    i = 0
    n = len(hira)

    def _peek_rom_ipa(pos: int) -> tuple[str, str]:
        if pos >= n:
            return "", ""
        if pos + 1 < n and hira[pos : pos + 2] in _KANA_DIGRAPH_ROM:
            return _KANA_DIGRAPH_ROM[hira[pos : pos + 2]]
        return _KANA_MONO_ROM.get(hira[pos], ("", ""))

    while i < n:
        ch = hira[i]
        # Sokuon (geminate consonant っ)
        if ch == "っ":
            nxt_rom, nxt_ipa = _peek_rom_ipa(i + 1)
            if nxt_rom.startswith("ch"):
                rom_parts.append("t")
            elif nxt_rom and nxt_rom[0].isalpha() and nxt_rom[0] not in "aeiou":
                rom_parts.append(nxt_rom[0])
            if nxt_ipa:
                ipa_parts.append("Q")
            morae += 1
            i += 1
            continue

        # Moraic nasal ん
        if ch == "ん":
            nxt_rom, _ = _peek_rom_ipa(i + 1)
            if nxt_rom and nxt_rom[0] in "aeiouy":
                rom_parts.append("n'")
            else:
                rom_parts.append("n")
            ipa_parts.append("ɴ")
            morae += 1
            i += 1
            continue

        # Long vowel mark ー
        if ch == "ー":
            prev_rom = rom_parts[-1] if rom_parts else ""
            prev_v = next((c for c in reversed(prev_rom) if c in "aeiou"), "")
            if prev_v:
                rom_parts.append(prev_v)
                ipa_parts.append("ː")
            morae += 1
            i += 1
            continue

        if i + 1 < n and hira[i : i + 2] in _KANA_DIGRAPH_ROM:
            r, p = _KANA_DIGRAPH_ROM[hira[i : i + 2]]
            rom_parts.append(r)
            ipa_parts.append(p)
            morae += 1
            i += 2
            continue

        if ch in _KANA_MONO_ROM:
            r, p = _KANA_MONO_ROM[ch]
            rom_parts.append(r)
            ipa_parts.append(p)
            morae += 1
            i += 1
            continue

        rom_parts.append(ch)
        ipa_parts.append(ch)
        i += 1

    return "".join(rom_parts), "".join(ipa_parts), max(1, morae)


@dataclass(frozen=True)
class _JaLexEntry:
    surface: str
    pos: str
    # Ordered list of (kana_reading, weight, note)
    readings: tuple[tuple[str, float, str], ...]
    cost: float = 0.8


# Curated Japanese morphological & karaoke singing lexicon (including heteronyms
# and common lyric gikun readings, plus lexical kana words so particles は/へ
# are never misread inside content words like はな, はる, へや).
_JA_RAW_ENTRIES: tuple[
    tuple[str, str, tuple[tuple[str, float, str], ...], float], ...
] = (
    # Pronouns & people
    (
        "私",
        "PRON",
        (("わたし", 0.78, "default"), ("あたし", 0.22, "colloquial/singing")),
        0.4,
    ),
    ("わたし", "PRON", (("わたし", 1.0, "default"),), 0.35),
    ("僕", "PRON", (("ぼく", 1.0, "default"),), 0.4),
    ("ぼく", "PRON", (("ぼく", 1.0, "default"),), 0.4),
    ("俺", "PRON", (("おれ", 1.0, "default"),), 0.4),
    ("君", "PRON", (("きみ", 1.0, "default"),), 0.4),
    ("きみ", "PRON", (("きみ", 1.0, "default"),), 0.4),
    ("貴方", "PRON", (("あなた", 1.0, "default"),), 0.35),
    ("あなた", "PRON", (("あなた", 1.0, "default"),), 0.35),
    ("誰", "PRON", (("だれ", 1.0, "default"),), 0.45),
    ("誰も", "PRON", (("だれも", 1.0, "default"),), 0.35),
    ("これ", "PRON", (("これ", 1.0, "default"),), 0.35),
    ("それ", "PRON", (("それ", 1.0, "default"),), 0.35),
    ("あれ", "PRON", (("あれ", 1.0, "default"),), 0.35),
    ("どれ", "PRON", (("どれ", 1.0, "default"),), 0.35),
    ("ここ", "PRON", (("ここ", 1.0, "default"),), 0.35),
    ("そこ", "PRON", (("そこ", 1.0, "default"),), 0.35),
    ("どこ", "PRON", (("どこ", 1.0, "default"),), 0.35),
    ("こと", "NOUN", (("こと", 1.0, "default"),), 0.38),
    ("もの", "NOUN", (("もの", 1.0, "default"),), 0.38),
    ("とき", "NOUN", (("とき", 1.0, "default"),), 0.38),
    ("ため", "NOUN", (("ため", 1.0, "default"),), 0.38),
    ("どう", "ADV", (("どう", 1.0, "default"),), 0.38),
    ("どうして", "ADV", (("どうして", 1.0, "default"),), 0.28),
    ("なぜ", "ADV", (("なぜ", 1.0, "default"),), 0.38),
    ("いつ", "ADV", (("いつ", 1.0, "default"),), 0.38),
    ("何か", "PRON", (("なにか", 1.0, "default"),), 0.35),
    ("何も", "PRON", (("なにも", 1.0, "default"),), 0.35),
    ("何", "PRON", (("なに", 0.72, "default"), ("なん", 0.28, "before-t/d/n")), 0.5),
    ("一人", "NOUN", (("ひとり", 0.88, "default"), ("いちにん", 0.12, "formal")), 0.3),
    ("ひとり", "NOUN", (("ひとり", 1.0, "default"),), 0.35),
    ("二人", "NOUN", (("ふたり", 0.90, "default"), ("ににん", 0.10, "formal")), 0.3),
    ("ふたり", "NOUN", (("ふたり", 1.0, "default"),), 0.35),
    ("みんな", "NOUN", (("みんな", 1.0, "default"),), 0.35),
    ("人々", "NOUN", (("ひとびと", 1.0, "default"),), 0.35),
    ("友達", "NOUN", (("ともだち", 1.0, "default"),), 0.35),
    ("恋人", "NOUN", (("こいびと", 1.0, "default"),), 0.35),
    ("大人", "NOUN", (("おとな", 1.0, "default"),), 0.35),
    ("子供", "NOUN", (("こども", 1.0, "default"),), 0.35),
    ("人", "NOUN", (("ひと", 0.85, "default"), ("じん", 0.15, "suffix")), 0.55),
    # Time, poetic heteronyms & lyric gikun
    (
        "明日",
        "NOUN",
        (("あした", 0.65, "default"), ("あす", 0.35, "singing/poetic")),
        0.3,
    ),
    ("今日", "NOUN", (("きょう", 0.86, "default"), ("こんにち", 0.14, "formal")), 0.3),
    ("昨日", "NOUN", (("きのう", 1.0, "default"),), 0.3),
    ("今夜", "NOUN", (("こんや", 1.0, "default"),), 0.3),
    ("今", "NOUN", (("いま", 1.0, "default"),), 0.45),
    (
        "運命",
        "NOUN",
        (("うんめい", 0.70, "default"), ("さだめ", 0.30, "singing/gikun")),
        0.28,
    ),
    (
        "宇宙",
        "NOUN",
        (("うちゅう", 0.68, "default"), ("そら", 0.32, "singing/gikun")),
        0.28,
    ),
    (
        "永遠",
        "NOUN",
        (("えいえん", 0.68, "default"), ("とわ", 0.32, "singing/gikun")),
        0.28,
    ),
    (
        "瞬間",
        "NOUN",
        (("しゅんかん", 0.72, "default"), ("とき", 0.28, "singing/gikun")),
        0.28,
    ),
    (
        "時間",
        "NOUN",
        (("じかん", 0.76, "default"), ("とき", 0.24, "singing/gikun")),
        0.3,
    ),
    ("時代", "NOUN", (("じだい", 1.0, "default"),), 0.3),
    (
        "未来",
        "NOUN",
        (("みらい", 0.82, "default"), ("あした", 0.18, "singing/gikun")),
        0.3,
    ),
    ("過去", "NOUN", (("かこ", 1.0, "default"),), 0.35),
    ("世界", "NOUN", (("せかい", 1.0, "default"),), 0.28),
    ("奇跡", "NOUN", (("きせき", 1.0, "default"),), 0.3),
    ("約束", "NOUN", (("やくそく", 1.0, "default"),), 0.3),
    ("季節", "NOUN", (("きせつ", 1.0, "default"),), 0.3),
    ("物語", "NOUN", (("ものがたり", 1.0, "default"),), 0.25),
    ("本当", "NOUN", (("ほんとう", 1.0, "default"),), 0.3),
    (
        "本気",
        "NOUN",
        (("ほんき", 0.75, "default"), ("まじ", 0.25, "singing/colloquial")),
        0.3,
    ),
    ("大丈夫", "NOUN", (("だいじょうぶ", 1.0, "default"),), 0.25),
    ("ありがとう", "INTERJ", (("ありがとう", 1.0, "default"),), 0.2),
    ("さよなら", "INTERJ", (("さよなら", 1.0, "default"),), 0.25),
    ("さようなら", "INTERJ", (("さようなら", 1.0, "default"),), 0.2),
    ("こんにちは", "INTERJ", (("こんにちわ", 1.0, "default"),), 0.2),
    ("こんばんは", "INTERJ", (("こんばんわ", 1.0, "default"),), 0.2),
    # Nature, sky, emotion, music
    ("夜空", "NOUN", (("よぞら", 1.0, "default"),), 0.28),
    ("星空", "NOUN", (("ほしぞら", 1.0, "default"),), 0.28),
    ("青空", "NOUN", (("あおぞら", 1.0, "default"),), 0.28),
    ("空", "NOUN", (("そら", 0.88, "default"), ("から", 0.12, "empty")), 0.45),
    ("夜", "NOUN", (("よる", 0.84, "default"), ("よ", 0.16, "poetic")), 0.45),
    ("朝", "NOUN", (("あさ", 1.0, "default"),), 0.45),
    ("昼", "NOUN", (("ひる", 1.0, "default"),), 0.45),
    ("星", "NOUN", (("ほし", 1.0, "default"),), 0.45),
    ("月", "NOUN", (("つき", 1.0, "default"),), 0.45),
    ("太陽", "NOUN", (("たいよう", 1.0, "default"),), 0.3),
    ("光", "NOUN", (("ひかり", 1.0, "default"),), 0.45),
    ("闇", "NOUN", (("やみ", 1.0, "default"),), 0.45),
    ("影", "NOUN", (("かげ", 1.0, "default"),), 0.45),
    ("風", "NOUN", (("かぜ", 1.0, "default"),), 0.45),
    ("雨", "NOUN", (("あめ", 1.0, "default"),), 0.45),
    ("雪", "NOUN", (("ゆき", 1.0, "default"),), 0.45),
    ("雲", "NOUN", (("くも", 1.0, "default"),), 0.45),
    ("海", "NOUN", (("うみ", 1.0, "default"),), 0.45),
    ("山", "NOUN", (("やま", 1.0, "default"),), 0.45),
    ("川", "NOUN", (("かわ", 1.0, "default"),), 0.45),
    ("桜", "NOUN", (("さくら", 1.0, "default"),), 0.45),
    ("桜坂", "NOUN", (("さくらざか", 1.0, "default"),), 0.25),
    ("坂", "NOUN", (("さか", 0.7, "default"), ("ざか", 0.3, "rendaku")), 0.45),
    ("花火", "NOUN", (("はなび", 1.0, "default"),), 0.28),
    ("打上花火", "NOUN", (("うちあげはなび", 1.0, "default"),), 0.22),
    ("打ち上げ花火", "NOUN", (("うちあげはなび", 1.0, "default"),), 0.22),
    ("打上", "NOUN", (("うちあげ", 1.0, "default"),), 0.3),
    ("残酷", "ADJ", (("ざんこく", 1.0, "default"),), 0.28),
    ("天使", "NOUN", (("てんし", 1.0, "default"),), 0.28),
    ("神話", "NOUN", (("しんわ", 1.0, "default"),), 0.28),
    ("少年", "NOUN", (("しょうねん", 1.0, "default"),), 0.28),
    ("紅蓮華", "NOUN", (("ぐれんげ", 1.0, "default"),), 0.22),
    ("粉雪", "NOUN", (("こなゆき", 1.0, "default"),), 0.28),
    (
        "地球",
        "NOUN",
        (("ちきゅう", 0.80, "default"), ("ほし", 0.20, "singing/gikun")),
        0.28,
    ),
    ("大都会", "NOUN", (("だいとかい", 1.0, "default"),), 0.25),
    ("小さな", "ADJ", (("ちいさな", 1.0, "default"),), 0.25),
    ("広い", "ADJ", (("ひろい", 1.0, "default"),), 0.3),
    ("花", "NOUN", (("はな", 1.0, "default"),), 0.45),
    ("はな", "NOUN", (("はな", 1.0, "default"),), 0.35),
    ("はる", "NOUN", (("はる", 1.0, "default"),), 0.35),
    ("春", "NOUN", (("はる", 1.0, "default"),), 0.45),
    ("夏", "NOUN", (("なつ", 1.0, "default"),), 0.45),
    ("秋", "NOUN", (("あき", 1.0, "default"),), 0.45),
    ("冬", "NOUN", (("ふゆ", 1.0, "default"),), 0.45),
    ("部屋", "NOUN", (("へや", 1.0, "default"),), 0.3),
    ("へや", "NOUN", (("へや", 1.0, "default"),), 0.3),
    ("夢", "NOUN", (("ゆめ", 1.0, "default"),), 0.45),
    ("愛", "NOUN", (("あい", 1.0, "default"),), 0.45),
    ("恋", "NOUN", (("こい", 1.0, "default"),), 0.45),
    ("心", "NOUN", (("こころ", 1.0, "default"),), 0.45),
    ("こころ", "NOUN", (("こころ", 1.0, "default"),), 0.35),
    ("涙", "NOUN", (("なみだ", 1.0, "default"),), 0.45),
    ("笑顔", "NOUN", (("えがお", 1.0, "default"),), 0.3),
    ("想い", "NOUN", (("おもい", 1.0, "default"),), 0.3),
    ("思い出", "NOUN", (("おもいで", 1.0, "default"),), 0.25),
    ("気持ち", "NOUN", (("きもち", 1.0, "default"),), 0.28),
    ("鼓動", "NOUN", (("こどう", 1.0, "default"),), 0.3),
    ("瞳", "NOUN", (("ひとみ", 1.0, "default"),), 0.45),
    ("翼", "NOUN", (("つばさ", 1.0, "default"),), 0.45),
    ("音楽", "NOUN", (("おんがく", 1.0, "default"),), 0.28),
    ("歌声", "NOUN", (("うたごえ", 1.0, "default"),), 0.28),
    ("歌", "NOUN", (("うた", 1.0, "default"),), 0.45),
    ("声", "NOUN", (("こえ", 1.0, "default"),), 0.45),
    ("言葉", "NOUN", (("ことば", 1.0, "default"),), 0.3),
    ("手", "NOUN", (("て", 1.0, "default"),), 0.5),
    ("指", "NOUN", (("ゆび", 1.0, "default"),), 0.45),
    ("胸", "NOUN", (("むね", 1.0, "default"),), 0.45),
    ("背中", "NOUN", (("せなか", 1.0, "default"),), 0.3),
    ("名前", "NOUN", (("なまえ", 1.0, "default"),), 0.3),
    ("場所", "NOUN", (("ばしょ", 1.0, "default"),), 0.3),
    ("理由", "NOUN", (("りゆう", 1.0, "default"),), 0.3),
    ("答え", "NOUN", (("こたえ", 1.0, "default"),), 0.3),
    ("秘密", "NOUN", (("ひみつ", 1.0, "default"),), 0.3),
    ("真実", "NOUN", (("しんじつ", 1.0, "default"),), 0.3),
    ("希望", "NOUN", (("きぼう", 1.0, "default"),), 0.3),
    ("孤独", "NOUN", (("こどく", 1.0, "default"),), 0.3),
    ("魔法", "NOUN", (("まほう", 1.0, "default"),), 0.3),
    ("街", "NOUN", (("まち", 1.0, "default"),), 0.45),
    ("道", "NOUN", (("みち", 1.0, "default"),), 0.45),
    ("扉", "NOUN", (("とびら", 1.0, "default"),), 0.45),
    ("鍵", "NOUN", (("かぎ", 1.0, "default"),), 0.45),
    ("恋愛", "NOUN", (("れんあい", 1.0, "default"),), 0.28),
    ("学校", "NOUN", (("がっこう", 1.0, "default"),), 0.28),
    ("電車", "NOUN", (("でんしゃ", 1.0, "default"),), 0.28),
    (
        "日本",
        "NOUN",
        (("にほん", 0.78, "default"), ("にっぽん", 0.22, "emphatic")),
        0.28,
    ),
    ("東京", "NOUN", (("とうきょう", 1.0, "default"),), 0.28),
    ("始まり", "NOUN", (("はじまり", 1.0, "default"),), 0.28),
    ("終わり", "NOUN", (("おわり", 1.0, "default"),), 0.28),
    ("強さ", "NOUN", (("つよさ", 1.0, "default"),), 0.28),
    ("優しさ", "NOUN", (("やさしさ", 1.0, "default"),), 0.28),
    ("寂しさ", "NOUN", (("さびしさ", 1.0, "default"),), 0.28),
    # Verbs & common inflected forms
    ("駆ける", "VERB", (("かける", 1.0, "default"),), 0.25),
    ("駆け抜ける", "VERB", (("かけぬける", 1.0, "default"),), 0.2),
    ("歌おう", "VERB", (("うたおう", 1.0, "default"),), 0.25),
    ("歌う", "VERB", (("うたう", 1.0, "default"),), 0.3),
    ("歌って", "VERB", (("うたって", 1.0, "default"),), 0.25),
    ("歌えば", "VERB", (("うたえば", 1.0, "default"),), 0.25),
    (
        "行く",
        "VERB",
        (("いく", 0.75, "default"), ("ゆく", 0.25, "singing/poetic")),
        0.35,
    ),
    ("いく", "VERB", (("いく", 1.0, "default"),), 0.38),
    ("ゆく", "VERB", (("ゆく", 1.0, "default"),), 0.38),
    (
        "行こう",
        "VERB",
        (("いこう", 0.78, "default"), ("ゆこう", 0.22, "singing/poetic")),
        0.28,
    ),
    ("行って", "VERB", (("いって", 1.0, "default"),), 0.3),
    ("来る", "VERB", (("くる", 1.0, "default"),), 0.35),
    ("来て", "VERB", (("きて", 1.0, "default"),), 0.35),
    ("見る", "VERB", (("みる", 1.0, "default"),), 0.35),
    ("見てる", "VERB", (("みてる", 1.0, "default"),), 0.24),
    ("見ている", "VERB", (("みている", 1.0, "default"),), 0.22),
    ("見ていた", "VERB", (("みていた", 1.0, "default"),), 0.22),
    ("見て", "VERB", (("みて", 1.0, "default"),), 0.35),
    ("待ってる", "VERB", (("まってる", 1.0, "default"),), 0.24),
    ("知ってる", "VERB", (("しってる", 1.0, "default"),), 0.24),
    ("知った", "VERB", (("しった", 1.0, "default"),), 0.28),
    ("終わる", "VERB", (("おわる", 1.0, "default"),), 0.28),
    ("廻して", "VERB", (("まわして", 1.0, "default"),), 0.25),
    ("見える", "VERB", (("みえる", 1.0, "default"),), 0.3),
    ("見上げて", "VERB", (("みあげて", 1.0, "default"),), 0.25),
    ("見つける", "VERB", (("みつける", 1.0, "default"),), 0.25),
    ("見つけた", "VERB", (("みつけた", 1.0, "default"),), 0.25),
    ("忘れない", "VERB", (("わすれない", 1.0, "default"),), 0.22),
    ("忘れて", "VERB", (("わすれて", 1.0, "default"),), 0.25),
    ("忘れる", "VERB", (("わすれる", 1.0, "default"),), 0.25),
    ("信じて", "VERB", (("しんじて", 1.0, "default"),), 0.25),
    ("信じる", "VERB", (("しんじる", 1.0, "default"),), 0.25),
    ("守る", "VERB", (("まもる", 1.0, "default"),), 0.3),
    ("守って", "VERB", (("まもって", 1.0, "default"),), 0.25),
    ("届く", "VERB", (("とどく", 1.0, "default"),), 0.3),
    ("届いて", "VERB", (("とどいて", 1.0, "default"),), 0.25),
    ("響く", "VERB", (("ひびく", 1.0, "default"),), 0.3),
    ("響いて", "VERB", (("ひびいて", 1.0, "default"),), 0.25),
    ("輝く", "VERB", (("かがやく", 1.0, "default"),), 0.28),
    ("輝いて", "VERB", (("かがやいて", 1.0, "default"),), 0.25),
    ("溢れる", "VERB", (("あふれる", 1.0, "default"),), 0.28),
    ("溢れて", "VERB", (("あふれて", 1.0, "default"),), 0.25),
    ("消える", "VERB", (("きえる", 1.0, "default"),), 0.28),
    ("消えない", "VERB", (("きえない", 1.0, "default"),), 0.24),
    ("消えて", "VERB", (("きえて", 1.0, "default"),), 0.28),
    ("変わる", "VERB", (("かわる", 1.0, "default"),), 0.28),
    ("変わらない", "VERB", (("かわらない", 1.0, "default"),), 0.22),
    ("走る", "VERB", (("はしる", 1.0, "default"),), 0.3),
    ("走って", "VERB", (("はしって", 1.0, "default"),), 0.25),
    ("笑う", "VERB", (("わらう", 1.0, "default"),), 0.3),
    ("笑って", "VERB", (("わらって", 1.0, "default"),), 0.25),
    ("泣く", "VERB", (("なく", 1.0, "default"),), 0.35),
    ("泣いて", "VERB", (("ないて", 1.0, "default"),), 0.28),
    ("願う", "VERB", (("ねがう", 1.0, "default"),), 0.3),
    ("祈る", "VERB", (("いのる", 1.0, "default"),), 0.3),
    ("探す", "VERB", (("さがす", 1.0, "default"),), 0.3),
    ("探して", "VERB", (("さがして", 1.0, "default"),), 0.25),
    ("抱きしめて", "VERB", (("だきしめて", 1.0, "default"),), 0.2),
    ("抱きしめる", "VERB", (("だきしめる", 1.0, "default"),), 0.2),
    ("離さない", "VERB", (("はなさない", 1.0, "default"),), 0.22),
    ("止まらない", "VERB", (("とまらない", 1.0, "default"),), 0.22),
    ("飛ぶ", "VERB", (("とぶ", 1.0, "default"),), 0.35),
    ("飛んで", "VERB", (("とんで", 1.0, "default"),), 0.28),
    ("踊る", "VERB", (("おどる", 1.0, "default"),), 0.3),
    ("踊ろう", "VERB", (("おどろう", 1.0, "default"),), 0.25),
    ("愛してる", "VERB", (("あいしてる", 1.0, "default"),), 0.22),
    ("愛している", "VERB", (("あいしている", 1.0, "default"),), 0.2),
    ("思う", "VERB", (("おもう", 1.0, "default"),), 0.3),
    ("思って", "VERB", (("おもって", 1.0, "default"),), 0.25),
    ("言う", "VERB", (("いう", 1.0, "default"),), 0.35),
    ("言って", "VERB", (("いって", 1.0, "default"),), 0.3),
    ("聞く", "VERB", (("きく", 1.0, "default"),), 0.35),
    ("聴く", "VERB", (("きく", 1.0, "default"),), 0.35),
    ("聞こえる", "VERB", (("きこえる", 1.0, "default"),), 0.25),
    ("待って", "VERB", (("まって", 1.0, "default"),), 0.28),
    ("待つ", "VERB", (("まつ", 1.0, "default"),), 0.35),
    ("会いたい", "VERB", (("あいたい", 1.0, "default"),), 0.24),
    ("会える", "VERB", (("あえる", 1.0, "default"),), 0.28),
    ("逢いたい", "VERB", (("あいたい", 1.0, "default"),), 0.24),
    ("生きている", "VERB", (("いきている", 1.0, "default"),), 0.22),
    ("生きる", "VERB", (("いきる", 1.0, "default"),), 0.28),
    ("咲く", "VERB", (("さく", 1.0, "default"),), 0.35),
    ("咲いて", "VERB", (("さいて", 1.0, "default"),), 0.28),
    ("降る", "VERB", (("ふる", 1.0, "default"),), 0.35),
    ("降って", "VERB", (("ふって", 1.0, "default"),), 0.28),
    ("揺れる", "VERB", (("ゆれる", 1.0, "default"),), 0.28),
    ("溶ける", "VERB", (("とける", 1.0, "default"),), 0.28),
    ("越えて", "VERB", (("こえて", 1.0, "default"),), 0.28),
    ("超えて", "VERB", (("こえて", 1.0, "default"),), 0.28),
    ("叫ぶ", "VERB", (("さけぶ", 1.0, "default"),), 0.3),
    ("叫んで", "VERB", (("さけんで", 1.0, "default"),), 0.25),
    ("描く", "VERB", (("えがく", 1.0, "default"),), 0.3),
    ("描いた", "VERB", (("えがいた", 1.0, "default"),), 0.25),
    ("歩こう", "VERB", (("あるこう", 1.0, "default"),), 0.25),
    ("歩く", "VERB", (("あるく", 1.0, "default"),), 0.3),
    ("歩いて", "VERB", (("あるいて", 1.0, "default"),), 0.25),
    # Adjectives & adverbs
    ("好き", "ADJ", (("すき", 1.0, "default"),), 0.35),
    ("大好き", "ADJ", (("だいすき", 1.0, "default"),), 0.25),
    ("綺麗", "ADJ", (("きれい", 1.0, "default"),), 0.3),
    ("きれい", "ADJ", (("きれい", 1.0, "default"),), 0.35),
    ("白い", "ADJ", (("しろい", 1.0, "default"),), 0.3),
    ("青い", "ADJ", (("あおい", 1.0, "default"),), 0.3),
    ("赤い", "ADJ", (("あかい", 1.0, "default"),), 0.3),
    ("黒い", "ADJ", (("くろい", 1.0, "default"),), 0.3),
    ("遠い", "ADJ", (("とおい", 1.0, "default"),), 0.3),
    ("近い", "ADJ", (("ちかい", 1.0, "default"),), 0.3),
    ("新しい", "ADJ", (("あたらしい", 1.0, "default"),), 0.25),
    ("優しい", "ADJ", (("やさしい", 1.0, "default"),), 0.25),
    ("悲しい", "ADJ", (("かなしい", 1.0, "default"),), 0.25),
    ("嬉しい", "ADJ", (("うれしい", 1.0, "default"),), 0.25),
    ("切ない", "ADJ", (("せつない", 1.0, "default"),), 0.25),
    ("痛い", "ADJ", (("いたい", 1.0, "default"),), 0.3),
    ("熱い", "ADJ", (("あつい", 1.0, "default"),), 0.3),
    ("冷たい", "ADJ", (("つめたい", 1.0, "default"),), 0.28),
    ("暗い", "ADJ", (("くらい", 1.0, "default"),), 0.3),
    ("明るい", "ADJ", (("あかるい", 1.0, "default"),), 0.28),
    ("眩しい", "ADJ", (("まぶしい", 1.0, "default"),), 0.28),
    ("きっと", "ADV", (("きっと", 1.0, "default"),), 0.3),
    ("ずっと", "ADV", (("ずっと", 1.0, "default"),), 0.3),
    ("もっと", "ADV", (("もっと", 1.0, "default"),), 0.3),
    ("いつも", "ADV", (("いつも", 1.0, "default"),), 0.3),
    ("いつか", "ADV", (("いつか", 1.0, "default"),), 0.3),
    ("もう一度", "ADV", (("もういちど", 1.0, "default"),), 0.22),
    ("また", "ADV", (("また", 1.0, "default"),), 0.35),
    ("まだ", "ADV", (("まだ", 1.0, "default"),), 0.35),
    ("もう", "ADV", (("もう", 1.0, "default"),), 0.35),
    ("ただ", "ADV", (("ただ", 1.0, "default"),), 0.35),
    ("この", "ADJ", (("この", 1.0, "default"),), 0.35),
    ("その", "ADJ", (("その", 1.0, "default"),), 0.35),
    ("あの", "ADJ", (("あの", 1.0, "default"),), 0.35),
    ("どんな", "ADJ", (("どんな", 1.0, "default"),), 0.3),
    ("こんな", "ADJ", (("こんな", 1.0, "default"),), 0.3),
    # Auxiliaries & copula
    ("だ", "AUX", (("だ", 1.0, "default"),), 0.45),
    ("です", "AUX", (("です", 1.0, "default"),), 0.35),
    ("だよ", "AUX", (("だよ", 1.0, "default"),), 0.35),
    ("だね", "AUX", (("だね", 1.0, "default"),), 0.35),
    ("じゃない", "AUX", (("じゃない", 1.0, "default"),), 0.28),
    ("ない", "AUX", (("ない", 1.0, "default"),), 0.4),
    ("ます", "AUX", (("ます", 1.0, "default"),), 0.35),
    ("ました", "AUX", (("ました", 1.0, "default"),), 0.3),
    ("たい", "AUX", (("たい", 1.0, "default"),), 0.4),
    # Multi-char particles
    ("から", "PART", (("から", 1.0, "default"),), 0.42),
    ("まで", "PART", (("まで", 1.0, "default"),), 0.42),
    ("だけ", "PART", (("だけ", 1.0, "default"),), 0.42),
    ("でも", "PART", (("でも", 1.0, "default"),), 0.42),
    ("けど", "PART", (("けど", 1.0, "default"),), 0.42),
    ("なら", "PART", (("なら", 1.0, "default"),), 0.42),
    ("って", "PART", (("って", 1.0, "default"),), 0.42),
    ("へと", "PART", (("えと", 1.0, "particle"),), 0.35),
    ("には", "PART", (("にわ", 1.0, "particle"),), 0.32),
    ("では", "PART", (("でわ", 1.0, "particle"),), 0.32),
    ("とは", "PART", (("とわ", 1.0, "particle"),), 0.32),
    # Single-char particles (contextual reading via POS transition!)
    ("は", "PART", (("わ", 1.0, "topic-particle"),), 0.48),
    ("へ", "PART", (("え", 1.0, "directional-particle"),), 0.48),
    (
        "を",
        "PART",
        (("お", 0.85, "object-particle"), ("を", 0.15, "classical-wo")),
        0.35,
    ),
    ("が", "PART", (("が", 1.0, "particle"),), 0.45),
    ("の", "PART", (("の", 1.0, "particle"),), 0.45),
    ("に", "PART", (("に", 1.0, "particle"),), 0.45),
    ("で", "PART", (("で", 1.0, "particle"),), 0.45),
    ("と", "PART", (("と", 1.0, "particle"),), 0.45),
    ("も", "PART", (("も", 1.0, "particle"),), 0.45),
    ("や", "PART", (("や", 1.0, "particle"),), 0.50),
    ("か", "PART", (("か", 1.0, "particle"),), 0.50),
    ("ね", "PART", (("ね", 1.0, "particle"),), 0.50),
    ("よ", "PART", (("よ", 1.0, "particle"),), 0.50),
    ("な", "PART", (("な", 1.0, "particle"),), 0.52),
    # Numbers
    ("一", "NOUN", (("いち", 0.8, "default"), ("ひと", 0.2, "kun")), 0.6),
    ("二", "NOUN", (("に", 1.0, "default"),), 0.6),
    ("三", "NOUN", (("さん", 1.0, "default"),), 0.6),
    ("四", "NOUN", (("よん", 0.7, "default"), ("し", 0.3, "on")), 0.6),
    ("五", "NOUN", (("ご", 1.0, "default"),), 0.6),
    ("六", "NOUN", (("ろく", 1.0, "default"),), 0.6),
    ("七", "NOUN", (("なな", 0.7, "default"), ("しち", 0.3, "on")), 0.6),
    ("八", "NOUN", (("はち", 1.0, "default"),), 0.6),
    ("九", "NOUN", (("きゅう", 1.0, "default"),), 0.6),
    ("十", "NOUN", (("じゅう", 1.0, "default"),), 0.6),
)

_JA_LEXICON_BY_FIRST: dict[str, list[_JaLexEntry]] = {}
for _surf, _pos, _rds, _cost in _JA_RAW_ENTRIES:
    _JA_LEXICON_BY_FIRST.setdefault(_surf[0], []).append(
        _JaLexEntry(surface=_surf, pos=_pos, readings=_rds, cost=_cost)
    )
for _bucket in _JA_LEXICON_BY_FIRST.values():
    _bucket.sort(key=lambda e: -len(e.surface))

# Bigram POS transition costs for Viterbi lattice decoding.
# Lower cost = preferred grammatical transition.
_JA_POS_TRANSITION: dict[tuple[str, str], float] = {
    ("BOS", "PART"): 2.8,  # A line almost never starts with a bare particle は/へ
    ("PUNCT", "PART"): 2.6,
    ("NOUN", "PART"): 0.05,
    ("PRON", "PART"): 0.05,
    ("KANA", "PART"): 0.25,
    ("PART", "NOUN"): 0.15,
    ("PART", "PRON"): 0.15,
    ("PART", "VERB"): 0.15,
    ("PART", "ADJ"): 0.20,
    ("PART", "ADV"): 0.20,
    ("PART", "PART"): 0.55,
    ("VERB", "AUX"): 0.10,
    ("NOUN", "AUX"): 0.12,
    ("PRON", "AUX"): 0.12,
    ("ADJ", "NOUN"): 0.12,
    ("ADJ", "AUX"): 0.15,
    ("KANA", "KANA"): 0.35,
}


def _pos_transition_cost(prev_pos: str, cur_pos: str) -> float:
    return _JA_POS_TRANSITION.get((prev_pos, cur_pos), 0.45)


@dataclass(frozen=True)
class _LatticeEdge:
    start: int
    end: int
    surface: str
    pos: str
    readings: tuple[tuple[str, float, str], ...]
    cost: float


def _analyze_japanese_segment(segment: str, base_offset: int) -> list[AnalyzedToken]:
    """Viterbi morphological + singing-reading lattice over one Japanese segment."""
    n = len(segment)
    if n == 0:
        return []

    edges_at: list[list[_LatticeEdge]] = [[] for _ in range(n)]

    # 1. Explicit inline furigana spans: e.g. 運命(さだめ) or 明日《あす》
    furigana_ranges: set[tuple[int, int]] = set()
    for m in _FURIGANA_RE.finditer(segment):
        s, e = m.start(), m.end()
        surf = m.group(1)
        furi = katakana_to_hiragana(m.group(2))
        edges_at[s].append(
            _LatticeEdge(
                start=s,
                end=e,
                surface=surf,
                pos="NOUN",
                readings=((furi, 1.0, "inline-furigana"),),
                cost=0.05,
            )
        )
        furigana_ranges.add((s, e))

    # 2. Lexicon edges, katakana words, hiragana spans, and fallbacks
    for i in range(n):
        ch = segment[i]
        # Lexicon matches
        for entry in _JA_LEXICON_BY_FIRST.get(ch, ()):
            end = i + len(entry.surface)
            if end <= n and segment[i:end] == entry.surface:
                edges_at[i].append(
                    _LatticeEdge(
                        start=i,
                        end=end,
                        surface=entry.surface,
                        pos=entry.pos,
                        readings=entry.readings,
                        cost=entry.cost,
                    )
                )

        # Katakana word run (loanwords / onomatopoeia / artist names)
        if is_katakana(ch) and (i == 0 or not is_katakana(segment[i - 1])):
            j = i + 1
            while j < n and (is_katakana(segment[j]) or segment[j] == "ー"):
                j += 1
            surf = segment[i:j]
            hira = katakana_to_hiragana(surf)
            edges_at[i].append(
                _LatticeEdge(
                    start=i,
                    end=j,
                    surface=surf,
                    pos="NOUN",
                    readings=((hira, 1.0, "katakana"),),
                    cost=0.30,
                )
            )

        # Hiragana content chunks (up to 6 chars, stopping before known lexicon hits
        # or particles so e.g. ゆめを splits cleanly into ゆめ + を)
        if is_hiragana(ch):
            # Single mora (or digraph) fallback
            step = 2 if (i + 1 < n and segment[i : i + 2] in _KANA_DIGRAPH_ROM) else 1
            single = segment[i : i + step]
            edges_at[i].append(
                _LatticeEdge(
                    start=i,
                    end=i + step,
                    surface=single,
                    pos="KANA",
                    readings=((single, 1.0, "kana"),),
                    cost=1.15,
                )
            )
            # Multi-mora hiragana run (kept affordable so unknown hiragana words
            # like きれい / はるか stay grouped as a single singable token!)
            j = i + step
            while (
                j < n and (is_hiragana(segment[j]) or segment[j] == "ー") and j - i < 8
            ):
                if segment[j] in ("を",):
                    break
                j += 1
                sub = segment[i:j]
                if sub[-1] in _SMALL_KANA:
                    continue
                # Keep unanalyzed kana runs cheaper than 1-char fragmentation
                # (1.15/char) while losing to real lexicon morphemes & particles.
                edges_at[i].append(
                    _LatticeEdge(
                        start=i,
                        end=j,
                        surface=sub,
                        pos="KANA",
                        readings=((sub, 1.0, "kana"),),
                        cost=0.85 + 0.58 * (j - i),
                    )
                )
            continue

        # Fallback for any uncovered char (unknown kanji or katakana mid-run)
        if not any(e.end == i + 1 for e in edges_at[i]):
            rd = katakana_to_hiragana(ch) if is_katakana(ch) else ch
            edges_at[i].append(
                _LatticeEdge(
                    start=i,
                    end=i + 1,
                    surface=ch,
                    pos="UNK",
                    readings=((rd, 1.0, "fallback"),),
                    cost=2.2,
                )
            )

    # 3. Viterbi DP over (position, pos_tag)
    # dp[pos][tag] = (best_cost, prev_pos, prev_tag, edge)
    dp: list[dict[str, tuple[float, int, str, _LatticeEdge | None]]] = [
        {} for _ in range(n + 1)
    ]
    dp[0]["BOS"] = (0.0, -1, "", None)

    for i in range(n):
        if not dp[i]:
            continue
        for prev_pos, (prev_cost, _p, _pt, _pe) in dp[i].items():
            for edge in edges_at[i]:
                total = prev_cost + edge.cost + _pos_transition_cost(prev_pos, edge.pos)
                existing = dp[edge.end].get(edge.pos)
                if existing is None or total < existing[0]:
                    dp[edge.end][edge.pos] = (total, i, prev_pos, edge)

    # Backtrack best path from position n
    if not dp[n]:
        return []
    end_pos = min(dp[n], key=lambda tag: dp[n][tag][0])
    chosen_edges: list[_LatticeEdge] = []
    cur_idx = n
    cur_pos = end_pos
    while cur_idx > 0:
        _c, prev_idx, prev_pos, edge = dp[cur_idx][cur_pos]
        if edge is None:
            break
        chosen_edges.append(edge)
        cur_idx = prev_idx
        cur_pos = prev_pos
    chosen_edges.reverse()

    # 4. Contextual disambiguation post-pass (e.g. 何 before だ/で/と/の/に -> なん)
    tokens: list[AnalyzedToken] = []
    for idx, edge in enumerate(chosen_edges):
        readings = list(edge.readings)
        next_surf = chosen_edges[idx + 1].surface if idx + 1 < len(chosen_edges) else ""
        if edge.surface == "何" and next_surf[:1] in (
            "だ",
            "で",
            "と",
            "の",
            "に",
            "も",
            "か",
        ):
            readings.sort(key=lambda r: 0 if r[0] == "なん" else 1)

        candidates: list[ReadingCandidate] = []
        for rd, weight, note in readings:
            rom, ipa, _m = kana_to_romaji_and_phonemes(rd)
            candidates.append(
                ReadingCandidate(
                    reading=rd,
                    romaji=rom,
                    phonemes=ipa,
                    weight=weight,
                    note=note,
                )
            )
        best = candidates[0]
        mora_n = count_kana_morae(best.reading)
        tokens.append(
            AnalyzedToken(
                surface=edge.surface,
                char_start=base_offset + edge.start,
                char_end=base_offset + edge.end,
                reading=best.reading,
                romaji=best.romaji,
                phonemes=best.phonemes,
                mora_count=mora_n,
                language="ja",
                pos=edge.pos,
                alternatives=tuple(candidates),
            )
        )
    return tokens


# ---------------------------------------------------------------------------
# Unified Phrase Analyzer (Japanese + Korean + Latin/Mixed)
# ---------------------------------------------------------------------------

_ENGLISH_VOWEL_RUN_RE = re.compile(r"[aeiouy]+", re.IGNORECASE)
_SPAN_SPLIT_RE = re.compile(
    r"([\uac00-\ud7a3]+|"
    r"(?:[\u3040-\u30ff\u31f0-\u31ff\u4e00-\u9fff\u3400-\u4dbf\u3005]+"
    r"(?:[\(（《\[][ぁ-んァ-ンー]+[\)）》\]])?)+|"
    r"[A-Za-z0-9'\u2019\-]+)"
)


def estimate_latin_syllables(word: str) -> int:
    cleaned = re.sub(r"[^a-zA-Z]", "", word).lower()
    if not cleaned:
        return 1
    if len(cleaned) <= 3:
        return 1
    groups = _ENGLISH_VOWEL_RUN_RE.findall(cleaned)
    count = len(groups)
    if cleaned.endswith("e") and not cleaned.endswith(("le", "ee", "ye")) and count > 1:
        count -= 1
    return max(1, count)


def analyze_phrase(text: str) -> AnalyzedPhrase:
    """Analyze a lyric line into span-aligned tokens, readings, romaji, and morae."""
    raw = text.strip()
    if not raw:
        return AnalyzedPhrase(
            surface="",
            language="en",
            tokens=(),
            romaji="",
            phonemes="",
            mora_count=0,
        )

    lang = detect_phrase_language(raw)
    tokens: list[AnalyzedToken] = []

    for m in _SPAN_SPLIT_RE.finditer(raw):
        seg = m.group(0)
        start = m.start()
        end = m.end()
        first = seg[0]
        if is_hangul_syllable(first):
            pron, rom, ipa = apply_korean_phonology(seg)
            cand = ReadingCandidate(
                reading=pron,
                romaji=rom,
                phonemes=ipa,
                weight=1.0,
                note="standard-pronunciation-law",
            )
            tokens.append(
                AnalyzedToken(
                    surface=seg,
                    char_start=start,
                    char_end=end,
                    reading=pron,
                    romaji=rom,
                    phonemes=ipa,
                    mora_count=max(1, sum(1 for c in seg if is_hangul_syllable(c))),
                    language="ko",
                    pos="EOJEOL",
                    alternatives=(cand,),
                )
            )
        elif is_kana(first) or is_cjk_ideograph(first):
            tokens.extend(_analyze_japanese_segment(seg, start))
        else:
            syls = estimate_latin_syllables(seg)
            cand = ReadingCandidate(
                reading=seg,
                romaji=seg,
                phonemes=seg.lower(),
                weight=1.0,
                note="latin",
            )
            tokens.append(
                AnalyzedToken(
                    surface=seg,
                    char_start=start,
                    char_end=end,
                    reading=seg,
                    romaji=seg,
                    phonemes=seg.lower(),
                    mora_count=syls,
                    language="en",
                    pos="LATIN",
                    alternatives=(cand,),
                )
            )

    romaji = " ".join(tok.romaji for tok in tokens if tok.romaji).strip()
    phonemes = " ".join(tok.phonemes for tok in tokens if tok.phonemes).strip()
    total_morae = sum(tok.mora_count for tok in tokens)
    return AnalyzedPhrase(
        surface=raw,
        language=lang,
        tokens=tuple(tokens),
        romaji=romaji,
        phonemes=phonemes,
        mora_count=total_morae,
    )


def estimate_singing_units(text: str) -> int:
    """Count singable morae/syllables accurately across EN, JA, and KO."""
    analyzed = analyze_phrase(text)
    return max(1, analyzed.mora_count)


# ---------------------------------------------------------------------------
# Deterministic Phonetic Folding Pipeline (shared by search index & queries)
# ---------------------------------------------------------------------------

_COMBINING_MARK_CATS = frozenset({"Mn", "Mc"})
_NON_WORD_FOLD_RE = re.compile(r"[^a-z0-9]+")

# Confusion-class folding rules collapsing Hepburn / Kunrei / Wapuro / Korean RR
# / sloppy karaoke spellings into a canonical phonetic skeleton.
_PHONETIC_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Apostrophes / hyphens inside romanized syllables
    (re.compile(r"['’\-]+"), ""),
    # Japanese & Korean digraph normalizations
    (re.compile(r"tch"), "t"),
    (re.compile(r"sh|sy|s(?=i)"), "s"),
    (re.compile(r"ch|ty|t(?=i)"), "t"),
    (re.compile(r"ts(?=u)"), "t"),
    (re.compile(r"j|zy|dy|dz|d(?=i)"), "z"),
    (re.compile(r"fu"), "hu"),
    (re.compile(r"wo"), "o"),
    # Korean vowel & consonant confusion classes
    (re.compile(r"eo|uh"), "o"),
    (re.compile(r"eu"), "u"),
    (re.compile(r"ae|oe|we|wae"), "e"),
    (re.compile(r"ng"), "n"),
    # Japanese long vowels & macron equivalents (ou/oo/oh -> o, uu -> u, ei/ee -> e)
    (re.compile(r"ou|oo|oh"), "o"),
    (re.compile(r"uu"), "u"),
    (re.compile(r"ei|ee"), "e"),
    (re.compile(r"aa"), "a"),
    (re.compile(r"ii"), "i"),
    # Voicing / liquid / geminate collapse for sloppy search queries
    (re.compile(r"ph"), "f"),
    (re.compile(r"r"), "l"),
    (re.compile(r"([a-z])\1+"), r"\1"),
)


def strip_diacritics_nfkc(text: str) -> str:
    """Apply NFKC + NFD combining-mark stripping + casefold."""
    norm = unicodedata.normalize("NFKC", text)
    decomposed = unicodedata.normalize("NFD", norm)
    stripped = "".join(
        ch for ch in decomposed if unicodedata.category(ch) not in _COMBINING_MARK_CATS
    )
    return unicodedata.normalize("NFC", stripped).casefold()


def phonetic_skeleton_token(token: str) -> str:
    """Fold a single ASCII romanized token into its phonetic confusion skeleton."""
    s = strip_diacritics_nfkc(token)
    s = _NON_WORD_FOLD_RE.sub("", s)
    if not s:
        return ""
    for pat, repl in _PHONETIC_SUBS:
        s = pat.sub(repl, s)
    return s


def fold_for_search(text: str) -> FoldedQuery:
    """Project arbitrary multilingual text or query into deterministic search keys.

    Both the search index and every incoming user query pass through this exact
    function so native script (明日 / 사랑해요), standard romanization
    (ashita / saranghaeyo), and sloppy variants (asita / sarangheyo /
    yorunikakeru) map onto the same folded and phonetic keys.
    """
    raw = text.strip()
    if not raw:
        return FoldedQuery(
            raw="",
            exact_folded="",
            phonetic_spaced="",
            phonetic_compact="",
            tokens=(),
            phonetic_tokens=(),
        )

    # If the text contains Japanese or Korean, romanize it through our G2P engine
    # AND retain any Latin tokens alongside alternative singing readings!
    if has_non_latin_script(raw):
        phrase = analyze_phrase(raw)
        romanized_parts: list[str] = []
        primary_parts: list[str] = []
        for tok in phrase.tokens:
            if tok.romaji:
                # Join syllable hyphens inside a single eojeol/word so Korean
                # words like 'han-gu-geo' index as 'hangugeo', matching spaceless
                # romanized queries like 'hangugo' or 'sarangheyo' deterministically!
                joined = tok.romaji.replace("-", "")
                romanized_parts.append(joined)
                primary_parts.append(joined)
            # Include alternative singing readings for heteronyms in the folded
            # representation when indexing/searching native script!
            for alt in tok.alternatives[1:]:
                if alt.romaji and alt.romaji != tok.romaji:
                    romanized_parts.append(alt.romaji.replace("-", ""))
        source_for_ascii = " ".join(romanized_parts)
        primary_for_ascii = " ".join(primary_parts)
    else:
        source_for_ascii = raw.replace("-", "")
        primary_for_ascii = source_for_ascii

    ascii_norm = strip_diacritics_nfkc(source_for_ascii)
    exact_tokens = tuple(tok for tok in _NON_WORD_FOLD_RE.split(ascii_norm) if tok)
    exact_folded = " ".join(exact_tokens)

    primary_ascii = strip_diacritics_nfkc(primary_for_ascii)
    primary_toks = tuple(tok for tok in _NON_WORD_FOLD_RE.split(primary_ascii) if tok)

    phon_tokens = tuple(
        skel for tok in exact_tokens if (skel := phonetic_skeleton_token(tok))
    )
    primary_phon_tokens = tuple(
        skel for tok in primary_toks if (skel := phonetic_skeleton_token(tok))
    )
    phonetic_spaced = " ".join(phon_tokens)
    # Apply phonetic folding after joining compact tokens too so cross-token
    # consonant clusters (e.g. 'han' + 'gu' vs 'hangugo') fold identically!
    phonetic_compact = phonetic_skeleton_token("".join(primary_phon_tokens))
    return FoldedQuery(
        raw=raw,
        exact_folded=exact_folded,
        phonetic_spaced=phonetic_spaced,
        phonetic_compact=phonetic_compact,
        tokens=exact_tokens,
        phonetic_tokens=phon_tokens,
    )


def phoneme_error_rate(predicted: str, reference: str) -> float:
    """Compute character/phoneme edit distance divided by reference length (PER)."""
    p = re.sub(r"[\s.\-']+", "", predicted.casefold())
    r = re.sub(r"[\s.\-']+", "", reference.casefold())
    if not r:
        return 0.0 if not p else 1.0
    m, n = len(p), len(r)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        cur = [i] + [0] * n
        pi = p[i - 1]
        for j in range(1, n + 1):
            cost = 0 if pi == r[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[n] / float(n)


def disambiguate_reading_by_mora_duration(
    alternatives: Sequence[ReadingCandidate],
    observed_duration_sec: float,
    sec_per_mora: float,
) -> ReadingCandidate | None:
    """Choose the singing reading whose mora count best matches vocal duration.

    For example, if a 0.42 s vocal burst occurs in a track singing at 0.20 s/mora,
    2-mora 'あす' (asu, expected 0.40 s) beats 3-mora 'あした' (ashita, 0.60 s).
    """
    if not alternatives or observed_duration_sec <= 0.0 or sec_per_mora <= 0.0:
        return alternatives[0] if alternatives else None

    def _score(cand: ReadingCandidate) -> float:
        morae = count_kana_morae(cand.reading)
        expected_dur = morae * sec_per_mora
        dur_err = abs(observed_duration_sec - expected_dur) / max(0.05, sec_per_mora)
        prior_penalty = -0.35 * math.log(max(0.05, cand.weight))
        return dur_err + prior_penalty

    return min(alternatives, key=_score)
