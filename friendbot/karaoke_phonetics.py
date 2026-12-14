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

from friendbot import fast

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ReadingCandidate:
    """One plausible sung pronunciation for a token span."""

    reading: str
    romaji: str
    phonemes: str
    weight: float = 1.0
    note: str = ""


@dataclass(frozen=True, slots=True)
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


@dataclass(frozen=True, slots=True)
class AnalyzedPhrase:
    """Phonological analysis of a single lyric line or phrase."""

    surface: str
    language: str
    tokens: tuple[AnalyzedToken, ...]
    romaji: str
    phonemes: str
    mora_count: int


@dataclass(frozen=True, slots=True)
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
    if text.isascii():
        return "en"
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
    if text.isascii():
        return False
    return any(is_hangul(c) or is_kana(c) or is_cjk_ideograph(c) for c in text)


# ---------------------------------------------------------------------------
# Korean Singing Phonology FST (표준발음법 from raw NFD Hangul Jamo)
# ---------------------------------------------------------------------------


def _pairs(block: str) -> dict[str, str]:
    return dict(tok.split(":", 1) for tok in block.split())


def _kana_pairs(block: str) -> dict[str, tuple[str, str]]:
    out: dict[str, tuple[str, str]] = {}
    for tok in block.split():
        k, rhs = tok.split(":", 1)
        r, sep, ipa = rhs.partition("/")
        out[k] = (r, ipa if sep else r)
    return out


_KO_LEADS: tuple[str, ...] = tuple("ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ")
_KO_VOWELS: tuple[str, ...] = tuple("ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ")
_KO_TAILS: tuple[str, ...] = (
    "",
    *tuple("ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"),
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
    **_pairs(
        """
        ㄱ:ㄱ ㄲ:ㄱ ㅋ:ㄱ ㄷ:ㄷ ㅅ:ㄷ ㅆ:ㄷ ㅈ:ㄷ ㅊ:ㄷ ㅌ:ㄷ ㅎ:ㄷ ㅂ:ㅂ ㅍ:ㅂ
        ㄴ:ㄴ ㄹ:ㄹ ㅁ:ㅁ ㅇ:ㅇ
        """
    ),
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
    **_pairs(
        """
        ㄱ:g ㄲ:kk ㄴ:n ㄷ:d ㄸ:tt ㄹ:r ㅁ:m ㅂ:b ㅃ:pp ㅅ:s ㅆ:ss ㅈ:j ㅉ:jj ㅊ:ch
        ㅋ:k ㅌ:t ㅍ:p ㅎ:h
        """
    ),
    "ㅇ": "",
}

_KO_VOWEL_ROMAJI: dict[str, str] = _pairs(
    """
        ㅏ:a ㅐ:ae ㅑ:ya ㅒ:yae ㅓ:eo ㅔ:e ㅕ:yeo ㅖ:ye ㅗ:o ㅘ:wa ㅙ:wae ㅚ:oe
        ㅛ:yo ㅜ:u ㅝ:wo ㅞ:we ㅟ:wi ㅠ:yu ㅡ:eu ㅢ:ui ㅣ:i
    """
)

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
    **_pairs(
        """
        ㄱ:k ㄲ:k͈ ㄴ:n ㄷ:t ㄸ:t͈ ㄹ:ɾ ㅁ:m ㅂ:p ㅃ:p͈ ㅅ:s ㅆ:s͈ ㅈ:tɕ ㅉ:tɕ͈
        ㅊ:tɕʰ ㅋ:kʰ ㅌ:tʰ ㅍ:pʰ ㅎ:h
        """
    ),
    "ㅇ": "",
}

_KO_VOWEL_IPA: dict[str, str] = _pairs(
    """
        ㅏ:a ㅐ:ɛ ㅑ:ja ㅒ:jɛ ㅓ:ʌ ㅔ:e ㅕ:jʌ ㅖ:je ㅗ:o ㅘ:wa ㅙ:wɛ ㅚ:ø ㅛ:jo ㅜ:u
        ㅝ:wʌ ㅞ:we ㅟ:y ㅠ:ju ㅡ:ɯ ㅢ:ɰi ㅣ:i
    """
)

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

_KANA_DIGRAPH_ROM: dict[str, tuple[str, str]] = _kana_pairs(
    """
        きゃ:kya/kʲa きゅ:kyu/kʲɯ きょ:kyo/kʲo ぎゃ:gya/ɡʲa ぎゅ:gyu/ɡʲɯ
        ぎょ:gyo/ɡʲo しゃ:sha/ɕa しゅ:shu/ɕɯ しょ:sho/ɕo しぇ:she/ɕe じゃ:ja/ʥa
        じゅ:ju/ʥɯ じょ:jo/ʥo じぇ:je/ʥe ちゃ:cha/tɕa ちゅ:chu/tɕɯ ちょ:cho/tɕo
        ちぇ:che/tɕe ぢゃ:ja/ʥa ぢゅ:ju/ʥɯ ぢょ:jo/ʥo にゃ:nya/ɲa にゅ:nyu/ɲɯ
        にょ:nyo/ɲo ひゃ:hya/ça ひゅ:hyu/çɯ ひょ:hyo/ço びゃ:bya/bʲa びゅ:byu/bʲɯ
        びょ:byo/bʲo ぴゃ:pya/pʲa ぴゅ:pyu/pʲɯ ぴょ:pyo/pʲo みゃ:mya/mʲa
        みゅ:myu/mʲɯ みょ:myo/mʲo りゃ:rya/ɾʲa りゅ:ryu/ɾʲɯ りょ:ryo/ɾʲo ふぁ:fa/ɸa
        ふぃ:fi/ɸi ふぇ:fe/ɸe ふぉ:fo/ɸo てぃ:ti でぃ:di とぅ:tu/tɯ どぅ:du/dɯ
        うぃ:wi うぇ:we うぉ:wo つぁ:tsa つぃ:tsi つぇ:tse つぉ:tso ゔぁ:va/ba
        ゔぃ:vi/bi ゔぇ:ve/be ゔぉ:vo/bo
    """
)

_KANA_MONO_ROM: dict[str, tuple[str, str]] = _kana_pairs(
    """
        あ:a い:i う:u/ɯ え:e お:o ぁ:a ぃ:i ぅ:u/ɯ ぇ:e ぉ:o か:ka き:ki く:ku/kɯ
        け:ke こ:ko が:ga/ɡa ぎ:gi/ɡi ぐ:gu/ɡɯ げ:ge/ɡe ご:go/ɡo さ:sa し:shi/ɕi
        す:su/sɯ せ:se そ:so ざ:za じ:ji/ʥi ず:zu/zɯ ぜ:ze ぞ:zo た:ta ち:chi/tɕi
        つ:tsu/tsɯ て:te と:to だ:da ぢ:ji/ʥi づ:zu/zɯ で:de ど:do な:na に:ni/ɲi
        ぬ:nu/nɯ ね:ne の:no は:ha ひ:hi/çi ふ:fu/ɸɯ へ:he ほ:ho ば:ba び:bi
        ぶ:bu/bɯ べ:be ぼ:bo ぱ:pa ぴ:pi ぷ:pu/pɯ ぺ:pe ぽ:po ま:ma み:mi む:mu/mɯ
        め:me も:mo や:ya/ja ゆ:yu/jɯ よ:yo/jo ら:ra/ɾa り:ri/ɾi る:ru/ɾɯ れ:re/ɾe
        ろ:ro/ɾo わ:wa ゐ:i ゑ:e を:o ゔ:vu/bɯ
    """
)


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


@dataclass(frozen=True, slots=True)
class _JaLexEntry:
    surface: str
    pos: str
    # Ordered list of (kana_reading, weight, note)
    readings: tuple[tuple[str, float, str], ...]
    cost: float = 0.8


# Curated Japanese morphological & karaoke singing lexicon (including heteronyms
# and common lyric gikun readings, plus lexical kana words so particles は/へ
# are never misread inside content words like はな, はる, へや).
def _parse_ja_entries(
    block: str,
) -> tuple[tuple[str, str, tuple[tuple[str, float, str], ...], float], ...]:
    out: list[tuple[str, str, tuple[tuple[str, float, str], ...], float]] = []
    for tok in block.split():
        head, eq, rhs = tok.partition("=")
        surf, pos, cost_s = head.split("/")
        cost = float(cost_s)
        if not eq:
            cands: tuple[tuple[str, float, str], ...] = ((surf, 1.0, "default"),)
        elif "@" not in rhs:
            cands = ((rhs, 1.0, "default"),)
        else:
            cands = tuple(
                (r, float(w), note)
                for alt in rhs.split("|")
                for r, rest in (alt.split("@", 1),)
                for w, note in (rest.split("#", 1),)
            )
        out.append((surf, pos, cands, cost))
    return tuple(out)


_JA_RAW_ENTRIES = _parse_ja_entries(
    """
        私/PRON/0.4=わたし@0.78#default|あたし@0.22#colloquial/singing
        わたし/PRON/0.35 僕/PRON/0.4=ぼく ぼく/PRON/0.4 俺/PRON/0.4=おれ
        君/PRON/0.4=きみ きみ/PRON/0.4 貴方/PRON/0.35=あなた あなた/PRON/0.35
        誰/PRON/0.45=だれ 誰も/PRON/0.35=だれも これ/PRON/0.35 それ/PRON/0.35
        あれ/PRON/0.35 どれ/PRON/0.35 ここ/PRON/0.35 そこ/PRON/0.35 どこ/PRON/0.35
        こと/NOUN/0.38 もの/NOUN/0.38 とき/NOUN/0.38 ため/NOUN/0.38 どう/ADV/0.38
        どうして/ADV/0.28 なぜ/ADV/0.38 いつ/ADV/0.38 何か/PRON/0.35=なにか
        何も/PRON/0.35=なにも 何/PRON/0.5=なに@0.72#default|なん@0.28#before-t/d/n
        一人/NOUN/0.3=ひとり@0.88#default|いちにん@0.12#formal ひとり/NOUN/0.35
        二人/NOUN/0.3=ふたり@0.9#default|ににん@0.1#formal ふたり/NOUN/0.35
        みんな/NOUN/0.35 人々/NOUN/0.35=ひとびと 友達/NOUN/0.35=ともだち
        恋人/NOUN/0.35=こいびと 大人/NOUN/0.35=おとな 子供/NOUN/0.35=こども
        人/NOUN/0.55=ひと@0.85#default|じん@0.15#suffix
        明日/NOUN/0.3=あした@0.65#default|あす@0.35#singing/poetic
        今日/NOUN/0.3=きょう@0.86#default|こんにち@0.14#formal 昨日/NOUN/0.3=きのう
        今夜/NOUN/0.3=こんや 今/NOUN/0.45=いま
        運命/NOUN/0.28=うんめい@0.7#default|さだめ@0.3#singing/gikun
        宇宙/NOUN/0.28=うちゅう@0.68#default|そら@0.32#singing/gikun
        永遠/NOUN/0.28=えいえん@0.68#default|とわ@0.32#singing/gikun
        瞬間/NOUN/0.28=しゅんかん@0.72#default|とき@0.28#singing/gikun
        時間/NOUN/0.3=じかん@0.76#default|とき@0.24#singing/gikun
        時代/NOUN/0.3=じだい
        未来/NOUN/0.3=みらい@0.82#default|あした@0.18#singing/gikun
        過去/NOUN/0.35=かこ 世界/NOUN/0.28=せかい 奇跡/NOUN/0.3=きせき
        約束/NOUN/0.3=やくそく 季節/NOUN/0.3=きせつ 物語/NOUN/0.25=ものがたり
        本当/NOUN/0.3=ほんとう
        本気/NOUN/0.3=ほんき@0.75#default|まじ@0.25#singing/colloquial
        大丈夫/NOUN/0.25=だいじょうぶ ありがとう/INTERJ/0.2 さよなら/INTERJ/0.25
        さようなら/INTERJ/0.2 こんにちは/INTERJ/0.2=こんにちわ
        こんばんは/INTERJ/0.2=こんばんわ 夜空/NOUN/0.28=よぞら
        星空/NOUN/0.28=ほしぞら 青空/NOUN/0.28=あおぞら
        空/NOUN/0.45=そら@0.88#default|から@0.12#empty
        夜/NOUN/0.45=よる@0.84#default|よ@0.16#poetic 朝/NOUN/0.45=あさ
        昼/NOUN/0.45=ひる 星/NOUN/0.45=ほし 月/NOUN/0.45=つき 太陽/NOUN/0.3=たいよう
        光/NOUN/0.45=ひかり 闇/NOUN/0.45=やみ 影/NOUN/0.45=かげ 風/NOUN/0.45=かぜ
        雨/NOUN/0.45=あめ 雪/NOUN/0.45=ゆき 雲/NOUN/0.45=くも 海/NOUN/0.45=うみ
        山/NOUN/0.45=やま 川/NOUN/0.45=かわ 桜/NOUN/0.45=さくら
        桜坂/NOUN/0.25=さくらざか 坂/NOUN/0.45=さか@0.7#default|ざか@0.3#rendaku
        花火/NOUN/0.28=はなび 打上花火/NOUN/0.22=うちあげはなび
        打ち上げ花火/NOUN/0.22=うちあげはなび 打上/NOUN/0.3=うちあげ
        残酷/ADJ/0.28=ざんこく 天使/NOUN/0.28=てんし 神話/NOUN/0.28=しんわ
        少年/NOUN/0.28=しょうねん 紅蓮華/NOUN/0.22=ぐれんげ 粉雪/NOUN/0.28=こなゆき
        地球/NOUN/0.28=ちきゅう@0.8#default|ほし@0.2#singing/gikun
        大都会/NOUN/0.25=だいとかい 小さな/ADJ/0.25=ちいさな 広い/ADJ/0.3=ひろい
        花/NOUN/0.45=はな はな/NOUN/0.35 はる/NOUN/0.35 春/NOUN/0.45=はる
        夏/NOUN/0.45=なつ 秋/NOUN/0.45=あき 冬/NOUN/0.45=ふゆ 部屋/NOUN/0.3=へや
        へや/NOUN/0.3 夢/NOUN/0.45=ゆめ 愛/NOUN/0.45=あい 恋/NOUN/0.45=こい
        心/NOUN/0.45=こころ こころ/NOUN/0.35 涙/NOUN/0.45=なみだ
        笑顔/NOUN/0.3=えがお 想い/NOUN/0.3=おもい 思い出/NOUN/0.25=おもいで
        気持ち/NOUN/0.28=きもち 鼓動/NOUN/0.3=こどう 瞳/NOUN/0.45=ひとみ
        翼/NOUN/0.45=つばさ 音楽/NOUN/0.28=おんがく 歌声/NOUN/0.28=うたごえ
        歌/NOUN/0.45=うた 声/NOUN/0.45=こえ 言葉/NOUN/0.3=ことば 手/NOUN/0.5=て
        指/NOUN/0.45=ゆび 胸/NOUN/0.45=むね 背中/NOUN/0.3=せなか
        名前/NOUN/0.3=なまえ 場所/NOUN/0.3=ばしょ 理由/NOUN/0.3=りゆう
        答え/NOUN/0.3=こたえ 秘密/NOUN/0.3=ひみつ 真実/NOUN/0.3=しんじつ
        希望/NOUN/0.3=きぼう 孤独/NOUN/0.3=こどく 魔法/NOUN/0.3=まほう
        街/NOUN/0.45=まち 道/NOUN/0.45=みち 扉/NOUN/0.45=とびら 鍵/NOUN/0.45=かぎ
        恋愛/NOUN/0.28=れんあい 学校/NOUN/0.28=がっこう 電車/NOUN/0.28=でんしゃ
        日本/NOUN/0.28=にほん@0.78#default|にっぽん@0.22#emphatic
        東京/NOUN/0.28=とうきょう 始まり/NOUN/0.28=はじまり 終わり/NOUN/0.28=おわり
        強さ/NOUN/0.28=つよさ 優しさ/NOUN/0.28=やさしさ 寂しさ/NOUN/0.28=さびしさ
        駆ける/VERB/0.25=かける 駆け抜ける/VERB/0.2=かけぬける
        歌おう/VERB/0.25=うたおう 歌う/VERB/0.3=うたう 歌って/VERB/0.25=うたって
        歌えば/VERB/0.25=うたえば
        行く/VERB/0.35=いく@0.75#default|ゆく@0.25#singing/poetic いく/VERB/0.38
        ゆく/VERB/0.38
        行こう/VERB/0.28=いこう@0.78#default|ゆこう@0.22#singing/poetic
        行って/VERB/0.3=いって 来る/VERB/0.35=くる 来て/VERB/0.35=きて
        見る/VERB/0.35=みる 見てる/VERB/0.24=みてる 見ている/VERB/0.22=みている
        見ていた/VERB/0.22=みていた 見て/VERB/0.35=みて 待ってる/VERB/0.24=まってる
        知ってる/VERB/0.24=しってる 知った/VERB/0.28=しった 終わる/VERB/0.28=おわる
        廻して/VERB/0.25=まわして 見える/VERB/0.3=みえる 見上げて/VERB/0.25=みあげて
        見つける/VERB/0.25=みつける 見つけた/VERB/0.25=みつけた
        忘れない/VERB/0.22=わすれない 忘れて/VERB/0.25=わすれて
        忘れる/VERB/0.25=わすれる 信じて/VERB/0.25=しんじて
        信じる/VERB/0.25=しんじる 守る/VERB/0.3=まもる 守って/VERB/0.25=まもって
        届く/VERB/0.3=とどく 届いて/VERB/0.25=とどいて 響く/VERB/0.3=ひびく
        響いて/VERB/0.25=ひびいて 輝く/VERB/0.28=かがやく
        輝いて/VERB/0.25=かがやいて 溢れる/VERB/0.28=あふれる
        溢れて/VERB/0.25=あふれて 消える/VERB/0.28=きえる
        消えない/VERB/0.24=きえない 消えて/VERB/0.28=きえて 変わる/VERB/0.28=かわる
        変わらない/VERB/0.22=かわらない 走る/VERB/0.3=はしる
        走って/VERB/0.25=はしって 笑う/VERB/0.3=わらう 笑って/VERB/0.25=わらって
        泣く/VERB/0.35=なく 泣いて/VERB/0.28=ないて 願う/VERB/0.3=ねがう
        祈る/VERB/0.3=いのる 探す/VERB/0.3=さがす 探して/VERB/0.25=さがして
        抱きしめて/VERB/0.2=だきしめて 抱きしめる/VERB/0.2=だきしめる
        離さない/VERB/0.22=はなさない 止まらない/VERB/0.22=とまらない
        飛ぶ/VERB/0.35=とぶ 飛んで/VERB/0.28=とんで 踊る/VERB/0.3=おどる
        踊ろう/VERB/0.25=おどろう 愛してる/VERB/0.22=あいしてる
        愛している/VERB/0.2=あいしている 思う/VERB/0.3=おもう
        思って/VERB/0.25=おもって 言う/VERB/0.35=いう 言って/VERB/0.3=いって
        聞く/VERB/0.35=きく 聴く/VERB/0.35=きく 聞こえる/VERB/0.25=きこえる
        待って/VERB/0.28=まって 待つ/VERB/0.35=まつ 会いたい/VERB/0.24=あいたい
        会える/VERB/0.28=あえる 逢いたい/VERB/0.24=あいたい
        生きている/VERB/0.22=いきている 生きる/VERB/0.28=いきる 咲く/VERB/0.35=さく
        咲いて/VERB/0.28=さいて 降る/VERB/0.35=ふる 降って/VERB/0.28=ふって
        揺れる/VERB/0.28=ゆれる 溶ける/VERB/0.28=とける 越えて/VERB/0.28=こえて
        超えて/VERB/0.28=こえて 叫ぶ/VERB/0.3=さけぶ 叫んで/VERB/0.25=さけんで
        描く/VERB/0.3=えがく 描いた/VERB/0.25=えがいた 歩こう/VERB/0.25=あるこう
        歩く/VERB/0.3=あるく 歩いて/VERB/0.25=あるいて 好き/ADJ/0.35=すき
        大好き/ADJ/0.25=だいすき 綺麗/ADJ/0.3=きれい きれい/ADJ/0.35
        白い/ADJ/0.3=しろい 青い/ADJ/0.3=あおい 赤い/ADJ/0.3=あかい
        黒い/ADJ/0.3=くろい 遠い/ADJ/0.3=とおい 近い/ADJ/0.3=ちかい
        新しい/ADJ/0.25=あたらしい 優しい/ADJ/0.25=やさしい 悲しい/ADJ/0.25=かなしい
        嬉しい/ADJ/0.25=うれしい 切ない/ADJ/0.25=せつない 痛い/ADJ/0.3=いたい
        熱い/ADJ/0.3=あつい 冷たい/ADJ/0.28=つめたい 暗い/ADJ/0.3=くらい
        明るい/ADJ/0.28=あかるい 眩しい/ADJ/0.28=まぶしい きっと/ADV/0.3
        ずっと/ADV/0.3 もっと/ADV/0.3 いつも/ADV/0.3 いつか/ADV/0.3
        もう一度/ADV/0.22=もういちど また/ADV/0.35 まだ/ADV/0.35 もう/ADV/0.35
        ただ/ADV/0.35 この/ADJ/0.35 その/ADJ/0.35 あの/ADJ/0.35 どんな/ADJ/0.3
        こんな/ADJ/0.3 だ/AUX/0.45 です/AUX/0.35 だよ/AUX/0.35 だね/AUX/0.35
        じゃない/AUX/0.28 ない/AUX/0.4 ます/AUX/0.35 ました/AUX/0.3 たい/AUX/0.4
        から/PART/0.42 まで/PART/0.42 だけ/PART/0.42 でも/PART/0.42 けど/PART/0.42
        なら/PART/0.42 って/PART/0.42 へと/PART/0.35=えと@1#particle
        には/PART/0.32=にわ@1#particle では/PART/0.32=でわ@1#particle
        とは/PART/0.32=とわ@1#particle は/PART/0.48=わ@1#topic-particle
        へ/PART/0.48=え@1#directional-particle
        を/PART/0.35=お@0.85#object-particle|を@0.15#classical-wo
        が/PART/0.45=が@1#particle の/PART/0.45=の@1#particle
        に/PART/0.45=に@1#particle で/PART/0.45=で@1#particle
        と/PART/0.45=と@1#particle も/PART/0.45=も@1#particle
        や/PART/0.5=や@1#particle か/PART/0.5=か@1#particle
        ね/PART/0.5=ね@1#particle よ/PART/0.5=よ@1#particle
        な/PART/0.52=な@1#particle 一/NOUN/0.6=いち@0.8#default|ひと@0.2#kun
        二/NOUN/0.6=に 三/NOUN/0.6=さん 四/NOUN/0.6=よん@0.7#default|し@0.3#on
        五/NOUN/0.6=ご 六/NOUN/0.6=ろく 七/NOUN/0.6=なな@0.7#default|しち@0.3#on
        八/NOUN/0.6=はち 九/NOUN/0.6=きゅう 十/NOUN/0.6=じゅう
    """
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


@dataclass(frozen=True, slots=True)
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
    if text.isascii():
        return text.lower()
    norm = unicodedata.normalize("NFKC", text)
    decomposed = unicodedata.normalize("NFD", norm)
    stripped = "".join(
        ch for ch in decomposed if unicodedata.category(ch) not in _COMBINING_MARK_CATS
    )
    return unicodedata.normalize("NFC", stripped).casefold()


def phonetic_skeleton_token(token: str) -> str:
    """Fold a single ASCII romanized token into its phonetic confusion skeleton."""
    if token.isascii():
        native = fast.phonetic_skeleton_ascii(token)
        if native is not None:
            return native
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
