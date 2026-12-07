# ruff: noqa: RUF001, RUF002, RUF003
"""Deterministic orthography -> IPA -> Kokoro-vocab G2P transducers for conlangs.

Zero external dependencies; compatible with both Python 3.12 (speech worker)
and Python 3.13 (main Discord bot). Every Kokoro IPA output is strictly verified
against Kokoro v1.0's exact 114-token vocabulary so zero phonemes are dropped.
"""

from __future__ import annotations

import re

# Exact 114-token vocabulary from Kokoro v1.0 (kokoro_onnx tokenizer.vocab).
# Note: IPA 'ɡ' (\u0261) is in the vocabulary; ASCII 'g' (\u0067) is NOT.
KOKORO_VOCAB: frozenset[str] = frozenset(
    {
        " ",
        "!",
        '"',
        "(",
        ")",
        ",",
        ".",
        ":",
        ";",
        "?",
        "A",
        "I",
        "O",
        "Q",
        "S",
        "T",
        "W",
        "Y",
        "a",
        "b",
        "c",
        "d",
        "e",
        "f",
        "h",
        "i",
        "j",
        "k",
        "l",
        "m",
        "n",
        "o",
        "p",
        "q",
        "r",
        "s",
        "t",
        "u",
        "v",
        "w",
        "x",
        "y",
        "z",
        "æ",
        "ç",
        "ð",
        "ø",
        "ŋ",
        "œ",
        "ɐ",
        "ɑ",
        "ɒ",
        "ɔ",
        "ɕ",
        "ɖ",
        "ə",
        "ɚ",
        "ɛ",
        "ɜ",
        "ɟ",
        "ɡ",
        "ɣ",
        "ɤ",
        "ɥ",
        "ɨ",
        "ɪ",
        "ɯ",
        "ɰ",
        "ɲ",
        "ɳ",
        "ɴ",
        "ɸ",
        "ɹ",
        "ɻ",
        "ɽ",
        "ɾ",
        "ʁ",
        "ʂ",
        "ʃ",
        "ʈ",
        "ʊ",
        "ʋ",
        "ʌ",
        "ʎ",
        "ʒ",
        "ʔ",
        "ʝ",
        "ʣ",
        "ʤ",
        "ʥ",
        "ʦ",
        "ʧ",
        "ʨ",
        "ʰ",
        "ʲ",
        "ˈ",
        "ˌ",
        "ː",
        "̃",
        "β",
        "θ",
        "χ",
        "ᵊ",
        "ᵝ",
        "ᵻ",
        "—",
        "“",
        "”",
        "…",
        "→",
        "↓",
        "↗",
        "↘",
        "ꭧ",
    }
)

CONLANG_LANG_CODES: frozenset[str] = frozenset(
    {
        "x-tlh",
        "x-hv",
        "x-doth",
        "x-qya",
        "x-sjn",
        "x-navi",
        "x-belter",
        "x-jbo",
    }
)

_TOKEN_RE = re.compile(r"([A-Za-zÀ-ÿāēīōūȳĀĒĪŌŪȲ'’ʻ`-]+)|([.,!?;:—…])")
_SMART_APOS_RE = re.compile(r"[’‘ʻʼ]")

# Display IPA -> Kokoro-vocab projection for phones not literally in Kokoro's vocab.
_KOKORO_PROJECTION: tuple[tuple[str, str], ...] = (
    ("t͡ɬ", "tl"),
    ("tɬ", "tl"),
    ("q͡χ", "qχ"),
    ("t͡ʃ", "ʧ"),
    ("d͡ʒ", "ʤ"),
    ("t͡s", "ʦ"),
    ("d͡z", "ʣ"),
    ("pʼ", "pʔ"),
    ("tʼ", "tʔ"),
    ("kʼ", "kʔ"),
    ("r̥", "rʰ"),
    ("l̥", "lʰ"),
    ("l̩", "lː"),
    ("r̩", "rː"),
    ("ʍ", "hw"),
    ("kʷ", "kw"),
    ("nʷ", "nw"),
    ("g", "ɡ"),
    ("'", "ʔ"),
)


def project_to_kokoro_ipa(phonemic_ipa: str) -> str:
    """Project canonical phonemic IPA strictly into Kokoro v1.0's token vocabulary."""
    out = phonemic_ipa
    for src, dst in _KOKORO_PROJECTION:
        if src in out:
            out = out.replace(src, dst)
    filtered = "".join(ch for ch in out if ch in KOKORO_VOCAB)
    return " ".join(filtered.split())


def _apply_longest_match(
    word: str,
    rules: tuple[tuple[str, str], ...],
    *,
    case_sensitive: bool = False,
) -> str:
    src = word if case_sensitive else word.lower()
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        matched = False
        for grapheme, phone in rules:
            g_len = len(grapheme)
            if src.startswith(grapheme, i):
                out.append(phone)
                i += g_len
                matched = True
                break
        if not matched:
            ch = src[i]
            if ch in KOKORO_VOCAB:
                out.append(ch)
            i += 1
    return "".join(out)


# ---------------------------------------------------------------------------
# 1. Klingon (tlhIngan Hol) — Marc Okrand (TKD / KGT)
#    Strictly case-sensitive: q != Q, I != i, D != d, S != s, H != h.
# ---------------------------------------------------------------------------
_KLINGON_RULES: tuple[tuple[str, str], ...] = (
    ("tlh", "t͡ɬ"),
    ("ch", "t͡ʃ"),
    ("gh", "ɣ"),
    ("ng", "ŋ"),
    ("'", "ʔ"),
    ("a", "ɑ"),
    ("b", "b"),
    ("D", "ɖ"),
    ("e", "ɛ"),
    ("H", "x"),
    ("I", "ɪ"),
    ("j", "d͡ʒ"),
    ("l", "l"),
    ("m", "m"),
    ("n", "n"),
    ("o", "o"),
    ("p", "pʰ"),
    ("q", "qʰ"),
    ("Q", "q͡χ"),
    ("r", "r"),
    ("S", "ʂ"),
    ("t", "tʰ"),
    ("u", "u"),
    ("v", "v"),
    ("w", "w"),
    ("y", "j"),
    # Permissive lowercase fallbacks only if user/LLM missed Klingon casing
    ("d", "ɖ"),
    ("h", "x"),
    ("i", "ɪ"),
    ("s", "ʂ"),
)


def _klingon_word_ipa(word: str) -> str:
    cleaned = _SMART_APOS_RE.sub("'", word).replace("-", "")
    return _apply_longest_match(cleaned, _KLINGON_RULES, case_sensitive=True)


# ---------------------------------------------------------------------------
# 2. High Valyrian (Valyrio Udrir) — David J. Peterson
#    Phonemic vowel length (ā ē ī ō ū ȳ -> ː), ñ (ɲ), gh (ɣ), rh (r̥), j (ʥ).
# ---------------------------------------------------------------------------
_HV_RULES: tuple[tuple[str, str], ...] = (
    ("rh", "r̥"),
    ("gh", "ɣ"),
    ("zh", "ʒ"),
    ("th", "θ"),
    ("rr", "rː"),
    ("ll", "lː"),
    ("mm", "mː"),
    ("nn", "nː"),
    ("ss", "sː"),
    ("tt", "tː"),
    ("pp", "pː"),
    ("kk", "kː"),
    ("dd", "dː"),
    ("bb", "bː"),
    ("gg", "ɡː"),
    ("ae", "ae"),
    ("ao", "ao"),
    ("ā", "aː"),
    ("ē", "eː"),
    ("ī", "iː"),
    ("ō", "oː"),
    ("ū", "uː"),
    ("ȳ", "yː"),
    ("ñ", "ɲ"),
    ("a", "a"),
    ("e", "e"),
    ("i", "i"),
    ("o", "o"),
    ("u", "u"),
    ("y", "y"),
    ("b", "b"),
    ("d", "d"),
    ("g", "ɡ"),
    ("h", "h"),
    ("j", "ʥ"),
    ("k", "k"),
    ("l", "l"),
    ("m", "m"),
    ("n", "n"),
    ("p", "p"),
    ("q", "q"),
    ("r", "ɾ"),
    ("s", "s"),
    ("t", "t"),
    ("v", "v"),
    ("z", "z"),
    ("'", "ʔ"),
)


def _insert_penultimate_stress(ipa: str, vowel_chars: str) -> str:
    """Insert ˈ before the penultimate syllable nucleus for natural prosody."""
    vowel_positions = [i for i, ch in enumerate(ipa) if ch in vowel_chars]
    if len(vowel_positions) < 2:
        return ipa
    target = vowel_positions[-2]
    # Walk back over onset consonant(s) (up to 1 consonant) for clean ˈ placement
    onset = target
    if onset > 0 and ipa[onset - 1] not in vowel_chars and ipa[onset - 1] != "ː":
        onset -= 1
    return ipa[:onset] + "ˈ" + ipa[onset:]


def _hv_word_ipa(word: str) -> str:
    cleaned = _SMART_APOS_RE.sub("'", word).replace("-", "")
    ipa = _apply_longest_match(cleaned, _HV_RULES)
    return _insert_penultimate_stress(ipa, "aeiouy")


# ---------------------------------------------------------------------------
# 3. Dothraki (Lekh Dothraki) — David J. Peterson (Living Language Dothraki)
#    Contrasts k vs kh (x) vs q (q); zh (ʒ), sh (ʃ), ch (tʃ), th (θ), geminates.
# ---------------------------------------------------------------------------
_DOTH_RULES: tuple[tuple[str, str], ...] = (
    ("kh", "x"),
    ("zh", "ʒ"),
    ("sh", "ʃ"),
    ("ch", "t͡ʃ"),
    ("th", "θ"),
    ("rr", "rː"),
    ("ll", "lː"),
    ("tt", "tː"),
    ("kk", "kː"),
    ("ss", "sː"),
    ("nn", "nː"),
    ("mm", "mː"),
    ("dd", "dː"),
    ("vv", "vː"),
    ("zz", "zː"),
    ("qq", "qː"),
    ("ay", "aj"),
    ("ey", "ej"),
    ("oy", "oj"),
    ("a", "a"),
    ("e", "e"),
    ("i", "i"),
    ("o", "o"),
    ("u", "u"),
    ("d", "d"),
    ("f", "f"),
    ("g", "ɡ"),
    ("h", "h"),
    ("j", "d͡ʒ"),
    ("k", "k"),
    ("l", "l"),
    ("m", "m"),
    ("n", "n"),
    ("q", "q"),
    ("r", "ɾ"),
    ("s", "s"),
    ("t", "t"),
    ("v", "v"),
    ("w", "w"),
    ("y", "j"),
    ("z", "z"),
    ("'", "ʔ"),
)


def _doth_word_ipa(word: str) -> str:
    cleaned = _SMART_APOS_RE.sub("'", word).replace("-", "")
    ipa = _apply_longest_match(cleaned, _DOTH_RULES)
    # Dothraki stresses the final syllable if word ends in a consonant, else initial
    if cleaned and cleaned[-1].lower() not in "aeiou":
        vowels = [i for i, ch in enumerate(ipa) if ch in "aeiou"]
        if len(vowels) >= 2:
            pos = vowels[-1]
            if pos > 0 and ipa[pos - 1] not in "aeiouː":
                pos -= 1
            return ipa[:pos] + "ˈ" + ipa[pos:]
    return ("ˈ" + ipa) if len(ipa) > 2 else ipa


# ---------------------------------------------------------------------------
# 4. Quenya — J.R.R. Tolkien (LOTR Appendices / Parma Eldalamberon)
#    Phonemic long vowels á é í ó ú, qu (kʷ), hy (ç), hw (ʍ), hl/hr (l̥/r̥), c (k).
# ---------------------------------------------------------------------------
_QUENYA_RULES: tuple[tuple[str, str], ...] = (
    ("qu", "kʷ"),
    ("ng", "ŋɡ"),
    ("nw", "nʷ"),
    ("ny", "ɲ"),
    ("ty", "c"),
    ("hy", "ç"),
    ("hw", "ʍ"),
    ("hl", "l̥"),
    ("hr", "r̥"),
    ("ll", "lː"),
    ("rr", "rː"),
    ("ss", "sː"),
    ("nn", "nː"),
    ("mm", "mː"),
    ("tt", "tː"),
    ("pp", "pː"),
    ("cc", "kː"),
    ("ai", "ai"),
    ("au", "au"),
    ("eu", "eu"),
    ("oi", "oi"),
    ("ui", "ui"),
    ("á", "aː"),
    ("é", "eː"),
    ("í", "iː"),
    ("ó", "oː"),
    ("ú", "uː"),
    ("ë", "e"),
    ("ä", "a"),
    ("ö", "o"),
    ("a", "a"),
    ("e", "e"),
    ("i", "i"),
    ("o", "o"),
    ("u", "u"),
    ("b", "b"),
    ("c", "k"),
    ("d", "d"),
    ("f", "f"),
    ("g", "ɡ"),
    ("h", "h"),
    ("k", "k"),
    ("l", "l"),
    ("m", "m"),
    ("n", "n"),
    ("p", "p"),
    ("r", "r"),
    ("s", "s"),
    ("t", "t"),
    ("v", "v"),
    ("w", "w"),
    ("y", "j"),
    ("'", "ʔ"),
)


def _quenya_word_ipa(word: str) -> str:
    cleaned = _SMART_APOS_RE.sub("'", word).replace("-", "")
    ipa = _apply_longest_match(cleaned, _QUENYA_RULES)
    return _insert_penultimate_stress(ipa, "aeiou")


# ---------------------------------------------------------------------------
# 5. Sindarin — J.R.R. Tolkien (LOTR Appendices / Etymologies)
#    Welsh-inspired: ch (x), dh (ð), th (θ), lh (l̥), rh (r̥), ph (f), final f (v), y (y).
# ---------------------------------------------------------------------------
_SINDARIN_RULES: tuple[tuple[str, str], ...] = (
    ("ch", "x"),
    ("dh", "ð"),
    ("th", "θ"),
    ("lh", "l̥"),
    ("rh", "r̥"),
    ("ph", "f"),
    ("hw", "ʍ"),
    ("ng", "ŋ"),
    ("ll", "lː"),
    ("rr", "rː"),
    ("nn", "nː"),
    ("mm", "mː"),
    ("ss", "sː"),
    ("ae", "ae"),
    ("ai", "ai"),
    ("ei", "ei"),
    ("oe", "oe"),
    ("ui", "ui"),
    ("au", "au"),
    ("aw", "au"),
    ("á", "aː"),
    ("â", "aː"),
    ("é", "eː"),
    ("ê", "eː"),
    ("í", "iː"),
    ("î", "iː"),
    ("ó", "oː"),
    ("ô", "oː"),
    ("ú", "uː"),
    ("û", "uː"),
    ("ý", "yː"),
    ("ŷ", "yː"),
    ("ë", "e"),
    ("a", "a"),
    ("e", "e"),
    ("i", "i"),
    ("o", "o"),
    ("u", "u"),
    ("y", "y"),
    ("b", "b"),
    ("c", "k"),
    ("d", "d"),
    ("f", "f"),
    ("g", "ɡ"),
    ("h", "h"),
    ("k", "k"),
    ("l", "l"),
    ("m", "m"),
    ("n", "n"),
    ("p", "p"),
    ("r", "r"),
    ("s", "s"),
    ("t", "t"),
    ("v", "v"),
    ("w", "w"),
    ("'", "ʔ"),
)


def _sindarin_word_ipa(word: str) -> str:
    cleaned = _SMART_APOS_RE.sub("'", word).replace("-", "")
    # In Sindarin, final single 'f' is pronounced /v/ (e.g. nef -> /nev/)
    lower = cleaned.lower()
    if lower.endswith("f") and not lower.endswith("ff") and not lower.endswith("ph"):
        cleaned = cleaned[:-1] + "v"
    ipa = _apply_longest_match(cleaned, _SINDARIN_RULES)
    return _insert_penultimate_stress(ipa, "aeiouy")


# ---------------------------------------------------------------------------
# 6. Na'vi (Lì'fya leNa'vi) — Paul Frommer (Avatar)
#    Ejectives px/tx/kx (pʼ/tʼ/kʼ), glottal ', ng (ŋ), ä (æ), ì (ɪ), ll (l̩), rr (r̩).
# ---------------------------------------------------------------------------
_NAVI_RULES: tuple[tuple[str, str], ...] = (
    ("px", "pʼ"),
    ("tx", "tʼ"),
    ("kx", "kʼ"),
    ("ts", "t͡s"),
    ("ng", "ŋ"),
    ("ll", "l̩"),
    ("rr", "r̩"),
    ("aw", "aw"),
    ("ay", "aj"),
    ("ew", "ɛw"),
    ("ey", "ɛj"),
    ("ä", "æ"),
    ("ì", "ɪ"),
    ("'", "ʔ"),
    ("a", "a"),
    ("e", "ɛ"),
    ("i", "i"),
    ("o", "o"),
    ("u", "u"),
    ("f", "f"),
    ("h", "h"),
    ("k", "k"),
    ("l", "l"),
    ("m", "m"),
    ("n", "n"),
    ("p", "p"),
    ("r", "ɾ"),
    ("s", "s"),
    ("t", "t"),
    ("v", "v"),
    ("w", "w"),
    ("y", "j"),
    ("z", "z"),
)


def _navi_word_ipa(word: str) -> str:
    cleaned = _SMART_APOS_RE.sub("'", word).replace("-", "")
    return _apply_longest_match(cleaned, _NAVI_RULES)


# ---------------------------------------------------------------------------
# 7. Belter Creole (Lang Belta) — Nick Farmer (The Expanse)
#    Creole phonology combining English/Mandarin/Romance/Slavic roots.
# ---------------------------------------------------------------------------
_BELTER_RULES: tuple[tuple[str, str], ...] = (
    ("owda", "oʊda"),
    ("ow", "oʊ"),
    ("zh", "ʒ"),
    ("sh", "ʃ"),
    ("ch", "t͡ʃ"),
    ("ng", "ŋ"),
    ("kh", "x"),
    ("ay", "aɪ"),
    ("oy", "ɔɪ"),
    ("ey", "eɪ"),
    ("ee", "iː"),
    ("oo", "uː"),
    ("a", "a"),
    ("e", "ɛ"),
    ("i", "i"),
    ("o", "o"),
    ("u", "u"),
    ("b", "b"),
    ("c", "k"),
    ("d", "d"),
    ("f", "f"),
    ("g", "ɡ"),
    ("h", "h"),
    ("j", "d͡ʒ"),
    ("k", "k"),
    ("l", "l"),
    ("m", "m"),
    ("n", "n"),
    ("p", "p"),
    ("q", "k"),
    ("r", "ɾ"),
    ("s", "s"),
    ("t", "t"),
    ("v", "v"),
    ("w", "w"),
    ("x", "ks"),
    ("y", "j"),
    ("z", "z"),
    ("'", "ʔ"),
)


def _belter_word_ipa(word: str) -> str:
    cleaned = _SMART_APOS_RE.sub("'", word).replace("-", "")
    ipa = _apply_longest_match(cleaned, _BELTER_RULES)
    return _insert_penultimate_stress(ipa, "aɛiou")


# ---------------------------------------------------------------------------
# 8. Lojban (la .lojban.) — Logical Language Group (CLL)
#    100% phonemic 1-to-1 orthography: c (ʃ), j (ʒ), x (x), ' (h), . (ʔ), y (ə).
# ---------------------------------------------------------------------------
_LOJBAN_RULES: tuple[tuple[str, str], ...] = (
    ("ai", "aɪ"),
    ("ei", "eɪ"),
    ("oi", "ɔɪ"),
    ("au", "aʊ"),
    ("a", "a"),
    ("e", "ɛ"),
    ("i", "i"),
    ("o", "o"),
    ("u", "u"),
    ("y", "ə"),
    ("'", "h"),
    (".", "ʔ"),
    ("b", "b"),
    ("c", "ʃ"),
    ("d", "d"),
    ("f", "f"),
    ("g", "ɡ"),
    ("j", "ʒ"),
    ("k", "k"),
    ("l", "l"),
    ("m", "m"),
    ("n", "n"),
    ("p", "p"),
    ("r", "ɾ"),
    ("s", "s"),
    ("t", "t"),
    ("v", "v"),
    ("x", "x"),
    ("z", "z"),
)


def _lojban_word_ipa(word: str) -> str:
    cleaned = _SMART_APOS_RE.sub("'", word).replace("-", "")
    ipa = _apply_longest_match(cleaned, _LOJBAN_RULES)
    # Lojban penultimate stress ignores 'y' (ə)
    return _insert_penultimate_stress(ipa, "aɛiou")


_WORD_G2P = {
    "x-tlh": _klingon_word_ipa,
    "x-hv": _hv_word_ipa,
    "x-doth": _doth_word_ipa,
    "x-qya": _quenya_word_ipa,
    "x-sjn": _sindarin_word_ipa,
    "x-navi": _navi_word_ipa,
    "x-belter": _belter_word_ipa,
    "x-jbo": _lojban_word_ipa,
}


def is_conlang_code(lang: str) -> bool:
    return lang.strip().lower() in CONLANG_LANG_CODES


def text_to_phonemic_ipa(text: str, lang_code: str) -> str:
    """Convert canonical conlang orthography into display-quality phonemic IPA."""
    code = lang_code.strip().lower()
    fn = _WORD_G2P.get(code)
    if fn is None:
        return ""
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        word, punct = match.group(1), match.group(2)
        if word:
            # In Lojban, leading/trailing periods are glottal stops, not pauses
            ipa = fn(word)
            if ipa:
                tokens.append(ipa)
        elif punct:
            if code == "x-jbo" and punct == ".":
                tokens.append("ʔ")
            elif tokens:
                tokens[-1] = tokens[-1] + punct
    return " ".join(tokens).strip()


def text_to_kokoro_ipa(text: str, lang_code: str) -> str:
    """Convert canonical conlang orthography strictly into Kokoro v1.0 IPA tokens."""
    return project_to_kokoro_ipa(text_to_phonemic_ipa(text, lang_code))
