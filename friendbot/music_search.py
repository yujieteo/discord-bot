from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

SEARCH_TOKEN_PATTERN = re.compile(
    r"[a-z0-9]+|[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]+"
)

_STOPWORD_TEXT = """
    the and for with from official video audio lyrics lyric song music hd hq mv feat ft
    in of on to by at de la le les du des et der die das und von im am
    major minor flat sharp dur moll
"""
STOPWORDS = frozenset(_STOPWORD_TEXT.split())

# Generic musical nouns/instruments that are context but NOT unique entity anchors
# on their own (matching "piano concerto" without "svetlanov" is a wrong piece).
CLASSICAL_FORMS = frozenset(
    {
        "concerto",
        "symphony",
        "sonata",
        "sonatina",
        "quartet",
        "quintet",
        "sextet",
        "octet",
        "trio",
        "duo",
        "prelude",
        "preludes",
        "etude",
        "etudes",
        "ballade",
        "nocturne",
        "overture",
        "ouverture",
        "suite",
        "variations",
        "rhapsody",
        "fugue",
        "requiem",
        "mass",
        "opera",
        "ballet",
        "fantasia",
        "fantasy",
        "scherzo",
        "waltz",
        "mazurka",
        "polonaise",
        "impromptu",
        "serenade",
        "berceuse",
        "barcarolle",
        "toccata",
        "elegy",
        "intermezzo",
        "caprice",
        "cantata",
        "oratorio",
        "partita",
        "passacaglia",
        "chaconne",
        "divertimento",
        "sinfonia",
        "poem",
        "romances",
        "romance",
    }
)

# Canonicalize spelling variants across languages (e.g., German Ouvertüre -> overture)
_FORM_CANON: dict[str, str] = {
    "ouverture": "overture",
    "ouvertuere": "overture",
    "streichquartett": "quartet",
    "klavierkonzert": "concerto",
    "sinfonie": "symphony",
    "symphonie": "symphony",
    "preludes": "prelude",
    "etudes": "etude",
    "sonatas": "sonata",
    "romances": "romance",
    "fantasy": "fantasia",
}

GENERIC_MUSIC_WORDS = frozenset(
    {
        "piano",
        "violin",
        "cello",
        "viola",
        "flute",
        "oboe",
        "clarinet",
        "horn",
        "trumpet",
        "harp",
        "organ",
        "guitar",
        "string",
        "strings",
        "wind",
        "winds",
        "brass",
        "orchestra",
        "orchestral",
        "philharmonic",
        "chamber",
        "solo",
        "no",
        "nr",
        "op",
        "opus",
        "mvt",
        "mvmt",
        "mov",
        "movement",
        "part",
        "pt",
        "full",
        "complete",
        "version",
        "ver",
        "ost",
        "theme",
        "opening",
        "ending",
        "live",
        "cover",
        "remix",
        "score",
        "recording",
    }
)

ORCHESTRAL_FORMS = frozenset(
    {
        "concerto",
        "symphony",
        "overture",
        "ballet",
        "opera",
        "sinfonia",
        "requiem",
        "oratorio",
        "cantata",
    }
)

MULTI_MOVEMENT_FORMS = frozenset(
    {
        "concerto",
        "symphony",
        "sonata",
        "sonatina",
        "quartet",
        "quintet",
        "sextet",
        "octet",
        "trio",
        "suite",
        "variations",
        "ballet",
        "partita",
        "mass",
        "requiem",
        "opera",
        "oratorio",
    }
)

FAMOUS_COMPOSERS = frozenset(
    {
        "bach",
        "beethoven",
        "mozart",
        "chopin",
        "liszt",
        "brahms",
        "schumann",
        "schubert",
        "tchaikovsky",
        "rachmaninoff",
        "rachmaninov",
        "prokofiev",
        "shostakovich",
        "stravinsky",
        "debussy",
        "ravel",
        "poulenc",
        "saint",
        "saens",
        "faure",
        "mahler",
        "bruckner",
        "wagner",
        "verdi",
        "puccini",
        "vivaldi",
        "handel",
        "haydn",
        "mendelssohn",
        "dvorak",
        "smetana",
        "grieg",
        "sibelius",
        "bartok",
        "kodaly",
        "scriabin",
        "medtner",
        "glinka",
        "mussorgsky",
        "rimsky",
        "korsakov",
        "borodin",
        "glazunov",
        "lyapunov",
        "bortkiewicz",
        "svetlanov",
        "garuta",
        "atterberg",
        "pejacevic",
        "gershwin",
        "elgar",
        "holst",
        "vaughan",
        "britten",
        "messiaen",
        "strauss",
        "paganini",
        "albeniz",
        "granados",
        "satie",
        "alkan",
        "kapustin",
        "sorabji",
        "tellefsen",
        "greef",
    }
)

_ROMAN_TO_INT: dict[str, int] = {
    "i": 1,
    "ii": 2,
    "iii": 3,
    "iv": 4,
    "v": 5,
    "vi": 6,
    "vii": 7,
    "viii": 8,
}

_ORDINAL_TO_INT: dict[str, int] = {
    "1st": 1,
    "first": 1,
    "2nd": 2,
    "second": 2,
    "3rd": 3,
    "third": 3,
    "4th": 4,
    "fourth": 4,
    "5th": 5,
    "fifth": 5,
    "6th": 6,
    "sixth": 6,
}

_QUERY_MVT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:mvt|mvmt|mov|movement|mv)\.?\s*(?:#\s*)?(\d+|viii|vii|vi|iv|iii|ii|i)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(1st|2nd|3rd|4th|5th|6th|first|second|third|fourth|fifth|sixth)\s+"
        r"(?:mvt|mvmt|mov|movement|mv)\.?\b",
        re.IGNORECASE,
    ),
)

_CATALOG_PATTERN = re.compile(
    r"\b(op|opus|bwv|fp|kv|k|rv|hwv|hob|woo|mwv|wwv|d|s|sz|jb|l|b)\.?\s*(\d+[a-z]?)\b",
    re.IGNORECASE,
)

_WORK_NUM_EXPLICIT = re.compile(
    r"\b(?:no|nr)\.?\s*(\d+)\b|#(\d+)\b",
    re.IGNORECASE,
)

_WORK_NUM_AFTER_FORM = re.compile(
    r"\b(?:concerto|symphony|sonata|quartet|quintet|trio|ballade|nocturne|"
    r"prelude|etude|rhapsody|suite|scherzo|impromptu|polonaise|waltz)\s+(\d+)\b",
    re.IGNORECASE,
)

# Single-movement markers in titles (true movement markers, not 78rpm Part 1/4 splits)
_TITLE_MVT_EXPLICIT = re.compile(
    r"(?:"
    r"\b(?:mvt|mvmt|mov|movement)\.?\s*(\d+|viii|vii|vi|iv|iii|ii|i)\b"
    r"|\b(1st|2nd|3rd|4th|5th|6th)\s+(?:mvt|mvmt|mov|movement)\b"
    r"|\(\s*(viii|vii|vi|iv|iii|ii|i)\s*\)"
    r"|[:\-,|]\s*(viii|vii|vi|iv|iii|ii|i)\.\s*[a-z]"
    r"|[:\-,|]\s*(viii|vii|vi|iv|iii|ii|i)\s+(?:allegro|andante|adagio|largo|lento|"
    r"presto|moderato|vivace|scherzo|finale|rondo|menuetto|minuet|grave|maestoso|"
    r"toccata|introduzione|pesante|romanza|intermezzo|aria)\b"
    r")",
    re.IGNORECASE,
)

# Multi-part upload splits (e.g. legacy 78rpm or 10-min splits: "Pt. 1/4", "(1 of 2)")
_TITLE_SPLIT_PART_RE = re.compile(
    r"(?:\b(?:pt|part)\.?\s*\d+\s*/\s*\d+\b|\(\s*\d+\s+of\s+\d+\s*\))",
    re.IGNORECASE,
)

# Multi-performer comparison videos like "(Tipo, Sultanov, Anderszewski, Hough)"
_MULTI_PERFORMER_PAREN_RE = re.compile(
    r"\(\s*[A-Z][a-zA-Z'\-]{2,}(?:\s*,\s*[A-Z][a-zA-Z'\-]{2,}){1,8}\s*\)"
)

_COMPOSER_FIRST_NAMES = frozenset(
    {
        "johann",
        "sebastian",
        "ludwig",
        "van",
        "wolfgang",
        "amadeus",
        "frederic",
        "franz",
        "johannes",
        "robert",
        "clara",
        "pyotr",
        "peter",
        "ilyich",
        "sergei",
        "sergey",
        "dmitri",
        "dmitry",
        "igor",
        "claude",
        "maurice",
        "francis",
        "camille",
        "gabriel",
        "gustav",
        "anton",
        "richard",
        "giuseppe",
        "giacomo",
        "antonio",
        "george",
        "frideric",
        "joseph",
        "felix",
        "antonin",
        "bedrich",
        "edvard",
        "jean",
        "bela",
        "zoltan",
        "alexander",
        "nikolai",
        "mikhail",
        "modest",
        "edward",
        "olivier",
        "lucija",
        "yevgeny",
        "evgeny",
        "kurt",
        "dora",
        "niccolo",
        "isaac",
        "enrique",
        "erik",
        "charles",
        "valentin",
    }
)

_TITLE_NAMED_EXCERPT_RE = re.compile(
    r"[:\-\u2013|]\s*(?:aria(?:\s+da\s+capo)?|andante|adagio|allegro|largo|lento|presto|"
    r"scherzo|finale|opening|extract|excerpt)\b",
    re.IGNORECASE,
)

_CONDUCTOR_CONTEXT_RE = re.compile(
    r"\b(?:symphony\s+orchestra|philharmonic|orchestra|ensemble|conducted\s+by|"
    r"cond\.?|conductor|dir\.?)\b",
    re.IGNORECASE,
)

_NON_MOVEMENT_CHAPTER_RE = re.compile(
    r"\b(?:intro|introduction|applause|tuning|credits|outro|sponsor|commentary|"
    r"interview|encore|title|start)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class Chapter:
    title: str
    start_time: float
    end_time: float = 0.0


@dataclass(frozen=True, slots=True)
class SearchCandidate:
    title: str
    url: str
    duration: int
    channel: str = ""


@dataclass(frozen=True, slots=True)
class ParsedQuery:
    raw: str
    folded: str
    base_query: str
    tokens: tuple[str, ...]
    anchors: frozenset[str]
    forms: frozenset[str]
    movement: int | None
    work_number: int | None
    catalog_codes: tuple[str, ...]
    is_classical: bool
    wants_full: bool


@dataclass(frozen=True, slots=True)
class ScoredCandidate:
    candidate: SearchCandidate
    score: float
    confidence: float
    anchor_coverage: float
    matched_movement: int | None = None
    is_single_movement: bool = False
    is_full_work: bool = False
    badges: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DisambiguationResult:
    query: str
    parsed: ParsedQuery
    scored: tuple[ScoredCandidate, ...]
    needs_picker: bool
    reason: str = ""
    used_recovery: bool = False
    pass_count: int = 1

    @property
    def top(self) -> ScoredCandidate | None:
        return self.scored[0] if self.scored else None

    @property
    def candidates(self) -> list[SearchCandidate]:
        return [s.candidate for s in self.scored]


def fold_text(text: str) -> str:
    """Fold Unicode diacritics and typographic punctuation for ASCII-safe matching."""
    norm = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in norm if not unicodedata.combining(ch))
    stripped = (
        stripped.replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )
    return stripped.casefold()


def _parse_num_token(raw: str) -> int | None:
    low = raw.strip().casefold()
    if low.isdigit():
        val = int(low)
        return val if 1 <= val <= 30 else None
    if low in _ROMAN_TO_INT:
        return _ROMAN_TO_INT[low]
    if low in _ORDINAL_TO_INT:
        return _ORDINAL_TO_INT[low]
    return None


def _search_tokens(text: str) -> set[str]:
    folded = fold_text(text)
    raw = SEARCH_TOKEN_PATTERN.findall(folded)
    filtered = {
        tok for tok in raw if (len(tok) >= 2 or tok.isdigit()) and tok not in STOPWORDS
    }
    return filtered or {tok for tok in raw if tok}


def _ordered_tokens(text: str) -> list[str]:
    folded = fold_text(text)
    raw = SEARCH_TOKEN_PATTERN.findall(folded)
    out = [
        tok for tok in raw if (len(tok) >= 2 or tok.isdigit()) and tok not in STOPWORDS
    ]
    return out or [tok for tok in raw if tok]


def _edit_distance_le1(a: str, b: str) -> bool:
    """True when ASCII strings a and b have Damerau-Levenshtein distance <= 1."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diffs = [i for i in range(la) if a[i] != b[i]]
        if len(diffs) == 1:
            return True
        if len(diffs) == 2:
            i, j = diffs
            return j == i + 1 and a[i] == b[j] and a[j] == b[i]
        return False
    short, long_ = (a, b) if la < lb else (b, a)
    i = j = 0
    skipped = False
    while i < len(short) and j < len(long_):
        if short[i] == long_[j]:
            i += 1
            j += 1
        elif not skipped:
            skipped = True
            j += 1
        else:
            return False
    return True


def _token_matches_set(tok: str, hay_tokens: set[str]) -> float:
    """Return 1.0 for exact/canonical match, 0.85 for 1-edit typo/transliteration."""
    if tok in hay_tokens:
        return 1.0
    canon = _FORM_CANON.get(tok)
    if canon and canon in hay_tokens:
        return 1.0
    for other in hay_tokens:
        if _FORM_CANON.get(other) == (canon or tok):
            return 1.0
    # Common Cyrillic transliteration endings (Rachmaninoff/Rachmaninov, Prokofiev/ff)
    if tok.endswith("ff") and f"{tok[:-2]}v" in hay_tokens:
        return 0.95
    if tok.endswith("v") and f"{tok[:-1]}ff" in hay_tokens:
        return 0.95
    if len(tok) >= 5 and tok.isascii() and tok.isalpha():
        for other in hay_tokens:
            if (
                len(other) >= 5
                and other.isascii()
                and other.isalpha()
                and other[0] == tok[0]
                and _edit_distance_le1(tok, other)
            ):
                return 0.85
    return 0.0


def parse_music_query(query: str) -> ParsedQuery:
    cleaned = " ".join(query.split()).strip()
    folded = fold_text(cleaned)

    movement: int | None = None
    base = cleaned
    for pat in _QUERY_MVT_PATTERNS:
        m = pat.search(base)
        if m:
            movement = _parse_num_token(m.group(1))
            base = " ".join((base[: m.start()] + " " + base[m.end() :]).split()).strip()
            break

    catalog_codes: list[str] = []
    for m in _CATALOG_PATTERN.finditer(folded):
        prefix = m.group(1).casefold()
        if prefix == "opus":
            prefix = "op"
        elif prefix == "kv":
            prefix = "k"
        catalog_codes.append(f"{prefix}{m.group(2).casefold()}")

    work_number: int | None = None
    base_folded = fold_text(base)
    m_wn = _WORK_NUM_EXPLICIT.search(base_folded)
    if m_wn:
        work_number = _parse_num_token(m_wn.group(1) or m_wn.group(2))
    else:
        m_wf = _WORK_NUM_AFTER_FORM.search(base_folded)
        if m_wf:
            work_number = _parse_num_token(m_wf.group(1))

    tokens = tuple(_ordered_tokens(base))
    forms_found: set[str] = set()
    for tok in tokens:
        if tok in CLASSICAL_FORMS:
            forms_found.add(_FORM_CANON.get(tok, tok))
        elif tok in _FORM_CANON:
            forms_found.add(_FORM_CANON[tok])

    has_composer = any(tok in FAMOUS_COMPOSERS for tok in tokens)
    is_classical = bool(
        forms_found or catalog_codes or movement is not None or has_composer
    )

    # Anchor tokens = distinguishing tokens (composer surname, title words, catalog IDs)
    anchors_set: set[str] = set()
    for tok in tokens:
        if tok.isdigit():
            continue
        if tok in GENERIC_MUSIC_WORDS or tok in CLASSICAL_FORMS or tok in _FORM_CANON:
            continue
        if (
            has_composer
            and tok in _COMPOSER_FIRST_NAMES
            and tok not in FAMOUS_COMPOSERS
        ):
            continue
        anchors_set.add(tok)
    for code in catalog_codes:
        # Add the numeric catalog identifier as an anchor (e.g. "988" for "bwv 988")
        digits = re.sub(r"[^0-9]", "", code)
        if digits and len(digits) >= 2:
            anchors_set.add(digits)
    if not anchors_set:
        anchors_set = {t for t in tokens if not t.isdigit()} or set(tokens)

    wants_full = bool(
        re.search(
            r"\b(full|complete|entire|whole|album|hours?|mix|compilation)\b", folded
        )
    )

    return ParsedQuery(
        raw=cleaned,
        folded=folded,
        base_query=base or cleaned,
        tokens=tokens,
        anchors=frozenset(anchors_set),
        forms=frozenset(forms_found),
        movement=movement,
        work_number=work_number,
        catalog_codes=tuple(catalog_codes),
        is_classical=is_classical,
        wants_full=wants_full,
    )


def _extract_title_movement(folded_title: str) -> tuple[int | None, bool]:
    """Return (movement_number, is_single_movement_excerpt) for a candidate title."""
    m = _TITLE_MVT_EXPLICIT.search(folded_title)
    if m:
        for grp in m.groups():
            if grp:
                num = _parse_num_token(grp)
                if num is not None:
                    return num, True
    if _TITLE_NAMED_EXCERPT_RE.search(folded_title):
        return None, True
    return None, False


def _extract_title_work_numbers(folded_title: str) -> set[int]:
    nums: set[int] = set()
    for m in _WORK_NUM_EXPLICIT.finditer(folded_title):
        val = _parse_num_token(m.group(1) or m.group(2))
        if val is not None:
            nums.add(val)
    for m in _WORK_NUM_AFTER_FORM.finditer(folded_title):
        val = _parse_num_token(m.group(1))
        if val is not None:
            nums.add(val)
    return nums


def _extract_title_forms(tokens: set[str]) -> set[str]:
    found: set[str] = set()
    for tok in tokens:
        if tok in CLASSICAL_FORMS:
            found.add(_FORM_CANON.get(tok, tok))
        elif tok in _FORM_CANON:
            found.add(_FORM_CANON[tok])
    return found


def _looks_like_conductor_trap(
    folded_title: str,
    title_tokens: set[str],
    parsed: ParsedQuery,
) -> bool:
    """Detect e.g. 'Rachmaninoff Concerto No. 2 | Svetlanov Symphony Orchestra'."""
    if not parsed.is_classical:
        return False
    query_composers = {t for t in parsed.anchors if t in FAMOUS_COMPOSERS}
    if not query_composers:
        return False
    # Check if a DIFFERENT famous composer appears near the start of the title
    other_composers = (title_tokens & FAMOUS_COMPOSERS) - query_composers
    if not other_composers:
        return False
    # If the other composer precedes ours and ours is in conductor/orchestra context
    for q_comp in query_composers:
        q_pos = folded_title.find(q_comp)
        if q_pos < 0:
            continue
        for o_comp in other_composers:
            o_pos = folded_title.find(o_comp)
            if 0 <= o_pos < q_pos:
                tail = folded_title[max(0, q_pos - 25) : q_pos + 45]
                if (
                    _CONDUCTOR_CONTEXT_RE.search(tail)
                    or "|" in folded_title[o_pos:q_pos]
                    or " and " in folded_title[max(0, q_pos - 10) : q_pos + 2]
                ):
                    return True
    return False


def _canonical_title_key(title: str) -> set[str]:
    """Tokens for comparing whether two candidates are essentially the same piece."""
    toks = _search_tokens(title)
    return {
        t
        for t in toks
        if t
        not in {
            "official",
            "video",
            "audio",
            "remaster",
            "remastered",
            "4k",
            "hd",
            "hq",
            "lyrics",
            "lyric",
            "live",
            "full",
            "score",
            "new",
            "recording",
            "with",
        }
    }


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def score_candidate_deep(
    query: str,
    candidate: SearchCandidate,
    *,
    parsed: ParsedQuery | None = None,
) -> ScoredCandidate:
    """Score a YouTube candidate with musical/entity awareness and confidence."""
    pq = parsed or parse_music_query(query)
    q_tokens = _search_tokens(pq.base_query)
    if not q_tokens:
        return ScoredCandidate(
            candidate=candidate, score=1.0, confidence=0.8, anchor_coverage=1.0
        )

    folded_title = fold_text(candidate.title)
    folded_ch = fold_text(candidate.channel)
    is_topic = folded_ch.endswith(" - topic")
    title_text = (
        f"{candidate.channel[:-8]} {candidate.title}" if is_topic else candidate.title
    )
    haystack = f"{candidate.title} {candidate.channel}"
    c_tokens = _search_tokens(haystack)
    title_tokens = _search_tokens(title_text)

    # 1. Token & anchor overlap (with fuzzy 1-edit tolerance for len >= 5 typos)
    token_hits = sum(_token_matches_set(tok, c_tokens) for tok in q_tokens)
    if token_hits <= 0.0:
        return ScoredCandidate(
            candidate=candidate,
            score=0.0,
            confidence=0.0,
            anchor_coverage=0.0,
            warnings=("no keyword overlap",),
        )

    title_hits = sum(_token_matches_set(tok, title_tokens) for tok in q_tokens)
    base_cov = token_hits / len(q_tokens)
    title_cov = title_hits / len(q_tokens)

    anchor_hits = (
        sum(_token_matches_set(a, c_tokens) for a in pq.anchors)
        if pq.anchors
        else token_hits
    )
    anchor_cov = (anchor_hits / len(pq.anchors)) if pq.anchors else base_cov

    # If no distinguishing anchor tokens matched (e.g. only generic words like
    # "piano concerto" matched while composer "svetlanov" is absent), return 0.
    missing_anchors = [
        a for a in sorted(pq.anchors) if _token_matches_set(a, c_tokens) <= 0.0
    ]

    if anchor_cov <= 0.0:
        return ScoredCandidate(
            candidate=candidate,
            score=0.0,
            confidence=0.0,
            anchor_coverage=0.0,
            warnings=(f"missing {', '.join(missing_anchors[:2])}",),
        )

    score = 0.65 * base_cov + 0.35 * title_cov + 0.45 * anchor_cov
    badges: list[str] = []
    warnings: list[str] = []

    if missing_anchors:
        # Penalize missing anchor tokens heavily, especially composer / primary entity
        miss_ratio = len(missing_anchors) / max(1, len(pq.anchors))
        has_missing_composer = any(a in FAMOUS_COMPOSERS for a in missing_anchors)
        penalty = 0.55 * miss_ratio + (0.35 if has_missing_composer else 0.0)
        score -= penalty
        warnings.append(f"missing {', '.join(missing_anchors[:2])}")

    # Conductor-not-composer trap (e.g. Rachmaninoff conducted by Svetlanov)
    conductor_trap = _looks_like_conductor_trap(folded_title, title_tokens, pq)
    if conductor_trap:
        score -= 0.65
        warnings.append("different composer (conductor match only)")

    # 2. Classical form alignment (e.g. asked for Concerto, got Prelude / Variations)
    cand_forms = _extract_title_forms(title_tokens)
    form_mismatch = False
    if pq.forms:
        matched_forms = pq.forms & cand_forms
        if matched_forms:
            score += 0.16
        else:
            form_mismatch = True
            if cand_forms:
                score -= 0.65
                wrong = sorted(cand_forms)[0]
                want = sorted(pq.forms)[0]
                warnings.append(f"wrong form ({wrong} != {want})")
            else:
                score -= 0.35
                warnings.append(f"missing form ({sorted(pq.forms)[0]})")

    # 3. Work number alignment (e.g. Concerto No. 1 vs No. 2)
    work_num_mismatch = False
    if pq.work_number is not None:
        cand_nums = _extract_title_work_numbers(folded_title)
        if pq.work_number in cand_nums:
            score += 0.16
        elif cand_nums:
            work_num_mismatch = True
            score -= 0.48
            warnings.append(f"No. {sorted(cand_nums)[0]} != No. {pq.work_number}")

    # 4. Catalog number alignment (Op. 80, BWV 988, FP 111)
    if pq.catalog_codes:
        compact_title = re.sub(r"[^a-z0-9]", "", folded_title)
        matched_cat = sum(1 for code in pq.catalog_codes if code in compact_title)
        if matched_cat:
            score += 0.18 * (matched_cat / len(pq.catalog_codes))

    # 5. Movement vs Full Work handling
    cand_mvt, is_single_mvt = _extract_title_movement(folded_title)
    is_split_part = bool(_TITLE_SPLIT_PART_RE.search(folded_title))
    is_comparison = bool(
        _MULTI_PERFORMER_PAREN_RE.search(candidate.title)
        and candidate.duration >= 1000
        and "comparison" not in pq.folded
    )
    is_full_work = False
    if pq.is_classical and not is_comparison and not is_split_part:
        explicit_complete = bool(
            re.search(r"\b(complete|full\s+score|full)\b", folded_title)
        )
        is_multi_form = bool(pq.forms & MULTI_MOVEMENT_FORMS) or any(
            c.startswith("bwv988") or c.startswith("fp111") for c in pq.catalog_codes
        )
        # Only award "full work" status to multi-movement works or complete recordings
        if not is_single_mvt and (
            explicit_complete
            or (is_multi_form and candidate.duration >= 900)
            or (not pq.forms and candidate.duration >= 1100)
        ):
            is_full_work = True

    if is_comparison:
        score -= 0.42
        badges.append("Comparison")
        warnings.append("multi-performer comparison")
    if is_split_part:
        score -= 0.14
        badges.append("Split part")

    mvt_mismatch = False
    if pq.movement is not None:
        if cand_mvt == pq.movement:
            score += 0.42
            badges.append(f"Mvt {cand_mvt}")
        elif cand_mvt is not None and cand_mvt != pq.movement:
            mvt_mismatch = True
            score -= 0.60
            badges.append(f"Mvt {cand_mvt}")
            warnings.append(f"Mvt {cand_mvt} != Mvt {pq.movement}")
        elif is_full_work:
            # Full work can auto-jump to the movement via YouTube chapters!
            score += 0.22
            badges.append("Full work")
        elif is_single_mvt:
            score -= 0.15
            badges.append("Excerpt")
    elif pq.is_classical:
        if is_full_work:
            score += 0.38
            badges.append("Full work")
        elif is_single_mvt:
            if cand_mvt == 1:
                score -= 0.12
                badges.append("Mvt 1")
            elif cand_mvt is not None:
                score -= 0.35
                badges.append(f"Mvt {cand_mvt}")
                warnings.append(f"single movement (Mvt {cand_mvt})")
            else:
                score -= 0.30
                badges.append("Excerpt")
                warnings.append("single movement/excerpt")

    # 6. Shorts / studio master / derivative penalties
    if "#shorts" in folded_title or "/shorts/" in candidate.url.casefold():
        score -= 0.50
        warnings.append("YouTube Short")

    if is_topic or "official audio" in folded_title:
        # Don't let a "- Topic" single movement beat a full recording
        topic_bonus = (
            0.06
            if (pq.is_classical and is_single_mvt and pq.movement is None)
            else 0.18
        )
        score += topic_bonus
        if is_topic:
            badges.append("Topic")
    elif "official video" in folded_title or "official music video" in folded_title:
        score += 0.04

    derivative_hit = False
    penalties: list[tuple[str, float, str]] = [
        ("karaoke", 0.35, "karaoke"),
        ("instrumental", 0.25, "instrumental"),
        ("nightcore", 0.32, "nightcore"),
        ("slowed", 0.28, "slowed"),
        ("sped up", 0.28, "sped up"),
        ("8d audio", 0.32, "8D audio"),
        ("remix", 0.22, "remix"),
        ("lyrics", 0.08, ""),
        ("lyric video", 0.06, ""),
        ("cover", 0.18, "cover"),
        ("extract", 0.52, "extract"),
        ("excerpt", 0.50, "excerpt"),
        ("snippet", 0.45, "snippet"),
        ("preview", 0.45, "preview"),
        ("review:", 0.60, "review"),
        ("review ", 0.40, "review"),
        ("reaction", 0.50, "reaction"),
        ("analysis", 0.42, "analysis"),
        ("tutorial", 0.45, "tutorial"),
        ("synthesia", 0.45, "synthesia"),
        ("midi", 0.35, "MIDI"),
        ("transcription", 0.48, "transcription"),
        ("arrangement", 0.35, "arrangement"),
    ]
    # Live concert recordings are standard in classical; keep pop live penalty stronger
    penalties.append(
        ("live", 0.04 if pq.is_classical else 0.14, "" if pq.is_classical else "live")
    )

    for kind, pen, badge_label in penalties:
        needle = kind.strip()
        if kind in folded_title and needle not in pq.folded:
            score -= pen
            if pen >= 0.30:
                derivative_hit = True
            if badge_label:
                badges.append(badge_label)
                if pen >= 0.35:
                    warnings.append(badge_label)

    # Penalize "solo piano" / "piano version" for orchestral works
    if (
        (pq.forms & ORCHESTRAL_FORMS)
        and not any(
            w in pq.folded
            for w in ("solo", "transcription", "piano version", "reduction")
        )
        and ("solo piano" in folded_title or "piano version" in folded_title)
    ):
        score -= 0.45
        derivative_hit = True
        badges.append("Solo piano")
        warnings.append("solo piano reduction")

    # Penalize unrelated non-ASCII titles when user typed an ASCII query
    if query.isascii():
        non_ascii = sum(1 for ch in candidate.title if ord(ch) > 127)
        if non_ascii >= max(6, len(candidate.title) // 3):
            score -= 0.35
            warnings.append("non-ASCII title")

    # Duration sanity: penalize tiny clips (<75s) and >2.5h compilations unless asked
    if 0 < candidate.duration < 75 and not any(
        w in pq.folded for w in ("short", "clip", "intro", "jingle", "meme", "sfx")
    ):
        score -= 0.28
        warnings.append(f"very short ({candidate.duration}s)")
    elif candidate.duration > 9000 and not pq.wants_full:
        score -= 0.38
        warnings.append("very long compilation")
    elif not pq.is_classical and 60 <= candidate.duration <= 600:
        score += 0.05

    final_score = max(0.01, score)

    # 7. Calibrated confidence in [0.0, 1.0]
    conf = 0.45 * anchor_cov + 0.35 * base_cov + 0.20 * title_cov
    if is_full_work and pq.is_classical:
        conf += 0.12
    if pq.movement is not None and cand_mvt == pq.movement:
        conf += 0.15
    if is_topic and not (pq.is_classical and is_single_mvt and pq.movement is None):
        conf += 0.08
    if missing_anchors:
        conf -= 0.30 * (len(missing_anchors) / max(1, len(pq.anchors)))
        if any(a in FAMOUS_COMPOSERS for a in missing_anchors):
            conf = min(conf, 0.35)
    if conductor_trap:
        conf = min(conf, 0.25)
    if form_mismatch:
        conf = min(conf, 0.38)
    if work_num_mismatch:
        conf = min(conf, 0.40)
    if mvt_mismatch:
        conf = min(conf, 0.35)
    if derivative_hit:
        conf -= 0.30
    if 0 < candidate.duration < 75:
        conf -= 0.20
    if pq.is_classical and pq.movement is None and is_single_mvt and cand_mvt != 1:
        conf -= 0.22
    conf = max(0.0, min(1.0, conf))

    # Deduplicate badges/warnings preserving order
    uniq_badges = tuple(dict.fromkeys(badges))
    uniq_warnings = tuple(dict.fromkeys(warnings))

    return ScoredCandidate(
        candidate=candidate,
        score=round(final_score, 4),
        confidence=round(conf, 3),
        anchor_coverage=round(anchor_cov, 3),
        matched_movement=cand_mvt,
        is_single_movement=is_single_mvt,
        is_full_work=is_full_work,
        badges=uniq_badges,
        warnings=uniq_warnings,
    )


def score_search_candidate(query: str, candidate: SearchCandidate) -> float:
    """Backward-compatible float relevance score for a YouTube search candidate."""
    return score_candidate_deep(query, candidate).score


def rank_scored_candidates(
    query: str,
    candidates: Sequence[SearchCandidate],
    *,
    parsed: ParsedQuery | None = None,
) -> list[ScoredCandidate]:
    """Deduplicate by URL, score deeply, filter zero-overlap hits, and sort."""
    if not candidates:
        return []
    pq = parsed or parse_music_query(query)
    seen_urls: set[str] = set()
    unique: list[SearchCandidate] = []
    for cand in candidates:
        if cand.url and cand.url not in seen_urls:
            seen_urls.add(cand.url)
            unique.append(cand)
    rows: list[tuple[float, float, int, ScoredCandidate]] = []
    for idx, cand in enumerate(unique):
        sc = score_candidate_deep(query, cand, parsed=pq)
        if sc.score > 0.0:
            rows.append((sc.score, sc.confidence, -idx, sc))
    if not rows:
        return []
    rows.sort(key=lambda r: (r[0], r[1], r[2]), reverse=True)
    return [r[3] for r in rows]


def rank_search_candidates(
    query: str, candidates: list[SearchCandidate]
) -> list[SearchCandidate]:
    """Rank search candidates by relevance and filter zero-overlap random hits."""
    return [sc.candidate for sc in rank_scored_candidates(query, candidates)]


def build_fallback_queries(
    query: str,
    first_pass: Sequence[SearchCandidate],
    *,
    parsed: ParsedQuery | None = None,
) -> list[str]:
    """Decide targeted secondary queries when Pass 1 looks incomplete or off-topic."""
    pq = parsed or parse_music_query(query)
    ranked = rank_scored_candidates(query, first_pass, parsed=pq)
    top = ranked[0] if ranked else None
    fallbacks: list[str] = []

    # Case 1: User specified a movement (e.g. "garuta piano concerto mvt 1"), and Pass 1
    # didn't find an explicit high-confidence match for that exact movement.
    if (
        pq.movement is not None
        and pq.base_query.casefold() != pq.raw.casefold()
        and (
            top is None
            or top.matched_movement != pq.movement
            or top.confidence < 0.72
            or len(ranked) < 3
        )
    ):
        fallbacks.append(pq.base_query)

    # Case 2: Zero hits or poor anchor match (e.g. YouTube autocorrected a typo like
    # "oligolio brain power" -> economics lectures on "oligopoly").
    if top is None or top.anchor_coverage < 0.5 or top.confidence < 0.45:
        toks = [t for t in pq.tokens if not t.isdigit()]
        # Try dropping the outlier token + "song" (e.g. -> "brain power song")
        if len(toks) >= 2:
            # Find tokens with zero hits in raw Pass 1 titles vs what caused drift
            raw_hay = " ".join(f"{c.title} {c.channel}" for c in first_pass)
            raw_toks = _search_tokens(raw_hay)
            missing_in_raw = [t for t in toks if _token_matches_set(t, raw_toks) <= 0.0]
            if 1 <= len(missing_in_raw) < len(toks):
                # Keep the tokens YouTube ignored (often the real song title
                # when a typo token hijacked YouTube's query!).
                cand_q = " ".join(missing_in_raw) + " song"
                if cand_q.casefold() != pq.raw.casefold():
                    fallbacks.append(cand_q)
            drop_first = " ".join(toks[1:]) + " song"
            if (
                len(toks) >= 3
                and drop_first.casefold() not in {f.casefold() for f in fallbacks}
                and drop_first.casefold() != pq.raw.casefold()
            ):
                fallbacks.append(drop_first)
        if not pq.is_classical and "song" not in pq.folded and "music" not in pq.folded:
            with_song = f"{pq.raw} song"
            if with_song.casefold() not in {f.casefold() for f in fallbacks}:
                fallbacks.append(with_song)

    # Deduplicate and cap at 2 extra searches to stay snappy
    uniq: list[str] = []
    seen = {pq.raw.casefold()}
    for fb in fallbacks:
        key = fb.strip().casefold()
        if key and key not in seen:
            seen.add(key)
            uniq.append(fb.strip())
    return uniq[:2]


def assess_disambiguation(
    query: str,
    candidates: Sequence[SearchCandidate],
    *,
    parsed: ParsedQuery | None = None,
    used_recovery: bool = False,
    pass_count: int = 1,
    force_picker: bool = False,
) -> DisambiguationResult:
    """Rank candidates and decide whether to auto-play or show an interactive picker."""
    pq = parsed or parse_music_query(query)
    scored = rank_scored_candidates(query, candidates, parsed=pq)
    if not scored:
        return DisambiguationResult(
            query=pq.raw,
            parsed=pq,
            scored=(),
            needs_picker=False,
            reason="no relevant matches",
            used_recovery=used_recovery,
            pass_count=pass_count,
        )

    top = scored[0]
    if force_picker:
        return DisambiguationResult(
            query=pq.raw,
            parsed=pq,
            scored=tuple(scored[:8]),
            needs_picker=True,
            reason="manual pick requested",
            used_recovery=used_recovery,
            pass_count=pass_count,
        )

    # Recovery search dropped/modified a user token -> always confirm with the user
    if used_recovery and top.anchor_coverage < 0.85:
        return DisambiguationResult(
            query=pq.raw,
            parsed=pq,
            scored=tuple(scored[:8]),
            needs_picker=True,
            reason="partial match after query recovery",
            used_recovery=True,
            pass_count=pass_count,
        )

    # Low confidence -> never blindly play the wrong piece!
    if top.confidence < 0.58:
        why = "; ".join(top.warnings[:2]) if top.warnings else "low match confidence"
        return DisambiguationResult(
            query=pq.raw,
            parsed=pq,
            scored=tuple(scored[:8]),
            needs_picker=True,
            reason=why,
            used_recovery=used_recovery,
            pass_count=pass_count,
        )

    # Close tie between genuinely different works/movements
    if len(scored) >= 2:
        second = scored[1]
        gap = top.score - second.score
        sim = _jaccard(
            _canonical_title_key(top.candidate.title),
            _canonical_title_key(second.candidate.title),
        )
        distinct_versions = (
            sim < 0.55
            or (top.is_full_work != second.is_full_work)
            or (
                top.matched_movement is not None
                and second.matched_movement is not None
                and top.matched_movement != second.matched_movement
            )
        )
        if gap < 0.08 and distinct_versions and top.confidence < 0.84:
            return DisambiguationResult(
                query=pq.raw,
                parsed=pq,
                scored=tuple(scored[:8]),
                needs_picker=True,
                reason="multiple close matches",
                used_recovery=used_recovery,
                pass_count=pass_count,
            )

    return DisambiguationResult(
        query=pq.raw,
        parsed=pq,
        scored=tuple(scored[:8]),
        needs_picker=False,
        reason="confident match",
        used_recovery=used_recovery,
        pass_count=pass_count,
    )


def parse_chapters_from_info(info: dict[str, object]) -> tuple[Chapter, ...]:
    """Extract clean Chapter tuples from a yt-dlp info dictionary."""
    raw = info.get("chapters")
    if not isinstance(raw, list):
        return ()
    out: list[Chapter] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        start_raw = item.get("start_time")
        if not isinstance(start_raw, (int, float)) or start_raw < 0:
            continue
        end_raw = item.get("end_time")
        end_t = (
            float(end_raw) if isinstance(end_raw, (int, float)) and end_raw > 0 else 0.0
        )
        title = str(item.get("title") or "").strip()[:100]
        if not title:
            continue
        out.append(Chapter(title=title, start_time=float(start_raw), end_time=end_t))
    return tuple(out)


def find_movement_chapter(
    chapters: Sequence[Chapter], movement_num: int | None
) -> Chapter | None:
    """Locate the chapter corresponding to ``movement_num`` (1-indexed) if present."""
    if movement_num is None or movement_num < 1 or not chapters:
        return None
    # Pass 1: Look for explicit movement numbers in chapter titles
    # e.g. "1. Andante sostenuto", "II. Adagio", "Mvt 2", "2nd movement"
    mvt_start_re = re.compile(
        r"^\s*(?:(?:mvt|mvmt|mov|movement|no|part|pt)\.?\s*)?"
        r"(\d+|viii|vii|vi|iv|iii|ii|i)\s*(?:[.)\-:\s]|$)",
        re.IGNORECASE,
    )
    for chap in chapters:
        folded = fold_text(chap.title)
        m = mvt_start_re.match(folded)
        if m and _parse_num_token(m.group(1)) == movement_num:
            return chap
        m2 = _TITLE_MVT_EXPLICIT.search(folded)
        if m2:
            for grp in m2.groups():
                if grp and _parse_num_token(grp) == movement_num:
                    return chap
    # Pass 2: Unnumbered movement chapters (e.g. ["Lento, Pesante", "Grave"])
    musical_chapters = [
        c for c in chapters if not _NON_MOVEMENT_CHAPTER_RE.search(fold_text(c.title))
    ]
    if 2 <= len(musical_chapters) <= 8 and movement_num <= len(musical_chapters):
        return musical_chapters[movement_num - 1]
    return None
