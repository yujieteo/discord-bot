"""Query-modality classifier, bang parser, and LaTeX/HTML-to-Discord normalizer."""
# ruff: noqa: RUF001

from __future__ import annotations

import html
import re
from dataclasses import dataclass

BANG_ALIASES: dict[str, str] = {
    "cas": "cas",
    "calc": "cas",
    "math": "cas",
    "sympy": "cas",
    "wa": "cas",
    "wolfram": "cas",
    "oeis": "oeis",
    "seq": "oeis",
    "lmfdb": "lmfdb",
    "pi": "pibase",
    "pibase": "pibase",
    "top": "pibase",
    "stacks": "stacks",
    "tag": "stacks",
    "adj": "adjectives",
    "adjectives": "adjectives",
    "rm": "rmzoo",
    "rmzoo": "rmzoo",
    "comp": "rmzoo",
    "computability": "rmzoo",
    "czoo": "czoo",
    "complexity": "czoo",
    "zoo": "czoo",
    "isgci": "isgci",
    "graph": "isgci",
    "graphs": "isgci",
    "nlab": "nlab",
    "loogle": "loogle",
    "lean": "loogle",
    "mathlib": "loogle",
    "arxiv": "arxiv",
    "zb": "zbmath",
    "zbmath": "zbmath",
    "dlmf": "dlmf",
    "group": "groupnames",
    "groups": "groupnames",
    "groupnames": "groupnames",
    "w": "wikipedia",
    "wiki": "wikipedia",
    "wikipedia": "wikipedia",
    "dict": "wiktionary",
    "wikt": "wiktionary",
    "wiktionary": "wiktionary",
    "def": "wiktionary",
    "define": "wiktionary",
    "oed": "wiktionary",
    "wd": "wikidata",
    "wikidata": "wikidata",
    "ud": "urbandict",
    "urban": "urbandict",
    "kerodon": "kerodon",
    "ker": "kerodon",
    "friedl": "friedl",
    "gr": "gabber_ramero",
    "gabber": "gabber_ramero",
    "ramero": "gabber_ramero",
    "kennington": "kennington",
    "ken": "kennington",
    "hatcher": "hatcher",
    "vakil": "vakil",
    "foag": "vakil",
    "riehl": "riehl",
    "leinster": "leinster",
    "milne": "milne",
    "hott": "hott",
    "napkin": "napkin",
    "olp": "openlogic",
    "openlogic": "openlogic",
    "1lab": "1lab",
    "onelab": "1lab",
    "knot": "knotinfo",
    "knots": "knotinfo",
    "knotinfo": "knotinfo",
    "etc": "etc",
    "triangle": "etc",
    "mo": "mathoverflow",
    "mathoverflow": "mathoverflow",
    "mse": "mathse",
    "mathse": "mathse",
    "ref": "refs",
    "refs": "refs",
    "book": "refs",
    "books": "refs",
}

SOURCE_LABELS: dict[str, str] = {
    "cas": "SymPy CAS",
    "oeis": "OEIS",
    "lmfdb": "LMFDB",
    "pibase": "π-Base",
    "stacks": "Stacks Project",
    "kerodon": "Kerodon (Lurie)",
    "adjectives": "Adjectives Project",
    "rmzoo": "Computability / RM Zoo",
    "czoo": "Complexity Zoo",
    "isgci": "ISGCI Graph Classes",
    "nlab": "nLab",
    "loogle": "Loogle (Lean 4)",
    "arxiv": "arXiv",
    "zbmath": "zbMATH Open",
    "dlmf": "NIST DLMF",
    "groupnames": "GroupNames",
    "knotinfo": "KnotInfo",
    "etc": "Encyclopedia of Triangle Centers",
    "mathoverflow": "MathOverflow",
    "mathse": "Math StackExchange",
    "friedl": "Friedl (Algebraic Topology)",
    "gabber_ramero": "Gabber–Ramero (Almost Ring Theory)",
    "kennington": "Kennington (Diff. Geom. Reconstructed)",
    "hatcher": "Hatcher (Algebraic Topology)",
    "vakil": "Vakil (The Rising Sea)",
    "riehl": "Riehl (Category Theory in Context)",
    "leinster": "Leinster (Basic Category Theory)",
    "milne": "J. S. Milne (Course Notes)",
    "hott": "HoTT Book",
    "napkin": "Evan Chen (Napkin)",
    "openlogic": "Open Logic Project",
    "1lab": "1Lab",
    "refs": "Math Reference Library",
    "wikipedia": "Wikipedia",
    "wiktionary": "Wiktionary",
    "wikidata": "Wikidata",
    "urbandict": "Urban Dictionary",
}

_BANG_RE = re.compile(r"^!([a-zA-Z0-9_-]+)(?:\s+(.*))?$", re.DOTALL)
_OEIS_ID_RE = re.compile(r"^[Aa](\d{6})$")
_INT_SEQ_RE = re.compile(r"^-?\d+(?:\s*,\s*-?\d+){3,}$|^-?\d+(?:\s+-?\d+){4,}$")
_STACKS_TAG_PREFIX_RE = re.compile(r"^(?:stacks\s+)?tag\s+([0-9A-Za-z]{4})$", re.I)
_KERODON_TAG_PREFIX_RE = re.compile(r"^kerodon\s+(?:tag\s+)?([0-9A-Za-z]{4})$", re.I)
_ETC_CENTER_ID_RE = re.compile(r"^[Xx]\((\d{1,5})\)$")
_KNOT_LABEL_RE = re.compile(r"^(?:knot\s+)?(\d{1,2}[an]?_\d{1,4})$", re.I)
_KNOT_NAME_RE = re.compile(r"^knot\s+(.+)$", re.I)
_STACKS_RAW_TAG_RE = re.compile(r"^(?=.*\d)[0-9A-Z]{4}$")
_LMFDB_EC_RE = re.compile(r"^\d+\.[a-z]+\d+$")
_LMFDB_NF_RE = re.compile(r"^\d+\.\d+\.\d+\.\d+$")
_LMFDB_MF_RE = re.compile(r"^\d+\.\d+\.[a-z]+\.[a-z]+$")
_ARXIV_ID_RE = re.compile(r"^(?:arxiv:)?(\d{4}\.\d{4,5}(?:v\d+)?)$", re.I)
_DLMF_SEC_RE = re.compile(r"^(?:dlmf\s+)?(\d{1,2}\.\d{1,2}(?:\.\d{1,2})?)$", re.I)
_DEFINE_RE = re.compile(r"^define\s+(.+)$", re.I)
_LEAN_HINT_RE = re.compile(
    r"(?:^|\s)(?:Nat|Int|List|Finset|Set|Ring|Group|Module|CategoryTheory|"
    r"TopologicalSpace|Filter|Measure|Polynomial|Matrix|Real|Complex)\.[A-Za-z0-9_]+"
    r"|_[ \t]*(?:→|->|⊢)|∀\s*\("
)
_PIBASE_TRAIT_RE = re.compile(
    r"(?:^|\s)(?:~|¬|not\s+)[A-Za-z0-9_ -]+|"
    r"[A-Za-z0-9_ -]+\s+(?:\+|&|and)\s+(?:~|¬|not\s+)?[A-Za-z0-9_ -]+",
    re.I,
)
_CAS_CMD_RE = re.compile(
    r"^(?:integrate|integral|int|diff|differentiate|derivative|factor|expand|"
    r"simplify|solve|limit|series|det|eigenvals|isprime|factorint|gcd|lcm|"
    r"primes?|eval|calc)\b",
    re.I,
)
_CAS_MOD_RE = re.compile(r"^\s*[\d()\s+\-*^/]+\s+mod\s+\d+\s*$", re.I)
_CAS_EXPR_RE = re.compile(r"^[0-9a-zA-Z_\s+\-*/^().,!=]+$")
_CAS_HAS_OP_RE = re.compile(r"[+\-*/^=]")
_CAS_FUNC_RE = re.compile(
    r"\b(?:sin|cos|tan|exp|log|ln|sqrt|pi|abs|binomial|factorial)\s*\(",
    re.I,
)
_GROUP_NAME_RE = re.compile(
    r"^(?:[SACDQU]\d{1,3}|GL\(\d+,\d+\)|SL\(\d+,\d+\)|PSL\(\d+,\d+\)|"
    r"C\d+xC\d+|D\d+xC\d+)$"
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"[ \t]{2,}")
_BLANK_LINES_RE = re.compile(r"\n{3,}")

_LATEX_SYMBOLS: tuple[tuple[str, str], ...] = (
    (r"\mathbb{N}", "ℕ"),
    (r"\mathbb{Z}", "ℤ"),
    (r"\mathbb{Q}", "ℚ"),
    (r"\mathbb{R}", "ℝ"),
    (r"\mathbb{C}", "ℂ"),
    (r"\mathbb{F}", "𝔽"),
    (r"\mathbb{P}", "ℙ"),
    (r"\mathbb{A}", "𝔸"),
    (r"\mathcal{O}", "𝒪"),
    (r"\mathcal{F}", "ℱ"),
    (r"\mathcal{G}", "𝒢"),
    (r"\mathcal{C}", "𝒞"),
    (r"\mathcal{D}", "𝒟"),
    (r"\mathfrak{p}", "𝔭"),
    (r"\mathfrak{q}", "𝔮"),
    (r"\mathfrak{m}", "𝔪"),
    (r"\mathfrak{g}", "𝔤"),
    (r"\infty", "∞"),
    (r"\emptyset", "∅"),
    (r"\varnothing", "∅"),
    (r"\forall", "∀"),
    (r"\exists", "∃"),
    (r"\subseteq", "⊆"),
    (r"\subset", "⊂"),
    (r"\supseteq", "⊇"),
    (r"\supset", "⊃"),
    (r"\notin", "∉"),
    (r"\in", "∈"),
    (r"\cup", "∪"),
    (r"\cap", "∩"),
    (r"\times", "×"),
    (r"\otimes", "⊗"),
    (r"\oplus", "⊕"),
    (r"\cdot", "·"),
    (r"\circ", "∘"),
    (r"\mapsto", "↦"),
    (r"\longrightarrow", "⟶"),
    (r"\Longrightarrow", "⟹"),
    (r"\Longleftrightarrow", "⟺"),
    (r"\leftrightarrow", "↔"),
    (r"\Rightarrow", "⇒"),
    (r"\Leftrightarrow", "⇔"),
    (r"\rightarrow", "→"),
    (r"\leftarrow", "←"),
    (r"\to", "→"),
    (r"\leq", "≤"),
    (r"\le", "≤"),
    (r"\geq", "≥"),
    (r"\ge", "≥"),
    (r"\neq", "≠"),
    (r"\ne", "≠"),
    (r"\approx", "≈"),
    (r"\equiv", "≡"),
    (r"\cong", "≅"),
    (r"\simeq", "≃"),
    (r"\sim", "∼"),
    (r"\pm", "±"),
    (r"\mp", "∓"),
    (r"\partial", "∂"),
    (r"\nabla", "∇"),
    (r"\sum", "∑"),
    (r"\prod", "∏"),
    (r"\int", "∫"),
    (r"\sqrt", "√"),
    (r"\alpha", "α"),
    (r"\beta", "β"),
    (r"\gamma", "γ"),
    (r"\delta", "δ"),
    (r"\epsilon", "ε"),
    (r"\varepsilon", "ε"),
    (r"\zeta", "ζ"),
    (r"\eta", "η"),
    (r"\theta", "θ"),
    (r"\iota", "ι"),
    (r"\kappa", "κ"),
    (r"\lambda", "λ"),
    (r"\mu", "μ"),
    (r"\nu", "ν"),
    (r"\xi", "ξ"),
    (r"\pi", "π"),
    (r"\rho", "ρ"),
    (r"\sigma", "σ"),
    (r"\tau", "τ"),
    (r"\phi", "φ"),
    (r"\varphi", "φ"),
    (r"\chi", "χ"),
    (r"\psi", "ψ"),
    (r"\omega", "ω"),
    (r"\Gamma", "Γ"),
    (r"\Delta", "Δ"),
    (r"\Theta", "Θ"),
    (r"\Lambda", "Λ"),
    (r"\Pi", "Π"),
    (r"\Sigma", "Σ"),
    (r"\Phi", "Φ"),
    (r"\Psi", "Ψ"),
    (r"\Omega", "Ω"),
    (r"\ldots", "…"),
    (r"\cdots", "⋯"),
    (r"\dots", "…"),
    (r"\neg", "¬"),
    (r"\land", "∧"),
    (r"\lor", "∨"),
    (r"\vdash", "⊢"),
    (r"\models", "⊨"),
    (r"\colon", ":"),
    (r"\,", " "),
    (r"\;", " "),
    (r"\!", ""),
    (r"\quad", " "),
)

_SUP_MAP = str.maketrans("0123456789+-=()n", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿ")
_SUB_MAP = str.maketrans("0123456789+-=()aeoxXijkmn", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓₓᵢⱼₖₘₙ")
_LATEX_WRAP_RE = re.compile(
    r"\\(?:text|mathrm|mathbf|mathit|operatorname|emph|textbf|textit|mathsf|tt)\{([^{}]*)\}"
)
_LATEX_FRAC_RE = re.compile(r"\\frac\{([^{}]+)\}\{([^{}]+)\}")
_LATEX_SUP_RE = re.compile(r"\^\{([0-9+\-=()n]+)\}|\^([0-9n])")
_LATEX_SUB_RE = re.compile(r"_\{([0-9+\-=()aeoxXijkmn]+)\}|_([0-9ijkmnxX])")
_LATEX_CMD_RE = re.compile(r"\\([a-zA-Z]+)")


@dataclass(frozen=True)
class ParsedQuery:
    raw: str
    query: str
    modality: str
    explicit_source: str | None = None
    normalized_id: str | None = None


def _looks_like_cas(text: str) -> bool:
    s = text.strip()
    if not s or len(s) > 256:
        return False
    if _CAS_CMD_RE.match(s) or _CAS_MOD_RE.match(s) or _CAS_FUNC_RE.search(s):
        return True
    if not _CAS_EXPR_RE.fullmatch(s) or not _CAS_HAS_OP_RE.search(s):
        return False
    # Exclude hyphenated English/math terms like "claw-free" or "pi-base"
    if re.fullmatch(r"[A-Za-z]+(?:-[A-Za-z0-9]+)+", s):
        return False
    # Exclude boolean trait queries like "compact + ~metrizable"
    if "~" in s or "¬" in s:
        return False
    # Exclude natural-language words with "+" unless digits or short vars dominate
    words = re.findall(r"[A-Za-z]+", s)
    if any(
        len(w) > 3
        and w.lower() not in {"mod", "exp", "sin", "cos", "tan", "log", "sqrt", "diff"}
        for w in words
    ):
        return False
    return bool(re.search(r"\d", s) or any(op in s for op in ("^", "*", "/", "=")))


def classify_query(raw: str) -> ParsedQuery:
    """Deterministically route a raw query to its primary modality or explicit bang."""
    cleaned = raw.strip()
    if not cleaned:
        return ParsedQuery(raw=raw, query="", modality="empty")

    # 1. Explicit !bang override
    bm = _BANG_RE.match(cleaned)
    if bm is not None:
        bang_key = bm.group(1).casefold()
        rest = (bm.group(2) or "").strip()
        target = BANG_ALIASES.get(bang_key)
        if target is not None:
            return ParsedQuery(
                raw=raw,
                query=rest,
                modality=target,
                explicit_source=target,
            )

    # 2. OEIS A-number or integer sequence (4+ comma-separated or 5+ space-separated)
    m_oeis = _OEIS_ID_RE.fullmatch(cleaned)
    if m_oeis is not None:
        aid = f"A{m_oeis.group(1)}"
        return ParsedQuery(raw=raw, query=aid, modality="oeis", normalized_id=aid)
    if _INT_SEQ_RE.fullmatch(cleaned):
        nums = re.findall(r"-?\d+", cleaned)
        seq = ",".join(nums)
        return ParsedQuery(raw=raw, query=seq, modality="oeis", normalized_id=seq)

    # 3. Kerodon & Stacks Project tags
    m_ker = _KERODON_TAG_PREFIX_RE.fullmatch(cleaned)
    if m_ker is not None:
        tag = m_ker.group(1).upper()
        return ParsedQuery(raw=raw, query=tag, modality="kerodon", normalized_id=tag)
    m_stacks = _STACKS_TAG_PREFIX_RE.fullmatch(cleaned)
    if m_stacks is not None:
        tag = m_stacks.group(1).upper()
        return ParsedQuery(raw=raw, query=tag, modality="stacks", normalized_id=tag)
    if _STACKS_RAW_TAG_RE.fullmatch(cleaned):
        return ParsedQuery(
            raw=raw, query=cleaned, modality="stacks", normalized_id=cleaned
        )

    # 3b. Encyclopedia of Triangle Centers X(n) & KnotInfo labels (3_1, 4_1, 8_19)
    m_etc = _ETC_CENTER_ID_RE.fullmatch(cleaned)
    if m_etc is not None:
        code = f"X({m_etc.group(1)})"
        return ParsedQuery(raw=raw, query=code, modality="etc", normalized_id=code)
    m_knot = _KNOT_LABEL_RE.fullmatch(cleaned)
    if m_knot is not None:
        kcode = m_knot.group(1)
        return ParsedQuery(
            raw=raw, query=kcode, modality="knotinfo", normalized_id=kcode
        )
    m_kname = _KNOT_NAME_RE.fullmatch(cleaned)
    if m_kname is not None:
        return ParsedQuery(raw=raw, query=m_kname.group(1).strip(), modality="knotinfo")

    # 4. arXiv ID (e.g. 2301.00001 or arXiv:2301.00001v2)
    m_arxiv = _ARXIV_ID_RE.fullmatch(cleaned)
    if m_arxiv is not None:
        aid = m_arxiv.group(1)
        return ParsedQuery(raw=raw, query=aid, modality="arxiv", normalized_id=aid)

    # 5. LMFDB canonical label (elliptic curve, number field, modular form)
    if (
        _LMFDB_EC_RE.fullmatch(cleaned)
        or _LMFDB_NF_RE.fullmatch(cleaned)
        or _LMFDB_MF_RE.fullmatch(cleaned)
    ):
        return ParsedQuery(
            raw=raw, query=cleaned, modality="lmfdb", normalized_id=cleaned
        )

    # 6. Explicit dictionary "define <word>"
    m_def = _DEFINE_RE.fullmatch(cleaned)
    if m_def is not None:
        return ParsedQuery(raw=raw, query=m_def.group(1).strip(), modality="wiktionary")

    # 7. Lean 4 / Mathlib4 signature or declaration name
    if _LEAN_HINT_RE.search(cleaned):
        return ParsedQuery(raw=raw, query=cleaned, modality="loogle")

    # 8. π-Base / Adjectives boolean property predicate (compact + ~metrizable)
    if (
        ("~" in cleaned or "¬" in cleaned or "+" in cleaned)
        and _PIBASE_TRAIT_RE.fullmatch(cleaned)
        and not _looks_like_cas(cleaned)
    ):
        return ParsedQuery(raw=raw, query=cleaned, modality="pibase")

    # 9. Symbolic / numeric CAS expression (SymPy replacement for Wolfram|Alpha)
    if _looks_like_cas(cleaned):
        return ParsedQuery(raw=raw, query=cleaned, modality="cas")

    # 10. Finite group label (S3, A5, D8, Q8) — still federated with groupnames boost
    if _GROUP_NAME_RE.fullmatch(cleaned):
        return ParsedQuery(
            raw=raw, query=cleaned, modality="groupnames", normalized_id=cleaned
        )

    # 11. Explicit DLMF section reference (e.g. "dlmf 5.2.1")
    if cleaned.lower().startswith("dlmf "):
        m_dlmf = _DLMF_SEC_RE.fullmatch(cleaned)
        if m_dlmf is not None:
            return ParsedQuery(
                raw=raw,
                query=m_dlmf.group(1),
                modality="dlmf",
                normalized_id=m_dlmf.group(1),
            )

    return ParsedQuery(raw=raw, query=cleaned, modality="federated")


def strip_html(text: str) -> str:
    """Remove HTML scripts/styles/tags and unescape entities cleanly."""
    if not text:
        return ""
    s = re.sub(
        r"<(?:script|style|noscript)[^>]*>.*?</(?:script|style|noscript)>",
        "",
        text,
        flags=re.I | re.S,
    )
    s = re.sub(r"<(?:br|p|div|li)[^>]*>", "\n", s, flags=re.I)
    s = _HTML_TAG_RE.sub("", s)
    s = html.unescape(s)
    s = _WHITESPACE_RE.sub(" ", s)
    return _BLANK_LINES_RE.sub("\n\n", s).strip()


def clean_latex(text: str) -> str:
    """Normalize common LaTeX commands into readable Unicode for Discord Markdown."""
    if not text:
        return ""
    s = text.replace("$$", "").replace("$", "").replace(r"\(", "").replace(r"\)", "")
    s = s.replace(r"\[", "").replace(r"\]", "")
    for _ in range(3):
        prev = s
        s = _LATEX_WRAP_RE.sub(r"\1", s)
        s = _LATEX_FRAC_RE.sub(r"(\1)/(\2)", s)
        if s == prev:
            break
    for cmd, uni in _LATEX_SYMBOLS:
        s = s.replace(cmd, uni)

    def _sup(m: re.Match[str]) -> str:
        val = m.group(1) or m.group(2) or ""
        return val.translate(_SUP_MAP)

    def _sub(m: re.Match[str]) -> str:
        val = m.group(1) or m.group(2) or ""
        return val.translate(_SUB_MAP)

    s = _LATEX_SUP_RE.sub(_sup, s)
    s = _LATEX_SUB_RE.sub(_sub, s)
    s = s.replace(r"\left", "").replace(r"\right", "")
    s = _LATEX_CMD_RE.sub(r"\1", s)
    s = s.replace("{", "").replace("}", "")
    s = _WHITESPACE_RE.sub(" ", s)
    return _BLANK_LINES_RE.sub("\n\n", s).strip()


def clean_snippet(text: str, *, max_len: int = 900) -> str:
    """Strip HTML, normalize LaTeX to Unicode, and bound snippet length cleanly."""
    cleaned = clean_latex(strip_html(text))
    if len(cleaned) <= max_len:
        return cleaned
    cut = cleaned[: max_len - 1].rsplit(" ", 1)[0]
    return (cut or cleaned[: max_len - 1]).rstrip() + "…"
