"""Recursive-descent TeX math parser, Unicode TR#25 renderer, and Typst PNG backend."""
# ruff: noqa: RUF001

from __future__ import annotations

import asyncio
import hashlib
import html
import os
import re
import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from friendbot.math_themes import (
    STYLE_VERSION,
    MathRenderError,
    MathStyle,
    resolve_math_style,
    validate_render_input,
)
from friendbot.speculate import (
    communicate_cancel_safe,
    current_priority,
    default_governor,
)

# ── Canonical Unicode TR#25 / unicode-math Symbol Tables ─────────────────

TEX_SYMBOLS: dict[str, str] = {
    # Greek lowercase
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "delta": "δ",
    "epsilon": "ϵ",
    "varepsilon": "ε",
    "zeta": "ζ",
    "eta": "η",
    "theta": "θ",
    "vartheta": "ϑ",
    "iota": "ι",
    "kappa": "κ",
    "varkappa": "ϰ",
    "lambda": "λ",
    "mu": "μ",
    "nu": "ν",
    "xi": "ξ",
    "omicron": "ο",
    "pi": "π",
    "varpi": "ϖ",
    "rho": "ρ",
    "varrho": "ϱ",
    "sigma": "σ",
    "varsigma": "ς",
    "tau": "τ",
    "upsilon": "υ",
    "phi": "ϕ",
    "varphi": "φ",
    "chi": "χ",
    "psi": "ψ",
    "omega": "ω",
    # Greek uppercase
    "Gamma": "Γ",
    "Delta": "Δ",
    "Theta": "Θ",
    "Lambda": "Λ",
    "Xi": "Ξ",
    "Pi": "Π",
    "Sigma": "Σ",
    "Upsilon": "Υ",
    "Phi": "Φ",
    "Psi": "Ψ",
    "Omega": "Ω",
    # Arrows
    "to": "→",
    "rightarrow": "→",
    "longrightarrow": "⟶",
    "leftarrow": "←",
    "longleftarrow": "⟵",
    "leftrightarrow": "↔",
    "longleftrightarrow": "⟷",
    "mapsto": "↦",
    "longmapsto": "⟼",
    "Rightarrow": "⇒",
    "Longrightarrow": "⟹",
    "Leftarrow": "⇐",
    "Longleftarrow": "⟸",
    "Leftrightarrow": "⇔",
    "Longleftrightarrow": "⟺",
    "implies": "⇒",
    "impliedby": "⇐",
    "iff": "⇔",
    "hookrightarrow": "↪",
    "hookleftarrow": "↩",
    "twoheadrightarrow": "↠",
    "twoheadleftarrow": "↞",
    "rightarrowtail": "↣",
    "rightharpoonup": "⇀",
    "rightharpoondown": "⇁",
    "rightrightarrows": "⇉",
    "rightleftharpoons": "⇌",
    "uparrow": "↑",
    "downarrow": "↓",
    "updownarrow": "↕",
    "Uparrow": "⇑",
    "Downarrow": "⇓",
    "nearrow": "↗",
    "searrow": "↘",
    "swarrow": "↙",
    "nwarrow": "↖",
    "leadsto": "⇝",
    "rightsquigarrow": "⇝",
    "dashrightarrow": "⇢",
    # Set theory & logic
    "in": "∈",
    "notin": "∉",
    "ni": "∋",
    "owns": "∋",
    "subset": "⊂",
    "subseteq": "⊆",
    "subsetneq": "⊊",
    "nsubseteq": "⊈",
    "supset": "⊃",
    "supseteq": "⊇",
    "supsetneq": "⊋",
    "cup": "∪",
    "cap": "∩",
    "bigcup": "⋃",
    "bigcap": "⋂",
    "sqcup": "⊔",
    "sqcap": "⊓",
    "bigsqcup": "⨆",
    "uplus": "⊎",
    "setminus": "∖",
    "smallsetminus": "∖",
    "emptyset": "∅",
    "varnothing": "∅",
    "forall": "∀",
    "exists": "∃",
    "nexists": "∄",
    "neg": "¬",
    "lnot": "¬",
    "land": "∧",
    "wedge": "∧",
    "bigwedge": "⋀",
    "lor": "∨",
    "vee": "∨",
    "bigvee": "⋁",
    "top": "⊤",
    "bot": "⊥",
    "vdash": "⊢",
    "nvdash": "⊬",
    "models": "⊨",
    "vDash": "⊨",
    "nvDash": "⊭",
    "Vdash": "⊩",
    "therefore": "∴",
    "because": "∵",
    # Relations & order
    "le": "≤",
    "leq": "≤",
    "leqslant": "⩽",
    "ge": "≥",
    "geq": "≥",
    "geqslant": "⩾",
    "ne": "≠",
    "neq": "≠",
    "equiv": "≡",
    "not": "¬",
    "approx": "≈",
    "cong": "≅",
    "simeq": "≃",
    "sim": "∼",
    "asymp": "≍",
    "propto": "∝",
    "ll": "≪",
    "gg": "≫",
    "prec": "≺",
    "preceq": "⪯",
    "succ": "≻",
    "succeq": "⪰",
    "triangleleft": "◁",
    "trianglelefteq": "⊴",
    "triangleright": "▷",
    "trianglerighteq": "⊵",
    "perp": "⊥",
    "parallel": "∥",
    "mid": "∣",
    "nmid": "∤",
    "divides": "∣",
    "coloneqq": "≔",
    "eqqcolon": "≕",
    "triangleq": "≜",
    "doteq": "≐",
    "sqsubseteq": "⊑",
    "sqsupseteq": "⊒",
    # Binary operators & algebra
    "times": "×",
    "otimes": "⊗",
    "bigotimes": "⨂",
    "oplus": "⊕",
    "bigoplus": "⨁",
    "ominus": "⊖",
    "odot": "⊙",
    "bigodot": "⨀",
    "oslash": "⊘",
    "ltimes": "⋉",
    "rtimes": "⋊",
    "cdot": "·",
    "cdots": "⋯",
    "ldots": "…",
    "dots": "…",
    "vdots": "⋮",
    "ddots": "⋱",
    "pm": "±",
    "mp": "∓",
    "div": "÷",
    "ast": "∗",
    "star": "⋆",
    "circ": "∘",
    "bullet": "•",
    "diamond": "◇",
    "wr": "≀",
    "amalg": "⨿",
    "dagger": "†",
    "ddagger": "‡",
    # Big operators & calculus
    "sum": "∑",
    "prod": "∏",
    "coprod": "∐",
    "int": "∫",
    "iint": "∬",
    "iiint": "∭",
    "oint": "∮",
    "partial": "∂",
    "nabla": "∇",
    "infty": "∞",
    "aleph": "ℵ",
    "beth": "ℶ",
    "ell": "ℓ",
    "hbar": "ℏ",
    "imath": "ı",
    "jmath": "ȷ",
    "wp": "℘",
    "Re": "Re",
    "Im": "Im",
    "angle": "∠",
    "measuredangle": "∡",
    "triangle": "△",
    "square": "□",
    "Box": "□",
    "blacksquare": "■",
    "flat": "♭",
    "natural": "♮",
    "sharp": "♯",
    "clubsuit": "♣",
    "diamondsuit": "♢",
    "heartsuit": "♡",
    "spadesuit": "♠",
    "checkmark": "✓",
    "prime": "′",
    "degree": "°",
    # Delimiters
    "langle": "⟨",
    "rangle": "⟩",
    "lceil": "⌈",
    "rceil": "⌉",
    "lfloor": "⌊",
    "rfloor": "⌋",
    "lbrace": "{",
    "rbrace": "}",
    "lvert": "|",
    "rvert": "|",
    "vert": "|",
    "lVert": "‖",
    "rVert": "‖",
    "Vert": "‖",
    "backslash": "\\",
    # Standard math operators
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "cot": "cot",
    "sec": "sec",
    "csc": "csc",
    "arcsin": "arcsin",
    "arccos": "arccos",
    "arctan": "arctan",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
    "exp": "exp",
    "log": "log",
    "ln": "ln",
    "det": "det",
    "dim": "dim",
    "ker": "ker",
    "coker": "coker",
    "im": "im",
    "hom": "hom",
    "Hom": "Hom",
    "Ext": "Ext",
    "Tor": "Tor",
    "End": "End",
    "Aut": "Aut",
    "Gal": "Gal",
    "Spec": "Spec",
    "Proj": "Proj",
    "Spv": "Spv",
    "Ob": "Ob",
    "Mor": "Mor",
    "Id": "Id",
    "id": "id",
    "gcd": "gcd",
    "lcm": "lcm",
    "min": "min",
    "max": "max",
    "inf": "inf",
    "sup": "sup",
    "lim": "lim",
    "limsup": "lim sup",
    "liminf": "lim inf",
    "colim": "colim",
    "varprojlim": "lim←",
    "varinjlim": "lim→",
    "arg": "arg",
    "deg": "deg",
    "sgn": "sgn",
    "tr": "tr",
    "rk": "rk",
    "rank": "rank",
    "char": "char",
    "ord": "ord",
    "mod": "mod",
    "bmod": "mod",
    "pmod": "mod",
    # Corpus-specific shorthand macros (Napkin, Open Logic, HoTT, Gabber-Ramero)
    "QQ": "ℚ",
    "ZZ": "ℤ",
    "RR": "ℝ",
    "CC": "ℂ",
    "NN": "ℕ",
    "FF": "𝔽",
    "PP": "ℙ",
    "AA": "𝔸",
    "OO": "𝒪",
    "EE": "𝔼",
    "HH": "ℍ",
    "KK": "𝕂",
    "TT": "𝕋",
    "UU": "𝒰",
    "surjto": "↠",
    "injto": "↪",
    "dg": "°",
    "Zc": "ℤ/",
    "cycsum": "∑_cyc",
    "cycprod": "∏_cyc",
    "symsum": "∑_sym",
    "symprod": "∏_sym",
    "lforall": "∀",
    "lexists": "∃",
    "lif": "→",
    "liff": "↔",
    "entails": "⊨",
    "proves": "⊢",
    "False": "⊥",
    "True": "⊤",
    "uset": "Set",
    "blank": "–",
    "eqv": "≃",
    "jdeq": "≡",
    "idfunc": "id",
    "refl": "refl",
    "type": "Type",
    "ct": "·",
    "prd": "∏",
    "sm": "∑",
    "cA": "𝒜",
    "cB": "ℬ",
    "cC": "𝒞",
    "cD": "𝒟",
    "cE": "ℰ",
    "cF": "ℱ",
    "cG": "𝒢",
    "cH": "ℋ",
    "cI": "ℐ",
    "cJ": "𝒥",
    "cK": "𝒦",
    "cL": "ℒ",
    "cM": "ℳ",
    "cN": "𝒩",
    "cO": "𝒪",
    "cP": "𝒫",
    "cQ": "𝒬",
    "cR": "ℛ",
    "cS": "𝒮",
    "cT": "𝒯",
    "cU": "𝒰",
    "cV": "𝒱",
    "cW": "𝒲",
    "cX": "𝒳",
    "cY": "𝒴",
    "cZ": "𝒵",
    "fa": "𝔞",
    "fb": "𝔟",
    "fm": "𝔪",
    "fp": "𝔭",
    "fq": "𝔮",
}

# Structural / layout macros whose arguments should be discarded silently
_STRIP_1ARG_CMDS: frozenset[str] = frozenset(
    {
        "label",
        "ollabel",
        "index",
        "tag",
        "hspace",
        "vspace",
        "phantom",
        "hphantom",
        "vphantom",
        "pageref",
        "cite",
        "citep",
        "citet",
        "footnote",
        "color",
        "textcolor",
    }
)
# Cross-ref commands where dropping the raw key (e.g. \cref{sec:sip}) avoids leak
_REF_CMDS: frozenset[str] = frozenset({"ref", "eqref", "cref", "Cref", "autoref"})
# Sizing / delimiter modifiers that emit nothing on their own
_IGNORE_NOARG_CMDS: frozenset[str] = frozenset(
    {
        "left",
        "right",
        "big",
        "Big",
        "bigg",
        "Bigg",
        "bigl",
        "bigr",
        "Bigl",
        "Bigr",
        "biggl",
        "biggr",
        "Biggl",
        "Biggr",
        "middle",
        "displaystyle",
        "textstyle",
        "scriptstyle",
        "scriptscriptstyle",
        "limits",
        "nolimits",
        "notag",
        "nonumber",
        "allowbreak",
        "centering",
        "item",
        "noindent",
        "par",
        "medskip",
        "bigskip",
        "smallskip",
        "hfill",
        "vfill",
        "newline",
        "protect",
        "relax",
        "mathstrut",
    }
)
_SPACE_CMDS: dict[str, str] = {
    "quad": " ",
    "qquad": "  ",
    "enspace": " ",
    "thinspace": " ",
    "medspace": " ",
    "thickspace": " ",
    "negthinspace": "",
    ",": " ",
    ";": " ",
    ":": " ",
    "!": "",
    " ": " ",
}

# Unicode Mathematical Alphanumeric / Letterlike transforms (Discord-safe)
_BB_MAP: dict[str, str] = {
    "A": "𝔸",
    "B": "𝔹",
    "C": "ℂ",
    "D": "𝔻",
    "E": "𝔼",
    "F": "𝔽",
    "G": "𝔾",
    "H": "ℍ",
    "I": "𝕀",
    "J": "𝕁",
    "K": "𝕂",
    "L": "𝕃",
    "M": "𝕄",
    "N": "ℕ",
    "O": "𝕆",
    "P": "ℙ",
    "Q": "ℚ",
    "R": "ℝ",
    "S": "𝕊",
    "T": "𝕋",
    "U": "𝕌",
    "V": "𝕍",
    "W": "𝕎",
    "X": "𝕏",
    "Y": "𝕐",
    "Z": "ℤ",
    "k": "𝕜",
    "0": "𝟘",
    "1": "𝟙",
    "2": "𝟚",
}
_CAL_MAP: dict[str, str] = {
    "A": "𝒜",
    "B": "ℬ",
    "C": "𝒞",
    "D": "𝒟",
    "E": "ℰ",
    "F": "ℱ",
    "G": "𝒢",
    "H": "ℋ",
    "I": "ℐ",
    "J": "𝒥",
    "K": "𝒦",
    "L": "ℒ",
    "M": "ℳ",
    "N": "𝒩",
    "O": "𝒪",
    "P": "𝒫",
    "Q": "𝒬",
    "R": "ℛ",
    "S": "𝒮",
    "T": "𝒯",
    "U": "𝒰",
    "V": "𝒱",
    "W": "𝒲",
    "X": "𝒳",
    "Y": "𝒴",
    "Z": "𝒵",
}
_FRAK_MAP: dict[str, str] = {
    "A": "𝔄",
    "B": "𝔅",
    "C": "ℭ",
    "D": "𝔇",
    "E": "𝔈",
    "F": "𝔉",
    "G": "𝔊",
    "H": "ℌ",
    "I": "ℑ",
    "J": "𝔍",
    "K": "𝔎",
    "L": "𝔏",
    "M": "𝔐",
    "N": "𝔑",
    "O": "𝔒",
    "P": "𝔓",
    "Q": "𝔔",
    "R": "ℜ",
    "S": "𝔖",
    "T": "𝔗",
    "U": "𝔘",
    "V": "𝔙",
    "W": "𝔚",
    "X": "𝔛",
    "Y": "𝔜",
    "Z": "ℨ",
    "a": "𝔞",
    "b": "𝔟",
    "c": "𝔠",
    "d": "𝔡",
    "e": "𝔢",
    "f": "𝔣",
    "g": "𝔤",
    "h": "𝔥",
    "i": "𝔦",
    "j": "𝔧",
    "k": "𝔨",
    "l": "𝔩",
    "m": "𝔪",
    "n": "𝔫",
    "o": "𝔬",
    "p": "𝔭",
    "q": "𝔮",
    "r": "𝔯",
    "s": "𝔰",
    "t": "𝔱",
    "u": "𝔲",
    "v": "𝔳",
    "w": "𝔴",
    "x": "𝔵",
    "y": "𝔶",
    "z": "𝔷",
}
_BF_MAP: dict[str, str] = {
    **{chr(ord("A") + i): chr(0x1D400 + i) for i in range(26)},
    **{chr(ord("a") + i): chr(0x1D41A + i) for i in range(26)},
    **{chr(ord("0") + i): chr(0x1D7CE + i) for i in range(10)},
}

# Strict verified Discord-font-safe superscript and subscript alphabets
# (All-or-nothing: only convert if 100% of script chars are in the map)
SUP_CHARS: dict[str, str] = {
    "0": "⁰",
    "1": "¹",
    "2": "²",
    "3": "³",
    "4": "⁴",
    "5": "⁵",
    "6": "⁶",
    "7": "⁷",
    "8": "⁸",
    "9": "⁹",
    "+": "⁺",
    "-": "⁻",
    "=": "⁼",
    "(": "⁽",
    ")": "⁾",
    "n": "ⁿ",
    "i": "ⁱ",
    "*": "∗",
    "′": "′",
    "°": "°",
    "∘": "∘",
    "T": "ᵀ",
}
SUB_CHARS: dict[str, str] = {
    "0": "₀",
    "1": "₁",
    "2": "₂",
    "3": "₃",
    "4": "₄",
    "5": "₅",
    "6": "₆",
    "7": "₇",
    "8": "₈",
    "9": "₉",
    "+": "₊",
    "-": "₋",
    "=": "₌",
    "(": "₍",
    ")": "₎",
    "a": "ₐ",
    "e": "ₑ",
    "h": "ₕ",
    "i": "ᵢ",
    "j": "ⱼ",
    "k": "ₖ",
    "l": "ₗ",
    "m": "ₘ",
    "n": "ₙ",
    "o": "ₒ",
    "p": "ₚ",
    "r": "ᵣ",
    "s": "ₛ",
    "t": "ₜ",
    "u": "ᵤ",
    "v": "ᵥ",
    "x": "ₓ",
    "X": "ₓ",
}

_ACCENT_COMBINING: dict[str, str] = {
    "bar": "\u0304",
    "overline": "\u0304",
    "ol": "\u0304",
    "hat": "\u0302",
    "widehat": "\u0302",
    "wh": "\u0302",
    "tilde": "\u0303",
    "widetilde": "\u0303",
    "wt": "\u0303",
    "vec": "\u20d7",
    "dot": "\u0307",
    "ddot": "\u0308",
    "check": "\u030c",
    "breve": "\u0306",
    "acute": "\u0301",
    "grave": "\u0300",
    "underline": "\u0332",
}

_STYLE_CMDS: frozenset[str] = frozenset(
    {
        "mathbb",
        "mathcal",
        "mathscr",
        "mathfrak",
        "mathbf",
        "boldsymbol",
        "bm",
        "mathrm",
        "mathsf",
        "mathtt",
        "mathit",
        "text",
        "textrm",
        "textit",
        "textbf",
        "texttt",
        "operatorname",
        "emph",
        "vocab",
        "Obj",
        "mbox",
        "hbox",
    }
)

# ── AST Nodes ────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class TextNode:
    text: str


@dataclass(frozen=True)
class SymNode:
    cmd: str


@dataclass(frozen=True)
class GroupNode:
    children: tuple[MathNode, ...]


@dataclass(frozen=True)
class ScriptNode:
    base: MathNode
    sup: MathNode | None = None
    sub: MathNode | None = None


@dataclass(frozen=True)
class FracNode:
    num: MathNode
    den: MathNode
    is_binom: bool = False


@dataclass(frozen=True)
class SqrtNode:
    radicand: MathNode
    index: MathNode | None = None


@dataclass(frozen=True)
class StyleNode:
    style: str
    content: MathNode


@dataclass(frozen=True)
class AccentNode:
    accent: str
    content: MathNode


@dataclass(frozen=True)
class StackNode:
    cmd: str
    main: MathNode
    over: MathNode | None = None
    under: MathNode | None = None


@dataclass(frozen=True)
class EnvNode:
    name: str
    rows: tuple[tuple[tuple[MathNode, ...], ...], ...]


MathNode = (
    TextNode
    | SymNode
    | GroupNode
    | ScriptNode
    | FracNode
    | SqrtNode
    | StyleNode
    | AccentNode
    | StackNode
    | EnvNode
)

# ── Pre-strip HTML Math Lowering ─────────────────────────────────────────

_SCRIPT_STYLE_RE = re.compile(
    r"<(?:script|style|noscript)[^>]*>.*?</(?:script|style|noscript)>",
    re.I | re.S,
)
_MATHML_ANN_RE = re.compile(
    r"<math\b[^>]*>.*?<annotation\b[^>]*encoding=[\"']application/x-tex[\"'][^>]*>"
    r"(.*?)</annotation>.*?</math>",
    re.I | re.S,
)
_HTML_SUP_RE = re.compile(r"<sup\b[^>]*>(.*?)</sup>", re.I | re.S)
_HTML_SUB_RE = re.compile(r"<sub\b[^>]*>(.*?)</sub>", re.I | re.S)


def lower_html_math(html_text: str) -> str:
    """Preserve MathML TeX annotations and HTML sup/sub BEFORE tag stripping."""
    if not html_text:
        return ""
    s = _SCRIPT_STYLE_RE.sub("", html_text)
    s = _MATHML_ANN_RE.sub(lambda m: f"${html.unescape(m.group(1)).strip()}$", s)
    # Lower nested or simple <sup> / <sub> into TeX script groups (innermost first)
    for _ in range(3):
        prev = s
        s = _HTML_SUP_RE.sub(
            lambda m: "^{" + re.sub(r"<[^>]+>", "", m.group(1)).strip() + "}", s
        )
        s = _HTML_SUB_RE.sub(
            lambda m: "_{" + re.sub(r"<[^>]+>", "", m.group(1)).strip() + "}", s
        )
        if s == prev:
            break
    return s


# ── Recursive-Descent TeX Tokenizer & Parser ─────────────────────────────

_TOK_RE = re.compile(
    r"\\(?P<cmd>[A-Za-z]+\*?)[ \t]*"
    r"|\\(?P<esc>[^A-Za-z\s])"
    r"|\\(?P<sp>\s)"
    r"|(?P<brace>[{}])"
    r"|(?P<script>[\^_])"
    r"|(?P<amp>&)"
    r"|(?P<bracket>[\[\]])"
    r"|(?P<text>[^\\{}\^_&\[\]]+)"
)


@dataclass(frozen=True)
class _Tok:
    kind: str  # cmd, esc, brace, script, amp, bracket, text
    val: str


def _tokenize_tex(src: str) -> list[_Tok]:
    toks: list[_Tok] = []
    for m in _TOK_RE.finditer(src):
        if m.group("cmd") is not None:
            toks.append(_Tok("cmd", m.group("cmd")))
        elif m.group("esc") is not None:
            toks.append(_Tok("esc", m.group("esc")))
        elif m.group("sp") is not None:
            toks.append(_Tok("esc", " "))
        elif m.group("brace") is not None:
            toks.append(_Tok("brace", m.group("brace")))
        elif m.group("script") is not None:
            toks.append(_Tok("script", m.group("script")))
        elif m.group("amp") is not None:
            toks.append(_Tok("amp", "&"))
        elif m.group("bracket") is not None:
            toks.append(_Tok("bracket", m.group("bracket")))
        elif m.group("text") is not None:
            toks.append(_Tok("text", m.group("text")))
    return toks


class _TexParser:
    def __init__(self, toks: list[_Tok]) -> None:
        self.toks = toks
        self.pos = 0

    def _peek(self) -> _Tok | None:
        return self.toks[self.pos] if self.pos < len(self.toks) else None

    def _next(self) -> _Tok | None:
        if self.pos >= len(self.toks):
            return None
        tok = self.toks[self.pos]
        self.pos += 1
        return tok

    def _skip_ws(self) -> None:
        while self.pos < len(self.toks):
            t = self.toks[self.pos]
            if t.kind == "text" and not t.val.strip():
                self.pos += 1
            else:
                break

    def parse_seq(
        self,
        *,
        stop_brace: bool = False,
        stop_env: str | None = None,
        stop_cell: bool = False,
    ) -> list[MathNode]:
        out: list[MathNode] = []
        while self.pos < len(self.toks):
            t = self._peek()
            if t is None:
                break
            if stop_brace and t.kind == "brace" and t.val == "}":
                self.pos += 1
                break
            if stop_cell and (t.kind == "amp" or (t.kind == "esc" and t.val == "\\")):
                break
            if stop_env is not None and t.kind == "cmd" and t.val == "end":
                saved = self.pos
                self.pos += 1
                env_arg = self._parse_arg_text()
                if env_arg == stop_env:
                    break
                self.pos = saved

            # Attach ^ / _ scripts to preceding atom
            if t.kind == "script":
                self.pos += 1
                script_arg = self._parse_single_arg()
                if out:
                    prev = out.pop()
                    if isinstance(prev, ScriptNode):
                        if t.val == "^" and prev.sup is None:
                            out.append(ScriptNode(prev.base, script_arg, prev.sub))
                        elif t.val == "_" and prev.sub is None:
                            out.append(ScriptNode(prev.base, prev.sup, script_arg))
                        else:
                            out.append(
                                ScriptNode(
                                    prev,
                                    script_arg if t.val == "^" else None,
                                    script_arg if t.val == "_" else None,
                                )
                            )
                    else:
                        out.append(
                            ScriptNode(
                                prev,
                                script_arg if t.val == "^" else None,
                                script_arg if t.val == "_" else None,
                            )
                        )
                else:
                    out.append(
                        ScriptNode(
                            TextNode(""),
                            script_arg if t.val == "^" else None,
                            script_arg if t.val == "_" else None,
                        )
                    )
                continue

            node = self._parse_atom()
            if node is not None:
                out.append(node)
        return out

    def _parse_optional_bracket(self) -> MathNode | None:
        saved = self.pos
        self._skip_ws()
        t = self._peek()
        if t is None or t.kind != "bracket" or t.val != "[":
            self.pos = saved
            return None
        self.pos += 1
        nodes: list[MathNode] = []
        depth = 1
        while self.pos < len(self.toks) and depth > 0:
            cur = self._peek()
            if cur is None:
                break
            if cur.kind == "bracket" and cur.val == "[":
                depth += 1
                self.pos += 1
                nodes.append(TextNode("["))
            elif cur.kind == "bracket" and cur.val == "]":
                depth -= 1
                self.pos += 1
                if depth > 0:
                    nodes.append(TextNode("]"))
            else:
                n = self._parse_atom()
                if n is not None:
                    nodes.append(n)
        return GroupNode(tuple(nodes))

    def _parse_single_arg(self) -> MathNode:
        self._skip_ws()
        t = self._peek()
        if t is None:
            return TextNode("")
        if t.kind == "brace" and t.val == "{":
            self.pos += 1
            return GroupNode(tuple(self.parse_seq(stop_brace=True)))
        if t.kind == "text":
            self.pos += 1
            s = t.val.lstrip()
            if len(s) > 1:
                # TeX single-token script/arg takes ONLY the first character
                rest = s[1:]
                self.toks.insert(self.pos, _Tok("text", rest))
                return TextNode(s[0])
            return TextNode(s)
        atom = self._parse_atom()
        return atom if atom is not None else TextNode("")

    def _parse_arg_text(self) -> str:
        node = self._parse_single_arg()
        return _flatten_plain(node).strip()

    def _parse_atom(self) -> MathNode | None:
        t = self._next()
        if t is None:
            return None
        if t.kind == "brace":
            if t.val == "{":
                return GroupNode(tuple(self.parse_seq(stop_brace=True)))
            return None  # stray closing brace
        if t.kind == "bracket":
            return TextNode(t.val)
        if t.kind == "amp":
            return TextNode(" ")
        if t.kind == "text":
            # Split trailing character before a ^ or _ script so `x^2` attaches to `x`
            nxt = self._peek()
            if (
                nxt is not None
                and nxt.kind == "script"
                and len(t.val) > 1
                and not t.val[-1].isspace()
            ):
                self.toks.insert(self.pos, _Tok("text", t.val[-1]))
                return TextNode(t.val[:-1])
            return TextNode(t.val)
        if t.kind == "esc":
            if t.val == "\\":
                return TextNode("\n")
            if t.val in _SPACE_CMDS:
                return TextNode(_SPACE_CMDS[t.val])
            if t.val in {"{", "}", "%", "$", "&", "#", "_", "|"}:
                return TextNode("‖" if t.val == "|" else t.val)
            return TextNode(t.val)
        if t.kind == "cmd":
            return self._parse_cmd(t.val)
        return None

    def _parse_cmd(self, raw_cmd: str) -> MathNode | None:
        cmd = raw_cmd.rstrip("*")
        if cmd in _IGNORE_NOARG_CMDS:
            # Consume optional delimiter immediately after \left / \right if it's `.`
            if cmd in {"left", "right"}:
                self._skip_ws()
                nxt = self._peek()
                if nxt is not None and nxt.kind == "text" and nxt.val.startswith("."):
                    if len(nxt.val) == 1:
                        self.pos += 1
                    else:
                        self.toks[self.pos] = _Tok("text", nxt.val[1:])
            return None
        if cmd in _SPACE_CMDS:
            return TextNode(_SPACE_CMDS[cmd])
        if cmd in _STRIP_1ARG_CMDS:
            self._parse_optional_bracket()
            self._parse_single_arg()
            return None
        if cmd in _REF_CMDS:
            self._parse_single_arg()
            return None
        if cmd == "begin":
            env_name = self._parse_arg_text()
            return self._parse_env(env_name)
        if cmd in {"frac", "dfrac", "tfrac", "cfrac", "binom", "dbinom", "tbinom"}:
            num = self._parse_single_arg()
            den = self._parse_single_arg()
            return FracNode(num, den, is_binom=cmd.endswith("binom"))
        if cmd == "sqrt":
            idx = self._parse_optional_bracket()
            rad = self._parse_single_arg()
            return SqrtNode(rad, idx)
        if cmd in _STYLE_CMDS:
            return StyleNode(cmd, self._parse_single_arg())
        if cmd in _ACCENT_COMBINING:
            return AccentNode(cmd, self._parse_single_arg())
        if cmd in {"xrightarrow", "xleftarrow", "xRightarrow", "xLeftarrow"}:
            under = self._parse_optional_bracket()
            over = self._parse_single_arg()
            return StackNode(cmd, SymNode(cmd[1:]), over=over, under=under)
        if cmd in {"overset", "stackrel"}:
            over = self._parse_single_arg()
            main = self._parse_single_arg()
            return StackNode(cmd, main, over=over)
        if cmd == "underset":
            under = self._parse_single_arg()
            main = self._parse_single_arg()
            return StackNode(cmd, main, under=under)
        if cmd in {"lforall", "lexists"}:
            # Open Logic: \lforall[x][body] or \lforall x
            var = self._parse_optional_bracket()
            if var is not None:
                body = self._parse_optional_bracket()
                items: list[MathNode] = [SymNode(cmd), var]
                if body is not None:
                    items.extend([TextNode(" "), body])
                return GroupNode(tuple(items))
            return SymNode(cmd)
        if cmd in {"not"}:
            nxt = self._peek()
            if nxt is not None and nxt.kind == "cmd":
                neg_map = {
                    "in": "notin",
                    "subseteq": "nsubseteq",
                    "exists": "nexists",
                    "vdash": "nvdash",
                    "models": "nvDash",
                    "mid": "nmid",
                    "equiv": "neq",
                }
                if nxt.val in neg_map:
                    self.pos += 1
                    return SymNode(neg_map[nxt.val])
                if nxt.val == "=":
                    self.pos += 1
                    return SymNode("neq")
            elif nxt is not None and nxt.kind == "text" and nxt.val.startswith("="):
                if len(nxt.val) == 1:
                    self.pos += 1
                else:
                    self.toks[self.pos] = _Tok("text", nxt.val[1:])
                return SymNode("neq")
            return SymNode("neg")
        if cmd in TEX_SYMBOLS:
            return SymNode(cmd)
        # Unknown command: if followed immediately by `{...}`, unwrap its content
        # instead of leaking the macro name!
        nxt = self._peek()
        if nxt is not None and nxt.kind == "brace" and nxt.val == "{":
            return self._parse_single_arg()
        return None

    def _parse_env(self, env_name: str) -> MathNode:
        # Consume optional column spec for array / tabular: \begin{array}{ll}
        if env_name in {"array", "tabular", "tabular*"}:
            self._parse_optional_bracket()
            self._parse_single_arg()
        rows: list[tuple[tuple[MathNode, ...], ...]] = []
        cur_row: list[tuple[MathNode, ...]] = []
        while self.pos < len(self.toks):
            cell = tuple(self.parse_seq(stop_env=env_name, stop_cell=True))
            cur_row.append(cell)
            t = self._peek()
            if t is None:
                break
            if t.kind == "amp":
                self.pos += 1
                continue
            if t.kind == "esc" and t.val == "\\":
                self.pos += 1
                self._parse_optional_bracket()  # optional \\[4pt]
                rows.append(tuple(cur_row))
                cur_row = []
                continue
            if t.kind == "cmd" and t.val == "end":
                self.pos += 1
                self._parse_arg_text()
                break
            break
        if any(cell for cell in cur_row):
            rows.append(tuple(cur_row))
        return EnvNode(env_name, tuple(rows))


def _flatten_plain(node: MathNode) -> str:
    if isinstance(node, TextNode):
        return node.text
    if isinstance(node, SymNode):
        return TEX_SYMBOLS.get(node.cmd, node.cmd)
    if isinstance(node, GroupNode):
        return "".join(_flatten_plain(c) for c in node.children)
    if isinstance(node, StyleNode):
        return _flatten_plain(node.content)
    return ""


def parse_tex_math(src: str) -> list[MathNode]:
    """Parse a LaTeX math (or mixed TeX) string into a typed AST."""
    return _TexParser(_tokenize_tex(src)).parse_seq()


# ── Tier 1 Backend: Discord-Safe Unicode TR#25 Renderer ──────────────────


def _convert_script(text: str, table: dict[str, str], prefix: str) -> str:
    s = text.strip()
    if not s:
        return ""
    if all(ch in table for ch in s):
        return "".join(table[ch] for ch in s)
    if len(s) == 1:
        return f"{prefix}{s}"
    return f"{prefix}({s})"


def _apply_style(style: str, inner: str) -> str:
    if style == "mathbb":
        return "".join(_BB_MAP.get(ch, ch) for ch in inner)
    if style in {"mathcal", "mathscr"}:
        return "".join(_CAL_MAP.get(ch, ch) for ch in inner)
    if style == "mathfrak":
        return "".join(_FRAK_MAP.get(ch, ch) for ch in inner)
    if style in {"mathbf", "boldsymbol", "bm"}:
        return "".join(_BF_MAP.get(ch, ch) for ch in inner)
    return inner


def _apply_accent(accent: str, inner: str) -> str:
    s = inner.strip()
    comb = _ACCENT_COMBINING.get(accent, "")
    if not s:
        return ""
    if len(s) == 1 and comb:
        return s + comb
    if accent in {"bar", "overline", "ol"}:
        return f"({s})̄" if len(s) <= 4 else f"overline({s})"
    if accent in {"tilde", "widetilde", "wt"}:
        return f"~({s})"
    if accent in {"hat", "widehat", "wh"}:
        return f"hat({s})"
    return s


def _needs_parens_in_frac(node: MathNode, rendered: str) -> bool:
    s = rendered.strip()
    if len(s) <= 2 or (s.startswith("(") and s.endswith(")")):
        return False
    return any(op in s for op in ("+", "-", " ", "/", "·", "×"))


def render_node_unicode(node: MathNode) -> str:
    if isinstance(node, TextNode):
        return node.text.replace("~", " ")
    if isinstance(node, SymNode):
        sym = TEX_SYMBOLS.get(node.cmd, "")
        # Add thin spacing around binary/relation operators when adjacent to letters
        return sym
    if isinstance(node, GroupNode):
        return "".join(render_node_unicode(c) for c in node.children)
    if isinstance(node, StyleNode):
        inner = render_node_unicode(node.content)
        return _apply_style(node.style, inner)
    if isinstance(node, AccentNode):
        inner = render_node_unicode(node.content)
        return _apply_accent(node.accent, inner)
    if isinstance(node, ScriptNode):
        base = render_node_unicode(node.base)
        sub_s = (
            _convert_script(render_node_unicode(node.sub), SUB_CHARS, "_")
            if node.sub is not None
            else ""
        )
        sup_s = (
            _convert_script(render_node_unicode(node.sup), SUP_CHARS, "^")
            if node.sup is not None
            else ""
        )
        return f"{base}{sub_s}{sup_s}"
    if isinstance(node, FracNode):
        num = render_node_unicode(node.num).strip()
        den = render_node_unicode(node.den).strip()
        if node.is_binom:
            return f"C({num}, {den})"
        if _needs_parens_in_frac(node.num, num):
            num = f"({num})"
        if _needs_parens_in_frac(node.den, den):
            den = f"({den})"
        return f"{num}/{den}"
    if isinstance(node, SqrtNode):
        rad = render_node_unicode(node.radicand).strip()
        rad_fmt = rad if len(rad) == 1 else f"({rad})"
        if node.index is not None:
            idx = _convert_script(render_node_unicode(node.index), SUP_CHARS, "^")
            return f"{idx}√{rad_fmt}"
        return f"√{rad_fmt}"
    if isinstance(node, StackNode):
        main = render_node_unicode(node.main).strip()
        over = render_node_unicode(node.over).strip() if node.over else ""
        under = render_node_unicode(node.under).strip() if node.under else ""
        if node.cmd in {"xrightarrow", "xleftarrow", "xRightarrow", "xLeftarrow"}:
            lbl = over or under
            return (
                f" —[{lbl}]→ " if lbl and "right" in node.cmd.lower() else f" {main} "
            )
        if over and under:
            return f"{main}({over}/{under})"
        if over:
            return f"{main}({over})"
        if under:
            return f"{main}_{under}"
        return main
    if isinstance(node, EnvNode):
        row_strs: list[str] = []
        for row in node.rows:
            cells = [
                "".join(render_node_unicode(c) for c in cell).strip() for cell in row
            ]
            if node.name == "cases":
                row_strs.append("  ".join(c for c in cells if c))
            else:
                row_strs.append(" , ".join(c for c in cells if c))
        if node.name == "cases":
            return "{ " + " ; ".join(r for r in row_strs if r) + " }"
        if node.name in {"pmatrix", "bmatrix", "vmatrix", "matrix"}:
            return "[" + " ; ".join(r for r in row_strs if r) + "]"
        return "\n".join(r for r in row_strs if r)
    return ""


_BIN_REL_SYMS: frozenset[str] = frozenset(
    {
        "→",
        "⟶",
        "←",
        "⟵",
        "↔",
        "⟷",
        "↦",
        "⟼",
        "⇒",
        "⟹",
        "⇐",
        "⟸",
        "⇔",
        "⟺",
        "↪",
        "↩",
        "↠",
        "↞",
        "∈",
        "∉",
        "∋",
        "⊂",
        "⊆",
        "⊊",
        "⊈",
        "⊃",
        "⊇",
        "⊋",
        "∪",
        "∩",
        "∖",
        "∧",
        "∨",
        "⊢",
        "⊬",
        "⊨",
        "⊭",
        "≤",
        "⩽",
        "≥",
        "⩾",
        "≠",
        "≡",
        "≈",
        "≅",
        "≃",
        "∼",
        "≺",
        "⪯",
        "≻",
        "⪰",
        "×",
        "⊗",
        "⊕",
        "⊖",
        "⊙",
        "±",
        "∓",
        "÷",
        "∣",
        "∤",
        "≔",
        "≕",
    }
)


def render_ast_unicode(nodes: Sequence[MathNode]) -> str:
    """Render a parsed TeX AST to clean Discord-safe inline Unicode."""
    parts: list[str] = []
    for i, node in enumerate(nodes):
        piece = render_node_unicode(node)
        if not piece:
            continue
        if piece in "⟩⌉⌋" and parts and parts[-1].endswith(" "):
            parts[-1] = parts[-1].rstrip(" ")
        is_rel = isinstance(node, SymNode) and piece in _BIN_REL_SYMS
        prev_is_rel = (
            i > 0
            and isinstance(nodes[i - 1], SymNode)
            and bool(parts)
            and parts[-1] in _BIN_REL_SYMS
        )
        prev_char = parts[-1][-1:] if parts else ""
        next_char = piece[0:1]
        need_space = (
            (
                is_rel
                and prev_char
                and not prev_char.isspace()
                and prev_char not in "([{⟨"
            )
            or (
                prev_is_rel
                and next_char
                and not next_char.isspace()
                and next_char not in ".,;:)]}⟩"
            )
            or (
                bool(parts)
                and prev_char.isalnum()
                and next_char.isalnum()
                and (
                    isinstance(node, SymNode)
                    or (i > 0 and isinstance(nodes[i - 1], SymNode))
                )
            )
        )
        if need_space:
            parts.append(" ")
        parts.append(piece)
    return "".join(parts)


_MATH_SPAN_RE = re.compile(
    r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|\\\((.+?)\\\)|(?<!\\)\$(?!\s)(.+?)(?<!\s)(?<!\\)\$",
    re.S,
)
_ESCAPED_MATH_DELIM_RE = re.compile(r"\\\\([()\[\]])")
_PROTECT_SPAN_RE = re.compile(r"(https?://\S+|`[^`]*`|\*\*[^*\n]+\*\*)")


def escape_discord_math_md(text: str) -> str:
    """Escape balanced bare `_` inside math identifiers so Discord won't italicize."""
    if "_" not in text:
        return text

    def _fix_segment(seg: str) -> str:
        # Escape `_` inside math tokens (`X_y`, `F_•`) on lines with 2+ underscores
        lines_out: list[str] = []
        for ln in seg.splitlines():
            if ln.count("_") >= 2:
                ln = re.sub(r"(?<!\\)_", r"\\_", ln)
            lines_out.append(ln)
        return "\n".join(lines_out)

    out: list[str] = []
    last = 0
    for m in _PROTECT_SPAN_RE.finditer(text):
        out.append(_fix_segment(text[last : m.start()]))
        out.append(m.group(0))
        last = m.end()
    out.append(_fix_segment(text[last:]))
    return "".join(out)


def _render_bare_tex_chunk(chunk: str) -> str:
    if not any(ch in chunk for ch in ("\\", "^", "_", "{", "}")):
        return chunk
    out: list[str] = []
    last = 0
    for m in _PROTECT_SPAN_RE.finditer(chunk):
        seg = chunk[last : m.start()]
        if any(ch in seg for ch in ("\\", "^", "_", "{", "}")):
            out.append(render_ast_unicode(parse_tex_math(seg)))
        else:
            out.append(seg)
        out.append(m.group(0))
        last = m.end()
    tail = chunk[last:]
    if any(ch in tail for ch in ("\\", "^", "_", "{", "}")):
        out.append(render_ast_unicode(parse_tex_math(tail)))
    else:
        out.append(tail)
    return "".join(out)


def render_tex_unicode(text: str) -> str:
    """Convert raw TeX/LaTeX (inline spans or bare TeX) into crisp Discord Unicode."""
    if not text:
        return ""
    # Unescape doubled JSON delimiters like zbMATH `\\(L\\)`
    s = _ESCAPED_MATH_DELIM_RE.sub(r"\\\1", text)
    # Strip TeX comments `% ...` at line end (but not `\%`)
    s = re.sub(r"(?m)(?<!\\)%[^\n]*", "", s)

    # Render delimited math spans once (never re-parsing their emitted `{...}`),
    # and parse only non-span prose gaps that still contain bare TeX commands/scripts.
    out: list[str] = []
    last = 0
    for m in _MATH_SPAN_RE.finditer(s):
        out.append(_render_bare_tex_chunk(s[last : m.start()]))
        inner = m.group(1) or m.group(2) or m.group(3) or m.group(4) or ""
        out.append(render_ast_unicode(parse_tex_math(inner)))
        last = m.end()
    out.append(_render_bare_tex_chunk(s[last:]))
    s = "".join(out)

    # Clean leftover whitespace
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return escape_discord_math_md(s.strip())


# ── 2D Complexity Detection & Math Extraction ────────────────────────────

_COMPLEX_2D_RE = re.compile(
    r"\\begin\{(?:p?b?v?matrix|cases|array|align\*?|gather\*?|split|tikzcd|prooftree)\}"
    r"|\\(?:d?t?c?frac|binom)\s*\{[^}]{4,}\}"
    r"|\\(?:int|iint|oint|sum|prod|coprod|bigcup|bigcap)\s*(?:_\{?[^}\s]+\}?\s*\^|\^\{?[^}\s]+\}?\s*_)"
    r"|\^\{[^}]*[\^_][^}]*\}"
    r"|_\{[^}]*[\^_][^}]*\}",
    re.S,
)


def extract_math_fragments(raw_text: str, *, max_fragments: int = 3) -> list[str]:
    """Extract LaTeX math spans from raw text for Tier 2 Typst compilation."""
    if not raw_text:
        return []
    s = _ESCAPED_MATH_DELIM_RE.sub(r"\\\1", lower_html_math(raw_text))
    frags: list[str] = []
    for m in _MATH_SPAN_RE.finditer(s):
        body = (m.group(1) or m.group(2) or m.group(3) or m.group(4) or "").strip()
        if len(body) >= 3 and body not in frags:
            frags.append(body)
        if len(frags) >= max_fragments:
            break
    if not frags and any(
        tok in s for tok in ("\\frac", "\\int", "\\sum", "\\begin{", "\\sqrt")
    ):
        frags.append(s[:400].strip())
    return frags


def needs_typst_render(raw_text: str) -> bool:
    """Return True iff the raw text contains genuinely 2D mathematical layout."""
    if not raw_text:
        return False
    return bool(_COMPLEX_2D_RE.search(raw_text))


# ── Tier 2 Backend: AST -> Typst Math & Sandboxed Local PNG Compiler ─────

_TYPST_SYMS: dict[str, str] = {
    "alpha": "alpha",
    "beta": "beta",
    "gamma": "gamma",
    "delta": "delta",
    "epsilon": "epsilon",
    "varepsilon": "epsilon.alt",
    "zeta": "zeta",
    "eta": "eta",
    "theta": "theta",
    "vartheta": "theta.alt",
    "iota": "iota",
    "kappa": "kappa",
    "lambda": "lambda",
    "mu": "mu",
    "nu": "nu",
    "xi": "xi",
    "pi": "pi",
    "rho": "rho",
    "sigma": "sigma",
    "tau": "tau",
    "upsilon": "upsilon",
    "phi": "phi",
    "varphi": "phi.alt",
    "chi": "chi",
    "psi": "psi",
    "omega": "omega",
    "Gamma": "Gamma",
    "Delta": "Delta",
    "Theta": "Theta",
    "Lambda": "Lambda",
    "Xi": "Xi",
    "Pi": "Pi",
    "Sigma": "Sigma",
    "Upsilon": "Upsilon",
    "Phi": "Phi",
    "Psi": "Psi",
    "Omega": "Omega",
    "to": "arrow.r",
    "rightarrow": "arrow.r",
    "longrightarrow": "arrow.r.long",
    "leftarrow": "arrow.l",
    "leftrightarrow": "arrow.l.r",
    "mapsto": "arrow.r.bar",
    "longmapsto": "arrow.r.long.bar",
    "Rightarrow": "arrow.r.double",
    "implies": "arrow.r.double",
    "Leftarrow": "arrow.l.double",
    "Leftrightarrow": "arrow.l.r.double",
    "iff": "arrow.l.r.double",
    "hookrightarrow": "arrow.r.hook",
    "twoheadrightarrow": "arrow.r.twohead",
    "surjto": "arrow.r.twohead",
    "injto": "arrow.r.hook",
    "in": "in",
    "notin": "in.not",
    "subset": "subset",
    "subseteq": "subset.eq",
    "supset": "supset",
    "supseteq": "supset.eq",
    "cup": "union",
    "cap": "sect",
    "bigcup": "union.big",
    "bigcap": "sect.big",
    "setminus": "without",
    "emptyset": "emptyset",
    "varnothing": "emptyset",
    "forall": "forall",
    "lforall": "forall",
    "exists": "exists",
    "lexists": "exists",
    "neg": "not",
    "lnot": "not",
    "land": "and",
    "wedge": "and",
    "lor": "or",
    "vee": "or",
    "top": "top",
    "bot": "bot",
    "vdash": "tack.r",
    "proves": "tack.r",
    "models": "models",
    "entails": "models",
    "le": "<=",
    "leq": "<=",
    "leqslant": "<=",
    "ge": ">=",
    "geq": ">=",
    "geqslant": ">=",
    "ne": "!=",
    "neq": "!=",
    "equiv": "equiv",
    "approx": "approx",
    "cong": "tilde.equiv",
    "simeq": "tilde.eq",
    "sim": "tilde.op",
    "times": "times",
    "otimes": "times.circle",
    "oplus": "plus.circle",
    "cdot": "dot.op",
    "cdots": "dots.c",
    "ldots": "dots.h",
    "dots": "dots.h",
    "pm": "plus.minus",
    "mp": "minus.plus",
    "circ": "circle.tiny",
    "bullet": "bullet",
    "sum": "sum",
    "prod": "product",
    "coprod": "product.co",
    "int": "integral",
    "iint": "integral.double",
    "oint": "integral.cont",
    "partial": "diff",
    "nabla": "nabla",
    "infty": "infinity",
    "langle": "angle.l",
    "rangle": "angle.r",
    "lceil": "ceil.l",
    "rceil": "ceil.r",
    "lfloor": "floor.l",
    "rfloor": "floor.r",
    "mid": "mid(|)",
    "QQ": "bb(Q)",
    "ZZ": "bb(Z)",
    "RR": "bb(R)",
    "CC": "bb(C)",
    "NN": "bb(N)",
    "FF": "bb(F)",
    "PP": "bb(P)",
    "AA": "bb(A)",
    "OO": "cal(O)",
    "UU": "cal(U)",
}


def _typst_escape_str(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def _typst_fix_text(s: str) -> str:
    """Make multi-letter runs safe in Typst math mode (e.g. `dx` -> `dif x`)."""
    s = s.replace("~", " ").replace("$", "\\$").replace("#", "\\#")

    def _repl_word(m: re.Match[str]) -> str:
        w = m.group(0)
        if len(w) == 2 and w[0] == "d" and w[1].islower():
            return f"dif {w[1]}"
        if len(w) == 2:
            return f"{w[0]} {w[1]}"
        return f'"{_typst_escape_str(w)}"'

    return re.sub(r"[A-Za-z]{2,}", _repl_word, s)


def _render_node_typst(node: MathNode) -> str:
    if isinstance(node, TextNode):
        return _typst_fix_text(node.text)
    if isinstance(node, SymNode):
        if node.cmd in _TYPST_SYMS:
            return f" {_TYPST_SYMS[node.cmd]} "
        if node.cmd in TEX_SYMBOLS:
            val = TEX_SYMBOLS[node.cmd]
            if val.isalpha() and len(val) > 1:
                return f' op("{_typst_escape_str(val)}") '
            return f' "{_typst_escape_str(val)}" '
        return f' op("{_typst_escape_str(node.cmd)}") '
    if isinstance(node, GroupNode):
        return "".join(_render_node_typst(c) for c in node.children)
    if isinstance(node, StyleNode):
        inner = _render_node_typst(node.content).strip()
        plain = _flatten_plain(node.content).strip()
        if node.style == "mathbb":
            return f"bb({plain})"
        if node.style in {"mathcal", "mathscr"}:
            return f"cal({plain})"
        if node.style == "mathfrak":
            return f"frak({plain})"
        if node.style in {"mathbf", "boldsymbol", "bm"}:
            return f"bold({inner})"
        if node.style == "operatorname":
            return f'op("{_typst_escape_str(plain)}")'
        if node.style in {"text", "textrm", "textit", "textbf", "mbox", "hbox"}:
            return f'"{_typst_escape_str(plain)}"'
        return inner
    if isinstance(node, AccentNode):
        inner = _render_node_typst(node.content).strip()
        acc_map = {
            "bar": "macron",
            "overline": "overline",
            "ol": "overline",
            "hat": "hat",
            "widehat": "hat",
            "wh": "hat",
            "tilde": "tilde",
            "widetilde": "tilde",
            "wt": "tilde",
            "vec": "arrow",
            "dot": "dot",
            "ddot": "dot.double",
            "underline": "underline",
        }
        fn = acc_map.get(node.accent)
        return f"{fn}({inner})" if fn else inner
    if isinstance(node, ScriptNode):
        base = _render_node_typst(node.base).strip()
        sub = f"_({_render_node_typst(node.sub).strip()})" if node.sub else ""
        sup = f"^({_render_node_typst(node.sup).strip()})" if node.sup else ""
        return f"({base}){sub}{sup}" if " " in base else f"{base}{sub}{sup}"
    if isinstance(node, FracNode):
        num = _render_node_typst(node.num).strip()
        den = _render_node_typst(node.den).strip()
        if node.is_binom:
            return f"binom({num}, {den})"
        return f"({num})/({den})"
    if isinstance(node, SqrtNode):
        rad = _render_node_typst(node.radicand).strip()
        if node.index is not None:
            idx = _render_node_typst(node.index).strip()
            return f"root({idx}, {rad})"
        return f"sqrt({rad})"
    if isinstance(node, StackNode):
        main = _render_node_typst(node.main).strip()
        over = _render_node_typst(node.over).strip() if node.over else ""
        under = _render_node_typst(node.under).strip() if node.under else ""
        if over:
            return f"limits({main})^({over})"
        if under:
            return f"limits({main})_({under})"
        return main
    if isinstance(node, EnvNode):
        row_strs = []
        for row in node.rows:
            cells = [
                "".join(_render_node_typst(c) for c in cell).strip() for cell in row
            ]
            row_strs.append(", ".join(cells))
        body = "; ".join(r for r in row_strs if r)
        if node.name == "cases":
            return f"cases({body})"
        if node.name == "pmatrix":
            return f'mat(delim: "(", {body})'
        if node.name == "bmatrix":
            return f'mat(delim: "[", {body})'
        if node.name == "vmatrix":
            return f'mat(delim: "|", {body})'
        if node.name in {"matrix", "array"}:
            return f"mat({body})"
        return " \\\n ".join(r.replace(", ", " & ") for r in row_strs if r)
    return ""


def tex_to_typst_math(tex: str) -> str:
    """Translate a LaTeX math expression into valid Typst math code via our AST."""
    cleaned = tex.strip()
    for delim in ("$$", "$", r"\(", r"\)", r"\[", r"\]"):
        cleaned = cleaned.replace(delim, "")
    ast = parse_tex_math(cleaned)
    return re.sub(
        r"[ \t]{2,}", " ", "".join(_render_node_typst(n) for n in ast)
    ).strip()


_TYPST_ENV_CACHE: tuple[str, str] | None = None


async def _resolve_typst_env() -> tuple[str | None, str | None]:
    """Resolve `(typst_bin, font_dir)` from PATH/env or Nix flake devShell."""
    global _TYPST_ENV_CACHE
    if _TYPST_ENV_CACHE is not None:
        tb, fd = _TYPST_ENV_CACHE
        return (tb or None), (fd or None)

    found_bin = shutil.which("typst")
    found_fonts = os.environ.get("CAPY_TYPST_FONTS", "").strip()
    if found_bin and found_fonts and Path(found_fonts).is_dir():
        _TYPST_ENV_CACHE = (found_bin, found_fonts)
        return found_bin, found_fonts

    nix_bin = shutil.which("nix")
    if nix_bin:
        repo_root = Path(__file__).resolve().parent.parent
        for extra in (("--offline",), ()):
            try:
                proc = await asyncio.create_subprocess_exec(
                    nix_bin,
                    "develop",
                    str(repo_root),
                    *extra,
                    "--command",
                    "sh",
                    "-c",
                    'printf "%s\n%s\n" "$(command -v typst)" "$CAPY_TYPST_FONTS"',
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                    start_new_session=True,
                )
                out, _ = await communicate_cancel_safe(proc, timeout_s=20.0)
                lines = out.decode("utf-8", "replace").splitlines()
                cand_bin = lines[0].strip() if len(lines) > 0 else ""
                cand_fonts = lines[1].strip() if len(lines) > 1 else ""
                if proc.returncode == 0 and cand_bin and os.access(cand_bin, os.X_OK):
                    fdir = (
                        cand_fonts if cand_fonts and Path(cand_fonts).is_dir() else ""
                    )
                    _TYPST_ENV_CACHE = (cand_bin, fdir)
                    return cand_bin, (fdir or None)
            except (OSError, TimeoutError):
                continue

    if found_bin:
        _TYPST_ENV_CACHE = (found_bin, "")
        return found_bin, None
    _TYPST_ENV_CACHE = ("", "")
    return None, None


def _latex_body_to_typst(raw_latex: str) -> str:
    """Convert pure LaTeX math or mixed prose+`$...$` into Typst content markup."""
    s = _ESCAPED_MATH_DELIM_RE.sub(r"\\\1", raw_latex.strip())
    if not _MATH_SPAN_RE.search(s):
        return f"$ {tex_to_typst_math(s)} $"

    out: list[str] = []
    last = 0
    for m in _MATH_SPAN_RE.finditer(s):
        prose = s[last : m.start()]
        if prose:
            # Escape Typst markup chars in prose while keeping newlines
            esc = (
                prose.replace("\\", "\\\\")
                .replace("#", "\\#")
                .replace("$", "\\$")
                .replace("@", "\\@")
                .replace("<", "\\<")
                .replace(">", "\\>")
            )
            out.append(esc)
        is_display = bool(m.group(1) or m.group(2))
        inner = m.group(1) or m.group(2) or m.group(3) or m.group(4) or ""
        tmath = tex_to_typst_math(inner)
        if is_display:
            out.append(f"\n$ {tmath} $\n")
        else:
            out.append(f"${tmath}$")
        last = m.end()
    tail = s[last:]
    if tail:
        out.append(
            tail.replace("\\", "\\\\")
            .replace("#", "\\#")
            .replace("$", "\\$")
            .replace("@", "\\@")
            .replace("<", "\\<")
            .replace(">", "\\>")
        )
    return "".join(out).strip()


def _typst_user_body(raw_typst: str) -> str:
    """Prepare native Typst input: wrap bare math in `$ ... $`, pass markup as-is."""
    s = raw_typst.strip()
    if "$" in s or re.search(r"(?:^|\s)#[a-zA-Z]", s) or s.startswith(("=", "-", "+ ")):
        return s
    return f"$ {s} $"


def _wrap_themed_typst_card(
    body_markup: str,
    *,
    style: MathStyle | None = None,
    header_tag: str = "",
    center_body: bool = True,
) -> str:
    """Wrap Typst content in an optically calibrated, Discord-safe themed card."""
    st = style or resolve_math_style()
    th = st.theme
    header_block = ""
    if header_tag:
        safe_tag = _typst_escape_str(header_tag)
        header_block = (
            f'#text(size: 8.5pt, weight: "medium", fill: rgb("{th.muted}"))'
            f'["{safe_tag}"]\n'
            f"#v(4pt)\n"
        )
    align_expr = "align(center, c)" if center_body else "c"
    math_fam = _typst_escape_str(st.math_font.typst_family)
    text_fam = _typst_escape_str(st.text_font.typst_family)
    return (
        f"// style:{STYLE_VERSION}:{th.key}:{st.math_font.key}:{st.text_font.key}\n"
        "#set page(width: auto, height: auto, margin: 2pt, fill: none)\n"
        f'#set text(font: "{text_fam}", fill: rgb("{th.ink}"), size: 13pt)\n'
        "#set par(leading: 0.72em)\n"
        f'#show math.equation: set text(font: "{math_fam}", size: 13.5pt)\n'
        f'#show heading: set text(fill: rgb("{th.accent}"))\n'
        f'#block(fill: rgb("{th.bg}"), stroke: 0.75pt + rgb("{th.border}"), '
        "radius: 9pt, inset: (x: 18pt, y: 14pt))[\n"
        f"{header_block}"
        "#context {\n"
        f"  let c = [{body_markup}]\n"
        "  let m = measure(c)\n"
        "  let w = calc.max(96pt, calc.min(m.width + 2pt, 360pt))\n"
        f"  block(width: w, {align_expr})\n"
        "}\n"
        "]\n"
    )


def build_typst_document(
    formulas: Sequence[str],
    *,
    style: MathStyle | None = None,
    header_tag: str = "",
) -> str:
    """Build a themed, optically framed Typst document for 1-3 LaTeX formulas."""
    blocks = []
    for raw in formulas[:3]:
        tmath = tex_to_typst_math(raw)
        if tmath:
            blocks.append(f"$ {tmath} $")
    if not blocks:
        return ""
    body = "\n#v(6pt)\n".join(blocks)
    return _wrap_themed_typst_card(
        body, style=style, header_tag=header_tag, center_body=True
    )


def build_user_math_document(
    raw_input: str,
    *,
    mode: str = "latex",
    style: MathStyle | None = None,
    header_tag: str = "",
) -> str:
    """Build a themed Typst document from user LaTeX or native Typst input."""
    validated = validate_render_input(raw_input)
    if mode == "typst":
        body = _typst_user_body(validated)
    else:
        body = _latex_body_to_typst(validated)
    center = body.startswith("$") and body.endswith("$") and body.count("$") == 2
    return _wrap_themed_typst_card(
        body, style=style, header_tag=header_tag, center_body=center
    )


async def _compile_typst_doc(
    doc: str,
    *,
    cache_dir: Path | None = None,
    timeout_s: float = 3.0,
    raise_on_error: bool = False,
) -> bytes | None:
    if not doc:
        return None
    typst_bin, font_dir = await _resolve_typst_env()
    if not typst_bin:
        if raise_on_error:
            raise MathRenderError("Typst compiler is unavailable on this host.")
        return None

    cache_key = f"{STYLE_VERSION}:{font_dir or ''}:{doc}"
    digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()
    cache_path: Path | None = None
    if cache_dir is not None:
        cache_path = cache_dir / f"{digest}.png"
        if cache_path.is_file():
            try:
                cached_bytes = cache_path.read_bytes()
                if cached_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
                    return cached_bytes
            except OSError:
                pass

    with tempfile.TemporaryDirectory(prefix="capy-typst-") as tmp:
        src_path = Path(tmp) / "math.typ"
        out_path = Path(tmp) / "math.png"
        src_path.write_text(doc, encoding="utf-8")
        cmd = [typst_bin, "compile", "--format", "png", "--ppi", "288"]
        if font_dir:
            cmd.extend(["--ignore-system-fonts", "--font-path", font_dir])
        cmd.extend(["--root", tmp, str(src_path), str(out_path)])
        gov = default_governor()
        try:
            async with gov.gate_current("math_compiler", feature="search.typst"):
                with gov.spans.span(
                    "search.typst", "compute", priority=current_priority()
                ):
                    proc = await asyncio.create_subprocess_exec(
                        *cmd,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                        start_new_session=True,
                    )
                    _, stderr = await communicate_cancel_safe(proc, timeout_s=timeout_s)
        except TimeoutError as exc:
            if raise_on_error:
                raise MathRenderError(
                    f"Typst render timed out (>{timeout_s:.1f}s limit)."
                ) from exc
            return None
        except OSError as exc:
            if raise_on_error:
                raise MathRenderError(f"Typst failed to launch: {exc}") from exc
            return None
        if proc.returncode != 0 or not out_path.is_file():
            if raise_on_error:
                err_lines = [
                    ln.strip()
                    for ln in stderr.decode("utf-8", "replace").splitlines()
                    if ln.strip()
                ]
                hint = err_lines[0][:180] if err_lines else "Compilation failed."
                raise MathRenderError(f"Typst error: {hint}")
            return None
        png_bytes = out_path.read_bytes()
        if not png_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            return None
        if cache_path is not None and cache_dir is not None:
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
                cache_path.write_bytes(png_bytes)
            except OSError:
                pass
        return png_bytes


async def render_typst_png(
    formulas: Sequence[str],
    *,
    style: MathStyle | None = None,
    header_tag: str = "",
    cache_dir: Path | None = None,
    timeout_s: float = 3.0,
) -> bytes | None:
    """Compile LaTeX formulas to a themed HiDPI PNG via sandboxed local `typst`."""
    doc = build_typst_document(formulas, style=style, header_tag=header_tag)
    return await _compile_typst_doc(doc, cache_dir=cache_dir, timeout_s=timeout_s)


async def render_user_math_png(
    raw_input: str,
    *,
    mode: str = "latex",
    style: MathStyle | None = None,
    header_tag: str = "",
    cache_dir: Path | None = None,
    timeout_s: float = 3.0,
) -> bytes:
    """Compile user LaTeX or native Typst into a themed HiDPI PNG (raises on error)."""
    doc = build_user_math_document(
        raw_input, mode=mode, style=style, header_tag=header_tag
    )
    png = await _compile_typst_doc(
        doc, cache_dir=cache_dir, timeout_s=timeout_s, raise_on_error=True
    )
    if png is None:
        raise MathRenderError("Typst produced no PNG output.")
    return png
