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


def _words(block: str) -> tuple[str, ...]:
    return tuple(block.split())


def _pairs(block: str, sep: str = ":") -> dict[str, str]:
    return dict(tok.split(sep, 1) for tok in block.split())


TEX_SYMBOLS: dict[str, str] = {
    **_pairs(
        r"""
        alpha:α beta:β gamma:γ delta:δ epsilon:ϵ varepsilon:ε zeta:ζ eta:η theta:θ
        vartheta:ϑ iota:ι kappa:κ varkappa:ϰ lambda:λ mu:μ nu:ν xi:ξ omicron:ο
        pi:π varpi:ϖ rho:ρ varrho:ϱ sigma:σ varsigma:ς tau:τ upsilon:υ phi:ϕ
        varphi:φ chi:χ psi:ψ omega:ω Gamma:Γ Delta:Δ Theta:Θ Lambda:Λ Xi:Ξ Pi:Π
        Sigma:Σ Upsilon:Υ Phi:Φ Psi:Ψ Omega:Ω to:→ rightarrow:→ longrightarrow:⟶
        leftarrow:← longleftarrow:⟵ leftrightarrow:↔ longleftrightarrow:⟷ mapsto:↦
        longmapsto:⟼ Rightarrow:⇒ Longrightarrow:⟹ Leftarrow:⇐ Longleftarrow:⟸
        Leftrightarrow:⇔ Longleftrightarrow:⟺ implies:⇒ impliedby:⇐ iff:⇔
        hookrightarrow:↪ hookleftarrow:↩ twoheadrightarrow:↠ twoheadleftarrow:↞
        rightarrowtail:↣ rightharpoonup:⇀ rightharpoondown:⇁ rightrightarrows:⇉
        rightleftharpoons:⇌ uparrow:↑ downarrow:↓ updownarrow:↕ Uparrow:⇑
        Downarrow:⇓ nearrow:↗ searrow:↘ swarrow:↙ nwarrow:↖ leadsto:⇝
        rightsquigarrow:⇝ dashrightarrow:⇢ in:∈ notin:∉ ni:∋ owns:∋ subset:⊂
        subseteq:⊆ subsetneq:⊊ nsubseteq:⊈ supset:⊃ supseteq:⊇ supsetneq:⊋ cup:∪
        cap:∩ bigcup:⋃ bigcap:⋂ sqcup:⊔ sqcap:⊓ bigsqcup:⨆ uplus:⊎ setminus:∖
        smallsetminus:∖ emptyset:∅ varnothing:∅ forall:∀ exists:∃ nexists:∄ neg:¬
        lnot:¬ land:∧ wedge:∧ bigwedge:⋀ lor:∨ vee:∨ bigvee:⋁ top:⊤ bot:⊥ vdash:⊢
        nvdash:⊬ models:⊨ vDash:⊨ nvDash:⊭ Vdash:⊩ therefore:∴ because:∵ le:≤
        leq:≤ leqslant:⩽ ge:≥ geq:≥ geqslant:⩾ ne:≠ neq:≠ equiv:≡ not:¬ approx:≈
        cong:≅ simeq:≃ sim:∼ asymp:≍ propto:∝ ll:≪ gg:≫ prec:≺ preceq:⪯ succ:≻
        succeq:⪰ triangleleft:◁ trianglelefteq:⊴ triangleright:▷ trianglerighteq:⊵
        perp:⊥ parallel:∥ mid:∣ nmid:∤ divides:∣ coloneqq:≔ eqqcolon:≕ triangleq:≜
        doteq:≐ sqsubseteq:⊑ sqsupseteq:⊒ times:× otimes:⊗ bigotimes:⨂ oplus:⊕
        bigoplus:⨁ ominus:⊖ odot:⊙ bigodot:⨀ oslash:⊘ ltimes:⋉ rtimes:⋊ cdot:·
        cdots:⋯ ldots:… dots:… vdots:⋮ ddots:⋱ pm:± mp:∓ div:÷ ast:∗ star:⋆ circ:∘
        bullet:• diamond:◇ wr:≀ amalg:⨿ dagger:† ddagger:‡ sum:∑ prod:∏ coprod:∐
        int:∫ iint:∬ iiint:∭ oint:∮ partial:∂ nabla:∇ infty:∞ aleph:ℵ beth:ℶ ell:ℓ
        hbar:ℏ imath:ı jmath:ȷ wp:℘ Re:Re Im:Im angle:∠ measuredangle:∡ triangle:△
        square:□ Box:□ blacksquare:■ flat:♭ natural:♮ sharp:♯ clubsuit:♣
        diamondsuit:♢ heartsuit:♡ spadesuit:♠ checkmark:✓ prime:′ degree:°
        langle:⟨ rangle:⟩ lceil:⌈ rceil:⌉ lfloor:⌊ rfloor:⌋ lbrace:{ rbrace:}
        lvert:| rvert:| vert:| lVert:‖ rVert:‖ Vert:‖ backslash:\ sin:sin cos:cos
        tan:tan cot:cot sec:sec csc:csc arcsin:arcsin arccos:arccos arctan:arctan
        sinh:sinh cosh:cosh tanh:tanh exp:exp log:log ln:ln det:det dim:dim
        ker:ker coker:coker im:im hom:hom Hom:Hom Ext:Ext Tor:Tor End:End Aut:Aut
        Gal:Gal Spec:Spec Proj:Proj Spv:Spv Ob:Ob Mor:Mor Id:Id id:id gcd:gcd
        lcm:lcm min:min max:max inf:inf sup:sup lim:lim colim:colim
        varprojlim:lim← varinjlim:lim→ arg:arg deg:deg sgn:sgn tr:tr rk:rk
        rank:rank char:char ord:ord mod:mod bmod:mod pmod:mod QQ:ℚ ZZ:ℤ RR:ℝ CC:ℂ
        NN:ℕ FF:𝔽 PP:ℙ AA:𝔸 OO:𝒪 EE:𝔼 HH:ℍ KK:𝕂 TT:𝕋 UU:𝒰 surjto:↠ injto:↪ dg:°
        Zc:ℤ/ cycsum:∑_cyc cycprod:∏_cyc symsum:∑_sym symprod:∏_sym lforall:∀
        lexists:∃ lif:→ liff:↔ entails:⊨ proves:⊢ False:⊥ True:⊤ uset:Set blank:–
        eqv:≃ jdeq:≡ idfunc:id refl:refl type:Type ct:· prd:∏ sm:∑ cA:𝒜 cB:ℬ cC:𝒞
        cD:𝒟 cE:ℰ cF:ℱ cG:𝒢 cH:ℋ cI:ℐ cJ:𝒥 cK:𝒦 cL:ℒ cM:ℳ cN:𝒩 cO:𝒪 cP:𝒫 cQ:𝒬 cR:ℛ
        cS:𝒮 cT:𝒯 cU:𝒰 cV:𝒱 cW:𝒲 cX:𝒳 cY:𝒴 cZ:𝒵 fa:𝔞 fb:𝔟 fm:𝔪 fp:𝔭 fq:𝔮
        """,
        ":",
    ),
    "limsup": "lim sup",
    "liminf": "lim inf",
}

_STRIP_1ARG_CMDS: frozenset[str] = frozenset(
    _words(
        """
        cite citep citet color footnote hphantom hspace index label ollabel
        pageref phantom tag textcolor vphantom vspace
        """
    )
)
_REF_CMDS: frozenset[str] = frozenset({"ref", "eqref", "cref", "Cref", "autoref"})
_IGNORE_NOARG_CMDS: frozenset[str] = frozenset(
    _words(
        """
        Big Bigg Biggl Biggr Bigl Bigr allowbreak big bigg biggl biggr bigl bigr
        bigskip centering displaystyle hfill item left limits mathstrut medskip
        middle newline noindent nolimits nonumber notag par protect relax right
        scriptscriptstyle scriptstyle smallskip textstyle vfill
        """
    )
)
_SPACE_CMDS: dict[str, str] = {
    **dict.fromkeys(
        ("quad", "enspace", "thinspace", "medspace", "thickspace", ",", ";", ":", " "),
        " ",
    ),
    "qquad": "  ",
    "negthinspace": "",
    "!": "",
}

_BB_MAP: dict[str, str] = dict(
    zip(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZk012",
        "𝔸𝔹ℂ𝔻𝔼𝔽𝔾ℍ𝕀𝕁𝕂𝕃𝕄ℕ𝕆ℙℚℝ𝕊𝕋𝕌𝕍𝕎𝕏𝕐ℤ𝕜𝟘𝟙𝟚",
        strict=True,
    )
)
_CAL_MAP: dict[str, str] = dict(
    zip(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "𝒜ℬ𝒞𝒟ℰℱ𝒢ℋℐ𝒥𝒦ℒℳ𝒩𝒪𝒫𝒬ℛ𝒮𝒯𝒰𝒱𝒲𝒳𝒴𝒵",
        strict=True,
    )
)
_FRAK_MAP: dict[str, str] = dict(
    zip(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
        "𝔄𝔅ℭ𝔇𝔈𝔉𝔊ℌℑ𝔍𝔎𝔏𝔐𝔑𝔒𝔓𝔔ℜ𝔖𝔗𝔘𝔙𝔚𝔛𝔜ℨ𝔞𝔟𝔠𝔡𝔢𝔣𝔤𝔥𝔦𝔧𝔨𝔩𝔪𝔫𝔬𝔭𝔮𝔯𝔰𝔱𝔲𝔳𝔴𝔵𝔶𝔷",
        strict=True,
    )
)
_BF_MAP: dict[str, str] = {
    **{chr(ord("A") + i): chr(0x1D400 + i) for i in range(26)},
    **{chr(ord("a") + i): chr(0x1D41A + i) for i in range(26)},
    **{chr(ord("0") + i): chr(0x1D7CE + i) for i in range(10)},
}

SUP_CHARS: dict[str, str] = dict(
    zip(
        "0123456789+-=()ni*′°∘T",
        "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ∗′°∘ᵀ",
        strict=True,
    )
)
SUB_CHARS: dict[str, str] = dict(
    zip(
        "0123456789+-=()aehijklmnoprstuvxX",
        "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓₓ",
        strict=True,
    )
)

_ACCENT_COMBINING: dict[str, str] = _pairs(
    "bar:\u0304 overline:\u0304 ol:\u0304 hat:\u0302 widehat:\u0302 wh:\u0302 "
    "tilde:\u0303 widetilde:\u0303 wt:\u0303 vec:\u20d7 dot:\u0307 ddot:\u0308 "
    "check:\u030c breve:\u0306 acute:\u0301 grave:\u0300 underline:\u0332"
)

_STYLE_CMDS: frozenset[str] = frozenset(
    _words(
        "mathbb mathcal mathscr mathfrak mathbf boldsymbol bm mathrm mathsf "
        "mathtt mathit text textrm textit textbf texttt operatorname emph "
        "vocab Obj mbox hbox"
    )
)


@dataclass(frozen=True, slots=True)
class TextNode:
    text: str


@dataclass(frozen=True, slots=True)
class SymNode:
    cmd: str


@dataclass(frozen=True, slots=True)
class GroupNode:
    children: tuple[MathNode, ...]


@dataclass(frozen=True, slots=True)
class ScriptNode:
    base: MathNode
    sup: MathNode | None = None
    sub: MathNode | None = None


@dataclass(frozen=True, slots=True)
class FracNode:
    num: MathNode
    den: MathNode
    is_binom: bool = False


@dataclass(frozen=True, slots=True)
class SqrtNode:
    radicand: MathNode
    index: MathNode | None = None


@dataclass(frozen=True, slots=True)
class StyleNode:
    style: str
    content: MathNode


@dataclass(frozen=True, slots=True)
class AccentNode:
    accent: str
    content: MathNode


@dataclass(frozen=True, slots=True)
class StackNode:
    cmd: str
    main: MathNode
    over: MathNode | None = None
    under: MathNode | None = None


@dataclass(frozen=True, slots=True)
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


@dataclass(frozen=True, slots=True)
class _Tok:
    kind: str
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

    def _attach_script(self, out: list[MathNode], marker: str) -> None:
        script_arg = self._parse_single_arg()
        sup = script_arg if marker == "^" else None
        sub = script_arg if marker == "_" else None
        if not out:
            out.append(ScriptNode(TextNode(""), sup, sub))
            return
        prev = out.pop()
        if isinstance(prev, ScriptNode):
            if marker == "^" and prev.sup is None:
                out.append(ScriptNode(prev.base, script_arg, prev.sub))
                return
            if marker == "_" and prev.sub is None:
                out.append(ScriptNode(prev.base, prev.sup, script_arg))
                return
        out.append(ScriptNode(prev, sup, sub))

    def _is_matching_end_env(self, stop_env: str) -> bool:
        saved = self.pos
        self.pos += 1
        if self._parse_arg_text() == stop_env:
            return True
        self.pos = saved
        return False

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
            if (
                stop_env is not None
                and t.kind == "cmd"
                and t.val == "end"
                and self._is_matching_end_env(stop_env)
            ):
                break
            if t.kind == "script":
                self.pos += 1
                self._attach_script(out, t.val)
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
                self.toks.insert(self.pos, _Tok("text", s[1:]))
                return TextNode(s[0])
            return TextNode(s)
        atom = self._parse_atom()
        return atom if atom is not None else TextNode("")

    def _parse_arg_text(self) -> str:
        node = self._parse_single_arg()
        return _flatten_plain(node).strip()

    @staticmethod
    def _parse_esc_token(val: str) -> MathNode:
        if val == "\\":
            return TextNode("\n")
        if val in _SPACE_CMDS:
            return TextNode(_SPACE_CMDS[val])
        if val == "|":
            return TextNode("‖")
        return TextNode(val)

    def _parse_text_token(self, val: str) -> MathNode:
        nxt = self._peek()
        if (
            nxt is not None
            and nxt.kind == "script"
            and len(val) > 1
            and not val[-1].isspace()
        ):
            self.toks.insert(self.pos, _Tok("text", val[-1]))
            return TextNode(val[:-1])
        return TextNode(val)

    def _parse_atom(self) -> MathNode | None:
        t = self._next()
        if t is None:
            return None
        if t.kind == "brace":
            return (
                GroupNode(tuple(self.parse_seq(stop_brace=True)))
                if t.val == "{"
                else None
            )
        if t.kind in {"bracket", "amp"}:
            return TextNode(" " if t.kind == "amp" else t.val)
        if t.kind == "text":
            return self._parse_text_token(t.val)
        if t.kind == "esc":
            return self._parse_esc_token(t.val)
        return self._parse_cmd(t.val) if t.kind == "cmd" else None

    def _consume_leading_char(self, ch: str) -> bool:
        nxt = self._peek()
        if nxt is None or nxt.kind != "text" or not nxt.val.startswith(ch):
            return False
        if len(nxt.val) == 1:
            self.pos += 1
        else:
            self.toks[self.pos] = _Tok("text", nxt.val[1:])
        return True

    def _parse_not_cmd(self) -> MathNode:
        neg_map = {
            "in": "notin",
            "subseteq": "nsubseteq",
            "exists": "nexists",
            "vdash": "nvdash",
            "models": "nvDash",
            "mid": "nmid",
            "equiv": "neq",
            "=": "neq",
        }
        nxt = self._peek()
        if nxt is not None and nxt.kind == "cmd" and nxt.val in neg_map:
            self.pos += 1
            return SymNode(neg_map[nxt.val])
        if self._consume_leading_char("="):
            return SymNode("neq")
        return SymNode("neg")

    def _parse_structured_cmd(self, cmd: str) -> MathNode | None:
        if cmd == "begin":
            return self._parse_env(self._parse_arg_text())
        if cmd in {"frac", "dfrac", "tfrac", "cfrac", "binom", "dbinom", "tbinom"}:
            return FracNode(
                self._parse_single_arg(),
                self._parse_single_arg(),
                is_binom=cmd.endswith("binom"),
            )
        if cmd == "sqrt":
            idx = self._parse_optional_bracket()
            return SqrtNode(self._parse_single_arg(), idx)
        if cmd in _STYLE_CMDS:
            return StyleNode(cmd, self._parse_single_arg())
        if cmd in _ACCENT_COMBINING:
            return AccentNode(cmd, self._parse_single_arg())
        return self._parse_stack_or_logic_cmd(cmd)

    def _parse_stack_or_logic_cmd(self, cmd: str) -> MathNode | None:
        if cmd in {"xrightarrow", "xleftarrow", "xRightarrow", "xLeftarrow"}:
            under = self._parse_optional_bracket()
            over = self._parse_single_arg()
            return StackNode(cmd, SymNode(cmd[1:]), over=over, under=under)
        if cmd in {"overset", "stackrel"}:
            over = self._parse_single_arg()
            return StackNode(cmd, self._parse_single_arg(), over=over)
        if cmd == "underset":
            under = self._parse_single_arg()
            return StackNode(cmd, self._parse_single_arg(), under=under)
        if cmd in {"lforall", "lexists"}:
            var = self._parse_optional_bracket()
            if var is None:
                return SymNode(cmd)
            body = self._parse_optional_bracket()
            items: list[MathNode] = [SymNode(cmd), var]
            if body is not None:
                items.extend([TextNode(" "), body])
            return GroupNode(tuple(items))
        return None

    def _parse_cmd(self, raw_cmd: str) -> MathNode | None:
        cmd = raw_cmd.rstrip("*")
        if cmd in _IGNORE_NOARG_CMDS or cmd in _STRIP_1ARG_CMDS or cmd in _REF_CMDS:
            if cmd in {"left", "right"}:
                self._skip_ws()
                self._consume_leading_char(".")
            elif cmd in _STRIP_1ARG_CMDS or cmd in _REF_CMDS:
                if cmd in _STRIP_1ARG_CMDS:
                    self._parse_optional_bracket()
                self._parse_single_arg()
            return None
        if cmd in _SPACE_CMDS:
            return TextNode(_SPACE_CMDS[cmd])
        structured = self._parse_structured_cmd(cmd)
        if structured is not None:
            return structured
        if cmd == "not":
            return self._parse_not_cmd()
        if cmd in TEX_SYMBOLS:
            return SymNode(cmd)
        nxt = self._peek()
        return (
            self._parse_single_arg()
            if nxt is not None and nxt.kind == "brace" and nxt.val == "{"
            else None
        )

    def _parse_env(self, env_name: str) -> MathNode:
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
                self._parse_optional_bracket()
                rows.append(tuple(cur_row))
                cur_row = []
                continue
            if t.kind == "cmd" and t.val == "end":
                self.pos += 1
                self._parse_arg_text()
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


def _render_stack_unicode(node: StackNode) -> str:
    main = render_node_unicode(node.main).strip()
    over = render_node_unicode(node.over).strip() if node.over else ""
    under = render_node_unicode(node.under).strip() if node.under else ""
    if node.cmd in {"xrightarrow", "xleftarrow", "xRightarrow", "xLeftarrow"}:
        lbl = over or under
        return f" —[{lbl}]→ " if lbl and "right" in node.cmd.lower() else f" {main} "
    if over and under:
        return f"{main}({over}/{under})"
    if over:
        return f"{main}({over})"
    return f"{main}_{under}" if under else main


def _render_env_unicode(node: EnvNode) -> str:
    sep = "  " if node.name == "cases" else " , "
    row_strs = [
        sep.join(
            c
            for cell in row
            if (c := "".join(render_node_unicode(n) for n in cell).strip())
        )
        for row in node.rows
    ]
    non_empty = [r for r in row_strs if r]
    if node.name == "cases":
        return "{ " + " ; ".join(non_empty) + " }"
    if node.name in {"pmatrix", "bmatrix", "vmatrix", "matrix"}:
        return "[" + " ; ".join(non_empty) + "]"
    return "\n".join(non_empty)


def _render_frac_unicode(node: FracNode) -> str:
    num = render_node_unicode(node.num).strip()
    den = render_node_unicode(node.den).strip()
    if node.is_binom:
        return f"C({num}, {den})"
    if _needs_parens_in_frac(node.num, num):
        num = f"({num})"
    if _needs_parens_in_frac(node.den, den):
        den = f"({den})"
    return f"{num}/{den}"


def _render_compound_unicode(node: MathNode) -> str:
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
        return _render_frac_unicode(node)
    if isinstance(node, SqrtNode):
        rad = render_node_unicode(node.radicand).strip()
        rad_fmt = rad if len(rad) == 1 else f"({rad})"
        idx = (
            _convert_script(render_node_unicode(node.index), SUP_CHARS, "^")
            if node.index is not None
            else ""
        )
        return f"{idx}√{rad_fmt}"
    if isinstance(node, StackNode):
        return _render_stack_unicode(node)
    return _render_env_unicode(node) if isinstance(node, EnvNode) else ""


def render_node_unicode(node: MathNode) -> str:
    if isinstance(node, TextNode):
        return node.text.replace("~", " ")
    if isinstance(node, SymNode):
        return TEX_SYMBOLS.get(node.cmd, "")
    if isinstance(node, GroupNode):
        return "".join(render_node_unicode(c) for c in node.children)
    if isinstance(node, StyleNode):
        return _apply_style(node.style, render_node_unicode(node.content))
    if isinstance(node, AccentNode):
        return _apply_accent(node.accent, render_node_unicode(node.content))
    return _render_compound_unicode(node)


_BIN_REL_SYMS: frozenset[str] = frozenset(
    _words(
        """
        ± × ÷ ← → ↔ ↞ ↠ ↦ ↩ ↪ ⇐ ⇒ ⇔ ∈ ∉ ∋ ∓ ∖ ∣ ∤ ∧ ∨ ∩ ∪ ∼ ≃ ≅ ≈ ≔ ≕ ≠ ≡ ≤ ≥ ≺ ≻
        ⊂ ⊃ ⊆ ⊇ ⊈ ⊊ ⊋ ⊕ ⊖ ⊗ ⊙ ⊢ ⊨ ⊬ ⊭ ⟵ ⟶ ⟷ ⟸ ⟹ ⟺ ⟼ ⩽ ⩾ ⪯ ⪰
        """
    )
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
    s = _ESCAPED_MATH_DELIM_RE.sub(r"\\\1", text)
    s = re.sub(r"(?m)(?<!\\)%[^\n]*", "", s)

    out: list[str] = []
    last = 0
    for m in _MATH_SPAN_RE.finditer(s):
        out.append(_render_bare_tex_chunk(s[last : m.start()]))
        inner = m.group(1) or m.group(2) or m.group(3) or m.group(4) or ""
        out.append(render_ast_unicode(parse_tex_math(inner)))
        last = m.end()
    out.append(_render_bare_tex_chunk(s[last:]))
    s = "".join(out)

    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return escape_discord_math_md(s.strip())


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


_TYPST_SYMS: dict[str, str] = {
    **_pairs(
        r"""
        alpha|alpha beta|beta gamma|gamma delta|delta epsilon|epsilon
        varepsilon|epsilon.alt zeta|zeta eta|eta theta|theta vartheta|theta.alt
        iota|iota kappa|kappa lambda|lambda mu|mu nu|nu xi|xi pi|pi rho|rho
        sigma|sigma tau|tau upsilon|upsilon phi|phi varphi|phi.alt chi|chi psi|psi
        omega|omega Gamma|Gamma Delta|Delta Theta|Theta Lambda|Lambda Xi|Xi Pi|Pi
        Sigma|Sigma Upsilon|Upsilon Phi|Phi Psi|Psi Omega|Omega to|arrow.r
        rightarrow|arrow.r longrightarrow|arrow.r.long leftarrow|arrow.l
        leftrightarrow|arrow.l.r mapsto|arrow.r.bar longmapsto|arrow.r.long.bar
        Rightarrow|arrow.r.double implies|arrow.r.double Leftarrow|arrow.l.double
        Leftrightarrow|arrow.l.r.double iff|arrow.l.r.double
        hookrightarrow|arrow.r.hook twoheadrightarrow|arrow.r.twohead
        surjto|arrow.r.twohead injto|arrow.r.hook in|in notin|in.not subset|subset
        subseteq|subset.eq supset|supset supseteq|supset.eq cup|union cap|sect
        bigcup|union.big bigcap|sect.big setminus|without emptyset|emptyset
        varnothing|emptyset forall|forall lforall|forall exists|exists
        lexists|exists neg|not lnot|not land|and wedge|and lor|or vee|or top|top
        bot|bot vdash|tack.r proves|tack.r models|models entails|models le|<=
        leq|<= leqslant|<= ge|>= geq|>= geqslant|>= ne|!= neq|!= equiv|equiv
        approx|approx cong|tilde.equiv simeq|tilde.eq sim|tilde.op times|times
        otimes|times.circle oplus|plus.circle cdot|dot.op cdots|dots.c
        ldots|dots.h dots|dots.h pm|plus.minus mp|minus.plus circ|circle.tiny
        bullet|bullet sum|sum prod|product coprod|product.co int|integral
        iint|integral.double oint|integral.cont partial|diff nabla|nabla
        infty|infinity langle|angle.l rangle|angle.r lceil|ceil.l rceil|ceil.r
        lfloor|floor.l rfloor|floor.r QQ|bb(Q) ZZ|bb(Z) RR|bb(R) CC|bb(C) NN|bb(N)
        FF|bb(F) PP|bb(P) AA|bb(A) OO|cal(O) UU|cal(U)
        """,
        "|",
    ),
    "mid": "mid(|)",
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


_TYPST_ACCENT_MAP: dict[str, str] = _pairs(
    "bar:macron overline:overline ol:overline hat:hat widehat:hat wh:hat "
    "tilde:tilde widetilde:tilde wt:tilde vec:arrow dot:dot ddot:dot.double "
    "underline:underline"
)


def _render_sym_typst(cmd: str) -> str:
    if cmd in _TYPST_SYMS:
        return f" {_TYPST_SYMS[cmd]} "
    if cmd in TEX_SYMBOLS:
        val = TEX_SYMBOLS[cmd]
        if val.isalpha() and len(val) > 1:
            return f' op("{_typst_escape_str(val)}") '
        return f' "{_typst_escape_str(val)}" '
    return f' op("{_typst_escape_str(cmd)}") '


_TYPST_PLAIN_STYLE: dict[str, str] = {
    "mathbb": "bb",
    "mathcal": "cal",
    "mathscr": "cal",
    "mathfrak": "frak",
}


def _render_style_typst(node: StyleNode) -> str:
    plain = _flatten_plain(node.content).strip()
    if node.style in _TYPST_PLAIN_STYLE:
        return f"{_TYPST_PLAIN_STYLE[node.style]}({plain})"
    if node.style in {"mathbf", "boldsymbol", "bm"}:
        return f"bold({_render_node_typst(node.content).strip()})"
    if node.style == "operatorname":
        return f'op("{_typst_escape_str(plain)}")'
    if node.style in {"text", "textrm", "textit", "textbf", "mbox", "hbox"}:
        return f'"{_typst_escape_str(plain)}"'
    return _render_node_typst(node.content).strip()


def _render_env_typst(node: EnvNode) -> str:
    row_strs = [
        ", ".join("".join(_render_node_typst(c) for c in cell).strip() for cell in row)
        for row in node.rows
    ]
    non_empty = [r for r in row_strs if r]
    body = "; ".join(non_empty)
    delims = {"pmatrix": "(", "bmatrix": "[", "vmatrix": "|"}
    if node.name == "cases":
        return f"cases({body})"
    if node.name in delims:
        return f'mat(delim: "{delims[node.name]}", {body})'
    if node.name in {"matrix", "array"}:
        return f"mat({body})"
    return " \\\n ".join(r.replace(", ", " & ") for r in non_empty)


def _render_compound_typst(node: MathNode) -> str:
    if isinstance(node, ScriptNode):
        base = _render_node_typst(node.base).strip()
        sub = f"_({_render_node_typst(node.sub).strip()})" if node.sub else ""
        sup = f"^({_render_node_typst(node.sup).strip()})" if node.sup else ""
        return f"({base}){sub}{sup}" if " " in base else f"{base}{sub}{sup}"
    if isinstance(node, FracNode):
        num = _render_node_typst(node.num).strip()
        den = _render_node_typst(node.den).strip()
        return f"binom({num}, {den})" if node.is_binom else f"({num})/({den})"
    if isinstance(node, SqrtNode):
        rad = _render_node_typst(node.radicand).strip()
        return (
            f"root({_render_node_typst(node.index).strip()}, {rad})"
            if node.index is not None
            else f"sqrt({rad})"
        )
    if isinstance(node, StackNode):
        main = _render_node_typst(node.main).strip()
        over = _render_node_typst(node.over).strip() if node.over else ""
        under = _render_node_typst(node.under).strip() if node.under else ""
        return (
            f"limits({main})^({over})"
            if over
            else (f"limits({main})_({under})" if under else main)
        )
    return _render_env_typst(node) if isinstance(node, EnvNode) else ""


def _render_node_typst(node: MathNode) -> str:
    if isinstance(node, TextNode):
        return _typst_fix_text(node.text)
    if isinstance(node, SymNode):
        return _render_sym_typst(node.cmd)
    if isinstance(node, GroupNode):
        return "".join(_render_node_typst(c) for c in node.children)
    if isinstance(node, StyleNode):
        return _render_style_typst(node)
    if isinstance(node, AccentNode):
        inner = _render_node_typst(node.content).strip()
        fn = _TYPST_ACCENT_MAP.get(node.accent)
        return f"{fn}({inner})" if fn else inner
    return _render_compound_typst(node)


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
_TYPST_ENV_LOCK = asyncio.Lock()


def _typst_env_is_live(cached: tuple[str, str]) -> bool:
    tb, fd = cached
    if not tb or not os.access(tb, os.X_OK):
        return False
    return not (fd and not Path(fd).is_dir())


def invalidate_typst_env_cache() -> None:
    global _TYPST_ENV_CACHE
    _TYPST_ENV_CACHE = None


async def _resolve_typst_env(*, force: bool = False) -> tuple[str | None, str | None]:
    """Resolve `(typst_bin, font_dir)` from PATH/env or Nix flake devShell."""
    global _TYPST_ENV_CACHE
    if (
        not force
        and _TYPST_ENV_CACHE is not None
        and _typst_env_is_live(_TYPST_ENV_CACHE)
    ):
        tb, fd = _TYPST_ENV_CACHE
        return (tb or None), (fd or None)

    async with _TYPST_ENV_LOCK:
        if (
            not force
            and _TYPST_ENV_CACHE is not None
            and _typst_env_is_live(_TYPST_ENV_CACHE)
        ):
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
            for extra, probe_timeout in ((("--offline",), 20.0), ((), 120.0)):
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
                    out, _ = await communicate_cancel_safe(
                        proc, timeout_s=probe_timeout
                    )
                    lines = out.decode("utf-8", "replace").splitlines()
                    cand_bin = lines[0].strip() if len(lines) > 0 else ""
                    cand_fonts = lines[1].strip() if len(lines) > 1 else ""
                    if (
                        proc.returncode == 0
                        and cand_bin
                        and os.access(cand_bin, os.X_OK)
                    ):
                        fdir = (
                            cand_fonts
                            if cand_fonts and Path(cand_fonts).is_dir()
                            else ""
                        )
                        _TYPST_ENV_CACHE = (cand_bin, fdir)
                        return cand_bin, (fdir or None)
                except (OSError, TimeoutError):
                    continue

        if found_bin and os.access(found_bin, os.X_OK):
            _TYPST_ENV_CACHE = (found_bin, "")
            return found_bin, None
        _TYPST_ENV_CACHE = None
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


def _read_cached_png(cache_path: Path | None) -> bytes | None:
    if cache_path is None or not cache_path.is_file():
        return None
    try:
        data = cache_path.read_bytes()
    except OSError:
        return None
    return data if data.startswith(b"\x89PNG\r\n\x1a\n") else None


def _write_cached_png(
    cache_dir: Path | None, cache_path: Path | None, png_bytes: bytes
) -> None:
    if cache_dir is None or cache_path is None:
        return
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(png_bytes)
    except OSError:
        pass


async def _exec_typst_once(
    typst_bin: str,
    font_dir: str | None,
    tmp: str,
    src_path: Path,
    out_path: Path,
    timeout_s: float,
) -> tuple[asyncio.subprocess.Process, bytes]:
    cmd = [typst_bin, "compile", "--format", "png", "--ppi", "288"]
    if font_dir:
        cmd.extend(["--ignore-system-fonts", "--font-path", font_dir])
    cmd.extend(["--root", tmp, str(src_path), str(out_path)])
    gov = default_governor()
    async with gov.gate_current("math_compiler", feature="search.typst"):
        with gov.spans.span("search.typst", "compute", priority=current_priority()):
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
            _, stderr = await communicate_cancel_safe(proc, timeout_s=timeout_s)
    return proc, stderr


async def _run_typst_compile(
    typst_bin: str,
    font_dir: str | None,
    tmp: str,
    src_path: Path,
    out_path: Path,
    *,
    timeout_s: float,
    raise_on_error: bool,
) -> tuple[asyncio.subprocess.Process | None, bytes]:
    for attempt in range(2):
        try:
            return await _exec_typst_once(
                typst_bin, font_dir, tmp, src_path, out_path, timeout_s
            )
        except TimeoutError as exc:
            if raise_on_error:
                raise MathRenderError(
                    f"Typst render timed out (>{timeout_s:.1f}s limit)."
                ) from exc
            return None, b""
        except FileNotFoundError as exc:
            invalidate_typst_env_cache()
            if attempt == 0:
                resolved_bin, font_dir = await _resolve_typst_env(force=True)
                if resolved_bin:
                    typst_bin = resolved_bin
                    continue
            if raise_on_error:
                raise MathRenderError(f"Typst failed to launch: {exc}") from exc
            return None, b""
        except OSError as exc:
            if raise_on_error:
                raise MathRenderError(f"Typst failed to launch: {exc}") from exc
            return None, b""
    return None, b""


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

    digest = hashlib.sha256(
        f"{STYLE_VERSION}:{font_dir or ''}:{doc}".encode()
    ).hexdigest()
    cache_path = (cache_dir / f"{digest}.png") if cache_dir is not None else None
    cached = _read_cached_png(cache_path)
    if cached is not None:
        return cached

    with tempfile.TemporaryDirectory(prefix="capy-typst-") as tmp:
        src_path = Path(tmp) / "math.typ"
        out_path = Path(tmp) / "math.png"
        src_path.write_text(doc, encoding="utf-8")
        proc, stderr = await _run_typst_compile(
            typst_bin,
            font_dir,
            tmp,
            src_path,
            out_path,
            timeout_s=timeout_s,
            raise_on_error=raise_on_error,
        )
        if proc is None or proc.returncode != 0 or not out_path.is_file():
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
        _write_cached_png(cache_dir, cache_path, png_bytes)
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
