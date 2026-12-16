"""Counterexample Forge & Repair Mode powered by a pi-Base Horn-clause engine."""
# ruff: noqa: RUF001

from __future__ import annotations

import random
from dataclasses import dataclass

from friendbot.mathgames_types import (
    CHOICE_KEYS,
    ChoiceKey,
    ChoiceOption,
    MathRound,
    ProbeSpec,
)

# ── Properties (modeled on pi-Base) ─────────────────────────────────────────

PROPERTIES: dict[str, str] = {
    "T0": "T0 (Kolmogorov)",
    "T1": "T1",
    "T2": "Hausdorff (T2)",
    "Reg": "Regular",
    "T3": "T3 (Regular + T1)",
    "CReg": "Completely regular",
    "T35": "Tychonoff (T3.5)",
    "Norm": "Normal",
    "T4": "T4 (Normal + T1)",
    "Comp": "Compact",
    "CComp": "Countably compact",
    "SComp": "Sequentially compact",
    "LComp": "Locally compact",
    "Lind": "Lindelöf",
    "Para": "Paracompact",
    "Conn": "Connected",
    "PConn": "Path-connected",
    "LConn": "Locally connected",
    "TDis": "Totally disconnected",
    "Sep": "Separable",
    "C1": "First-countable",
    "C2": "Second-countable",
    "Metr": "Metrisable",
    "Baire": "Baire",
    "ZDim": "Zero-dimensional",
    "Hyper": "Hyperconnected",
    "Fin": "Finite",
    "Disc": "Discrete",
}

SHORT_PROP: dict[str, str] = {
    "T0": "T0",
    "T1": "T1",
    "T2": "Hausdorff",
    "Reg": "Regular",
    "T3": "T3",
    "CReg": "Completely regular",
    "T35": "Tychonoff",
    "Norm": "Normal",
    "T4": "T4",
    "Comp": "Compact",
    "CComp": "Countably compact",
    "SComp": "Sequentially compact",
    "LComp": "Locally compact",
    "Lind": "Lindelöf",
    "Para": "Paracompact",
    "Conn": "Connected",
    "PConn": "Path-connected",
    "LConn": "Locally connected",
    "TDis": "Totally disconnected",
    "Sep": "Separable",
    "C1": "First-countable",
    "C2": "Second-countable",
    "Metr": "Metrisable",
    "Baire": "Baire",
    "ZDim": "Zero-dimensional",
    "Hyper": "Hyperconnected",
    "Fin": "Finite",
    "Disc": "Discrete",
}


@dataclass(frozen=True, slots=True)
class Theorem:
    tid: str
    premises: tuple[str, ...]
    conclusion: str  # property ID, or "!PROP" for negation
    note: str


# Every space in the corpus has cardinality >= 2, so discrete/totally-disconnected
# spaces are never connected, and hyperconnected spaces are never Hausdorff.
THEOREMS: tuple[Theorem, ...] = (
    Theorem("T01", ("T4",), "T35", "T4 implies Tychonoff (Urysohn's lemma)"),
    Theorem("T02", ("T35",), "T3", "Tychonoff implies T3"),
    Theorem("T03", ("T3",), "T2", "T3 implies Hausdorff"),
    Theorem("T04", ("T2",), "T1", "Hausdorff implies T1"),
    Theorem("T05", ("T1",), "T0", "T1 implies T0"),
    Theorem("T06", ("T4",), "Norm", "T4 implies Normal"),
    Theorem("T07", ("T35",), "CReg", "Tychonoff implies Completely regular"),
    Theorem("T08", ("T3",), "Reg", "T3 implies Regular"),
    Theorem("T09", ("Norm", "T1"), "T4", "Normal + T1 defines T4"),
    Theorem("T10", ("CReg", "T1"), "T35", "Completely regular + T1 defines Tychonoff"),
    Theorem("T11", ("Reg", "T1"), "T3", "Regular + T1 defines T3"),
    Theorem("T12", ("CReg",), "Reg", "Completely regular implies Regular"),
    Theorem("T13", ("Disc",), "Metr", "Discrete spaces are metrisable"),
    Theorem("T14", ("Disc",), "ZDim", "Discrete spaces are zero-dimensional"),
    Theorem("T15", ("Disc",), "LComp", "Discrete spaces are locally compact"),
    Theorem("T16", ("Disc",), "LConn", "Discrete spaces are locally connected"),
    Theorem("T17", ("Metr",), "Para", "Metrisable spaces are paracompact (Stone)"),
    Theorem("T18", ("Metr",), "T4", "Metrisable spaces are T4"),
    Theorem("T19", ("Metr",), "C1", "Metrisable spaces are first-countable"),
    Theorem("T20", ("C2",), "C1", "Second-countable implies first-countable"),
    Theorem("T21", ("C2",), "Sep", "Second-countable implies separable"),
    Theorem("T22", ("C2",), "Lind", "Second-countable implies Lindelöf"),
    Theorem(
        "T23",
        ("C2", "T3"),
        "Metr",
        "Second-countable + T3 implies metrisable (Urysohn)",
    ),
    Theorem(
        "T24",
        ("Metr", "Sep"),
        "C2",
        "Separable metrisable spaces are second-countable",
    ),
    Theorem(
        "T25",
        ("Metr", "Lind"),
        "C2",
        "Lindelöf metrisable spaces are second-countable",
    ),
    Theorem("T26", ("Para", "T2"), "T4", "Paracompact Hausdorff spaces are T4"),
    Theorem("T27", ("Lind", "T3"), "Para", "Lindelöf T3 spaces are paracompact"),
    Theorem("T28", ("Fin",), "Comp", "Finite spaces are compact"),
    Theorem("T29", ("Fin", "T1"), "Disc", "Finite T1 spaces are discrete"),
    Theorem("T30", ("Comp", "Disc"), "Fin", "Compact discrete spaces are finite"),
    Theorem("T31", ("Comp",), "CComp", "Compact implies countably compact"),
    Theorem("T32", ("Comp",), "Lind", "Compact implies Lindelöf"),
    Theorem("T33", ("Comp",), "LComp", "Compact implies locally compact"),
    Theorem("T34", ("Comp",), "Para", "Compact implies paracompact"),
    Theorem("T35", ("Comp", "T2"), "T4", "Compact Hausdorff spaces are T4"),
    Theorem("T36", ("Comp", "T2"), "Baire", "Compact Hausdorff spaces are Baire"),
    Theorem(
        "T37",
        ("LComp", "T2"),
        "T35",
        "Locally compact Hausdorff spaces are Tychonoff",
    ),
    Theorem(
        "T38", ("LComp", "T2"), "Baire", "Locally compact Hausdorff spaces are Baire"
    ),
    Theorem(
        "T39",
        ("CComp", "Lind"),
        "Comp",
        "Countably compact + Lindelöf implies compact",
    ),
    Theorem(
        "T40",
        ("C1", "CComp"),
        "SComp",
        "First-countable + countably compact implies sequentially compact",
    ),
    Theorem(
        "T41", ("SComp",), "CComp", "Sequentially compact implies countably compact"
    ),
    Theorem(
        "T42",
        ("Metr", "CComp"),
        "Comp",
        "Countably compact metrisable spaces are compact",
    ),
    Theorem(
        "T43",
        ("Metr", "SComp"),
        "Comp",
        "Sequentially compact metrisable spaces are compact",
    ),
    Theorem(
        "T44",
        ("Metr", "Comp"),
        "SComp",
        "Compact metrisable spaces are sequentially compact",
    ),
    Theorem("T45", ("PConn",), "Conn", "Path-connected implies connected"),
    Theorem("T46", ("Hyper",), "Conn", "Hyperconnected implies connected"),
    Theorem(
        "T47",
        ("ZDim", "T0"),
        "TDis",
        "Zero-dimensional T0 spaces are totally disconnected",
    ),
    Theorem(
        "T48",
        ("Conn",),
        "!TDis",
        "Non-trivial connected spaces aren't totally disconnected",
    ),
    Theorem(
        "T49",
        ("TDis",),
        "!Conn",
        "Totally disconnected spaces (|X|≥2) aren't connected",
    ),
    Theorem(
        "T50", ("Hyper",), "!T2", "Non-trivial hyperconnected spaces aren't Hausdorff"
    ),
    Theorem(
        "T51", ("T2",), "!Hyper", "Non-trivial Hausdorff spaces aren't hyperconnected"
    ),
    Theorem("T52", ("Disc",), "!Conn", "Non-trivial discrete spaces aren't connected"),
    Theorem("T53", ("Fin",), "C2", "Finite spaces are second-countable"),
    Theorem("T54", ("Fin",), "SComp", "Finite spaces are sequentially compact"),
)


@dataclass(frozen=True, slots=True)
class RawSpace:
    sid: str
    name: str
    short: str
    fame: int  # 1 = textbook staple, 2 = classic counterexample, 3 = subtle gem
    blurb: str
    true_props: tuple[str, ...]
    false_props: tuple[str, ...]


RAW_SPACES: tuple[RawSpace, ...] = (
    RawSpace(
        "S01",
        "Real line ℝ",
        "Real line ℝ",
        1,
        "Standard Euclidean topology on ℝ.",
        ("Metr", "C2", "LComp", "PConn", "LConn", "Baire"),
        ("Comp", "CComp", "SComp", "Fin", "Disc", "ZDim", "TDis", "Hyper"),
    ),
    RawSpace(
        "S02",
        "Closed interval [0, 1]",
        "[0, 1]",
        1,
        "Compact Euclidean unit interval.",
        ("Comp", "Metr", "C2", "PConn", "LConn"),
        ("Fin", "Disc", "ZDim", "TDis", "Hyper"),
    ),
    RawSpace(
        "S03",
        "Rationals ℚ",
        "Rationals ℚ",
        1,
        "Subspace topology on ℚ ⊂ ℝ.",
        ("Metr", "C2", "ZDim"),
        ("LComp", "Comp", "CComp", "SComp", "Baire", "Conn", "LConn", "Fin", "Disc"),
    ),
    RawSpace(
        "S04",
        "Irrationals ℝ \\ ℚ",
        "Irrationals ℝ\\ℚ",
        2,
        "Completely metrisable zero-dimensional Baire space.",
        ("Metr", "C2", "ZDim", "Baire"),
        ("LComp", "Comp", "CComp", "SComp", "Conn", "LConn", "Fin", "Disc"),
    ),
    RawSpace(
        "S05",
        "Cantor set",
        "Cantor set",
        1,
        "Compact perfect totally disconnected subspace of [0, 1].",
        ("Comp", "Metr", "C2", "ZDim"),
        ("Conn", "LConn", "Fin", "Disc"),
    ),
    RawSpace(
        "S06",
        "Sorgenfrey line ℝ_ℓ",
        "Sorgenfrey line",
        2,
        "Half-open intervals [a, b) on ℝ.",
        ("T4", "Lind", "Sep", "C1", "ZDim", "Baire"),
        (
            "C2",
            "Metr",
            "LComp",
            "Comp",
            "CComp",
            "SComp",
            "Conn",
            "LConn",
            "Fin",
            "Disc",
        ),
    ),
    RawSpace(
        "S07",
        "Sorgenfrey plane ℝ_ℓ²",
        "Sorgenfrey plane",
        2,
        "Product of two Sorgenfrey lines; fails normality.",
        ("T35", "Sep", "C1", "ZDim", "Baire"),
        (
            "Norm",
            "T4",
            "Para",
            "Lind",
            "C2",
            "Metr",
            "LComp",
            "Comp",
            "CComp",
            "SComp",
            "Conn",
            "LConn",
            "Fin",
            "Disc",
        ),
    ),
    RawSpace(
        "S08",
        "Niemytzki (Moore) plane",
        "Moore plane",
        2,
        "Upper half-plane with tangent-disc neighbourhoods on the x-axis.",
        ("T35", "Sep", "C1", "PConn", "LConn", "Baire"),
        (
            "Norm",
            "T4",
            "Para",
            "Lind",
            "C2",
            "Metr",
            "LComp",
            "Comp",
            "CComp",
            "SComp",
            "ZDim",
            "TDis",
            "Fin",
            "Disc",
        ),
    ),
    RawSpace(
        "S09",
        "Open long ray",
        "Open long ray",
        2,
        "Lexicographic product ω₁ × [0, 1); countably compact but non-compact.",
        ("T4", "LComp", "CComp", "SComp", "C1", "PConn", "LConn"),
        ("Comp", "Lind", "Para", "Sep", "C2", "Metr", "Fin", "Disc", "ZDim", "TDis"),
    ),
    RawSpace(
        "S10",
        "Closed long ray",
        "Closed long ray",
        3,
        "Open long ray plus top point ω₁; compact connected, not path-connected.",
        ("Comp", "T4", "Conn", "LConn"),
        ("PConn", "C1", "Sep", "C2", "Metr", "Fin", "Disc", "ZDim", "TDis"),
    ),
    RawSpace(
        "S11",
        "Closed topologist's sine curve",
        "Topologist's sine",
        1,
        "Closure of {(x, sin(1/x)) : x ∈ (0, 1]} in ℝ².",
        ("Comp", "Metr", "C2", "Conn"),
        ("PConn", "LConn", "Fin", "Disc", "ZDim", "TDis"),
    ),
    RawSpace(
        "S12",
        "Comb space",
        "Comb space",
        2,
        "Path-connected compact metric subspace that is not locally connected.",
        ("Comp", "Metr", "C2", "PConn"),
        ("LConn", "Fin", "Disc", "ZDim", "TDis"),
    ),
    RawSpace(
        "S13",
        "Deleted comb space",
        "Deleted comb",
        3,
        "Connected metric space that is neither path-connected nor locally connected.",
        ("Metr", "C2", "Conn"),
        ("PConn", "LConn", "Comp", "CComp", "SComp", "LComp", "Fin", "Disc", "ZDim"),
    ),
    RawSpace(
        "S14",
        "Cofinite topology on ℝ",
        "Cofinite ℝ",
        1,
        "Non-empty open sets have finite complements in ℝ.",
        ("T1", "Comp", "SComp", "Hyper", "Sep", "LConn"),
        ("T2", "Reg", "Norm", "C1", "C2", "Metr", "Fin", "Disc", "ZDim", "TDis"),
    ),
    RawSpace(
        "S15",
        "Cocountable topology on ℝ",
        "Cocountable ℝ",
        2,
        "Non-empty open sets have countable complements in ℝ.",
        ("T1", "Lind", "Hyper", "Baire", "LConn"),
        (
            "T2",
            "Reg",
            "Norm",
            "Comp",
            "CComp",
            "SComp",
            "LComp",
            "Sep",
            "C1",
            "C2",
            "Metr",
            "Fin",
            "Disc",
            "ZDim",
            "TDis",
        ),
    ),
    RawSpace(
        "S16",
        "Sierpiński space",
        "Sierpiński space",
        1,
        "Two points {0, 1} with open sets ∅, {1}, {0, 1}.",
        ("Fin", "T0", "PConn", "LConn", "Hyper", "Norm", "Baire"),
        ("T1", "T2", "Reg", "CReg", "Metr", "Disc", "ZDim", "TDis"),
    ),
    RawSpace(
        "S17",
        "Indiscrete 2-point space",
        "Indiscrete {0,1}",
        1,
        "Two points with only ∅ and X open.",
        ("Fin", "PConn", "LConn", "Hyper", "CReg", "Norm", "ZDim", "Baire"),
        ("T0", "T1", "T2", "Disc", "Metr", "TDis"),
    ),
    RawSpace(
        "S18",
        "Discrete ℕ",
        "Discrete ℕ",
        1,
        "Countable infinite discrete space.",
        ("Disc", "C2", "Baire"),
        ("Comp", "CComp", "SComp", "Fin", "Conn", "PConn", "Hyper"),
    ),
    RawSpace(
        "S19",
        "Discrete ℝ",
        "Discrete ℝ",
        1,
        "Uncountable discrete space.",
        ("Disc", "Baire"),
        (
            "Sep",
            "Lind",
            "C2",
            "Comp",
            "CComp",
            "SComp",
            "Fin",
            "Conn",
            "PConn",
            "Hyper",
        ),
    ),
    RawSpace(
        "S20",
        "One-point compactification ℕ*",
        "ℕ* (convergent seq)",
        2,
        "Convergent sequence with limit point ∞.",
        ("Comp", "Metr", "C2", "ZDim"),
        ("Fin", "Disc", "Conn", "LConn"),
    ),
    RawSpace(
        "S21",
        "Arens–Fort space",
        "Arens–Fort space",
        3,
        "Countable T4 zero-dimensional space failing first-countability at (0, 0).",
        ("T4", "Lind", "Sep", "ZDim", "Baire"),
        (
            "C1",
            "C2",
            "Metr",
            "LComp",
            "Comp",
            "CComp",
            "SComp",
            "Conn",
            "LConn",
            "Fin",
            "Disc",
        ),
    ),
    RawSpace(
        "S22",
        "Line with two origins",
        "Line w/ 2 origins",
        2,
        "Locally Euclidean T1 manifold that fails Hausdorff.",
        ("T1", "LComp", "C2", "PConn", "LConn", "Baire"),
        (
            "T2",
            "Reg",
            "Norm",
            "Comp",
            "CComp",
            "SComp",
            "Metr",
            "Fin",
            "Disc",
            "Hyper",
            "ZDim",
        ),
    ),
    RawSpace(
        "S23",
        "Ordinal space [0, ω₁)",
        "Ordinal [0, ω₁)",
        2,
        "First uncountable ordinal with the order topology.",
        ("T4", "LComp", "CComp", "SComp", "C1", "ZDim"),
        ("Comp", "Lind", "Para", "Sep", "C2", "Metr", "Conn", "LConn", "Fin", "Disc"),
    ),
    RawSpace(
        "S24",
        "Closed ordinal [0, ω₁]",
        "Ordinal [0, ω₁]",
        3,
        "Compact order topology; sequentially compact yet not first-countable.",
        ("Comp", "T4", "SComp", "ZDim"),
        ("C1", "Sep", "C2", "Metr", "Conn", "LConn", "Fin", "Disc"),
    ),
    RawSpace(
        "S25",
        "Lexicographic square [0, 1]²_lex",
        "Lex square",
        3,
        (
            "Compact first-countable connected space that is neither separable nor "
            "path-connected."
        ),
        ("Comp", "T4", "C1", "Conn", "LConn"),
        ("PConn", "Sep", "C2", "Metr", "ZDim", "TDis", "Fin", "Disc"),
    ),
    RawSpace(
        "S26",
        "Uncountable cube [0, 1]^ℝ",
        "Cube [0, 1]^ℝ",
        3,
        (
            "Compact Hausdorff and separable, yet neither first-countable nor "
            "sequentially compact."
        ),
        ("Comp", "T4", "Sep", "PConn", "LConn"),
        ("C1", "C2", "Metr", "SComp", "ZDim", "TDis", "Fin", "Disc"),
    ),
    RawSpace(
        "S27",
        "K-topology on ℝ (ℝ_K)",
        "K-topology ℝ_K",
        3,
        "Refines ℝ by removing K = {1/n}; Hausdorff and connected, not regular.",
        ("T2", "C2", "Conn", "Baire"),
        (
            "Reg",
            "T3",
            "CReg",
            "T35",
            "Norm",
            "T4",
            "Para",
            "LComp",
            "Comp",
            "CComp",
            "SComp",
            "Metr",
            "PConn",
            "Fin",
            "Disc",
            "ZDim",
        ),
    ),
    RawSpace(
        "S28",
        "Particular point topology on ℕ",
        "Particular pt ℕ",
        2,
        "Non-empty open sets must contain 0.",
        ("T0", "LComp", "C2", "PConn", "LConn", "Hyper", "Baire"),
        (
            "T1",
            "T2",
            "Reg",
            "Norm",
            "Comp",
            "CComp",
            "SComp",
            "Metr",
            "Fin",
            "Disc",
            "ZDim",
        ),
    ),
    RawSpace(
        "S29",
        "Excluded point topology on ℕ",
        "Excluded pt ℕ",
        2,
        "Proper open sets must omit 0; compact T0, not hyperconnected.",
        ("T0", "Comp", "SComp", "C2", "PConn", "LConn", "Norm", "Baire"),
        ("T1", "T2", "Reg", "Hyper", "Metr", "Fin", "Disc", "ZDim"),
    ),
    RawSpace(
        "S30",
        "Fortissimo space on ℝ",
        "Fortissimo ℝ",
        3,
        "Uncountable Lindelöf T4 space that is neither separable nor first-countable.",
        ("T4", "Lind", "ZDim", "Baire"),
        (
            "Sep",
            "C1",
            "C2",
            "Metr",
            "LComp",
            "Comp",
            "CComp",
            "SComp",
            "Conn",
            "LConn",
            "Fin",
            "Disc",
        ),
    ),
    RawSpace(
        "S31",
        "Discrete 2-point space {0, 1}",
        "Discrete {0, 1}",
        1,
        "Smallest Hausdorff disconnected space.",
        ("Fin", "Disc", "Baire"),
        ("Conn", "PConn", "Hyper"),
    ),
)


@dataclass(frozen=True, slots=True)
class ClosedSpace:
    raw: RawSpace
    traits: dict[str, bool]  # Only known True/False properties
    provenance: dict[str, str]  # prop -> "explicit" or "Txx: ..."


class TopoKnowledgeBase:
    """Horn-clause deductive closure & consistency engine over the topology corpus."""

    def __init__(self) -> None:
        self.spaces: dict[str, ClosedSpace] = {}
        self.contradictions: list[str] = []
        self._build_closure()

    def _build_closure(self) -> None:
        for sp in RAW_SPACES:
            traits: dict[str, bool] = {}
            prov: dict[str, str] = {}
            for p in sp.true_props:
                traits[p] = True
                prov[p] = "explicit"
            for p in sp.false_props:
                if traits.get(p) is True:
                    self.contradictions.append(f"{sp.sid}: explicit conflict on {p}")
                traits[p] = False
                prov[p] = "explicit"

            changed = True
            while changed:
                changed = False
                for th in THEOREMS:
                    # Forward application: all premises True -> conclusion holds
                    if all(traits.get(p) is True for p in th.premises):
                        concl_val = not th.conclusion.startswith("!")
                        concl_prop = th.conclusion.lstrip("!")
                        existing = traits.get(concl_prop)
                        if existing is None:
                            traits[concl_prop] = concl_val
                            prov[concl_prop] = f"{th.tid} ({th.note})"
                            changed = True
                        elif existing != concl_val:
                            self.contradictions.append(
                                f"{sp.sid}: {th.tid} deduces {concl_prop}={concl_val} "
                                f"but already {existing} ({prov[concl_prop]})"
                            )
                    # Contrapositive for single-premise theorems:
                    # P => Q  <=>  !Q => !P ;  P => !Q  <=>  Q => !P
                    if len(th.premises) == 1:
                        p = th.premises[0]
                        concl_val = not th.conclusion.startswith("!")
                        concl_prop = th.conclusion.lstrip("!")
                        if traits.get(concl_prop) is (not concl_val):
                            existing = traits.get(p)
                            if existing is None:
                                traits[p] = False
                                prov[p] = f"contrapositive of {th.tid} ({th.note})"
                                changed = True
                            elif existing is True:
                                self.contradictions.append(
                                    f"{sp.sid}: contrapositive of {th.tid} "
                                    f"conflicts on {p}"
                                )
            self.spaces[sp.sid] = ClosedSpace(raw=sp, traits=traits, provenance=prov)

    def prove_implication(
        self, premises: tuple[str, ...], conclusion: str
    ) -> list[Theorem] | None:
        """Forward-chain Horn closure from `premises`; return minimal proof chain."""
        derived: dict[str, Theorem | None] = {p: None for p in premises}
        changed = True
        while changed and conclusion not in derived:
            changed = False
            for th in THEOREMS:
                if th.conclusion.startswith("!"):
                    continue
                if th.conclusion not in derived and all(
                    p in derived for p in th.premises
                ):
                    derived[th.conclusion] = th
                    changed = True
        if conclusion not in derived:
            return None
        # Backtrack to collect only the theorems actually used in the proof
        used: list[Theorem] = []
        seen: set[str] = set()

        def visit(prop: str) -> None:
            th = derived.get(prop)
            if th is None or th.tid in seen:
                return
            for p in th.premises:
                visit(p)
            seen.add(th.tid)
            used.append(th)

        visit(conclusion)
        return used

    def witnesses(
        self, premises: tuple[str, ...], conclusion: str
    ) -> list[ClosedSpace]:
        """Spaces satisfying all `premises` and falsifying `conclusion`."""
        out: list[ClosedSpace] = []
        for sp in self.spaces.values():
            if (
                all(sp.traits.get(p) is True for p in premises)
                and sp.traits.get(conclusion) is False
            ):
                out.append(sp)
        return out

    def explain_non_witness(
        self, sp: ClosedSpace, premises: tuple[str, ...], conclusion: str
    ) -> str:
        """Return exact reason `sp` fails to witness `premises => conclusion`."""
        for p in premises:
            if sp.traits.get(p) is False:
                reason = sp.provenance.get(p, "explicit")
                via = "" if reason == "explicit" else f" via {reason}"
                return f"**{sp.raw.name}** is not **{SHORT_PROP[p]}**{via}."
        if sp.traits.get(conclusion) is True:
            reason = sp.provenance.get(conclusion, "explicit")
            via = "" if reason == "explicit" else f" via {reason}"
            return (
                f"**{sp.raw.name}** satisfies all premises *and* is "
                f"**{SHORT_PROP[conclusion]}**{via} — so it confirms rather than "
                "refutes."
            )
        return f"**{sp.raw.name}** does not witness a separation here."


_KB: TopoKnowledgeBase | None = None


def get_kb() -> TopoKnowledgeBase:
    global _KB
    if _KB is None:
        _KB = TopoKnowledgeBase()
        if _KB.contradictions:
            raise RuntimeError(f"Topology KB inconsistent: {_KB.contradictions[0]}")
    return _KB


# Curated non-redundant, pedagogically sharp implication templates, all verified
# dynamically against the Horn-clause KB at generation time!
_FORGE_CANDIDATES: tuple[tuple[tuple[str, ...], str], ...] = (
    # False implications (rich counterexamples)
    (("C1", "Sep", "T3"), "C2"),
    (("T35", "Sep", "C1"), "Norm"),
    (("Comp", "Conn"), "PConn"),
    (("Comp", "Metr", "PConn"), "LConn"),
    (("Metr", "Conn"), "PConn"),
    (("LComp", "C2", "T1"), "T2"),
    (("Comp", "T1", "Sep"), "T2"),
    (("CComp", "T4", "C1"), "Comp"),
    (("Comp", "T4", "Sep"), "SComp"),
    (("Comp", "T4", "C1"), "Sep"),
    (("T4", "Lind", "Sep"), "C1"),
    (("T4", "Lind", "ZDim"), "Sep"),
    (("T2", "C2", "Conn"), "Reg"),
    (("T2", "C2"), "Metr"),
    (("Metr", "C2", "ZDim"), "LComp"),
    (("Comp", "T0", "C2"), "T1"),
    (("Lind", "T1", "Baire"), "Comp"),
    (("Comp", "T4", "Conn", "LConn"), "PConn"),
    (("Comp", "T4", "SComp"), "C1"),
    (("LComp", "T4", "PConn"), "Para"),
    (("T4", "C1", "ZDim"), "Para"),
    # True multi-step theorems (every premise strictly necessary!)
    (("Comp", "T2"), "T4"),
    (("C2", "T3"), "Metr"),
    (("Metr", "Sep"), "C2"),
    (("Lind", "T3"), "T4"),
    (("CComp", "Lind"), "Comp"),
    (("C1", "CComp"), "SComp"),
    (("Metr", "CComp"), "Comp"),
    (("Fin", "T1"), "Metr"),
    (("LComp", "T2"), "T35"),
    (("Comp", "T2"), "Baire"),
    (("Para", "T2"), "T35"),
    (("Metr", "Lind"), "Sep"),
    (("ZDim", "T1"), "TDis"),
    (("Comp", "Disc"), "Fin"),
    (("Metr", "Comp"), "SComp"),
)

# Repair mode: (broken premises, conclusion, weakest valid repair, too-strong
# distractor)
# Everything is dynamically verified by the KB!
_REPAIR_TEMPLATES: tuple[tuple[tuple[str, ...], str, str, str], ...] = (
    (("C1", "Sep"), "C2", "Metr", "Fin"),
    (("T1", "Comp"), "T4", "T2", "Fin"),
    (("C2",), "Metr", "T3", "Disc"),
    (("CComp",), "Comp", "Lind", "Fin"),
    (("CComp",), "SComp", "C1", "Fin"),
    (("T3",), "T4", "Lind", "Fin"),
    (("Reg",), "T3", "T1", "Disc"),
    (("Norm",), "T4", "T1", "Fin"),
    (("T2",), "T4", "Para", "Fin"),
    (("T2",), "T35", "LComp", "Fin"),
    (("Metr",), "C2", "Sep", "Fin"),
    (("Metr",), "Comp", "CComp", "Fin"),
    (("LComp",), "Baire", "T2", "Disc"),
    (("ZDim",), "TDis", "T0", "Disc"),
    (("Fin",), "Disc", "T1", "Metr"),
)


def _fmt_implication(premises: tuple[str, ...], conclusion: str) -> str:
    lhs = " ∧ ".join(SHORT_PROP[p] for p in premises)
    return f"**{lhs} ⇒ {SHORT_PROP[conclusion]}**"


def _near_miss_spaces(
    kb: TopoKnowledgeBase,
    premises: tuple[str, ...],
    conclusion: str,
    exclude_sids: set[str],
    rng: random.Random,
    count: int,
) -> list[ClosedSpace]:
    """Select near-miss distractor spaces failing as few constraints as possible."""
    scored: list[tuple[int, float, ClosedSpace]] = []
    for sp in kb.spaces.values():
        if sp.raw.sid in exclude_sids:
            continue
        # Must definitely not be a valid witness!
        sat_p = sum(1 for p in premises if sp.traits.get(p) is True)
        fail_p = sum(1 for p in premises if sp.traits.get(p) is False)
        concl_t = sp.traits.get(conclusion) is True
        concl_f = sp.traits.get(conclusion) is False
        if sat_p == len(premises) and concl_f:
            continue  # That's a true counterexample!
        if fail_p == 0 and not concl_t:
            continue  # Unknown status — never use as distractor!
        # Prefer spaces that fail exactly 1 premise & falsify conclusion, or satisfy all
        # premises & conclusion
        if fail_p == 1 and concl_f:
            tier = 0
        elif fail_p == 0 and concl_t:
            tier = 1
        elif fail_p == 1:
            tier = 2
        else:
            tier = 3
        scored.append((tier, rng.random(), sp))
    scored.sort(key=lambda item: (item[0], item[1]))
    return [sp for _, _, sp in scored[:count]]


def generate_forge_round(rng: random.Random) -> MathRound:
    """Generate a Counterexample Forge MCQ round with Horn-verified truth & foils."""
    kb = get_kb()
    true_pool: list[tuple[tuple[str, ...], str, list[Theorem]]] = []
    false_pool: list[tuple[tuple[str, ...], str, list[ClosedSpace]]] = []

    for premises, conclusion in _FORGE_CANDIDATES:
        proof = kb.prove_implication(premises, conclusion)
        if proof is not None:
            # Verify every premise is strictly necessary
            necessary = all(
                kb.prove_implication(
                    tuple(p for i, p in enumerate(premises) if i != idx), conclusion
                )
                is None
                for idx in range(len(premises))
            )
            if necessary:
                true_pool.append((premises, conclusion, proof))
        else:
            wits = kb.witnesses(premises, conclusion)
            if wits:
                false_pool.append((premises, conclusion, wits))

    is_theorem = rng.random() < 0.45 and bool(true_pool)
    if is_theorem:
        premises, conclusion, proof = rng.choice(true_pool)
        foils = _near_miss_spaces(kb, premises, conclusion, set(), rng, 3)
        raw_choices: list[tuple[str, str, bool, str]] = [
            (
                "Theorem (always true)",
                "Theorem (always true)",
                True,
                "Proven by Horn closure: "
                + " → ".join(f"`{t.tid}` ({t.note})" for t in proof)
                + ".",
            )
        ]
        for sp in foils:
            raw_choices.append(
                (
                    sp.raw.name,
                    sp.raw.short,
                    False,
                    kb.explain_non_witness(sp, premises, conclusion),
                )
            )
        probe_outputs = {
            "finite": (
                "Every finite space satisfying the premises "
                "also satisfies the conclusion."
            ),
            "drop": (
                f"Dropping **{SHORT_PROP[premises[0]]}** breaks the claim "
                f"(witnessed in π-Base)."
            ),
        }
        meta = {
            "is_theorem": True,
            "premises": premises,
            "conclusion": conclusion,
            "proof_len": len(proof),
            "witness_count": 0,
        }
    else:
        premises, conclusion, wits = rng.choice(false_pool)
        # Prefer richer/subtler counterexamples over trivial ones when available
        wits_sorted = sorted(wits, key=lambda s: (-s.raw.fame, rng.random()))
        target = wits_sorted[0]
        wit_sids = {w.raw.sid for w in wits}
        foils = _near_miss_spaces(kb, premises, conclusion, wit_sids, rng, 2)
        others = [w.raw.short for w in wits if w.raw.sid != target.raw.sid][:3]
        other_note = (
            f" Other witnesses: {', '.join(others)}."
            if others
            else " (Unique in corpus!)"
        )
        raw_choices = [
            (
                target.raw.name,
                target.raw.short,
                True,
                f"**{target.raw.name}** satisfies all premises and fails "
                f"**{SHORT_PROP[conclusion]}**. {target.raw.blurb}{other_note}",
            ),
            (
                "Theorem (always true)",
                "Theorem (always true)",
                False,
                (
                    f"False — **{target.raw.name}** is a counterexample "
                    f"({target.raw.blurb})."
                ),
            ),
        ]
        for sp in foils:
            raw_choices.append(
                (
                    sp.raw.name,
                    sp.raw.short,
                    False,
                    kb.explain_non_witness(sp, premises, conclusion),
                )
            )
        metr_wits = any(w.traits.get("Metr") is True for w in wits)
        fin_wits = any(w.traits.get("Fin") is True for w in wits)
        probe_outputs = {
            "finite": (
                "A finite counterexample exists."
                if fin_wits
                else (
                    "No finite counterexample exists (every finite model satisfies it)."
                )
            ),
            "drop": (
                f"Metrisable counterexample exists? **{'Yes' if metr_wits else 'No'}** "
                f"({len(wits)} witness{'es' if len(wits) != 1 else ''} in corpus)."
            ),
        }
        meta = {
            "is_theorem": False,
            "premises": premises,
            "conclusion": conclusion,
            "witness_count": len(wits),
            "target_sid": target.raw.sid,
        }

    rng.shuffle(raw_choices)
    options: list[ChoiceOption] = []
    explanations: dict[ChoiceKey, str] = {}
    correct_key: ChoiceKey = "A"
    for key, (full_lbl, btn_lbl, is_ok, exp) in zip(
        CHOICE_KEYS, raw_choices, strict=True
    ):
        options.append(ChoiceOption(key=key, label=full_lbl, button_label=btn_lbl[:32]))
        explanations[key] = exp
        if is_ok:
            correct_key = key

    probes = (
        ProbeSpec(
            "finite", "Finite Check?", 10, "Check whether a finite space breaks it"
        ),
        ProbeSpec("drop", "Scope Hint", 15, "Check metrisability / premise necessity"),
    )
    return MathRound(
        game="forge",
        submode="forge",
        title="Counterexample Forge (Topology)",
        prompt=(
            f"Does {_fmt_implication(premises, conclusion)}?\n"
            "Pick **Theorem** if always true, or pick the **counterexample**."
        ),
        options=tuple(options),
        correct_key=correct_key,
        explanations=explanations,
        probes=probes,
        probe_outputs=probe_outputs,
        difficulty=2 if len(premises) <= 2 else 3,
        meta=meta,
    )


def generate_repair_round(rng: random.Random) -> MathRound:
    """Generate a Counterexample Repair MCQ: pick the weakest fixing hypothesis."""
    kb = get_kb()
    valid_templates: list[
        tuple[tuple[str, ...], str, str, str, list[ClosedSpace], list[Theorem]]
    ] = []

    for premises, conclusion, best_fix, too_strong in _REPAIR_TEMPLATES:
        wits = kb.witnesses(premises, conclusion)
        proof_best = kb.prove_implication((*premises, best_fix), conclusion)
        proof_strong = kb.prove_implication((*premises, too_strong), conclusion)
        # Ensure too_strong implies best_fix (or strictly fewer spaces satisfy
        # too_strong)
        best_implies_strong = kb.prove_implication((best_fix,), too_strong) is not None
        strong_implies_best = kb.prove_implication((too_strong,), best_fix) is not None
        if (
            wits
            and proof_best is not None
            and proof_strong is not None
            and strong_implies_best
            and not best_implies_strong
        ):
            valid_templates.append(
                (premises, conclusion, best_fix, too_strong, wits, proof_best)
            )

    premises, conclusion, best_fix, too_strong, wits, proof_best = rng.choice(
        valid_templates
    )
    showcase = sorted(wits, key=lambda s: (s.raw.fame, rng.random()))[0]

    # Find 2 genuinely too-weak properties: adding R still leaves a counterexample!
    too_weak_cands: list[tuple[str, ClosedSpace]] = []
    for prop in PROPERTIES:
        if prop in (*premises, conclusion, best_fix, too_strong):
            continue
        if kb.prove_implication((*premises, prop), conclusion) is not None:
            continue
        surviving = kb.witnesses((*premises, prop), conclusion)
        if surviving:
            # Prefer plausible properties (not trivial ones like Fin/Disc)
            too_weak_cands.append((prop, surviving[0]))

    rng.shuffle(too_weak_cands)
    weak_pair = too_weak_cands[:2]

    # Witness that `too_strong` is strictly stronger than `best_fix`
    sep_strong = kb.witnesses((best_fix,), too_strong)
    sep_note = (
        f" (e.g. **{sep_strong[0].raw.name}** is {SHORT_PROP[best_fix]} "
        f"but not {SHORT_PROP[too_strong]})."
        if sep_strong
        else "."
    )

    raw_choices: list[tuple[str, str, bool, str]] = [
        (
            f"Add {PROPERTIES[best_fix]}",
            SHORT_PROP[best_fix],
            True,
            f"Weakest fix: adding **{SHORT_PROP[best_fix]}** proves it via "
            + " → ".join(f"`{t.tid}` ({t.note})" for t in proof_best)
            + ".",
        ),
        (
            f"Add {PROPERTIES[too_strong]}",
            SHORT_PROP[too_strong],
            False,
            f"**Too strong!** Adding **{SHORT_PROP[too_strong]}** fixes it, "
            f"but **{SHORT_PROP[best_fix]}** is strictly weaker{sep_note}",
        ),
    ]
    for prop, survivor in weak_pair:
        raw_choices.append(
            (
                f"Add {PROPERTIES[prop]}",
                SHORT_PROP[prop],
                False,
                f"**Still broken!** Even with **{SHORT_PROP[prop]}**, "
                f"**{survivor.raw.name}** remains a counterexample.",
            )
        )

    rng.shuffle(raw_choices)
    options: list[ChoiceOption] = []
    explanations: dict[ChoiceKey, str] = {}
    correct_key: ChoiceKey = "A"
    for key, (full_lbl, btn_lbl, is_ok, exp) in zip(
        CHOICE_KEYS, raw_choices, strict=True
    ):
        options.append(ChoiceOption(key=key, label=full_lbl, button_label=btn_lbl[:32]))
        explanations[key] = exp
        if is_ok:
            correct_key = key

    extra_wits = [w.raw.short for w in wits if w.raw.sid != showcase.raw.sid][:2]
    metr_wits = any(w.traits.get("Metr") is True for w in wits)
    t2_wits = any(w.traits.get("T2") is True for w in wits)
    probe_outputs = {
        "witnesses": (
            f"Other failing spaces: {', '.join(extra_wits)}."
            if extra_wits
            else f"**{showcase.raw.name}** is the only witness in the corpus."
        ),
        "block": (
            f"Among all {len(wits)} failing spaces: "
            f"Hausdorff witness? **{'Yes' if t2_wits else 'No'}** · "
            f"Metrisable witness? **{'Yes' if metr_wits else 'No'}**."
        ),
    }
    probes = (
        ProbeSpec(
            "witnesses", "More Witnesses", 10, "See other spaces breaking the claim"
        ),
        ProbeSpec("block", "Inspect Witness", 15, "See why the witness escapes"),
    )
    return MathRound(
        game="repair",
        submode="repair",
        title="Counterexample Repair (Topology)",
        prompt=(
            f"Broken claim: {_fmt_implication(premises, conclusion)} "
            f"(fails on **{showcase.raw.name}**).\n"
            "Pick the **weakest** extra hypothesis that makes it a theorem."
        ),
        options=tuple(options),
        correct_key=correct_key,
        explanations=explanations,
        probes=probes,
        probe_outputs=probe_outputs,
        difficulty=2,
        meta={
            "premises": premises,
            "conclusion": conclusion,
            "best_fix": best_fix,
            "too_strong": too_strong,
            "witness_count": len(wits),
        },
    )
