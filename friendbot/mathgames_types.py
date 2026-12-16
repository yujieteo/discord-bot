"""Shared data models for Capyslop's interactive advanced-math games."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal

GameKey = Literal[
    "forge",
    "repair",
    "tail",
    "seq",
    "inv",
    "bound",
    "proof",
    "krylov",
]

ChoiceKey = Literal["A", "B", "C", "D"]
CHOICE_KEYS: tuple[ChoiceKey, ...] = ("A", "B", "C", "D")


@dataclass(frozen=True, slots=True)
class GameSpec:
    key: GameKey
    title: str
    short: str
    domain: str
    description: str


GAME_SPECS: tuple[GameSpec, ...] = (
    GameSpec(
        key="forge",
        title="Counterexample Forge",
        short="Forge",
        domain="Topology",
        description="Spot a true theorem or pick the exact counterexample space.",
    ),
    GameSpec(
        key="repair",
        title="Counterexample Repair",
        short="Repair",
        domain="Topology",
        description="Pick the weakest extra hypothesis that fixes a broken claim.",
    ),
    GameSpec(
        key="tail",
        title="Tail & Law",
        short="Tail & Law",
        domain="Probability",
        description="Read a live chart and buy quick probes to identify the law.",
    ),
    GameSpec(
        key="seq",
        title="Recurrence Oracle",
        short="Recurrence",
        domain="Combinatorics",
        description="Probe index values, ratios, or residues to identify the rule.",
    ),
    GameSpec(
        key="inv",
        title="Invariant Narrowing",
        short="Invariants",
        domain="Groups & Graphs",
        description=(
            "Probe exact algebraic or graph invariants to pin down the structure."
        ),
    ),
    GameSpec(
        key="bound",
        title="Sharp or Busted?",
        short="Sharp Bound",
        domain="Extremal Math",
        description="Find exact extremal thresholds or pick the tight witness.",
    ),
    GameSpec(
        key="proof",
        title="Proof Step",
        short="Proof Step",
        domain="Analysis & Algebra",
        description="Choose the valid next proof move and dodge engineered fallacies.",
    ),
    GameSpec(
        key="krylov",
        title="Spectral & Pole Probe",
        short="Krylov / Poles",
        domain="Linear & Complex",
        description="Probe Krylov iterates or winding numbers to pinpoint spectra.",
    ),
)

GAME_BY_KEY: dict[GameKey, GameSpec] = {spec.key: spec for spec in GAME_SPECS}

GAME_ALIASES: dict[str, GameKey] = {
    "forge": "forge",
    "topo": "forge",
    "topology": "forge",
    "counterexample": "forge",
    "repair": "repair",
    "fix": "repair",
    "tail": "tail",
    "law": "tail",
    "prob": "tail",
    "dist": "tail",
    "seq": "seq",
    "oeis": "seq",
    "recurrence": "seq",
    "oracle": "seq",
    "inv": "inv",
    "invariant": "inv",
    "invariants": "inv",
    "group": "inv",
    "groups": "inv",
    "graph": "inv",
    "graphs": "inv",
    "bound": "bound",
    "sharp": "bound",
    "extremal": "bound",
    "putnam": "bound",
    "proof": "proof",
    "step": "proof",
    "fallacy": "proof",
    "krylov": "krylov",
    "spectral": "krylov",
    "pole": "krylov",
    "poles": "krylov",
    "matrix": "krylov",
}


def resolve_game_key(raw: str) -> GameKey | None:
    return GAME_ALIASES.get(raw.strip().casefold())


@dataclass(frozen=True, slots=True)
class ProbeSpec:
    key: str
    label: str
    cost: int
    description: str


@dataclass(frozen=True, slots=True)
class ChoiceOption:
    key: ChoiceKey
    label: str
    button_label: str


@dataclass(slots=True)
class MathRound:
    game: GameKey
    submode: str
    title: str
    prompt: str
    options: tuple[ChoiceOption, ...]
    correct_key: ChoiceKey
    explanations: dict[ChoiceKey, str]
    probes: tuple[ProbeSpec, ...] = ()
    probe_outputs: dict[str, str] = field(default_factory=dict)
    revealed_probes: list[str] = field(default_factory=list)
    probe_images: dict[str, bytes] = field(default_factory=dict)
    score_base: int = 100
    image_png: bytes | None = None
    image_name: str = ""
    difficulty: int = 2
    meta: dict[str, Any] = field(default_factory=dict)
    started_at: float = field(default_factory=time.monotonic)
    last_activity: float = field(default_factory=time.monotonic)
    over: bool = False
    revealed: bool = False
    answered_key: ChoiceKey | None = None
    winner_name: str = ""
    winner_id: int = 0
    wrong_attempts: list[tuple[ChoiceKey, str]] = field(default_factory=list)
    focus_game: GameKey | None = None
    message_id: int | None = None

    @property
    def spent_points(self) -> int:
        costs = {p.key: p.cost for p in self.probes}
        return sum(costs.get(k, 0) for k in self.revealed_probes)

    @property
    def current_points(self) -> int:
        penalty = 20 * len(self.wrong_attempts)
        return max(10, self.score_base - self.spent_points - penalty)

    @property
    def active_image_png(self) -> bytes | None:
        for key in reversed(self.revealed_probes):
            if key in self.probe_images:
                return self.probe_images[key]
        return self.image_png

    def option_by_key(self, key: ChoiceKey) -> ChoiceOption:
        for opt in self.options:
            if opt.key == key:
                return opt
        raise KeyError(key)
