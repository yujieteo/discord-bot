"""Pure-Python single-word cryptic crossword engine for Capyslop.

Implements a 3-tier, 18-node syllabus DAG and per-user hierarchical spaced
repetition with fractional implicit credit propagation and strict interleaving.
User-facing strings stay concise and never name pedagogical frameworks.
"""

from __future__ import annotations

import gzip
import json
import math
import random
import re
import secrets
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

CORPUS_PATH = Path(__file__).resolve().parent.parent / "cryptic" / "clues.json.gz"

MS_PER_DAY = 86_400_000
BASE_STABILITY_DAYS = 1.0
DUE_RECALL_THRESHOLD = 0.85
MASTERY_REPS_UNLOCK = 0.8


@dataclass(frozen=True)
class SyllabusNode:
    id: str
    tier: int
    title: str
    short_title: str
    rule: str
    encompasses: tuple[tuple[str, float], ...] = ()
    aliases: tuple[str, ...] = ()


_SYLLABUS_TABLE = """
hidden|1|Hidden answers|Hidden|hide hidden hidden-word hidden-answers
Answer sits verbatim across consecutive clue words.|
double-def|1|Double definitions|Double def|\
dd double doubledef double-def double-definition
Two independent definitions side by side, no wordplay.|
acrostic|1|Initial letters|Initials|init initial initials acrostic first-letters
First letter of each consecutive fodder word.|
alternation|1|Alternate letters|Alternation|alt alternate alternation odd even regular
Read every other letter (odd or even) through the fodder.|
anagram|1|Anagrams|Anagram|anag anagram anagrams
Rearrange the exact fodder letters to match the count.|
reversal|1|Backwards clues|Reversal|rev reverse reversal back backwards
Spell a synonym or hidden substring backwards.|
homophone|1|Homophones|Homophone|homo homophone homophones sound soundalike sounds
Synonym that sounds identical when spoken aloud.|
abbreviations|1|Abbreviations|Abbrevs|abbr abbrev abbrevs abbreviations bits roman
Standard shorthand: Roman numerals, compass, church, music, self.|
charade|2|Charades|Charade|charade charades join
Join synonyms or abbreviations end-to-end.|abbreviations:0.45
deletion|2|Deletions|Deletion|del delete deletion deletions behead curtail naked
Trim letters: behead, curtail, gut, or strip ends.|abbreviations:0.35
container|2|Containers|Container|cont container containers insertion insert
Place one word or abbreviation inside another.|abbreviations:0.5
substitution|2|Substitutions|Substitution|\
sub swap replace replacing substitution substitutions
Swap one letter or fragment inside a synonym.|deletion:0.55 abbreviations:0.55
cryptic-def|3|Cryptic definitions|Cryptic def|cd cryptic-def crypticdef pun puns
Whole clue is one punning definition, often with '?'.|double-def:0.5
spoonerism|3|Spoonerisms|Spoonerism|spooner spoonerism spoonerisms
Swap opening sounds of two synonyms.|homophone:0.7 charade:0.5
cycling|3|Cycling clues|Cycling|cycle cycling rotate
Rotate letters cyclically from one end to the other.|deletion:0.5 charade:0.45
compound-container|3|Compound: Container+|Container+|\
container+ compound-container comp-container
Insertion combined with reversal, alternation, or abbreviations.|\
container:0.85 reversal:0.5 abbreviations:0.65
compound-anagram|3|Compound: Anagram+|Anagram+|anagram+ compound-anagram comp-anagram
Delete or add an abbreviation, then anagram.|\
anagram:0.85 deletion:0.65 abbreviations:0.5
compound-charade|3|Compound: Charade+|Charade+|charade+ compound-charade comp-charade
Charade with a reversed, deleted, or initialled chunk.|\
charade:0.85 reversal:0.55 deletion:0.55 abbreviations:0.55
""".strip()


def _parse_syllabus_nodes(table: str) -> tuple[SyllabusNode, ...]:
    lines = table.splitlines()
    nodes: list[SyllabusNode] = []
    for idx in range(0, len(lines), 2):
        nid, tier_s, title, short, aliases_s = lines[idx].split("|")
        rule, enc_s = lines[idx + 1].split("|")
        enc = tuple(
            (child, float(weight))
            for item in enc_s.split()
            for child, weight in (item.split(":"),)
        )
        nodes.append(
            SyllabusNode(
                id=nid,
                tier=int(tier_s),
                title=title,
                short_title=short,
                rule=rule,
                encompasses=enc,
                aliases=tuple(aliases_s.split()),
            )
        )
    return tuple(nodes)


SYLLABUS_NODES: tuple[SyllabusNode, ...] = _parse_syllabus_nodes(_SYLLABUS_TABLE)

NODE_BY_ID: dict[str, SyllabusNode] = {n.id: n for n in SYLLABUS_NODES}

_ALIAS_MAP: dict[str, str] = {}
for _node in SYLLABUS_NODES:
    _ALIAS_MAP[_node.id.lower()] = _node.id
    _ALIAS_MAP[_node.short_title.lower()] = _node.id
    _ALIAS_MAP[_node.title.lower()] = _node.id
    for _alias in _node.aliases:
        _ALIAS_MAP[_alias.lower()] = _node.id


def resolve_trick_name(raw: str) -> str | None:
    """Resolve a user-supplied trick name or shorthand to a syllabus node ID."""
    cleaned = re.sub(r"\s+", " ", raw.strip().lower())
    if not cleaned:
        return None
    if cleaned in _ALIAS_MAP:
        return _ALIAS_MAP[cleaned]
    slug = cleaned.replace(" ", "-")
    if slug in _ALIAS_MAP:
        return _ALIAS_MAP[slug]
    matches = [
        n.id
        for n in SYLLABUS_NODES
        if n.id.startswith(slug) or n.short_title.lower().startswith(cleaned)
    ]
    if len(matches) == 1:
        return matches[0]
    return None


@dataclass(frozen=True)
class CrypticClue:
    id: str
    clue: str
    answer: str
    definition: str
    def_position: str
    node: str
    difficulty: int
    setter: str
    puzzle_name: str
    clue_number: str
    date: str
    explanation: str
    parse: dict[str, object] = field(default_factory=dict)
    parse_equation: str = ""
    proven: bool = False


def letters_only(text: str) -> str:
    return re.sub(r"[^A-Z]", "", text.upper())


def _as_parse_mapping(value: object) -> Mapping[str, object]:
    return {str(k): v for k, v in value.items()} if isinstance(value, Mapping) else {}


def _fmt_sub(op: Mapping[str, object], key: str) -> str:
    return format_parse_equation(_as_parse_mapping(op[key]))


def _fmt_anagram(op: Mapping[str, object]) -> str:
    fodder = op["fodder"]
    inner = f'"{fodder}"' if isinstance(fodder, str) else _fmt_sub(op, "fodder")
    return f"anagram({inner}) → {op['result']}"


def _fmt_acrostic(op: Mapping[str, object]) -> str:
    raw = op["words"]
    words = " ".join(str(w) for w in raw) if isinstance(raw, list) else str(raw)
    return f"initials({words}) → {op['result']}"


def _fmt_charade(op: Mapping[str, object]) -> str:
    raw = op["parts"]
    if not isinstance(raw, list):
        return ""
    return " + ".join(format_parse_equation(_as_parse_mapping(p)) for p in raw)


def _fmt_delete(op: Mapping[str, object]) -> str:
    rem = f' "{op["remove"]}"' if op.get("remove") else ""
    return f"delete({op['mode']}{rem} from {_fmt_sub(op, 'from')})"


_PARSE_EQUATION_FORMATTERS: dict[str, Callable[[Mapping[str, object]], str]] = {
    "literal": lambda op: f"{str(op['text']).upper()} ({op['gloss']})",
    "abbrev": lambda op: f"{str(op['value']).upper()} ({op['clueToken']})",
    "anagram": _fmt_anagram,
    "hidden": lambda op: (
        f'{"reversed " if op.get("reversed") else ""}hidden in "{op["fodder"]}"'
        f" → {op['result']}"
    ),
    "acrostic": _fmt_acrostic,
    "alternation": lambda op: (
        f'{op["parity"]} letters of "{op["fodder"]}" → {op["result"]}'
    ),
    "reverse": lambda op: f"reverse({_fmt_sub(op, 'inner')})",
    "delete": _fmt_delete,
    "container": lambda op: f"{_fmt_sub(op, 'inner')} inside {_fmt_sub(op, 'outer')}",
    "charade": _fmt_charade,
    "substitute": lambda op: (
        f"{_fmt_sub(op, 'base')} [{op['replace']}→{op['withText']}]"
    ),
    "cycle": lambda op: f"cycle({_fmt_sub(op, 'inner')})",
    "homophone": lambda op: f'sounds like "{op["soundsLike"]}" → {op["result"]}',
    "spoonerism": lambda op: f'Spooner("{op["phrase"]}") → "{op["swapped"]}"',
    "double_def": lambda op: f'"{op["def1"]}" / "{op["def2"]}"',
    "cryptic_def": lambda op: str(op.get("wordplayNote", op.get("result", ""))),
}


def format_parse_equation(op: Mapping[str, object]) -> str:
    kind = str(op.get("op", ""))
    formatter = _PARSE_EQUATION_FORMATTERS.get(kind)
    return formatter(op) if formatter is not None else ""


def load_corpus(path: Path = CORPUS_PATH) -> tuple[CrypticClue, ...]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            raw = json.load(fh)
    else:
        raw = json.loads(path.read_text(encoding="utf-8"))

    clues: list[CrypticClue] = []
    if "rows" in raw:
        nodes: list[str] = raw["nodes"]
        def_positions: list[str] = raw["defPositions"]
        setters: list[str] = raw["setters"]
        for r in raw["rows"]:
            clues.append(
                CrypticClue(
                    id=str(r[0]),
                    clue=str(r[1]),
                    answer=str(r[2]).upper(),
                    definition=str(r[3]),
                    def_position=def_positions[int(r[4])],
                    node=nodes[int(r[5])],
                    difficulty=int(r[6]),
                    setter=setters[int(r[7])],
                    puzzle_name=str(r[8]),
                    clue_number=str(r[9]),
                    date=str(r[10]),
                    explanation=str(r[13]),
                    parse_equation=str(r[12]),
                    proven=bool(r[14]),
                )
            )
        return tuple(clues)

    for item in raw.get("clues", []):
        clues.append(
            CrypticClue(
                id=str(item["id"]),
                clue=str(item["clue"]),
                answer=str(item["answer"]).upper(),
                definition=str(item["definition"]),
                def_position=str(item["defPosition"]),
                node=str(item["node"]),
                difficulty=int(item["difficulty"]),
                setter=str(item["setter"]),
                puzzle_name=str(item["puzzleName"]),
                clue_number=str(item["clueNumber"]),
                date=str(item["date"]),
                explanation=str(item["explanation"]),
                parse=dict(item.get("parse", {})),
                proven=True,
            )
        )
    return tuple(clues)


@dataclass
class NodeMemory:
    reps: float = 0.0
    stability_days: float = 0.0
    last_review_ms: int = 0
    learning_speed: float = 1.0
    attempts: int = 0
    successes: int = 0
    needs_remediation: bool = False

    def to_dict(self) -> dict[str, float | int | bool]:
        return {
            "reps": self.reps,
            "stability_days": self.stability_days,
            "last_review_ms": self.last_review_ms,
            "learning_speed": self.learning_speed,
            "attempts": self.attempts,
            "successes": self.successes,
            "needs_remediation": self.needs_remediation,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> NodeMemory:
        return cls(
            reps=_as_float(data.get("reps"), 0.0),
            stability_days=_as_float(data.get("stability_days"), 0.0),
            last_review_ms=_as_int(data.get("last_review_ms"), 0),
            learning_speed=_as_float(data.get("learning_speed"), 1.0),
            attempts=_as_int(data.get("attempts"), 0),
            successes=_as_int(data.get("successes"), 0),
            needs_remediation=bool(data.get("needs_remediation", False)),
        )


def _as_float(value: object, default: float) -> float:
    return float(value) if isinstance(value, (int, float)) else default


def _as_int(value: object, default: int) -> int:
    return int(value) if isinstance(value, (int, float)) else default


def _str_list(raw: object) -> list[str]:
    return [str(x) for x in raw] if isinstance(raw, list) else []


@dataclass
class UserProgress:
    nodes: dict[str, NodeMemory] = field(
        default_factory=lambda: {n.id: NodeMemory() for n in SYLLABUS_NODES}
    )
    recent_clue_ids: list[str] = field(default_factory=list)
    solved_clue_ids: list[str] = field(default_factory=list)
    recent_nodes: list[str] = field(default_factory=list)
    recent_setters: list[str] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(
            {
                "v": 1,
                "nodes": {k: v.to_dict() for k, v in self.nodes.items()},
                "recent_clue_ids": self.recent_clue_ids[:24],
                "solved_clue_ids": self.solved_clue_ids[-300:],
                "recent_nodes": self.recent_nodes[:8],
                "recent_setters": self.recent_setters[:8],
            },
            separators=(",", ":"),
        )

    @classmethod
    def from_json(cls, raw: str | None) -> UserProgress:
        fresh = cls()
        if not raw:
            return fresh
        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, TypeError, ValueError):
            return fresh
        if not isinstance(data, dict):
            return fresh
        raw_nodes = data.get("nodes")
        if isinstance(raw_nodes, dict):
            for node in SYLLABUS_NODES:
                item = raw_nodes.get(node.id)
                if isinstance(item, dict):
                    fresh.nodes[node.id] = NodeMemory.from_dict(item)
        fresh.recent_clue_ids = _str_list(data.get("recent_clue_ids"))
        fresh.solved_clue_ids = _str_list(data.get("solved_clue_ids"))
        fresh.recent_nodes = _str_list(data.get("recent_nodes"))
        fresh.recent_setters = _str_list(data.get("recent_setters"))
        return fresh


def recall_at(mem: NodeMemory, now_ms: int) -> float:
    if mem.reps <= 0 or mem.stability_days <= 0 or mem.last_review_ms <= 0:
        return 0.0
    elapsed_days = max(0.0, (now_ms - mem.last_review_ms) / MS_PER_DAY)
    return math.pow(2.0, -elapsed_days / mem.stability_days)


def early_rep_discount(recall: float, *, is_first: bool) -> float:
    if is_first:
        return 1.0
    deficit = max(0.0, 1.0 - recall)
    return min(1.0, max(0.2, deficit / 0.2))


def downward_encompassings(source: str) -> dict[str, float]:
    best: dict[str, float] = {}
    queue: list[tuple[str, float]] = [(source, 1.0)]
    while queue:
        cur, weight = queue.pop(0)
        node = NODE_BY_ID.get(cur)
        if node is None:
            continue
        for child_id, edge_w in node.encompasses:
            next_w = weight * edge_w
            if next_w < 0.05:
                continue
            if next_w > best.get(child_id, 0.0):
                best[child_id] = next_w
                queue.append((child_id, next_w))
    return best


def upward_dependents(source: str) -> dict[str, float]:
    rev: dict[str, list[tuple[str, float]]] = {}
    for node in SYLLABUS_NODES:
        for child_id, edge_w in node.encompasses:
            rev.setdefault(child_id, []).append((node.id, edge_w))
    best: dict[str, float] = {}
    queue: list[tuple[str, float]] = [(source, 1.0)]
    while queue:
        cur, weight = queue.pop(0)
        for parent_id, edge_w in rev.get(cur, ()):
            next_w = weight * edge_w
            if next_w < 0.05:
                continue
            if next_w > best.get(parent_id, 0.0):
                best[parent_id] = next_w
                queue.append((parent_id, next_w))
    return best


def is_node_unlocked(state: UserProgress, node_id: str) -> bool:
    node = NODE_BY_ID.get(node_id)
    if node is None:
        return False
    if not node.encompasses:
        return True
    return all(
        state.nodes[child_id].reps >= MASTERY_REPS_UNLOCK
        for child_id, _ in node.encompasses
    )


def _record_pass_outcome(
    state: UserProgress,
    clue: CrypticClue,
    target: NodeMemory,
    *,
    ts: int,
    r_before: float,
    is_first: bool,
    quality: float,
) -> None:
    target.successes += 1
    target.needs_remediation = False
    disc = early_rep_discount(r_before, is_first=is_first)
    rep_gain = max(0.25, quality) * disc
    target.learning_speed = min(
        1.8, round(target.learning_speed * (1.07 if quality >= 0.9 else 1.02), 3)
    )
    target.reps = round(target.reps + rep_gain, 4)
    growth = 1.0 + (1.35 * quality * target.learning_speed) * disc
    target.stability_days = round(
        BASE_STABILITY_DAYS * target.learning_speed
        if target.stability_days <= 0
        else target.stability_days * growth,
        3,
    )
    target.last_review_ms = ts

    for anc_id, weight in downward_encompassings(clue.node).items():
        anc = state.nodes[anc_id]
        anc_r = recall_at(anc, ts)
        anc_disc = early_rep_discount(anc_r, is_first=(anc.reps == 0.0))
        credit = round(weight * quality * anc_disc, 4)
        if credit <= 0:
            continue
        anc.reps = round(anc.reps + credit, 4)
        anc_growth = 1.0 + 1.15 * credit * anc.learning_speed
        anc.stability_days = round(
            BASE_STABILITY_DAYS * max(0.6, weight)
            if anc.stability_days <= 0
            else anc.stability_days * anc_growth,
            3,
        )
        anc.last_review_ms = ts
        if anc.reps >= MASTERY_REPS_UNLOCK:
            anc.needs_remediation = False

    if clue.id not in state.solved_clue_ids:
        state.solved_clue_ids.append(clue.id)


def _record_fail_outcome(
    state: UserProgress,
    clue: CrypticClue,
    target: NodeMemory,
    *,
    ts: int,
) -> None:
    target.learning_speed = max(0.6, round(target.learning_speed * 0.92, 3))
    target.stability_days = round(max(0.5, target.stability_days * 0.55), 3)
    target.last_review_ms = ts
    target.reps = round(max(0.25, target.reps * 0.75), 4)

    for dep_id, weight in upward_dependents(clue.node).items():
        dep = state.nodes[dep_id]
        if dep.reps <= 0:
            continue
        dep.stability_days = round(
            max(0.5, dep.stability_days * max(0.5, 1.0 - 0.45 * weight)), 3
        )

    node_def = NODE_BY_ID.get(clue.node)
    if node_def is not None and node_def.encompasses:
        weakest_id = min(
            (child_id for child_id, _ in node_def.encompasses),
            key=lambda cid: recall_at(state.nodes[cid], ts),
        )
        state.nodes[weakest_id].needs_remediation = True


def record_outcome(
    state: UserProgress,
    clue: CrypticClue,
    *,
    passed: bool,
    quality: float,
    now_ms: int | None = None,
) -> UserProgress:
    """Update a user's syllabus graph with downward credit or upward penalty."""
    ts = int(time.time() * 1000) if now_ms is None else now_ms
    target = state.nodes[clue.node]
    r_before = recall_at(target, ts)
    is_first = target.reps == 0.0
    target.attempts += 1

    if passed:
        _record_pass_outcome(
            state,
            clue,
            target,
            ts=ts,
            r_before=r_before,
            is_first=is_first,
            quality=quality,
        )
    else:
        _record_fail_outcome(state, clue, target, ts=ts)

    state.recent_clue_ids = [
        clue.id,
        *[x for x in state.recent_clue_ids if x != clue.id],
    ][:24]
    state.recent_nodes = [clue.node, *state.recent_nodes][:8]
    state.recent_setters = [clue.setter, *state.recent_setters][:8]
    return state


def _interleave_nodes(ids: list[str], last_node: str | None) -> list[str]:
    non_rep = [nid for nid in ids if nid != last_node]
    return non_rep if non_rep else ids


def _pick_clue_from_pool(
    state: UserProgress,
    candidates: list[CrypticClue],
    *,
    solved_ids: set[str],
    recent_ids: set[str],
    last_setter: str | None,
    picker: random.Random,
) -> CrypticClue:
    unsolved = [c for c in candidates if c.id not in solved_ids]
    base = unsolved if unsolved else candidates
    fresh = [c for c in base if c.id not in recent_ids]
    pool = fresh if fresh else base
    varied = [c for c in pool if c.setter != last_setter]
    final = varied if varied else pool

    reps = state.nodes[final[0].node].reps
    target_diff = 1 if reps < 1.2 else (2 if reps < 2.6 else 3)
    min_dist = min(abs(c.difficulty - target_diff) for c in final)
    band = [c for c in final if abs(c.difficulty - target_diff) == min_dist]

    proven_band = [c for c in band if c.proven]
    if proven_band and (len(proven_band) == len(band) or picker.random() < 0.75):
        return picker.choice(proven_band)
    return picker.choice(band)


def _due_compression_score(
    node_id: str, due_set: set[str], *, min_weight: float = 0.0
) -> float:
    base = 1.0 if node_id in due_set else 0.0
    return base + sum(
        w
        for cid, w in downward_encompassings(node_id).items()
        if cid in due_set and w >= min_weight
    )


def _select_due_node(
    state: UserProgress,
    by_node: dict[str, list[CrypticClue]],
    ts: int,
    last_node: str | None,
    picker: random.Random,
) -> str | None:
    due = [
        n.id
        for n in SYLLABUS_NODES
        if state.nodes[n.id].reps > 0
        and recall_at(state.nodes[n.id], ts) < DUE_RECALL_THRESHOLD
        and by_node.get(n.id)
    ]
    if not due:
        return None
    due_set = set(due)
    compressors = _interleave_nodes(
        [
            n.id
            for n in SYLLABUS_NODES
            if is_node_unlocked(state, n.id)
            and by_node.get(n.id)
            and _due_compression_score(n.id, due_set, min_weight=0.45) >= 1.15
        ],
        last_node,
    )
    if compressors:
        scored = [(_due_compression_score(nid, due_set), nid) for nid in compressors]
        max_score = max(s for s, _ in scored)
        return picker.choice([nid for s, nid in scored if s >= max_score - 0.15])
    due_ordered = sorted(
        _interleave_nodes(due, last_node),
        key=lambda nid: recall_at(state.nodes[nid], ts),
    )
    return picker.choice(due_ordered[:3])


def _select_adaptive_node(
    state: UserProgress,
    by_node: dict[str, list[CrypticClue]],
    ts: int,
    last_node: str | None,
    picker: random.Random,
) -> str | None:
    remediation = _interleave_nodes(
        [
            n.id
            for n in SYLLABUS_NODES
            if state.nodes[n.id].needs_remediation and by_node.get(n.id)
        ],
        last_node,
    )
    if remediation:
        return picker.choice(remediation)
    due_node = _select_due_node(state, by_node, ts, last_node, picker)
    if due_node is not None:
        return due_node
    frontier = [
        n
        for n in SYLLABUS_NODES
        if is_node_unlocked(state, n.id)
        and state.nodes[n.id].reps < 1.5
        and by_node.get(n.id)
    ]
    if frontier:
        min_tier = min(n.tier for n in frontier)
        tier_nodes = [n for n in frontier if n.tier == min_tier]
        min_reps = min(state.nodes[n.id].reps for n in tier_nodes)
        top_ids = _interleave_nodes(
            [n.id for n in tier_nodes if state.nodes[n.id].reps <= min_reps + 0.35],
            last_node,
        )
        return picker.choice(top_ids)
    unlocked = _interleave_nodes(
        [
            n.id
            for n in SYLLABUS_NODES
            if is_node_unlocked(state, n.id) and by_node.get(n.id)
        ],
        last_node,
    )
    if not unlocked:
        return None
    unlocked.sort(
        key=lambda nid: (recall_at(state.nodes[nid], ts), -NODE_BY_ID[nid].tier)
    )
    return picker.choice(unlocked[:4])


def select_next_clue(
    state: UserProgress,
    corpus: tuple[CrypticClue, ...],
    *,
    focus_node: str | None = None,
    now_ms: int | None = None,
    rng: random.Random | None = None,
    exclude_ids: set[str] | frozenset[str] = frozenset(),
) -> CrypticClue:
    """Pick a randomised clue tailored to this user's mastery and optional filter."""
    ts = int(time.time() * 1000) if now_ms is None else now_ms
    picker = rng if rng is not None else secrets.SystemRandom()
    recent_ids = set(state.recent_clue_ids[:16]) | set(exclude_ids)
    solved_ids = set(state.solved_clue_ids)
    last_node = state.recent_nodes[0] if state.recent_nodes else None
    last_setter = state.recent_setters[0] if state.recent_setters else None

    pool: list[CrypticClue] | None = None
    if focus_node is not None:
        focused = [c for c in corpus if c.node == focus_node]
        if focused:
            pool = focused
    if pool is None:
        by_node: dict[str, list[CrypticClue]] = {}
        for c in corpus:
            by_node.setdefault(c.node, []).append(c)
        chosen = _select_adaptive_node(state, by_node, ts, last_node, picker)
        pool = by_node[chosen] if chosen is not None else list(corpus)
    return _pick_clue_from_pool(
        state,
        pool,
        solved_ids=solved_ids,
        recent_ids=recent_ids,
        last_setter=last_setter,
        picker=picker,
    )


@dataclass
class CrypticRound:
    clue: CrypticClue
    channel_id: int
    started_by_id: int
    started_by_name: str
    focus_node: str | None = None
    show_definition: bool = False
    show_trick: bool = False
    show_rule: bool = False
    revealed_indices: set[int] = field(default_factory=set)
    solved: bool = False
    revealed: bool = False
    solver_name: str = ""
    attempts: int = 0
    message_id: int | None = None
    messages_since_board: int = 0
    last_activity: float = field(default_factory=time.monotonic)

    @property
    def over(self) -> bool:
        return self.solved or self.revealed

    def quality_score(self) -> float:
        hints = (
            int(self.show_definition)
            + int(self.show_trick)
            + int(self.show_rule)
            + (1 if self.revealed_indices else 0)
        )
        if hints == 0:
            return 1.0
        if hints == 1:
            return 0.75
        return 0.45

    def pattern_display(self) -> str:
        if self.over:
            return " ".join(self.clue.answer)
        return " ".join(
            ch if i in self.revealed_indices else "_"
            for i, ch in enumerate(self.clue.answer)
        )


def _render_active_body(
    rnd: CrypticRound, node: SyllabusNode, *, notice: str
) -> list[str]:
    clue = rnd.clue
    lines = [f"`{rnd.pattern_display()}`"]
    hint_bits: list[str] = []
    if rnd.show_definition:
        hint_bits.append(f"**Definition:** {clue.definition}")
    if rnd.show_trick or rnd.show_rule:
        hint_bits.append(f"**Trick:** {node.title}")
    if rnd.show_rule:
        hint_bits.append(f"**Rule:** {node.rule}")
    if hint_bits:
        lines.append("\n".join(hint_bits))
    footer = (
        f"-# {notice}"
        if notice
        else "-# Type the answer in chat, or tap Definition / Trick / Rule."
    )
    lines.append(footer)
    return lines


def _render_finished_body(
    rnd: CrypticRound, node: SyllabusNode, *, notice: str
) -> list[str]:
    clue = rnd.clue
    lines = [
        f"**Definition:** {clue.definition} · **Trick:** {node.title}",
        f"**Rule:** {node.rule}",
        clue.explanation,
    ]
    eq = format_parse_equation(clue.parse) if clue.parse else clue.parse_equation
    if eq:
        lines.append(f"`{eq}`")
    if notice:
        lines.append(f"-# {notice}")
    return lines


def render_round(rnd: CrypticRound, *, notice: str = "") -> str:
    """Render a crisp, low-word-count Discord card for an active or finished clue."""
    clue = rnd.clue
    node = NODE_BY_ID[clue.node]
    if rnd.solved:
        who = rnd.solver_name or "Solved"
        header = f"✅ **{who}** got **{clue.answer}** · {clue.setter}"
    elif rnd.revealed:
        header = f"🔎 **{clue.answer}** · {clue.setter}"
    else:
        mode = f" · {node.short_title}" if rnd.focus_node else ""
        header = f"🧩 **Cryptic** · {clue.setter} · {len(clue.answer)} letters{mode}"
    body = (
        _render_active_body(rnd, node, notice=notice)
        if not rnd.over
        else _render_finished_body(rnd, node, notice=notice)
    )
    return "\n".join([header, f"> {clue.clue}", *body])


def render_trick_list(corpus: tuple[CrypticClue, ...]) -> str:
    counts: dict[str, int] = {}
    for c in corpus:
        counts[c.node] = counts.get(c.node, 0) + 1
    tier_labels = {1: "Tier 1", 2: "Tier 2", 3: "Tier 3"}
    lines = ["🧩 **Cryptic tricks** — run `?cryptic <trick>` or pick from the menu:"]
    for tier in (1, 2, 3):
        items = [
            f"`{n.id}` ({counts.get(n.id, 0)})"
            for n in SYLLABUS_NODES
            if n.tier == tier and counts.get(n.id, 0) > 0
        ]
        lines.append(f"**{tier_labels[tier]}:** " + ", ".join(items))
    lines.append("-# Use `?cryptic auto` to return to adaptive difficulty.")
    return "\n".join(lines)
