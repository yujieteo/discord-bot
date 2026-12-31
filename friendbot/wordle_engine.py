"""Wordle scoring, Bellman tree tracing, Bayesian adversary tracking, and live solver.

Ported from wordle-solver (src/engine.ts).
"""

from __future__ import annotations

import json
import math
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from friendbot import fast
from friendbot.wordle_exact import (
    ExactSolveResult,
    ExactWordleCache,
    default_cache_dir,
)
from friendbot.wordle_exact import is_available as exact_is_available
from friendbot.wordle_rank import (
    ADVERSARY_HYPOTHESES,
    ALL_GREEN,
    ALL_GREEN_INT,
    BAYES_ANCHOR_GUESSES,
    PATTERNS,
    UNIFORM_BAYES_WEIGHTS,
    AdversaryHypothesis,
    LiveStrategy,
    LiveSuggestion,
    compute_score,
    compute_score_int,
    int_from_pattern,
    pattern_from_int,
    rank_live_guesses,
)

__all__ = [
    "ADVERSARY_HYPOTHESES",
    "ALL_GREEN",
    "ALL_GREEN_INT",
    "ALL_GUESSES_DICT",
    "BAYES_ANCHOR_GUESSES",
    "DATA_DIR",
    "DEFAULT_DICT",
    "EMOJI_BY_DIGIT",
    "PATTERNS",
    "TILE_MAP",
    "UNIFORM_BAYES_WEIGHTS",
    "AdversaryHypothesis",
    "BayesBelief",
    "CompactTree",
    "DictionaryMeta",
    "ExactSolveResult",
    "LiveStrategy",
    "LiveSuggestion",
    "SubtreeStats",
    "TreeGroup",
    "TreeMeta",
    "WordleBank",
    "bayes_posterior",
    "compute_score",
    "compute_score_int",
    "compute_subtree_stats",
    "create_bayes_belief",
    "default_bank",
    "filter_candidates",
    "filter_hard_allowed",
    "format_pattern_emoji",
    "hard_compatible",
    "int_from_pattern",
    "parse_pattern",
    "partition_words",
    "pattern_from_int",
    "rank_live_guesses",
    "tree_guess",
    "tree_step",
    "update_bayes_belief",
]

type CompactTree = str | tuple[str, dict[str, "CompactTree"]]
type TreeGroup = Literal["avg", "adv", "luck", "hard", "adv-hard", "luck-hard"]

DEFAULT_DICT = "nyt-3209"
ALL_GUESSES_DICT = "all-14855"
DATA_DIR = Path(__file__).resolve().parent.parent / "wordle"

TILE_MAP: dict[str, str] = {
    "0": "0",
    "b": "0",
    "x": "0",
    "w": "0",
    ".": "0",
    "-": "0",
    "_": "0",
    "⬛": "0",
    "⬜": "0",
    "▪": "0",
    "▫": "0",
    "1": "1",
    "y": "1",
    "🟨": "1",
    "🟦": "1",
    "2": "2",
    "g": "2",
    "🟩": "2",
    "🟧": "2",
}
EMOJI_BY_DIGIT: dict[str, str] = {"0": "⬛", "1": "🟨", "2": "🟩"}


@dataclass(frozen=True, slots=True)
class BayesBelief:
    log_l: dict[AdversaryHypothesis, float]
    turns: int = 0
    games: int = 0


@dataclass(frozen=True, slots=True)
class TreeMeta:
    file: str
    dict_id: str
    group: str
    hard: bool
    word: str
    label: str
    words: int
    total: int
    avg: float
    max_depth: int
    counts: tuple[int, ...]
    stoch_exp: float | None = None
    p4: float | None = None
    exact: bool = False


@dataclass(frozen=True, slots=True)
class DictionaryMeta:
    dict_id: str
    label: str
    words: int
    file: str
    note: str


@dataclass(frozen=True, slots=True)
class SubtreeStats:
    words: int
    total: int
    avg: float
    max_depth: int
    worst_count: int
    colorings: int
    worst_patterns: frozenset[str]


def create_bayes_belief() -> BayesBelief:
    return BayesBelief(
        log_l={h: 0.0 for h in ADVERSARY_HYPOTHESES},
        turns=0,
        games=0,
    )


def bayes_posterior(belief: BayesBelief) -> dict[AdversaryHypothesis, float]:
    max_ll = max(belief.log_l[h] for h in ADVERSARY_HYPOTHESES)
    exps: dict[AdversaryHypothesis, float] = {}
    z = 0.0
    for h in ADVERSARY_HYPOTHESES:
        e = math.exp(belief.log_l[h] - max_ll)
        exps[h] = e
        z += e
    if z <= 0.0:
        return dict(UNIFORM_BAYES_WEIGHTS)
    return {h: exps[h] / z for h in ADVERSARY_HYPOTHESES}


def parse_pattern(raw: str) -> str | None:
    cleaned = raw.strip().replace("\ufe0f", "")
    digits: list[str] = []
    for ch in cleaned:
        if ch.isspace():
            continue
        mapped = TILE_MAP.get(ch.lower())
        if mapped is None:
            return None
        digits.append(mapped)
    if len(digits) != 5:
        return None
    return "".join(digits)


def format_pattern_emoji(pat: str) -> str:
    return "".join(EMOJI_BY_DIGIT.get(ch, "⬛") for ch in pat)


def hard_compatible(candidate: str, prev_guess: str, pattern: str) -> bool:
    needed = [0] * 26
    for i in range(5):
        t = pattern[i]
        ch = ord(prev_guess[i]) - 97
        if t == "2":
            if candidate[i] != prev_guess[i]:
                return False
            if 0 <= ch < 26:
                needed[ch] += 1
        elif t == "1" and 0 <= ch < 26:
            needed[ch] += 1
    have = [0] * 26
    for i in range(5):
        ch = ord(candidate[i]) - 97
        if 0 <= ch < 26:
            have[ch] += 1
    for i in range(5):
        ch = ord(prev_guess[i]) - 97
        if 0 <= ch < 26 and have[ch] < needed[ch]:
            return False
    return True


def filter_candidates(words: Sequence[str], guess: str, pattern: str) -> list[str]:
    target = int_from_pattern(pattern)
    if len(words) >= 32 and len(guess) == 5 and fast.is_available():
        packed = fast.wordle_pack_candidates(words)
        idxs = fast.wordle_filter_indices(packed, len(words), guess, target)
        if idxs is not None:
            return [words[i] for i in idxs]
    return [w for w in words if compute_score_int(w, guess) == target]


def filter_hard_allowed(
    words: Sequence[str], history: Sequence[tuple[str, str]]
) -> list[str]:
    if not history:
        return list(words)
    return [w for w in words if all(hard_compatible(w, g, p) for g, p in history)]


def partition_words(words: Sequence[str], guess: str) -> dict[str, list[str]]:
    buckets: dict[str, list[str]] = {}
    for w in words:
        buckets.setdefault(compute_score(w, guess), []).append(w)
    return buckets


def update_bayes_belief(
    belief: BayesBelief,
    candidates: Sequence[str],
    guess: str,
    observed_pattern: str,
) -> BayesBelief:
    if len(candidates) <= 1 or observed_pattern == ALL_GREEN:
        return belief
    obs_int = int_from_pattern(observed_pattern)
    counts = [0] * PATTERNS
    non_win_count = sum_linear = max_b = 0
    for cand in candidates:
        p = compute_score_int(cand, guess)
        if p == ALL_GREEN_INT:
            continue
        c = counts[p] + 1
        counts[p] = c
        if c == 1:
            non_win_count += 1
        sum_linear += 1
        if c > max_b:
            max_b = c
    obs_count = counts[obs_int]
    if non_win_count <= 1 or obs_count == 0:
        return belief
    sizes = sorted((c for c in counts if c > 0), reverse=True)
    sum_sq = sum(c * c for c in sizes)
    max_ties = sum(1 for c in sizes if c == max_b)
    top_k = min(3, len(sizes))
    third_threshold = sizes[top_k - 1] if top_k > 0 else 1
    top_count = sum(1 for s in sizes if s >= third_threshold)

    eps = 1e-6
    probs: dict[AdversaryHypothesis, float] = {
        "uniform": 1.0 / non_win_count,
        "linear": obs_count / sum_linear,
        "weighted": (obs_count * obs_count) / sum_sq,
        "top3": (1.0 / top_count) if obs_count >= third_threshold else eps,
        "greedy": (1.0 / max_ties) if obs_count == max_b else eps,
    }
    return BayesBelief(
        log_l={
            h: belief.log_l[h] + math.log(max(eps, probs[h]))
            for h in ADVERSARY_HYPOTHESES
        },
        turns=belief.turns + 1,
        games=belief.games,
    )


def _decode_tree(raw: object) -> CompactTree:
    if isinstance(raw, str):
        return raw
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError("Invalid Wordle tree node")
    raw_children = raw[1]
    if not isinstance(raw_children, dict):
        raise ValueError("Invalid Wordle tree children")
    return (
        str(raw[0]),
        {str(k): _decode_tree(v) for k, v in raw_children.items()},
    )


def tree_guess(node: CompactTree) -> str:
    return node if isinstance(node, str) else node[0]


def tree_step(node: CompactTree, pattern: str) -> CompactTree | None:
    if isinstance(node, str):
        return None
    return node[1].get(pattern)


def _trace_answer(root: CompactTree, answer: str) -> tuple[int, str]:
    cur: CompactTree = root
    depth = 0
    first_pat = ""
    while True:
        depth += 1
        guess = cur if isinstance(cur, str) else cur[0]
        pat = compute_score(answer, guess)
        if depth == 1:
            first_pat = pat
        if pat == ALL_GREEN or isinstance(cur, str):
            break
        nxt = cur[1].get(pat)
        if nxt is None:
            break
        cur = nxt
    return depth, first_pat


def compute_subtree_stats(node: CompactTree, candidates: Sequence[str]) -> SubtreeStats:
    if isinstance(node, str):
        return SubtreeStats(
            words=1,
            total=1,
            avg=1.0,
            max_depth=1,
            worst_count=1,
            colorings=1,
            worst_patterns=frozenset({ALL_GREEN}),
        )
    total = max_depth = worst_count = 0
    first_patterns: set[str] = set()
    pat_max_depth: dict[str, int] = {}
    for cand in candidates:
        depth, first_pat = _trace_answer(node, cand)
        first_patterns.add(first_pat)
        total += depth
        if depth > pat_max_depth.get(first_pat, 0):
            pat_max_depth[first_pat] = depth
        if depth > max_depth:
            max_depth = depth
            worst_count = 1
        elif depth == max_depth:
            worst_count += 1
    worst_patterns = frozenset(p for p, d in pat_max_depth.items() if d == max_depth)
    words = len(candidates)
    return SubtreeStats(
        words=words,
        total=total,
        avg=(total / words) if words > 0 else 0.0,
        max_depth=max_depth,
        worst_count=worst_count,
        colorings=len(first_patterns),
        worst_patterns=worst_patterns,
    )


def _as_int(value: object, default: int = 0) -> int:
    return int(value) if isinstance(value, (int, float)) else default


def _as_float(value: object, default: float = 0.0) -> float:
    return float(value) if isinstance(value, (int, float)) else default


def _as_opt_float(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) else None


def _parse_manifest_dicts(raw: object) -> dict[str, DictionaryMeta]:
    out: dict[str, DictionaryMeta] = {}
    if not isinstance(raw, list):
        return out
    for item in raw:
        if not isinstance(item, dict):
            continue
        meta = DictionaryMeta(
            dict_id=str(item["id"]),
            label=str(item["label"]),
            words=_as_int(item["words"]),
            file=str(item["file"]),
            note=str(item.get("note", "")),
        )
        out[meta.dict_id] = meta
    return out


def _parse_manifest_trees(raw: object) -> tuple[TreeMeta, ...]:
    if not isinstance(raw, list):
        return ()
    trees: list[TreeMeta] = []
    for t in raw:
        if not isinstance(t, dict):
            continue
        raw_counts = t.get("counts", ())
        counts = (
            tuple(_as_int(c) for c in raw_counts)
            if isinstance(raw_counts, list)
            else ()
        )
        trees.append(
            TreeMeta(
                file=str(t["file"]),
                dict_id=str(t["dict"]),
                group=str(t["group"]),
                hard=bool(t["hard"]),
                word=str(t["word"]),
                label=str(t.get("label", "")),
                words=_as_int(t["words"]),
                total=_as_int(t["total"]),
                avg=_as_float(t["avg"]),
                max_depth=_as_int(t["maxDepth"]),
                counts=counts,
                stoch_exp=_as_opt_float(t.get("stochExp")),
                p4=_as_opt_float(t.get("p4")),
                exact=bool(t.get("exact", False)),
            )
        )
    return tuple(trees)


class WordleBank:
    """Loads packaged NYT dictionaries, verified trees, and exact minisum cache."""

    def __init__(
        self,
        data_dir: Path = DATA_DIR,
        *,
        exact_cache_dir: Path | None = None,
    ) -> None:
        self.data_dir = data_dir
        manifest_obj: object = json.loads(
            (data_dir / "manifest.json").read_text(encoding="utf-8")
        )
        manifest_raw = manifest_obj if isinstance(manifest_obj, dict) else {}
        self.as_of: str = str(manifest_raw.get("asOf", ""))
        self.updated_at: str = str(manifest_raw.get("updatedAt", ""))
        self.dictionaries: dict[str, DictionaryMeta] = _parse_manifest_dicts(
            manifest_raw.get("dictionaries")
        )
        self.trees: tuple[TreeMeta, ...] = _parse_manifest_trees(
            manifest_raw.get("trees")
        )
        self._words_cache: dict[str, tuple[str, ...]] = {}
        self._tree_cache: dict[str, CompactTree] = {}
        self._valid_guess_set: frozenset[str] | None = None
        self.exact_cache = ExactWordleCache(
            exact_cache_dir
            if exact_cache_dir is not None
            else default_cache_dir(data_dir)
        )

    def supports_exact(self, dict_id: str) -> bool:
        return (
            dict_id in self.dictionaries
            and dict_id != ALL_GUESSES_DICT
            and exact_is_available()
        )

    def solve_exact_starter(
        self,
        dict_id: str,
        starter: str,
        *,
        hard: bool = False,
        max_depth: int = 6,
    ) -> ExactSolveResult | None:
        if not self.supports_exact(dict_id):
            return None
        guesses_meta = self.dictionaries.get(ALL_GUESSES_DICT)
        answers_meta = self.dictionaries.get(dict_id)
        if guesses_meta is None or answers_meta is None:
            return None
        return self.exact_cache.solve_starter(
            dict_id,
            self.data_dir / guesses_meta.file,
            self.data_dir / answers_meta.file,
            starter,
            hard=hard,
            max_depth=max_depth,
        )

    def solve_exact_subset(
        self,
        dict_id: str,
        candidates: Sequence[str],
        history: Sequence[tuple[str, str]] = (),
        *,
        hard: bool = False,
        max_depth: int = 6,
    ) -> ExactSolveResult | None:
        if not self.supports_exact(dict_id):
            return None
        guesses_meta = self.dictionaries.get(ALL_GUESSES_DICT)
        answers_meta = self.dictionaries.get(dict_id)
        if guesses_meta is None or answers_meta is None:
            return None
        return self.exact_cache.solve_subset(
            dict_id,
            self.data_dir / guesses_meta.file,
            self.data_dir / answers_meta.file,
            candidates,
            history,
            hard=hard,
            max_depth=max_depth,
        )

    def words_for(self, dict_id: str) -> tuple[str, ...]:
        cached = self._words_cache.get(dict_id)
        if cached is not None:
            return cached
        meta = self.dictionaries.get(dict_id) or self.dictionaries[DEFAULT_DICT]
        lines = (self.data_dir / meta.file).read_text(encoding="utf-8").splitlines()
        words = tuple(w.strip().lower() for w in lines if len(w.strip()) == 5)
        self._words_cache[dict_id] = words
        return words

    def valid_guesses(self) -> tuple[str, ...]:
        return self.words_for(ALL_GUESSES_DICT)

    def is_valid_guess(self, word: str) -> bool:
        if self._valid_guess_set is None:
            self._valid_guess_set = frozenset(self.valid_guesses())
        return word.lower() in self._valid_guess_set

    def load_tree(self, filename: str) -> CompactTree:
        cached = self._tree_cache.get(filename)
        if cached is not None:
            return cached
        zip_path = self.data_dir / "trees.zip"
        with zipfile.ZipFile(zip_path, "r") as zf:
            raw: object = json.loads(zf.read(filename).decode("utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid tree file {filename}")
        tree = _decode_tree(raw["tree"])
        self._tree_cache[filename] = tree
        return tree

    def trees_matching(
        self,
        dict_id: str,
        strategy: LiveStrategy,
        *,
        hard: bool = False,
    ) -> list[TreeMeta]:
        if strategy == "avg":
            group = "hard" if hard else "avg"
            return [t for t in self.trees if t.dict_id == dict_id and t.group == group]
        if strategy == "minimax":
            group = "adv-hard" if hard else "adv"
            return [t for t in self.trees if t.dict_id == dict_id and t.group == group]
        if strategy in {"greedy", "weighted", "top3", "uniform", "p3"}:
            group = "luck-hard" if hard else "luck"
            prefix = f"{dict_id}.{group}.{strategy}."
            return [t for t in self.trees if t.file.startswith(prefix)]
        return []

    def pick_tree(
        self,
        dict_id: str,
        strategy: LiveStrategy,
        *,
        hard: bool = False,
        starter: str = "",
    ) -> TreeMeta | None:
        matches = self.trees_matching(dict_id, strategy, hard=hard)
        if starter:
            wanted = starter.lower()
            for t in matches:
                if t.word == wanted:
                    return t
            if strategy == "avg":
                for t in self.trees:
                    if t.dict_id == dict_id and t.hard == hard and t.word == wanted:
                        return t
            return None
        return matches[0] if matches else None


@lru_cache(maxsize=1)
def default_bank() -> WordleBank:
    return WordleBank()
