"""Dedicated SQLite WAL + FTS5 local index and HTTP cache for universal search."""
# ruff: noqa: RUF001

from __future__ import annotations

import json
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from friendbot.search_ref_seed import STARTER_REF_UNITS
from friendbot.search_refs import RefUnit

SEARCH_SCHEMA = """
CREATE TABLE IF NOT EXISTS search_docs (
    id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    external_id TEXT NOT NULL,
    title TEXT NOT NULL,
    norm_title TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    url TEXT NOT NULL DEFAULT '',
    tags_text TEXT NOT NULL DEFAULT '',
    license TEXT NOT NULL DEFAULT '',
    updated_at INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_search_docs_source_ext
    ON search_docs (source_id, external_id);
CREATE INDEX IF NOT EXISTS idx_search_docs_norm_title
    ON search_docs (norm_title, source_id);
CREATE VIRTUAL TABLE IF NOT EXISTS search_docs_fts USING fts5(
    doc_id UNINDEXED,
    source_id UNINDEXED,
    title,
    summary,
    tags_text,
    tokenize = 'unicode61'
);
CREATE VIRTUAL TABLE IF NOT EXISTS search_docs_trgm USING fts5(
    doc_id UNINDEXED,
    source_id UNINDEXED,
    title,
    tags_text,
    tokenize = 'trigram'
);
CREATE TABLE IF NOT EXISTS oeis_sequences (
    a_number TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    stripped TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS pibase_spaces (
    space_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS pibase_properties (
    prop_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    aliases_json TEXT NOT NULL DEFAULT '[]',
    description TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS pibase_traits (
    space_id TEXT NOT NULL,
    prop_id TEXT NOT NULL,
    holds INTEGER NOT NULL CHECK (holds IN (0, 1)),
    PRIMARY KEY (space_id, prop_id)
);
CREATE INDEX IF NOT EXISTS idx_pibase_traits_prop
    ON pibase_traits (prop_id, holds);
CREATE TABLE IF NOT EXISTS http_cache (
    cache_key TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    url TEXT NOT NULL,
    status INTEGER NOT NULL,
    etag TEXT,
    last_modified TEXT,
    body TEXT NOT NULL,
    fetched_at INTEGER NOT NULL,
    expires_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_http_cache_exp
    ON http_cache (expires_at);
CREATE TABLE IF NOT EXISTS sync_meta (
    source_id TEXT PRIMARY KEY,
    doc_count INTEGER NOT NULL DEFAULT 0,
    synced_at INTEGER NOT NULL DEFAULT 0,
    detail TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS user_math_style (
    user_id INTEGER PRIMARY KEY,
    theme TEXT NOT NULL DEFAULT '',
    math_font TEXT NOT NULL DEFAULT '',
    text_font TEXT NOT NULL DEFAULT '',
    updated_at INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS user_math_macros (
    user_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    expansion TEXT NOT NULL,
    updated_at INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, name)
);
CREATE TABLE IF NOT EXISTS user_math_preamble (
    user_id INTEGER NOT NULL,
    mode TEXT NOT NULL,
    preamble TEXT NOT NULL,
    updated_at INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, mode)
);
CREATE TABLE IF NOT EXISTS ref_units (
    unit_id TEXT PRIMARY KEY,
    book_id TEXT NOT NULL,
    book_title TEXT NOT NULL,
    unit_kind TEXT NOT NULL,
    unit_number TEXT NOT NULL,
    title TEXT NOT NULL,
    norm_title TEXT NOT NULL,
    defined_terms TEXT NOT NULL DEFAULT '',
    statement TEXT NOT NULL DEFAULT '',
    citation TEXT NOT NULL DEFAULT '',
    url TEXT NOT NULL DEFAULT '',
    page_num INTEGER,
    license TEXT NOT NULL DEFAULT '',
    updated_at INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_ref_units_book_num
    ON ref_units (book_id, unit_number);
CREATE VIRTUAL TABLE IF NOT EXISTS ref_units_fts USING fts5(
    unit_id UNINDEXED,
    book_id UNINDEXED,
    defined_terms,
    title,
    statement,
    tokenize = 'unicode61'
);
CREATE VIRTUAL TABLE IF NOT EXISTS ref_units_trgm USING fts5(
    unit_id UNINDEXED,
    book_id UNINDEXED,
    defined_terms,
    title,
    tokenize = 'trigram'
);
"""

_FTS_TOKEN_RE = re.compile(r"[0-9A-Za-z_]+")


@dataclass(frozen=True, slots=True)
class IndexedDoc:
    doc_id: str
    source_id: str
    external_id: str
    title: str
    summary: str
    url: str
    tags_text: str = ""
    license: str = ""


@dataclass(frozen=True, slots=True)
class CachedHttpEntry:
    cache_key: str
    source_id: str
    url: str
    status: int
    etag: str | None
    last_modified: str | None
    body: str
    fetched_at: int
    expires_at: int


@dataclass(frozen=True, slots=True)
class SyncStatus:
    source_id: str
    doc_count: int
    synced_at: int
    detail: str


@dataclass(frozen=True, slots=True)
class PiBaseMatch:
    space_id: str
    name: str
    description: str
    url: str


# Compact built-in starter seed so Tier A works out-of-the-box before first `?s sync`
_STARTER_DOCS: tuple[IndexedDoc, ...] = (
    # OEIS iconic sequences
    IndexedDoc(
        "oeis:A000108",
        "oeis",
        "A000108",
        "A000108 — Catalan numbers",
        "Catalan numbers: C(n) = binomial(2n,n)/(n+1) = (2n)!/(n!(n+1)!). "
        "Terms: 1, 1, 2, 5, 14, 42, 132, 429, 1430, 4862.",
        "https://oeis.org/A000108",
        "A000108 catalan 1,1,2,5,14,42,132,429",
        "OEIS End-User License",
    ),
    IndexedDoc(
        "oeis:A000040",
        "oeis",
        "A000040",
        "A000040 — The prime numbers",
        "The prime numbers: 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47.",
        "https://oeis.org/A000040",
        "A000040 primes 2,3,5,7,11,13,17,19",
        "OEIS End-User License",
    ),
    IndexedDoc(
        "oeis:A000045",
        "oeis",
        "A000045",
        "A000045 — Fibonacci numbers",
        "Fibonacci numbers: F(n) = F(n-1) + F(n-2) with F(0) = 0, F(1) = 1. "
        "Terms: 0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89.",
        "https://oeis.org/A000045",
        "A000045 fibonacci 0,1,1,2,3,5,8,13,21,34",
        "OEIS End-User License",
    ),
    # Stacks Project iconic tags
    IndexedDoc(
        "stacks:001A",
        "stacks",
        "001A",
        "Tag 001A — Stacks Project (categories-section-categories)",
        "Categories, functors, and natural transformations (Stacks Project Tag 001A).",
        "https://stacks.math.columbia.edu/tag/001A",
        "001A categories functors",
        "GFDL · Stacks Project",
    ),
    IndexedDoc(
        "stacks:02LX",
        "stacks",
        "02LX",
        "Tag 02LX — Stacks Project (schemes-lemma-affine-open-basis)",
        "Standard affine open basis for a scheme (Stacks Project Tag 02LX).",
        "https://stacks.math.columbia.edu/tag/02LX",
        "02LX scheme affine open",
        "GFDL · Stacks Project",
    ),
    IndexedDoc(
        "stacks:000B",
        "stacks",
        "000B",
        "Tag 000B — Stacks Project (algebra-section-rings)",
        "Rings, ideals, and Noetherian rings (Stacks Project Tag 000B).",
        "https://stacks.math.columbia.edu/tag/000B",
        "000B ring noetherian algebra",
        "GFDL · Stacks Project",
    ),
    # Adjectives Project (algebraic geometry)
    IndexedDoc(
        "adjectives:separated",
        "adjectives",
        "separated",
        "Separated morphism (Adjectives Project)",
        "A morphism f: X → S of schemes is separated if its diagonal "
        "Δ_{X/S}: X → X ×_S X is a closed immersion. Implies quasi-separated; "
        "proper = separated + finite type + universally closed.",
        "https://adjectivesproject.org/",
        "separated proper quasi-separated scheme morphism",
        "MIT · Adjectives Project",
    ),
    IndexedDoc(
        "adjectives:proper",
        "adjectives",
        "proper",
        "Proper morphism (Adjectives Project)",
        "A morphism of schemes that is separated, of finite type, and "
        "universally closed. Finite morphisms are proper; proper + affine "
        "implies finite.",
        "https://adjectivesproject.org/",
        "proper separated finite type universally closed scheme",
        "MIT · Adjectives Project",
    ),
    IndexedDoc(
        "adjectives:etale",
        "adjectives",
        "etale",
        "Étale morphism (Adjectives Project)",
        "A morphism of schemes that is flat and unramified (equivalently "
        "smooth of relative dimension 0). Locally of finite presentation and "
        "formally étale.",
        "https://adjectivesproject.org/",
        "etale étale smooth flat unramified",
        "MIT · Adjectives Project",
    ),
    # Computability / Reverse Mathematics Zoo (ericastor/rmzoo)
    IndexedDoc(
        "rmzoo:RT22",
        "rmzoo",
        "RT^2_2",
        "RT²₂ — Ramsey's Theorem for Pairs (RM Zoo)",
        "Every 2-coloring of pairs of natural numbers has an infinite "
        "homogeneous set. Incomparable with WKL₀ over RCA₀; implies ADS, "
        "CAC, COH, and SRT²₂.",
        "https://rmzoo.math.uconn.edu/",
        "RT^2_2 RT22 ramsey pairs reverse mathematics computability",
        "MIT · RM Zoo",
    ),
    IndexedDoc(
        "rmzoo:WKL0",
        "rmzoo",
        "WKL_0",
        "WKL₀ — Weak König's Lemma (RM Zoo)",
        "RCA₀ plus every infinite binary tree has an infinite path. "
        "Equivalent over RCA₀ to Heine-Borel compactness of [0,1], "
        "Gödel completeness, and Brouwer fixed-point theorem.",
        "https://rmzoo.math.uconn.edu/",
        "WKL0 WKL_0 weak konig lemma big five",
        "MIT · RM Zoo",
    ),
    IndexedDoc(
        "rmzoo:ADS",
        "rmzoo",
        "ADS",
        "ADS — Ascending/Descending Sequence (RM Zoo)",
        "Every infinite linear order has an infinite ascending or descending "
        "sequence. Implied by RT²₂ and CAC; does not imply WKL₀ over RCA₀.",
        "https://rmzoo.math.uconn.edu/",
        "ADS ascending descending sequence computability zoo",
        "MIT · RM Zoo",
    ),
    # Complexity Zoo (Timeroot/ZooClasses)
    IndexedDoc(
        "czoo:BQP",
        "czoo",
        "BQP",
        "BQP — Bounded-Error Quantum Polynomial Time (Complexity Zoo)",
        "Decision problems solvable by a uniform family of polynomial-size "
        "quantum circuits with error probability ≤ 1/3. "
        "Known inclusions: P ⊆ BPP ⊆ BQP ⊆ AWPP ⊆ PP ⊆ PSPACE.",
        "https://complexityzoo.net/Complexity_Zoo:B#bqp",
        "BQP quantum polynomial complexity class",
        "Complexity Zoo",
    ),
    IndexedDoc(
        "czoo:PSPACE",
        "czoo",
        "PSPACE",
        "PSPACE — Polynomial Space (Complexity Zoo)",
        "Decision problems solvable by a deterministic Turing machine using "
        "polynomial space. Equals NPSPACE (Savitch) and IP (Shamir). "
        "Contains P, NP, PH, BQP, PP.",
        "https://complexityzoo.net/Complexity_Zoo:P#pspace",
        "PSPACE NPSPACE IP complexity class",
        "Complexity Zoo",
    ),
    IndexedDoc(
        "czoo:QMA",
        "czoo",
        "QMA",
        "QMA — Quantum Merlin-Arthur (Complexity Zoo)",
        "Quantum analog of NP/MA: polynomial-time quantum verifier with a "
        "polynomial-size quantum witness state. BQP ⊆ QMA ⊆ PP ⊆ PSPACE; "
        "k-Local Hamiltonian is QMA-complete.",
        "https://complexityzoo.net/Complexity_Zoo:Q#qma",
        "QMA quantum merlin arthur complexity class",
        "Complexity Zoo",
    ),
    # ISGCI Graph Classes
    IndexedDoc(
        "isgci:chordal",
        "isgci",
        "gc_32",
        "Chordal graphs (ISGCI)",
        "Graphs with no induced cycle of length ≥ 4 (triangulated graphs). "
        "Equivalent to intersection graphs of subtrees of a tree; subset of "
        "perfect graphs. Recognition, coloring, max clique, and independent "
        "set are linear-time.",
        "https://www.graphclasses.org/classes/gc_32.html",
        "chordal triangulated perfect graph class",
        "ISGCI",
    ),
    IndexedDoc(
        "isgci:cograph",
        "isgci",
        "gc_151",
        "Cographs (ISGCI)",
        "P₄-free graphs (complement-reducible graphs). Closed under "
        "complementation and disjoint union; subset of distance-hereditary, "
        "permutation, and perfect graphs.",
        "https://www.graphclasses.org/classes/gc_151.html",
        "cograph P4-free graph class",
        "ISGCI",
    ),
    # nLab iconic entries
    IndexedDoc(
        "nlab:topos",
        "nlab",
        "topos",
        "topos (nLab)",
        "A category that behaves like the category of sheaves of sets on a "
        "site (Grothendieck topos), or more generally an elementary topos: "
        "finitely complete, cartesian closed, with subobject classifier Ω.",
        "https://ncatlab.org/nlab/show/topos",
        "topos sheaf grothendieck elementary category theory",
        "nLab",
    ),
    IndexedDoc(
        "nlab:sheaf",
        "nlab",
        "sheaf",
        "sheaf (nLab)",
        "A presheaf F: Cᵒᵖ → Set satisfying the descent (gluing) condition "
        "on all covering families of a Grothendieck topology on C.",
        "https://ncatlab.org/nlab/show/sheaf",
        "sheaf presheaf descent site topology",
        "nLab",
    ),
    IndexedDoc(
        "nlab:ring",
        "nlab",
        "ring",
        "ring (nLab)",
        "A monoid object in the monoidal category (Ab, ⊗, ℤ) of abelian "
        "groups; equivalently, a set with abelian group addition and "
        "associative unital multiplication distributing over addition.",
        "https://ncatlab.org/nlab/show/ring",
        "ring monoid abelian algebra",
        "nLab",
    ),
    IndexedDoc(
        "nlab:kernel",
        "nlab",
        "kernel",
        "kernel (nLab)",
        "In a pointed category, the equalizer of a morphism f: A → B and the "
        "zero morphism 0: A → B. Generalizes group/ring/module kernels.",
        "https://ncatlab.org/nlab/show/kernel",
        "kernel equalizer pointed category algebra",
        "nLab",
    ),
)

_STARTER_OEIS: tuple[tuple[str, str, str], ...] = (
    ("A000108", "Catalan numbers", ",1,1,2,5,14,42,132,429,1430,4862,16796,"),
    ("A000040", "The prime numbers", ",2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,"),
    ("A000045", "Fibonacci numbers", ",0,1,1,2,3,5,8,13,21,34,55,89,144,233,"),
    ("A000079", "Powers of 2: a(n) = 2^n", ",1,2,4,8,16,32,64,128,256,512,1024,"),
)

_STARTER_PIBASE_PROPS: tuple[tuple[str, str, tuple[str, ...], str], ...] = (
    (
        "P000003",
        "T2",
        ("hausdorff", "t2"),
        "Distinct points have disjoint open neighborhoods.",
    ),
    ("P000016", "Compact", ("compact",), "Every open cover has a finite subcover."),
    (
        "P000036",
        "Connected",
        ("connected",),
        "Cannot be partitioned into two nonempty disjoint open sets.",
    ),
    (
        "P000037",
        "Path connected",
        ("path connected", "path-connected"),
        "Any two points are joined by a continuous path.",
    ),
    (
        "P000053",
        "Metrizable",
        ("metrizable", "metric"),
        "Topology is induced by some metric.",
    ),
    (
        "P000019",
        "Locally compact",
        ("locally compact",),
        "Every point has a compact neighborhood.",
    ),
)

_STARTER_PIBASE_SPACES: tuple[tuple[str, str, str, dict[str, int]], ...] = (
    (
        "S000038",
        "Topologist's sine curve",
        "Closure of {(x, sin(1/x)) : x ∈ (0, 1]} in ℝ². "
        "Connected and compact, but not path connected.",
        {
            "P000003": 1,
            "P000016": 1,
            "P000036": 1,
            "P000037": 0,
            "P000053": 1,
            "P000019": 1,
        },
    ),
    (
        "S000042",
        "Closed ordinal space [0, ω₁]",
        "Order topology on ordinals ≤ ω₁. Compact Hausdorff (T₂) space that "
        "is not metrizable (not first countable at ω₁).",
        {
            "P000003": 1,
            "P000016": 1,
            "P000036": 0,
            "P000037": 0,
            "P000053": 0,
            "P000019": 1,
        },
    ),
    (
        "S000018",
        "Particular point topology on an infinite set",
        "Open sets are ∅ and subsets containing a fixed point p. "
        "Connected and path connected, but not T₂ (Hausdorff).",
        {
            "P000003": 0,
            "P000016": 0,
            "P000036": 1,
            "P000037": 1,
            "P000053": 0,
            "P000019": 1,
        },
    ),
    (
        "S000004",
        "Cofinite topology on an infinite set",
        "Open sets are ∅ and cofinite subsets. Compact and connected, "
        "but neither T₂ nor metrizable.",
        {
            "P000003": 0,
            "P000016": 1,
            "P000036": 1,
            "P000037": 0,
            "P000053": 0,
            "P000019": 1,
        },
    ),
    (
        "S000051",
        "Sorgenfrey line (lower limit topology)",
        "ℝ with basis {[a, b)}. Hausdorff (T₂) and separable, "
        "but neither compact nor metrizable.",
        {
            "P000003": 1,
            "P000016": 0,
            "P000036": 0,
            "P000037": 0,
            "P000053": 0,
            "P000019": 0,
        },
    ),
)


class SearchStore:
    """Dedicated SQLite WAL + FTS5 store for Tier A datasets and Tier B HTTP cache."""

    def __init__(self, path: Path | str) -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = None if path == ":memory:" else Path(path).resolve()
        self.db = sqlite3.connect(path)
        if path != ":memory:":
            self.db.execute("PRAGMA journal_mode=WAL").close()
            self.db.execute("PRAGMA synchronous=NORMAL").close()
            self.db.execute("PRAGMA busy_timeout=15000").close()
            self.db.execute("PRAGMA cache_size=-32768").close()
            self.db.execute("PRAGMA mmap_size=268435456").close()
            self.db.execute("PRAGMA temp_store=MEMORY").close()
        self.db.executescript(SEARCH_SCHEMA).close()
        self._seed_if_empty()

    def close(self) -> None:
        self.db.close()

    def _seed_if_empty(self) -> None:
        row = self.db.execute("SELECT COUNT(*) FROM search_docs").fetchone()
        now = int(time.time())
        if not (row and int(row[0]) > 0):
            by_src: dict[str, list[IndexedDoc]] = {}
            for doc in _STARTER_DOCS:
                by_src.setdefault(doc.source_id, []).append(doc)
            for src, docs in by_src.items():
                self.replace_source_docs(src, docs, detail="starter-seed", now=now)
            self.replace_oeis_sequences(_STARTER_OEIS, now=now)
            self.replace_pibase_data(
                _STARTER_PIBASE_PROPS, _STARTER_PIBASE_SPACES, now=now
            )
        ref_row = self.db.execute("SELECT COUNT(*) FROM ref_units").fetchone()
        if not (ref_row and int(ref_row[0]) > 0):
            by_book: dict[str, list[RefUnit]] = {}
            for unit in STARTER_REF_UNITS:
                by_book.setdefault(unit.book_id, []).append(unit)
            for bid, units in by_book.items():
                self.replace_ref_units(bid, units, detail="starter-seed", now=now)

    def replace_ref_units(
        self,
        book_id: str,
        units: list[RefUnit],
        *,
        detail: str = "",
        now: int | None = None,
    ) -> int:
        ts = int(time.time()) if now is None else now
        with self.db:
            self.db.execute(
                "DELETE FROM ref_units WHERE book_id = ?", (book_id,)
            ).close()
            self.db.execute(
                "DELETE FROM ref_units_fts WHERE book_id = ?", (book_id,)
            ).close()
            self.db.execute(
                "DELETE FROM ref_units_trgm WHERE book_id = ?", (book_id,)
            ).close()
            self.db.executemany(
                """
                INSERT OR REPLACE INTO ref_units (
                    unit_id, book_id, book_title, unit_kind, unit_number,
                    title, norm_title, defined_terms, statement, citation,
                    url, page_num, license, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        u.unit_id,
                        book_id,
                        u.book_title,
                        u.unit_kind,
                        u.unit_number,
                        u.title,
                        u.title.casefold(),
                        u.defined_terms,
                        u.statement,
                        u.citation,
                        u.url,
                        u.page_num,
                        u.license,
                        ts,
                    )
                    for u in units
                ],
            ).close()
            self.db.executemany(
                """
                INSERT INTO ref_units_fts (
                    unit_id, book_id, defined_terms, title, statement
                ) VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (u.unit_id, book_id, u.defined_terms, u.title, u.statement)
                    for u in units
                ],
            ).close()
            self.db.executemany(
                """
                INSERT INTO ref_units_trgm (
                    unit_id, book_id, defined_terms, title
                ) VALUES (?, ?, ?, ?)
                """,
                [(u.unit_id, book_id, u.defined_terms, u.title) for u in units],
            ).close()
            self.db.execute(
                """
                INSERT INTO sync_meta (source_id, doc_count, synced_at, detail)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(source_id) DO UPDATE SET
                    doc_count = excluded.doc_count,
                    synced_at = excluded.synced_at,
                    detail = excluded.detail
                """,
                (book_id, len(units), ts, detail),
            ).close()
        return len(units)

    def search_ref_units(
        self,
        query: str,
        *,
        book_id: str | None = None,
        strict_federated: bool = False,
        limit: int = 6,
    ) -> list[tuple[RefUnit, int, float]]:
        """Search theorem/def units; ``strict_federated`` blocks body-prose noise."""
        cleaned = query.strip()
        if not cleaned:
            return []
        low = cleaned.casefold()
        b_clause = "AND u.book_id = ?" if book_id else ""
        b_params: list[object] = [book_id] if book_id else []

        results: list[tuple[RefUnit, int, float]] = []
        seen: set[str] = set()

        def _row_to_unit(r: tuple[object, ...]) -> RefUnit:
            return RefUnit(
                unit_id=str(r[0]),
                book_id=str(r[1]),
                book_title=str(r[2]),
                unit_kind=str(r[3]),
                unit_number=str(r[4]),
                title=str(r[5]),
                defined_terms=str(r[6]),
                statement=str(r[7]),
                citation=str(r[8]),
                url=str(r[9]),
                page_num=None if r[10] is None else int(r[10]),  # type: ignore[arg-type]
                license=str(r[11]),
            )

        exact_rows = self.db.execute(
            f"""
            SELECT u.unit_id, u.book_id, u.book_title, u.unit_kind, u.unit_number,
                   u.title, u.defined_terms, u.statement, u.citation, u.url,
                   u.page_num, u.license
            FROM ref_units u
            WHERE (lower(u.unit_number) = ? OR u.norm_title = ?
                   OR lower(u.defined_terms) LIKE ?) {b_clause}
            ORDER BY CASE
                WHEN lower(u.unit_number) = ? THEN 0
                WHEN u.norm_title = ? THEN 1
                ELSE 2
            END, length(u.title) ASC
            LIMIT ?
            """,
            [low, low, f"%{low}%", *b_params, low, low, limit],
        ).fetchall()
        for r in exact_rows:
            u = _row_to_unit(r)
            if u.unit_id in seen:
                continue
            seen.add(u.unit_id)
            is_exact_id = u.unit_number.casefold() == low
            tier = 0 if is_exact_id else (1 if u.title.casefold() == low else 2)
            results.append((u, tier, 1.0 if is_exact_id else 0.90))

        tokens = _FTS_TOKEN_RE.findall(cleaned)
        if tokens and len(results) < limit:
            if strict_federated:
                col_expr = " AND ".join(
                    f'{{defined_terms title}} : "{t}"*' for t in tokens[:5]
                )
            else:
                col_expr = " AND ".join(f'"{t}"*' for t in tokens[:6])
            fts_rows = self.db.execute(
                f"""
                SELECT u.unit_id, u.book_id, u.book_title, u.unit_kind, u.unit_number,
                       u.title, u.defined_terms, u.statement, u.citation, u.url,
                       u.page_num, u.license,
                       bm25(ref_units_fts, 10.0, 5.0, 1.0) AS rank
                FROM ref_units_fts f
                JOIN ref_units u ON u.unit_id = f.unit_id
                WHERE ref_units_fts MATCH ? {b_clause}
                ORDER BY rank
                LIMIT ?
                """,
                [col_expr, *b_params, limit],
            ).fetchall()
            for idx, r in enumerate(fts_rows):
                u = _row_to_unit(r[:12])
                if u.unit_id in seen:
                    continue
                seen.add(u.unit_id)
                tier = 2 if strict_federated else 3
                results.append((u, tier, max(0.35, 0.84 - idx * 0.08)))

        if not strict_federated and len(low) >= 3 and len(results) < limit:
            esc = low.replace('"', '""')
            trgm_rows = self.db.execute(
                f"""
                SELECT u.unit_id, u.book_id, u.book_title, u.unit_kind, u.unit_number,
                       u.title, u.defined_terms, u.statement, u.citation, u.url,
                       u.page_num, u.license
                FROM ref_units_trgm f
                JOIN ref_units u ON u.unit_id = f.unit_id
                WHERE ref_units_trgm MATCH ? {b_clause}
                ORDER BY bm25(ref_units_trgm)
                LIMIT ?
                """,
                [f'"{esc}"', *b_params, limit],
            ).fetchall()
            for idx, r in enumerate(trgm_rows):
                u = _row_to_unit(r)
                if u.unit_id in seen:
                    continue
                seen.add(u.unit_id)
                results.append((u, 3, max(0.25, 0.65 - idx * 0.08)))

        return results[:limit]

    def replace_source_docs(
        self,
        source_id: str,
        docs: list[IndexedDoc],
        *,
        detail: str = "",
        now: int | None = None,
    ) -> int:
        ts = int(time.time()) if now is None else now
        preserved: dict[str, tuple[str, str]] = {}
        if source_id in {"nlab", "stacks"}:
            cur = self.db.execute(
                "SELECT external_id, title, summary FROM search_docs "
                "WHERE source_id = ?",
                (source_id,),
            )
            for ext_id, old_title, old_sum in cur.fetchall():
                s_sum = str(old_sum or "")
                if s_sum and not s_sum.startswith(
                    ("nLab page:", "Stacks Project Tag ")
                ):
                    preserved[str(ext_id)] = (str(old_title), s_sum)
            cur.close()
        if preserved:
            docs = [
                IndexedDoc(
                    doc_id=d.doc_id,
                    source_id=d.source_id,
                    external_id=d.external_id,
                    title=preserved[d.external_id][0]
                    if d.external_id in preserved
                    and d.summary.startswith(("nLab page:", "Stacks Project Tag "))
                    else d.title,
                    summary=preserved[d.external_id][1]
                    if d.external_id in preserved
                    and d.summary.startswith(("nLab page:", "Stacks Project Tag "))
                    else d.summary,
                    url=d.url,
                    tags_text=d.tags_text,
                    license=d.license,
                )
                for d in docs
            ]
        with self.db:
            self.db.execute(
                "DELETE FROM search_docs WHERE source_id = ?", (source_id,)
            ).close()
            self.db.execute(
                "DELETE FROM search_docs_fts WHERE source_id = ?", (source_id,)
            ).close()
            self.db.execute(
                "DELETE FROM search_docs_trgm WHERE source_id = ?", (source_id,)
            ).close()
            self.db.executemany(
                """
                INSERT OR REPLACE INTO search_docs (
                    id, source_id, external_id, title, norm_title,
                    summary, url, tags_text, license, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        d.doc_id,
                        source_id,
                        d.external_id,
                        d.title,
                        d.title.casefold(),
                        d.summary,
                        d.url,
                        d.tags_text,
                        d.license,
                        ts,
                    )
                    for d in docs
                ],
            ).close()
            self.db.executemany(
                """
                INSERT INTO search_docs_fts (
                    doc_id, source_id, title, summary, tags_text
                ) VALUES (?, ?, ?, ?, ?)
                """,
                [(d.doc_id, source_id, d.title, d.summary, d.tags_text) for d in docs],
            ).close()
            self.db.executemany(
                """
                INSERT INTO search_docs_trgm (doc_id, source_id, title, tags_text)
                VALUES (?, ?, ?, ?)
                """,
                [(d.doc_id, source_id, d.title, d.tags_text) for d in docs],
            ).close()
            self.db.execute(
                """
                INSERT INTO sync_meta (source_id, doc_count, synced_at, detail)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(source_id) DO UPDATE SET
                    doc_count = excluded.doc_count,
                    synced_at = excluded.synced_at,
                    detail = excluded.detail
                """,
                (source_id, len(docs), ts, detail),
            ).close()
        return len(docs)

    def update_doc_summary(
        self,
        source_id: str,
        external_id: str,
        summary: str,
        *,
        title: str | None = None,
    ) -> bool:
        """Write-through enrich a stub doc's summary and FTS5 entry."""
        if not summary.strip():
            return False
        cur = self.db.execute(
            "SELECT id, title, tags_text FROM search_docs "
            "WHERE source_id = ? AND external_id = ?",
            (source_id, external_id),
        )
        row = cur.fetchone()
        cur.close()
        if row is None:
            return False
        doc_id, cur_title, tags_text = str(row[0]), str(row[1]), str(row[2])
        new_title = title if title else cur_title
        ts = int(time.time())
        with self.db:
            self.db.execute(
                "UPDATE search_docs SET title = ?, norm_title = ?, summary = ?, "
                "updated_at = ? WHERE id = ?",
                (new_title, new_title.casefold(), summary, ts, doc_id),
            ).close()
            self.db.execute(
                "DELETE FROM search_docs_fts WHERE doc_id = ?", (doc_id,)
            ).close()
            self.db.execute(
                "INSERT INTO search_docs_fts "
                "(doc_id, source_id, title, summary, tags_text) "
                "VALUES (?, ?, ?, ?, ?)",
                (doc_id, source_id, new_title, summary, tags_text),
            ).close()
        return True

    def replace_oeis_sequences(
        self,
        rows: list[tuple[str, str, str]] | tuple[tuple[str, str, str], ...],
        *,
        now: int | None = None,
    ) -> int:
        ts = int(time.time()) if now is None else now
        with self.db:
            self.db.execute("DELETE FROM oeis_sequences").close()
            self.db.executemany(
                "INSERT OR REPLACE INTO oeis_sequences (a_number, name, stripped) "
                "VALUES (?, ?, ?)",
                rows,
            ).close()
            self.db.execute(
                """
                INSERT INTO sync_meta (source_id, doc_count, synced_at, detail)
                VALUES ('oeis_seq', ?, ?, 'stripped+names')
                ON CONFLICT(source_id) DO UPDATE SET
                    doc_count = excluded.doc_count,
                    synced_at = excluded.synced_at,
                    detail = excluded.detail
                """,
                (len(rows), ts),
            ).close()
        return len(rows)

    def replace_pibase_data(
        self,
        props: tuple[tuple[str, str, tuple[str, ...], str], ...]
        | list[tuple[str, str, tuple[str, ...], str]],
        spaces: tuple[tuple[str, str, str, dict[str, int]], ...]
        | list[tuple[str, str, str, dict[str, int]]],
        *,
        now: int | None = None,
    ) -> int:
        ts = int(time.time()) if now is None else now
        docs: list[IndexedDoc] = []
        with self.db:
            self.db.execute("DELETE FROM pibase_traits").close()
            self.db.execute("DELETE FROM pibase_spaces").close()
            self.db.execute("DELETE FROM pibase_properties").close()
            for pid, pname, aliases, pdesc in props:
                self.db.execute(
                    "INSERT OR REPLACE INTO pibase_properties "
                    "(prop_id, name, aliases_json, description) VALUES (?, ?, ?, ?)",
                    (pid, pname, json.dumps(list(aliases)), pdesc),
                ).close()
                docs.append(
                    IndexedDoc(
                        doc_id=f"pibase:{pid}",
                        source_id="pibase",
                        external_id=pid,
                        title=f"{pname} (π-Base property {pid})",
                        summary=pdesc,
                        url=f"https://topology.pi-base.org/properties/{pid}",
                        tags_text=" ".join([pid, pname, *aliases]),
                        license="CC-BY-4.0 · π-Base",
                    )
                )
            for sid, sname, sdesc, traits in spaces:
                self.db.execute(
                    "INSERT OR REPLACE INTO pibase_spaces "
                    "(space_id, name, description) VALUES (?, ?, ?)",
                    (sid, sname, sdesc),
                ).close()
                for pid, holds in traits.items():
                    self.db.execute(
                        "INSERT OR REPLACE INTO pibase_traits "
                        "(space_id, prop_id, holds) VALUES (?, ?, ?)",
                        (sid, pid, int(bool(holds))),
                    ).close()
                docs.append(
                    IndexedDoc(
                        doc_id=f"pibase:{sid}",
                        source_id="pibase",
                        external_id=sid,
                        title=f"{sname} (π-Base space {sid})",
                        summary=sdesc,
                        url=f"https://topology.pi-base.org/spaces/{sid}",
                        tags_text=f"{sid} {sname}",
                        license="CC-BY-4.0 · π-Base",
                    )
                )
        self.replace_source_docs(
            "pibase", docs, detail=f"{len(spaces)} spaces, {len(props)} props", now=ts
        )
        return len(spaces)

    def lookup_exact_external_id(
        self, source_id: str, external_id: str
    ) -> IndexedDoc | None:
        row = self.db.execute(
            """
            SELECT id, source_id, external_id, title, summary, url, tags_text, license
            FROM search_docs
            WHERE source_id = ? AND lower(external_id) = lower(?)
            LIMIT 1
            """,
            (source_id, external_id.strip()),
        ).fetchone()
        if row is None:
            return None
        return IndexedDoc(
            doc_id=str(row[0]),
            source_id=str(row[1]),
            external_id=str(row[2]),
            title=str(row[3]),
            summary=str(row[4]),
            url=str(row[5]),
            tags_text=str(row[6]),
            license=str(row[7]),
        )

    def lookup_oeis_sequence(
        self, seq_csv: str, *, limit: int = 5
    ) -> list[tuple[str, str, str]]:
        needle = f",{seq_csv.strip(',')},"
        rows = self.db.execute(
            """
            SELECT a_number, name, stripped
            FROM oeis_sequences
            WHERE stripped LIKE ?
            ORDER BY CASE WHEN stripped LIKE ? THEN 0 ELSE 1 END, a_number ASC
            LIMIT ?
            """,
            (f"%{needle}%", f"{needle}%", limit),
        ).fetchall()
        return [(str(r[0]), str(r[1]), str(r[2])) for r in rows]

    def evaluate_pibase_formula(
        self, formula: str, *, limit: int = 5
    ) -> list[PiBaseMatch]:
        """Evaluate boolean trait formulas like `compact + ~metrizable` in SQL."""
        # Build alias -> prop_id map
        prop_map: dict[str, str] = {}
        for pid, pname, aliases_json in self.db.execute(
            "SELECT prop_id, name, aliases_json FROM pibase_properties"
        ).fetchall():
            pid_s = str(pid)
            prop_map[pid_s.casefold()] = pid_s
            prop_map[str(pname).casefold()] = pid_s
            try:
                for alias in json.loads(str(aliases_json or "[]")):
                    prop_map[str(alias).casefold()] = pid_s
            except ValueError:
                pass

        clauses = re.split(r"\s*(?:\+|&|\band\b)\s*", formula.strip(), flags=re.I)
        constraints: list[tuple[str, int]] = []
        for raw_clause in clauses:
            c = raw_clause.strip()
            if not c:
                continue
            negated = False
            if c.startswith(("~", "¬", "!")):
                negated = True
                c = c[1:].strip()
            elif c.lower().startswith("not "):
                negated = True
                c = c[4:].strip()
            pid = prop_map.get(c.casefold())
            if pid is None:
                # Try substring match on property name
                for key, val in prop_map.items():
                    if c.casefold() in key:
                        pid = val
                        break
            if pid is None:
                return []
            constraints.append((pid, 0 if negated else 1))

        if not constraints:
            return []

        where_parts: list[str] = []
        params: list[object] = []
        for pid, holds in constraints:
            where_parts.append(
                "EXISTS (SELECT 1 FROM pibase_traits t "
                "WHERE t.space_id = s.space_id AND t.prop_id = ? AND t.holds = ?)"
            )
            params.extend([pid, holds])
        params.append(limit)
        rows = self.db.execute(
            f"""
            SELECT s.space_id, s.name, s.description
            FROM pibase_spaces s
            WHERE {" AND ".join(where_parts)}
            ORDER BY s.space_id ASC
            LIMIT ?
            """,
            params,
        ).fetchall()
        return [
            PiBaseMatch(
                space_id=str(r[0]),
                name=str(r[1]),
                description=str(r[2]),
                url=f"https://topology.pi-base.org/spaces/{r[0]}",
            )
            for r in rows
        ]

    def search_local(
        self,
        query: str,
        *,
        source_id: str | None = None,
        limit: int = 8,
    ) -> list[tuple[IndexedDoc, int, float]]:
        """Return ``(doc, match_tier, score)`` from local SQLite FTS5 + trigram."""
        cleaned = query.strip()
        if not cleaned:
            return []
        low = cleaned.casefold()
        src_clause = "AND d.source_id = ?" if source_id else ""
        src_params: list[object] = [source_id] if source_id else []

        results: list[tuple[IndexedDoc, int, float]] = []
        seen: set[str] = set()

        def _row_to_doc(r: tuple[object, ...]) -> IndexedDoc:
            return IndexedDoc(
                doc_id=str(r[0]),
                source_id=str(r[1]),
                external_id=str(r[2]),
                title=str(r[3]),
                summary=str(r[4]),
                url=str(r[5]),
                tags_text=str(r[6]),
                license=str(r[7]),
            )

        # 1. Exact external_id or exact title prefix match
        exact_rows = self.db.execute(
            f"""
            SELECT d.id, d.source_id, d.external_id, d.title, d.summary,
                   d.url, d.tags_text, d.license
            FROM search_docs d
            WHERE (lower(d.external_id) = ? OR d.norm_title = ?
                   OR d.norm_title LIKE ?) {src_clause}
            ORDER BY CASE
                WHEN lower(d.external_id) = ? THEN 0
                WHEN d.norm_title = ? THEN 1
                ELSE 2
            END, length(d.title) ASC
            LIMIT ?
            """,
            [low, low, f"{low} (%", *src_params, low, low, limit],
        ).fetchall()
        for r in exact_rows:
            doc = _row_to_doc(r)
            if doc.doc_id in seen:
                continue
            seen.add(doc.doc_id)
            tier = 0 if doc.external_id.casefold() == low else 1
            results.append((doc, tier, 1.0 if tier == 0 else 0.95))

        # 2. FTS5 unicode61 token search
        tokens = _FTS_TOKEN_RE.findall(cleaned)
        if tokens and len(results) < limit:
            fts_expr = " AND ".join(f'"{t}"*' for t in tokens[:6])
            fts_rows = self.db.execute(
                f"""
                SELECT d.id, d.source_id, d.external_id, d.title, d.summary,
                       d.url, d.tags_text, d.license, bm25(search_docs_fts)
                FROM search_docs_fts f
                JOIN search_docs d ON d.id = f.doc_id
                WHERE search_docs_fts MATCH ? {src_clause}
                ORDER BY bm25(search_docs_fts)
                LIMIT ?
                """,
                [fts_expr, *src_params, limit],
            ).fetchall()
            for idx, r in enumerate(fts_rows):
                doc = _row_to_doc(r[:8])
                if doc.doc_id in seen:
                    continue
                seen.add(doc.doc_id)
                exact_word = low in doc.title.casefold().split()
                tier = 1 if exact_word else 3
                score = max(0.3, 0.85 - idx * 0.08)
                results.append((doc, tier, score))

        # 3. FTS5 trigram fallback for typos / substrings (>= 3 chars)
        if len(low) >= 3 and len(results) < limit:
            escaped = low.replace('"', '""')
            trgm_rows = self.db.execute(
                f"""
                SELECT d.id, d.source_id, d.external_id, d.title, d.summary,
                       d.url, d.tags_text, d.license
                FROM search_docs_trgm f
                JOIN search_docs d ON d.id = f.doc_id
                WHERE search_docs_trgm MATCH ? {src_clause}
                ORDER BY bm25(search_docs_trgm)
                LIMIT ?
                """,
                [f'"{escaped}"', *src_params, limit],
            ).fetchall()
            for idx, r in enumerate(trgm_rows):
                doc = _row_to_doc(r)
                if doc.doc_id in seen:
                    continue
                seen.add(doc.doc_id)
                results.append((doc, 3, max(0.2, 0.65 - idx * 0.08)))

        return results[:limit]

    def autocomplete_titles(self, prefix: str, *, limit: int = 20) -> list[str]:
        low = prefix.strip().casefold()
        if not low:
            rows = self.db.execute(
                "SELECT title FROM search_docs ORDER BY source_id, title LIMIT ?",
                (limit,),
            ).fetchall()
            return [str(r[0]) for r in rows]
        rows = self.db.execute(
            """
            SELECT title FROM search_docs
            WHERE norm_title LIKE ? OR lower(external_id) LIKE ?
            ORDER BY CASE WHEN norm_title LIKE ? THEN 0 ELSE 1 END, length(title) ASC
            LIMIT ?
            """,
            (f"%{low}%", f"{low}%", f"{low}%", limit),
        ).fetchall()
        return [str(r[0]) for r in rows]

    def get_http_cache(
        self, cache_key: str, *, now: int | None = None
    ) -> CachedHttpEntry | None:
        ts = int(time.time()) if now is None else now
        row = self.db.execute(
            """
            SELECT cache_key, source_id, url, status, etag, last_modified,
                   body, fetched_at, expires_at
            FROM http_cache
            WHERE cache_key = ? AND expires_at > ?
            """,
            (cache_key, ts),
        ).fetchone()
        if row is None:
            return None
        return CachedHttpEntry(
            cache_key=str(row[0]),
            source_id=str(row[1]),
            url=str(row[2]),
            status=int(row[3]),
            etag=None if row[4] is None else str(row[4]),
            last_modified=None if row[5] is None else str(row[5]),
            body=str(row[6]),
            fetched_at=int(row[7]),
            expires_at=int(row[8]),
        )

    def put_http_cache(
        self,
        *,
        cache_key: str,
        source_id: str,
        url: str,
        status: int,
        body: str,
        ttl_secs: int,
        etag: str | None = None,
        last_modified: str | None = None,
        now: int | None = None,
    ) -> None:
        ts = int(time.time()) if now is None else now
        with self.db:
            self.db.execute(
                """
                INSERT INTO http_cache (
                    cache_key, source_id, url, status, etag, last_modified,
                    body, fetched_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    status = excluded.status,
                    etag = excluded.etag,
                    last_modified = excluded.last_modified,
                    body = excluded.body,
                    fetched_at = excluded.fetched_at,
                    expires_at = excluded.expires_at
                """,
                (
                    cache_key,
                    source_id,
                    url,
                    status,
                    etag,
                    last_modified,
                    body,
                    ts,
                    ts + ttl_secs,
                ),
            ).close()

    def prune_http_cache(self, *, now: int | None = None) -> int:
        ts = int(time.time()) if now is None else now
        with self.db:
            cur = self.db.execute("DELETE FROM http_cache WHERE expires_at <= ?", (ts,))
            deleted = cur.rowcount
            cur.close()
        return deleted

    def list_sync_statuses(self) -> list[SyncStatus]:
        rows = self.db.execute(
            "SELECT source_id, doc_count, synced_at, detail "
            "FROM sync_meta ORDER BY source_id"
        ).fetchall()
        return [
            SyncStatus(
                source_id=str(r[0]),
                doc_count=int(r[1]),
                synced_at=int(r[2]),
                detail=str(r[3]),
            )
            for r in rows
        ]

    def get_user_math_style(
        self, user_id: int
    ) -> tuple[str | None, str | None, str | None]:
        cur = self.db.execute(
            "SELECT theme, math_font, text_font FROM user_math_style WHERE user_id = ?",
            (int(user_id),),
        )
        row = cur.fetchone()
        cur.close()
        if row is None:
            return None, None, None
        return (
            (str(row[0]) or None),
            (str(row[1]) or None),
            (str(row[2]) or None),
        )

    def set_user_math_style(
        self,
        user_id: int,
        *,
        theme: str | None = None,
        math_font: str | None = None,
        text_font: str | None = None,
    ) -> tuple[str | None, str | None, str | None]:
        cur_t, cur_m, cur_f = self.get_user_math_style(user_id)
        new_t = theme if theme is not None else (cur_t or "")
        new_m = math_font if math_font is not None else (cur_m or "")
        new_f = text_font if text_font is not None else (cur_f or "")
        ts = int(time.time())
        with self.db:
            self.db.execute(
                """
                INSERT INTO user_math_style (
                    user_id, theme, math_font, text_font, updated_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    theme = excluded.theme,
                    math_font = excluded.math_font,
                    text_font = excluded.text_font,
                    updated_at = excluded.updated_at
                """,
                (int(user_id), new_t, new_m, new_f, ts),
            ).close()
        return (new_t or None), (new_m or None), (new_f or None)

    def list_user_macros(self, user_id: int) -> dict[str, str]:
        cur = self.db.execute(
            "SELECT name, expansion FROM user_math_macros "
            "WHERE user_id = ? ORDER BY name ASC",
            (int(user_id),),
        )
        res = {str(r[0]): str(r[1]) for r in cur.fetchall()}
        cur.close()
        return res

    def set_user_macro(
        self, user_id: int, name: str, expansion: str, *, max_macros: int = 40
    ) -> int:
        existing = self.list_user_macros(user_id)
        if name not in existing and len(existing) >= max_macros:
            raise ValueError(f"Macro limit reached (max {max_macros} per user).")
        ts = int(time.time())
        with self.db:
            self.db.execute(
                """
                INSERT INTO user_math_macros (user_id, name, expansion, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(user_id, name) DO UPDATE SET
                    expansion = excluded.expansion,
                    updated_at = excluded.updated_at
                """,
                (int(user_id), name, expansion, ts),
            ).close()
        return len(existing) + (0 if name in existing else 1)

    def delete_user_macro(self, user_id: int, name: str) -> bool:
        with self.db:
            cur = self.db.execute(
                "DELETE FROM user_math_macros WHERE user_id = ? AND name = ?",
                (int(user_id), name),
            )
            deleted = cur.rowcount > 0
            cur.close()
        return deleted

    def clear_user_macros(self, user_id: int) -> int:
        with self.db:
            cur = self.db.execute(
                "DELETE FROM user_math_macros WHERE user_id = ?",
                (int(user_id),),
            )
            deleted = cur.rowcount
            cur.close()
        return deleted

    def get_user_preamble(self, user_id: int, mode: str) -> str:
        cur = self.db.execute(
            "SELECT preamble FROM user_math_preamble WHERE user_id = ? AND mode = ?",
            (int(user_id), mode),
        )
        row = cur.fetchone()
        cur.close()
        return str(row[0]) if row is not None else ""

    def set_user_preamble(self, user_id: int, mode: str, preamble: str) -> None:
        ts = int(time.time())
        with self.db:
            self.db.execute(
                """
                INSERT INTO user_math_preamble (user_id, mode, preamble, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(user_id, mode) DO UPDATE SET
                    preamble = excluded.preamble,
                    updated_at = excluded.updated_at
                """,
                (int(user_id), mode, preamble, ts),
            ).close()

    def clear_user_preamble(self, user_id: int, mode: str) -> bool:
        with self.db:
            cur = self.db.execute(
                "DELETE FROM user_math_preamble WHERE user_id = ? AND mode = ?",
                (int(user_id), mode),
            )
            deleted = cur.rowcount > 0
            cur.close()
        return deleted
