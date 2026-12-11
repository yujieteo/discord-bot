"""Free zero-key search adapters, circuit breakers, Tier A syncers, and RRF fusion."""

from __future__ import annotations

import asyncio
import contextlib
import gzip
import hashlib
import io
import json
import logging
import re
import shutil
import time
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aiohttp

from friendbot.clips_media import SSRFValidatingResolver
from friendbot.search_cas import CasError, evaluate_cas
from friendbot.search_math import extract_math_fragments
from friendbot.search_ref_seed import (
    FRIEDL_PDF,
    GR_ARXIV,
    HATCHER_PDF,
    LEINSTER_ARXIV,
    RIEHL_PDF,
    VAKIL_PDF,
)
from friendbot.search_refs import (
    ExtractionQualityError,
    RefUnit,
    parse_1lab_tarball,
    parse_adjectives_tarball,
    parse_czoo_json,
    parse_etc_html,
    parse_kerodon_search_html,
    parse_kerodon_tag_html,
    parse_knotinfo_csv,
    parse_nlab_all_pages_html,
    parse_nlab_page_html,
    parse_nlab_search_html,
    parse_pdf_pages,
    parse_pibase_tarball,
    parse_stacks_search_html,
    parse_stacks_tag_html,
    parse_tex_tarball,
)
from friendbot.search_store import IndexedDoc, SearchStore
from friendbot.search_text import (
    SOURCE_LABELS,
    ParsedQuery,
    classify_query,
    clean_latex,
    clean_snippet,
    strip_html,
)

log = logging.getLogger(__name__)

USER_AGENT = "Capyslop/1.0 (+https://github.com/yujieteo/discord-bot)"
FEDERATED_TIMEOUT_S = 1.8
PER_SOURCE_TIMEOUT_S = 2.5
MAX_API_RESPONSE_BYTES = 2 * 1024 * 1024  # 2 MiB
MAX_DUMP_RESPONSE_BYTES = 50 * 1024 * 1024  # 50 MiB

CB_FAILURE_THRESHOLD = 3
CB_OPEN_SECS = 120.0

TTL_SHORT_S = 86_400  # 24h (Wikipedia, Wiktionary, UD, Loogle)
TTL_MEDIUM_S = 7 * 86_400  # 7d (OEIS, LMFDB, arXiv, zbMATH, Wikidata)
TTL_LONG_S = 30 * 86_400  # 30d (Stacks, DLMF, GroupNames)

ALLOWED_SEARCH_HOSTS: frozenset[str] = frozenset(
    {
        "en.wikipedia.org",
        "en.wiktionary.org",
        "api.dictionaryapi.dev",
        "www.wikidata.org",
        "oeis.org",
        "www.lmfdb.org",
        "loogle.lean-lang.org",
        "export.arxiv.org",
        "api.zbmath.org",
        "api.urbandictionary.com",
        "dlmf.nist.gov",
        "people.maths.bris.ac.uk",
        "stacks.math.columbia.edu",
        "ncatlab.org",
        "raw.githubusercontent.com",
        "codeload.github.com",
        "api.github.com",
        "www.graphclasses.org",
        "kerodon.net",
        "api.stackexchange.com",
        "faculty.evansville.edu",
        "arxiv.org",
        "friedl.app.uni-regensburg.de",
        "pi.math.cornell.edu",
        "math.stanford.edu",
        "emilyriehl.github.io",
        "www.jmilne.org",
    }
)

# Source authority priors for tie-breaking ambiguous natural-language queries
SOURCE_PRIORS: dict[str, float] = {
    "cas": 1.25,
    "oeis": 1.15,
    "stacks": 1.12,
    "kerodon": 1.10,
    "lmfdb": 1.15,
    "pibase": 1.12,
    "adjectives": 1.08,
    "rmzoo": 1.08,
    "czoo": 1.08,
    "isgci": 1.06,
    "nlab": 1.08,
    "knotinfo": 1.10,
    "etc": 1.10,
    "wikipedia": 1.10,
    "wiktionary": 1.04,
    "loogle": 1.05,
    "dlmf": 1.02,
    "groupnames": 1.02,
    "mathoverflow": 0.98,
    "mathse": 0.94,
    "friedl": 0.96,
    "gabber_ramero": 0.96,
    "kennington": 0.95,
    "hatcher": 0.96,
    "vakil": 0.96,
    "riehl": 0.96,
    "leinster": 0.96,
    "milne": 0.96,
    "hott": 0.96,
    "napkin": 0.94,
    "openlogic": 0.95,
    "1lab": 0.96,
    "arxiv": 0.96,
    "zbmath": 0.96,
    "wikidata": 0.90,
    "urbandict": 0.85,
}

REF_BOOK_IDS: frozenset[str] = frozenset(
    {
        "kerodon",
        "friedl",
        "gabber_ramero",
        "kennington",
        "hatcher",
        "vakil",
        "riehl",
        "leinster",
        "milne",
        "hott",
        "napkin",
        "openlogic",
        "1lab",
        "knotinfo",
        "etc",
    }
)

TIER_A_SOURCES: frozenset[str] = frozenset(
    {"pibase", "stacks", "adjectives", "rmzoo", "czoo", "isgci", "nlab", "oeis"}
)

MILNE_BOOKS: tuple[tuple[str, str], ...] = (
    ("/math/xnotes/svi.pdf", "Milne — Introduction to Shimura Varieties"),
    ("/math/xnotes/Shimura.pdf", "Milne — Shimura Varieties and Motives"),
    ("/math/CourseNotes/AG.pdf", "Milne — Algebraic Geometry"),
    ("/math/CourseNotes/ANT.pdf", "Milne — Algebraic Number Theory"),
    ("/math/CourseNotes/AV.pdf", "Milne — Abelian Varieties"),
    ("/math/CourseNotes/CFT.pdf", "Milne — Class Field Theory"),
    ("/math/CourseNotes/CM.pdf", "Milne — Complex Multiplication"),
    ("/math/CourseNotes/FT.pdf", "Milne — Fields and Galois Theory"),
    ("/math/CourseNotes/GT.pdf", "Milne — Group Theory"),
    ("/math/CourseNotes/LAG.pdf", "Milne — Lie Algebras & Algebraic Groups"),
    ("/math/CourseNotes/LEC.pdf", "Milne — Lectures on Étale Cohomology"),
    ("/math/CourseNotes/MF.pdf", "Milne — Modular Functions & Forms"),
    ("/math/CourseNotes/RG.pdf", "Milne — Reductive Groups"),
    ("/math/xnotes/MOT.pdf", "Milne — Motives (Grothendieck's Dream)"),
    ("/math/xnotes/CA.pdf", "Milne — Primer of Commutative Algebra"),
    ("/math/xnotes/Tate.pdf", "Milne — The Tate Conjecture"),
)

ALL_SYNC_SOURCES: tuple[str, ...] = (
    "stacks",
    "nlab",
    "pibase",
    "adjectives",
    "rmzoo",
    "czoo",
    "isgci",
    "knotinfo",
    "etc",
    "gabber_ramero",
    "leinster",
    "hott",
    "napkin",
    "openlogic",
    "1lab",
    "friedl",
    "hatcher",
    "vakil",
    "riehl",
    "milne",
)

_PDFTOTEXT_CACHE: str | None = None


async def _resolve_pdftotext() -> str | None:
    """Resolve `pdftotext` from PATH or Nix devShell (works under systemd)."""
    global _PDFTOTEXT_CACHE
    if _PDFTOTEXT_CACHE is not None:
        return _PDFTOTEXT_CACHE
    found = shutil.which("pdftotext")
    if found:
        _PDFTOTEXT_CACHE = found
        return found
    nix_bin = shutil.which("nix")
    repo_root = Path(__file__).resolve().parent.parent
    if nix_bin and (repo_root / "flake.nix").is_file():
        for extra in (("--offline",), ()):
            proc = await asyncio.create_subprocess_exec(
                nix_bin,
                "develop",
                str(repo_root),
                *extra,
                "-c",
                "sh",
                "-c",
                "command -v pdftotext",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                out, _ = await asyncio.wait_for(proc.communicate(), timeout=20.0)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                continue
            if proc.returncode == 0:
                lines = [
                    ln.strip()
                    for ln in out.decode("utf-8", "replace").splitlines()
                    if ln.strip()
                ]
                if lines and Path(lines[-1]).is_file():
                    _PDFTOTEXT_CACHE = lines[-1]
                    return _PDFTOTEXT_CACHE
    return None


class SearchError(Exception):
    """Base error for universal search operations."""


class NSFWRequiredError(SearchError):
    """Raised when an NSFW-only source (like !ud) is invoked in an SFW channel."""


@dataclass(frozen=True)
class SearchHit:
    source_id: str
    source_label: str
    title: str
    url: str
    snippet: str
    match_tier: int  # 0=exact_id/bang/CAS, 1=exact_title, 2=property_query, 3=fts
    raw_score: float
    attribution: str
    is_nsfw: bool = False
    latency_ms: int = 0
    cached: bool = False
    raw_math: str = ""


@dataclass(frozen=True)
class SearchResponse:
    parsed: ParsedQuery
    hits: tuple[SearchHit, ...]
    timed_out_sources: tuple[str, ...] = ()
    failed_sources: tuple[str, ...] = ()
    total_ms: int = 0
    notice: str | None = None


@dataclass
class CircuitBreakerState:
    failures: int = 0
    open_until: float = 0.0
    last_error: str = ""
    total_calls: int = 0
    total_cache_hits: int = 0


class CircuitBreakerRegistry:
    """Per-source circuit breaker tripping after 3 consecutive failures/timeouts."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._states: dict[str, CircuitBreakerState] = {}

    def state(self, source_id: str) -> CircuitBreakerState:
        st = self._states.get(source_id)
        if st is None:
            st = CircuitBreakerState()
            self._states[source_id] = st
        return st

    def is_open(self, source_id: str) -> bool:
        st = self.state(source_id)
        return self._clock() < st.open_until

    def record_success(self, source_id: str, *, cached: bool = False) -> None:
        st = self.state(source_id)
        st.failures = 0
        st.open_until = 0.0
        st.last_error = ""
        st.total_calls += 1
        if cached:
            st.total_cache_hits += 1

    def record_failure(self, source_id: str, reason: str) -> None:
        st = self.state(source_id)
        st.failures += 1
        st.last_error = reason[:120]
        st.total_calls += 1
        if st.failures >= CB_FAILURE_THRESHOLD:
            st.open_until = self._clock() + CB_OPEN_SECS

    def snapshot(self) -> dict[str, tuple[bool, int, int, str]]:
        now = self._clock()
        return {
            sid: (now < st.open_until, st.failures, st.total_cache_hits, st.last_error)
            for sid, st in sorted(self._states.items())
        }


class SearchHttpClient:
    """SSRF-safe, cached, circuit-broken aiohttp client for free search APIs."""

    def __init__(
        self,
        store: SearchStore,
        *,
        breakers: CircuitBreakerRegistry | None = None,
        allowed_hosts: frozenset[str] = ALLOWED_SEARCH_HOSTS,
        allow_private_ips_for_tests: bool = False,
        base_urls: dict[str, str] | None = None,
    ) -> None:
        self.store = store
        self.breakers = breakers or CircuitBreakerRegistry()
        self.allowed_hosts = allowed_hosts
        self._allow_private = allow_private_ips_for_tests
        self.base_urls: dict[str, str] = dict(base_urls or {})
        self._session: aiohttp.ClientSession | None = None
        self._last_host_req: dict[str, float] = {}

    def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            connector = aiohttp.TCPConnector(
                resolver=SSRFValidatingResolver(allow_private_ips=self._allow_private),
                limit=24,
            )
            self._session = aiohttp.ClientSession(
                connector=connector,
                headers={"User-Agent": USER_AGENT},
            )
        return self._session

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
            self._session = None

    def url_for(self, source_id: str, default_base: str, path: str) -> str:
        base = self.base_urls.get(source_id, default_base).rstrip("/")
        return f"{base}{path}"

    async def fetch_text(
        self,
        source_id: str,
        url: str,
        *,
        ttl_secs: int = TTL_SHORT_S,
        timeout_s: float = PER_SOURCE_TIMEOUT_S,
        max_bytes: int = MAX_API_RESPONSE_BYTES,
        use_cache: bool = True,
    ) -> tuple[str, bool]:
        """Return ``(body_text, from_cache)`` with SSRF check, cache, and breaker."""
        parsed = urllib.parse.urlparse(url)
        host = (parsed.hostname or "").lower()
        if not self._allow_private and parsed.scheme.lower() != "https":
            raise SearchError("Only HTTPS search endpoints are allowed.")
        if host not in self.allowed_hosts:
            raise SearchError(f"Host `{host}` is not in search allowlist.")

        cache_key = hashlib.sha256(f"{source_id}:{url}".encode()).hexdigest()
        if use_cache:
            cached = self.store.get_http_cache(cache_key)
            if cached is not None:
                self.breakers.record_success(source_id, cached=True)
                return cached.body, True

        if self.breakers.is_open(source_id):
            raise SearchError(f"{source_id} circuit breaker is open.")

        try:
            session = self._get_session()
            timeout = aiohttp.ClientTimeout(connect=1.5, total=timeout_s)
            async with session.get(url, timeout=timeout, allow_redirects=True) as resp:
                if resp.status == 429 or resp.status >= 500:
                    self.breakers.record_failure(source_id, f"HTTP {resp.status}")
                    raise SearchError(f"{source_id} returned HTTP {resp.status}.")
                if resp.status != 200:
                    raise SearchError(f"{source_id} returned HTTP {resp.status}.")

                buf = bytearray()
                async for chunk in resp.content.iter_chunked(32_768):
                    buf.extend(chunk)
                    if len(buf) > max_bytes:
                        raise SearchError(f"{source_id} response exceeded byte cap.")
                text = buf.decode("utf-8", "replace")
                if use_cache:
                    self.store.put_http_cache(
                        cache_key=cache_key,
                        source_id=source_id,
                        url=url,
                        status=resp.status,
                        body=text,
                        ttl_secs=ttl_secs,
                        etag=resp.headers.get("ETag"),
                        last_modified=resp.headers.get("Last-Modified"),
                    )
                self.breakers.record_success(source_id, cached=False)
                return text, False
        except (TimeoutError, aiohttp.ClientError) as exc:
            self.breakers.record_failure(source_id, type(exc).__name__)
            raise SearchError(f"{source_id} failed: {exc}") from exc

    async def fetch_bytes(
        self,
        source_id: str,
        url: str,
        *,
        timeout_s: float = 30.0,
        max_bytes: int = MAX_DUMP_RESPONSE_BYTES,
    ) -> bytes:
        parsed = urllib.parse.urlparse(url)
        host = (parsed.hostname or "").lower()
        if not self._allow_private and parsed.scheme.lower() != "https":
            raise SearchError("Only HTTPS dump URLs are allowed.")
        if host not in self.allowed_hosts:
            raise SearchError(f"Dump host `{host}` is not allowlisted.")
        session = self._get_session()
        timeout = aiohttp.ClientTimeout(connect=5.0, total=timeout_s)
        async with session.get(url, timeout=timeout, allow_redirects=True) as resp:
            if resp.status != 200:
                raise SearchError(
                    f"Dump fetch {source_id} returned HTTP {resp.status}."
                )
            buf = bytearray()
            async for chunk in resp.content.iter_chunked(65_536):
                buf.extend(chunk)
                if len(buf) > max_bytes:
                    raise SearchError(f"Dump {source_id} exceeded {max_bytes} bytes.")
            return bytes(buf)


def _doc_to_hit(
    doc: IndexedDoc, *, match_tier: int, score: float, latency_ms: int
) -> SearchHit:
    return SearchHit(
        source_id=doc.source_id,
        source_label=SOURCE_LABELS.get(doc.source_id, doc.source_id),
        title=doc.title,
        url=doc.url,
        snippet=clean_snippet(doc.summary, max_len=900),
        match_tier=match_tier,
        raw_score=score,
        attribution=doc.license or SOURCE_LABELS.get(doc.source_id, doc.source_id),
        latency_ms=latency_ms,
        cached=True,
    )


def fuse_hits(
    hits: list[SearchHit],
    *,
    preferred_sources: frozenset[str] = frozenset(),
) -> list[SearchHit]:
    """Rank heterogeneous hits using Match-Tier priority + calibrated source priors."""
    # Deduplicate by (source_id, title.casefold()) keeping best tier/score
    best: dict[tuple[str, str], SearchHit] = {}
    for h in hits:
        key = (h.source_id, h.title.casefold())
        prev = best.get(key)
        if prev is None or (h.match_tier, -h.raw_score) < (
            prev.match_tier,
            -prev.raw_score,
        ):
            best[key] = h

    def _rank_key(h: SearchHit) -> tuple[int, float, int]:
        prior = SOURCE_PRIORS.get(h.source_id, 1.0)
        boost = 1.25 if h.source_id in preferred_sources else 1.0
        weighted = h.raw_score * prior * boost
        return (h.match_tier, -weighted, h.latency_ms)

    ordered = sorted(best.values(), key=_rank_key)
    # Cap per-source repetition in top results so tabs show diverse sources
    per_source: dict[str, int] = {}
    diverse: list[SearchHit] = []
    overflow: list[SearchHit] = []
    for h in ordered:
        cnt = per_source.get(h.source_id, 0)
        cap = 3 if h.source_id in preferred_sources else 2
        if cnt < cap:
            diverse.append(h)
            per_source[h.source_id] = cnt + 1
        else:
            overflow.append(h)
    return (diverse + overflow)[:12]


@dataclass
class UniversalSearchEngine:
    """Federated free universal search engine (Tier A local FTS5 + Tier B APIs)."""

    store: SearchStore
    http: SearchHttpClient
    federated_timeout_s: float = FEDERATED_TIMEOUT_S
    _sync_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def close(self) -> None:
        await self.http.close()

    # ── Tier B Free Live Adapters ────────────────────────────────────

    async def _search_wikipedia(self, query: str) -> list[SearchHit]:
        t0 = time.monotonic()
        q = urllib.parse.quote(query)
        open_url = self.http.url_for(
            "wikipedia",
            "https://en.wikipedia.org",
            f"/w/api.php?action=opensearch&search={q}&limit=3&format=json",
        )
        raw, cached = await self.http.fetch_text(
            "wikipedia", open_url, ttl_secs=TTL_SHORT_S
        )
        data = json.loads(raw)
        titles: list[str] = (
            list(data[1]) if isinstance(data, list) and len(data) > 1 else []
        )
        if not titles:
            return []
        top_title = titles[0]
        slug = urllib.parse.quote(top_title.replace(" ", "_"))
        sum_url = self.http.url_for(
            "wikipedia",
            "https://en.wikipedia.org",
            f"/api/rest_v1/page/summary/{slug}",
        )
        sum_raw, sum_cached = await self.http.fetch_text(
            "wikipedia", sum_url, ttl_secs=TTL_SHORT_S
        )
        sdata = json.loads(sum_raw)
        extract = clean_snippet(str(sdata.get("extract", "")), max_len=900)
        page_url = str(
            (sdata.get("content_urls") or {})
            .get("desktop", {})
            .get("page", f"https://en.wikipedia.org/wiki/{slug}")
        )
        title = str(sdata.get("title", top_title))
        ms = int((time.monotonic() - t0) * 1000)
        exact = title.casefold() == query.strip().casefold()
        return [
            SearchHit(
                source_id="wikipedia",
                source_label=SOURCE_LABELS["wikipedia"],
                title=title,
                url=page_url,
                snippet=extract or "No summary extract available.",
                match_tier=1 if exact else 3,
                raw_score=0.95 if exact else 0.78,
                attribution="CC-BY-SA · Wikipedia",
                latency_ms=ms,
                cached=cached and sum_cached,
            )
        ]

    async def _search_wiktionary(self, query: str) -> list[SearchHit]:
        t0 = time.monotonic()
        word = query.strip().split()[0] if query.strip() else ""
        if not word:
            return []
        slug = urllib.parse.quote(word.lower())
        url = self.http.url_for(
            "wiktionary",
            "https://en.wiktionary.org",
            f"/api/rest_v1/page/definition/{slug}",
        )
        lines: list[str] = []
        cached = False
        try:
            raw, cached = await self.http.fetch_text(
                "wiktionary", url, ttl_secs=TTL_SHORT_S
            )
            data = json.loads(raw)
            entries = data.get("en", []) if isinstance(data, dict) else []
            for entry in entries[:3]:
                pos = str(entry.get("partOfSpeech", ""))
                defs = entry.get("definitions", [])[:2]
                for d in defs:
                    defn = clean_snippet(str(d.get("definition", "")), max_len=240)
                    if defn:
                        prefix = f"**({pos})** " if pos else ""
                        lines.append(f"• {prefix}{defn}")
        except SearchError:
            pass

        if not lines:
            # Free Dictionary API fallback (also provides IPA phonetics)
            fd_url = self.http.url_for(
                "freedict",
                "https://api.dictionaryapi.dev",
                f"/api/v2/entries/en/{slug}",
            )
            raw2, cached = await self.http.fetch_text(
                "freedict", fd_url, ttl_secs=TTL_SHORT_S
            )
            arr = json.loads(raw2)
            if isinstance(arr, list) and arr:
                first = arr[0]
                phon = str(first.get("phonetic", "")).strip()
                if phon:
                    lines.append(f"Pronunciation: `{phon}`")
                for meaning in first.get("meanings", [])[:3]:
                    pos = str(meaning.get("partOfSpeech", ""))
                    for d in meaning.get("definitions", [])[:2]:
                        defn = clean_snippet(str(d.get("definition", "")), max_len=220)
                        if defn:
                            lines.append(f"• **({pos})** {defn}")
        if not lines:
            return []
        ms = int((time.monotonic() - t0) * 1000)
        return [
            SearchHit(
                source_id="wiktionary",
                source_label=SOURCE_LABELS["wiktionary"],
                title=f"{word} (Dictionary)",
                url=f"https://en.wiktionary.org/wiki/{slug}",
                snippet="\n".join(lines[:6]),
                match_tier=1,
                raw_score=0.90,
                attribution="CC-BY-SA · Wiktionary / Free Dictionary",
                latency_ms=ms,
                cached=cached,
            )
        ]

    async def _search_oeis_live(self, query: str) -> list[SearchHit]:
        t0 = time.monotonic()
        q = urllib.parse.quote(query)
        url = self.http.url_for("oeis", "https://oeis.org", f"/search?q={q}&fmt=json")
        raw, cached = await self.http.fetch_text("oeis", url, ttl_secs=TTL_MEDIUM_S)
        data = json.loads(raw)
        items = data if isinstance(data, list) else (data.get("results") or [])
        hits: list[SearchHit] = []
        ms = int((time.monotonic() - t0) * 1000)
        for idx, item in enumerate(items[:3]):
            num = int(item.get("number", 0))
            aid = f"A{num:06d}"
            name = clean_snippet(str(item.get("name", "")), max_len=160)
            seq_data = str(item.get("data", ""))[:160]
            formulas = item.get("formula") or []
            parts = [name, f"**Terms:** `{seq_data}`"]
            if formulas:
                parts.append(
                    f"**Formula:** {clean_snippet(str(formulas[0]), max_len=200)}"
                )
            exact = query.strip().upper() == aid or idx == 0
            hits.append(
                SearchHit(
                    source_id="oeis",
                    source_label=SOURCE_LABELS["oeis"],
                    title=f"{aid} — {name[:72]}",
                    url=f"https://oeis.org/{aid}",
                    snippet="\n".join(parts),
                    match_tier=0
                    if query.strip().upper() == aid
                    else (1 if exact else 3),
                    raw_score=1.0 - idx * 0.12,
                    attribution="OEIS End-User License",
                    latency_ms=ms,
                    cached=cached,
                )
            )
        return hits

    async def _search_lmfdb(self, query: str) -> list[SearchHit]:
        t0 = time.monotonic()
        label = query.strip()
        if re.fullmatch(r"\d+\.[a-z]+\d+", label):
            table, param = "ec_curvedata", "lmfdb_label"
            web_path = f"https://www.lmfdb.org/EllipticCurve/Q/{label}"
            kind = "Elliptic Curve over \u211a"
        elif re.fullmatch(r"\d+\.\d+\.\d+\.\d+", label):
            table, param = "nf_fields", "label"
            web_path = f"https://www.lmfdb.org/NumberField/{label}"
            kind = "Number Field"
        elif re.fullmatch(r"\d+\.\d+\.[a-z]+\.[a-z]+", label):
            table, param = "mf_newforms", "label"
            web_path = f"https://www.lmfdb.org/ModularForm/GL2/Q/holomorphic/{label}"
            kind = "Classical Modular Form"
        else:
            return []

        q = urllib.parse.quote(label)
        url = self.http.url_for(
            "lmfdb",
            "https://www.lmfdb.org",
            f"/api/{table}/?{param}={q}&_format=json",
        )
        raw, cached = await self.http.fetch_text("lmfdb", url, ttl_secs=TTL_MEDIUM_S)
        payload = json.loads(raw)
        rows = payload.get("data", []) if isinstance(payload, dict) else []
        if not rows:
            return []
        rec = rows[0]
        fields: list[str] = []
        if table == "ec_curvedata":
            for k, lbl in (
                ("ainvs", "Weierstrass a-invariants"),
                ("conductor", "Conductor"),
                ("rank", "Rank"),
                ("torsion", "Torsion order"),
                ("jinv", "j-invariant"),
                ("cm", "CM discriminant"),
            ):
                if k in rec and rec[k] is not None:
                    fields.append(f"• **{lbl}:** `{rec[k]}`")
        elif table == "nf_fields":
            for k, lbl in (
                ("coeffs", "Defining polynomial coeffs"),
                ("degree", "Degree"),
                ("r2", "Complex places r₂"),
                ("disc_abs", "|Discriminant|"),
                ("class_number", "Class number"),
                ("galois_label", "Galois group"),
            ):
                if k in rec and rec[k] is not None:
                    fields.append(f"• **{lbl}:** `{rec[k]}`")
        else:
            for k in ("level", "weight", "dim", "analytic_rank", "qexp_display"):
                if k in rec and rec[k] is not None:
                    fields.append(f"• **{k}:** `{str(rec[k])[:120]}`")

        ms = int((time.monotonic() - t0) * 1000)
        return [
            SearchHit(
                source_id="lmfdb",
                source_label=SOURCE_LABELS["lmfdb"],
                title=f"LMFDB {kind} {label}",
                url=web_path,
                snippet="\n".join(fields) or f"LMFDB record `{label}`.",
                match_tier=0,
                raw_score=1.0,
                attribution="CC-BY · LMFDB",
                latency_ms=ms,
                cached=cached,
            )
        ]

    async def _search_loogle(self, query: str) -> list[SearchHit]:
        t0 = time.monotonic()
        q = urllib.parse.quote(query)
        url = self.http.url_for(
            "loogle", "https://loogle.lean-lang.org", f"/json?q={q}"
        )
        raw, cached = await self.http.fetch_text("loogle", url, ttl_secs=TTL_SHORT_S)
        data = json.loads(raw)
        hits_raw = data.get("hits", []) if isinstance(data, dict) else []
        if not hits_raw:
            return []
        lines: list[str] = []
        first_name = str(hits_raw[0].get("name", query))
        for item in hits_raw[:4]:
            name = str(item.get("name", ""))
            typ = clean_snippet(str(item.get("type", "")), max_len=140)
            mod = str(item.get("module", ""))
            lines.append(f"• `{name}` : `{typ}` *({mod})*")
        ms = int((time.monotonic() - t0) * 1000)
        total_cnt = data.get("count", len(hits_raw))
        return [
            SearchHit(
                source_id="loogle",
                source_label=SOURCE_LABELS["loogle"],
                title=f"Mathlib4: {first_name} ({total_cnt} hits)",
                url=f"https://loogle.lean-lang.org/?q={q}",
                snippet="\n".join(lines),
                match_tier=0 if first_name == query.strip() else 1,
                raw_score=0.92,
                attribution="Apache-2.0 · Lean 4 / Mathlib4 (Loogle)",
                latency_ms=ms,
                cached=cached,
            )
        ]

    async def _search_arxiv(
        self, query: str, *, exact_id: str | None = None
    ) -> list[SearchHit]:
        t0 = time.monotonic()
        if exact_id:
            path = f"/api/query?id_list={urllib.parse.quote(exact_id)}&max_results=1"
        else:
            q = urllib.parse.quote(f"all:{query}")
            path = f"/api/query?search_query={q}&max_results=3"
        url = self.http.url_for("arxiv", "https://export.arxiv.org", path)
        raw, cached = await self.http.fetch_text("arxiv", url, ttl_secs=TTL_MEDIUM_S)
        root = ET.fromstring(raw)
        ns = {"a": "http://www.w3.org/2005/Atom"}
        entries = root.findall("a:entry", ns)
        ms = int((time.monotonic() - t0) * 1000)
        hits: list[SearchHit] = []
        for idx, entry in enumerate(entries[:3]):
            title = clean_snippet(entry.findtext("a:title", "", ns), max_len=160)
            summary = clean_snippet(entry.findtext("a:summary", "", ns), max_len=550)
            entry_url = (entry.findtext("a:id", "", ns) or "").strip()
            authors = [
                a.findtext("a:name", "", ns).strip()
                for a in entry.findall("a:author", ns)[:4]
            ]
            auth_str = ", ".join(a for a in authors if a)
            body = f"**Authors:** {auth_str}\n{summary}" if auth_str else summary
            hits.append(
                SearchHit(
                    source_id="arxiv",
                    source_label=SOURCE_LABELS["arxiv"],
                    title=title or f"arXiv:{exact_id or query}",
                    url=entry_url or "https://arxiv.org",
                    snippet=body,
                    match_tier=0 if exact_id else 3,
                    raw_score=1.0 if exact_id else max(0.45, 0.78 - idx * 0.1),
                    attribution="arXiv API",
                    latency_ms=ms,
                    cached=cached,
                )
            )
        return hits

    async def _search_zbmath(self, query: str) -> list[SearchHit]:
        t0 = time.monotonic()
        q = urllib.parse.quote(query)
        url = self.http.url_for(
            "zbmath",
            "https://api.zbmath.org",
            f"/v1/document/_search?search_string={q}&results_per_page=3",
        )
        raw, cached = await self.http.fetch_text("zbmath", url, ttl_secs=TTL_MEDIUM_S)
        data = json.loads(raw)
        items = data.get("result", []) if isinstance(data, dict) else []
        ms = int((time.monotonic() - t0) * 1000)
        hits: list[SearchHit] = []
        for idx, item in enumerate(items[:3]):
            title = clean_snippet(
                str((item.get("title") or {}).get("title", "")), max_len=160
            )
            year = item.get("year", "")
            zbl_id = item.get("identifier", "")
            link = str(item.get("zbmath_url", f"https://zbmath.org/{zbl_id}"))
            authors = [
                str(a.get("name", ""))
                for a in ((item.get("contributors") or {}).get("authors") or [])[:4]
            ]
            editorial = ""
            ed_list = item.get("editorial_contributions") or []
            if ed_list and isinstance(ed_list[0], dict):
                editorial = clean_snippet(str(ed_list[0].get("text", "")), max_len=450)
            src_name = clean_snippet(
                str((item.get("source") or {}).get("source", "")), max_len=140
            )
            msc_items = [
                f"`{m.get('code', '')}` {m.get('text', '')}".strip()
                for m in (item.get("msc") or [])[:3]
                if isinstance(m, dict) and (m.get("code") or m.get("text"))
            ]
            kw_items = [
                str(k) for k in (item.get("keywords") or [])[:5] if isinstance(k, str)
            ]
            parts = []
            if authors:
                parts.append(f"**Authors:** {', '.join(authors)} ({year})")
            if src_name:
                parts.append(f"**Source:** {src_name}")
            if editorial:
                parts.append(editorial)
            elif msc_items:
                parts.append("**MSC:** " + " · ".join(msc_items))
            if kw_items:
                parts.append("**Keywords:** " + ", ".join(kw_items))
            hits.append(
                SearchHit(
                    source_id="zbmath",
                    source_label=SOURCE_LABELS["zbmath"],
                    title=title or f"zbMATH {zbl_id}",
                    url=link,
                    snippet="\n".join(parts) or f"zbMATH record {zbl_id}.",
                    match_tier=3,
                    raw_score=max(0.45, 0.76 - idx * 0.1),
                    attribution="CC-BY-SA · zbMATH Open",
                    latency_ms=ms,
                    cached=cached,
                )
            )
        return hits

    async def _search_wikidata(self, query: str) -> list[SearchHit]:
        t0 = time.monotonic()
        q = urllib.parse.quote(query)
        url = self.http.url_for(
            "wikidata",
            "https://www.wikidata.org",
            "/w/api.php?action=wbsearchentities"
            f"&search={q}&language=en&limit=3&format=json",
        )
        raw, cached = await self.http.fetch_text("wikidata", url, ttl_secs=TTL_MEDIUM_S)
        data = json.loads(raw)
        items = data.get("search", []) if isinstance(data, dict) else []
        ms = int((time.monotonic() - t0) * 1000)
        hits: list[SearchHit] = []
        for idx, item in enumerate(items[:2]):
            qid = str(item.get("id", ""))
            label = str(item.get("label", qid))
            desc = clean_snippet(str(item.get("description", "")), max_len=280)
            uri = str(item.get("concepturi", f"https://www.wikidata.org/wiki/{qid}"))
            hits.append(
                SearchHit(
                    source_id="wikidata",
                    source_label=SOURCE_LABELS["wikidata"],
                    title=f"{label} ({qid})",
                    url=uri,
                    snippet=desc or "Wikidata entity.",
                    match_tier=1 if label.casefold() == query.strip().casefold() else 3,
                    raw_score=max(0.4, 0.72 - idx * 0.12),
                    attribution="CC0 · Wikidata",
                    latency_ms=ms,
                    cached=cached,
                )
            )
        return hits

    async def _search_dlmf(self, query: str) -> list[SearchHit]:
        t0 = time.monotonic()
        cleaned = query.strip()
        if re.fullmatch(r"\d{1,2}\.\d{1,2}(?:\.\d{1,2})?", cleaned):
            url = self.http.url_for("dlmf", "https://dlmf.nist.gov", f"/{cleaned}")
            raw, cached = await self.http.fetch_text("dlmf", url, ttl_secs=TTL_LONG_S)
            m_title = re.search(r"<title>(.*?)</title>", raw, re.I | re.S)
            title = (
                clean_snippet(m_title.group(1), max_len=140)
                if m_title
                else f"DLMF §{cleaned}"
            )
            ms = int((time.monotonic() - t0) * 1000)
            return [
                SearchHit(
                    source_id="dlmf",
                    source_label=SOURCE_LABELS["dlmf"],
                    title=title,
                    url=f"https://dlmf.nist.gov/{cleaned}",
                    snippet=(
                        "NIST Digital Library of Mathematical Functions "
                        f"section **§{cleaned}**."
                    ),
                    match_tier=0,
                    raw_score=0.98,
                    attribution="Public Domain · NIST DLMF",
                    latency_ms=ms,
                    cached=cached,
                )
            ]
        q = urllib.parse.quote(cleaned)
        url = self.http.url_for(
            "dlmf", "https://dlmf.nist.gov", f"/search/search?q={q}"
        )
        raw, cached = await self.http.fetch_text("dlmf", url, ttl_secs=TTL_LONG_S)
        # Extract first result link + title from DLMF search HTML
        m = re.search(
            r'href="(?:https://dlmf\.nist\.gov)?/(\d+(?:\.\d+)*)"[^>]*>(.*?)</a>',
            raw,
            re.I | re.S,
        )
        if m is None:
            return []
        sec = m.group(1)
        label = clean_snippet(m.group(2), max_len=160) or f"DLMF §{sec}"
        ms = int((time.monotonic() - t0) * 1000)
        return [
            SearchHit(
                source_id="dlmf",
                source_label=SOURCE_LABELS["dlmf"],
                title=f"DLMF §{sec} — {label}",
                url=f"https://dlmf.nist.gov/{sec}",
                snippet=f"Special-function reference section **§{sec}**: {label}.",
                match_tier=2,
                raw_score=0.78,
                attribution="Public Domain · NIST DLMF",
                latency_ms=ms,
                cached=cached,
            )
        ]

    async def _search_groupnames(self, query: str) -> list[SearchHit]:
        t0 = time.monotonic()
        gname = query.strip()
        slug = urllib.parse.quote(gname)
        url = self.http.url_for(
            "groupnames",
            "https://people.maths.bris.ac.uk",
            f"/~matyd/GroupNames/1/{slug}.html",
        )
        raw, cached = await self.http.fetch_text("groupnames", url, ttl_secs=TTL_LONG_S)
        m_title = re.search(r"<title>(.*?)</title>", raw, re.I | re.S)
        title = (
            clean_snippet(m_title.group(1), max_len=120)
            if m_title
            else f"{gname} — GroupNames"
        )
        raw_lines = [
            ln.strip()
            for ln in strip_html(raw).splitlines()
            if ln.strip()
            and ln.strip()
            not in {
                "Copied to",
                "clipboard",
                "Copied to clipboard",
                "Go",
                "Label",
                "← prev ←",
                "→ next →",
                title,
            }
        ]
        series_rows: list[str] = []
        for tr_m in re.finditer(r"<tr[^>]*>(.*?)</tr>", raw, re.I | re.S):
            row_txt = clean_snippet(strip_html(tr_m.group(1)), max_len=160)
            if any(
                row_txt.startswith(pfx)
                for pfx in (
                    "Derived series",
                    "Chief series",
                    "Lower central",
                    "Upper central",
                )
            ):
                series_rows.append(f"• {row_txt}")
        head_lines = [
            ln
            for ln in raw_lines[:10]
            if not ln.startswith(("←", "→")) and len(ln) >= 2
        ][:4]
        parts_gn = list(dict.fromkeys(head_lines))
        if series_rows:
            parts_gn.append("\n".join(series_rows[:4]))
        plain = clean_snippet("\n".join(parts_gn), max_len=650)
        ms = int((time.monotonic() - t0) * 1000)
        return [
            SearchHit(
                source_id="groupnames",
                source_label=SOURCE_LABELS["groupnames"],
                title=title,
                url=f"https://people.maths.bris.ac.uk/~matyd/GroupNames/1/{slug}.html",
                snippet=plain or f"Finite group `{gname}` on GroupNames.",
                match_tier=0,
                raw_score=0.95,
                attribution="GroupNames (Tim Dokchitser)",
                latency_ms=ms,
                cached=cached,
            )
        ]

    async def _search_stacks_live(self, query: str) -> list[SearchHit]:
        t0 = time.monotonic()
        cleaned = query.strip()
        if re.fullmatch(r"[0-9A-Za-z]{4}", cleaned):
            tag = cleaned.upper()
            url = self.http.url_for(
                "stacks", "https://stacks.math.columbia.edu", f"/tag/{tag}"
            )
            raw, cached = await self.http.fetch_text(
                "stacks", url, ttl_secs=TTL_LONG_S, timeout_s=4.0
            )
            parsed = parse_stacks_tag_html(tag, raw)
            if parsed is None:
                return []
            title, snippet, canon_url = parsed
            self.store.update_doc_summary("stacks", tag, snippet, title=title)
            raw_m = "\n".join(extract_math_fragments(raw, max_fragments=3))
            ms = int((time.monotonic() - t0) * 1000)
            return [
                SearchHit(
                    source_id="stacks",
                    source_label=SOURCE_LABELS["stacks"],
                    title=title,
                    url=canon_url,
                    snippet=snippet,
                    match_tier=0,
                    raw_score=1.0,
                    attribution="GFDL · Stacks Project",
                    latency_ms=ms,
                    cached=cached,
                    raw_math=raw_m,
                )
            ]

        q = urllib.parse.quote_plus(cleaned)
        url = self.http.url_for(
            "stacks", "https://stacks.math.columbia.edu", f"/search?query={q}"
        )
        raw, cached = await self.http.fetch_text(
            "stacks", url, ttl_secs=TTL_SHORT_S, timeout_s=4.5
        )
        pairs = parse_stacks_search_html(raw, limit=6)
        if not pairs:
            return []

        async def _fetch_stacks_tag(
            tag_code: str,
        ) -> tuple[str, str, str, str, bool] | None:
            try:
                t_url = self.http.url_for(
                    "stacks", "https://stacks.math.columbia.edu", f"/tag/{tag_code}"
                )
                t_raw, t_cached = await self.http.fetch_text(
                    "stacks", t_url, ttl_secs=TTL_LONG_S, timeout_s=3.0
                )
                parsed_t = parse_stacks_tag_html(tag_code, t_raw)
                if parsed_t is None:
                    return None
                return tag_code, parsed_t[0], parsed_t[1], parsed_t[2], t_cached
            except SearchError:
                return None

        fetched = await asyncio.gather(*[_fetch_stacks_tag(t) for t, _ in pairs[:2]])
        rich_hits: list[SearchHit] = []
        ms = int((time.monotonic() - t0) * 1000)
        for idx, item in enumerate(fetched):
            if item is None:
                continue
            tag_code, t_title, t_snip, t_url, tag_cached = item
            self.store.update_doc_summary("stacks", tag_code, t_snip, title=t_title)
            if idx == 0 and len(pairs) > 2:
                also = [
                    f"[Tag {t}](https://stacks.math.columbia.edu/tag/{t})"
                    for t, _ in pairs[2:5]
                ]
                if also:
                    t_snip = f"{t_snip}\n\n**More Stacks tags:** " + " · ".join(also)
            rich_hits.append(
                SearchHit(
                    source_id="stacks",
                    source_label=SOURCE_LABELS["stacks"],
                    title=t_title,
                    url=t_url,
                    snippet=t_snip,
                    match_tier=1 if idx == 0 else 2,
                    raw_score=max(0.78, 0.92 - idx * 0.06),
                    attribution="GFDL · Stacks Project",
                    latency_ms=ms,
                    cached=cached and tag_cached,
                )
            )
        if rich_hits:
            return rich_hits

        top_tag, top_lbl = pairs[0]

        ms = int((time.monotonic() - t0) * 1000)
        lines = [
            f"• **[Tag {t}](https://stacks.math.columbia.edu/tag/{t})** — {lbl}"
            for t, lbl in pairs
        ]
        return [
            SearchHit(
                source_id="stacks",
                source_label=SOURCE_LABELS["stacks"],
                title=f"Stacks Project: {top_lbl} (Tag {top_tag})",
                url=f"https://stacks.math.columbia.edu/tag/{top_tag}",
                snippet="\n".join(lines),
                match_tier=1,
                raw_score=0.88,
                attribution="GFDL · Stacks Project",
                latency_ms=ms,
                cached=cached,
            )
        ]

    async def _search_nlab_live(
        self,
        query: str,
        *,
        candidate_slug: str | None = None,
        allow_site_search: bool = True,
    ) -> list[SearchHit]:
        t0 = time.monotonic()
        cleaned = query.strip()
        slug = candidate_slug or urllib.parse.quote_plus(cleaned)
        show_url = self.http.url_for(
            "nlab", "https://ncatlab.org", f"/nlab/show/{slug}"
        )
        try:
            raw, cached = await self.http.fetch_text(
                "nlab",
                show_url,
                ttl_secs=TTL_LONG_S,
                timeout_s=4.5 if allow_site_search else 1.7,
            )
            parsed = parse_nlab_page_html(slug, raw)
            if parsed is not None:
                title, snippet, canon_url = parsed
                self.store.update_doc_summary(
                    "nlab", slug, snippet, title=f"{title} (nLab)"
                )
                raw_m = "\n".join(extract_math_fragments(raw, max_fragments=3))
                ms = int((time.monotonic() - t0) * 1000)
                return [
                    SearchHit(
                        source_id="nlab",
                        source_label=SOURCE_LABELS["nlab"],
                        title=f"{title} (nLab)",
                        url=canon_url,
                        snippet=snippet,
                        match_tier=0 if title.casefold() == cleaned.casefold() else 1,
                        raw_score=0.96,
                        attribution="nLab",
                        latency_ms=ms,
                        cached=cached,
                        raw_math=raw_m,
                    )
                ]
        except SearchError:
            pass

        if not allow_site_search:
            return []

        q = urllib.parse.quote_plus(cleaned)
        search_url = self.http.url_for(
            "nlab", "https://ncatlab.org", f"/nlab/search?query={q}"
        )
        raw_sr, cached_sr = await self.http.fetch_text(
            "nlab", search_url, ttl_secs=TTL_SHORT_S, timeout_s=6.5
        )
        matches = parse_nlab_search_html(raw_sr, limit=6)
        if not matches:
            return []

        top_slug, top_title = matches[0]
        try:
            top_url = self.http.url_for(
                "nlab", "https://ncatlab.org", f"/nlab/show/{top_slug}"
            )
            raw_top, top_cached = await self.http.fetch_text(
                "nlab", top_url, ttl_secs=TTL_LONG_S, timeout_s=3.0
            )
            parsed_top = parse_nlab_page_html(top_slug, raw_top)
            if parsed_top is not None:
                t_title, t_snip, t_url = parsed_top
                self.store.update_doc_summary(
                    "nlab", top_slug, t_snip, title=f"{t_title} (nLab)"
                )
                also = [
                    f"[{lbl}](https://ncatlab.org/nlab/show/{sl})"
                    for sl, lbl in matches[1:4]
                ]
                if also:
                    t_snip = f"{t_snip}\n\n**Related nLab pages:** " + " · ".join(also)
                ms = int((time.monotonic() - t0) * 1000)
                return [
                    SearchHit(
                        source_id="nlab",
                        source_label=SOURCE_LABELS["nlab"],
                        title=f"{t_title} (nLab)",
                        url=t_url,
                        snippet=t_snip,
                        match_tier=1,
                        raw_score=0.90,
                        attribution="nLab",
                        latency_ms=ms,
                        cached=cached_sr and top_cached,
                    )
                ]
        except SearchError:
            pass

        ms = int((time.monotonic() - t0) * 1000)
        lines = [
            f"• **[{lbl}](https://ncatlab.org/nlab/show/{sl})**" for sl, lbl in matches
        ]
        return [
            SearchHit(
                source_id="nlab",
                source_label=SOURCE_LABELS["nlab"],
                title=f"nLab: {top_title} ({len(matches)} matches)",
                url=f"https://ncatlab.org/nlab/show/{top_slug}",
                snippet="\n".join(lines),
                match_tier=2,
                raw_score=0.84,
                attribution="nLab",
                latency_ms=ms,
                cached=cached_sr,
            )
        ]

    async def _search_kerodon_live(self, query: str) -> list[SearchHit]:
        t0 = time.monotonic()
        cleaned = query.strip()
        if re.fullmatch(r"[0-9A-Za-z]{4}", cleaned):
            tag = cleaned.upper()
            url = self.http.url_for("kerodon", "https://kerodon.net", f"/tag/{tag}")
            raw, cached = await self.http.fetch_text(
                "kerodon", url, ttl_secs=TTL_LONG_S, timeout_s=3.5
            )
            unit = parse_kerodon_tag_html(tag, raw)
            if unit is None:
                return []
            ms = int((time.monotonic() - t0) * 1000)
            return [
                self._ref_unit_to_hit(
                    unit, match_tier=0, score=1.0, latency_ms=ms, cached=cached
                )
            ]

        q = urllib.parse.quote(cleaned)
        url = self.http.url_for("kerodon", "https://kerodon.net", f"/search?query={q}")
        raw, cached = await self.http.fetch_text(
            "kerodon", url, ttl_secs=TTL_LONG_S, timeout_s=4.5
        )
        pairs = parse_kerodon_search_html(raw, limit=5)
        if not pairs:
            return []

        async def _fetch_kerodon_tag(tag_code: str) -> tuple[RefUnit, bool] | None:
            try:
                t_url = self.http.url_for(
                    "kerodon", "https://kerodon.net", f"/tag/{tag_code}"
                )
                t_raw, t_cached = await self.http.fetch_text(
                    "kerodon", t_url, ttl_secs=TTL_LONG_S, timeout_s=3.0
                )
                unit = parse_kerodon_tag_html(tag_code, t_raw)
                return (unit, t_cached) if unit is not None else None
            except SearchError:
                return None

        fetched_k = await asyncio.gather(*[_fetch_kerodon_tag(t) for t, _ in pairs[:2]])
        ms = int((time.monotonic() - t0) * 1000)
        rich_k: list[SearchHit] = []
        for idx, item in enumerate(fetched_k):
            if item is None:
                continue
            unit, t_cached = item
            rich_k.append(
                self._ref_unit_to_hit(
                    unit,
                    match_tier=1 if idx == 0 else 2,
                    score=max(0.80, 0.94 - idx * 0.06),
                    latency_ms=ms,
                    cached=cached and t_cached,
                )
            )
        if rich_k:
            return rich_k

        lines = [
            f"• **[Tag {tag}](https://kerodon.net/tag/{tag})** — {lbl}"
            for tag, lbl in pairs
        ]
        first_tag, first_lbl = pairs[0]
        return [
            SearchHit(
                source_id="kerodon",
                source_label=SOURCE_LABELS["kerodon"],
                title=f"Kerodon: {first_lbl} (Tag {first_tag})",
                url=f"https://kerodon.net/tag/{first_tag}",
                snippet="\n".join(lines),
                match_tier=1,
                raw_score=0.92,
                attribution="Kerodon · Jacob Lurie",
                latency_ms=ms,
                cached=cached,
            )
        ]

    async def _search_stackexchange(
        self, query: str, *, site: str, source_id: str
    ) -> list[SearchHit]:
        t0 = time.monotonic()
        q = urllib.parse.quote(query)
        url = self.http.url_for(
            source_id,
            "https://api.stackexchange.com",
            f"/2.3/search/advanced?order=desc&sort=votes&q={q}"
            f"&pagesize=3&site={site}&filter=withbody",
        )
        raw, cached = await self.http.fetch_text(source_id, url, ttl_secs=TTL_SHORT_S)
        data = json.loads(raw)
        items = data.get("items", []) if isinstance(data, dict) else []

        # Batch-fetch accepted answers (or top answer for #1) to show actual answers
        ans_by_qid: dict[int, tuple[str, int, bool]] = {}
        accepted_ids = [
            int(it["accepted_answer_id"])
            for it in items[:3]
            if isinstance(it, dict) and it.get("accepted_answer_id")
        ]
        if accepted_ids:
            try:
                ids_str = ";".join(str(aid) for aid in accepted_ids)
                a_url = self.http.url_for(
                    source_id,
                    "https://api.stackexchange.com",
                    f"/2.3/answers/{ids_str}?site={site}&filter=withbody",
                )
                a_raw, _ = await self.http.fetch_text(
                    source_id, a_url, ttl_secs=TTL_SHORT_S, timeout_s=2.5
                )
                a_data = json.loads(a_raw)
                for a_it in a_data.get("items", []) if isinstance(a_data, dict) else []:
                    qid = int(a_it.get("question_id", 0))
                    ab = clean_snippet(
                        strip_html(str(a_it.get("body", ""))), max_len=520
                    )
                    if qid and ab:
                        ans_by_qid[qid] = (ab, int(a_it.get("score", 0)), True)
            except (SearchError, ValueError, KeyError):
                pass

        if items and isinstance(items[0], dict):
            top_qid = int(items[0].get("question_id", 0))
            if (
                top_qid
                and top_qid not in ans_by_qid
                and int(items[0].get("answer_count", 0))
            ):
                try:
                    qa_url = self.http.url_for(
                        source_id,
                        "https://api.stackexchange.com",
                        f"/2.3/questions/{top_qid}/answers?order=desc&sort=votes"
                        f"&pagesize=1&site={site}&filter=withbody",
                    )
                    qa_raw, _ = await self.http.fetch_text(
                        source_id, qa_url, ttl_secs=TTL_SHORT_S, timeout_s=2.0
                    )
                    qa_data = json.loads(qa_raw)
                    qa_items = (
                        qa_data.get("items", []) if isinstance(qa_data, dict) else []
                    )
                    if qa_items:
                        ab = clean_snippet(
                            strip_html(str(qa_items[0].get("body", ""))), max_len=520
                        )
                        if ab:
                            ans_by_qid[top_qid] = (
                                ab,
                                int(qa_items[0].get("score", 0)),
                                False,
                            )
                except (SearchError, ValueError, KeyError):
                    pass

        ms = int((time.monotonic() - t0) * 1000)
        hits: list[SearchHit] = []
        for idx, item in enumerate(items[:3]):
            title = clean_snippet(str(item.get("title", "")), max_len=160)
            link = str(item.get("link", ""))
            score = int(item.get("score", 0))
            ans = int(item.get("answer_count", 0))
            qid = int(item.get("question_id", 0))
            tags = ", ".join(f"`{t}`" for t in (item.get("tags") or [])[:4])
            meta = f"**Score:** {score} · **Answers:** {ans}"
            if tags:
                meta += f" · {tags}"
            parts_se = [meta]
            q_excerpt = clean_snippet(
                strip_html(str(item.get("body", ""))), max_len=240
            )
            raw_se_parts = [str(item.get("body", ""))]
            if qid in ans_by_qid:
                ans_text, ans_score, is_acc = ans_by_qid[qid]
                label = "Accepted Answer" if is_acc else "Top Answer"
                if q_excerpt:
                    parts_se.append(f"**Question:** {q_excerpt}")
                parts_se.append(f"**{label}** (score {ans_score}): {ans_text}")
            elif q_excerpt:
                parts_se.append(q_excerpt)
            raw_m = "\n".join(
                extract_math_fragments("\n".join(raw_se_parts), max_fragments=3)
            )
            hits.append(
                SearchHit(
                    source_id=source_id,
                    source_label=SOURCE_LABELS[source_id],
                    title=title or f"{SOURCE_LABELS[source_id]} Q&A",
                    url=link,
                    snippet="\n\n".join(parts_se),
                    match_tier=2 if idx == 0 else 3,
                    raw_score=max(0.45, 0.82 - idx * 0.12),
                    attribution=f"CC-BY-SA · {SOURCE_LABELS[source_id]}",
                    latency_ms=ms,
                    cached=cached,
                    raw_math=raw_m,
                )
            )
        return hits

    def _ref_unit_to_hit(
        self,
        unit: RefUnit,
        *,
        match_tier: int,
        score: float,
        latency_ms: int,
        cached: bool = True,
    ) -> SearchHit:
        snippet = f"*{unit.citation}*\n{clean_snippet(unit.statement, max_len=780)}"
        return SearchHit(
            source_id=unit.book_id,
            source_label=SOURCE_LABELS.get(unit.book_id, unit.book_title),
            title=unit.title,
            url=unit.url,
            snippet=snippet,
            match_tier=match_tier,
            raw_score=score,
            attribution=unit.license or unit.book_title,
            latency_ms=latency_ms,
            cached=cached,
        )

    def _search_ref_local(
        self,
        query: str,
        *,
        book_id: str | None = None,
        strict_federated: bool = False,
        limit: int = 6,
    ) -> list[SearchHit]:
        t0 = time.monotonic()
        rows = self.store.search_ref_units(
            query,
            book_id=book_id,
            strict_federated=strict_federated,
            limit=limit,
        )
        ms = int((time.monotonic() - t0) * 1000)
        return [
            self._ref_unit_to_hit(u, match_tier=tier, score=score, latency_ms=ms)
            for u, tier, score in rows
        ]

    async def _search_urbandict(self, query: str) -> list[SearchHit]:
        t0 = time.monotonic()
        q = urllib.parse.quote(query)
        url = self.http.url_for(
            "urbandict",
            "https://api.urbandictionary.com",
            f"/v0/define?term={q}",
        )
        raw, cached = await self.http.fetch_text("urbandict", url, ttl_secs=TTL_SHORT_S)
        data = json.loads(raw)
        entries = data.get("list", []) if isinstance(data, dict) else []
        if not entries:
            return []

        def _quality(e: dict[str, Any]) -> float:
            up = max(0, int(e.get("thumbs_up", 0)))
            down = max(0, int(e.get("thumbs_down", 0)))
            ratio = (up + 1) / (up + down + 2)
            return ratio * (up**0.35)

        ranked = sorted(entries, key=_quality, reverse=True)
        top = ranked[0]
        word = str(top.get("word", query))
        defn = clean_snippet(
            str(top.get("definition", "")).replace("[", "").replace("]", ""),
            max_len=500,
        )
        example = clean_snippet(
            str(top.get("example", "")).replace("[", "").replace("]", ""),
            max_len=240,
        )
        up = int(top.get("thumbs_up", 0))
        down = int(top.get("thumbs_down", 0))
        body = defn
        if example:
            body += f"\n> *{example}*"
        body += f"\n-# 👍 {up} · 👎 {down}"
        ms = int((time.monotonic() - t0) * 1000)
        return [
            SearchHit(
                source_id="urbandict",
                source_label=SOURCE_LABELS["urbandict"],
                title=f"🔞 {word} (Urban Dictionary)",
                url=str(
                    top.get(
                        "permalink",
                        f"https://www.urbandictionary.com/define.php?term={q}",
                    )
                ),
                snippet=body,
                match_tier=1,
                raw_score=0.88,
                attribution="NSFW · Urban Dictionary",
                is_nsfw=True,
                latency_ms=ms,
                cached=cached,
            )
        ]

    # ── Tier A Local Execution ───────────────────────────────────────

    async def _search_cas(self, query: str) -> list[SearchHit]:
        t0 = time.monotonic()
        res = await evaluate_cas(query)
        ms = int((time.monotonic() - t0) * 1000)
        lines = [f"**Input:** `{res.input_expr}`", f"**Result:** `{res.exact}`"]
        if res.approx is not None:
            lines.append(f"**Decimal:** `≈ {res.approx}`")
        return [
            SearchHit(
                source_id="cas",
                source_label=SOURCE_LABELS["cas"],
                title=f"SymPy CAS ({res.op})",
                url="",
                snippet="\n".join(lines),
                match_tier=0,
                raw_score=1.0,
                attribution="BSD · Local SymPy CAS (free offline)",
                latency_ms=ms,
                cached=True,
                raw_math=res.latex,
            )
        ]

    def _search_tier_a_local(
        self, query: str, *, source_id: str | None = None, limit: int = 8
    ) -> list[SearchHit]:
        t0 = time.monotonic()
        hits: list[SearchHit] = []

        # Special handling: π-Base boolean trait formula
        if source_id in (None, "pibase") and any(
            tok in query.lower() for tok in ("~", "¬", "+", " not ", " and ")
        ):
            matches = self.store.evaluate_pibase_formula(query, limit=5)
            ms = int((time.monotonic() - t0) * 1000)
            if matches:
                lines = [
                    f"• **[{m.name}]({m.url})** (`{m.space_id}`) — "
                    f"{clean_snippet(m.description, max_len=160)}"
                    for m in matches
                ]
                hits.append(
                    SearchHit(
                        source_id="pibase",
                        source_label=SOURCE_LABELS["pibase"],
                        title=f"π-Base: {query} ({len(matches)} space(s))",
                        url="https://topology.pi-base.org/spaces?q="
                        + urllib.parse.quote(query),
                        snippet="\n".join(lines),
                        match_tier=0 if source_id == "pibase" else 2,
                        raw_score=0.98,
                        attribution="CC-BY-4.0 · π-Base (local trait engine)",
                        latency_ms=ms,
                        cached=True,
                    )
                )

        # Special handling: OEIS integer sequence lookup in local stripped table
        if source_id in (None, "oeis") and re.fullmatch(
            r"-?\d+(?:[,\s]+-?\d+){3,}", query.strip()
        ):
            seq_csv = ",".join(re.findall(r"-?\d+", query))
            seq_matches = self.store.lookup_oeis_sequence(seq_csv, limit=3)
            ms = int((time.monotonic() - t0) * 1000)
            for idx, (aid, name, stripped) in enumerate(seq_matches):
                hits.append(
                    SearchHit(
                        source_id="oeis",
                        source_label=SOURCE_LABELS["oeis"],
                        title=f"{aid} — {name[:72]}",
                        url=f"https://oeis.org/{aid}",
                        snippet=f"{name}\n**Terms:** `{stripped.strip(',')[:140]}`",
                        match_tier=0,
                        raw_score=1.0 - idx * 0.1,
                        attribution="OEIS (local index)",
                        latency_ms=ms,
                        cached=True,
                    )
                )

        for doc, tier, score in self.store.search_local(
            query, source_id=source_id, limit=limit
        ):
            ms = int((time.monotonic() - t0) * 1000)
            hits.append(_doc_to_hit(doc, match_tier=tier, score=score, latency_ms=ms))
        return hits

    # ── Tier A Bulk Dump Syncers ─────────────────────────────────────

    async def sync_source(self, source_id: str) -> tuple[int, str]:
        """Download and atomically index a free Tier A bulk dump into search.db."""
        async with self._sync_lock:
            sid = source_id.casefold()
            if sid == "stacks":
                url = self.http.url_for(
                    "stacks_dump",
                    "https://raw.githubusercontent.com",
                    "/stacks/stacks-project/master/tags/tags",
                )
                raw = (await self.http.fetch_bytes("stacks_dump", url)).decode(
                    "utf-8", "replace"
                )
                docs: list[IndexedDoc] = []
                for line in raw.splitlines():
                    if not line or line.startswith("#") or "," not in line:
                        continue
                    tag, label = line.split(",", 1)
                    tag = tag.strip().upper()
                    label = label.strip()
                    if len(tag) != 4:
                        continue
                    docs.append(
                        IndexedDoc(
                            doc_id=f"stacks:{tag}",
                            source_id="stacks",
                            external_id=tag,
                            title=f"Tag {tag} — {label}",
                            summary=f"Stacks Project Tag {tag} (`{label}`).",
                            url=f"https://stacks.math.columbia.edu/tag/{tag}",
                            tags_text=f"{tag} {label.replace('-', ' ')}",
                            license="GFDL · Stacks Project",
                        )
                    )
                count = self.store.replace_source_docs(
                    "stacks", docs, detail="github tags/tags"
                )
                return count, "stacks/tags"

            if sid == "rmzoo":
                url = self.http.url_for(
                    "rmzoo_dump",
                    "https://raw.githubusercontent.com",
                    "/ericastor/rmzoo/master/results.txt",
                )
                raw = (await self.http.fetch_bytes("rmzoo_dump", url)).decode(
                    "utf-8", "replace"
                )
                principles: dict[str, list[str]] = {}
                for line in raw.splitlines():
                    stripped = line.strip()
                    if not stripped or stripped.startswith("#"):
                        continue
                    tokens = stripped.split()
                    if len(tokens) >= 3 and tokens[1] in {
                        "->",
                        "-/>",
                        "=>",
                        "=/=>",
                        "=>*",
                        "<-",
                    }:
                        lhs, op, rhs = tokens[0], tokens[1], tokens[2]
                        principles.setdefault(lhs, []).append(f"{lhs} {op} {rhs}")
                        principles.setdefault(rhs, []).append(f"{lhs} {op} {rhs}")
                docs = [
                    IndexedDoc(
                        doc_id=f"rmzoo:{p}",
                        source_id="rmzoo",
                        external_id=p,
                        title=f"{p} (Computability / RM Zoo)",
                        summary="Known relations: " + "; ".join(rels[:6]),
                        url="https://rmzoo.math.uconn.edu/",
                        tags_text=f"{p} reverse mathematics computability zoo",
                        license="MIT · RM Zoo",
                    )
                    for p, rels in sorted(principles.items())
                ]
                count = self.store.replace_source_docs(
                    "rmzoo", docs, detail="github results.txt"
                )
                return count, "rmzoo/results.txt"

            if sid == "isgci":
                url = self.http.url_for(
                    "isgci_dump",
                    "https://www.graphclasses.org",
                    "/data.zip",
                )
                raw_zip = await self.http.fetch_bytes("isgci_dump", url)
                docs = []
                with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
                    xml_names = [n for n in zf.namelist() if n.endswith(".xml")]
                    if xml_names:
                        root = ET.fromstring(zf.read(xml_names[0]))
                        id_to_name: dict[str, str] = {}
                        for gc in root.iter("GraphClass"):
                            gid = gc.attrib.get("id", "")
                            nm = (gc.findtext("name") or "").strip()
                            if gid and nm:
                                id_to_name[gid] = clean_latex(nm)
                        supers_map: dict[str, list[str]] = {}
                        subs_map: dict[str, list[str]] = {}
                        for inc in root.iter("incl"):
                            sup = inc.attrib.get("super", "")
                            sub = inc.attrib.get("sub", "")
                            if sup in id_to_name and sub in id_to_name:
                                supers_map.setdefault(sub, []).append(id_to_name[sup])
                                subs_map.setdefault(sup, []).append(id_to_name[sub])
                        key_probs = (
                            "Recognition",
                            "Colourability",
                            "3-Colourability",
                            "Clique",
                            "Independent set",
                            "Domination",
                            "Hamiltonian cycle",
                            "Graph isomorphism",
                            "Feedback vertex set",
                            "Clique cover",
                            "Maximum cut",
                        )
                        for gc in root.iter("GraphClass"):
                            gid = gc.attrib.get("id", "")
                            clean_name = id_to_name.get(gid, "")
                            if not gid or not clean_name:
                                continue
                            prob_map: dict[str, str] = {}
                            for pr in gc.findall("problem"):
                                pn = (pr.attrib.get("name") or "").strip()
                                cx = (pr.attrib.get("complexity") or "").strip()
                                if pn and cx and cx.lower() != "unknown":
                                    prob_map[pn] = cx
                            c_parts = [
                                f"{pn}: `{prob_map[pn]}`"
                                for pn in key_probs
                                if pn in prob_map
                            ][:6]
                            summary_lines: list[str] = []
                            if c_parts:
                                summary_lines.append(
                                    "**Complexity:** " + " · ".join(c_parts)
                                )
                            sups = list(dict.fromkeys(supers_map.get(gid, [])))[:4]
                            subs = list(dict.fromkeys(subs_map.get(gid, [])))[:4]
                            if sups:
                                summary_lines.append(
                                    "**Superclasses:** " + ", ".join(sups)
                                )
                            if subs:
                                summary_lines.append(
                                    "**Subclasses:** " + ", ".join(subs)
                                )
                            summary_txt = (
                                "\n".join(summary_lines)
                                or f"Graph class **{clean_name}** (`{gid}`) in ISGCI."
                            )
                            docs.append(
                                IndexedDoc(
                                    doc_id=f"isgci:{gid}",
                                    source_id="isgci",
                                    external_id=gid,
                                    title=f"{clean_name} (ISGCI {gid})",
                                    summary=summary_txt,
                                    url=f"https://www.graphclasses.org/classes/{gid}.html",
                                    tags_text=f"{gid} {clean_name} graph class",
                                    license="ISGCI",
                                )
                            )
                count = self.store.replace_source_docs(
                    "isgci", docs, detail="graphclasses data.zip"
                )
                return count, "isgci/data.zip"

            if sid == "oeis":
                names_url = self.http.url_for("oeis", "https://oeis.org", "/names.gz")
                stripped_url = self.http.url_for(
                    "oeis", "https://oeis.org", "/stripped.gz"
                )
                names_gz = await self.http.fetch_bytes("oeis", names_url)
                stripped_gz = await self.http.fetch_bytes("oeis", stripped_url)
                name_map: dict[str, str] = {}
                for line in (
                    gzip.decompress(names_gz).decode("utf-8", "replace").splitlines()
                ):
                    if line.startswith("A") and " " in line:
                        aid, title = line.split(" ", 1)
                        name_map[aid.strip()] = title.strip()
                seq_rows: list[tuple[str, str, str]] = []
                for line in (
                    gzip.decompress(stripped_gz).decode("utf-8", "replace").splitlines()
                ):
                    if line.startswith("A") and " " in line:
                        aid, seq = line.split(" ", 1)
                        aid = aid.strip()
                        seq_rows.append((aid, name_map.get(aid, aid), seq.strip()))
                count = self.store.replace_oeis_sequences(seq_rows)
                return count, "oeis names.gz+stripped.gz"

            if sid == "gabber_ramero":
                url = self.http.url_for(
                    "gabber_ramero_dump",
                    "https://arxiv.org",
                    "/e-print/math/0409584",
                )
                raw_tar = await self.http.fetch_bytes("gabber_ramero_dump", url)
                units = parse_tex_tarball(
                    raw_tar,
                    book_id="gabber_ramero",
                    book_title="Gabber-Ramero (Almost Ring Theory)",
                    base_url=GR_ARXIV,
                    license_str="arXiv:math/0409584 · Gabber-Ramero",
                )
                count = self.store.replace_ref_units(
                    "gabber_ramero", units, detail="arXiv math/0409584 .tex"
                )
                return count, "arXiv math/0409584 (.tex)"

            if sid == "leinster":
                url = self.http.url_for(
                    "leinster_dump",
                    "https://arxiv.org",
                    "/e-print/1612.09375",
                )
                raw_tar = await self.http.fetch_bytes("leinster_dump", url)
                units = parse_tex_tarball(
                    raw_tar,
                    book_id="leinster",
                    book_title="Leinster (Basic Category Theory)",
                    base_url=LEINSTER_ARXIV,
                    license_str="arXiv:1612.09375 · Tom Leinster",
                )
                count = self.store.replace_ref_units(
                    "leinster", units, detail="arXiv 1612.09375 .tex"
                )
                return count, "arXiv 1612.09375 (.tex)"

            if sid == "knotinfo":
                url = self.http.url_for(
                    "knotinfo_dump",
                    "https://raw.githubusercontent.com",
                    "/soehms/database_knotinfo/main/database_knotinfo/"
                    "csv_data/knotinfo_data_complete.csv",
                )
                csv_text = (
                    await self.http.fetch_bytes(
                        "knotinfo_dump",
                        url,
                        timeout_s=60.0,
                        max_bytes=120_000_000,
                    )
                ).decode("utf-8", "replace")
                units = parse_knotinfo_csv(csv_text)
                count = self.store.replace_ref_units(
                    "knotinfo", units, detail="soehms/database_knotinfo CSV"
                )
                return count, "knotinfo_data_complete.csv"

            if sid == "etc":
                url = self.http.url_for(
                    "etc_dump",
                    "https://faculty.evansville.edu",
                    "/ck6/encyclopedia/ETC.html",
                )
                html_text = (await self.http.fetch_bytes("etc_dump", url)).decode(
                    "utf-8", "replace"
                )
                units = parse_etc_html(html_text)
                count = self.store.replace_ref_units("etc", units, detail="ETC.html")
                return count, "ETC.html"

            if sid == "nlab":
                url = self.http.url_for(
                    "nlab", "https://ncatlab.org", "/nlab/all_pages"
                )
                html_text = (
                    await self.http.fetch_bytes("nlab", url, timeout_s=30.0)
                ).decode("utf-8", "replace")
                pages = parse_nlab_all_pages_html(html_text)
                docs = [
                    IndexedDoc(
                        doc_id=f"nlab:{slug}",
                        source_id="nlab",
                        external_id=slug,
                        title=f"{title} (nLab)",
                        summary=f"nLab page: {title}.",
                        url=f"https://ncatlab.org/nlab/show/{slug}",
                        tags_text=f"{title} nlab",
                        license="nLab",
                    )
                    for slug, title in pages
                ]
                count = self.store.replace_source_docs(
                    "nlab", docs, detail="ncatlab.org/nlab/all_pages"
                )
                return count, "nlab/all_pages"

            if sid == "pibase":
                url = self.http.url_for(
                    "pibase_dump",
                    "https://codeload.github.com",
                    "/pi-base/data/tar.gz/refs/heads/main",
                )
                raw_tar = await self.http.fetch_bytes(
                    "pibase_dump", url, timeout_s=45.0
                )
                props, spaces = parse_pibase_tarball(raw_tar)
                count = self.store.replace_pibase_data(props, spaces)
                return count, f"{len(spaces)} spaces, {len(props)} props"

            if sid == "adjectives":
                url = self.http.url_for(
                    "adjectives_dump",
                    "https://codeload.github.com",
                    "/jessetvogel/adjectives-project-data/tar.gz/refs/heads/main",
                )
                raw_tar = await self.http.fetch_bytes("adjectives_dump", url)
                parsed_adj = parse_adjectives_tarball(raw_tar)
                docs = [
                    IndexedDoc(
                        doc_id=f"adjectives:{ext_id}",
                        source_id="adjectives",
                        external_id=ext_id,
                        title=title,
                        summary=summary,
                        url=link,
                        tags_text=tags,
                        license="MIT · Adjectives Project",
                    )
                    for ext_id, title, summary, link, tags in parsed_adj
                ]
                count = self.store.replace_source_docs(
                    "adjectives", docs, detail="adjectives-project-data"
                )
                return count, "adjectives-project-data"

            if sid == "czoo":
                url = self.http.url_for(
                    "czoo_dump",
                    "https://raw.githubusercontent.com",
                    "/Timeroot/ZooClasses/main/generated/classes.json",
                )
                raw_json = (await self.http.fetch_bytes("czoo_dump", url)).decode(
                    "utf-8", "replace"
                )
                parsed_cz = parse_czoo_json(raw_json)
                docs = [
                    IndexedDoc(
                        doc_id=f"czoo:{ext_id}",
                        source_id="czoo",
                        external_id=ext_id,
                        title=title,
                        summary=summary,
                        url=link,
                        tags_text=tags,
                        license="Complexity Zoo",
                    )
                    for ext_id, title, summary, link, tags in parsed_cz
                ]
                count = self.store.replace_source_docs(
                    "czoo", docs, detail="ZooClasses classes.json"
                )
                return count, "ZooClasses/classes.json"

            gh_tex_books: dict[str, tuple[str, str, str, str]] = {
                "hott": (
                    "/HoTT/book/tar.gz/refs/heads/master",
                    "HoTT Book",
                    "https://homotopytypetheory.org/book/",
                    "CC-BY-SA · HoTT Book",
                ),
                "napkin": (
                    "/vEnhance/napkin/tar.gz/refs/heads/main",
                    "Evan Chen (Napkin)",
                    "https://web.evanchen.cc/napkin.html",
                    "CC-BY-SA · Evan Chen",
                ),
                "openlogic": (
                    "/OpenLogicProject/OpenLogic/tar.gz/refs/heads/master",
                    "Open Logic Project",
                    "https://openlogicproject.org/",
                    "CC-BY-4.0 · Open Logic Project",
                ),
            }
            if sid in gh_tex_books:
                gh_path, btitle, canon_url, lic = gh_tex_books[sid]
                url = self.http.url_for(
                    f"{sid}_dump", "https://codeload.github.com", gh_path
                )
                raw_tar = await self.http.fetch_bytes(
                    f"{sid}_dump",
                    url,
                    timeout_s=60.0,
                    max_bytes=100_000_000,
                )
                units = parse_tex_tarball(
                    raw_tar,
                    book_id=sid,
                    book_title=btitle,
                    base_url=canon_url,
                    license_str=lic,
                )
                count = self.store.replace_ref_units(
                    sid, units, detail=f"github {sid} .tex"
                )
                return count, f"github {sid} (.tex)"

            if sid == "1lab":
                url = self.http.url_for(
                    "1lab_dump",
                    "https://codeload.github.com",
                    "/the1lab/1lab/tar.gz/refs/heads/main",
                )
                raw_tar = await self.http.fetch_bytes("1lab_dump", url, timeout_s=45.0)
                units = parse_1lab_tarball(raw_tar)
                count = self.store.replace_ref_units(
                    "1lab", units, detail="the1lab/1lab .lagda.md"
                )
                return count, "the1lab/1lab (.lagda.md)"

            if sid == "milne":
                pdftotext = await _resolve_pdftotext()
                if not pdftotext:
                    raise SearchError(
                        "`pdftotext` is unavailable; using curated Milne index."
                    )
                all_milne: list[RefUnit] = []
                synced_books = 0
                for rel_path, btitle in MILNE_BOOKS:
                    url = self.http.url_for(
                        "milne_dump", "https://www.jmilne.org", rel_path
                    )
                    canon_pdf = f"https://www.jmilne.org{rel_path}"
                    try:
                        pdf_bytes = await self.http.fetch_bytes(
                            "milne_dump", url, timeout_s=30.0
                        )
                        proc = await asyncio.create_subprocess_exec(
                            pdftotext,
                            "-",
                            "-",
                            stdin=asyncio.subprocess.PIPE,
                            stdout=asyncio.subprocess.PIPE,
                            stderr=asyncio.subprocess.PIPE,
                        )
                        out, _ = await asyncio.wait_for(
                            proc.communicate(pdf_bytes), timeout=30.0
                        )
                        if proc.returncode != 0:
                            continue
                        pages = out.decode("utf-8", "replace").split("\x0c")
                        book_units = parse_pdf_pages(
                            pages,
                            book_id="milne",
                            book_title=btitle,
                            pdf_url=canon_pdf,
                            license_str=f"{btitle} (public PDF)",
                            max_units=250,
                        )
                        # Make unit_ids unique per Milne book file
                        slug = rel_path.rsplit("/", 1)[-1].removesuffix(".pdf")
                        short_book = btitle.split("—")[-1].strip()
                        for u in book_units:
                            unit_title = f"{u.title} ({short_book})"[:140]
                            all_milne.append(
                                RefUnit(
                                    unit_id=f"milne:{slug}:{u.unit_id}",
                                    book_id="milne",
                                    book_title=btitle,
                                    unit_kind=u.unit_kind,
                                    unit_number=u.unit_number,
                                    title=unit_title,
                                    defined_terms=(
                                        f"{u.defined_terms} {btitle}"
                                    ).strip()[:240],
                                    statement=u.statement,
                                    citation=u.citation,
                                    url=u.url,
                                    page_num=u.page_num,
                                    license=u.license,
                                )
                            )
                        synced_books += 1
                    except (SearchError, ExtractionQualityError, TimeoutError):
                        continue
                if not all_milne:
                    raise SearchError("No Milne books could be parsed cleanly.")
                count = self.store.replace_ref_units(
                    "milne", all_milne, detail=f"{synced_books} Milne PDFs"
                )
                return count, f"{synced_books} Milne books"

            pdf_catalog: dict[str, tuple[str, str, str, str]] = {
                "friedl": (
                    "https://friedl.app.uni-regensburg.de",
                    "/papers/1t-total--algebraic-topology-3.5.-final-v2.pdf",
                    "Friedl (Algebraic Topology)",
                    FRIEDL_PDF,
                ),
                "hatcher": (
                    "https://pi.math.cornell.edu",
                    "/~hatcher/AT/AT.pdf",
                    "Hatcher (Algebraic Topology)",
                    HATCHER_PDF,
                ),
                "vakil": (
                    "https://math.stanford.edu",
                    "/~vakil/216blog/FOAGnov1817public.pdf",
                    "Vakil (The Rising Sea)",
                    VAKIL_PDF,
                ),
                "riehl": (
                    "https://emilyriehl.github.io",
                    "/files/context.pdf",
                    "Riehl (Category Theory in Context)",
                    RIEHL_PDF,
                ),
            }
            if sid in pdf_catalog:
                pdftotext = await _resolve_pdftotext()
                if not pdftotext:
                    raise SearchError(
                        "`pdftotext` is unavailable; using curated "
                        f"`{sid}` index instead."
                    )
                base_host, path_part, btitle, canon_pdf = pdf_catalog[sid]
                url = self.http.url_for(f"{sid}_dump", base_host, path_part)
                pdf_bytes = await self.http.fetch_bytes(
                    f"{sid}_dump", url, timeout_s=45.0
                )
                proc = await asyncio.create_subprocess_exec(
                    pdftotext,
                    "-",
                    "-",
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                out, _ = await asyncio.wait_for(
                    proc.communicate(pdf_bytes), timeout=45.0
                )
                if proc.returncode != 0:
                    raise SearchError(f"`pdftotext` failed for `{sid}`.")
                pages = out.decode("utf-8", "replace").split("\x0c")
                units = parse_pdf_pages(
                    pages,
                    book_id=sid,
                    book_title=btitle,
                    pdf_url=canon_pdf,
                    license_str=f"{btitle} (public PDF)",
                )
                count = self.store.replace_ref_units(
                    sid, units, detail=f"PDF ({len(pages)} pages)"
                )
                return count, f"{sid} PDF ({len(pages)} pages)"

            raise SearchError(
                f"Sync not supported for `{source_id}`. Try `?s sync all` or one of: "
                + ", ".join(f"`{s}`" for s in (*ALL_SYNC_SOURCES, "oeis"))
            )

    # ── Main Federated Search Entrypoint ─────────────────────────────

    async def _run_bounded_tasks(
        self,
        tasks_map: dict[str, Coroutine[Any, Any, list[SearchHit]]],
        *,
        timeout_s: float,
    ) -> tuple[list[SearchHit], list[str], list[str]]:
        if not tasks_map:
            return [], [], []
        task_objs: dict[asyncio.Task[list[SearchHit]], str] = {
            asyncio.create_task(coro): sid for sid, coro in tasks_map.items()
        }
        done, pending = await asyncio.wait(task_objs.keys(), timeout=timeout_s)
        timed_out: list[str] = []
        for pt in pending:
            sid = task_objs[pt]
            timed_out.append(sid)
            self.http.breakers.record_failure(sid, "timeout")
            pt.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

        hits: list[SearchHit] = []
        failed: list[str] = []
        for dt in done:
            sid = task_objs[dt]
            try:
                res = dt.result()
                hits.extend(res)
            except Exception as exc:
                failed.append(sid)
                log.debug("Search adapter %s failed: %s", sid, exc)
        return hits, timed_out, failed

    async def search(
        self,
        raw_query: str,
        *,
        is_nsfw_channel: bool,
        forced_source: str | None = None,
    ) -> SearchResponse:
        t0 = time.monotonic()
        parsed = classify_query(raw_query)
        if forced_source:
            parsed = ParsedQuery(
                raw=raw_query,
                query=parsed.query or raw_query.strip(),
                modality=forced_source,
                explicit_source=forced_source,
                normalized_id=parsed.normalized_id,
            )

        if not parsed.query:
            return SearchResponse(
                parsed=parsed,
                hits=(),
                total_ms=int((time.monotonic() - t0) * 1000),
                notice=(
                    "Provide a query (e.g. `?s A000108`, "
                    "`?s compact + ~metrizable`, `?s integrate x^2*exp(x) dx`)."
                ),
            )

        # Strict NSFW gate on Urban Dictionary (!ud)
        if parsed.modality == "urbandict":
            if not is_nsfw_channel:
                raise NSFWRequiredError(
                    "`!ud` (Urban Dictionary) is restricted to "
                    "age-restricted (NSFW) channels."
                )
            hits, timed_out, failed = await self._run_bounded_tasks(
                {"urbandict": self._search_urbandict(parsed.query)},
                timeout_s=PER_SOURCE_TIMEOUT_S,
            )
            return SearchResponse(
                parsed=parsed,
                hits=tuple(hits),
                timed_out_sources=tuple(timed_out),
                failed_sources=tuple(failed),
                total_ms=int((time.monotonic() - t0) * 1000),
            )

        # Direct CAS calculation (SymPy replacement for Wolfram|Alpha)
        if parsed.modality == "cas":
            try:
                cas_hits = await self._search_cas(parsed.query)
                return SearchResponse(
                    parsed=parsed,
                    hits=tuple(cas_hits),
                    total_ms=int((time.monotonic() - t0) * 1000),
                )
            except CasError as exc:
                if parsed.explicit_source == "cas":
                    return SearchResponse(
                        parsed=parsed,
                        hits=(),
                        total_ms=int((time.monotonic() - t0) * 1000),
                        notice=str(exc),
                    )
                # Non-explicit math-ish text fell through -> federated search

        # Direct explicit-source or structured-modality routing
        local_hits: list[SearchHit] = []
        live_tasks: dict[str, Coroutine[Any, Any, list[SearchHit]]] = {}
        preferred: set[str] = set()

        mod = parsed.modality
        q = parsed.query

        if mod == "oeis":
            preferred.add("oeis")
            local_hits.extend(self._search_tier_a_local(q, source_id="oeis", limit=4))
            if not local_hits or parsed.explicit_source == "oeis":
                live_tasks["oeis"] = self._search_oeis_live(q)
        elif mod == "lmfdb":
            preferred.add("lmfdb")
            live_tasks["lmfdb"] = self._search_lmfdb(q)
        elif mod == "stacks":
            preferred.add("stacks")
            local_stacks = self._search_tier_a_local(q, source_id="stacks", limit=4)
            has_rich_stacks = False
            for hit in local_stacks:
                if hit.snippet.startswith("Stacks Project Tag "):
                    local_hits.append(
                        SearchHit(
                            source_id=hit.source_id,
                            source_label=hit.source_label,
                            title=hit.title,
                            url=hit.url,
                            snippet=hit.snippet,
                            match_tier=3,
                            raw_score=0.25,
                            attribution=hit.attribution,
                            latency_ms=hit.latency_ms,
                            cached=hit.cached,
                        )
                    )
                else:
                    has_rich_stacks = True
                    local_hits.append(hit)
            if not has_rich_stacks or parsed.explicit_source == "stacks":
                live_tasks["stacks"] = self._search_stacks_live(q)
        elif mod == "kerodon":
            preferred.add("kerodon")
            local_hits.extend(self._search_ref_local(q, book_id="kerodon", limit=5))
            if not local_hits or parsed.explicit_source == "kerodon":
                live_tasks["kerodon"] = self._search_kerodon_live(q)
        elif mod == "refs":
            local_hits.extend(self._search_ref_local(q, limit=8))
        elif mod in REF_BOOK_IDS:
            preferred.add(mod)
            local_hits.extend(self._search_ref_local(q, book_id=mod, limit=6))
        elif mod == "mathoverflow":
            preferred.add("mathoverflow")
            live_tasks["mathoverflow"] = self._search_stackexchange(
                q, site="mathoverflow", source_id="mathoverflow"
            )
        elif mod == "mathse":
            preferred.add("mathse")
            live_tasks["mathse"] = self._search_stackexchange(
                q, site="math", source_id="mathse"
            )
        elif mod == "nlab":
            preferred.add("nlab")
            local_nlab = self._search_tier_a_local(q, source_id="nlab", limit=6)
            best_slug: str | None = None
            has_rich_local = False
            if local_nlab:
                top_local = local_nlab[0]
                if top_local.snippet.startswith("nLab page:"):
                    best_slug = top_local.url.rsplit("/nlab/show/", 1)[-1]
                elif top_local.match_tier == 0 or top_local.title.casefold().startswith(
                    f"{q.casefold()} ("
                ):
                    has_rich_local = True
                for hit in local_nlab:
                    if hit.snippet.startswith("nLab page:"):
                        local_hits.append(
                            SearchHit(
                                source_id=hit.source_id,
                                source_label=hit.source_label,
                                title=hit.title,
                                url=hit.url,
                                snippet=hit.snippet,
                                match_tier=3,
                                raw_score=0.2,
                                attribution=hit.attribution,
                                latency_ms=hit.latency_ms,
                                cached=hit.cached,
                            )
                        )
                    else:
                        local_hits.append(hit)
            if not has_rich_local:
                live_tasks["nlab"] = self._search_nlab_live(
                    q, candidate_slug=best_slug, allow_site_search=True
                )
        elif mod in ("pibase", "adjectives", "rmzoo", "czoo", "isgci"):
            preferred.add(mod)
            local_hits.extend(self._search_tier_a_local(q, source_id=mod, limit=6))
            if not local_hits and parsed.explicit_source is None:
                live_tasks["wikipedia"] = self._search_wikipedia(q)
        elif mod == "loogle":
            preferred.add("loogle")
            live_tasks["loogle"] = self._search_loogle(q)
        elif mod == "arxiv":
            preferred.add("arxiv")
            live_tasks["arxiv"] = self._search_arxiv(q, exact_id=parsed.normalized_id)
        elif mod == "zbmath":
            preferred.add("zbmath")
            live_tasks["zbmath"] = self._search_zbmath(q)
        elif mod == "dlmf":
            preferred.add("dlmf")
            live_tasks["dlmf"] = self._search_dlmf(q)
        elif mod == "groupnames":
            preferred.add("groupnames")
            live_tasks["groupnames"] = self._search_groupnames(q)
            if parsed.explicit_source is None:
                live_tasks["wikipedia"] = self._search_wikipedia(q)
        elif mod == "wikipedia":
            preferred.add("wikipedia")
            live_tasks["wikipedia"] = self._search_wikipedia(q)
        elif mod == "wiktionary":
            preferred.add("wiktionary")
            live_tasks["wiktionary"] = self._search_wiktionary(q)
            if parsed.explicit_source is None:
                live_tasks["wikipedia"] = self._search_wikipedia(q)
        elif mod == "wikidata":
            preferred.add("wikidata")
            live_tasks["wikidata"] = self._search_wikidata(q)
        else:
            # Federated natural-language / ambiguous query:
            # Tier A local FTS5 sweep (<20ms) + anti-dilution ref_units + Tier B (no UD)
            local_hits.extend(self._search_tier_a_local(q, limit=6))
            local_hits.extend(self._search_ref_local(q, strict_federated=True, limit=4))
            live_tasks["wikipedia"] = self._search_wikipedia(q)
            if " " not in q and len(q) <= 32:
                live_tasks["wiktionary"] = self._search_wiktionary(q)
            live_tasks["wikidata"] = self._search_wikidata(q)
            if not any(
                h.source_id == "nlab" and not h.snippet.startswith("nLab page:")
                for h in local_hits
            ):
                stub_slug: str | None = None
                for h in local_hits:
                    if h.source_id == "nlab" and "/nlab/show/" in h.url:
                        stub_slug = h.url.rsplit("/nlab/show/", 1)[-1]
                        break
                live_tasks["nlab"] = self._search_nlab_live(
                    q, candidate_slug=stub_slug, allow_site_search=False
                )

        run_timeout = (
            6.5
            if parsed.explicit_source
            in {"nlab", "kerodon", "stacks", "mathoverflow", "mathse"}
            else self.federated_timeout_s
        )
        live_hits, timed_out, failed = await self._run_bounded_tasks(
            live_tasks, timeout_s=run_timeout
        )
        fused = fuse_hits(
            [*local_hits, *live_hits],
            preferred_sources=frozenset(preferred),
        )
        fused = await self._enrich_stub_hits(fused)
        # Belt-and-suspenders safety invariant: strip any NSFW hit in SFW channels
        if not is_nsfw_channel:
            fused = [h for h in fused if not h.is_nsfw]

        return SearchResponse(
            parsed=parsed,
            hits=tuple(fused),
            timed_out_sources=tuple(timed_out),
            failed_sources=tuple(failed),
            total_ms=int((time.monotonic() - t0) * 1000),
        )

    async def _enrich_stub_hits(self, hits: list[SearchHit]) -> list[SearchHit]:
        """Lazily hydrate top nLab/Stacks stub hits and write-through cache them."""
        targets: list[tuple[int, SearchHit]] = []
        for idx, h in enumerate(hits[:4]):
            if (
                h.source_id == "nlab"
                and h.snippet.startswith("nLab page:")
                and "/nlab/show/" in h.url
            ) or (
                h.source_id == "stacks"
                and h.snippet.startswith("Stacks Project Tag ")
                and "/tag/" in h.url
            ):
                targets.append((idx, h))
            if len(targets) >= 3:
                break
        if not targets:
            return hits

        async def _hydrate_one(
            idx: int, hit: SearchHit
        ) -> tuple[int, SearchHit] | None:
            t0 = time.monotonic()
            try:
                if hit.source_id == "nlab":
                    slug = hit.url.rsplit("/nlab/show/", 1)[-1]
                    url = self.http.url_for(
                        "nlab", "https://ncatlab.org", f"/nlab/show/{slug}"
                    )
                    raw, cached = await self.http.fetch_text(
                        "nlab", url, ttl_secs=TTL_LONG_S, timeout_s=2.2
                    )
                    parsed = parse_nlab_page_html(slug, raw)
                    if parsed is None:
                        return None
                    p_title, p_snip, p_url = parsed
                    full_title = f"{p_title} (nLab)"
                    self.store.update_doc_summary(
                        "nlab", slug, p_snip, title=full_title
                    )
                    return idx, SearchHit(
                        source_id=hit.source_id,
                        source_label=hit.source_label,
                        title=full_title,
                        url=p_url,
                        snippet=p_snip,
                        match_tier=hit.match_tier,
                        raw_score=hit.raw_score,
                        attribution=hit.attribution,
                        latency_ms=int((time.monotonic() - t0) * 1000),
                        cached=cached,
                    )
                if hit.source_id == "stacks":
                    tag = hit.url.rsplit("/tag/", 1)[-1].upper()
                    url = self.http.url_for(
                        "stacks", "https://stacks.math.columbia.edu", f"/tag/{tag}"
                    )
                    raw, cached = await self.http.fetch_text(
                        "stacks", url, ttl_secs=TTL_LONG_S, timeout_s=2.2
                    )
                    parsed = parse_stacks_tag_html(tag, raw)
                    if parsed is None:
                        return None
                    p_title, p_snip, p_url = parsed
                    self.store.update_doc_summary("stacks", tag, p_snip, title=p_title)
                    return idx, SearchHit(
                        source_id=hit.source_id,
                        source_label=hit.source_label,
                        title=p_title,
                        url=p_url,
                        snippet=p_snip,
                        match_tier=hit.match_tier,
                        raw_score=hit.raw_score,
                        attribution=hit.attribution,
                        latency_ms=int((time.monotonic() - t0) * 1000),
                        cached=cached,
                    )
            except SearchError:
                return None
            return None

        try:
            results = await asyncio.wait_for(
                asyncio.gather(*[_hydrate_one(i, h) for i, h in targets]),
                timeout=2.8,
            )
        except TimeoutError:
            return hits

        updated = list(hits)
        for item in results:
            if item is not None:
                i, new_hit = item
                updated[i] = new_hit
        return updated
