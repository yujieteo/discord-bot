"""HTTP client, circuit breakers, hit models, constants, and fusion for search."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
import urllib.parse
from collections.abc import Callable, Coroutine
from dataclasses import dataclass

import aiohttp

from friendbot.clips_media import SSRFValidatingResolver
from friendbot.search_refs import RefUnit
from friendbot.search_store import IndexedDoc, SearchStore
from friendbot.search_text import SOURCE_LABELS, ParsedQuery, clean_snippet

log = logging.getLogger(__name__)

USER_AGENT = "Capyslop/1.0 (Discord math & reference search bot)"
FEDERATED_TIMEOUT_S = 1.8
PER_SOURCE_TIMEOUT_S = 2.5
MAX_API_RESPONSE_BYTES = 2 * 1024 * 1024
MAX_DUMP_RESPONSE_BYTES = 50 * 1024 * 1024

CB_FAILURE_THRESHOLD = 3
CB_OPEN_SECS = 120.0

TTL_SHORT_S = 86_400
TTL_MEDIUM_S = 7 * 86_400
TTL_LONG_S = 30 * 86_400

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


class SearchError(Exception):
    """Base error for universal search operations."""


class NSFWRequiredError(SearchError):
    """Raised when an NSFW-only source (like !ud) is invoked in an SFW channel."""


@dataclass(frozen=True, slots=True)
class SearchHit:
    source_id: str
    source_label: str
    title: str
    url: str
    snippet: str
    match_tier: int
    raw_score: float
    attribution: str
    is_nsfw: bool = False
    latency_ms: int = 0
    cached: bool = False
    raw_math: str = ""


@dataclass(frozen=True, slots=True)
class SearchResponse:
    parsed: ParsedQuery
    hits: tuple[SearchHit, ...]
    timed_out_sources: tuple[str, ...] = ()
    failed_sources: tuple[str, ...] = ()
    total_ms: int = 0
    notice: str | None = None


@dataclass(slots=True)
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

    def _validate_url(self, url: str, *, dump: bool) -> None:
        parsed = urllib.parse.urlparse(url)
        host = (parsed.hostname or "").lower()
        if not self._allow_private and parsed.scheme.lower() != "https":
            kind = "dump URLs" if dump else "search endpoints"
            raise SearchError(f"Only HTTPS {kind} are allowed.")
        if host not in self.allowed_hosts:
            if dump:
                raise SearchError(f"Dump host `{host}` is not allowlisted.")
            raise SearchError(f"Host `{host}` is not in search allowlist.")

    async def _read_stream(
        self,
        resp: aiohttp.ClientResponse,
        *,
        chunk_size: int,
        max_bytes: int,
        err_msg: str,
    ) -> bytes:
        buf = bytearray()
        async for chunk in resp.content.iter_chunked(chunk_size):
            buf.extend(chunk)
            if len(buf) > max_bytes:
                raise SearchError(err_msg)
        return bytes(buf)

    async def _fetch_live_text(
        self,
        source_id: str,
        url: str,
        *,
        cache_key: str,
        ttl_secs: int,
        timeout_s: float,
        max_bytes: int,
        use_cache: bool,
    ) -> str:
        session = self._get_session()
        timeout = aiohttp.ClientTimeout(connect=1.5, total=timeout_s)
        async with session.get(url, timeout=timeout, allow_redirects=True) as resp:
            if resp.status == 429 or resp.status >= 500:
                self.breakers.record_failure(source_id, f"HTTP {resp.status}")
                raise SearchError(f"{source_id} returned HTTP {resp.status}.")
            if resp.status != 200:
                raise SearchError(f"{source_id} returned HTTP {resp.status}.")
            raw = await self._read_stream(
                resp,
                chunk_size=32_768,
                max_bytes=max_bytes,
                err_msg=f"{source_id} response exceeded byte cap.",
            )
            text = raw.decode("utf-8", "replace")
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
            return text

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
        self._validate_url(url, dump=False)
        cache_key = hashlib.sha256(f"{source_id}:{url}".encode()).hexdigest()
        if use_cache:
            cached = self.store.get_http_cache(cache_key)
            if cached is not None:
                self.breakers.record_success(source_id, cached=True)
                return cached.body, True

        if self.breakers.is_open(source_id):
            raise SearchError(f"{source_id} circuit breaker is open.")

        try:
            text = await self._fetch_live_text(
                source_id,
                url,
                cache_key=cache_key,
                ttl_secs=ttl_secs,
                timeout_s=timeout_s,
                max_bytes=max_bytes,
                use_cache=use_cache,
            )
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
        self._validate_url(url, dump=True)
        session = self._get_session()
        timeout = aiohttp.ClientTimeout(connect=5.0, total=timeout_s)
        async with session.get(url, timeout=timeout, allow_redirects=True) as resp:
            if resp.status != 200:
                raise SearchError(
                    f"Dump fetch {source_id} returned HTTP {resp.status}."
                )
            return await self._read_stream(
                resp,
                chunk_size=65_536,
                max_bytes=max_bytes,
                err_msg=f"Dump {source_id} exceeded {max_bytes} bytes.",
            )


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


def ref_unit_to_hit(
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


def fuse_hits(
    hits: list[SearchHit],
    *,
    preferred_sources: frozenset[str] = frozenset(),
) -> list[SearchHit]:
    """Rank heterogeneous hits using Match-Tier priority + calibrated source priors."""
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


SearchTask = Coroutine[object, object, list[SearchHit]]


def safe_int(val: object) -> int:
    if isinstance(val, int):
        return val
    if isinstance(val, (float, str)):
        return int(val)
    return 0


async def run_bounded_tasks(
    breakers: CircuitBreakerRegistry,
    tasks_map: dict[str, SearchTask],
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
        breakers.record_failure(sid, "timeout")
        pt.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)

    hits: list[SearchHit] = []
    failed: list[str] = []
    for dt in done:
        sid = task_objs[dt]
        if dt.cancelled():
            failed.append(sid)
            continue
        exc = dt.exception()
        if exc is not None:
            failed.append(sid)
            log.debug("Search adapter %s failed: %s", sid, exc)
            continue
        hits.extend(dt.result())
    return hits, timed_out, failed
