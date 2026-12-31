"""Free zero-key search adapters, circuit breakers, Tier A syncers, and RRF fusion."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import time
import urllib.parse
from dataclasses import dataclass, field, replace

from friendbot.search_adapters import (
    search_arxiv,
    search_dlmf,
    search_groupnames,
    search_lmfdb,
    search_loogle,
    search_oeis_live,
    search_urbandict,
    search_wikidata,
    search_wikipedia,
    search_wiktionary,
    search_zbmath,
)
from friendbot.search_cas import CasError, evaluate_cas
from friendbot.search_http import (
    ALL_SYNC_SOURCES,
    ALLOWED_SEARCH_HOSTS,
    CB_FAILURE_THRESHOLD,
    CB_OPEN_SECS,
    FEDERATED_TIMEOUT_S,
    MAX_API_RESPONSE_BYTES,
    MAX_DUMP_RESPONSE_BYTES,
    MILNE_BOOKS,
    PER_SOURCE_TIMEOUT_S,
    REF_BOOK_IDS,
    SOURCE_PRIORS,
    TIER_A_SOURCES,
    TTL_LONG_S,
    TTL_MEDIUM_S,
    TTL_SHORT_S,
    USER_AGENT,
    CircuitBreakerRegistry,
    CircuitBreakerState,
    NSFWRequiredError,
    SearchError,
    SearchHit,
    SearchHttpClient,
    SearchResponse,
    SearchTask,
    _doc_to_hit,
    fuse_hits,
    ref_unit_to_hit,
    run_bounded_tasks,
    safe_int,
)
from friendbot.search_math import extract_math_fragments
from friendbot.search_refs import (
    RefUnit,
    parse_kerodon_search_html,
    parse_kerodon_tag_html,
    parse_nlab_page_html,
    parse_nlab_search_html,
    parse_stacks_search_html,
    parse_stacks_tag_html,
)
from friendbot.search_store import SearchStore
from friendbot.search_sync import probe_nix_pdftotext
from friendbot.search_sync import sync_source as run_source_sync
from friendbot.search_text import (
    SOURCE_LABELS,
    ParsedQuery,
    classify_query,
    clean_snippet,
    strip_html,
)

__all__ = [
    "ALLOWED_SEARCH_HOSTS",
    "ALL_SYNC_SOURCES",
    "CB_FAILURE_THRESHOLD",
    "CB_OPEN_SECS",
    "FEDERATED_TIMEOUT_S",
    "MAX_API_RESPONSE_BYTES",
    "MAX_DUMP_RESPONSE_BYTES",
    "MILNE_BOOKS",
    "PER_SOURCE_TIMEOUT_S",
    "REF_BOOK_IDS",
    "SOURCE_PRIORS",
    "TIER_A_SOURCES",
    "TTL_LONG_S",
    "TTL_MEDIUM_S",
    "TTL_SHORT_S",
    "USER_AGENT",
    "CircuitBreakerRegistry",
    "CircuitBreakerState",
    "NSFWRequiredError",
    "SearchError",
    "SearchHit",
    "SearchHttpClient",
    "SearchResponse",
    "UniversalSearchEngine",
    "fuse_hits",
]

_PDFTOTEXT_CACHE: str | None = None
_PDFTOTEXT_LOCK = asyncio.Lock()


async def _resolve_pdftotext(*, force: bool = False) -> str | None:
    """Resolve `pdftotext` from PATH or Nix devShell (works under systemd)."""
    global _PDFTOTEXT_CACHE
    if (
        not force
        and _PDFTOTEXT_CACHE is not None
        and os.access(_PDFTOTEXT_CACHE, os.X_OK)
    ):
        return _PDFTOTEXT_CACHE
    async with _PDFTOTEXT_LOCK:
        if (
            not force
            and _PDFTOTEXT_CACHE is not None
            and os.access(_PDFTOTEXT_CACHE, os.X_OK)
        ):
            return _PDFTOTEXT_CACHE
        found = shutil.which("pdftotext")
        if found and os.access(found, os.X_OK):
            _PDFTOTEXT_CACHE = found
            return found
        _PDFTOTEXT_CACHE = await probe_nix_pdftotext()
        return _PDFTOTEXT_CACHE


async def _fetch_stacks_tag(
    http: SearchHttpClient,
    store: SearchStore,
    tag_code: str,
    *,
    timeout_s: float,
) -> tuple[str, str, str, str, str, bool] | None:
    try:
        t_url = http.url_for(
            "stacks", "https://stacks.math.columbia.edu", f"/tag/{tag_code}"
        )
        t_raw, t_cached = await http.fetch_text(
            "stacks", t_url, ttl_secs=TTL_LONG_S, timeout_s=timeout_s
        )
        parsed = parse_stacks_tag_html(tag_code, t_raw)
        if parsed is None:
            return None
        title, snippet, canon_url = parsed
        store.update_doc_summary("stacks", tag_code, snippet, title=title)
        raw_m = "\n".join(extract_math_fragments(t_raw, max_fragments=3))
        return tag_code, title, snippet, canon_url, raw_m, t_cached
    except SearchError:
        return None


def _build_stacks_rich_hits(
    fetched: list[tuple[str, str, str, str, str, bool] | None],
    pairs: list[tuple[str, str]],
    *,
    ms: int,
    cached: bool,
) -> list[SearchHit]:
    rich_hits: list[SearchHit] = []
    for idx, item in enumerate(fetched):
        if item is None:
            continue
        _, t_title, t_snip, t_url, _, tag_cached = item
        if idx == 0 and len(pairs) > 2:
            also = [
                f"[Tag {t}](https://stacks.math.columbia.edu/tag/{t})"
                for t, _ in pairs[2:5]
            ]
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
    return rich_hits


async def _search_stacks_live(
    http: SearchHttpClient, store: SearchStore, query: str
) -> list[SearchHit]:
    t0 = time.monotonic()
    cleaned = query.strip()
    if re.fullmatch(r"[0-9A-Za-z]{4}", cleaned):
        res = await _fetch_stacks_tag(http, store, cleaned.upper(), timeout_s=4.0)
        if res is None:
            return []
        _, title, snippet, canon_url, raw_m, cached = res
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
                latency_ms=int((time.monotonic() - t0) * 1000),
                cached=cached,
                raw_math=raw_m,
            )
        ]

    q = urllib.parse.quote_plus(cleaned)
    url = http.url_for(
        "stacks", "https://stacks.math.columbia.edu", f"/search?query={q}"
    )
    raw, cached = await http.fetch_text(
        "stacks", url, ttl_secs=TTL_SHORT_S, timeout_s=4.5
    )
    pairs = parse_stacks_search_html(raw, limit=6)
    if not pairs:
        return []
    fetched = await asyncio.gather(
        *[_fetch_stacks_tag(http, store, t, timeout_s=3.0) for t, _ in pairs[:2]]
    )
    ms = int((time.monotonic() - t0) * 1000)
    rich_hits = _build_stacks_rich_hits(fetched, pairs, ms=ms, cached=cached)
    if rich_hits:
        return rich_hits
    top_tag, top_lbl = pairs[0]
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


async def _fetch_nlab_slug(
    http: SearchHttpClient,
    store: SearchStore,
    slug: str,
    *,
    timeout_s: float,
) -> tuple[str, str, str, str, bool] | None:
    try:
        url = http.url_for("nlab", "https://ncatlab.org", f"/nlab/show/{slug}")
        raw, cached = await http.fetch_text(
            "nlab", url, ttl_secs=TTL_LONG_S, timeout_s=timeout_s
        )
        parsed = parse_nlab_page_html(slug, raw)
        if parsed is None:
            return None
        title, snippet, canon_url = parsed
        store.update_doc_summary("nlab", slug, snippet, title=f"{title} (nLab)")
        raw_m = "\n".join(extract_math_fragments(raw, max_fragments=3))
        return title, snippet, canon_url, raw_m, cached
    except SearchError:
        return None


async def _search_nlab_site(
    http: SearchHttpClient, store: SearchStore, cleaned: str, t0: float
) -> list[SearchHit]:
    q = urllib.parse.quote_plus(cleaned)
    search_url = http.url_for("nlab", "https://ncatlab.org", f"/nlab/search?query={q}")
    raw_sr, cached_sr = await http.fetch_text(
        "nlab", search_url, ttl_secs=TTL_SHORT_S, timeout_s=6.5
    )
    matches = parse_nlab_search_html(raw_sr, limit=6)
    if not matches:
        return []
    top_slug, top_title = matches[0]
    top_res = await _fetch_nlab_slug(http, store, top_slug, timeout_s=3.0)
    ms = int((time.monotonic() - t0) * 1000)
    if top_res is not None:
        t_title, t_snip, t_url, _, top_cached = top_res
        also = [
            f"[{lbl}](https://ncatlab.org/nlab/show/{sl})" for sl, lbl in matches[1:4]
        ]
        if also:
            t_snip = f"{t_snip}\n\n**Related nLab pages:** " + " · ".join(also)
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


async def _search_nlab_live(
    http: SearchHttpClient,
    store: SearchStore,
    query: str,
    *,
    candidate_slug: str | None = None,
    allow_site_search: bool = True,
) -> list[SearchHit]:
    t0 = time.monotonic()
    cleaned = query.strip()
    slug = candidate_slug or urllib.parse.quote_plus(cleaned)
    direct = await _fetch_nlab_slug(
        http, store, slug, timeout_s=4.5 if allow_site_search else 1.7
    )
    if direct is not None:
        title, snippet, canon_url, raw_m, cached = direct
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
                latency_ms=int((time.monotonic() - t0) * 1000),
                cached=cached,
                raw_math=raw_m,
            )
        ]
    if not allow_site_search:
        return []
    return await _search_nlab_site(http, store, cleaned, t0)


async def _fetch_kerodon_tag(
    http: SearchHttpClient, tag_code: str, *, timeout_s: float
) -> tuple[RefUnit, bool] | None:
    try:
        t_url = http.url_for("kerodon", "https://kerodon.net", f"/tag/{tag_code}")
        t_raw, t_cached = await http.fetch_text(
            "kerodon", t_url, ttl_secs=TTL_LONG_S, timeout_s=timeout_s
        )
        unit = parse_kerodon_tag_html(tag_code, t_raw)
        return (unit, t_cached) if unit is not None else None
    except SearchError:
        return None


async def _search_kerodon_live(http: SearchHttpClient, query: str) -> list[SearchHit]:
    t0 = time.monotonic()
    cleaned = query.strip()
    if re.fullmatch(r"[0-9A-Za-z]{4}", cleaned):
        res = await _fetch_kerodon_tag(http, cleaned.upper(), timeout_s=3.5)
        if res is None:
            return []
        unit, cached = res
        return [
            ref_unit_to_hit(
                unit,
                match_tier=0,
                score=1.0,
                latency_ms=int((time.monotonic() - t0) * 1000),
                cached=cached,
            )
        ]
    q = urllib.parse.quote(cleaned)
    url = http.url_for("kerodon", "https://kerodon.net", f"/search?query={q}")
    raw, cached = await http.fetch_text(
        "kerodon", url, ttl_secs=TTL_LONG_S, timeout_s=4.5
    )
    pairs = parse_kerodon_search_html(raw, limit=5)
    if not pairs:
        return []
    fetched_k = await asyncio.gather(
        *[_fetch_kerodon_tag(http, t, timeout_s=3.0) for t, _ in pairs[:2]]
    )
    ms = int((time.monotonic() - t0) * 1000)
    rich_k = [
        ref_unit_to_hit(
            item[0],
            match_tier=1 if idx == 0 else 2,
            score=max(0.80, 0.94 - idx * 0.06),
            latency_ms=ms,
            cached=cached and item[1],
        )
        for idx, item in enumerate(fetched_k)
        if item is not None
    ]
    if rich_k:
        return rich_k
    first_tag, first_lbl = pairs[0]
    lines = [
        f"• **[Tag {tag}](https://kerodon.net/tag/{tag})** — {lbl}"
        for tag, lbl in pairs
    ]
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


async def _fetch_se_accepted_answers(
    http: SearchHttpClient,
    *,
    source_id: str,
    site: str,
    items: list[dict[str, object]],
) -> dict[int, tuple[str, int, bool]]:
    ans_by_qid: dict[int, tuple[str, int, bool]] = {}
    accepted_ids = [
        safe_int(it["accepted_answer_id"])
        for it in items[:3]
        if it.get("accepted_answer_id")
    ]
    if not accepted_ids:
        return ans_by_qid
    try:
        ids_str = ";".join(str(aid) for aid in accepted_ids)
        a_url = http.url_for(
            source_id,
            "https://api.stackexchange.com",
            f"/2.3/answers/{ids_str}?site={site}&filter=withbody",
        )
        a_raw, _ = await http.fetch_text(
            source_id, a_url, ttl_secs=TTL_SHORT_S, timeout_s=2.5
        )
        a_data = json.loads(a_raw)
        for a_it in a_data.get("items", []) if isinstance(a_data, dict) else []:
            qid = safe_int(a_it.get("question_id", 0))
            ab = clean_snippet(strip_html(str(a_it.get("body", ""))), max_len=520)
            if qid and ab:
                ans_by_qid[qid] = (ab, safe_int(a_it.get("score", 0)), True)
    except (SearchError, ValueError, KeyError):
        pass
    return ans_by_qid


async def _fetch_se_top_answer(
    http: SearchHttpClient,
    *,
    source_id: str,
    site: str,
    top_item: dict[str, object],
) -> tuple[int, tuple[str, int, bool]] | None:
    top_qid = safe_int(top_item.get("question_id", 0))
    if not top_qid or not safe_int(top_item.get("answer_count", 0)):
        return None
    try:
        qa_url = http.url_for(
            source_id,
            "https://api.stackexchange.com",
            f"/2.3/questions/{top_qid}/answers?order=desc&sort=votes"
            f"&pagesize=1&site={site}&filter=withbody",
        )
        qa_raw, _ = await http.fetch_text(
            source_id, qa_url, ttl_secs=TTL_SHORT_S, timeout_s=2.0
        )
        qa_data = json.loads(qa_raw)
        qa_items = qa_data.get("items", []) if isinstance(qa_data, dict) else []
        if qa_items:
            ab = clean_snippet(
                strip_html(str(qa_items[0].get("body", ""))), max_len=520
            )
            if ab:
                return top_qid, (ab, safe_int(qa_items[0].get("score", 0)), False)
    except (SearchError, ValueError, KeyError):
        pass
    return None


def _format_se_hit(
    item: dict[str, object],
    *,
    idx: int,
    source_id: str,
    ans_by_qid: dict[int, tuple[str, int, bool]],
    ms: int,
    cached: bool,
) -> SearchHit:
    title = clean_snippet(str(item.get("title", "")), max_len=160)
    link = str(item.get("link", ""))
    score = safe_int(item.get("score", 0))
    ans = safe_int(item.get("answer_count", 0))
    qid = safe_int(item.get("question_id", 0))
    raw_tags = item.get("tags")
    tags = ", ".join(
        f"`{t}`" for t in (raw_tags if isinstance(raw_tags, list) else [])[:4]
    )
    meta = f"**Score:** {score} · **Answers:** {ans}" + (f" · {tags}" if tags else "")
    parts_se = [meta]
    body_html = str(item.get("body", ""))
    q_excerpt = clean_snippet(strip_html(body_html), max_len=240)
    if qid in ans_by_qid:
        ans_text, ans_score, is_acc = ans_by_qid[qid]
        label = "Accepted Answer" if is_acc else "Top Answer"
        if q_excerpt:
            parts_se.append(f"**Question:** {q_excerpt}")
        parts_se.append(f"**{label}** (score {ans_score}): {ans_text}")
    elif q_excerpt:
        parts_se.append(q_excerpt)
    raw_m = "\n".join(extract_math_fragments(body_html, max_fragments=3))
    return SearchHit(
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


async def _search_stackexchange(
    http: SearchHttpClient, query: str, *, site: str, source_id: str
) -> list[SearchHit]:
    t0 = time.monotonic()
    q = urllib.parse.quote(query)
    url = http.url_for(
        source_id,
        "https://api.stackexchange.com",
        f"/2.3/search/advanced?order=desc&sort=votes&q={q}"
        f"&pagesize=3&site={site}&filter=withbody",
    )
    raw, cached = await http.fetch_text(source_id, url, ttl_secs=TTL_SHORT_S)
    data = json.loads(raw)
    raw_items = data.get("items", []) if isinstance(data, dict) else []
    items = [it for it in raw_items if isinstance(it, dict)]
    ans_by_qid = await _fetch_se_accepted_answers(
        http, source_id=source_id, site=site, items=items
    )
    if items and safe_int(items[0].get("question_id", 0)) not in ans_by_qid:
        top_ans = await _fetch_se_top_answer(
            http, source_id=source_id, site=site, top_item=items[0]
        )
        if top_ans is not None:
            ans_by_qid[top_ans[0]] = top_ans[1]
    ms = int((time.monotonic() - t0) * 1000)
    return [
        _format_se_hit(
            item,
            idx=idx,
            source_id=source_id,
            ans_by_qid=ans_by_qid,
            ms=ms,
            cached=cached,
        )
        for idx, item in enumerate(items[:3])
    ]


def _is_stub_hit(hit: SearchHit) -> bool:
    return (
        hit.source_id == "nlab"
        and hit.snippet.startswith("nLab page:")
        and "/nlab/show/" in hit.url
    ) or (
        hit.source_id == "stacks"
        and hit.snippet.startswith("Stacks Project Tag ")
        and "/tag/" in hit.url
    )


async def _hydrate_stub_hit(
    http: SearchHttpClient, store: SearchStore, idx: int, hit: SearchHit
) -> tuple[int, SearchHit] | None:
    t0 = time.monotonic()
    if hit.source_id == "nlab":
        slug = hit.url.rsplit("/nlab/show/", 1)[-1]
        res = await _fetch_nlab_slug(http, store, slug, timeout_s=2.2)
        if res is None:
            return None
        p_title, p_snip, p_url, _, cached = res
        return idx, replace(
            hit,
            title=f"{p_title} (nLab)",
            url=p_url,
            snippet=p_snip,
            latency_ms=int((time.monotonic() - t0) * 1000),
            cached=cached,
        )
    if hit.source_id == "stacks":
        tag = hit.url.rsplit("/tag/", 1)[-1].upper()
        res_s = await _fetch_stacks_tag(http, store, tag, timeout_s=2.2)
        if res_s is None:
            return None
        _, p_title, p_snip, p_url, _, cached = res_s
        return idx, replace(
            hit,
            title=p_title,
            url=p_url,
            snippet=p_snip,
            latency_ms=int((time.monotonic() - t0) * 1000),
            cached=cached,
        )
    return None


@dataclass(slots=True)
class UniversalSearchEngine:
    """Federated free universal search engine (Tier A local FTS5 + Tier B APIs)."""

    store: SearchStore
    http: SearchHttpClient
    federated_timeout_s: float = FEDERATED_TIMEOUT_S
    _sync_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def close(self) -> None:
        await self.http.close()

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
            ref_unit_to_hit(u, match_tier=tier, score=score, latency_ms=ms)
            for u, tier, score in rows
        ]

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

    async def sync_source(self, source_id: str) -> tuple[int, str]:
        """Download and atomically index a free Tier A bulk dump into search.db."""
        async with self._sync_lock:
            return await run_source_sync(
                self.http,
                self.store,
                source_id,
                resolve_pdftotext=_resolve_pdftotext,
            )

    def _route_stacks(
        self, parsed: ParsedQuery
    ) -> tuple[list[SearchHit], dict[str, SearchTask], set[str]]:
        local_s: list[SearchHit] = []
        has_rich = False
        for hit in self._search_tier_a_local(parsed.query, source_id="stacks", limit=4):
            if hit.snippet.startswith("Stacks Project Tag "):
                local_s.append(replace(hit, match_tier=3, raw_score=0.25))
            else:
                has_rich = True
                local_s.append(hit)
        live_s: dict[str, SearchTask] = {}
        if not has_rich or parsed.explicit_source == "stacks":
            live_s["stacks"] = _search_stacks_live(self.http, self.store, parsed.query)
        return local_s, live_s, {"stacks"}

    def _route_local_and_hybrid(
        self, parsed: ParsedQuery
    ) -> tuple[list[SearchHit], dict[str, SearchTask], set[str]] | None:
        mod, q = parsed.modality, parsed.query
        if mod == "oeis":
            local = self._search_tier_a_local(q, source_id="oeis", limit=4)
            live: dict[str, SearchTask] = {}
            if not local or parsed.explicit_source == "oeis":
                live["oeis"] = search_oeis_live(self.http, q)
            return local, live, {"oeis"}
        if mod == "stacks":
            return self._route_stacks(parsed)
        if mod == "kerodon":
            local_k = self._search_ref_local(q, book_id="kerodon", limit=5)
            live_k: dict[str, SearchTask] = {}
            if not local_k or parsed.explicit_source == "kerodon":
                live_k["kerodon"] = _search_kerodon_live(self.http, q)
            return local_k, live_k, {"kerodon"}
        if mod == "refs":
            return self._search_ref_local(q, limit=8), {}, set()
        if mod in REF_BOOK_IDS:
            return self._search_ref_local(q, book_id=mod, limit=6), {}, {mod}
        return None

    def _route_nlab_or_zoo(
        self, parsed: ParsedQuery
    ) -> tuple[list[SearchHit], dict[str, SearchTask], set[str]] | None:
        mod, q = parsed.modality, parsed.query
        if mod == "nlab":
            local_nlab = self._search_tier_a_local(q, source_id="nlab", limit=6)
            best_slug: str | None = None
            has_rich = False
            if local_nlab:
                top_local = local_nlab[0]
                if top_local.snippet.startswith("nLab page:"):
                    best_slug = top_local.url.rsplit("/nlab/show/", 1)[-1]
                elif top_local.match_tier == 0 or top_local.title.casefold().startswith(
                    f"{q.casefold()} ("
                ):
                    has_rich = True
            local_hits = [
                replace(hit, match_tier=3, raw_score=0.2)
                if hit.snippet.startswith("nLab page:")
                else hit
                for hit in local_nlab
            ]
            live_n: dict[str, SearchTask] = {}
            if not has_rich:
                live_n["nlab"] = _search_nlab_live(
                    self.http,
                    self.store,
                    q,
                    candidate_slug=best_slug,
                    allow_site_search=True,
                )
            return local_hits, live_n, {"nlab"}
        if mod in ("pibase", "adjectives", "rmzoo", "czoo", "isgci"):
            local_z = self._search_tier_a_local(q, source_id=mod, limit=6)
            live_z: dict[str, SearchTask] = {}
            if not local_z and parsed.explicit_source is None:
                live_z["wikipedia"] = search_wikipedia(self.http, q)
            return local_z, live_z, {mod}
        return None

    def _route_direct_api(
        self, parsed: ParsedQuery
    ) -> tuple[list[SearchHit], dict[str, SearchTask], set[str]] | None:
        mod, q = parsed.modality, parsed.query
        direct_route = {
            "lmfdb": (lambda: search_lmfdb(self.http, q), False),
            "mathoverflow": (
                lambda: _search_stackexchange(
                    self.http, q, site="mathoverflow", source_id="mathoverflow"
                ),
                False,
            ),
            "mathse": (
                lambda: _search_stackexchange(
                    self.http, q, site="math", source_id="mathse"
                ),
                False,
            ),
            "loogle": (lambda: search_loogle(self.http, q), False),
            "arxiv": (
                lambda: search_arxiv(self.http, q, exact_id=parsed.normalized_id),
                False,
            ),
            "zbmath": (lambda: search_zbmath(self.http, q), False),
            "dlmf": (lambda: search_dlmf(self.http, q), False),
            "groupnames": (lambda: search_groupnames(self.http, q), True),
            "wikipedia": (lambda: search_wikipedia(self.http, q), False),
            "wiktionary": (lambda: search_wiktionary(self.http, q), True),
            "wikidata": (lambda: search_wikidata(self.http, q), False),
        }.get(mod)
        if direct_route is None:
            return None
        live: dict[str, SearchTask] = {mod: direct_route[0]()}
        if direct_route[1] and parsed.explicit_source is None:
            live["wikipedia"] = search_wikipedia(self.http, q)
        return [], live, {mod}

    def _route_federated(
        self, q: str
    ) -> tuple[list[SearchHit], dict[str, SearchTask], set[str]]:
        local_hits = self._search_tier_a_local(q, limit=6)
        local_hits.extend(self._search_ref_local(q, strict_federated=True, limit=4))
        live_tasks: dict[str, SearchTask] = {
            "wikipedia": search_wikipedia(self.http, q),
            "wikidata": search_wikidata(self.http, q),
        }
        if " " not in q and len(q) <= 32:
            live_tasks["wiktionary"] = search_wiktionary(self.http, q)
        if not any(
            h.source_id == "nlab" and not h.snippet.startswith("nLab page:")
            for h in local_hits
        ):
            stub_slug = next(
                (
                    h.url.rsplit("/nlab/show/", 1)[-1]
                    for h in local_hits
                    if h.source_id == "nlab" and "/nlab/show/" in h.url
                ),
                None,
            )
            live_tasks["nlab"] = _search_nlab_live(
                self.http,
                self.store,
                q,
                candidate_slug=stub_slug,
                allow_site_search=False,
            )
        return local_hits, live_tasks, set()

    async def _enrich_stub_hits(self, hits: list[SearchHit]) -> list[SearchHit]:
        """Lazily hydrate top nLab/Stacks stub hits and write-through cache them."""
        targets = [(i, h) for i, h in enumerate(hits[:4]) if _is_stub_hit(h)][:3]
        if not targets:
            return hits
        try:
            results = await asyncio.wait_for(
                asyncio.gather(
                    *[
                        _hydrate_stub_hit(self.http, self.store, i, h)
                        for i, h in targets
                    ]
                ),
                timeout=2.8,
            )
        except TimeoutError:
            return hits
        updated = list(hits)
        for item in results:
            if item is not None:
                updated[item[0]] = item[1]
        return updated

    async def _handle_special_modality(
        self, parsed: ParsedQuery, *, is_nsfw_channel: bool, t0: float
    ) -> SearchResponse | None:
        if parsed.modality == "urbandict":
            if not is_nsfw_channel:
                raise NSFWRequiredError(
                    "`!ud` (Urban Dictionary) is restricted to "
                    "age-restricted (NSFW) channels."
                )
            hits, timed_out, failed = await run_bounded_tasks(
                self.http.breakers,
                {"urbandict": search_urbandict(self.http, parsed.query)},
                timeout_s=PER_SOURCE_TIMEOUT_S,
            )
            return SearchResponse(
                parsed=parsed,
                hits=tuple(hits),
                timed_out_sources=tuple(timed_out),
                failed_sources=tuple(failed),
                total_ms=int((time.monotonic() - t0) * 1000),
            )
        if parsed.modality == "cas":
            try:
                return SearchResponse(
                    parsed=parsed,
                    hits=tuple(await self._search_cas(parsed.query)),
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
        return None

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
        special = await self._handle_special_modality(
            parsed, is_nsfw_channel=is_nsfw_channel, t0=t0
        )
        if special is not None:
            return special
        plan = (
            self._route_local_and_hybrid(parsed)
            or self._route_nlab_or_zoo(parsed)
            or self._route_direct_api(parsed)
            or self._route_federated(parsed.query)
        )
        local_hits, live_tasks, preferred = plan
        run_timeout = (
            6.5
            if parsed.explicit_source
            in {"nlab", "kerodon", "stacks", "mathoverflow", "mathse"}
            else self.federated_timeout_s
        )
        live_hits, timed_out, failed = await run_bounded_tasks(
            self.http.breakers, live_tasks, timeout_s=run_timeout
        )
        fused = await self._enrich_stub_hits(
            fuse_hits([*local_hits, *live_hits], preferred_sources=frozenset(preferred))
        )
        if not is_nsfw_channel:
            fused = [h for h in fused if not h.is_nsfw]
        return SearchResponse(
            parsed=parsed,
            hits=tuple(fused),
            timed_out_sources=tuple(timed_out),
            failed_sources=tuple(failed),
            total_ms=int((time.monotonic() - t0) * 1000),
        )
