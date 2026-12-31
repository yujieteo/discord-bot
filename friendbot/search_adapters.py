"""Tier B live zero-key HTTP search adapters."""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET

from friendbot.search_http import (
    TTL_LONG_S,
    TTL_MEDIUM_S,
    TTL_SHORT_S,
    SearchError,
    SearchHit,
    SearchHttpClient,
    safe_int,
)
from friendbot.search_text import SOURCE_LABELS, clean_snippet, strip_html

_LMFDB_FIELD_SPECS: dict[str, tuple[tuple[str, str], ...]] = {
    "ec_curvedata": (
        ("ainvs", "Weierstrass a-invariants"),
        ("conductor", "Conductor"),
        ("rank", "Rank"),
        ("torsion", "Torsion order"),
        ("jinv", "j-invariant"),
        ("cm", "CM discriminant"),
    ),
    "nf_fields": (
        ("coeffs", "Defining polynomial coeffs"),
        ("degree", "Degree"),
        ("r2", "Complex places r₂"),
        ("disc_abs", "|Discriminant|"),
        ("class_number", "Class number"),
        ("galois_label", "Galois group"),
    ),
    "mf_newforms": (
        ("level", "level"),
        ("weight", "weight"),
        ("dim", "dim"),
        ("analytic_rank", "analytic_rank"),
        ("qexp_display", "qexp_display"),
    ),
}

_GROUPNAMES_NOISE: frozenset[str] = frozenset(
    {
        "Copied to",
        "clipboard",
        "Copied to clipboard",
        "Go",
        "Label",
        "← prev ←",
        "→ next →",
    }
)

_GROUPNAMES_SERIES_PREFIXES: tuple[str, ...] = (
    "Derived series",
    "Chief series",
    "Lower central",
    "Upper central",
)


async def search_wikipedia(http: SearchHttpClient, query: str) -> list[SearchHit]:
    t0 = time.monotonic()
    q = urllib.parse.quote(query)
    open_url = http.url_for(
        "wikipedia",
        "https://en.wikipedia.org",
        f"/w/api.php?action=opensearch&search={q}&limit=3&format=json",
    )
    raw, cached = await http.fetch_text("wikipedia", open_url, ttl_secs=TTL_SHORT_S)
    data = json.loads(raw)
    titles: list[str] = (
        list(data[1]) if isinstance(data, list) and len(data) > 1 else []
    )
    if not titles:
        return []
    top_title = titles[0]
    slug = urllib.parse.quote(top_title.replace(" ", "_"))
    sum_url = http.url_for(
        "wikipedia",
        "https://en.wikipedia.org",
        f"/api/rest_v1/page/summary/{slug}",
    )
    sum_raw, sum_cached = await http.fetch_text(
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


async def _fetch_wiktionary_lines(
    http: SearchHttpClient, slug: str
) -> tuple[list[str], bool]:
    url = http.url_for(
        "wiktionary",
        "https://en.wiktionary.org",
        f"/api/rest_v1/page/definition/{slug}",
    )
    lines: list[str] = []
    cached = False
    try:
        raw, cached = await http.fetch_text("wiktionary", url, ttl_secs=TTL_SHORT_S)
        data = json.loads(raw)
        entries = data.get("en", []) if isinstance(data, dict) else []
        for entry in entries[:3]:
            pos = str(entry.get("partOfSpeech", ""))
            for d in entry.get("definitions", [])[:2]:
                defn = clean_snippet(str(d.get("definition", "")), max_len=240)
                if defn:
                    prefix = f"**({pos})** " if pos else ""
                    lines.append(f"• {prefix}{defn}")
    except SearchError:
        pass
    return lines, cached


async def _fetch_freedict_lines(
    http: SearchHttpClient, slug: str
) -> tuple[list[str], bool]:
    fd_url = http.url_for(
        "freedict",
        "https://api.dictionaryapi.dev",
        f"/api/v2/entries/en/{slug}",
    )
    raw, cached = await http.fetch_text("freedict", fd_url, ttl_secs=TTL_SHORT_S)
    arr = json.loads(raw)
    lines: list[str] = []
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
    return lines, cached


async def search_wiktionary(http: SearchHttpClient, query: str) -> list[SearchHit]:
    t0 = time.monotonic()
    word = query.strip().split()[0] if query.strip() else ""
    if not word:
        return []
    slug = urllib.parse.quote(word.lower())
    lines, cached = await _fetch_wiktionary_lines(http, slug)
    if not lines:
        lines, cached = await _fetch_freedict_lines(http, slug)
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


async def search_oeis_live(http: SearchHttpClient, query: str) -> list[SearchHit]:
    t0 = time.monotonic()
    q = urllib.parse.quote(query)
    url = http.url_for("oeis", "https://oeis.org", f"/search?q={q}&fmt=json")
    raw, cached = await http.fetch_text("oeis", url, ttl_secs=TTL_MEDIUM_S)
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
            parts.append(f"**Formula:** {clean_snippet(str(formulas[0]), max_len=200)}")
        exact = query.strip().upper() == aid or idx == 0
        hits.append(
            SearchHit(
                source_id="oeis",
                source_label=SOURCE_LABELS["oeis"],
                title=f"{aid} — {name[:72]}",
                url=f"https://oeis.org/{aid}",
                snippet="\n".join(parts),
                match_tier=0 if query.strip().upper() == aid else (1 if exact else 3),
                raw_score=1.0 - idx * 0.12,
                attribution="OEIS End-User License",
                latency_ms=ms,
                cached=cached,
            )
        )
    return hits


def _resolve_lmfdb_route(label: str) -> tuple[str, str, str, str] | None:
    if re.fullmatch(r"\d+\.[a-z]+\d+", label):
        return (
            "ec_curvedata",
            "lmfdb_label",
            f"https://www.lmfdb.org/EllipticCurve/Q/{label}",
            "Elliptic Curve over \u211a",
        )
    if re.fullmatch(r"\d+\.\d+\.\d+\.\d+", label):
        return (
            "nf_fields",
            "label",
            f"https://www.lmfdb.org/NumberField/{label}",
            "Number Field",
        )
    if re.fullmatch(r"\d+\.\d+\.[a-z]+\.[a-z]+", label):
        return (
            "mf_newforms",
            "label",
            f"https://www.lmfdb.org/ModularForm/GL2/Q/holomorphic/{label}",
            "Classical Modular Form",
        )
    return None


async def search_lmfdb(http: SearchHttpClient, query: str) -> list[SearchHit]:
    t0 = time.monotonic()
    label = query.strip()
    route = _resolve_lmfdb_route(label)
    if route is None:
        return []
    table, param, web_path, kind = route
    q = urllib.parse.quote(label)
    url = http.url_for(
        "lmfdb",
        "https://www.lmfdb.org",
        f"/api/{table}/?{param}={q}&_format=json",
    )
    raw, cached = await http.fetch_text("lmfdb", url, ttl_secs=TTL_MEDIUM_S)
    payload = json.loads(raw)
    rows = payload.get("data", []) if isinstance(payload, dict) else []
    if not rows:
        return []
    rec = rows[0]
    truncate = table == "mf_newforms"
    fields = [
        f"• **{lbl}:** `{str(rec[k])[:120] if truncate else rec[k]}`"
        for k, lbl in _LMFDB_FIELD_SPECS[table]
        if k in rec and rec[k] is not None
    ]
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


async def search_loogle(http: SearchHttpClient, query: str) -> list[SearchHit]:
    t0 = time.monotonic()
    q = urllib.parse.quote(query)
    url = http.url_for("loogle", "https://loogle.lean-lang.org", f"/json?q={q}")
    raw, cached = await http.fetch_text("loogle", url, ttl_secs=TTL_SHORT_S)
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


async def search_arxiv(
    http: SearchHttpClient, query: str, *, exact_id: str | None = None
) -> list[SearchHit]:
    t0 = time.monotonic()
    if exact_id:
        path = f"/api/query?id_list={urllib.parse.quote(exact_id)}&max_results=1"
    else:
        q = urllib.parse.quote(f"all:{query}")
        path = f"/api/query?search_query={q}&max_results=3"
    url = http.url_for("arxiv", "https://export.arxiv.org", path)
    raw, cached = await http.fetch_text("arxiv", url, ttl_secs=TTL_MEDIUM_S)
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


def _format_zbmath_hit(
    item: dict[str, object], *, idx: int, ms: int, cached: bool
) -> SearchHit:
    title_obj = item.get("title")
    raw_title = title_obj.get("title", "") if isinstance(title_obj, dict) else ""
    title = clean_snippet(str(raw_title), max_len=160)
    year = item.get("year", "")
    zbl_id = item.get("identifier", "")
    link = str(item.get("zbmath_url", f"https://zbmath.org/{zbl_id}"))
    contrib = item.get("contributors")
    author_list = contrib.get("authors") if isinstance(contrib, dict) else []
    authors = [
        str(a.get("name", ""))
        for a in (author_list if isinstance(author_list, list) else [])[:4]
        if isinstance(a, dict)
    ]
    ed_list = item.get("editorial_contributions")
    editorial = (
        clean_snippet(str(ed_list[0].get("text", "")), max_len=450)
        if isinstance(ed_list, list) and ed_list and isinstance(ed_list[0], dict)
        else ""
    )
    src_obj = item.get("source")
    src_name = clean_snippet(
        str(src_obj.get("source", "") if isinstance(src_obj, dict) else ""),
        max_len=140,
    )
    msc_raw = item.get("msc")
    msc_items = [
        f"`{m.get('code', '')}` {m.get('text', '')}".strip()
        for m in (msc_raw if isinstance(msc_raw, list) else [])[:3]
        if isinstance(m, dict) and (m.get("code") or m.get("text"))
    ]
    kw_raw = item.get("keywords")
    kw_items = [
        str(k)
        for k in (kw_raw if isinstance(kw_raw, list) else [])[:5]
        if isinstance(k, str)
    ]
    parts: list[str] = []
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
    return SearchHit(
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


async def search_zbmath(http: SearchHttpClient, query: str) -> list[SearchHit]:
    t0 = time.monotonic()
    q = urllib.parse.quote(query)
    url = http.url_for(
        "zbmath",
        "https://api.zbmath.org",
        f"/v1/document/_search?search_string={q}&results_per_page=3",
    )
    raw, cached = await http.fetch_text("zbmath", url, ttl_secs=TTL_MEDIUM_S)
    data = json.loads(raw)
    items = data.get("result", []) if isinstance(data, dict) else []
    ms = int((time.monotonic() - t0) * 1000)
    return [
        _format_zbmath_hit(item, idx=idx, ms=ms, cached=cached)
        for idx, item in enumerate(items[:3])
        if isinstance(item, dict)
    ]


async def search_wikidata(http: SearchHttpClient, query: str) -> list[SearchHit]:
    t0 = time.monotonic()
    q = urllib.parse.quote(query)
    url = http.url_for(
        "wikidata",
        "https://www.wikidata.org",
        "/w/api.php?action=wbsearchentities"
        f"&search={q}&language=en&limit=3&format=json",
    )
    raw, cached = await http.fetch_text("wikidata", url, ttl_secs=TTL_MEDIUM_S)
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


async def search_dlmf(http: SearchHttpClient, query: str) -> list[SearchHit]:
    t0 = time.monotonic()
    cleaned = query.strip()
    if re.fullmatch(r"\d{1,2}\.\d{1,2}(?:\.\d{1,2})?", cleaned):
        url = http.url_for("dlmf", "https://dlmf.nist.gov", f"/{cleaned}")
        raw, cached = await http.fetch_text("dlmf", url, ttl_secs=TTL_LONG_S)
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
    url = http.url_for("dlmf", "https://dlmf.nist.gov", f"/search/search?q={q}")
    raw, cached = await http.fetch_text("dlmf", url, ttl_secs=TTL_LONG_S)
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


async def search_groupnames(http: SearchHttpClient, query: str) -> list[SearchHit]:
    t0 = time.monotonic()
    gname = query.strip()
    slug = urllib.parse.quote(gname)
    url = http.url_for(
        "groupnames",
        "https://people.maths.bris.ac.uk",
        f"/~matyd/GroupNames/1/{slug}.html",
    )
    raw, cached = await http.fetch_text("groupnames", url, ttl_secs=TTL_LONG_S)
    m_title = re.search(r"<title>(.*?)</title>", raw, re.I | re.S)
    title = (
        clean_snippet(m_title.group(1), max_len=120)
        if m_title
        else f"{gname} — GroupNames"
    )
    raw_lines = [
        ln.strip()
        for ln in strip_html(raw).splitlines()
        if ln.strip() and ln.strip() not in _GROUPNAMES_NOISE and ln.strip() != title
    ]
    series_rows = [
        f"• {row_txt}"
        for tr_m in re.finditer(r"<tr[^>]*>(.*?)</tr>", raw, re.I | re.S)
        if (
            row_txt := clean_snippet(strip_html(tr_m.group(1)), max_len=160)
        ).startswith(_GROUPNAMES_SERIES_PREFIXES)
    ]
    head_lines = [
        ln for ln in raw_lines[:10] if not ln.startswith(("←", "→")) and len(ln) >= 2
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


def _ud_quality(entry: dict[str, object]) -> float:
    up = max(0, safe_int(entry.get("thumbs_up", 0)))
    down = max(0, safe_int(entry.get("thumbs_down", 0)))
    return ((up + 1) / (up + down + 2)) * (up**0.35)


async def search_urbandict(http: SearchHttpClient, query: str) -> list[SearchHit]:
    t0 = time.monotonic()
    q = urllib.parse.quote(query)
    url = http.url_for(
        "urbandict",
        "https://api.urbandictionary.com",
        f"/v0/define?term={q}",
    )
    raw, cached = await http.fetch_text("urbandict", url, ttl_secs=TTL_SHORT_S)
    data = json.loads(raw)
    entries = data.get("list", []) if isinstance(data, dict) else []
    dict_entries = [e for e in entries if isinstance(e, dict)]
    if not dict_entries:
        return []
    top = max(dict_entries, key=_ud_quality)
    word = str(top.get("word", query))
    defn = clean_snippet(
        str(top.get("definition", "")).replace("[", "").replace("]", ""),
        max_len=500,
    )
    example = clean_snippet(
        str(top.get("example", "")).replace("[", "").replace("]", ""),
        max_len=240,
    )
    up = safe_int(top.get("thumbs_up", 0))
    down = safe_int(top.get("thumbs_down", 0))
    body = f"{defn}\n> *{example}*" if example else defn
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
