"""Tier A bulk dump syncers for local SQLite FTS5 indexing."""

from __future__ import annotations

import asyncio
import gzip
import io
import os
import shutil
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Awaitable, Callable
from pathlib import Path

from friendbot.search_http import (
    ALL_SYNC_SOURCES,
    MAX_DUMP_RESPONSE_BYTES,
    MILNE_BOOKS,
    SearchError,
    SearchHttpClient,
)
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
    parse_knotinfo_csv,
    parse_nlab_all_pages_html,
    parse_pdf_pages,
    parse_pibase_tarball,
    parse_tex_tarball,
)
from friendbot.search_store import IndexedDoc, SearchStore
from friendbot.search_text import clean_latex
from friendbot.speculate import communicate_cancel_safe

PdftotextResolver = Callable[[], Awaitable[str | None]]

_ISGCI_KEY_PROBS: tuple[str, ...] = (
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

_RMZOO_OPS: frozenset[str] = frozenset({"->", "-/>", "=>", "=/=>", "=>*", "<-"})

_TEX_BOOK_CATALOG: dict[str, tuple[str, str, str, str, str, str, str, float, int]] = {
    "gabber_ramero": (
        "https://arxiv.org",
        "/e-print/math/0409584",
        "Gabber-Ramero (Almost Ring Theory)",
        GR_ARXIV,
        "arXiv:math/0409584 · Gabber-Ramero",
        "arXiv math/0409584 .tex",
        "arXiv math/0409584 (.tex)",
        30.0,
        MAX_DUMP_RESPONSE_BYTES,
    ),
    "leinster": (
        "https://arxiv.org",
        "/e-print/1612.09375",
        "Leinster (Basic Category Theory)",
        LEINSTER_ARXIV,
        "arXiv:1612.09375 · Tom Leinster",
        "arXiv 1612.09375 .tex",
        "arXiv 1612.09375 (.tex)",
        30.0,
        MAX_DUMP_RESPONSE_BYTES,
    ),
    "hott": (
        "https://codeload.github.com",
        "/HoTT/book/tar.gz/refs/heads/master",
        "HoTT Book",
        "https://homotopytypetheory.org/book/",
        "CC-BY-SA · HoTT Book",
        "github hott .tex",
        "github hott (.tex)",
        60.0,
        100_000_000,
    ),
    "napkin": (
        "https://codeload.github.com",
        "/vEnhance/napkin/tar.gz/refs/heads/main",
        "Evan Chen (Napkin)",
        "https://web.evanchen.cc/napkin.html",
        "CC-BY-SA · Evan Chen",
        "github napkin .tex",
        "github napkin (.tex)",
        60.0,
        100_000_000,
    ),
    "openlogic": (
        "https://codeload.github.com",
        "/OpenLogicProject/OpenLogic/tar.gz/refs/heads/master",
        "Open Logic Project",
        "https://openlogicproject.org/",
        "CC-BY-4.0 · Open Logic Project",
        "github openlogic .tex",
        "github openlogic (.tex)",
        60.0,
        100_000_000,
    ),
}

_PDF_BOOK_CATALOG: dict[str, tuple[str, str, str, str]] = {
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


async def _sync_stacks(http: SearchHttpClient, store: SearchStore) -> tuple[int, str]:
    url = http.url_for(
        "stacks_dump",
        "https://raw.githubusercontent.com",
        "/stacks/stacks-project/master/tags/tags",
    )
    raw = (await http.fetch_bytes("stacks_dump", url)).decode("utf-8", "replace")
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
    count = store.replace_source_docs("stacks", docs, detail="github tags/tags")
    return count, "stacks/tags"


async def _sync_rmzoo(http: SearchHttpClient, store: SearchStore) -> tuple[int, str]:
    url = http.url_for(
        "rmzoo_dump",
        "https://raw.githubusercontent.com",
        "/ericastor/rmzoo/master/results.txt",
    )
    raw = (await http.fetch_bytes("rmzoo_dump", url)).decode("utf-8", "replace")
    principles: dict[str, list[str]] = {}
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        tokens = stripped.split()
        if len(tokens) >= 3 and tokens[1] in _RMZOO_OPS:
            lhs, op, rhs = tokens[0], tokens[1], tokens[2]
            rel = f"{lhs} {op} {rhs}"
            principles.setdefault(lhs, []).append(rel)
            principles.setdefault(rhs, []).append(rel)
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
    count = store.replace_source_docs("rmzoo", docs, detail="github results.txt")
    return count, "rmzoo/results.txt"


def _build_isgci_doc(
    gc: ET.Element,
    id_to_name: dict[str, str],
    supers_map: dict[str, list[str]],
    subs_map: dict[str, list[str]],
) -> IndexedDoc | None:
    gid = gc.attrib.get("id", "")
    clean_name = id_to_name.get(gid, "")
    if not gid or not clean_name:
        return None
    prob_map: dict[str, str] = {}
    for pr in gc.findall("problem"):
        pn = (pr.attrib.get("name") or "").strip()
        cx = (pr.attrib.get("complexity") or "").strip()
        if pn and cx and cx.lower() != "unknown":
            prob_map[pn] = cx
    c_parts = [f"{pn}: `{prob_map[pn]}`" for pn in _ISGCI_KEY_PROBS if pn in prob_map][
        :6
    ]
    summary_lines: list[str] = []
    if c_parts:
        summary_lines.append("**Complexity:** " + " · ".join(c_parts))
    sups = list(dict.fromkeys(supers_map.get(gid, [])))[:4]
    subs = list(dict.fromkeys(subs_map.get(gid, [])))[:4]
    if sups:
        summary_lines.append("**Superclasses:** " + ", ".join(sups))
    if subs:
        summary_lines.append("**Subclasses:** " + ", ".join(subs))
    summary_txt = (
        "\n".join(summary_lines) or f"Graph class **{clean_name}** (`{gid}`) in ISGCI."
    )
    return IndexedDoc(
        doc_id=f"isgci:{gid}",
        source_id="isgci",
        external_id=gid,
        title=f"{clean_name} (ISGCI {gid})",
        summary=summary_txt,
        url=f"https://www.graphclasses.org/classes/{gid}.html",
        tags_text=f"{gid} {clean_name} graph class",
        license="ISGCI",
    )


def _parse_isgci_xml(xml_bytes: bytes) -> list[IndexedDoc]:
    root = ET.fromstring(xml_bytes)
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
    docs: list[IndexedDoc] = []
    for gc in root.iter("GraphClass"):
        doc = _build_isgci_doc(gc, id_to_name, supers_map, subs_map)
        if doc is not None:
            docs.append(doc)
    return docs


async def _sync_isgci(http: SearchHttpClient, store: SearchStore) -> tuple[int, str]:
    url = http.url_for("isgci_dump", "https://www.graphclasses.org", "/data.zip")
    raw_zip = await http.fetch_bytes("isgci_dump", url)
    docs: list[IndexedDoc] = []
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
        xml_names = [n for n in zf.namelist() if n.endswith(".xml")]
        if xml_names:
            docs = _parse_isgci_xml(zf.read(xml_names[0]))
    count = store.replace_source_docs("isgci", docs, detail="graphclasses data.zip")
    return count, "isgci/data.zip"


async def _sync_oeis(http: SearchHttpClient, store: SearchStore) -> tuple[int, str]:
    names_url = http.url_for("oeis", "https://oeis.org", "/names.gz")
    stripped_url = http.url_for("oeis", "https://oeis.org", "/stripped.gz")
    names_gz = await http.fetch_bytes("oeis", names_url)
    stripped_gz = await http.fetch_bytes("oeis", stripped_url)
    name_map: dict[str, str] = {}
    for line in gzip.decompress(names_gz).decode("utf-8", "replace").splitlines():
        if line.startswith("A") and " " in line:
            aid, title = line.split(" ", 1)
            name_map[aid.strip()] = title.strip()
    seq_rows: list[tuple[str, str, str]] = []
    for line in gzip.decompress(stripped_gz).decode("utf-8", "replace").splitlines():
        if line.startswith("A") and " " in line:
            aid, seq = line.split(" ", 1)
            aid = aid.strip()
            seq_rows.append((aid, name_map.get(aid, aid), seq.strip()))
    count = store.replace_oeis_sequences(seq_rows)
    return count, "oeis names.gz+stripped.gz"


async def _sync_tex_book(
    http: SearchHttpClient, store: SearchStore, sid: str
) -> tuple[int, str]:
    (
        base_host,
        path,
        book_title,
        canon_url,
        lic,
        detail,
        report_label,
        timeout_s,
        max_bytes,
    ) = _TEX_BOOK_CATALOG[sid]
    url = http.url_for(f"{sid}_dump", base_host, path)
    raw_tar = await http.fetch_bytes(
        f"{sid}_dump", url, timeout_s=timeout_s, max_bytes=max_bytes
    )
    units = parse_tex_tarball(
        raw_tar,
        book_id=sid,
        book_title=book_title,
        base_url=canon_url,
        license_str=lic,
    )
    count = store.replace_ref_units(sid, units, detail=detail)
    return count, report_label


async def _sync_knotinfo(http: SearchHttpClient, store: SearchStore) -> tuple[int, str]:
    url = http.url_for(
        "knotinfo_dump",
        "https://raw.githubusercontent.com",
        "/soehms/database_knotinfo/main/database_knotinfo/"
        "csv_data/knotinfo_data_complete.csv",
    )
    csv_text = (
        await http.fetch_bytes(
            "knotinfo_dump", url, timeout_s=60.0, max_bytes=120_000_000
        )
    ).decode("utf-8", "replace")
    units = parse_knotinfo_csv(csv_text)
    count = store.replace_ref_units(
        "knotinfo", units, detail="soehms/database_knotinfo CSV"
    )
    return count, "knotinfo_data_complete.csv"


async def _sync_etc(http: SearchHttpClient, store: SearchStore) -> tuple[int, str]:
    url = http.url_for(
        "etc_dump",
        "https://faculty.evansville.edu",
        "/ck6/encyclopedia/ETC.html",
    )
    html_text = (await http.fetch_bytes("etc_dump", url)).decode("utf-8", "replace")
    units = parse_etc_html(html_text)
    count = store.replace_ref_units("etc", units, detail="ETC.html")
    return count, "ETC.html"


async def _sync_nlab(http: SearchHttpClient, store: SearchStore) -> tuple[int, str]:
    url = http.url_for("nlab", "https://ncatlab.org", "/nlab/all_pages")
    html_text = (await http.fetch_bytes("nlab", url, timeout_s=30.0)).decode(
        "utf-8", "replace"
    )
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
    count = store.replace_source_docs("nlab", docs, detail="ncatlab.org/nlab/all_pages")
    return count, "nlab/all_pages"


async def _sync_pibase(http: SearchHttpClient, store: SearchStore) -> tuple[int, str]:
    url = http.url_for(
        "pibase_dump",
        "https://codeload.github.com",
        "/pi-base/data/tar.gz/refs/heads/main",
    )
    raw_tar = await http.fetch_bytes("pibase_dump", url, timeout_s=45.0)
    props, spaces = parse_pibase_tarball(raw_tar)
    count = store.replace_pibase_data(props, spaces)
    return count, f"{len(spaces)} spaces, {len(props)} props"


async def _sync_adjectives(
    http: SearchHttpClient, store: SearchStore
) -> tuple[int, str]:
    url = http.url_for(
        "adjectives_dump",
        "https://codeload.github.com",
        "/jessetvogel/adjectives-project-data/tar.gz/refs/heads/main",
    )
    raw_tar = await http.fetch_bytes("adjectives_dump", url)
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
    count = store.replace_source_docs(
        "adjectives", docs, detail="adjectives-project-data"
    )
    return count, "adjectives-project-data"


async def _sync_czoo(http: SearchHttpClient, store: SearchStore) -> tuple[int, str]:
    url = http.url_for(
        "czoo_dump",
        "https://raw.githubusercontent.com",
        "/Timeroot/ZooClasses/main/generated/classes.json",
    )
    raw_json = (await http.fetch_bytes("czoo_dump", url)).decode("utf-8", "replace")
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
    count = store.replace_source_docs("czoo", docs, detail="ZooClasses classes.json")
    return count, "ZooClasses/classes.json"


async def _sync_1lab(http: SearchHttpClient, store: SearchStore) -> tuple[int, str]:
    url = http.url_for(
        "1lab_dump",
        "https://codeload.github.com",
        "/the1lab/1lab/tar.gz/refs/heads/main",
    )
    raw_tar = await http.fetch_bytes("1lab_dump", url, timeout_s=45.0)
    units = parse_1lab_tarball(raw_tar)
    count = store.replace_ref_units("1lab", units, detail="the1lab/1lab .lagda.md")
    return count, "the1lab/1lab (.lagda.md)"


async def probe_nix_pdftotext() -> str | None:
    nix_bin = shutil.which("nix")
    repo_root = Path(__file__).resolve().parent.parent
    if not nix_bin or not (repo_root / "flake.nix").is_file():
        return None
    for extra, probe_timeout in ((("--offline",), 20.0), ((), 120.0)):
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
            start_new_session=True,
        )
        try:
            out, _ = await communicate_cancel_safe(proc, timeout_s=probe_timeout)
        except TimeoutError:
            continue
        if proc.returncode == 0:
            lines = [
                ln.strip()
                for ln in out.decode("utf-8", "replace").splitlines()
                if ln.strip()
            ]
            if lines and os.access(lines[-1], os.X_OK):
                return lines[-1]
    return None


async def _pdf_bytes_to_pages(
    pdftotext: str, pdf_bytes: bytes, *, timeout_s: float
) -> list[str] | None:
    proc = await asyncio.create_subprocess_exec(
        pdftotext,
        "-",
        "-",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    out, _ = await communicate_cancel_safe(
        proc, input_bytes=pdf_bytes, timeout_s=timeout_s
    )
    if proc.returncode != 0:
        return None
    return out.decode("utf-8", "replace").split("\x0c")


async def _sync_one_milne_book(
    http: SearchHttpClient, pdftotext: str, rel_path: str, btitle: str
) -> list[RefUnit]:
    url = http.url_for("milne_dump", "https://www.jmilne.org", rel_path)
    canon_pdf = f"https://www.jmilne.org{rel_path}"
    pdf_bytes = await http.fetch_bytes("milne_dump", url, timeout_s=30.0)
    pages = await _pdf_bytes_to_pages(pdftotext, pdf_bytes, timeout_s=30.0)
    if pages is None:
        return []
    book_units = parse_pdf_pages(
        pages,
        book_id="milne",
        book_title=btitle,
        pdf_url=canon_pdf,
        license_str=f"{btitle} (public PDF)",
        max_units=250,
    )
    slug = rel_path.rsplit("/", 1)[-1].removesuffix(".pdf")
    short_book = btitle.split("—")[-1].strip()
    return [
        RefUnit(
            unit_id=f"milne:{slug}:{u.unit_id}",
            book_id="milne",
            book_title=btitle,
            unit_kind=u.unit_kind,
            unit_number=u.unit_number,
            title=f"{u.title} ({short_book})"[:140],
            defined_terms=f"{u.defined_terms} {btitle}".strip()[:240],
            statement=u.statement,
            citation=u.citation,
            url=u.url,
            page_num=u.page_num,
            license=u.license,
        )
        for u in book_units
    ]


async def _sync_milne(
    http: SearchHttpClient,
    store: SearchStore,
    resolve_pdftotext: PdftotextResolver,
) -> tuple[int, str]:
    pdftotext = await resolve_pdftotext()
    if not pdftotext:
        raise SearchError("`pdftotext` is unavailable; using curated Milne index.")
    all_milne: list[RefUnit] = []
    synced_books = 0
    for rel_path, btitle in MILNE_BOOKS:
        try:
            units = await _sync_one_milne_book(http, pdftotext, rel_path, btitle)
            if units:
                all_milne.extend(units)
                synced_books += 1
        except (SearchError, ExtractionQualityError, TimeoutError):
            continue
    if not all_milne:
        raise SearchError("No Milne books could be parsed cleanly.")
    count = store.replace_ref_units(
        "milne", all_milne, detail=f"{synced_books} Milne PDFs"
    )
    return count, f"{synced_books} Milne books"


async def _sync_pdf_book(
    http: SearchHttpClient,
    store: SearchStore,
    sid: str,
    resolve_pdftotext: PdftotextResolver,
) -> tuple[int, str]:
    pdftotext = await resolve_pdftotext()
    if not pdftotext:
        raise SearchError(
            f"`pdftotext` is unavailable; using curated `{sid}` index instead."
        )
    base_host, path_part, btitle, canon_pdf = _PDF_BOOK_CATALOG[sid]
    url = http.url_for(f"{sid}_dump", base_host, path_part)
    pdf_bytes = await http.fetch_bytes(f"{sid}_dump", url, timeout_s=45.0)
    pages = await _pdf_bytes_to_pages(pdftotext, pdf_bytes, timeout_s=45.0)
    if pages is None:
        raise SearchError(f"`pdftotext` failed for `{sid}`.")
    units = parse_pdf_pages(
        pages,
        book_id=sid,
        book_title=btitle,
        pdf_url=canon_pdf,
        license_str=f"{btitle} (public PDF)",
    )
    count = store.replace_ref_units(sid, units, detail=f"PDF ({len(pages)} pages)")
    return count, f"{sid} PDF ({len(pages)} pages)"


_SIMPLE_SYNCERS: dict[
    str, Callable[[SearchHttpClient, SearchStore], Awaitable[tuple[int, str]]]
] = {
    "stacks": _sync_stacks,
    "rmzoo": _sync_rmzoo,
    "isgci": _sync_isgci,
    "oeis": _sync_oeis,
    "knotinfo": _sync_knotinfo,
    "etc": _sync_etc,
    "nlab": _sync_nlab,
    "pibase": _sync_pibase,
    "adjectives": _sync_adjectives,
    "czoo": _sync_czoo,
    "1lab": _sync_1lab,
}


async def sync_source(
    http: SearchHttpClient,
    store: SearchStore,
    source_id: str,
    *,
    resolve_pdftotext: PdftotextResolver,
) -> tuple[int, str]:
    """Download and atomically index a free Tier A bulk dump into search.db."""
    sid = source_id.casefold()
    simple = _SIMPLE_SYNCERS.get(sid)
    if simple is not None:
        return await simple(http, store)
    if sid in _TEX_BOOK_CATALOG:
        return await _sync_tex_book(http, store, sid)
    if sid == "milne":
        return await _sync_milne(http, store, resolve_pdftotext)
    if sid in _PDF_BOOK_CATALOG:
        return await _sync_pdf_book(http, store, sid, resolve_pdftotext)
    raise SearchError(
        f"Sync not supported for `{source_id}`. Try `?s sync all` or one of: "
        + ", ".join(f"`{s}`" for s in (*ALL_SYNC_SOURCES, "oeis"))
    )
