"""Structure-aware parsers for math monographs (.tex, PDF), Kerodon, KnotInfo, ETC."""

from __future__ import annotations

import csv
import io
import json
import re
import tarfile
from dataclasses import dataclass

from friendbot.search_text import clean_latex, clean_snippet, strip_html

MAX_GLYPH_CORRUPTION_RATIO = 0.01  # Reject PDFs with >1% corrupted/PUA glyphs

_TEX_KIND_ALIAS: dict[str, str] = {
    "thm": "theorem",
    "lem": "lemma",
    "prop": "proposition",
    "cor": "corollary",
    "defn": "definition",
    "rmk": "remark",
    "eg": "example",
    "conj": "conjecture",
}
_TEX_ENV_RE = re.compile(
    r"\\begin\{(theorem|thm|lemma|lem|proposition|prop|corollary|cor|"
    r"definition|defn|example|eg|remark|rmk|conjecture|conj)\}"
    r"(?:\[([^\]]*)\])?"
    r"(.*?)"
    r"\\end\{\1\}",
    re.I | re.S,
)
_TEX_LABEL_RE = re.compile(r"\\label\{([^{}]+)\}")
_TEX_INDEX_RE = re.compile(r"\\index\{([^{}]+)\}")
_TEX_EMPH_RE = re.compile(r"\\(?:emph|textbf|defn)\{([^{}]+)\}")
_TEX_SECTION_RE = re.compile(r"\\(?:chapter|section|subsection)\*?\{([^{}]+)\}", re.I)
_PDF_SMALLCAPS_RE = re.compile(
    r"(?m)^([TPLCDER])\s+"
    r"(HEOREM|ROPOSITION|EMMA|OROLLARY|EFINITION|XAMPLE|EMARK|ONJECTURE)\b"
)
_PDF_UNIT_RE = re.compile(
    r"(?m)^(Theorem|Proposition|Lemma|Corollary|Definition|Remark|Example|Conjecture)"
    r"\s+(\d+(?:\.\d+)*)(?:\s*\(([^)\n]{1,80})\))?[.:]?\s*(.+?)(?=\n\n|\Z)",
    re.I | re.S,
)
_KERODON_TAG_LINK_RE = re.compile(
    r'href="(?:https://kerodon\.net)?/tag/([0-9A-Z]{4})"[^>]*>(.*?)</a>',
    re.I | re.S,
)
_STACKS_TAG_LINK_RE = re.compile(
    r'href="(?:https://stacks\.math\.columbia\.edu)?/tag/([0-9A-Z]{4})"[^>]*>(.*?)</a>',
    re.I | re.S,
)
_ETC_CENTER_RE = re.compile(
    r"<h3[^>]*>\s*(?:<a[^>]*></a>\s*)?X\((\d+)\)\s*=\s*([^<]{1,120})</h3>(.*?)"
    r"(?=<h3|\Z)",
    re.I | re.S,
)
_MATHML_TEX_RE = re.compile(
    r"<math\b[^>]*>.*?<annotation[^>]*encoding=[\"']application/x-tex[\"'][^>]*>"
    r"(.*?)</annotation>.*?</math>",
    re.I | re.S,
)
_NLAB_LINK_RE = re.compile(r'<a[^>]+href="/nlab/show/([^"]+)"[^>]*>([^<]+)</a>', re.I)
_NLAB_PARA_RE = re.compile(r"<p\b[^>]*>(.*?)</p>", re.I | re.S)


class ExtractionQualityError(Exception):
    """Raised when a PDF/text source fails math-glyph integrity checks."""


@dataclass(frozen=True, slots=True)
class RefUnit:
    unit_id: str
    book_id: str
    book_title: str
    unit_kind: str
    unit_number: str
    title: str
    defined_terms: str
    statement: str
    citation: str
    url: str
    page_num: int | None = None
    license: str = ""


def glyph_corruption_ratio(text: str) -> float:
    """Measure fraction of replacement/PUA/control-corrupted chars in extracted text."""
    if not text:
        return 1.0
    total = 0
    bad = 0
    for ch in text:
        if ch.isspace():
            continue
        total += 1
        cp = ord(ch)
        if ch == "\ufffd" or (0xE000 <= cp <= 0xF8FF) or cp < 0x20:
            bad += 1
    return (bad / total) if total else 1.0


def parse_tex_source(
    tex_text: str,
    *,
    book_id: str,
    book_title: str,
    base_url: str,
    license_str: str,
    source_file: str = "",
    max_units: int = 800,
) -> list[RefUnit]:
    """Extract numbered/labeled theorem & definition environments from raw LaTeX."""
    units: list[RefUnit] = []
    # Track most recent section heading by offset
    sections: list[tuple[int, str]] = [
        (m.start(), clean_latex(m.group(1))) for m in _TEX_SECTION_RE.finditer(tex_text)
    ]

    def _current_section(pos: int) -> str:
        cur = ""
        for sp, name in sections:
            if sp > pos:
                break
            cur = name
        return cur

    counter = 0
    for m in _TEX_ENV_RE.finditer(tex_text):
        raw_kind = m.group(1).lower()
        kind = _TEX_KIND_ALIAS.get(raw_kind, raw_kind)
        opt_title = clean_latex((m.group(2) or "").strip())
        body = m.group(3)
        lbl_m = _TEX_LABEL_RE.search(body)
        label = lbl_m.group(1).strip() if lbl_m else f"{source_file or 'u'}-{counter}"
        body_clean = _TEX_LABEL_RE.sub("", body)
        idx_terms = [clean_latex(t) for t in _TEX_INDEX_RE.findall(body_clean)]
        emph_terms = [clean_latex(t) for t in _TEX_EMPH_RE.findall(body_clean)[:4]]
        body_clean = _TEX_INDEX_RE.sub("", body_clean)
        stmt = clean_snippet(body_clean, max_len=650)
        if len(stmt) < 12:
            continue
        counter += 1
        sec = _current_section(m.start())
        title = opt_title or (
            f"{kind.title()} ({sec})" if sec else f"{kind.title()} {label}"
        )
        defined = " ".join(dict.fromkeys([opt_title, *idx_terms, *emph_terms])).strip()
        citation = f"{book_title}, {kind.title()} `{label}`"
        if sec:
            citation = f"{book_title} ({sec}), {kind.title()}"
        units.append(
            RefUnit(
                unit_id=f"{book_id}:{label}:{counter}",
                book_id=book_id,
                book_title=book_title,
                unit_kind=kind,
                unit_number=label[:40],
                title=title[:140],
                defined_terms=defined[:240],
                statement=stmt,
                citation=citation[:160],
                url=base_url,
                license=license_str,
            )
        )
        if len(units) >= max_units:
            break
    return units


def parse_tex_tarball(
    tar_gz_bytes: bytes,
    *,
    book_id: str,
    book_title: str,
    base_url: str,
    license_str: str,
    max_units: int = 1200,
) -> list[RefUnit]:
    """Parse an arXiv `.tar.gz` e-print tarball into structured theorem/def units."""
    all_units: list[RefUnit] = []
    with tarfile.open(fileobj=io.BytesIO(tar_gz_bytes), mode="r:*") as tf:
        members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".tex")]
        for member in sorted(members, key=lambda m: m.name):
            if member.size > 5 * 1024 * 1024:
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            raw_tex = fobj.read().decode("utf-8", "replace")
            remaining = max_units - len(all_units)
            if remaining <= 0:
                break
            all_units.extend(
                parse_tex_source(
                    raw_tex,
                    book_id=book_id,
                    book_title=book_title,
                    base_url=base_url,
                    license_str=license_str,
                    source_file=member.name.rsplit("/", 1)[-1],
                    max_units=remaining,
                )
            )
    return all_units


def parse_pdf_pages(
    pages: list[str],
    *,
    book_id: str,
    book_title: str,
    pdf_url: str,
    license_str: str,
    max_units: int = 1500,
) -> list[RefUnit]:
    """Segment extracted PDF pages by numbered theorem/def units with #page=N links."""
    sample_text = "\n".join(pages[:25])
    ratio = glyph_corruption_ratio(sample_text)
    if ratio > MAX_GLYPH_CORRUPTION_RATIO:
        raise ExtractionQualityError(
            f"{book_title} failed math-glyph integrity gate ({ratio:.2%} > 1%)."
        )

    units: list[RefUnit] = []
    for page_idx, page_text in enumerate(pages, start=1):
        norm_page = _PDF_SMALLCAPS_RE.sub(r"\1\2", page_text)
        for m in _PDF_UNIT_RE.finditer(norm_page):
            kind = m.group(1).lower()
            num = m.group(2).strip()
            opt_title = (m.group(3) or "").strip()
            stmt = clean_snippet(m.group(4), max_len=600)
            if len(stmt) < 15:
                continue
            title = f"{kind.title()} {num}" + (f" ({opt_title})" if opt_title else "")
            deep_url = f"{pdf_url}#page={page_idx}"
            citation = f"{book_title}, {kind.title()} {num}, p. {page_idx}"
            units.append(
                RefUnit(
                    unit_id=f"{book_id}:{kind}:{num}:p{page_idx}",
                    book_id=book_id,
                    book_title=book_title,
                    unit_kind=kind,
                    unit_number=num,
                    title=title[:140],
                    defined_terms=opt_title[:200],
                    statement=stmt,
                    citation=citation[:160],
                    url=deep_url,
                    page_num=page_idx,
                    license=license_str,
                )
            )
            if len(units) >= max_units:
                return units
    return units


def parse_knotinfo_csv(csv_text: str, *, max_knots: int = 3500) -> list[RefUnit]:
    """Parse KnotInfo CSV (`soehms/database_knotinfo`) into structured knot units."""
    first_line = csv_text.split("\n", 1)[0]
    delim = "|" if "|" in first_line and "," not in first_line else ","
    reader = csv.DictReader(io.StringIO(csv_text), delimiter=delim)
    units: list[RefUnit] = []
    for row in reader:
        name = (row.get("name") or row.get("Name") or "").strip()
        if not name or name.lower() == "name":
            continue
        crossings = (
            row.get("crossing_number") or row.get("Crossing Number") or ""
        ).strip()
        jones = (
            row.get("jones_polynomial") or row.get("Jones Polynomial") or ""
        ).strip()
        alex = (
            row.get("alexander_polynomial") or row.get("Alexander Polynomial") or ""
        ).strip()
        genus = (row.get("three_genus") or row.get("Three Genus") or "").strip()
        unknot = (
            row.get("unknotting_number") or row.get("Unknotting Number") or ""
        ).strip()
        vol = (row.get("volume") or row.get("Volume") or "").strip()
        parts: list[str] = []
        if crossings:
            parts.append(f"**Crossings:** `{crossings}`")
        if genus:
            parts.append(f"**3-genus:** `{genus}`")
        if unknot:
            parts.append(f"**Unknotting #:** `{unknot}`")
        if vol and vol.lower() not in {"0", "none", "not hyperbolic"}:
            parts.append(f"**Hyperbolic vol:** `{vol}`")
        if alex:
            parts.append(f"**Alexander:** `{alex[:100]}`")
        if jones:
            parts.append(f"**Jones:** `{jones[:100]}`")
        stmt = " · ".join(parts) or f"Knot `{name}` in KnotInfo."
        units.append(
            RefUnit(
                unit_id=f"knotinfo:{name}",
                book_id="knotinfo",
                book_title="KnotInfo",
                unit_kind="knot",
                unit_number=name,
                title=f"Knot {name}",
                defined_terms=f"{name} knot",
                statement=stmt,
                citation=f"KnotInfo `{name}`",
                url=f"https://knotinfo.math.indiana.edu/descriptions/{name}.html",
                license="KnotInfo / Livingston-Moore",
            )
        )
        if len(units) >= max_knots:
            break
    return units


def parse_etc_html(html_text: str, *, max_centers: int = 2000) -> list[RefUnit]:
    """Parse Encyclopedia of Triangle Centers (`ETC.html`) into `X(n)` ref units."""
    units: list[RefUnit] = []
    for m in _ETC_CENTER_RE.finditer(html_text):
        num = m.group(1)
        cname = clean_snippet(m.group(2), max_len=100)
        body = clean_snippet(strip_html(m.group(3)), max_len=450)
        code = f"X({num})"
        units.append(
            RefUnit(
                unit_id=f"etc:{code}",
                book_id="etc",
                book_title="Encyclopedia of Triangle Centers",
                unit_kind="center",
                unit_number=code,
                title=f"{code} = {cname}",
                defined_terms=f"{code} {cname}",
                statement=body or f"Triangle center {code} ({cname}).",
                citation=f"ETC {code} ({cname})",
                url=f"https://faculty.evansville.edu/ck6/encyclopedia/ETC.html#X{num}",
                license="Clark Kimberling · ETC",
            )
        )
        if len(units) >= max_centers:
            break
    return units


def parse_kerodon_tag_html(tag: str, html_text: str) -> RefUnit | None:
    """Parse a live `kerodon.net/tag/{TAG}` Gerby HTML page into a RefUnit."""
    t_m = re.search(r"<title>(.*?)</title>", html_text, re.I | re.S)
    title = clean_snippet(t_m.group(1), max_len=140) if t_m else f"Kerodon Tag {tag}"
    art_m = re.search(r"<article[^>]*>(.*?)</article>", html_text, re.I | re.S)
    body_html = art_m.group(1) if art_m else html_text[:4000]
    stmt = clean_snippet(strip_html(body_html), max_len=650)
    if not stmt:
        return None
    return RefUnit(
        unit_id=f"kerodon:{tag}",
        book_id="kerodon",
        book_title="Kerodon (Lurie)",
        unit_kind="tag",
        unit_number=tag,
        title=title,
        defined_terms=f"Tag {tag} {title}",
        statement=stmt,
        citation=f"Kerodon Tag {tag}",
        url=f"https://kerodon.net/tag/{tag}",
        license="Kerodon · Jacob Lurie",
    )


def parse_kerodon_search_html(
    html_text: str, *, limit: int = 5
) -> list[tuple[str, str]]:
    """Extract ``(tag, label)`` hits from a `kerodon.net/search?query=...` page."""
    seen: set[str] = set()
    titled: list[tuple[str, str]] = []
    numeric: list[tuple[str, str]] = []
    for m in _KERODON_TAG_LINK_RE.finditer(html_text):
        tag = m.group(1).upper()
        lbl = clean_snippet(strip_html(m.group(2)), max_len=140) or f"Tag {tag}"
        is_num = bool(re.fullmatch(r"\d+(?:\.\d+)*", lbl))
        if tag in seen:
            if not is_num:
                # Upgrade numeric breadcrumb label with descriptive text
                numeric = [(t, label) for t, label in numeric if t != tag]
                if not any(t == tag for t, _ in titled):
                    titled.append((tag, lbl))
            continue
        seen.add(tag)
        if is_num:
            numeric.append((tag, lbl))
        else:
            titled.append((tag, lbl))
    combined = titled + numeric
    return combined[:limit]


def _strip_nlab_mathml(html_fragment: str) -> str:
    """Replace MathML+TeX <math> blocks with just the TeX annotation (no dupes)."""
    return _MATHML_TEX_RE.sub(lambda m: m.group(1), html_fragment)


def parse_nlab_page_html(slug: str, html_text: str) -> tuple[str, str, str] | None:
    """Parse an nLab `/nlab/show/{slug}` page -> ``(title, snippet, canonical_url)``."""
    t_m = re.search(r"<title>(.*?)</title>", html_text, re.I | re.S)
    raw_title = strip_html(t_m.group(1)) if t_m else slug.replace("+", " ")
    title = re.sub(r"\s+in\s+nLab\s*$", "", raw_title, flags=re.I).strip()
    if not title or title.lower() in {"page not found", "home page"}:
        return None

    body = html_text
    rev_idx = body.find('id="revision"')
    if rev_idx != -1:
        body = body[rev_idx:]

    section_html = ""
    for sec_id in ('id="idea"', 'id="statement"', 'id="definition"', 'id="overview"'):
        pos = body.find(sec_id)
        if pos != -1:
            section_html = body[pos : pos + 6000]
            break
    if not section_html:
        h2_m = re.search(
            r'<h2\b(?![^>]*id="sidebar_)[^>]*>.*?</h2>(.*)', body, re.I | re.S
        )
        section_html = h2_m.group(1)[:6000] if h2_m else body[:6000]

    next_h2 = re.search(r"<h2\b", section_html[20:], re.I)
    if next_h2 is not None:
        section_html = section_html[: 20 + next_h2.start()]

    paragraphs: list[str] = []
    for pm in _NLAB_PARA_RE.finditer(section_html):
        text = clean_snippet(_strip_nlab_mathml(pm.group(1)), max_len=450)
        if len(text) >= 20:
            paragraphs.append(text)
        if len(paragraphs) >= 2 or sum(len(p) for p in paragraphs) >= 650:
            break

    snippet = "\n\n".join(paragraphs)
    if not snippet:
        snippet = clean_snippet(_strip_nlab_mathml(section_html), max_len=650)
    if not snippet:
        return None
    canonical_url = f"https://ncatlab.org/nlab/show/{slug}"
    return title, snippet, canonical_url


def parse_nlab_search_html(html_text: str, *, limit: int = 8) -> list[tuple[str, str]]:
    """Extract ``(slug, title)`` matches from `ncatlab.org/nlab/search?query=...`."""
    seen: set[str] = set()
    results: list[tuple[str, str]] = []
    for m in _NLAB_LINK_RE.finditer(html_text):
        slug = m.group(1).strip()
        if not slug or slug in seen or slug.lower() in {"homepage", "sandbox"}:
            continue
        title = clean_snippet(strip_html(m.group(2)), max_len=120)
        if not title or title.lower() == "home page":
            continue
        seen.add(slug)
        results.append((slug, title))
        if len(results) >= limit:
            break
    return results


def parse_nlab_all_pages_html(html_text: str) -> list[tuple[str, str]]:
    """Extract all ``(slug, title)`` pairs from `ncatlab.org/nlab/all_pages`."""
    seen: set[str] = set()
    pages: list[tuple[str, str]] = []
    for m in _NLAB_LINK_RE.finditer(html_text):
        slug = m.group(1).strip()
        if not slug or slug in seen or slug.lower() in {"homepage", "sandbox"}:
            continue
        title = clean_snippet(strip_html(m.group(2)), max_len=140)
        if not title or title.lower() == "home page":
            continue
        seen.add(slug)
        pages.append((slug, title))
    return pages


def parse_stacks_tag_html(tag: str, html_text: str) -> tuple[str, str, str] | None:
    """Parse `stacks.math.columbia.edu/tag/{TAG}` -> ``(title, snippet, url)``."""
    t_m = re.search(r"<title>(.*?)</title>", html_text, re.I | re.S)
    title = (
        clean_snippet(strip_html(t_m.group(1)), max_len=140)
        if t_m
        else f"Stacks Project Tag {tag}"
    )
    art_m = re.search(r"<article[^>]*>(.*?)</article>", html_text, re.I | re.S)
    if art_m is not None:
        body_html = art_m.group(1)
    else:
        main_m = re.search(
            r'<section[^>]+id="main"[^>]*>(.*?)</section>', html_text, re.I | re.S
        )
        body_html = main_m.group(1)[:6000] if main_m else html_text[:4000]
    snippet = clean_snippet(strip_html(body_html), max_len=700)
    if not snippet:
        return None
    return title, snippet, f"https://stacks.math.columbia.edu/tag/{tag}"


def parse_stacks_search_html(
    html_text: str, *, limit: int = 6
) -> list[tuple[str, str]]:
    """Extract ``(tag, label)`` matches from `stacks.math.columbia.edu/search`."""
    seen: set[str] = set()
    hits: list[tuple[str, str]] = []
    for m in _STACKS_TAG_LINK_RE.finditer(html_text):
        tag = m.group(1).upper()
        lbl = clean_snippet(strip_html(m.group(2)), max_len=140)
        if not lbl or lbl.isdigit() or re.fullmatch(r"\d+(?:\.\d+)*", lbl):
            # Prefer descriptive anchor labels when present
            if tag in seen:
                continue
            lbl = f"Tag {tag}"
        if tag in seen:
            # Upgrade bare tag label with richer description
            hits = [
                (t, lbl if t == tag and prev.startswith("Tag ") else prev)
                for t, prev in hits
            ]
            continue
        seen.add(tag)
        hits.append((tag, lbl))
        if len(hits) >= limit:
            break
    return hits


def _parse_frontmatter(text: str) -> tuple[dict[str, object], str]:
    """Minimal zero-dep YAML frontmatter parser for pi-Base / Adjectives files."""
    stripped = text.lstrip()
    if stripped.startswith("---"):
        parts = stripped.split("---", 2)
        if len(parts) >= 3:
            fm_text, body = parts[1], parts[2].strip()
        else:
            fm_text, body = stripped, ""
    else:
        fm_text, body = stripped, ""

    meta: dict[str, object] = {}
    cur_list_key: str | None = None
    cur_block_key: str | None = None
    block_lines: list[str] = []

    def _flush_block() -> None:
        nonlocal cur_block_key, block_lines
        if cur_block_key is not None:
            meta[cur_block_key] = "\n".join(block_lines).strip()
            cur_block_key = None
            block_lines = []

    for line in fm_text.splitlines():
        if cur_block_key is not None:
            if not line.strip():
                block_lines.append("")
                continue
            if line.startswith((" ", "\t")):
                block_lines.append(line.strip())
                continue
            _flush_block()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line.startswith(("  - ", "- ")) and cur_list_key is not None:
            item = line.split("-", 1)[1].strip().strip("\"'")
            lst = meta.get(cur_list_key)
            if isinstance(lst, list):
                lst.append(item)
            continue
        if ":" in line and not line.startswith(" "):
            key, val = line.split(":", 1)
            k = key.strip()
            v = val.strip()
            if v in {"|", "|-", "|+", ">", ">-", ">+"}:
                cur_list_key = None
                cur_block_key = k
                block_lines = []
            elif not v:
                meta[k] = []
                cur_list_key = k
            else:
                cur_list_key = None
                if v.startswith('"') and v.endswith('"'):
                    try:
                        v = json.loads(v)
                    except ValueError:
                        v = v.strip('"')
                elif v.startswith("'") and v.endswith("'"):
                    v = v.strip("'")
                meta[k] = v
    _flush_block()
    return meta, body


def parse_pibase_tarball(
    tar_gz_bytes: bytes,
) -> tuple[
    list[tuple[str, str, tuple[str, ...], str]],
    list[tuple[str, str, str, dict[str, int]]],
]:
    """Parse `pi-base/data` tarball into ``(properties, spaces_with_traits)``."""
    props: list[tuple[str, str, tuple[str, ...], str]] = []
    spaces_meta: dict[str, tuple[str, str]] = {}
    space_traits: dict[str, dict[str, int]] = {}

    with tarfile.open(fileobj=io.BytesIO(tar_gz_bytes), mode="r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile() or not member.name.endswith(".md"):
                continue
            parts = member.name.split("/")
            # Strip top-level archive folder (e.g. data-main/...)
            rel = parts[1:] if len(parts) > 1 else parts
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            raw = fobj.read().decode("utf-8", "replace")
            meta, body = _parse_frontmatter(raw)
            body_main = body.split("----", 1)[0].strip()

            if len(rel) == 2 and rel[0] == "properties" and rel[1].startswith("P"):
                uid = str(meta.get("uid") or rel[1].removesuffix(".md")).strip()
                name = clean_latex(str(meta.get("name") or uid))
                raw_aliases = meta.get("aliases")
                aliases: list[str] = []
                if isinstance(raw_aliases, list):
                    aliases = [
                        clean_latex(str(a)) for a in raw_aliases if str(a).strip()
                    ]
                desc = clean_snippet(body_main or name, max_len=360)
                props.append((uid, name, tuple(aliases), desc))
            elif len(rel) == 3 and rel[0] == "spaces" and rel[2] == "README.md":
                uid = str(meta.get("uid") or rel[1]).strip()
                name = clean_latex(str(meta.get("name") or uid))
                desc = clean_snippet(body_main or name, max_len=360)
                spaces_meta[uid] = (name, desc)
            elif (
                len(rel) == 4
                and rel[0] == "spaces"
                and rel[2] == "properties"
                and rel[3].startswith("P")
            ):
                sid = str(meta.get("space") or rel[1]).strip()
                pid = str(meta.get("property") or rel[3].removesuffix(".md")).strip()
                val_s = str(meta.get("value", "")).strip().lower()
                if val_s in {"true", "false"}:
                    space_traits.setdefault(sid, {})[pid] = 1 if val_s == "true" else 0

    spaces: list[tuple[str, str, str, dict[str, int]]] = [
        (sid, sname, sdesc, space_traits.get(sid, {}))
        for sid, (sname, sdesc) in sorted(spaces_meta.items())
    ]
    return props, spaces


def parse_adjectives_tarball(
    tar_gz_bytes: bytes,
) -> list[tuple[str, str, str, str, str]]:
    """Parse `adjectives-project-data` -> ``(ext_id, title, summary, url, tags)``."""
    items: list[tuple[str, str, str, str, str]] = []
    with tarfile.open(fileobj=io.BytesIO(tar_gz_bytes), mode="r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile() or not member.name.endswith((".yaml", ".yml")):
                continue
            parts = member.name.split("/")
            rel = parts[1:] if len(parts) > 1 else parts
            if not rel or rel[0] not in {"adjectives", "examples", "theorems"}:
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            raw = fobj.read().decode("utf-8", "replace")
            meta, _ = _parse_frontmatter(raw)
            name = clean_latex(str(meta.get("name") or "").strip())
            desc = clean_snippet(str(meta.get("description") or ""), max_len=600)
            kind = str(meta.get("type") or rel[0]).strip()
            if not name and not desc:
                continue
            slug = "/".join(rel).removesuffix(".yaml").removesuffix(".yml")
            title = f"{name or slug} ({kind})"
            items.append(
                (
                    slug,
                    title[:140],
                    desc or title,
                    "https://adjectivesproject.org/",
                    f"{name} {kind} algebraic geometry scheme morphism",
                )
            )
    return items


def parse_czoo_json(json_text: str) -> list[tuple[str, str, str, str, str]]:
    """Parse `Timeroot/ZooClasses/generated/classes.json` (all ~552 classes)."""
    data = json.loads(json_text)
    entries = data if isinstance(data, list) else []
    items: list[tuple[str, str, str, str, str]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name", "")).strip()
        if not name:
            continue
        ctype = str(entry.get("type", "")).strip()
        desc = clean_snippet(str(entry.get("desc", "")), max_len=650)
        letter = name[0].upper() if name[0].isalpha() else "0"
        anchor = re.sub(r"[^a-z0-9]+", "", name.lower())
        url = f"https://complexityzoo.net/Complexity_Zoo:{letter}#{anchor}"
        title = (
            f"{name} — {ctype} (Complexity Zoo)"
            if ctype
            else f"{name} (Complexity Zoo)"
        )
        items.append(
            (
                name,
                title[:140],
                desc or title,
                url,
                f"{name} {ctype} complexity class",
            )
        )
    return items


def parse_1lab_tarball(tar_gz_bytes: bytes, *, max_units: int = 1200) -> list[RefUnit]:
    """Parse `the1lab/1lab` `.lagda.md` modules into structured 1Lab RefUnits."""
    units: list[RefUnit] = []
    with tarfile.open(fileobj=io.BytesIO(tar_gz_bytes), mode="r:*") as tf:
        for member in sorted(tf.getmembers(), key=lambda m: m.name):
            if not member.isfile() or not member.name.endswith(".lagda.md"):
                continue
            parts = member.name.split("/")
            rel = parts[1:] if len(parts) > 1 else parts
            if rel and rel[0] == "src":
                rel = rel[1:]
            if not rel:
                continue
            mod_name = ".".join(rel).removesuffix(".lagda.md")
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            raw = fobj.read(12_000).decode("utf-8", "replace")
            # Strip fenced agda code blocks to get human prose summary
            prose = re.sub(r"```.*?```", "", raw, flags=re.S)
            h1 = re.search(r"(?m)^#\s+(.+)$", prose)
            title = clean_snippet(h1.group(1), max_len=120) if h1 else mod_name
            prose_no_h1 = re.sub(r"(?m)^#.*$", "", prose).strip()
            stmt = (
                clean_snippet(prose_no_h1, max_len=500) or f"1Lab module `{mod_name}`."
            )
            units.append(
                RefUnit(
                    unit_id=f"1lab:{mod_name}",
                    book_id="1lab",
                    book_title="1Lab",
                    unit_kind="module",
                    unit_number=mod_name[:40],
                    title=f"{title} ({mod_name})"[:140],
                    defined_terms=f"{title} {mod_name.replace('.', ' ')}",
                    statement=stmt,
                    citation=f"1Lab `{mod_name}`",
                    url=f"https://1lab.dev/{mod_name}.html",
                    license="MIT · 1Lab",
                )
            )
            if len(units) >= max_units:
                break
    return units
