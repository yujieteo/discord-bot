"""Automated IR benchmark, CAS sandbox, fault-injection, and NSFW tests for search."""
# ruff: noqa: RUF001

from __future__ import annotations

import asyncio
import gzip
import io
import json
import struct
import tarfile
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace

from aiohttp import web

from friendbot.app import FriendBot
from friendbot.math_engine import (
    format_latex_error,
    render_math_pipeline,
    validate_and_dryrun_preamble,
    validate_macro,
    validate_user_preamble,
)
from friendbot.math_themes import (
    MATH_FONTS,
    MATH_THEMES,
    TEXT_FONTS,
    MathRenderError,
    apca_contrast,
    parse_style_flags,
    resolve_math_style,
    validate_render_input,
)
from friendbot.search import (
    MathRenderCard,
    MathStyleStudio,
    Search,
    build_search_card,
)
from friendbot.search_cas import CasError, evaluate_cas, validate_cas_input
from friendbot.search_math import (
    needs_typst_render,
    render_tex_unicode,
    render_typst_png,
    render_user_math_png,
    tex_to_typst_math,
)
from friendbot.search_refs import (
    ExtractionQualityError,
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
from friendbot.search_sources import (
    CircuitBreakerRegistry,
    NSFWRequiredError,
    SearchHttpClient,
    UniversalSearchEngine,
)
from friendbot.search_store import IndexedDoc, SearchStore
from friendbot.search_text import classify_query, clean_latex, clean_snippet, strip_html
from friendbot.storage import Store

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "search_eval.jsonl"
REFS_FIXTURE_PATH = (
    Path(__file__).resolve().parent / "fixtures" / "search_refs_eval.jsonl"
)


def _build_mock_upstream_app(
    *,
    hang_sources: frozenset[str] = frozenset(),
    fail_sources: frozenset[str] = frozenset(),
    hit_counts: dict[str, int] | None = None,
) -> web.Application:
    counts = hit_counts if hit_counts is not None else {}

    async def _maybe_fault(src: str) -> web.Response | None:
        counts[src] = counts.get(src, 0) + 1
        if src in hang_sources:
            await asyncio.sleep(10.0)
        if src in fail_sources:
            return web.Response(status=503, text="Service Unavailable")
        return None

    async def wiki_api(req: web.Request) -> web.Response:
        if (err := await _maybe_fault("wikipedia")) is not None:
            return err
        q = req.query.get("search", "Capybara")
        return web.json_response([q, [q], [""], [f"https://en.wikipedia.org/wiki/{q}"]])

    async def wiki_summary(req: web.Request) -> web.Response:
        if (err := await _maybe_fault("wikipedia")) is not None:
            return err
        slug = req.match_info["slug"]
        low = slug.lower()
        extracts = {
            "capybara": (
                "The capybara is a giant cavy rodent native to South America."
            ),
            "ring": (
                "In mathematics, a ring is an algebraic structure with "
                "addition and multiplication."
            ),
            "compact": (
                "A compact space generalizes closed and bounded subsets "
                "of Euclidean space."
            ),
            "kernel": (
                "The kernel of a homomorphism measures the failure of injectivity."
            ),
            "topos": "A topos is a category behaving like sheaves of sets.",
            "sheaf": "A sheaf tracks locally defined data attached to open sets.",
        }
        return web.json_response(
            {
                "title": slug.replace("_", " "),
                "extract": extracts.get(low, f"Wikipedia article for {slug}."),
                "content_urls": {
                    "desktop": {"page": f"https://en.wikipedia.org/wiki/{slug}"}
                },
            }
        )

    async def wiktionary_def(req: web.Request) -> web.Response:
        if (err := await _maybe_fault("wiktionary")) is not None:
            return err
        word = req.match_info["word"].lower()
        return web.json_response(
            {
                "en": [
                    {
                        "partOfSpeech": "Adjective",
                        "definitions": [
                            {
                                "definition": (
                                    "Lasting for a <b>very short</b> time."
                                    if word == "ephemeral"
                                    else f"Definition of {word}."
                                )
                            }
                        ],
                    }
                ]
            }
        )

    async def oeis_search(req: web.Request) -> web.Response:
        if (err := await _maybe_fault("oeis")) is not None:
            return err
        return web.json_response(
            [
                {
                    "number": 108,
                    "name": "Catalan numbers: C(n) = binomial(2n,n)/(n+1)",
                    "data": "1,1,2,5,14,42,132,429",
                    "formula": ["C(n) = (2n)! / ((n+1)! n!)"],
                }
            ]
        )

    async def lmfdb_api(req: web.Request) -> web.Response:
        if (err := await _maybe_fault("lmfdb")) is not None:
            return err
        table = req.match_info["table"]
        if table == "ec_curvedata":
            lbl = req.query.get("lmfdb_label", "11.a1")
            return web.json_response(
                {
                    "table": table,
                    "data": [
                        {
                            "lmfdb_label": lbl,
                            "ainvs": [0, -1, 1, -10, -20],
                            "conductor": int(lbl.split(".")[0]),
                            "rank": 0,
                            "torsion": 5,
                        }
                    ],
                }
            )
        lbl = req.query.get("label", "2.0.4.1")
        return web.json_response(
            {
                "table": table,
                "data": [
                    {
                        "label": lbl,
                        "degree": 2,
                        "disc_abs": 4,
                        "class_number": 1,
                        "coeffs": [1, 0, 1],
                    }
                ],
            }
        )

    async def loogle_json(req: web.Request) -> web.Response:
        if (err := await _maybe_fault("loogle")) is not None:
            return err
        q = req.query.get("q", "Nat.add_comm")
        return web.json_response(
            {
                "count": 1,
                "hits": [
                    {
                        "name": q,
                        "type": "∀ (n m : \u2115), n + m = m + n",
                        "module": "Init.Data.Nat.Basic",
                    }
                ],
            }
        )

    async def arxiv_query(req: web.Request) -> web.Response:
        if (err := await _maybe_fault("arxiv")) is not None:
            return err
        aid = req.query.get("id_list") or "2301.00001"
        q = req.query.get("search_query", "")
        title = (
            f"Noetherian Rings and Schemes ({aid})"
            if "noetherian" in q.lower()
            else f"Paper {aid}"
        )
        xml = f"""<?xml version="1.0" encoding="UTF-8"?>
        <feed xmlns="http://www.w3.org/2005/Atom">
          <entry>
            <id>http://arxiv.org/abs/{aid}</id>
            <title>{title}</title>
            <summary>We prove \\mathbb{{Z}}-graded properties
            for \\mathcal{{O}}_X.</summary>
            <author><name>E. Noether</name></author>
          </entry>
        </feed>"""
        return web.Response(text=xml, content_type="application/atom+xml")

    async def zbmath_search(req: web.Request) -> web.Response:
        if (err := await _maybe_fault("zbmath")) is not None:
            return err
        return web.json_response(
            {
                "result": [
                    {
                        "identifier": "Zbl 0123.45678",
                        "year": 1921,
                        "title": {"title": "Idealtheorie in Noetherian Ringbereichen"},
                        "zbmath_url": "https://zbmath.org/0123.45678",
                        "contributors": {"authors": [{"name": "Noether, Emmy"}]},
                        "editorial_contributions": [
                            {"text": "Foundational work on Noetherian rings."}
                        ],
                    }
                ]
            }
        )

    async def wikidata_api(req: web.Request) -> web.Response:
        if (err := await _maybe_fault("wikidata")) is not None:
            return err
        q = req.query.get("search", "")
        return web.json_response(
            {
                "search": [
                    {
                        "id": "Q582271",
                        "label": q or "Noetherian ring",
                        "description": (
                            "ring satisfying the ascending chain condition on ideals"
                        ),
                        "concepturi": "https://www.wikidata.org/wiki/Q582271",
                    }
                ]
            }
        )

    async def dlmf_sec(req: web.Request) -> web.Response:
        if (err := await _maybe_fault("dlmf")) is not None:
            return err
        sec = req.match_info["sec"]
        return web.Response(
            text=f"<html><title>DLMF: §{sec} Gamma Function</title></html>",
            content_type="text/html",
        )

    async def groupnames_page(req: web.Request) -> web.Response:
        if (err := await _maybe_fault("groupnames")) is not None:
            return err
        g = req.match_info["g"]
        return web.Response(
            text=(
                f"<html><title>{g} - GroupNames</title>"
                f"<body>Symmetric group {g} of order 6.</body></html>"
            ),
            content_type="text/html",
        )

    async def urbandict_api(req: web.Request) -> web.Response:
        if (err := await _maybe_fault("urbandict")) is not None:
            return err
        term = req.query.get("term", "cap")
        return web.json_response(
            {
                "list": [
                    {
                        "word": term,
                        "definition": "Low quality spam entry.",
                        "example": "nope",
                        "thumbs_up": 2,
                        "thumbs_down": 90,
                        "permalink": "https://urbandictionary.com/1",
                    },
                    {
                        "word": term,
                        "definition": "Another word for [lie] or exaggeration.",
                        "example": "No [cap], that proof worked.",
                        "thumbs_up": 4500,
                        "thumbs_down": 120,
                        "permalink": "https://urbandictionary.com/2",
                    },
                ]
            }
        )

    # Mock Tier A bulk dumps
    async def dump_stacks(_req: web.Request) -> web.Response:
        return web.Response(
            text="# comment\n001A,categories-section\n0042,algebra-noetherian\n"
        )

    async def dump_rmzoo(_req: web.Request) -> web.Response:
        return web.Response(text="# RM Zoo\nRT22 -> ADS\nRT22 -> COH\n")

    async def dump_isgci(_req: web.Request) -> web.Response:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr(
                "isgci.xml",
                "<ISGCI><GraphClass id='gc_99'>"
                "<name>interval</name></GraphClass></ISGCI>",
            )
        return web.Response(body=buf.getvalue(), content_type="application/zip")

    async def dump_oeis_names(_req: web.Request) -> web.Response:
        return web.Response(
            body=gzip.compress(b"A000290 The squares: a(n) = n^2.\n"),
            content_type="application/gzip",
        )

    async def dump_oeis_stripped(_req: web.Request) -> web.Response:
        return web.Response(
            body=gzip.compress(b"A000290 ,0,1,4,9,16,25,36,49,64,\n"),
            content_type="application/gzip",
        )

    async def kerodon_tag(req: web.Request) -> web.Response:
        tag = req.match_info["tag"]
        return web.Response(
            text=(
                f"<html><title>Tag {tag} — Kerodon</title>"
                f"<article>Tag {tag}: Kan complex horn lifting.</article></html>"
            ),
            content_type="text/html",
        )

    async def kerodon_search(_req: web.Request) -> web.Response:
        return web.Response(
            text='<html><a href="/tag/000E">Kan Complexes</a></html>',
            content_type="text/html",
        )

    async def stackexchange_api(req: web.Request) -> web.Response:
        site = req.query.get("site", "mathoverflow")
        q = req.query.get("q", "math")
        label = "MathOverflow" if site == "mathoverflow" else "MathSE"
        return web.json_response(
            {
                "items": [
                    {
                        "title": f"{label} discussion on {q}",
                        "link": f"https://{site}.stackexchange.com/q/123",
                        "score": 42,
                        "answer_count": 3,
                        "tags": ["algebra", "topology"],
                    }
                ]
            }
        )

    async def dump_gr_tar(_req: web.Request) -> web.Response:
        tex = (
            b"\\chapter{Almost Rings}\n"
            b"\\begin{theorem}[Almost Purity]\\label{thm:purity}"
            b"\\index{almost purity}Every finite etale extension is almost etale."
            b"\\end{theorem}\n"
        )
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            info = tarfile.TarInfo("almost.tex")
            info.size = len(tex)
            tf.addfile(info, io.BytesIO(tex))
        return web.Response(body=buf.getvalue(), content_type="application/gzip")

    async def dump_knotinfo_csv(_req: web.Request) -> web.Response:
        csv_body = (
            "name,crossing_number,three_genus,unknotting_number,volume,"
            "alexander_polynomial,jones_polynomial\n"
            "6_1,6,1,1,3.16396,2*t-5+2*t^-1,t^-2-t^-1+2-2*t+t^2-t^3+t^4\n"
        )
        return web.Response(text=csv_body, content_type="text/csv")

    async def dump_etc_html(_req: web.Request) -> web.Response:
        html_body = (
            "<html><h3>X(13) = Fermat Point</h3>"
            "<p>Minimizes sum of distances to vertices.</p></html>"
        )
        return web.Response(text=html_body, content_type="text/html")

    async def nlab_show(req: web.Request) -> web.Response:
        slug = req.match_info["slug"]
        if slug.lower() in {"yoneda+lemma", "yoneda%20lemma"}:
            body = (
                "<html><head><title>Yoneda lemma in nLab</title></head><body>"
                '<div id="revision"><div class="rightHandSide">sidebar junk</div>'
                '<h2 id="idea">Idea</h2>'
                "<p>The <strong>Yoneda lemma</strong> says that morphisms from "
                "<math><semantics><mrow><mi>y</mi><mo>(</mo><mi>c</mi><mo>)</mo>"
                '</mrow><annotation encoding="application/x-tex">y(c)'
                "</annotation></semantics></math> into a presheaf equal its value "
                "at c.</p></div></body></html>"
            )
            return web.Response(text=body, content_type="text/html")
        if slug.lower() == "adjoint+functor":
            body = (
                "<html><head><title>adjoint functor in nLab</title></head><body>"
                '<div id="revision"><h2 id="idea">Idea</h2>'
                "<p>An adjoint functor pair consists of functors L and R with "
                "natural hom-set bijections.</p></div></body></html>"
            )
            return web.Response(text=body, content_type="text/html")
        return web.Response(status=404, text="Not Found")

    async def nlab_search(_req: web.Request) -> web.Response:
        body = (
            '<html><a href="/nlab/show/HomePage">Home Page</a>'
            '<a href="/nlab/show/adjoint+functor">adjoint functor</a></html>'
        )
        return web.Response(text=body, content_type="text/html")

    async def nlab_all_pages(_req: web.Request) -> web.Response:
        body = (
            '<html><a href="/nlab/show/HomePage">Home Page</a>'
            '<a href="/nlab/show/Yoneda+lemma">Yoneda lemma</a>'
            '<a href="/nlab/show/adjoint+functor">adjoint functor</a></html>'
        )
        return web.Response(text=body, content_type="text/html")

    app = web.Application()
    app.router.add_get("/w/api.php", wiki_api)
    app.router.add_get("/api/rest_v1/page/summary/{slug}", wiki_summary)
    app.router.add_get("/api/rest_v1/page/definition/{word}", wiktionary_def)
    app.router.add_get("/search", oeis_search)
    app.router.add_get("/api/{table}/", lmfdb_api)
    app.router.add_get("/json", loogle_json)
    app.router.add_get("/api/query", arxiv_query)
    app.router.add_get("/v1/document/_search", zbmath_search)
    app.router.add_get("/wd/w/api.php", wikidata_api)
    app.router.add_get("/dlmf/{sec}", dlmf_sec)
    app.router.add_get("/~matyd/GroupNames/1/{g}.html", groupnames_page)
    app.router.add_get("/v0/define", urbandict_api)
    app.router.add_get("/stacks/stacks-project/master/tags/tags", dump_stacks)
    app.router.add_get("/ericastor/rmzoo/master/results.txt", dump_rmzoo)
    app.router.add_get("/data.zip", dump_isgci)
    app.router.add_get("/names.gz", dump_oeis_names)
    app.router.add_get("/stripped.gz", dump_oeis_stripped)
    app.router.add_get("/tag/{tag}", kerodon_tag)
    app.router.add_get("/kerodon/search", kerodon_search)
    app.router.add_get("/2.3/search/advanced", stackexchange_api)
    app.router.add_get("/e-print/math/0409584", dump_gr_tar)
    app.router.add_get(
        "/soehms/database_knotinfo/main/database_knotinfo/csv_data/"
        "knotinfo_data_complete.csv",
        dump_knotinfo_csv,
    )
    app.router.add_get("/ck6/encyclopedia/ETC.html", dump_etc_html)
    app.router.add_get("/nlab/show/{slug}", nlab_show)
    app.router.add_get("/nlab/search", nlab_search)
    app.router.add_get("/nlab/all_pages", nlab_all_pages)
    return app


class SearchTextAndCasTests(unittest.IsolatedAsyncioTestCase):
    def test_latex_and_html_normalization(self) -> None:
        raw = (
            r"Let $\mathcal{O}_X$ be a sheaf of $\mathbb{Z}$-modules with "
            r"$\mathfrak{p} \subseteq R$ and <b>$x^2 \to \infty$</b>."
        )
        cleaned = clean_snippet(raw)
        assert "\U0001d4aa\u2093" in cleaned
        assert "\u2124" in cleaned
        assert "\U0001d52d ⊆ R" in cleaned
        assert "x² → ∞" in cleaned
        assert "<b>" not in cleaned
        assert r"\mathbb" not in cleaned
        assert clean_latex(r"\frac{a}{b}") == "a/b"
        assert clean_latex(r"\frac{a+b}{c+d}") == "(a+b)/(c+d)"

    async def test_sympy_cas_sandbox_evaluations_and_adversarial_blocks(self) -> None:
        r1 = await evaluate_cas("factor x^4 - 1")
        assert "(x - 1)*(x + 1)*(x**2 + 1)" in r1.exact

        r2 = await evaluate_cas("2^100 mod 97")
        assert r2.exact == "16"

        r3 = await evaluate_cas("diff sin(x^2) x")
        assert "2*x*cos(x**2)" in r3.exact

        # Definite integral & multiple separate powers (no false-positive tower block)
        r4 = await evaluate_cas("integrate sin(x)^2/x^2 from 0 to oo")
        assert r4.exact == "pi/2"
        r5 = await evaluate_cas("integrate x^3 * exp(-x^2) dx")
        assert "exp(-x**2)" in r5.exact

        for hostile in (
            "10**(10**10)",
            "2^3^4",
            "2^999999",
            "__import__('os').system('id')",
            "eval('1+1')",
            "open('/etc/passwd')",
            "x" * 300,
        ):
            with self.assertRaises(CasError):
                validate_cas_input(hostile)

    def test_ref_parsers_tex_pdf_glyph_gate_knotinfo_etc_kerodon(self) -> None:
        # 1. arXiv .tar.gz TeX theorem extraction
        tex = (
            b"\\section{Foundations}\n"
            b"\\begin{theorem}[Main Theorem]\\label{thm:main}"
            b"\\index{almost ring}Let $(V, \\mathfrak{m})$ be a basic setup."
            b"\\end{theorem}"
        )
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            ti = tarfile.TarInfo("ch1.tex")
            ti.size = len(tex)
            tf.addfile(ti, io.BytesIO(tex))
        tex_units = parse_tex_tarball(
            buf.getvalue(),
            book_id="gabber_ramero",
            book_title="Gabber-Ramero",
            base_url="https://arxiv.org/abs/math/0409584",
            license_str="arXiv",
        )
        assert len(tex_units) == 1
        assert tex_units[0].title == "Main Theorem"
        assert "almost ring" in tex_units[0].defined_terms

        # 2. Clean PDF page segmentation with #page=N deep-links (incl. small-caps)
        pdf_units = parse_pdf_pages(
            [
                "Chapter 1\n\nTheorem 1.2 (Excision). For Z inside A, "
                "H_n(X-Z, A-Z) = H_n(X, A).",
                "Definition 2.1 (CW complex). A space built by attaching "
                "cells inductively.",
                "D EFINITION 4.22. A connected Shimura datum is a pair (G, X+).\n\n"
                "T HEOREM 5.2. Every Shimura variety admits a canonical model.",
            ],
            book_id="friedl",
            book_title="Friedl",
            pdf_url="https://example.org/friedl.pdf",
            license_str="public PDF",
        )
        assert len(pdf_units) == 4
        assert pdf_units[0].url == "https://example.org/friedl.pdf#page=1"
        assert pdf_units[1].url == "https://example.org/friedl.pdf#page=2"
        assert pdf_units[2].title == "Definition 4.22"
        assert pdf_units[3].title == "Theorem 5.2"

        # 3. Corrupt-glyph PDF rejected (>1% replacement/PUA chars)
        with self.assertRaises(ExtractionQualityError):
            parse_pdf_pages(
                ["Theorem 1.1: " + ("\ufffd" * 20) + " broken math font"],
                book_id="bad",
                book_title="Bad PDF",
                pdf_url="https://example.org/bad.pdf",
                license_str="none",
            )

        # 4. KnotInfo CSV (comma and pipe-delimited), ETC HTML, Kerodon HTML
        knots = parse_knotinfo_csv("name,crossing_number,three_genus\n3_1,3,1\n")
        assert len(knots) == 1 and knots[0].unit_number == "3_1"
        pipe_knots = parse_knotinfo_csv(
            "name|crossing_number|three_genus\nName|Crossing Number|Three Genus\n"
            "4_1|4|1\n"
        )
        assert len(pipe_knots) == 1 and pipe_knots[0].unit_number == "4_1"
        centers = parse_etc_html("<h3>X(13) = Fermat Point</h3><p>Isogonic center.</p>")
        assert len(centers) == 1 and centers[0].unit_number == "X(13)"
        k_unit = parse_kerodon_tag_html(
            "000E", "<title>Tag 000E</title><article>Kan complex definition.</article>"
        )
        assert k_unit is not None and k_unit.url == "https://kerodon.net/tag/000E"
        k_hits = parse_kerodon_search_html(
            '<a href="/tag/002N">Infinity Categories</a>'
        )
        assert k_hits == [("002N", "Infinity Categories")]

        # 5. nLab HTML parsers (MathML dedup, search, all_pages)
        n_parsed = parse_nlab_page_html(
            "Yoneda+lemma",
            '<title>Yoneda lemma in nLab</title><div id="revision">'
            '<h2 id="idea">Idea</h2><p>Morphisms from <math><semantics>'
            "<mrow><mi>y</mi></mrow>"
            '<annotation encoding="application/x-tex">y(c)</annotation>'
            "</semantics></math> represent evaluation.</p></div>",
        )
        assert n_parsed is not None
        assert n_parsed[0] == "Yoneda lemma"
        assert "y(c)" in n_parsed[1] and "yy(c)" not in n_parsed[1]
        assert parse_nlab_search_html(
            '<a href="/nlab/show/HomePage">Home Page</a>'
            '<a href="/nlab/show/topos">topos</a>'
        ) == [("topos", "topos")]
        assert parse_nlab_all_pages_html(
            '<a href="/nlab/show/Kan+extension">Kan extension</a>'
        ) == [("Kan+extension", "Kan extension")]

        # 6. Stacks HTML, ZooClasses JSON, pi-Base/Adjectives/1Lab tarballs
        st_parsed = parse_stacks_tag_html(
            "0051",
            "<title>Tag 0051 — Stacks</title><article>Definition 5.9.1: "
            "Noetherian ring.</article>",
        )
        assert st_parsed is not None and "Noetherian" in st_parsed[1]
        assert parse_stacks_search_html('<a href="/tag/0051">Definition 5.9.1</a>') == [
            ("0051", "Definition 5.9.1")
        ]

        cz = parse_czoo_json(
            '[{"name":"BQP","type":"Decision","desc":"Quantum poly time."}]'
        )
        assert len(cz) == 1 and cz[0][0] == "BQP"

        pb_buf = io.BytesIO()
        with tarfile.open(fileobj=pb_buf, mode="w:gz") as tf:
            for name, raw in (
                (
                    "data-main/properties/P000016.md",
                    b"---\nuid: P000016\nname: Compact\naliases:\n"
                    b"  - compact\n---\nEvery open cover has a finite subcover.",
                ),
                (
                    "data-main/spaces/S000001/README.md",
                    b"---\nuid: S000001\nname: Two-point discrete\n---\n"
                    b"Finite discrete space.",
                ),
                (
                    "data-main/spaces/S000001/properties/P000016.md",
                    b"---\nspace: S000001\nproperty: P000016\nvalue: true\n"
                    b"---\nFinite.",
                ),
            ):
                ti = tarfile.TarInfo(name)
                ti.size = len(raw)
                tf.addfile(ti, io.BytesIO(raw))
        pb_props, pb_spaces = parse_pibase_tarball(pb_buf.getvalue())
        assert len(pb_props) == 1 and len(pb_spaces) == 1
        assert pb_spaces[0][3] == {"P000016": 1}

        adj_buf = io.BytesIO()
        with tarfile.open(fileobj=adj_buf, mode="w:gz") as tf:
            raw = (
                b"type: morphism adjective\nname: affine\n"
                b'description: "Preimage of affine is affine."\n'
            )
            ti = tarfile.TarInfo("adj-main/adjectives/morphism/affine.yaml")
            ti.size = len(raw)
            tf.addfile(ti, io.BytesIO(raw))
        adj_items = parse_adjectives_tarball(adj_buf.getvalue())
        assert len(adj_items) == 1 and "affine" in adj_items[0][1]

        lab_buf = io.BytesIO()
        with tarfile.open(fileobj=lab_buf, mode="w:gz") as tf:
            raw = b"# Univalence\n\nEquivalent types are equal.\n```agda\nua : _\n```\n"
            ti = tarfile.TarInfo("1lab-main/src/Cat/Univalence.lagda.md")
            ti.size = len(raw)
            tf.addfile(ti, io.BytesIO(raw))
        lab_units = parse_1lab_tarball(lab_buf.getvalue())
        assert len(lab_units) == 1
        assert lab_units[0].url == "https://1lab.dev/Cat.Univalence.html"


class UniversalSearchBenchmarkAndResilienceTests(unittest.IsolatedAsyncioTestCase):
    def _make_engine(
        self,
        port: int,
        *,
        federated_timeout_s: float = 1.8,
    ) -> tuple[SearchStore, UniversalSearchEngine]:
        base = f"http://127.0.0.1:{port}"
        store = SearchStore(":memory:")
        http = SearchHttpClient(
            store,
            allowed_hosts=frozenset({"127.0.0.1"}),
            allow_private_ips_for_tests=True,
            base_urls={
                "wikipedia": base,
                "wiktionary": base,
                "freedict": base,
                "oeis": base,
                "lmfdb": base,
                "loogle": base,
                "arxiv": base,
                "zbmath": base,
                "wikidata": f"{base}/wd",
                "dlmf": f"{base}/dlmf",
                "groupnames": base,
                "urbandict": base,
                "stacks_dump": base,
                "rmzoo_dump": base,
                "isgci_dump": base,
                "kerodon": base,
                "mathoverflow": base,
                "mathse": base,
                "gabber_ramero_dump": base,
                "knotinfo_dump": base,
                "etc_dump": base,
                "nlab": base,
            },
        )
        return store, UniversalSearchEngine(
            store, http, federated_timeout_s=federated_timeout_s
        )

    async def test_60_query_golden_ir_benchmark_and_card_invariants(self) -> None:
        app = _build_mock_upstream_app()
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

        store, engine = self._make_engine(port)
        try:
            cases = [
                json.loads(line)
                for line in FIXTURE_PATH.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            assert len(cases) == 60

            route_ok = 0
            rr_sum = 0.0
            recall3_ok = 0
            tier_a_latencies_ms: list[float] = []

            for case in cases:
                q = str(case["query"])
                expected_route = str(case["expected_route"])
                allowed_sources = set(str(case["expected_source"]).split("|"))
                needle = str(case["must_contain"]).casefold()
                is_nsfw = bool(case.get("nsfw", False))

                parsed = classify_query(q)
                if parsed.modality == expected_route:
                    route_ok += 1

                t0 = time.monotonic()
                resp = await engine.search(q, is_nsfw_channel=is_nsfw)
                elapsed_ms = (time.monotonic() - t0) * 1000
                if expected_route in {
                    "pibase",
                    "stacks",
                    "adjectives",
                    "rmzoo",
                    "czoo",
                    "isgci",
                    "nlab",
                }:
                    tier_a_latencies_ms.append(elapsed_ms)

                # Verify MRR and Recall@3
                found_rank: int | None = None
                for idx, h in enumerate(resp.hits[:3], start=1):
                    blob = f"{h.title} {h.snippet}".casefold()
                    if h.source_id in allowed_sources and needle in blob:
                        found_rank = idx
                        break
                if found_rank is not None:
                    rr_sum += 1.0 / found_rank
                    recall3_ok += 1

                # Verify Discord card & formatting invariants
                card = build_search_card(resp)
                for page in card.pages:
                    assert 1 <= len(page) <= 3800
                    assert "<b>" not in page
                    assert r"\mathbb" not in page

            routing_acc = route_ok / len(cases)
            mrr = rr_sum / len(cases)
            recall3 = recall3_ok / len(cases)
            tier_a_latencies_ms.sort()
            tier_a_p95 = tier_a_latencies_ms[int(0.95 * (len(tier_a_latencies_ms) - 1))]

            assert routing_acc >= 0.95, f"Routing accuracy {routing_acc:.3f} < 0.95"
            assert mrr >= 0.85, f"MRR@1 {mrr:.3f} < 0.85"
            assert recall3 >= 0.95, f"Recall@3 {recall3:.3f} < 0.95"
            assert tier_a_p95 < 50.0, f"Tier A p95 {tier_a_p95:.1f}ms >= 50ms"

            # Differential 40-query subfield-gap benchmark (Kerodon, Friedl, GR, etc.)
            ref_cases = [
                json.loads(line)
                for line in REFS_FIXTURE_PATH.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            assert len(ref_cases) == 40
            ref_recall3 = 0
            for rc in ref_cases:
                resp = await engine.search(str(rc["query"]), is_nsfw_channel=False)
                exp_src = str(rc["expected_source"])
                needle = str(rc["must_contain"]).casefold()
                matched = False
                for h in resp.hits[:3]:
                    hay = f"{h.title} {h.snippet} {h.url} {h.source_label}".casefold()
                    if h.source_id == exp_src and needle in hay:
                        assert h.url.startswith(("http://", "https://"))
                        matched = True
                        break
                if matched:
                    ref_recall3 += 1
            ref_r3_score = ref_recall3 / len(ref_cases)
            assert ref_r3_score >= 0.90, f"Subfield Recall@3 {ref_r3_score:.3f} < 0.90"
        finally:
            await engine.close()
            store.close()
            await runner.cleanup()

    async def test_nsfw_gate_on_urbandict_strictly_blocks_sfw(self) -> None:
        counts: dict[str, int] = {}
        app = _build_mock_upstream_app(hit_counts=counts)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

        store, engine = self._make_engine(port)
        try:
            # Explicit !ud blocked in SFW channel with ZERO outbound UD HTTP requests
            with self.assertRaises(NSFWRequiredError):
                await engine.search("!ud cap", is_nsfw_channel=False)
            assert counts.get("urbandict", 0) == 0

            # Federated SFW query never queries or returns UD
            sfw_resp = await engine.search("cap", is_nsfw_channel=False)
            assert all(
                not h.is_nsfw and h.source_id != "urbandict" for h in sfw_resp.hits
            )
            assert counts.get("urbandict", 0) == 0

            # Explicit !ud allowed inside NSFW channel & picks high-ratio definition
            nsfw_resp = await engine.search("!ud cap", is_nsfw_channel=True)
            assert len(nsfw_resp.hits) == 1
            assert nsfw_resp.hits[0].is_nsfw is True
            assert "lie" in nsfw_resp.hits[0].snippet.lower()
            assert "Low quality" not in nsfw_resp.hits[0].snippet
        finally:
            await engine.close()
            store.close()
            await runner.cleanup()

    async def test_fault_injection_straggler_cutoff_circuit_breaker_and_cache(
        self,
    ) -> None:
        counts: dict[str, int] = {}
        app = _build_mock_upstream_app(
            hang_sources=frozenset({"wikidata", "wiktionary"}),
            fail_sources=frozenset({"zbmath"}),
            hit_counts=counts,
        )
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

        store, engine = self._make_engine(port, federated_timeout_s=0.4)
        try:
            # 1. Two upstreams hang 10s -> federated search still completes fast (<1.0s)
            t0 = time.monotonic()
            resp = await engine.search("ring", is_nsfw_channel=False)
            elapsed = time.monotonic() - t0
            assert elapsed < 1.2, f"Federated search hung ({elapsed:.2f}s)"
            assert resp.hits
            assert "wikidata" in resp.timed_out_sources

            # 2. HTTP cache hit: second Wikipedia lookup issues 0 new network calls
            wiki_before = counts.get("wikipedia", 0)
            resp2 = await engine.search("!w capybara", is_nsfw_channel=False)
            assert resp2.hits and not resp2.hits[0].cached
            wiki_after_first = counts["wikipedia"]
            assert wiki_after_first > wiki_before
            resp3 = await engine.search("!w capybara", is_nsfw_channel=False)
            assert resp3.hits and resp3.hits[0].cached is True
            assert counts["wikipedia"] == wiki_after_first

            # 3. Circuit breaker opens after 3 consecutive HTTP 503 failures
            for _ in range(3):
                await engine.search("!zb noetherian", is_nsfw_channel=False)
            assert engine.http.breakers.is_open("zbmath") is True
            zb_calls_before = counts["zbmath"]
            await engine.search("!zb another", is_nsfw_channel=False)
            assert counts["zbmath"] == zb_calls_before  # skipped while open!
        finally:
            await engine.close()
            store.close()
            await runner.cleanup()

    async def test_tier_a_bulk_dump_syncers_and_bot_wiring(self) -> None:
        app = _build_mock_upstream_app()
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

        store, engine = self._make_engine(port)
        try:
            n_stacks, _ = await engine.sync_source("stacks")
            assert n_stacks == 2
            assert store.lookup_exact_external_id("stacks", "0042") is not None

            n_rm, _ = await engine.sync_source("rmzoo")
            assert n_rm >= 2

            n_isgci, _ = await engine.sync_source("isgci")
            assert n_isgci == 1

            n_oeis, _ = await engine.sync_source("oeis")
            assert n_oeis == 1
            assert store.lookup_oeis_sequence("0,1,4,9,16")[0][0] == "A000290"

            n_gr, _ = await engine.sync_source("gabber_ramero")
            assert n_gr == 1
            n_kn, _ = await engine.sync_source("knotinfo")
            assert n_kn == 1
            n_etc, _ = await engine.sync_source("etc")
            assert n_etc == 1

            # nLab live show (not in starter seed), MathML dedup, search fallback & sync
            nl_direct = await engine.search("!nlab Yoneda lemma", is_nsfw_channel=False)
            assert nl_direct.hits and nl_direct.hits[0].source_id == "nlab"
            assert "y(c)" in nl_direct.hits[0].snippet
            assert "y(c)y(c)" not in nl_direct.hits[0].snippet
            assert "sidebar junk" not in nl_direct.hits[0].snippet

            nl_fallback = await engine.search(
                "!nlab adjointness", is_nsfw_channel=False
            )
            assert nl_fallback.hits and "adjoint functor" in nl_fallback.hits[0].title

            n_nlab, _ = await engine.sync_source("nlab")
            assert n_nlab == 2
            # Local stub from all_pages gets enriched with live Idea paragraph
            nl_enriched = await engine.search(
                "!nlab adjoint functor", is_nsfw_channel=False
            )
            assert nl_enriched.hits
            assert "natural hom-set bijections" in nl_enriched.hits[0].snippet

            # Milne Shimura Varieties lookup works directly & in federated search
            milne_sh = await engine.search("!milne Shimura", is_nsfw_channel=False)
            assert milne_sh.hits and "svi.pdf" in milne_sh.hits[0].url
            fed_sh = await engine.search("Shimura variety", is_nsfw_channel=False)
            assert any(
                h.source_id == "milne" and "svi.pdf" in h.url for h in fed_sh.hits
            )
        finally:
            await engine.close()
            store.close()
            await runner.cleanup()

        # Verify FriendBot registers ?s and /s cleanly
        with tempfile.TemporaryDirectory() as tmp:
            bot_store = Store(Path(tmp) / "bot.db")
            bot = FriendBot(bot_store)
            await bot.setup_hook()
            try:
                assert "s" in {c.name for c in bot.commands}
                assert "s" in {c.name for c in bot.tree.get_commands()}
                assert isinstance(bot.search, Search)
                ch = SimpleNamespace(is_nsfw=lambda: False)
                blocked_card = await bot.search.run_search_card("!ud test", channel=ch)
                assert "NSFW" in blocked_card.pages[0]
            finally:
                await bot.close()

    def test_circuit_breaker_recovery_window(self) -> None:
        now = [100.0]
        cb = CircuitBreakerRegistry(clock=lambda: now[0])
        for _ in range(3):
            cb.record_failure("test", "503")
        assert cb.is_open("test") is True
        now[0] += 121.0
        assert cb.is_open("test") is False

    def test_rich_previews_script_strip_yaml_blocks_and_write_through_cache(
        self,
    ) -> None:
        # 1. strip_html strips <script>/<style> (no MathJax config leaks)
        cleaned = strip_html(
            "<script>MathJax.Hub.Config({tex2jax: {}});</script>"
            "<style>.nav{display:none}</style>"
            "<article><p>Definition 1. A flat morphism.</p></article>"
        )
        assert "MathJax" not in cleaned
        assert "display:none" not in cleaned
        assert "Definition 1. A flat morphism." in cleaned

        # 2. Adjectives YAML multi-line block scalar (`description: |`)
        adj_buf = io.BytesIO()
        with tarfile.open(fileobj=adj_buf, mode="w:gz") as tf:
            yaml_body = (
                b"name: smooth\n"
                b"type: morphism\n"
                b"description: |\n"
                b"  A morphism is smooth if it is flat and\n"
                b"  locally of finite presentation with regular fibers.\n"
            )
            ti = tarfile.TarInfo("data-main/adjectives/morphism/smooth.yaml")
            ti.size = len(yaml_body)
            tf.addfile(ti, io.BytesIO(yaml_body))
        adj_items = parse_adjectives_tarball(adj_buf.getvalue())
        assert len(adj_items) == 1
        assert adj_items[0][2] != "|"
        assert "locally of finite presentation" in adj_items[0][2]

        # 3. Kerodon search prefers titled links over numeric section breadcrumbs
        k_pairs = parse_kerodon_search_html(
            '<a href="/tag/0001">1</a>'
            '<a href="/tag/0508">1.2</a>'
            '<a href="/tag/000E">Kan Complexes</a>'
        )
        assert k_pairs[0] == ("000E", "Kan Complexes")

        # 4. Write-through enrichment persists across stub re-syncs
        store = SearchStore(":memory:")
        try:
            stub = IndexedDoc(
                doc_id="nlab:topos",
                source_id="nlab",
                external_id="topos",
                title="topos (nLab)",
                summary="nLab page: topos.",
                url="https://ncatlab.org/nlab/show/topos",
                tags_text="topos nlab",
                license="nLab",
            )
            store.replace_source_docs("nlab", [stub], detail="all_pages")
            assert store.update_doc_summary(
                "nlab",
                "topos",
                "A topos is a category behaving like sheaves on a space.",
                title="topos (nLab)",
            )
            # Re-sync with stub preserves the enriched definition
            store.replace_source_docs("nlab", [stub], detail="all_pages")
            found = store.search_local("topos", source_id="nlab", limit=1)
            assert found and "behaving like sheaves" in found[0][0].summary
        finally:
            store.close()

    def test_math_ast_torture_suite_and_typst_png_render(self) -> None:
        # 1. Stacks 002L & 00LY: \mathcal{I}, F_\bullet
        s1 = render_tex_unicode(
            r"Suppose $M : \mathcal{I} \to \mathcal{C}$ and "
            r"$F_\bullet$ is a resolution."
        )
        assert "ℐ → 𝒞" in s1 and "mathcal" not in s1
        assert "F_•" in s1 and "bullet" not in s1

        # 2. pi-Base: \{x\}, \langle, \rangle, \setminus, \mathbb{N}
        s2 = render_tex_unicode(
            r"$\Delta = \{\langle x, x \rangle : x \in X\}$ and "
            r"$X \setminus \{p\}$ with $2\mathbb{N} = \{2n : n \in \mathbb{N}\}$"
        )
        assert "⟨x, x⟩" in s2 and "{p}" in s2 and "∖" in s2 and "2ℕ" in s2
        assert "\\" not in s2 and "langle" not in s2 and "mathbb" not in s2

        # 3. Napkin / Gabber-Ramero: \left NEVER collides with \le (`≤ft`)
        s3 = render_tex_unicode(
            r"$\left(\frac{L/K}{\bullet}\right) : I_K \surjto \operatorname{Gal}(L/K)$ "
            r"for $\QQ \subseteq \CC$"
        )
        assert "≤ft" not in s3 and "↠" in s3 and "ℚ ⊆ ℂ" in s3 and "Gal" in s3

        # 4. Open Logic: \ollabel stripped, \lexists NEVER becomes `≤xists`
        s4 = render_tex_unicode(
            r"\ollabel{thm:compactness} $\lforall[y][(Y(y) \lif \lexists[x][R(x,y)])]$"
        )
        assert "ollabel" not in s4 and "≤xists" not in s4
        assert "∀y" in s4 and "∃x" in s4 and "→" in s4

        # 5. HoTT macros & \cref stripped cleanly
        s5 = render_tex_unicode(
            r"$\uset$ is a category with $\langle \blank, \blank \rangle$; "
            r"see \cref{sec:sip}."
        )
        assert "Set" in s5 and "⟨–, –⟩" in s5 and "cref" not in s5

        # 6. HTML <sup> lowering before tag strip (GroupNames 2^3·3 never 23·3)
        s6 = clean_snippet("order 24 = 2<sup>3</sup>&middot;3 and &pi;<sub>0</sub>(S)")
        assert "2³" in s6 and "23" not in s6 and "π₀(S)" in s6

        # 7. zbMATH escaped \\(L\\) & all-or-nothing scripts + Markdown `_` escape
        s7 = render_tex_unicode(
            r"Langlands \\(L\\)-functions with $x^{2n+1}$ and $f_q + g_y$"
        )
        assert "L-functions" in s7 and "x²ⁿ⁺¹" in s7
        assert r"f\_q + g\_y" in s7  # escaped so Discord won't italicize

        # 8. 2D complexity detection & Typst AST emission
        assert not needs_typst_render(r"$f : X \to Y$")
        assert needs_typst_render(r"\int_0^\infty \frac{1}{1+x^4}\,dx")
        assert needs_typst_render(r"\begin{pmatrix} a & b \\ c & d \end{pmatrix}")
        t_int = tex_to_typst_math(
            r"\int_0^\infty \frac{1}{1+x^4}\,dx = \frac{\sqrt{2}\pi}{4}"
        )
        assert "integral" in t_int and "infinity" in t_int and "sqrt(2)" in t_int

        # 9. Live sandboxed Typst PNG compilation + SHA-256 disk cache
        async def _verify_typst() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                cache = Path(tmp) / "math_cache"
                t0 = time.monotonic()
                png = await render_typst_png(
                    [r"\int_0^\infty \frac{1}{1+x^4}\,dx = \frac{\sqrt{2}\pi}{4}"],
                    cache_dir=cache,
                )
                dt_cold = time.monotonic() - t0
                assert png is not None
                assert png.startswith(b"\x89PNG\r\n\x1a\n")
                assert len(png) > 1000
                assert dt_cold < 5.0
                # Second call must hit SHA-256 disk cache
                t1 = time.monotonic()
                png2 = await render_typst_png(
                    [r"\int_0^\infty \frac{1}{1+x^4}\,dx = \frac{\sqrt{2}\pi}{4}"],
                    cache_dir=cache,
                )
                dt_warm = time.monotonic() - t1
                assert png2 == png and dt_warm < 0.1

        asyncio.run(_verify_typst())

    def test_math_themes_apca_sandbox_layout_bounds_and_studio(self) -> None:
        # 1. Every theme must pass strict APCA perceptual contrast thresholds
        for key, th in MATH_THEMES.items():
            lc_ink = abs(apca_contrast(th.ink, th.bg))
            lc_muted = abs(apca_contrast(th.muted, th.bg))
            assert lc_ink >= 75.0, f"{key} ink APCA {lc_ink:.1f} < 75"
            assert lc_muted >= 55.0, f"{key} muted APCA {lc_muted:.1f} < 55"

        # 2. Adversarial Typst inputs blocked before compilation
        for bad in (
            '#read("/etc/passwd")',
            '#import "@preview/cetz:0.2.0": *',
            '#image("secret.png")',
            "#while true { [a] }",
            "x" * 70_000,
        ):
            with self.assertRaises(MathRenderError):
                validate_render_input(bad)

        # 3. Inline style flag parsing + alias resolution
        t, m, f, expr = parse_style_flags(r"-t ef --math fira -f garamond x^2 + y^2")
        assert (t, m, f) == ("ef", "fira", "garamond")
        assert expr == "x^2 + y^2"
        st = resolve_math_style(theme=t, math_font=m, text_font=f)
        assert st.theme.key == "everforest"
        assert st.math_font.key == "fira"
        assert st.text_font.key == "garamond"

        # 4. Per-user preference persistence + live themed PNG layout bounds
        async def _verify_render_and_studio() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                store = SearchStore(Path(tmp) / "search.db")
                cache = Path(tmp) / "math_cache"
                try:
                    store.set_user_math_style(
                        42, theme="nord", math_font="fira", text_font="inter"
                    )
                    assert store.get_user_math_style(42) == ("nord", "fira", "inter")

                    # Check tiny, wide, matrix, prose, and native Typst bounds
                    cases = [
                        ("latex", r"x^2 + 1", "nord", "fira", "inter"),
                        (
                            "latex",
                            r"x^{12}-1 = (x-1)(x+1)(x^2+1)"
                            r"(x^2-x+1)(x^2+x+1)(x^4-x^2+1)",
                            "tokyo-night",
                            "plex",
                            "plex",
                        ),
                        (
                            "latex",
                            r"\begin{pmatrix} a & b \\ c & d \end{pmatrix}",
                            "everforest",
                            "libertinus",
                            "libertinus",
                        ),
                        (
                            "typst",
                            r"sum_(n=1)^oo 1/n^2 = pi^2/6",
                            "paper",
                            "stix",
                            "garamond",
                        ),
                    ]
                    for mode, src, tk, mk, fk in cases:
                        style = resolve_math_style(theme=tk, math_font=mk, text_font=fk)
                        png = await render_user_math_png(
                            src, mode=mode, style=style, cache_dir=cache
                        )
                        assert png.startswith(b"\x89PNG\r\n\x1a\n")
                        w, h = struct.unpack(">II", png[16:24])
                        assert 240 <= w <= 1700, f"Unexpected width {w} for {src}"
                        assert h >= 100
                        # Deterministic cache hit
                        png2 = await render_user_math_png(
                            src, mode=mode, style=style, cache_dir=cache
                        )
                        assert png2 == png

                    # Verify every bundled math font compiles cleanly
                    for mf_key in MATH_FONTS:
                        style = resolve_math_style(theme="catppuccin", math_font=mf_key)
                        png = await render_user_math_png(
                            r"\int_0^1 x^2\,dx = \frac{1}{3}",
                            mode="latex",
                            style=style,
                            cache_dir=cache,
                        )
                        assert png.startswith(b"\x89PNG\r\n\x1a\n")
                finally:
                    store.close()

            # Verify ?tex, ?typst, /tex, /typst and Studio card wiring
            with tempfile.TemporaryDirectory() as tmp:
                bot_store = Store(Path(tmp) / "bot.db")
                bot = FriendBot(bot_store)
                await bot.setup_hook()
                try:
                    cmd_names = {c.name for c in bot.commands}
                    slash_names = {c.name for c in bot.tree.get_commands()}
                    assert {"tex", "typst"} <= cmd_names
                    assert {"tex", "typst"} <= slash_names
                    assert isinstance(bot.search, Search)
                    studio = await bot.search.run_math_render_card(
                        "style", mode="latex", user_id=99
                    )
                    assert isinstance(studio, MathStyleStudio)
                    assert studio.make_initial_file() is not None
                    rendered = await bot.search.run_math_render_card(
                        r"-t nord $\pi^2 / 6$", mode="latex", user_id=99
                    )
                    assert isinstance(rendered, MathRenderCard)
                    assert rendered.style.theme.key == "nord"
                    assert rendered.make_initial_file() is not None
                finally:
                    await bot.close()

        asyncio.run(_verify_render_and_studio())

    def test_dual_engine_mitex_xelatex_fletcher_exploits_and_macros(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                cache = Path(tmp) / "math_cache"
                nord = resolve_math_style(theme="nord", math_font="stix")

                # 1. Fast MiTeX WASM path (text mode prose + display math)
                r_mi = await render_math_pipeline(
                    r"Adjointness holds: "
                    r"$$\operatorname{Hom}_A(M \otimes_B N, P) \xrightarrow{\sim} "
                    r"\operatorname{Hom}_B(M, \operatorname{Hom}_A(N, P))$$",
                    mode="latex",
                    style=nord,
                    cache_dir=cache,
                )
                assert r_mi.engine == "Typst · MiTeX"
                assert len(r_mi.pages) == 1
                assert r_mi.pages[0].startswith(b"\x89PNG\r\n\x1a\n")

                # 2. Full XeLaTeX path: real tikz-cd commutative diagram
                r_cd = await render_math_pipeline(
                    r"\[\begin{tikzcd}"
                    "\n"
                    r'A \arrow[r, "f"] \arrow[d, "g"'
                    "'"
                    r'] & B \arrow[d, "h"] \\'
                    "\n"
                    r'C \arrow[r, "k"'
                    "'"
                    r"] & D"
                    "\n"
                    r"\end{tikzcd}\]",
                    mode="latex",
                    style=nord,
                    cache_dir=cache,
                )
                assert r_cd.engine == "XeLaTeX"
                assert len(r_cd.pages) == 1
                assert r_cd.pages[0].startswith(b"\x89PNG\r\n\x1a\n")

                # 3. Full XeLaTeX path: ebproof proof tree + \cancel
                r_pf = await render_math_pipeline(
                    r"\begin{prooftree}"
                    "\n"
                    r"\hypo{\Gamma \vdash A} \hypo{\Gamma \vdash B}"
                    "\n"
                    r"\infer2[\wedge I]{\Gamma \vdash A \wedge B}"
                    "\n"
                    r"\end{prooftree}",
                    mode="latex",
                    style=resolve_math_style(theme="everforest"),
                    cache_dir=cache,
                )
                assert r_pf.engine == "XeLaTeX"
                assert r_pf.pages[0].startswith(b"\x89PNG\r\n\x1a\n")

                # 4. Native Typst offline fletcher diagram & curryst proof tree
                r_fl = await render_math_pipeline(
                    '#import "@preview/fletcher:0.5.8": diagram, node, edge\n'
                    "#diagram(node((0,0), $A$), node((1,0), $B$), "
                    'edge((0,0), (1,0), "->", $f$))',
                    mode="typst",
                    style=nord,
                    cache_dir=cache,
                )
                assert r_fl.engine == "Typst"
                assert r_fl.pages[0].startswith(b"\x89PNG\r\n\x1a\n")

                r_cu = await render_math_pipeline(
                    '#import "@preview/curryst:0.6.0": prooftree, rule\n'
                    "#prooftree(rule($Gamma tack.r A$, $Gamma tack.r B$, "
                    "$Gamma tack.r A and B$))",
                    mode="typst",
                    style=nord,
                    cache_dir=cache,
                )
                assert r_cu.engine == "Typst"
                assert r_cu.pages[0].startswith(b"\x89PNG\r\n\x1a\n")

                # 5. Adversarial exploit suite (TeX & Typst) — 0 leaks, clean rejection
                for bad_mode, bad_src in (
                    ("latex", r"\input{/etc/passwd}"),
                    ("latex", r"\write18{id}"),
                    ("latex", r"\csname input\endcsname{/etc/passwd}"),
                    ("latex", r"\directlua{os.execute('id')}"),
                    ("typst", '#read("/etc/passwd")'),
                    ("typst", '#eval("re" + "ad(\\"/etc/passwd\\")")'),
                    ("typst", '#import "@preview/unknown-evil:0.1.0": *'),
                    ("typst", "#let f(x) = f(x)\n#f(1)"),
                    ("typst", "#box(height: 50000pt)[x]"),
                ):
                    with self.assertRaises(MathRenderError) as cm:
                        await render_math_pipeline(bad_src, mode=bad_mode, style=nord)
                    assert "root:" not in str(cm.exception)

                # 6. Preamble-offset error diagnostic points to user line, not wrapper
                with self.assertRaises(MathRenderError) as err_ctx:
                    await render_math_pipeline(
                        "$x + 1$\n#unknown_sym_xyz",
                        mode="typst",
                        style=nord,
                    )
                assert "line 2" in str(err_ctx.exception)

                # 7. Per-user macro validation, persistence, and expansion
                canon, exp = validate_macro("R", r"\mathbb{R}")
                assert (canon, exp) == (r"\R", r"\mathbb{R}")
                with self.assertRaises(MathRenderError):
                    validate_macro(r"\R", r"\R + 1")
                st = SearchStore(Path(tmp) / "m.db")
                try:
                    st.set_user_macro(7, r"\R", r"\mathbb{R}")
                    macros = st.list_user_macros(7)
                    assert macros == {r"\R": r"\mathbb{R}"}
                    r_mac = await render_math_pipeline(
                        r"Let $f : \R \to \R$ be continuous.",
                        mode="latex",
                        style=nord,
                        macros=macros,
                        cache_dir=cache,
                    )
                    assert r_mac.pages[0].startswith(b"\x89PNG\r\n\x1a\n")
                finally:
                    st.close()

        asyncio.run(_run())

    def test_text_mode_long_docs_zero_approval_preambles_and_bare_png(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                cache = Path(tmp) / "math_cache"
                nord = resolve_math_style(theme="nord", math_font="stix")

                # 1. Text mode by default (prose + $...$)
                r_txt = await render_math_pipeline(
                    r"Let $f : X \to Y$ be a smooth morphism of schemes.",
                    mode="latex",
                    style=nord,
                    cache_dir=cache,
                )
                assert r_txt.pages[0].startswith(b"\x89PNG\r\n\x1a\n")

                # 2. Zero-approval preamble validator + dry-run verification
                good_pre = (
                    "\\usepackage{amsmath,amssymb}\n"
                    "\\newcommand{\\cO}{\\mathcal{O}}\n"
                    "\\DeclareMathOperator{\\Pic}{Pic}\n"
                )
                clean_pre = await validate_and_dryrun_preamble(
                    good_pre, mode="latex", style=nord
                )
                assert "\\newcommand{\\cO}" in clean_pre
                assert "\\DeclareMathOperator{\\Pic}{Pic}" in clean_pre

                # Hostile & broken preambles rejected cleanly before saving
                for bad_pre in (
                    r"\input{/etc/passwd}",
                    r"\usepackage{shellesc}",
                    r"\def\a{\a\a}",
                    r"\newcommand{\broken}{\unclosed",
                ):
                    with self.assertRaises(MathRenderError):
                        validate_user_preamble(bad_pre, mode="latex")

                # 3. Full \documentclass + multi-page long LaTeX proof -> >= 2 PNGs
                para = (
                    "\\begin{theorem}\n"
                    "Let $X$ be a smooth projective curve over $\\Q$ with structure "
                    "sheaf $\\cO_X$. Then $\\Pic^0(X)$ is an abelian variety.\n"
                    "\\end{theorem}\n"
                    "\\begin{proof}\n"
                    "Consider the exact sequence of sheaves on $X$ and apply "
                    "cohomology to obtain $H^1(X, \\cO_X)$ as the tangent space.\n"
                    "\\end{proof}\n\n"
                )
                long_doc = (
                    "\\documentclass{article}\n"
                    "\\usepackage{amsmath,amsthm}\n"
                    "\\newcommand{\\cO}{\\mathcal{O}}\n"
                    "\\DeclareMathOperator{\\Pic}{Pic}\n"
                    "\\begin{document}\n"
                    "\\section{Jacobians}\n" + (para * 9) + "\\end{document}\n"
                )
                r_long = await render_math_pipeline(
                    long_doc, mode="latex", style=nord, cache_dir=cache
                )
                assert r_long.engine == "XeLaTeX"
                assert len(r_long.pages) >= 2
                for pg in r_long.pages:
                    w, h = struct.unpack(">II", pg[16:24])
                    assert 600 <= w <= 2200 and 600 <= h <= 2600

                # 4. Bare PNG output (zero card, zero buttons, zero text)
                bot_store = Store(Path(tmp) / "bot.db")
                bot = FriendBot(bot_store)
                await bot.setup_hook()
                try:
                    assert isinstance(bot.search, Search)
                    out = await bot.search.run_math_render(
                        r"By Euler's identity, $e^{i\pi} + 1 = 0$.",
                        mode="latex",
                        user_id=123,
                    )
                    assert out.card is None
                    assert out.error is None
                    assert len(out.png_pages) == 1
                    assert len(out.make_files()) == 1
                finally:
                    await bot.close()

        asyncio.run(_run())

    def test_xelatex_all_bundled_fonts_and_package_error_formatting(self) -> None:
        # 1. Package error formatting keeps (fontspec) detail and stderr fallback
        sample_log = (
            "! Package fontspec Error: \n"
            '(fontspec)                The font "Missing Font" cannot be found;\n'
            "(fontspec)                this may be but usually is not a fontspec bug.\n"
            "l.7 \\setmathfont\n"
            "                {Missing Math}\n"
        )
        formatted = format_latex_error(sample_log, "Let $x = 1$.", 40)
        assert 'The font "Missing Font" cannot be found' in formatted
        assert "Package fontspec Error:" in formatted

        stderr_fmt = format_latex_error(
            "Error 256 (driver return code) generating output;\n",
            "Let $x = 1$.",
            40,
            stderr="xdvipdfmx:fatal: Invalid font: -1 (0)\n",
        )
        assert "xdvipdfmx:fatal: Invalid font" in stderr_fmt

        # 2. Every bundled text & math font compiles cleanly through XeLaTeX
        async def _run() -> None:
            math_keys = list(MATH_FONTS)
            text_keys = list(TEXT_FONTS)
            preamble = (
                "\\newcommand{\\et}{\\mathrm{\\acute{e}t}}\n"
                "\\DeclareMathOperator{\\Frob}{Frob}"
            )
            body = (
                r"Let $p = 10000019$. How many integers $k \in \{1,\dots,p\}$ "
                r"are there for which $x^3 - kx + 1$ is divisible by $p$?"
            )
            with tempfile.TemporaryDirectory() as tmp:
                cache = Path(tmp) / "math_cache"
                pairs = [
                    (text_keys[i], math_keys[i % len(math_keys)])
                    for i in range(len(text_keys))
                ]
                if ("newcm", "newcm") not in pairs:
                    pairs.insert(0, ("newcm", "newcm"))
                for tf_key, mf_key in pairs:
                    st = resolve_math_style(
                        theme="catppuccin", math_font=mf_key, text_font=tf_key
                    )
                    res = await render_math_pipeline(
                        body,
                        mode="latex",
                        style=st,
                        user_preamble=preamble,
                        cache_dir=cache,
                    )
                    assert res.engine == "XeLaTeX", (tf_key, mf_key, res.engine)
                    assert len(res.pages) == 1
                    assert res.pages[0].startswith(b"\x89PNG\r\n\x1a\n")

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
