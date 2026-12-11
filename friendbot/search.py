"""Free universal search cog (?s / /s) with tabbed source switcher & local CAS."""

from __future__ import annotations

import contextlib
import io
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, override

import discord
from discord.ext import commands

from friendbot import ui
from friendbot.clips import is_channel_nsfw
from friendbot.limits import can_post
from friendbot.search_math import needs_typst_render, render_typst_png
from friendbot.search_sources import (
    ALL_SYNC_SOURCES,
    NSFWRequiredError,
    SearchError,
    SearchHit,
    SearchHttpClient,
    SearchResponse,
    UniversalSearchEngine,
)
from friendbot.search_store import SearchStore
from friendbot.search_text import BANG_ALIASES, SOURCE_LABELS
from friendbot.storage import Store

log = logging.getLogger(__name__)

MAX_PAGE_CHARS = 3600

SEARCH_SOURCE_CHOICES: tuple[tuple[str, str], ...] = (
    ("Auto (smart routing)", ""),
    ("SymPy CAS (symbolic math)", "cas"),
    ("OEIS (integer sequences)", "oeis"),
    ("LMFDB (elliptic curves / number fields)", "lmfdb"),
    ("π-Base (topological spaces)", "pibase"),
    ("Stacks Project (algebraic geometry)", "stacks"),
    ("Kerodon (Lurie, ∞-categories)", "kerodon"),
    ("Adjectives Project (scheme morphisms)", "adjectives"),
    ("Computability / RM Zoo", "rmzoo"),
    ("Complexity Zoo", "czoo"),
    ("ISGCI (graph classes)", "isgci"),
    ("nLab (category theory)", "nlab"),
    ("KnotInfo (knots & invariants)", "knotinfo"),
    ("Triangle Centers (ETC X(n))", "etc"),
    ("Math Reference Books (Friedl, GR, Hatcher, Vakil...)", "refs"),
    ("Loogle (Lean 4 / Mathlib4)", "loogle"),
    ("arXiv (preprints)", "arxiv"),
    ("zbMATH Open (math reviews)", "zbmath"),
    ("MathOverflow", "mathoverflow"),
    ("Math StackExchange", "mathse"),
    ("NIST DLMF (special functions)", "dlmf"),
    ("GroupNames (finite groups)", "groupnames"),
    ("Wikipedia", "wikipedia"),
    ("Wiktionary (free dictionary)", "wiktionary"),
    ("Urban Dictionary (NSFW channels only)", "urbandict"),
)


def default_search_db_path(store_path: Path | None) -> Path | str:
    override = os.environ.get("DISCORD_BOT_SEARCH_DB", "").strip()
    if override:
        return Path(override).expanduser()
    if store_path is not None:
        return store_path.parent / "search.db"
    return ":memory:"


def format_hit_page(
    hit: SearchHit,
    response: SearchResponse,
    *,
    index: int,
    total: int,
) -> str:
    header = f"🔍 **{hit.source_label}** · **{hit.title}**"
    if hit.url:
        header = f"🔍 **{hit.source_label}** · **[{hit.title}]({hit.url})**"

    meta_parts = [hit.attribution]
    if hit.cached:
        meta_parts.append(f"{hit.latency_ms}ms · cached/local")
    else:
        meta_parts.append(f"{hit.latency_ms}ms")
    if total > 1:
        meta_parts.append(f"result {index + 1}/{total}")
    if response.timed_out_sources:
        meta_parts.append("slow/skipped: " + ", ".join(response.timed_out_sources[:3]))

    footer = f"-# {' · '.join(meta_parts)}"
    body_budget = max(200, MAX_PAGE_CHARS - len(header) - len(footer) - 8)
    snippet = hit.snippet.strip()
    if len(snippet) > body_budget:
        snippet = snippet[: body_budget - 1].rstrip() + "…"
    return f"{header}\n\n{snippet}\n\n{footer}"


class RenderMathButton(discord.ui.Button["ui.Card"]):
    def __init__(self) -> None:
        super().__init__(label="📐 Render Math", style=ui.SECONDARY)

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        if isinstance(self.view, SearchCard):
            await self.view.render_current_math(interaction)


class SearchCard(ui.Card):
    """Search card with optional Tier-2 Typst PNG math rendering & on-demand button."""

    def __init__(
        self,
        pages: Sequence[str],
        colour: int,
        *,
        topics: Sequence[str] = (),
        page_math: Sequence[Sequence[str]] = (),
        cache_dir: Path | None = None,
        initial_png: bytes | None = None,
    ) -> None:
        self.page_math: list[list[str]] = [list(m) for m in page_math]
        self.cache_dir: Path | None = cache_dir
        self.initial_png: bytes | None = initial_png
        self._rendered_pages: dict[int, bytes] = (
            {0: initial_png} if initial_png is not None else {}
        )
        super().__init__(
            pages,
            colour,
            topics=topics,
            image="math.png" if initial_png is not None else "",
        )
        if any(self.page_math) and self.timeout is None:
            self.timeout = ui.TIMEOUT

    def make_initial_file(self) -> discord.File | None:
        if self.initial_png is None:
            return None
        return discord.File(io.BytesIO(self.initial_png), filename="math.png")

    @override
    def rows(self) -> list[discord.ui.ActionRow[ui.Card]]:
        rows = super().rows()
        if self.closed:
            return rows
        has_math = self.page < len(self.page_math) and bool(self.page_math[self.page])
        if has_math and not self.image:
            rows.append(discord.ui.ActionRow(RenderMathButton()))
        return rows

    @override
    async def turn(self, interaction: discord.Interaction, page: int) -> None:
        if not can_post(interaction.channel):
            return
        self.page = max(0, min(page, len(self.pages) - 1))
        cached_png = self._rendered_pages.get(self.page)
        self.image = "math.png" if cached_png is not None else ""
        self.build()
        files = (
            [discord.File(io.BytesIO(cached_png), filename="math.png")]
            if cached_png is not None
            else []
        )
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.edit_message(
                view=self, attachments=files, allowed_mentions=ui.NONE
            )

    async def render_current_math(self, interaction: discord.Interaction) -> None:
        if not can_post(interaction.channel):
            return
        if self.page >= len(self.page_math) or not self.page_math[self.page]:
            return
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.defer()
        png = self._rendered_pages.get(self.page)
        if png is None:
            png = await render_typst_png(
                self.page_math[self.page], cache_dir=self.cache_dir
            )
        if png is None:
            return
        self._rendered_pages[self.page] = png
        self.image = "math.png"
        self.build()
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.edit_original_response(
                view=self,
                attachments=[discord.File(io.BytesIO(png), filename="math.png")],
                allowed_mentions=ui.NONE,
            )


def _extract_hit_formulas(hit: SearchHit) -> list[str]:
    if not hit.raw_math:
        return []
    return [ln.strip() for ln in hit.raw_math.splitlines() if ln.strip()][:3]


def _should_auto_render_hit(hit: SearchHit) -> bool:
    if not hit.raw_math:
        return False
    if hit.source_id == "cas":
        return any(
            tok in hit.raw_math
            for tok in ("\\frac", "\\int", "\\sum", "\\sqrt", "\\lim", "\\begin{", "^")
        )
    return needs_typst_render(hit.raw_math)


def build_search_card(
    response: SearchResponse,
    *,
    cache_dir: Path | None = None,
    initial_png: bytes | None = None,
) -> ui.Card:
    if response.notice and not response.hits:
        return ui.card(f"🔍 {response.notice}", ui.ART)
    if not response.hits:
        msg = (
            f"🔍 No free results found for `{response.parsed.query}`.\n"
            "-# Try a bang like `!w`, `!dict`, `!oeis`, `!pi`, `!stacks`, "
            "`!nlab`, `!loogle`, `!arxiv`, `!zb`, or `!cas`."
        )
        return ui.card(msg, ui.ART)

    pages: list[str] = []
    topics: list[str] = []
    page_math: list[list[str]] = []
    total = len(response.hits)
    for idx, hit in enumerate(response.hits):
        pages.append(format_hit_page(hit, response, index=idx, total=total))
        label = f"{hit.source_label}: {hit.title}"
        topics.append(label[:95])
        page_math.append(_extract_hit_formulas(hit))

    return SearchCard(
        pages,
        ui.ART,
        topics=topics if len(pages) > 1 else (),
        page_math=page_math,
        cache_dir=cache_dir,
        initial_png=initial_png,
    )


def build_sources_card(engine: UniversalSearchEngine) -> ui.Card:
    statuses = {s.source_id: s for s in engine.store.list_sync_statuses()}
    breakers = engine.http.breakers.snapshot()
    tier_a_lines = [
        "**Tier A — Local SQLite FTS5 & Offline CAS (< 50 ms, 100% free)**",
        "• `!cas` / `!calc` — Local sandboxed **SymPy CAS** *(replaces Wolfram|Alpha)*",
    ]
    for sid, bang in (
        ("oeis", "!oeis"),
        ("pibase", "!pi"),
        ("stacks", "!stacks"),
        ("adjectives", "!adj"),
        ("rmzoo", "!rmzoo"),
        ("czoo", "!czoo"),
        ("isgci", "!isgci"),
        ("nlab", "!nlab"),
    ):
        st = statuses.get(sid)
        cnt = f"{st.doc_count:,} docs" if st else "ready"
        tier_a_lines.append(f"• `{bang}` — **{SOURCE_LABELS[sid]}** ({cnt})")

    tier_b_lines = [
        "**Tier A2 — Open Math References & Databases (`!ref` / `!book`)**",
        "• `!kerodon` Kerodon · `!friedl` Friedl · `!gr` Gabber-Ramero "
        "· `!kennington` Kennington",
        "• `!hatcher` Hatcher · `!vakil` Vakil · `!riehl` Riehl "
        "· `!leinster` Leinster · `!milne` Milne",
        "• `!hott` HoTT · `!1lab` 1Lab · `!napkin` Napkin · `!olp` Open Logic "
        "· `!knot` KnotInfo · `!etc` Triangle Centers",
        "",
        "**Tier B — Free Zero-Key APIs (SQLite TTL/ETag cached, 1.8 s cutoff)**",
        "• `!w` Wikipedia · `!dict` Wiktionary/FreeDict *(replaces OED)* "
        "· `!wd` Wikidata",
        "• `!lmfdb` LMFDB · `!loogle` Lean 4/Mathlib · `!arxiv` arXiv "
        "· `!zb` zbMATH Open · `!mo` MathOverflow · `!mse` MathSE",
        "• `!dlmf` NIST DLMF · `!group` GroupNames "
        "· `!ud` Urban Dictionary *(NSFW only)*",
    ]
    open_breakers = [sid for sid, (is_open, *_) in breakers.items() if is_open]
    if open_breakers:
        tier_b_lines.append(
            f"-# Open circuit breakers (cooling down): {', '.join(open_breakers)}"
        )
    tier_b_lines.append(
        "-# Tip: `?s <query>` auto-routes IDs, sequences, traits, and math. "
        "Owners can refresh Tier A dumps with `?s sync <stacks|rmzoo|isgci|oeis>`."
    )
    return ui.card("\n".join([*tier_a_lines, "", *tier_b_lines]), ui.ART)


class Search(commands.Cog):
    """Free universal math, CS, and reference search (?s / /s)."""

    def __init__(
        self,
        bot: commands.Bot,
        store: Store,
        *,
        search_store: SearchStore | None = None,
        engine: UniversalSearchEngine | None = None,
    ) -> None:
        self.bot = bot
        self.search_store: SearchStore = (
            search_store
            if search_store is not None
            else SearchStore(default_search_db_path(store.path))
        )
        self.math_cache_dir: Path | None = (
            store.path.parent / "math_png_cache" if store.path is not None else None
        )
        self.engine: UniversalSearchEngine = (
            engine
            if engine is not None
            else UniversalSearchEngine(
                self.search_store, SearchHttpClient(self.search_store)
            )
        )

    async def shutdown(self) -> None:
        await self.engine.close()
        self.search_store.close()

    def prune_cache(self) -> int:
        return self.search_store.prune_http_cache()

    def autocomplete_queries(self, current: str, *, limit: int = 25) -> list[str]:
        cleaned = current.strip()
        if cleaned.startswith("!"):
            needle = cleaned[1:].casefold()
            bangs = sorted(
                {f"!{b} " for b in BANG_ALIASES if not needle or needle in b}
            )
            return bangs[:limit]
        return self.search_store.autocomplete_titles(cleaned, limit=limit)

    async def run_search_card(
        self,
        raw_query: str,
        *,
        channel: Any,
        forced_source: str | None = None,
    ) -> ui.Card:
        try:
            response = await self.engine.search(
                raw_query,
                is_nsfw_channel=is_channel_nsfw(channel),
                forced_source=forced_source or None,
            )
        except NSFWRequiredError as exc:
            return ui.card(f"🔞 {exc}", ui.ART)
        except SearchError as exc:
            return ui.card(f"🔍 {exc}", ui.ART)
        initial_png: bytes | None = None
        if response.hits and _should_auto_render_hit(response.hits[0]):
            formulas = _extract_hit_formulas(response.hits[0])
            if formulas:
                initial_png = await render_typst_png(
                    formulas, cache_dir=self.math_cache_dir
                )
        return build_search_card(
            response, cache_dir=self.math_cache_dir, initial_png=initial_png
        )

    @commands.command(
        name="s",
        aliases=["search"],
        brief="Free universal search across math, CS, and reference sources.",
        help=(
            "Search OEIS, LMFDB, π-Base, Stacks Project, Adjectives Project, "
            "RM/Complexity Zoo, ISGCI, nLab, Loogle, arXiv, zbMATH, DLMF, "
            "GroupNames, Wikipedia, Wiktionary, local SymPy CAS, and `!ud` "
            "(NSFW channels only).\n"
            "Examples: `?s A000108`, `?s 1, 1, 2, 5, 14`, `?s compact + ~metrizable`, "
            "`?s Tag 001A`, `?s 11.a1`, `?s integrate x^2*exp(x) dx`, `?s ring`, "
            "`?s sources`."
        ),
    )
    async def universal_search(
        self, ctx: commands.Context[commands.Bot], *, query: str = ""
    ) -> None:
        cleaned = query.strip()
        if not cleaned or cleaned.casefold() in {"sources", "help", "status"}:
            await ui.show(ctx, build_sources_card(self.engine))
            return

        if cleaned.casefold().startswith("sync"):
            if not await self.bot.is_owner(ctx.author):
                await ui.show(
                    ctx,
                    ui.card("Only the bot owner can run `?s sync`.", ui.ART),
                )
                return
            parts = cleaned.split()
            if len(parts) == 2 and parts[1].casefold() == "all":
                targets = list(ALL_SYNC_SOURCES)
            elif len(parts) > 1:
                targets = parts[1:]
            else:
                targets = [
                    "stacks",
                    "nlab",
                    "pibase",
                    "adjectives",
                    "rmzoo",
                    "czoo",
                    "isgci",
                ]
            lines = ["🔄 **Tier A Dump Sync Results**"]
            for src in targets:
                try:
                    cnt, detail = await self.engine.sync_source(src)
                    lines.append(
                        f"• **{src}**: indexed **{cnt:,}** entries (`{detail}`)"
                    )
                except SearchError as exc:
                    lines.append(f"• **{src}**: failed ({exc})")
            await ui.show(ctx, ui.card("\n".join(lines), ui.ART))
            return

        card = await self.run_search_card(cleaned, channel=ctx.channel)
        initial_file = (
            card.make_initial_file() if isinstance(card, SearchCard) else None
        )
        await ui.show(ctx, card, file=initial_file)
