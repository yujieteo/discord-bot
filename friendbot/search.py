"""Free universal search cog (?s / /s) with tabbed source switcher & local CAS."""

from __future__ import annotations

import contextlib
import io
import logging
import os
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, override

import discord
from discord.ext import commands

from friendbot import ui
from friendbot.clips import is_channel_nsfw
from friendbot.limits import can_post
from friendbot.math_engine import (
    RenderResult,
    render_math_pipeline,
    validate_macro,
)
from friendbot.math_themes import (
    MATH_FONTS,
    MATH_THEMES,
    TEXT_FONTS,
    MathRenderError,
    MathStyle,
    parse_style_flags,
    resolve_math_style,
)
from friendbot.search_math import (
    needs_typst_render,
    render_typst_png,
    render_user_math_png,
)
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


STUDIO_SAMPLE_LATEX = (
    r"Theorem (Euler & Riemann). For $\operatorname{Re}(s) > 1$:"
    r"$$\zeta(s) = \sum_{n=1}^{\infty} \frac{1}{n^s} = \prod_{p} \frac{1}{1 - p^{-s}}, "
    r"\qquad \int_0^\infty \frac{x^3}{e^x - 1}\,dx = \frac{\pi^4}{15}$$"
    r"Sheaf $\mathcal{O}_X \to \mathbb{Q}$ on $\operatorname{Spec}(A)$."
)


class _ThemeSelect(discord.ui.Select["ui.Card"]):
    def __init__(self, current_key: str, *, placeholder: str) -> None:
        options = [
            discord.SelectOption(
                label=th.name[:100],
                value=th.key,
                description=f"{th.group} · {'Dark' if th.is_dark else 'Light'}"[:100],
                default=th.key == current_key,
            )
            for th in MATH_THEMES.values()
        ]
        super().__init__(placeholder=placeholder, options=options[:25])

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        chosen = self.values[0]
        if isinstance(self.view, MathStyleStudio):
            await self.view.apply_change(interaction, theme=chosen)
        elif isinstance(self.view, MathRenderCard):
            await self.view.restyle(interaction, theme=chosen)


class _MathFontSelect(discord.ui.Select["ui.Card"]):
    def __init__(self, current_key: str) -> None:
        options = [
            discord.SelectOption(
                label=f.label[:100],
                value=f.key,
                description=f.note[:100],
                default=f.key == current_key,
            )
            for f in MATH_FONTS.values()
        ]
        super().__init__(placeholder="∑ Choose Math Font", options=options[:25])

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        if isinstance(self.view, MathStyleStudio):
            await self.view.apply_change(interaction, math_font=self.values[0])


class _TextFontSelect(discord.ui.Select["ui.Card"]):
    def __init__(self, current_key: str) -> None:
        options = [
            discord.SelectOption(
                label=f.label[:100],
                value=f.key,
                description=f.note[:100],
                default=f.key == current_key,
            )
            for f in TEXT_FONTS.values()
        ]
        super().__init__(placeholder="Aa Choose Text Font", options=options[:25])

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        if isinstance(self.view, MathStyleStudio):
            await self.view.apply_change(interaction, text_font=self.values[0])


def _format_studio_text(style: MathStyle) -> str:
    return (
        "🎨 **Math Style Studio** *(saved per user)*\n"
        f"• **Theme:** `{style.theme.key}` ({style.theme.name})\n"
        f"• **Math font:** `{style.math_font.key}` ({style.math_font.label})\n"
        f"• **Text font:** `{style.text_font.key}` ({style.text_font.label})\n"
        "-# Pick below to update live — applies automatically to `?tex`, `?typst`, "
        "`/tex`, `/typst`, and `?s` math cards."
    )


class MathStyleStudio(ui.Card):
    """Interactive 3-dropdown theme + math font + text font studio with live preview."""

    def __init__(
        self,
        *,
        user_id: int,
        style: MathStyle,
        store: SearchStore,
        cache_dir: Path | None,
        initial_png: bytes,
    ) -> None:
        self.owner_id = user_id
        self.style = style
        self.search_store = store
        self.cache_dir = cache_dir
        self.initial_png: bytes | None = initial_png
        super().__init__(
            [_format_studio_text(style)],
            ui.ART,
            image="math.png",
        )
        self.timeout = ui.TIMEOUT

    def make_initial_file(self) -> discord.File | None:
        if self.initial_png is None:
            return None
        return discord.File(io.BytesIO(self.initial_png), filename="math.png")

    @override
    def rows(self) -> list[discord.ui.ActionRow[ui.Card]]:
        if self.closed:
            return []
        return [
            discord.ui.ActionRow(
                _ThemeSelect(self.style.theme.key, placeholder="🎨 Choose Colour Theme")
            ),
            discord.ui.ActionRow(_MathFontSelect(self.style.math_font.key)),
            discord.ui.ActionRow(_TextFontSelect(self.style.text_font.key)),
        ]

    async def apply_change(
        self,
        interaction: discord.Interaction,
        *,
        theme: str | None = None,
        math_font: str | None = None,
        text_font: str | None = None,
    ) -> None:
        if not can_post(interaction.channel):
            return
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.defer()
        uid = interaction.user.id
        if theme is not None and math_font is None and text_font is None:
            # Changing theme keeps explicit fonts if set, else uses theme defaults
            _, cur_m, cur_f = self.search_store.get_user_math_style(uid)
            t_k, m_k, f_k = self.search_store.set_user_math_style(
                uid, theme=theme, math_font=cur_m or "", text_font=cur_f or ""
            )
        else:
            t_k, m_k, f_k = self.search_store.set_user_math_style(
                uid, theme=theme, math_font=math_font, text_font=text_font
            )
        new_style = resolve_math_style(theme=t_k, math_font=m_k, text_font=f_k)
        header = (
            f"{new_style.theme.name} · {new_style.math_font.label} "
            f"+ {new_style.text_font.label}"
        )
        try:
            png = await render_user_math_png(
                STUDIO_SAMPLE_LATEX,
                mode="latex",
                style=new_style,
                header_tag=header,
                cache_dir=self.cache_dir,
            )
        except MathRenderError:
            return
        self.style = new_style
        self.pages = [_format_studio_text(new_style)]
        self.build()
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.edit_original_response(
                view=self,
                attachments=[discord.File(io.BytesIO(png), filename="math.png")],
                allowed_mentions=ui.NONE,
            )


class MathRenderCard(ui.Card):
    """Multi-page rendered LaTeX/Typst card with 1-click inline theme switcher."""

    def __init__(
        self,
        *,
        raw_input: str,
        mode: str,
        style: MathStyle,
        macros: dict[str, str],
        cache_dir: Path | None,
        result: RenderResult,
    ) -> None:
        self.raw_input = raw_input
        self.mode = mode
        self.style = style
        self.macros = dict(macros)
        self.cache_dir = cache_dir
        self.result = result
        self.png_pages: tuple[bytes, ...] = result.pages
        self.initial_png: bytes | None = result.pages[0] if result.pages else None
        super().__init__(
            self._page_captions(),
            ui.ART,
            image="math.png" if self.initial_png is not None else "",
        )
        self.timeout = ui.TIMEOUT

    def _page_captions(self) -> list[str]:
        total = max(1, len(self.png_pages))
        timing = "cached" if self.result.cached else f"{self.result.compile_ms}ms"
        captions: list[str] = []
        for idx in range(total):
            pg = f" · page {idx + 1}/{total}" if total > 1 else ""
            captions.append(
                f"-# 📐 **{self.result.engine}** ({timing}){pg} · "
                f"{self.style.theme.name} · {self.style.math_font.label} · "
                "`?tex style`"
            )
        return captions

    def make_initial_file(self) -> discord.File | None:
        if self.initial_png is None:
            return None
        return discord.File(io.BytesIO(self.initial_png), filename="math.png")

    @override
    def rows(self) -> list[discord.ui.ActionRow[ui.Card]]:
        rows = super().rows()
        if self.closed:
            return rows
        rows.append(
            discord.ui.ActionRow(
                _ThemeSelect(
                    self.style.theme.key,
                    placeholder="🎨 Restyle this formula (quick theme switch)",
                )
            )
        )
        return rows

    @override
    async def turn(self, interaction: discord.Interaction, page: int) -> None:
        if not can_post(interaction.channel):
            return
        self.page = max(0, min(page, len(self.png_pages) - 1))
        self.image = "math.png"
        self.build()
        png = self.png_pages[self.page]
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.edit_message(
                view=self,
                attachments=[discord.File(io.BytesIO(png), filename="math.png")],
                allowed_mentions=ui.NONE,
            )

    async def restyle(self, interaction: discord.Interaction, *, theme: str) -> None:
        if not can_post(interaction.channel):
            return
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.defer()
        new_style = resolve_math_style(
            theme=theme,
            math_font=self.style.math_font.key,
            text_font=self.style.text_font.key,
        )
        try:
            new_res = await render_math_pipeline(
                self.raw_input,
                mode=self.mode,
                style=new_style,
                macros=self.macros,
                cache_dir=self.cache_dir,
            )
        except MathRenderError:
            return
        self.style = new_style
        self.result = new_res
        self.png_pages = new_res.pages
        self.page = min(self.page, len(self.png_pages) - 1)
        self.pages = self._page_captions()
        self.build()
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.edit_original_response(
                view=self,
                attachments=[
                    discord.File(
                        io.BytesIO(self.png_pages[self.page]), filename="math.png"
                    )
                ],
                allowed_mentions=ui.NONE,
            )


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
        style: MathStyle | None = None,
        search_store: SearchStore | None = None,
    ) -> None:
        self.page_math: list[list[str]] = [list(m) for m in page_math]
        self.cache_dir: Path | None = cache_dir
        self.initial_png: bytes | None = initial_png
        self.style: MathStyle | None = style
        self.search_store: SearchStore | None = search_store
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
        active_style = self.style
        if self.search_store is not None:
            t_k, m_k, f_k = self.search_store.get_user_math_style(interaction.user.id)
            if t_k or m_k or f_k:
                active_style = resolve_math_style(
                    theme=t_k, math_font=m_k, text_font=f_k
                )
        png = self._rendered_pages.get(self.page)
        if png is None:
            png = await render_typst_png(
                self.page_math[self.page],
                style=active_style,
                cache_dir=self.cache_dir,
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
    style: MathStyle | None = None,
    search_store: SearchStore | None = None,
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
        style=style,
        search_store=search_store,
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
        self._recent_renders: OrderedDict[int, discord.Message] = OrderedDict()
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

    def user_math_style(
        self,
        user_id: int | None,
        *,
        theme: str | None = None,
        math_font: str | None = None,
        text_font: str | None = None,
    ) -> MathStyle:
        saved_t, saved_m, saved_f = (
            self.search_store.get_user_math_style(user_id)
            if user_id is not None
            else (None, None, None)
        )
        return resolve_math_style(
            theme=theme or saved_t,
            math_font=math_font or saved_m,
            text_font=text_font or saved_f,
        )

    async def build_style_studio(self, user_id: int) -> ui.Card:
        style = self.user_math_style(user_id)
        header = (
            f"{style.theme.name} · {style.math_font.label} + {style.text_font.label}"
        )
        try:
            png = await render_user_math_png(
                STUDIO_SAMPLE_LATEX,
                mode="latex",
                style=style,
                header_tag=header,
                cache_dir=self.math_cache_dir,
            )
        except MathRenderError as exc:
            return ui.card(f"📐 {exc}", ui.ART)
        return MathStyleStudio(
            user_id=user_id,
            style=style,
            store=self.search_store,
            cache_dir=self.math_cache_dir,
            initial_png=png,
        )

    def _handle_macro_subcommand(self, user_id: int, rest: str) -> ui.Card:
        tokens = rest.strip().split(None, 2)
        action = tokens[0].casefold() if tokens else "list"
        if action in {"list", "ls", "show"}:
            macros = self.search_store.list_user_macros(user_id)
            if not macros:
                return ui.card(
                    "🧩 **Your Math Macros** *(none saved yet)*\n"
                    "Add shorthands with `?tex macro add \\R \\mathbb{R}` "
                    "or `?tex macro add \\Spec \\operatorname{Spec}`.",
                    ui.ART,
                )
            lines = [f"🧩 **Your Math Macros** ({len(macros)}/40)"]
            for k, v in macros.items():
                lines.append(f"• `{k}` → `{v}`")
            lines.append(
                "-# Remove with `?tex macro del \\name` or `?tex macro clear`."
            )
            return ui.card("\n".join(lines), ui.ART)
        if action in {"add", "set"}:
            if len(tokens) < 3:
                return ui.card(
                    "Usage: `?tex macro add <\\name> <expansion>` "
                    "(e.g. `?tex macro add \\R \\mathbb{R}`).",
                    ui.ART,
                )
            try:
                canon, exp = validate_macro(tokens[1], tokens[2])
                count = self.search_store.set_user_macro(user_id, canon, exp)
            except (MathRenderError, ValueError) as exc:
                return ui.card(f"🧩 {exc}", ui.ART)
            return ui.card(
                f"🧩 Saved macro `{canon}` → `{exp}` ({count}/40 saved).",
                ui.ART,
            )
        if action in {"del", "rm", "remove", "delete"}:
            if len(tokens) < 2:
                return ui.card("Usage: `?tex macro del <\\name>`.", ui.ART)
            raw_n = tokens[1].strip()
            canon = raw_n if raw_n.startswith("\\") else f"\\{raw_n}"
            if self.search_store.delete_user_macro(user_id, canon):
                return ui.card(f"🧩 Deleted macro `{canon}`.", ui.ART)
            return ui.card(f"🧩 No saved macro named `{canon}`.", ui.ART)
        if action == "clear":
            n = self.search_store.clear_user_macros(user_id)
            return ui.card(f"🧩 Cleared **{n}** saved macro(s).", ui.ART)
        return ui.card(
            "Macro commands: `?tex macro list`, `?tex macro add \\R \\mathbb{R}`, "
            "`?tex macro del \\R`, `?tex macro clear`.",
            ui.ART,
        )

    async def run_math_render_card(
        self,
        raw_input: str,
        *,
        mode: str,
        user_id: int | None = None,
        theme: str | None = None,
        math_font: str | None = None,
        text_font: str | None = None,
    ) -> ui.Card:
        flag_t, flag_m, flag_f, expr = parse_style_flags(raw_input)
        low = expr.strip().casefold()
        if not low or low in {"style", "styles", "theme", "themes", "font", "fonts"}:
            return await self.build_style_studio(user_id or 0)
        if low == "macro" or low == "macros" or low.startswith(("macro ", "macros ")):
            rest = expr.strip().split(None, 1)[1] if " " in expr.strip() else "list"
            return self._handle_macro_subcommand(user_id or 0, rest)
        style = self.user_math_style(
            user_id,
            theme=theme or flag_t,
            math_font=math_font or flag_m,
            text_font=text_font or flag_f,
        )
        macros = (
            self.search_store.list_user_macros(user_id) if user_id is not None else {}
        )
        try:
            res = await render_math_pipeline(
                expr,
                mode=mode,
                style=style,
                macros=macros,
                cache_dir=self.math_cache_dir,
            )
        except MathRenderError as exc:
            return ui.card(f"📐 {exc}", ui.ART)
        return MathRenderCard(
            raw_input=expr,
            mode=mode,
            style=style,
            macros=macros,
            cache_dir=self.math_cache_dir,
            result=res,
        )

    def _track_render_reply(
        self, trigger_id: int, reply_msg: discord.Message | None
    ) -> None:
        if reply_msg is None or not trigger_id:
            return
        self._recent_renders[trigger_id] = reply_msg
        self._recent_renders.move_to_end(trigger_id)
        while len(self._recent_renders) > 200:
            self._recent_renders.popitem(last=False)

    @commands.Cog.listener("on_message_edit")
    async def on_math_message_edit(
        self, before: discord.Message, after: discord.Message
    ) -> None:
        if after.author.bot or before.content == after.content:
            return
        reply_msg = self._recent_renders.get(after.id)
        if reply_msg is None or not can_post(after.channel):
            return
        text = after.content.strip()
        mode: str | None = None
        payload = ""
        for pfx, m in (
            ("?tex", "latex"),
            ("?latex", "latex"),
            ("?typst", "typst"),
            ("?typ", "typst"),
        ):
            if text.casefold() == pfx or text.casefold().startswith(pfx + " "):
                mode = m
                payload = text[len(pfx) :].strip()
                break
        if mode is None:
            return
        card = await self.run_math_render_card(
            payload, mode=mode, user_id=after.author.id
        )
        make_file = getattr(card, "make_initial_file", None)
        initial_file = make_file() if callable(make_file) else None
        files = [initial_file] if isinstance(initial_file, discord.File) else []
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await reply_msg.edit(view=card, attachments=files, allowed_mentions=ui.NONE)

    async def run_search_card(
        self,
        raw_query: str,
        *,
        channel: Any,
        forced_source: str | None = None,
        user_id: int | None = None,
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
        style = self.user_math_style(user_id)
        initial_png: bytes | None = None
        if response.hits and _should_auto_render_hit(response.hits[0]):
            formulas = _extract_hit_formulas(response.hits[0])
            if formulas:
                initial_png = await render_typst_png(
                    formulas, style=style, cache_dir=self.math_cache_dir
                )
        return build_search_card(
            response,
            cache_dir=self.math_cache_dir,
            initial_png=initial_png,
            style=style,
            search_store=self.search_store,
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

        card = await self.run_search_card(
            cleaned, channel=ctx.channel, user_id=ctx.author.id
        )
        initial_file = (
            card.make_initial_file() if isinstance(card, SearchCard) else None
        )
        await ui.show(ctx, card, file=initial_file)

    @commands.command(
        name="tex",
        aliases=["latex"],
        brief="Render LaTeX math with curated themes and OpenType math/text fonts.",
        help=(
            "Render LaTeX math (or mixed prose + `$...$`) as a crisp HiDPI PNG.\n"
            "Run `?tex style` to open the live Theme & Font Studio (Nord, Catppuccin, "
            "Everforest, Gruvbox, Tokyo Night, Rosé Pine, Warm Paper, STIX/NewCM/"
            "Libertinus/Fira/Plex fonts).\n"
            "Inline flags: `?tex -t nord -m fira \\int_0^\\infty e^{-x^2}\\,dx`."
        ),
    )
    async def render_latex_cmd(
        self, ctx: commands.Context[commands.Bot], *, formula: str = ""
    ) -> None:
        card = await self.run_math_render_card(
            formula, mode="latex", user_id=ctx.author.id
        )
        make_file = getattr(card, "make_initial_file", None)
        initial_file = make_file() if callable(make_file) else None
        await ui.show(
            ctx,
            card,
            file=initial_file if isinstance(initial_file, discord.File) else None,
        )
        self._track_render_reply(ctx.message.id, card.message)

    @commands.command(
        name="typst",
        aliases=["typ"],
        brief="Render native Typst math or markup with curated themes and fonts.",
        help=(
            "Render native Typst math or markup as a crisp HiDPI PNG.\n"
            "Supports offline `fletcher` diagrams & `curryst` proof trees, "
            "edit-in-place, and `?typst style` / `?typst macro`.\n"
            "Inline flags: `?typst -t everforest -m libertinus "
            "sum_(n=1)^oo 1/n^2 = pi^2/6`."
        ),
    )
    async def render_typst_cmd(
        self, ctx: commands.Context[commands.Bot], *, formula: str = ""
    ) -> None:
        card = await self.run_math_render_card(
            formula, mode="typst", user_id=ctx.author.id
        )
        make_file = getattr(card, "make_initial_file", None)
        initial_file = make_file() if callable(make_file) else None
        await ui.show(
            ctx,
            card,
            file=initial_file if isinstance(initial_file, discord.File) else None,
        )
        self._track_render_reply(ctx.message.id, card.message)
