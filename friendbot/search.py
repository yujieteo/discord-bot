"""Free universal search cog (?s / /s) with tabbed source switcher & local CAS."""

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import os
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, override

import discord
from discord.ext import commands

from friendbot import ui
from friendbot.clips import is_channel_nsfw
from friendbot.limits import can_post
from friendbot.math_debug import (
    RenderTrace,
    RenderTraceStore,
    format_primary_diagnostic,
)
from friendbot.math_debug_ui import (
    DebugTab,
    MathDebugView,
    infer_message_render_spec,
    parse_debug_target,
)
from friendbot.math_engine import (
    RenderResult,
    render_math_pipeline,
    resolve_render_toolchain,
    validate_and_dryrun_preamble,
    validate_macro,
)
from friendbot.math_themes import (
    MATH_FONTS,
    MATH_THEMES,
    MAX_RENDER_INPUT_LEN,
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
from friendbot.speculate import default_governor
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
    ("Math Reference Books (Friedl, GR, Hatcher, Vakil…)", "refs"),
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


@dataclass(frozen=True, slots=True)
class MathRenderOutput:
    """Zero-chrome render output: bare PNG pages, config/debug view, or error text."""

    png_pages: tuple[bytes, ...] = ()
    card: ui.Card | None = None
    debug_view: MathDebugView | None = None
    error: str | None = None
    engine: str = ""
    trace: RenderTrace | None = None

    def make_files(self) -> list[discord.File]:
        if len(self.png_pages) == 1:
            return [discord.File(io.BytesIO(self.png_pages[0]), filename="render.png")]
        return [
            discord.File(io.BytesIO(p), filename=f"render-p{i}.png")
            for i, p in enumerate(self.png_pages, start=1)
        ]


async def _read_text_attachment(att: discord.Attachment) -> str | None:
    name = (att.filename or "").casefold()
    ctype = (att.content_type or "").casefold()
    is_text = name.endswith((".tex", ".typ", ".txt", ".md")) or ctype.startswith(
        "text/"
    )
    if not is_text:
        return None
    if att.size > MAX_RENDER_INPUT_LEN:
        raise MathRenderError(
            f"Attachment `{att.filename}` is too large "
            f"({att.size:,} > {MAX_RENDER_INPUT_LEN:,} bytes)."
        )
    data = await att.read()
    return data.decode("utf-8", "replace")


async def _extract_message_source(
    message: discord.Message, inline_text: str
) -> tuple[str, str]:
    """Return `(inline_text, attachment_or_reply_text)` cleanly."""
    extra = ""
    for att in message.attachments:
        txt = await _read_text_attachment(att)
        if txt is not None:
            extra = txt
            break
    if not inline_text.strip() and not extra and message.reference is not None:
        ref = message.reference.resolved
        if ref is None and message.reference.message_id is not None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                ref = await message.channel.fetch_message(message.reference.message_id)
        if isinstance(ref, discord.Message):
            for att in ref.attachments:
                txt = await _read_text_attachment(att)
                if txt is not None:
                    extra = txt
                    break
            if not extra and ref.content.strip():
                extra = ref.content.strip()
    return inline_text, extra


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
            await ui.deny_interaction(
                interaction, "Capyslop isn't enabled in this channel."
            )
            return
        try:
            await interaction.response.defer()
        except discord.InteractionResponded:
            pass
        except (discord.NotFound, discord.HTTPException):
            return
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
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.followup.send(
                    "⚠️ Could not preview that math style — try another option.",
                    ephemeral=True,
                    allowed_mentions=ui.NONE,
                )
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
            await ui.deny_interaction(
                interaction, "Capyslop isn't enabled in this channel."
            )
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
            await ui.deny_interaction(
                interaction, "Capyslop isn't enabled in this channel."
            )
            return
        try:
            await interaction.response.defer()
        except discord.InteractionResponded:
            pass
        except (discord.NotFound, discord.HTTPException):
            return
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
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.followup.send(
                    "⚠️ Could not restyle that formula — try another theme.",
                    ephemeral=True,
                    allowed_mentions=ui.NONE,
                )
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
        self._spec_scope = f"search_card:{id(self)}"
        self._spec_epoch = 0
        super().__init__(
            pages,
            colour,
            topics=topics,
            image="math.png" if initial_png is not None else "",
        )
        if any(self.page_math) and self.timeout is None:
            self.timeout = ui.TIMEOUT
        self._schedule_math_prefetch()

    def _math_spec_key(self, page: int, style: MathStyle | None) -> str:
        st_sig = (
            f"{style.theme.key}:{style.math_font.key}:{style.text_font.key}"
            if style is not None
            else "default"
        )
        return f"{self._spec_scope}:p{page}:{st_sig}"

    def _schedule_math_prefetch(self) -> None:
        """Speculatively pre-render at most 1 upcoming math page (pure, read-only)."""
        if self.closed or not self.page_math:
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        target_page: int | None = None
        for cand in (self.page, self.page + 1):
            if (
                0 <= cand < len(self.page_math)
                and self.page_math[cand]
                and cand not in self._rendered_pages
            ):
                target_page = cand
                break
        if target_page is None:
            return
        formulas = list(self.page_math[target_page])
        style = self.style
        key = self._math_spec_key(target_page, style)
        default_governor().submit(
            "search.page_math",
            key,
            lambda f=formulas, st=style: render_typst_png(
                f, style=st, cache_dir=self.cache_dir
            ),
            scope=self._spec_scope,
            epoch=self._spec_epoch,
            resource="math_compiler",
            ttl_s=float(ui.TIMEOUT),
        )

    @override
    async def on_timeout(self) -> None:
        default_governor().cancel_scope(self._spec_scope)
        await super().on_timeout()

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
            await ui.deny_interaction(
                interaction, "Capyslop isn't enabled in this channel."
            )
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
        self._schedule_math_prefetch()

    async def render_current_math(self, interaction: discord.Interaction) -> None:
        if not can_post(interaction.channel):
            await ui.deny_interaction(
                interaction, "Capyslop isn't enabled in this channel."
            )
            return
        if self.page >= len(self.page_math) or not self.page_math[self.page]:
            return
        try:
            await interaction.response.defer()
        except discord.InteractionResponded:
            pass
        except (discord.NotFound, discord.HTTPException):
            return
        active_style = self.style
        if self.search_store is not None:
            t_k, m_k, f_k = self.search_store.get_user_math_style(interaction.user.id)
            if t_k or m_k or f_k:
                active_style = resolve_math_style(
                    theme=t_k, math_font=m_k, text_font=f_k
                )
        png = self._rendered_pages.get(self.page)
        if png is None:
            spec_key = self._math_spec_key(self.page, active_style)
            got = await default_governor().consume(
                spec_key,
                scope=self._spec_scope,
                expected_epoch=self._spec_epoch,
            )
            if isinstance(got, bytes) and got:
                png = got
        if png is None:
            png = await render_typst_png(
                self.page_math[self.page],
                style=active_style,
                cache_dir=self.cache_dir,
            )
        if png is None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.followup.send(
                    "⚠️ Could not render math for this page right now.",
                    ephemeral=True,
                    allowed_mentions=ui.NONE,
                )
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
        self._schedule_math_prefetch()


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
        self.render_traces: RenderTraceStore = RenderTraceStore()
        self.engine: UniversalSearchEngine = (
            engine
            if engine is not None
            else UniversalSearchEngine(
                self.search_store, SearchHttpClient(self.search_store)
            )
        )

    def prewarm_toolchain(self) -> None:
        """Speculatively resolve Typst/XeLaTeX toolchain paths once on startup."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        default_governor().submit(
            "math.toolchain_prewarm",
            "math:toolchain:resolve",
            resolve_render_toolchain,
            scope="math:toolchain",
            resource=None,
            ttl_s=3600.0,
        )

    async def shutdown(self) -> None:
        default_governor().cancel_scope("math:toolchain")
        await self.engine.close()
        self.search_store.close()

    @override
    async def cog_unload(self) -> None:
        await self.shutdown()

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

    async def _handle_preamble_subcommand(
        self,
        user_id: int,
        mode: str,
        rest: str,
        *,
        attached_text: str = "",
    ) -> ui.Card:
        label = "Typst" if mode == "typst" else "LaTeX"
        cmd = "?typst" if mode == "typst" else "?tex"
        tokens = rest.strip().split(None, 1)
        action = tokens[0].casefold() if tokens else "show"
        arg = tokens[1].strip() if len(tokens) > 1 else ""

        if action in {"show", "list", "view", "get"} and not attached_text:
            saved = self.search_store.get_user_preamble(user_id, mode)
            if not saved:
                return ui.card(
                    f"📜 **Your {label} Preamble** *(using built-in defaults)*\n"
                    f"Set your own instantly (no approval needed) with:\n"
                    f"`{cmd} preamble set <declarations>` or attach a `.tex`/`.typ` "
                    f"file with `{cmd} preamble set`.\n"
                    "-# Built-in LaTeX includes `amsmath`, `amssymb`, `amsthm`, "
                    "`mathtools`, `stmaryrd`, `mathrsfs`, `dsfont`, `bm`, `cancel`, "
                    "`tikz-cd`, `ebproof`, `bussproofs`, `xypic`, `booktabs`, "
                    "`enumitem`, and standard theorem/shorthand macros.",
                    ui.ART,
                )
            preview = saved if len(saved) <= 1500 else saved[:1499] + "…"
            return ui.card(
                f"📜 **Your {label} Preamble** ({len(saved):,} chars)\n"
                f"```tex\n{preview}\n```\n"
                f"-# Update with `{cmd} preamble set …` or reset with "
                f"`{cmd} preamble clear`.",
                ui.ART,
            )

        if action in {"clear", "reset", "del", "delete"}:
            cleared = self.search_store.clear_user_preamble(user_id, mode)
            msg = (
                f"📜 Cleared your custom {label} preamble."
                if cleared
                else f"📜 You don't have a custom {label} preamble saved."
            )
            return ui.card(msg, ui.ART)

        if action in {"set", "add", "update"} or attached_text:
            candidate = attached_text or arg
            if not candidate.strip():
                return ui.card(
                    f"Provide preamble declarations after `{cmd} preamble set` "
                    "or attach a `.tex`/`.typ` preamble file.",
                    ui.ART,
                )
            style = self.user_math_style(user_id)
            try:
                sanitized = await validate_and_dryrun_preamble(
                    candidate, mode=mode, style=style
                )
            except MathRenderError as exc:
                return ui.card(f"📜 Preamble rejected:\n{exc}", ui.ART)
            self.search_store.set_user_preamble(user_id, mode, sanitized)
            return ui.card(
                f"📜 Saved & verified your {label} preamble "
                f"({len(sanitized):,} chars — dry-run compile passed).",
                ui.ART,
            )

        return ui.card(
            f"Preamble commands: `{cmd} preamble`, `{cmd} preamble set <code>` "
            f"(or attach a file), `{cmd} preamble clear`.",
            ui.ART,
        )

    def _make_debug_recompile_fn(
        self,
        user_id: int,
        *,
        theme_key: str,
        math_font_key: str,
        text_font_key: str,
    ):
        async def _recompile(
            source: str,
            mode: str,
            visual_debug: bool,
            bypass_cache: bool,
        ) -> tuple[RenderResult | None, RenderTrace]:
            style = resolve_math_style(
                theme=theme_key,
                math_font=math_font_key,
                text_font=text_font_key,
            )
            macros = self.search_store.list_user_macros(user_id)
            user_preamble = self.search_store.get_user_preamble(user_id, mode)
            try:
                res = await render_math_pipeline(
                    source,
                    mode=mode,
                    style=style,
                    macros=macros,
                    user_preamble=user_preamble,
                    cache_dir=(
                        None if (visual_debug or bypass_cache) else self.math_cache_dir
                    ),
                    raw_discord_content=source,
                    user_id=user_id,
                    visual_debug=visual_debug,
                    bypass_cache=bypass_cache,
                )
            except MathRenderError as exc:
                trace = exc.trace
                if isinstance(trace, RenderTrace):
                    self.render_traces.put(trace)
                    return None, trace
                fallback = RenderTrace(
                    render_id="r-err",
                    created_at=0.0,
                    mode=mode,
                    engine="Validation",
                    status="error",
                    fault_stage="input",
                    user_id=user_id,
                    extracted_snippet=source,
                    raw_discord_content=source,
                    error_summary=str(exc),
                )
                return None, fallback
            trace = res.trace
            assert isinstance(trace, RenderTrace)
            self.render_traces.put(trace)
            return res, trace

        return _recompile

    def build_debug_view(
        self,
        trace: RenderTrace,
        *,
        owner_id: int,
        initial_tab: DebugTab = "diagnostics",
        overlay_png: bytes | None = None,
        preview_png: bytes | None = None,
    ) -> MathDebugView:
        recompile_fn = self._make_debug_recompile_fn(
            owner_id or (trace.user_id or 0),
            theme_key=trace.theme_key,
            math_font_key=trace.math_font_key,
            text_font_key=trace.text_font_key,
        )
        return MathDebugView(
            trace,
            owner_id=owner_id,
            recompile_fn=recompile_fn,
            initial_tab=initial_tab,
            overlay_png=overlay_png,
            preview_png=preview_png,
        )

    async def _compile_debug_trace(
        self,
        source: str,
        *,
        mode: str,
        user_id: int,
        raw_discord_content: str = "",
        attached_text: str = "",
        visual_debug: bool = False,
        trigger_message_id: int | None = None,
    ) -> tuple[RenderTrace, bytes | None]:
        flag_t, flag_m, flag_f, expr = parse_style_flags(source)
        body = attached_text if attached_text and not expr.strip() else expr
        if attached_text and expr.strip():
            body = f"{expr}\n{attached_text}"
        style = self.user_math_style(
            user_id,
            theme=flag_t,
            math_font=flag_m,
            text_font=flag_f,
        )
        macros = self.search_store.list_user_macros(user_id)
        user_preamble = self.search_store.get_user_preamble(user_id, mode)
        try:
            res = await render_math_pipeline(
                body,
                mode=mode,
                style=style,
                macros=macros,
                user_preamble=user_preamble,
                cache_dir=None,
                raw_discord_content=raw_discord_content or source,
                attached_text=attached_text,
                user_id=user_id,
                visual_debug=visual_debug,
                bypass_cache=True,
            )
            assert isinstance(res.trace, RenderTrace)
            self.render_traces.put(res.trace, trigger_message_id=trigger_message_id)
            png = res.pages[0] if res.pages else None
            return res.trace, png
        except MathRenderError as exc:
            if isinstance(exc.trace, RenderTrace):
                self.render_traces.put(exc.trace, trigger_message_id=trigger_message_id)
                return exc.trace, None
            raise

    async def resolve_or_compile_debug_trace(
        self,
        user_id: int,
        *,
        target: str = "",
        mode: str | None = None,
        formula: str = "",
        channel: Any = None,
        message: discord.Message | None = None,
        visual_debug: bool = False,
    ) -> tuple[RenderTrace | None, bytes | None, str | None]:
        """Resolve an existing RenderTrace or compile one freshly for inspection."""
        if formula.strip():
            tr, png = await self._compile_debug_trace(
                formula,
                mode=mode or "latex",
                user_id=user_id,
                raw_discord_content=formula,
                visual_debug=visual_debug,
            )
            return tr, png, None

        trace: RenderTrace | None = None
        source_msg: discord.Message | None = message

        if target.strip():
            parsed = parse_debug_target(target)
            if parsed.render_id:
                trace = self.render_traces.get_by_id(parsed.render_id)
                if trace is None:
                    return (
                        None,
                        None,
                        f"No active render trace found for `{parsed.render_id}` "
                        "(traces expire after 30 minutes).",
                    )
            elif parsed.message_id:
                trace = self.render_traces.get_by_message(parsed.message_id)
                if trace is None and isinstance(channel, discord.abc.Messageable):
                    with contextlib.suppress(discord.NotFound, discord.HTTPException):
                        source_msg = await channel.fetch_message(parsed.message_id)
            else:
                # Treat freeform non-ID text after `?tex debug ...` as inline snippet
                tr, png = await self._compile_debug_trace(
                    target,
                    mode=mode or "latex",
                    user_id=user_id,
                    raw_discord_content=target,
                    visual_debug=visual_debug,
                )
                return tr, png, None

        if trace is None and source_msg is not None:
            trace = self.render_traces.get_by_message(source_msg.id)
            if (
                trace is None
                and source_msg.reference is not None
                and source_msg.reference.message_id is not None
            ):
                trace = self.render_traces.get_by_message(
                    source_msg.reference.message_id
                )

        if trace is None and source_msg is not None:
            inferred_mode, payload = infer_message_render_spec(source_msg.content)
            try:
                inline, extra = await _extract_message_source(source_msg, payload)
            except MathRenderError as exc:
                return None, None, str(exc)
            if not inline.strip() and not extra.strip():
                return (
                    None,
                    None,
                    "No stored render trace or LaTeX/Typst source found "
                    "on that message.",
                )
            tr, png = await self._compile_debug_trace(
                inline,
                mode=mode or inferred_mode,
                user_id=user_id,
                raw_discord_content=source_msg.content,
                attached_text=extra,
                visual_debug=visual_debug,
                trigger_message_id=source_msg.id,
            )
            return tr, png, None

        if trace is None and not target.strip():
            trace = self.render_traces.get_last_for_user(user_id)

        if trace is None:
            return (
                None,
                None,
                "No recent render trace found. Render something with `?tex` / `?typst` "
                "or pass a render ID, message link, or inline formula to `/debug`.",
            )

        overlay_png: bytes | None = None
        if visual_debug:
            src = trace.extracted_snippet or trace.raw_discord_content
            vtrace, vpng = await self._compile_debug_trace(
                src,
                mode=trace.mode,
                user_id=user_id,
                raw_discord_content=trace.raw_discord_content,
                attached_text=trace.attached_text,
                visual_debug=True,
                trigger_message_id=trace.trigger_message_id,
            )
            trace = vtrace
            overlay_png = vpng
        return trace, overlay_png, None

    async def open_debug_from_context_menu(
        self, interaction: discord.Interaction, message: discord.Message
    ) -> None:
        if not can_post(interaction.channel):
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Capyslop isn't enabled in this channel.", ephemeral=True
                )
            return
        try:
            await interaction.response.defer(ephemeral=True)
        except discord.HTTPException:
            return
        trace, png, err = await self.resolve_or_compile_debug_trace(
            interaction.user.id,
            channel=interaction.channel,
            message=message,
            visual_debug=False,
        )
        if err is not None or trace is None:
            with contextlib.suppress(discord.HTTPException):
                await interaction.followup.send(
                    err or "Could not resolve a render trace for that message.",
                    ephemeral=True,
                    allowed_mentions=ui.NONE,
                )
            return
        view = self.build_debug_view(
            trace,
            owner_id=interaction.user.id,
            initial_tab="diagnostics",
            preview_png=png,
        )
        with contextlib.suppress(discord.HTTPException):
            await interaction.followup.send(
                view=view,
                files=view.make_initial_files(),
                ephemeral=True,
                allowed_mentions=ui.NONE,
            )

    async def open_debug_from_slash(
        self,
        interaction: discord.Interaction,
        *,
        target: str = "",
        mode: str = "",
        formula: str = "",
        visual: bool = False,
    ) -> None:
        if not can_post(interaction.channel):
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Capyslop isn't enabled in this channel.", ephemeral=True
                )
            return
        try:
            await interaction.response.defer(ephemeral=True)
        except discord.HTTPException:
            return
        trace, png, err = await self.resolve_or_compile_debug_trace(
            interaction.user.id,
            target=target,
            mode=mode or None,
            formula=formula,
            channel=interaction.channel,
            visual_debug=visual,
        )
        if err is not None or trace is None:
            with contextlib.suppress(discord.HTTPException):
                await interaction.followup.send(
                    err or "No render trace found.",
                    ephemeral=True,
                    allowed_mentions=ui.NONE,
                )
            return
        tab: DebugTab = "warnings" if visual else "diagnostics"
        view = self.build_debug_view(
            trace,
            owner_id=interaction.user.id,
            initial_tab=tab,
            overlay_png=png if visual else None,
            preview_png=None if visual else png,
        )
        if visual and png is not None:
            view.overlay_status = (
                "🎯 **Visual Debug Overlay** — red dashed = outer bounds, "
                "cyan dotted = content/margin box, solid bar = TeX `\\overfullrule`."
            )
            view.build()
        with contextlib.suppress(discord.HTTPException):
            await interaction.followup.send(
                view=view,
                files=view.make_initial_files(),
                ephemeral=True,
                allowed_mentions=ui.NONE,
            )

    async def run_math_render(
        self,
        raw_input: str,
        *,
        mode: str,
        user_id: int | None = None,
        theme: str | None = None,
        math_font: str | None = None,
        text_font: str | None = None,
        attached_text: str = "",
        raw_discord_content: str = "",
        visual_debug: bool = False,
        bypass_cache: bool = False,
    ) -> MathRenderOutput:
        """Render LaTeX/Typst to bare PNG pages (or config/debug view / error)."""
        flag_t, flag_m, flag_f, expr = parse_style_flags(raw_input)
        low = expr.strip().casefold()

        if low in {"style", "styles", "theme", "themes", "font", "fonts"}:
            return MathRenderOutput(card=await self.build_style_studio(user_id or 0))
        if low == "macro" or low == "macros" or low.startswith(("macro ", "macros ")):
            rest = expr.strip().split(None, 1)[1] if " " in expr.strip() else "list"
            return MathRenderOutput(
                card=self._handle_macro_subcommand(user_id or 0, rest)
            )
        if low == "preamble" or low.startswith("preamble "):
            rest = expr.strip().split(None, 1)[1] if " " in expr.strip() else "show"
            return MathRenderOutput(
                card=await self._handle_preamble_subcommand(
                    user_id or 0, mode, rest, attached_text=attached_text
                )
            )
        if low == "debug" or low.startswith(("debug ", "debug\n")):
            rest = expr.strip()[5:].strip()
            uid = user_id or 0
            tr, png, err = await self.resolve_or_compile_debug_trace(
                uid,
                target=rest,
                mode=mode,
                formula=attached_text if attached_text and not rest else "",
                visual_debug=visual_debug,
            )
            if err is not None or tr is None:
                return MathRenderOutput(error=err or "No render trace found.")
            dview = self.build_debug_view(
                tr,
                owner_id=uid,
                initial_tab="warnings" if visual_debug else "diagnostics",
                overlay_png=png if visual_debug else None,
                preview_png=None if visual_debug else png,
            )
            return MathRenderOutput(debug_view=dview, trace=tr, engine=tr.engine)

        source_text = attached_text if attached_text and not expr.strip() else expr
        if attached_text and expr.strip():
            source_text = f"{expr}\n{attached_text}"
        if not source_text.strip():
            return MathRenderOutput(card=await self.build_style_studio(user_id or 0))

        style = self.user_math_style(
            user_id,
            theme=theme or flag_t,
            math_font=math_font or flag_m,
            text_font=text_font or flag_f,
        )
        macros = (
            self.search_store.list_user_macros(user_id) if user_id is not None else {}
        )
        user_preamble = (
            self.search_store.get_user_preamble(user_id, mode)
            if user_id is not None
            else ""
        )
        try:
            res = await render_math_pipeline(
                source_text,
                mode=mode,
                style=style,
                macros=macros,
                user_preamble=user_preamble,
                cache_dir=self.math_cache_dir,
                raw_discord_content=raw_discord_content or raw_input,
                attached_text=attached_text,
                user_id=user_id,
                visual_debug=visual_debug,
                bypass_cache=bypass_cache,
            )
        except MathRenderError as exc:
            trace = exc.trace if isinstance(exc.trace, RenderTrace) else None
            if trace is not None:
                self.render_traces.put(trace)
                return MathRenderOutput(
                    error=format_primary_diagnostic(trace, include_debug_hint=True),
                    engine=trace.engine,
                    trace=trace,
                )
            return MathRenderOutput(error=str(exc))
        trace = res.trace
        if trace is not None:
            self.render_traces.put(trace)
        return MathRenderOutput(png_pages=res.pages, engine=res.engine, trace=trace)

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
        """Backward-compatible wrapper returning a card (used for config/tests)."""
        out = await self.run_math_render(
            raw_input,
            mode=mode,
            user_id=user_id,
            theme=theme,
            math_font=math_font,
            text_font=text_font,
        )
        if out.card is not None:
            return out.card
        if out.error is not None:
            return ui.card(f"📐 {out.error}", ui.ART)
        flag_t, flag_m, flag_f, expr = parse_style_flags(raw_input)
        style = self.user_math_style(
            user_id,
            theme=theme or flag_t,
            math_font=math_font or flag_m,
            text_font=text_font or flag_f,
        )
        return MathRenderCard(
            raw_input=expr,
            mode=mode,
            style=style,
            macros={},
            cache_dir=self.math_cache_dir,
            result=RenderResult(pages=out.png_pages, engine=out.engine, compile_ms=0),
        )

    def _track_render_reply(
        self,
        trigger_id: int,
        reply_msg: discord.Message | None,
        *,
        trace: RenderTrace | None = None,
    ) -> None:
        if trace is not None:
            self.render_traces.bind_messages(
                trace,
                trigger_message_id=trigger_id or None,
                reply_message_id=reply_msg.id if reply_msg is not None else None,
            )
        if reply_msg is None or not trigger_id:
            return
        self._recent_renders[trigger_id] = reply_msg
        self._recent_renders.move_to_end(trigger_id)
        while len(self._recent_renders) > 200:
            self._recent_renders.popitem(last=False)

    async def _send_math_output(
        self,
        ctx: commands.Context[commands.Bot],
        out: MathRenderOutput,
    ) -> discord.Message | None:
        if out.debug_view is not None:
            files = out.debug_view.make_initial_files()
            kwargs: dict[str, Any] = {
                "view": out.debug_view,
                "allowed_mentions": ui.NONE,
            }
            if files:
                kwargs["files"] = files
            try:
                sent = await ctx.reply(**kwargs)
            except discord.HTTPException:
                sent = await ctx.send(**kwargs)
            out.debug_view.message = sent
            return sent
        if out.card is not None:
            make_file = getattr(out.card, "make_initial_file", None)
            initial_file = make_file() if callable(make_file) else None
            await ui.show(
                ctx,
                out.card,
                file=initial_file if isinstance(initial_file, discord.File) else None,
            )
            return out.card.message
        if out.error is not None:
            try:
                return await ctx.reply(out.error[:1950], allowed_mentions=ui.NONE)
            except discord.HTTPException:
                return await ctx.send(out.error[:1950], allowed_mentions=ui.NONE)
        files = out.make_files()
        if not files:
            return None
        try:
            return await ctx.reply(files=files, allowed_mentions=ui.NONE)
        except discord.HTTPException:
            return await ctx.send(files=files, allowed_mentions=ui.NONE)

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
        try:
            inline, extra = await _extract_message_source(after, payload)
        except MathRenderError as exc:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await reply_msg.edit(
                    content=str(exc)[:1950],
                    attachments=[],
                    view=None,
                    allowed_mentions=ui.NONE,
                )
            return
        out = await self.run_math_render(
            inline,
            mode=mode,
            user_id=after.author.id,
            attached_text=extra,
            raw_discord_content=after.content,
        )
        if out.trace is not None:
            self.render_traces.bind_messages(
                out.trace,
                trigger_message_id=after.id,
                reply_message_id=reply_msg.id,
            )
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            if out.png_pages:
                await reply_msg.edit(
                    content="",
                    attachments=out.make_files(),
                    view=None,
                    allowed_mentions=ui.NONE,
                )
            elif out.error is not None:
                await reply_msg.edit(
                    content=out.error[:1950],
                    attachments=[],
                    view=None,
                    allowed_mentions=ui.NONE,
                )
            elif out.debug_view is not None:
                await reply_msg.edit(
                    content=None,
                    view=out.debug_view,
                    attachments=out.debug_view.make_initial_files(),
                    allowed_mentions=ui.NONE,
                )
                out.debug_view.message = reply_msg
            elif out.card is not None:
                make_file = getattr(out.card, "make_initial_file", None)
                initial_file = make_file() if callable(make_file) else None
                files = [initial_file] if isinstance(initial_file, discord.File) else []
                await reply_msg.edit(
                    content=None,
                    view=out.card,
                    attachments=files,
                    allowed_mentions=ui.NONE,
                )
                out.card.message = reply_msg

    @commands.Cog.listener("on_message_delete")
    async def on_math_message_delete(self, message: discord.Message) -> None:
        reply_msg = self._recent_renders.pop(message.id, None)
        if reply_msg is None:
            return
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await reply_msg.delete()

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
        brief="Search math, CS, physics, and reference databases (plus SymPy CAS).",
        help=(
            "Search math, CS, and reference databases "
            "(plus local SymPy CAS and NSFW-only `!ud`).\n"
            "Sources: OEIS, LMFDB, π-Base, Stacks, nLab, Loogle, arXiv, zbMATH, "
            "DLMF, GroupNames, Wiki, and more.\n"
            "Examples: `?s A000108`, `?s compact + ~metrizable`, `?s Tag 001A`, "
            "`?s integrate x^2*exp(x) dx`, `?s sources`."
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
        brief="Render LaTeX (text mode by default) directly as clean PNG image(s).",
        help=(
            "Render LaTeX in text mode (`$...$` for inline math, `$$...$$`/`\\[...\\]` "
            "or environments for display math/diagrams) directly as plain PNGs.\n"
            "Supports long documents (attach `.tex` up to 64 KB, fenced code blocks, "
            "full `\\documentclass` pastes, reply-to-message, edit-in-place).\n"
            "Config: `?tex style` (themes/fonts), `?tex preamble set …` (no approval "
            "needed), `?tex macro add \\R \\mathbb{R}`, `?tex debug [formula|id]`."
        ),
    )
    async def render_latex_cmd(
        self, ctx: commands.Context[commands.Bot], *, formula: str = ""
    ) -> None:
        try:
            inline, extra = await _extract_message_source(ctx.message, formula)
        except MathRenderError as exc:
            msg = await self._send_math_output(ctx, MathRenderOutput(error=str(exc)))
            self._track_render_reply(ctx.message.id, msg)
            return
        out = await self.run_math_render(
            inline,
            mode="latex",
            user_id=ctx.author.id,
            attached_text=extra,
            raw_discord_content=ctx.message.content,
        )
        msg = await self._send_math_output(ctx, out)
        self._track_render_reply(ctx.message.id, msg, trace=out.trace)

    @commands.command(
        name="typst",
        aliases=["typ"],
        brief="Render Typst (text mode by default) directly as clean PNG image(s).",
        help=(
            "Render native Typst in text mode (`$...$` for math, `= Heading`, "
            "`#diagram(...)`, `#prooftree(...)`) directly as plain PNG image(s).\n"
            "Supports long `.typ` file uploads (up to 64 KB), edit-in-place, "
            "`?typst style`, `?typst preamble set …`, `?typst debug [formula|id]`."
        ),
    )
    async def render_typst_cmd(
        self, ctx: commands.Context[commands.Bot], *, formula: str = ""
    ) -> None:
        try:
            inline, extra = await _extract_message_source(ctx.message, formula)
        except MathRenderError as exc:
            msg = await self._send_math_output(ctx, MathRenderOutput(error=str(exc)))
            self._track_render_reply(ctx.message.id, msg)
            return
        out = await self.run_math_render(
            inline,
            mode="typst",
            user_id=ctx.author.id,
            attached_text=extra,
            raw_discord_content=ctx.message.content,
        )
        msg = await self._send_math_output(ctx, out)
        self._track_render_reply(ctx.message.id, msg, trace=out.trace)

    @commands.command(
        name="debug",
        aliases=["texdebug", "typstdebug"],
        brief="Inspect LaTeX/Typst diagnostics, warnings, wrapped source, and layout.",
        help=(
            "Open the interactive LaTeX & Typst render debugger for your most recent "
            "render, a replied-to message, link/ID, or trace ID (`r-xxxxxxxx`).\n"
            "Tip: Use `/debug` or right-click any render → Apps → **Debug Render** "
            "for a private ephemeral view with bbox overlays and edit-in-place."
        ),
    )
    async def debug_render_cmd(
        self, ctx: commands.Context[commands.Bot], *, target: str = ""
    ) -> None:
        ref_msg: discord.Message | None = None
        if not target.strip() and ctx.message.reference is not None:
            resolved = ctx.message.reference.resolved
            if isinstance(resolved, discord.Message):
                ref_msg = resolved
            elif ctx.message.reference.message_id is not None:
                with contextlib.suppress(discord.NotFound, discord.HTTPException):
                    ref_msg = await ctx.channel.fetch_message(
                        ctx.message.reference.message_id
                    )
        tr, png, err = await self.resolve_or_compile_debug_trace(
            ctx.author.id,
            target=target,
            channel=ctx.channel,
            message=ref_msg,
            visual_debug=False,
        )
        if err is not None or tr is None:
            await self._send_math_output(
                ctx, MathRenderOutput(error=err or "No render trace found.")
            )
            return
        view = self.build_debug_view(
            tr,
            owner_id=ctx.author.id,
            initial_tab="diagnostics",
            preview_png=png,
        )
        await self._send_math_output(ctx, MathRenderOutput(debug_view=view, trace=tr))
