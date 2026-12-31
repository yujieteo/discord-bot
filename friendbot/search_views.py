"""Interactive Discord UI cards and views for universal search and math rendering."""

from __future__ import annotations

import asyncio
import contextlib
import io
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast, override

import discord

from friendbot import ui
from friendbot.limits import can_post
from friendbot.math_debug import RenderTrace
from friendbot.math_debug_ui import MathDebugView
from friendbot.math_engine import RenderResult, render_math_pipeline
from friendbot.math_themes import (
    MATH_FONTS,
    MATH_THEMES,
    TEXT_FONTS,
    MathRenderError,
    MathStyle,
    resolve_math_style,
)
from friendbot.search_math import (
    needs_typst_render,
    render_typst_png,
    render_user_math_png,
)
from friendbot.search_sources import SearchHit, SearchResponse
from friendbot.search_store import SearchStore
from friendbot.speculate import default_governor

MAX_PAGE_CHARS = 3600

STUDIO_SAMPLE_LATEX = (
    r"Theorem (Euler & Riemann). For $\operatorname{Re}(s) > 1$:"
    r"$$\zeta(s) = \sum_{n=1}^{\infty} \frac{1}{n^s} = \prod_{p} \frac{1}{1 - p^{-s}}, "
    r"\qquad \int_0^\infty \frac{x^3}{e^x - 1}\,dx = \frac{\pi^4}{15}$$"
    r"Sheaf $\mathcal{O}_X \to \mathbb{Q}$ on $\operatorname{Spec}(A)$."
)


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


def _search_facade_hook[HookT](name: str, default: HookT) -> HookT:
    mod = sys.modules.get("friendbot.search")
    if mod is None:
        return default
    candidate: object = getattr(mod, name, None)
    return cast(HookT, candidate) if callable(candidate) else default


async def _defer_component_interaction(interaction: discord.Interaction) -> bool:
    check_post = _search_facade_hook("can_post", can_post)
    if not check_post(interaction.channel):
        await ui.deny_interaction(
            interaction, "Capyslop isn't enabled in this channel."
        )
        return False
    try:
        await interaction.response.defer()
    except discord.InteractionResponded:
        return True
    except (discord.NotFound, discord.HTTPException):
        return False
    return True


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

    def _save_style_selection(
        self,
        user_id: int,
        *,
        theme: str | None,
        math_font: str | None,
        text_font: str | None,
    ) -> MathStyle:
        if theme is not None and math_font is None and text_font is None:
            _, cur_m, cur_f = self.search_store.get_user_math_style(user_id)
            t_k, m_k, f_k = self.search_store.set_user_math_style(
                user_id, theme=theme, math_font=cur_m or "", text_font=cur_f or ""
            )
        else:
            t_k, m_k, f_k = self.search_store.set_user_math_style(
                user_id, theme=theme, math_font=math_font, text_font=text_font
            )
        return resolve_math_style(theme=t_k, math_font=m_k, text_font=f_k)

    async def apply_change(
        self,
        interaction: discord.Interaction,
        *,
        theme: str | None = None,
        math_font: str | None = None,
        text_font: str | None = None,
    ) -> None:
        if not await _defer_component_interaction(interaction):
            return
        new_style = self._save_style_selection(
            interaction.user.id,
            theme=theme,
            math_font=math_font,
            text_font=text_font,
        )
        header = (
            f"{new_style.theme.name} · {new_style.math_font.label} "
            f"+ {new_style.text_font.label}"
        )
        try:
            render_fn = _search_facade_hook(
                "render_user_math_png", render_user_math_png
            )
            png = await render_fn(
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
        check_post = _search_facade_hook("can_post", can_post)
        if not check_post(interaction.channel):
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
        if not await _defer_component_interaction(interaction):
            return
        new_style = resolve_math_style(
            theme=theme,
            math_font=self.style.math_font.key,
            text_font=self.style.text_font.key,
        )
        try:
            pipeline_fn = _search_facade_hook(
                "render_math_pipeline", render_math_pipeline
            )
            new_res = await pipeline_fn(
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

    def _next_unrendered_math_page(self) -> int | None:
        for cand in (self.page, self.page + 1):
            if (
                0 <= cand < len(self.page_math)
                and self.page_math[cand]
                and cand not in self._rendered_pages
            ):
                return cand
        return None

    def _schedule_math_prefetch(self) -> None:
        """Speculatively pre-render at most 1 upcoming math page (pure, read-only)."""
        if self.closed or not self.page_math:
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        target_page = self._next_unrendered_math_page()
        if target_page is None:
            return
        formulas = list(self.page_math[target_page])
        style = self.style
        key = self._math_spec_key(target_page, style)
        default_governor().submit(
            "search.page_math",
            key,
            lambda f=formulas, st=style: _search_facade_hook(
                "render_typst_png", render_typst_png
            )(f, style=st, cache_dir=self.cache_dir),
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
        check_post = _search_facade_hook("can_post", can_post)
        if not check_post(interaction.channel):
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

    def _resolve_active_style(self, user_id: int) -> MathStyle | None:
        if self.search_store is None:
            return self.style
        t_k, m_k, f_k = self.search_store.get_user_math_style(user_id)
        if t_k or m_k or f_k:
            return resolve_math_style(theme=t_k, math_font=m_k, text_font=f_k)
        return self.style

    async def _fetch_page_png(self, active_style: MathStyle | None) -> bytes | None:
        png = self._rendered_pages.get(self.page)
        if png is not None:
            return png
        spec_key = self._math_spec_key(self.page, active_style)
        got = await default_governor().consume(
            spec_key,
            scope=self._spec_scope,
            expected_epoch=self._spec_epoch,
        )
        if isinstance(got, bytes) and got:
            return got
        render_fn = _search_facade_hook("render_typst_png", render_typst_png)
        return await render_fn(
            self.page_math[self.page],
            style=active_style,
            cache_dir=self.cache_dir,
        )

    async def render_current_math(self, interaction: discord.Interaction) -> None:
        if self.page >= len(self.page_math) or not self.page_math[self.page]:
            return
        if not await _defer_component_interaction(interaction):
            return
        active_style = self._resolve_active_style(interaction.user.id)
        png = await self._fetch_page_png(active_style)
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


def extract_hit_formulas(hit: SearchHit) -> list[str]:
    if not hit.raw_math:
        return []
    return [ln.strip() for ln in hit.raw_math.splitlines() if ln.strip()][:3]


def should_auto_render_hit(hit: SearchHit) -> bool:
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
        topics.append(f"{hit.source_label}: {hit.title}"[:95])
        page_math.append(extract_hit_formulas(hit))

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
