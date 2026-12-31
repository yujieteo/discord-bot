"""Discord-native ephemeral debug inspector UI for LaTeX & Typst renders."""
# ruff: noqa: RUF001

from __future__ import annotations

import contextlib
import io
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Literal, override

import discord

from friendbot import ui
from friendbot.limits import can_post
from friendbot.math_debug import (
    DISCORD_TEXT_DISPLAY_LIMIT,
    RenderTrace,
    clamp_discord_text,
    format_wrapped_source_annotated,
    safe_code_block,
)
from friendbot.math_engine import RenderResult

DebugTab = Literal["diagnostics", "warnings", "input", "wrapped", "pipeline"]

DEBUG_TABS: tuple[tuple[DebugTab, str, str], ...] = (
    ("diagnostics", "Mapped Diagnostics", "Remapped errors, hints, and fault stage"),
    (
        "warnings",
        "Warnings & Visual Overlay",
        "Silent warnings, fonts, and layout bbox",
    ),
    (
        "input",
        "Input Diff (Discord vs Compiler)",
        "Raw bytes, unwrapping, and anomalies",
    ),
    ("wrapped", "Wrapped Source", "Materialized .tex/.typ with line markers"),
    ("pipeline", "Pipeline & Timings", "Stage timings, exit codes, DPI, and argv"),
)

_MESSAGE_LINK_RE = re.compile(
    r"https?://(?:(?:ptb|canary)\.)?discord(?:app)?\.com/channels/\d+/(\d+)/(\d+)"
)
_SNOWFLAKE_RE = re.compile(r"^\d{15,22}$")
_RENDER_ID_RE = re.compile(r"^r-[0-9a-f]{6,16}$", re.I)

_FAULT_LABELS: dict[str, str] = {
    "none": "OK",
    "input": "Input Validation",
    "preamble": "Preamble Error",
    "compile": "Compiler Error",
    "rasterize": "Rasterizer Failure",
    "bounds": "Canvas Bounds Exceeded",
    "sandbox_timeout": "Sandbox Timeout",
    "sandbox_oom": "Sandbox OOM (SIGKILL)",
}


@dataclass(frozen=True, slots=True)
class ParsedDebugTarget:
    render_id: str | None = None
    channel_id: int | None = None
    message_id: int | None = None


def parse_debug_target(raw: str) -> ParsedDebugTarget:
    """Parse a render ID (`r-xxxxxxxx`), message link, or message snowflake."""
    s = raw.strip()
    if not s:
        return ParsedDebugTarget()
    if _RENDER_ID_RE.fullmatch(s):
        return ParsedDebugTarget(render_id=s.lower())
    m_link = _MESSAGE_LINK_RE.search(s)
    if m_link:
        return ParsedDebugTarget(
            channel_id=int(m_link.group(1)),
            message_id=int(m_link.group(2)),
        )
    if _SNOWFLAKE_RE.fullmatch(s):
        return ParsedDebugTarget(message_id=int(s))
    return ParsedDebugTarget()


def infer_message_render_spec(content: str) -> tuple[str, str]:
    """Infer `(mode, payload)` from a Discord message (`?tex`/`?typst`/fences/auto)."""
    text = content.strip()
    low = text.casefold()
    for pfx, mode in (
        ("?tex debug", "latex"),
        ("?latex debug", "latex"),
        ("?typst debug", "typst"),
        ("?typ debug", "typst"),
        ("?tex", "latex"),
        ("?latex", "latex"),
        ("?typst", "typst"),
        ("?typ", "typst"),
    ):
        if low == pfx:
            return mode, ""
        if low.startswith((pfx + " ", pfx + "\n")):
            return mode, text[len(pfx) :].strip()

    m_fence = re.match(r"^```([A-Za-z0-9_-]+)\s*\n", text)
    if m_fence:
        lang = m_fence.group(1).casefold()
        if lang in {"typ", "typst"}:
            return "typst", text
        if lang in {"tex", "latex"}:
            return "latex", text

    # Heuristic fallback when right-clicking a plain message
    if re.search(r"^\s*#(?:set|show|let|import|diagram|prooftree)\b", text, re.M):
        return "typst", text
    return "latex", text


def build_trace_log_files(trace: RenderTrace) -> list[discord.File]:
    """Build redacted downloadable `.log` and wrapped source attachments."""
    header = [
        f"=== Render Trace {trace.render_id} ===",
        f"status: {trace.status} | fault_stage: {trace.fault_stage}",
        f"mode: {trace.mode} | engine: {trace.engine} | "
        f"version: {trace.engine_version or 'n/a'}",
        f"cached: {trace.cached} | visual_debug: {trace.visual_debug} | "
        f"paginated: {trace.paginated}",
        f"style: {trace.style_summary}",
        f"dpi: {trace.dpi} | total_ms: {trace.total_ms}",
        f"page_dimensions_px: {list(trace.page_dimensions)}",
        f"pdf_page_boxes: {list(trace.pdf_page_boxes)}",
        f"argv: {' '.join(trace.invocation_argv) or '(none)'}",
        "",
        "=== Stages ===",
        *[
            f"- {st.stage}: {'ok' if st.ok else 'FAIL'} ({st.ms}ms"
            + (f", rc={st.exit_code}" if st.exit_code is not None else "")
            + (f", sig={st.signal_name}" if st.signal_name else "")
            + (f", {st.detail}" if st.detail else "")
            + ")"
            for st in trace.stages
        ],
        "",
        "=== Remapped Diagnostics ===",
        *(
            [
                f"[{d.severity.upper()}][{d.origin}][{d.location_label()}] {d.message}"
                + (f" | hint: {d.hints[0]}" if d.hints else "")
                for d in (*trace.diagnostics, *trace.input_anomalies)
            ]
            or ["(none)"]
        ),
        "",
        "=== Redacted Compiler Log ===",
        trace.redacted_log
        or "(no raw engine log captured — cache hit or early validation)",
        "",
    ]
    log_bytes = "\n".join(header).encode("utf-8", errors="replace")
    files = [
        discord.File(io.BytesIO(log_bytes), filename=f"trace-{trace.render_id}.log")
    ]
    if trace.wrapped_source:
        ext = (
            "typ" if trace.mode == "typst" or trace.engine == "Typst · MiTeX" else "tex"
        )
        src_text = format_wrapped_source_annotated(trace) + "\n"
        files.append(
            discord.File(
                io.BytesIO(src_text.encode("utf-8", errors="replace")),
                filename=f"wrapped-{trace.render_id}.{ext}",
            )
        )
    return files


def render_debug_tab_text(
    trace: RenderTrace,
    tab: DebugTab,
    *,
    diff_note: str = "",
    overlay_status: str = "",
) -> str:
    """Format a Discord-budgeted Components v2 TextDisplay body for `tab`."""
    badge = (
        "✅ OK"
        if trace.status == "ok"
        else f"❌ {_FAULT_LABELS.get(trace.fault_stage, trace.fault_stage)}"
    )
    flags: list[str] = []
    if trace.cached:
        flags.append("cached")
    if trace.visual_debug:
        flags.append("visual-debug")
    if trace.paginated:
        flags.append("paginated")
    flag_str = f" ({', '.join(flags)})" if flags else ""
    header = (
        f"🔬 **Render Debug · `{trace.render_id}`** — {badge}\n"
        f"-# {trace.engine}{flag_str} · {trace.total_ms} ms · {trace.style_summary}"
    )
    if diff_note:
        header = f"{header}\n{diff_note}"

    if tab == "diagnostics":
        lines = [header, ""]
        errs = trace.errors
        warns = trace.warnings
        if errs:
            lines.append(f"**Mapped Errors ({len(errs)})**")
            for idx, d in enumerate(errs[:4], start=1):
                lines.append(
                    f"{idx}. **[{d.origin}] {d.location_label()}**: {d.message[:260]}"
                )
                if d.source_excerpt:
                    lines.append(safe_code_block(d.source_excerpt, max_chars=360))
                if d.hints:
                    lines.append(f"-# Hint: {d.hints[0][:220]}")
                if d.trace:
                    lines.append("-# Trace: " + " → ".join(t[:90] for t in d.trace[:3]))
            if len(errs) > 4:
                lines.append(
                    f"-# +{len(errs) - 4} additional error(s) — click **Download Log**."
                )
        elif trace.status == "error":
            fault_lbl = _FAULT_LABELS.get(trace.fault_stage, trace.fault_stage)
            lines.append(f"**Failure ({fault_lbl})**")
            lines.append(
                trace.error_summary[:500] or "Render failed with no parsed diagnostic."
            )
        else:
            lines.append("**No compiler errors.**")
            if trace.cached:
                lines.append(
                    "-# Served from PNG cache — click **Fresh Compile** for live "
                    "compiler warnings and full `.log` output."
                )

        if warns:
            lines.append("")
            lines.append(f"**Warnings ({len(warns)})**")
            for w in warns[:3]:
                lines.append(f"• `{w.location_label()}`: {w.message[:200]}")
            if len(warns) > 3:
                lines.append(
                    f"-# +{len(warns) - 3} more — open **Warnings & Visual Overlay**."
                )

        if trace.input_anomalies:
            lines.append("")
            lines.append(
                f"**Discord Input Anomalies ({len(trace.input_anomalies)})** — "
                "switch to *Input Diff* for details:"
            )
            for a in trace.input_anomalies[:2]:
                lines.append(f"• `{a.location_label()}`: {a.message[:180]}")

        return clamp_discord_text("\n".join(lines), limit=DISCORD_TEXT_DISPLAY_LIMIT)

    if tab == "warnings":
        lines = [header, ""]
        if overlay_status:
            lines.append(overlay_status)
            lines.append("")
        warns = trace.warnings
        if warns:
            lines.append(f"**Engine Warnings ({len(warns)})**")
            for w in warns[:6]:
                tag = w.code or w.origin
                lines.append(f"• **[{tag}]** `{w.location_label()}`: {w.message[:220]}")
                if w.hints:
                    lines.append(f"  -# {w.hints[0][:180]}")
        else:
            lines.append("**Engine Warnings:** none detected.")
            if trace.cached:
                lines.append(
                    "-# Cached renders skip the compiler; click **Fresh Compile** "
                    "or **Visual Overlay** to inspect live warnings."
                )

        lines.append("")
        lines.append("**Layout & Geometry**")
        if trace.page_dimensions:
            dims_s = ", ".join(
                f"p{i}: {w}×{h}px"
                for i, (w, h) in enumerate(trace.page_dimensions, start=1)
            )
            lines.append(f"• PNG canvas: `{dims_s}` @ `{trace.dpi} dpi`")
        else:
            lines.append(f"• PNG canvas: *(none produced)* · target `{trace.dpi} dpi`")
        if trace.pdf_page_boxes:
            lines.append(
                f"• PDF page box (`pdfinfo`): `{', '.join(trace.pdf_page_boxes[:4])}`"
            )
        lines.append(
            "-# Visual Overlay renders dashed red outer bounds, dotted cyan "
            "margin/content guides, and TeX `\\overfullrule=6pt` bars."
        )
        return clamp_discord_text("\n".join(lines), limit=DISCORD_TEXT_DISPLAY_LIMIT)

    if tab == "input":
        lines = [header, ""]
        raw_bytes = len(trace.raw_discord_content.encode("utf-8"))
        ext_bytes = len(trace.extracted_snippet.encode("utf-8"))
        lines.append(
            f"**Raw Discord Input** "
            f"({len(trace.raw_discord_content)} chars / {raw_bytes} B)"
        )
        lines.append(
            safe_code_block(
                trace.raw_discord_content or "(empty)",
                lang="",
                max_chars=750,
            )
        )
        lines.append(
            f"**Extracted Compiler Snippet** "
            f"({len(trace.extracted_snippet)} chars / {ext_bytes} B)"
        )
        lang = "typst" if trace.mode == "typst" else "tex"
        lines.append(
            safe_code_block(
                trace.extracted_snippet or "(empty)",
                lang=lang,
                max_chars=850,
            )
        )
        if trace.expanded_snippet and trace.expanded_snippet != trace.extracted_snippet:
            lines.append("**After User Macro Expansion**")
            lines.append(
                safe_code_block(trace.expanded_snippet, lang=lang, max_chars=550)
            )
        if trace.input_anomalies:
            lines.append(f"**Detected Input Anomalies ({len(trace.input_anomalies)})**")
            for a in trace.input_anomalies[:5]:
                lines.append(f"• `{a.location_label()}`: {a.message[:200]}")
                if a.source_excerpt:
                    lines.append(safe_code_block(a.source_excerpt, max_chars=260))
                if a.hints:
                    lines.append(f"  -# {a.hints[0][:180]}")
        else:
            lines.append(
                "**Detected Input Anomalies:** none (clean delimiters & Unicode)."
            )
        return clamp_discord_text("\n".join(lines), limit=DISCORD_TEXT_DISPLAY_LIMIT)

    if tab == "wrapped":
        lmap = trace.line_map
        span_bits = [f"user body: lines `{lmap.user_start}–{lmap.user_end}`"]
        if lmap.user_preamble_start is not None and lmap.user_preamble_end is not None:
            span_bits.append(
                f"user preamble: `{lmap.user_preamble_start}–{lmap.user_preamble_end}`"
            )
        if lmap.doc_preamble_start is not None and lmap.doc_preamble_end is not None:
            span_bits.append(
                f"doc preamble: `{lmap.doc_preamble_start}–{lmap.doc_preamble_end}`"
            )
        annotated = format_wrapped_source_annotated(trace)
        lang = (
            "typst"
            if trace.mode == "typst" or trace.engine == "Typst · MiTeX"
            else "tex"
        )
        lines = [
            header,
            "-# Regions (`W`=wrapper, `P`=user preamble, `D`=doc preamble, "
            "`U`=user): " + " · ".join(span_bits),
            safe_code_block(annotated, lang=lang, max_chars=3100),
        ]
        return clamp_discord_text("\n".join(lines), limit=DISCORD_TEXT_DISPLAY_LIMIT)

    # tab == "pipeline"
    lines = [header, ""]
    lines.append("**Stage Breakdown**")
    if trace.stages:
        for st in trace.stages:
            mark = "✅" if st.ok else "❌"
            meta = [f"{st.ms} ms"]
            if st.exit_code is not None:
                meta.append(f"exit={st.exit_code}")
            if st.signal_name:
                meta.append(f"sig={st.signal_name}")
            if st.detail:
                meta.append(st.detail[:90])
            lines.append(f"• {mark} **{st.stage}** — {' · '.join(meta)}")
    else:
        lines.append("• *(no stage timings recorded)*")

    lines.append("")
    lines.append("**Environment & Artifacts**")
    lines.append(
        f"• Engine version: `{trace.engine_version or '(cached / not probed)'}`"
    )
    lines.append(
        f"• Preambles: user={len(trace.user_preamble)} chars, "
        f"doc={len(trace.doc_preamble)} chars"
    )
    if trace.page_dimensions:
        dims_s = ", ".join(f"{w}×{h}px" for w, h in trace.page_dimensions)
        n_pg = len(trace.page_dimensions)
        lines.append(f"• Output pages: {n_pg} (`{dims_s}` @ `{trace.dpi} dpi`)")
    if trace.pdf_page_boxes:
        lines.append(f"• PDF page boxes: `{', '.join(trace.pdf_page_boxes[:4])}`")
    if trace.invocation_argv:
        lines.append("**Redacted Invocation**")
        lines.append(safe_code_block(" ".join(trace.invocation_argv), max_chars=650))
    return clamp_discord_text("\n".join(lines), limit=DISCORD_TEXT_DISPLAY_LIMIT)


def _format_diff_note(prev: RenderTrace, curr: RenderTrace) -> str:
    pe, ce = len(prev.errors), len(curr.errors)
    pw, cw = len(prev.warnings), len(curr.warnings)
    return (
        f"Δ **Re-run diff:** errors `{pe} → {ce}` · warnings `{pw} → {cw}` · "
        f"status `{prev.status} → {curr.status}` (`{curr.total_ms} ms`)"
    )


RecompileFn = Callable[
    [str, str, bool, bool],
    Awaitable[tuple[RenderResult | None, RenderTrace]],
]


class _DebugTabSelect(discord.ui.Select["MathDebugView"]):
    def __init__(self, current: DebugTab) -> None:
        options = [
            discord.SelectOption(
                label=label[:100],
                value=key,
                description=desc[:100],
                default=(key == current),
            )
            for key, label, desc in DEBUG_TABS
        ]
        super().__init__(placeholder="Inspect debug view…", options=options)

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        view = self.view
        if view is None:
            return
        selected = self.values[0]
        if selected in {"diagnostics", "warnings", "input", "wrapped", "pipeline"}:
            view.tab = selected  # type: ignore[assignment]
        view.build()
        await view._edit_interaction(interaction)


class MathDebugEditModal(discord.ui.Modal):
    """Modal for tight-loop edit & ephemeral re-run inside the debug inspector."""

    def __init__(self, view: MathDebugView) -> None:
        super().__init__(title="Edit & Re-run Snippet", timeout=ui.TIMEOUT)
        self.debug_view = view
        self.mode_input: discord.ui.TextInput[MathDebugEditModal] = (
            discord.ui.TextInput(
                label="Mode (latex or typst)",
                default=view.trace.mode,
                max_length=16,
                required=True,
            )
        )
        snippet_default = (
            view.trace.extracted_snippet or view.trace.raw_discord_content
        )[:4000]
        self.code_input: discord.ui.TextInput[MathDebugEditModal] = (
            discord.ui.TextInput(
                label="LaTeX / Typst source",
                style=discord.TextStyle.paragraph,
                default=snippet_default,
                max_length=4000,
                required=True,
            )
        )
        self.add_item(self.mode_input)
        self.add_item(self.code_input)

    @override
    async def on_submit(self, interaction: discord.Interaction) -> None:
        raw_mode = self.mode_input.value.strip().casefold()
        mode = "typst" if raw_mode in {"typst", "typ"} else "latex"
        new_src = self.code_input.value
        await self.debug_view.apply_modal_edit(interaction, mode=mode, source=new_src)

    @override
    async def on_error(
        self, interaction: discord.Interaction, error: Exception, /
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            message="⚠️ Could not re-run that math snippet — try again.",
        )


class _EditRerunButton(discord.ui.Button["MathDebugView"]):
    def __init__(self) -> None:
        super().__init__(label="Edit & Re-run", style=ui.PRIMARY)

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        view = self.view
        if view is None:
            return
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.send_modal(MathDebugEditModal(view))


class _VisualOverlayButton(discord.ui.Button["MathDebugView"]):
    def __init__(self, *, active: bool) -> None:
        super().__init__(
            label="Refresh Overlay" if active else "Visual Overlay",
            style=ui.SECONDARY,
        )

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        view = self.view
        if view is None:
            return
        await view.run_visual_overlay(interaction)


class _FreshCompileButton(discord.ui.Button["MathDebugView"]):
    def __init__(self) -> None:
        super().__init__(label="Fresh Compile", style=ui.SECONDARY)

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        view = self.view
        if view is None:
            return
        await view.run_fresh_compile(interaction)


class _DownloadLogButton(discord.ui.Button["MathDebugView"]):
    def __init__(self) -> None:
        super().__init__(label="Download Log", style=ui.SECONDARY)

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        view = self.view
        if view is None:
            return
        files = build_trace_log_files(view.trace)
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.send_message(
                content=(
                    f"Redacted debug bundle for `{view.trace.render_id}` "
                    f"({len(files)} file(s))."
                ),
                files=files,
                ephemeral=True,
                allowed_mentions=ui.NONE,
            )


class _PostFixedButton(discord.ui.Button["MathDebugView"]):
    def __init__(self) -> None:
        super().__init__(label="Post Fixed PNG", style=discord.ButtonStyle.success)

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        view = self.view
        if view is None or not view.edited_pages:
            await ui.deny_interaction(
                interaction, "No edited render is ready to post yet."
            )
            return
        if not can_post(interaction.channel):
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Capyslop isn't enabled in this channel.", ephemeral=True
                )
            return
        files = [
            discord.File(
                io.BytesIO(p),
                filename="render.png"
                if len(view.edited_pages) == 1
                else f"render-p{i}.png",
            )
            for i, p in enumerate(view.edited_pages, start=1)
        ]
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.send_message(
                files=files, ephemeral=False, allowed_mentions=ui.NONE
            )


class MathDebugView(discord.ui.LayoutView):
    """Ephemeral tabbed Components v2 inspector for LaTeX & Typst renders."""

    def __init__(
        self,
        trace: RenderTrace,
        *,
        owner_id: int,
        recompile_fn: RecompileFn | None = None,
        initial_tab: DebugTab = "diagnostics",
        overlay_png: bytes | None = None,
        preview_png: bytes | None = None,
    ) -> None:
        super().__init__(timeout=ui.TIMEOUT)
        self.trace = trace
        self.owner_id = owner_id
        self.recompile_fn = recompile_fn
        self.tab: DebugTab = initial_tab
        self.overlay_png: bytes | None = overlay_png
        self.preview_png: bytes | None = preview_png
        self.edited_pages: tuple[bytes, ...] = ()
        self.diff_note: str = ""
        self.overlay_status: str = ""
        self.message: discord.Message | None = None
        self.build()

    def _active_png(self) -> tuple[str, bytes] | None:
        if self.tab == "warnings" and self.overlay_png is not None:
            return "debug-overlay.png", self.overlay_png
        if self.tab == "diagnostics" and self.preview_png is not None:
            return "debug-preview.png", self.preview_png
        return None

    def make_initial_files(self) -> list[discord.File]:
        active = self._active_png()
        if active is None:
            return []
        fname, data = active
        return [discord.File(io.BytesIO(data), filename=fname)]

    def build(self) -> None:
        self.clear_items()
        accent = ui.ART if self.trace.status == "ok" else 0xE5534B
        body = render_debug_tab_text(
            self.trace,
            self.tab,
            diff_note=self.diff_note,
            overlay_status=self.overlay_status,
        )
        parts: list[discord.ui.Item[MathDebugView]] = [
            discord.ui.TextDisplay(body),
        ]
        active = self._active_png()
        if active is not None:
            fname, _ = active
            parts.append(
                discord.ui.MediaGallery(
                    discord.MediaGalleryItem(f"attachment://{fname}")
                )
            )
        parts.append(discord.ui.Separator(visible=False))
        parts.append(discord.ui.ActionRow(_DebugTabSelect(self.tab)))
        buttons: list[discord.ui.Button[MathDebugView]] = []
        if self.recompile_fn is not None:
            buttons.append(_EditRerunButton())
            buttons.append(_VisualOverlayButton(active=self.overlay_png is not None))
            buttons.append(_FreshCompileButton())
        buttons.append(_DownloadLogButton())
        if self.edited_pages:
            buttons.append(_PostFixedButton())
        parts.append(discord.ui.ActionRow(*buttons[: ui.ROW]))
        self.add_item(discord.ui.Container(*parts, accent_colour=accent))

    @override
    async def interaction_check(self, interaction: discord.Interaction, /) -> bool:
        if self.owner_id and interaction.user.id != self.owner_id:
            return await ui.deny_interaction(
                interaction,
                "Open your own private debug inspector via right-click → "
                "Apps → **Debug Render** (or `/debug`).",
            )
        return True

    @override
    async def on_error(
        self,
        interaction: discord.Interaction,
        error: Exception,
        item: discord.ui.Item[MathDebugView],
        /,
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            item,
            message="⚠️ That debug inspector action failed — try again.",
        )

    async def _edit_interaction(
        self,
        interaction: discord.Interaction,
        *,
        already_deferred: bool = False,
    ) -> None:
        files = self.make_initial_files()
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            if already_deferred:
                await interaction.edit_original_response(
                    view=self,
                    attachments=files,
                    allowed_mentions=ui.NONE,
                )
            else:
                await interaction.response.edit_message(
                    view=self,
                    attachments=files,
                    allowed_mentions=ui.NONE,
                )

    async def apply_modal_edit(
        self,
        interaction: discord.Interaction,
        *,
        mode: str,
        source: str,
    ) -> None:
        if self.recompile_fn is None:
            await ui.deny_interaction(
                interaction, "Live recompilation is unavailable for this debug view."
            )
            return
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.defer(ephemeral=True)
        prev = self.trace
        res, new_trace = await self.recompile_fn(source, mode, False, True)
        self.trace = new_trace
        self.diff_note = _format_diff_note(prev, new_trace)
        self.overlay_png = None
        self.overlay_status = ""
        if res is not None and res.pages:
            self.edited_pages = res.pages
            self.preview_png = res.pages[0]
        else:
            self.edited_pages = ()
            self.preview_png = None
        self.tab = "diagnostics"
        self.build()
        await self._edit_interaction(interaction, already_deferred=True)

    async def run_visual_overlay(self, interaction: discord.Interaction) -> None:
        if self.recompile_fn is None:
            await ui.deny_interaction(
                interaction, "Live recompilation is unavailable for this debug view."
            )
            return
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.defer(ephemeral=True)
        src = self.trace.extracted_snippet or self.trace.raw_discord_content
        res, vtrace = await self.recompile_fn(src, self.trace.mode, True, True)
        if res is not None and res.pages:
            self.trace = vtrace
            self.overlay_png = res.pages[0]
            self.overlay_status = (
                "🎯 **Visual Debug Overlay ready** — red dashed = outer bounds, "
                "cyan dotted = content/margin box, solid bar = TeX `\\overfullrule`."
            )
        else:
            self.overlay_png = None
            self.overlay_status = (
                f"⚠️ Visual overlay could not render ({vtrace.fault_stage}): "
                f"{vtrace.error_summary[:180]}"
            )
        self.tab = "warnings"
        self.build()
        await self._edit_interaction(interaction, already_deferred=True)

    async def run_fresh_compile(self, interaction: discord.Interaction) -> None:
        if self.recompile_fn is None:
            await ui.deny_interaction(
                interaction, "Live recompilation is unavailable for this debug view."
            )
            return
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.defer(ephemeral=True)
        prev = self.trace
        src = self.trace.extracted_snippet or self.trace.raw_discord_content
        res, fresh = await self.recompile_fn(src, self.trace.mode, False, True)
        self.trace = fresh
        self.diff_note = _format_diff_note(prev, fresh)
        if res is not None and res.pages:
            self.preview_png = res.pages[0]
        self.build()
        await self._edit_interaction(interaction, already_deferred=True)

    @override
    async def on_timeout(self) -> None:
        await ui.expire_view(self)


def validate_debug_view_conformance(view: MathDebugView) -> Sequence[str]:
    """Verify every tab of `view` compiles cleanly under Discord Components v2."""
    problems: list[str] = []
    orig_tab = view.tab
    try:
        for tab_key, _, _ in DEBUG_TABS:
            view.tab = tab_key
            view.build()
            text = render_debug_tab_text(
                view.trace,
                tab_key,
                diff_note=view.diff_note,
                overlay_status=view.overlay_status,
            )
            if len(text) > 4000:
                problems.append(f"{tab_key}: text length {len(text)} > 4000")
            if text.count("```") % 2 != 0:
                problems.append(f"{tab_key}: unbalanced code fence")
            payload = view.to_components()
            if not payload:
                problems.append(f"{tab_key}: empty component payload")
    finally:
        view.tab = orig_tab
        view.build()
    return problems
