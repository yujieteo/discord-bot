"""Kernel-sandboxed dual-engine LaTeX (MiTeX + XeLaTeX) & Typst document compiler."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from friendbot import math_toolchain as _toolchain_mod
from friendbot.math_debug import (
    EngineDiagnostic,
    FaultStage,
    RenderTrace,
    SourceLineMap,
    StageTiming,
    detect_input_anomalies,
    format_primary_diagnostic,
    new_render_id,
)
from friendbot.math_themes import (
    STYLE_VERSION,
    MathRenderError,
    MathStyle,
    resolve_math_style,
)
from friendbot.math_toolchain import (
    _COMPILE_SEMAPHORE,
    ALLOWED_TYPST_PACKAGES,
    ENGINE_CACHE_VERSION,
    MAX_MACRO_EXPANSION_LEN,
    MAX_MACROS_PER_USER,
    MAX_PAGES,
    MAX_PIXEL_SIDE,
    MAX_PREAMBLE_LEN,
    SAFE_LATEX_PACKAGES,
    SAFE_LATEX_PREAMBLE_CMDS,
    RenderToolchain,
    _check_png_bounds,
    _CompileOutcome,
    _png_dimensions,
    _probe_binary_version,
    _run_sandboxed,
    _run_sandboxed_traced,
    _toolchain_is_live,
    _typst_sandbox_env,
    expand_user_latex_macros,
    split_full_latex_document,
    strip_code_fence,
    validate_engine_input,
    validate_macro,
    validate_user_preamble,
)
from friendbot.math_typst import (
    _build_mitex_text_body,
    _build_typst_inputs,
    _build_typst_wrapper,
    _build_typst_wrapper_traced,
    _compile_typst_multi,
    _compile_typst_traced,
    _should_paginate_typst,
    format_typst_error,
)
from friendbot.math_xelatex import (
    _NEEDS_XELATEX_RE,
    _build_xelatex_doc,
    _build_xelatex_doc_traced,
    _compile_xelatex_multi,
    _compile_xelatex_traced,
    _should_paginate_latex,
    format_latex_error,
)

__all__ = [
    "ALLOWED_TYPST_PACKAGES",
    "ENGINE_CACHE_VERSION",
    "MAX_MACROS_PER_USER",
    "MAX_MACRO_EXPANSION_LEN",
    "MAX_PAGES",
    "MAX_PIXEL_SIDE",
    "MAX_PREAMBLE_LEN",
    "SAFE_LATEX_PACKAGES",
    "SAFE_LATEX_PREAMBLE_CMDS",
    "_COMPILE_SEMAPHORE",
    "_TOOLCHAIN_CACHE",
    "RenderResult",
    "RenderToolchain",
    "_build_mitex_text_body",
    "_build_typst_inputs",
    "_build_typst_wrapper",
    "_build_typst_wrapper_traced",
    "_build_xelatex_doc",
    "_build_xelatex_doc_traced",
    "_check_png_bounds",
    "_compile_typst_multi",
    "_compile_typst_traced",
    "_compile_xelatex_multi",
    "_compile_xelatex_traced",
    "_png_dimensions",
    "_probe_binary_version",
    "_run_sandboxed",
    "_run_sandboxed_traced",
    "_should_paginate_latex",
    "_should_paginate_typst",
    "_toolchain_is_live",
    "_typst_sandbox_env",
    "expand_user_latex_macros",
    "format_latex_error",
    "format_typst_error",
    "invalidate_render_toolchain_cache",
    "render_math_pipeline",
    "resolve_math_style",
    "resolve_render_toolchain",
    "split_full_latex_document",
    "strip_code_fence",
    "validate_and_dryrun_preamble",
    "validate_engine_input",
    "validate_macro",
    "validate_user_preamble",
]

_TOOLCHAIN_CACHE: RenderToolchain | None = None


@dataclass(frozen=True, slots=True)
class RenderResult:
    pages: tuple[bytes, ...]
    engine: str
    compile_ms: int
    cached: bool = False
    trace: RenderTrace | None = None


def invalidate_render_toolchain_cache() -> None:
    """Clear the cached render toolchain so the next lookup re-probes disk/Nix."""
    global _TOOLCHAIN_CACHE
    _TOOLCHAIN_CACHE = None
    _toolchain_mod.invalidate_render_toolchain_cache()


async def resolve_render_toolchain(*, force: bool = False) -> RenderToolchain:
    """Resolve `typst`, `CAPY_TYPST_FONTS`, `xelatex`, `pdftoppm`, and `pdfinfo`."""
    global _TOOLCHAIN_CACHE
    if (
        not force
        and _TOOLCHAIN_CACHE is not None
        and _toolchain_is_live(_TOOLCHAIN_CACHE)
    ):
        return _TOOLCHAIN_CACHE
    stale = _TOOLCHAIN_CACHE is not None and not _toolchain_is_live(_TOOLCHAIN_CACHE)
    resolved = await _toolchain_mod.resolve_render_toolchain(force=force or stale)
    _TOOLCHAIN_CACHE = resolved if _toolchain_is_live(resolved) else None
    return resolved


async def validate_and_dryrun_preamble(
    preamble: str, *, mode: str, style: MathStyle | None = None
) -> str:
    """Validate preamble declaratively AND dry-run compile a probe before saving."""
    sanitized = validate_user_preamble(preamble, mode=mode)
    if not sanitized:
        return ""
    await render_math_pipeline(
        "Probe $x + 1$.",
        mode=mode,
        style=style,
        user_preamble=sanitized,
        cache_dir=None,
    )
    return sanitized


def _cache_load(cache_dir: Path | None, digest: str) -> tuple[bytes, ...] | None:
    if cache_dir is None or not (meta := cache_dir / f"{digest}.meta").is_file():
        return None
    try:
        count = int(meta.read_text(encoding="utf-8").strip().split(":", 1)[0])
        pages: list[bytes] = []
        for idx in range(1, count + 1):
            data = (cache_dir / f"{digest}-p{idx}.png").read_bytes()
            if not data.startswith(b"\x89PNG\r\n\x1a\n"):
                return None
            pages.append(data)
        return tuple(pages) if pages else None
    except (OSError, ValueError):
        return None


def _cache_engine_label(cache_dir: Path | None, digest: str) -> str:
    if cache_dir is None:
        return "Typst"
    try:
        parts = (cache_dir / f"{digest}.meta").read_text(encoding="utf-8").split(":", 1)
        return parts[1].strip() if len(parts) > 1 else "Typst"
    except OSError:
        return "Typst"


def _cache_save(
    cache_dir: Path | None, digest: str, pages: tuple[bytes, ...], engine: str
) -> None:
    if cache_dir is None or not pages:
        return
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        for idx, data in enumerate(pages, start=1):
            (cache_dir / f"{digest}-p{idx}.png").write_bytes(data)
        (cache_dir / f"{digest}.meta").write_text(
            f"{len(pages)}:{engine}", encoding="utf-8"
        )
    except OSError:
        pass


def _style_summary(st: MathStyle) -> str:
    return (
        f"{st.theme.name} ({st.theme.key}) · "
        f"{st.math_font.label} + {st.text_font.label}"
    )


@dataclass(frozen=True, slots=True)
class _PipelineCtx:
    render_id: str
    t0: float
    mode: str
    style: MathStyle
    macro_map: dict[str, str]
    header_tag: str
    cache_dir: Path | None
    raw_discord: str
    attached_text: str
    user_id: int | None
    visual_debug: bool
    use_cache: bool

    def make_trace(
        self,
        *,
        engine: str,
        status: str,
        fault_stage: FaultStage,
        extracted: str,
        expanded: str = "",
        clean_up: str = "",
        doc_pre: str = "",
        wrapped: str = "",
        line_map: SourceLineMap | None = None,
        anomalies: tuple[EngineDiagnostic, ...] = (),
        diagnostics: tuple[EngineDiagnostic, ...] = (),
        stages: tuple[StageTiming, ...] = (),
        page_dims: tuple[tuple[int, int], ...] = (),
        pdf_boxes: tuple[str, ...] = (),
        dpi: int = 288,
        argv: tuple[str, ...] = (),
        redacted_log: str = "",
        error_summary: str = "",
        engine_version: str = "",
        cached: bool = False,
        paginated: bool = False,
    ) -> RenderTrace:
        st = self.style
        return RenderTrace(
            render_id=self.render_id,
            created_at=self.t0,
            mode=self.mode,
            engine=engine,
            status="ok" if status == "ok" else "error",
            fault_stage=fault_stage,
            user_id=self.user_id,
            engine_version=engine_version,
            cached=cached,
            visual_debug=self.visual_debug,
            paginated=paginated,
            style_summary=_style_summary(st),
            theme_key=st.theme.key,
            math_font_key=st.math_font.key,
            text_font_key=st.text_font.key,
            raw_discord_content=self.raw_discord,
            attached_text=self.attached_text,
            extracted_snippet=extracted,
            expanded_snippet=expanded,
            user_preamble=clean_up,
            doc_preamble=doc_pre,
            wrapped_source=wrapped,
            line_map=line_map or SourceLineMap(1, max(1, len(extracted.splitlines()))),
            input_anomalies=anomalies,
            diagnostics=diagnostics,
            stages=stages,
            page_dimensions=page_dims,
            pdf_page_boxes=pdf_boxes,
            dpi=dpi,
            invocation_argv=argv,
            redacted_log=redacted_log,
            error_summary=error_summary,
            total_ms=int((time.monotonic() - self.t0) * 1000),
        )

    def trace_from_outcome(
        self,
        out: _CompileOutcome,
        *,
        engine: str,
        extracted: str,
        wrapped: str,
        line_map: SourceLineMap,
        anomalies: tuple[EngineDiagnostic, ...],
        prior_stages: tuple[StageTiming, ...],
        engine_version: str,
        paginated: bool,
        expanded: str = "",
        clean_up: str = "",
        doc_pre: str = "",
        redacted_log: str | None = None,
    ) -> RenderTrace:
        return self.make_trace(
            engine=engine,
            status="ok" if out.fault_stage == "none" else "error",
            fault_stage=out.fault_stage,
            extracted=extracted,
            expanded=expanded,
            clean_up=clean_up,
            doc_pre=doc_pre,
            wrapped=wrapped,
            line_map=line_map,
            anomalies=anomalies,
            diagnostics=out.diagnostics,
            stages=(*prior_stages, *out.stages),
            page_dims=out.page_dimensions,
            pdf_boxes=out.pdf_page_boxes,
            dpi=out.dpi,
            argv=out.argv,
            redacted_log=out.redacted_log if redacted_log is None else redacted_log,
            error_summary=out.error_message,
            engine_version=engine_version,
            paginated=paginated,
        )

    def validation_error(
        self,
        *,
        fault_stage: FaultStage,
        origin: str,
        code: str,
        message: str,
        extracted: str,
        anomalies: tuple[EngineDiagnostic, ...],
        stages: tuple[StageTiming, ...],
        clean_up: str = "",
        doc_pre: str = "",
    ) -> MathRenderError:
        diag = EngineDiagnostic(
            severity="error",
            origin="user_preamble"
            if origin == "user_preamble"
            else ("doc_preamble" if origin == "doc_preamble" else "input"),
            code=code,
            message=message,
        )
        trace = self.make_trace(
            engine="Validation",
            status="error",
            fault_stage=fault_stage,
            extracted=extracted,
            clean_up=clean_up,
            doc_pre=doc_pre,
            anomalies=anomalies,
            diagnostics=(diag,),
            stages=stages,
            error_summary=message,
        )
        return MathRenderError(message, trace=trace)


def _validate_pipeline_inputs(
    ctx: _PipelineCtx, raw_input: str, user_preamble: str
) -> tuple[str, str, tuple[EngineDiagnostic, ...], StageTiming]:
    t_val0 = time.monotonic()
    try:
        validated = validate_engine_input(raw_input, mode=ctx.mode)
    except MathRenderError as exc:
        val_ms = int((time.monotonic() - t_val0) * 1000)
        fallback = strip_code_fence(raw_input)
        raise ctx.validation_error(
            fault_stage="input",
            origin="input",
            code="input-validation",
            message=str(exc),
            extracted=fallback,
            anomalies=detect_input_anomalies(ctx.raw_discord, fallback, mode=ctx.mode),
            stages=(StageTiming("validate", val_ms, False, detail=str(exc)),),
        ) from exc

    anomalies = detect_input_anomalies(ctx.raw_discord, validated, mode=ctx.mode)
    try:
        clean_up = (
            validate_user_preamble(user_preamble, mode=ctx.mode)
            if user_preamble
            else ""
        )
    except MathRenderError as exc:
        val_ms = int((time.monotonic() - t_val0) * 1000)
        raise ctx.validation_error(
            fault_stage="preamble",
            origin="user_preamble",
            code="preamble-validation",
            message=str(exc),
            extracted=validated,
            clean_up=user_preamble,
            anomalies=anomalies,
            stages=(StageTiming("validate", val_ms, False, detail="preamble"),),
        ) from exc

    val_stage = StageTiming(
        "validate",
        int((time.monotonic() - t_val0) * 1000),
        True,
        detail=f"{len(validated):,} chars",
    )
    return validated, clean_up, anomalies, val_stage


def _reconstruct_cached_wrapper(
    ctx: _PipelineCtx, validated: str, clean_up: str, eng_label: str
) -> tuple[str, SourceLineMap, str, str, bool]:
    if ctx.mode == "typst":
        typ_body, typ_imports, paginated = _build_typst_inputs(
            validated, clean_up, ctx.macro_map
        )
        doc, lmap = _build_typst_wrapper_traced(
            typ_body,
            style=ctx.style,
            imports=typ_imports,
            user_preamble=clean_up,
            header_tag=ctx.header_tag,
            paginated=paginated,
        )
        return doc, lmap, "", "", paginated
    raw_dp, c_body = split_full_latex_document(validated)
    doc_pre = validate_user_preamble(raw_dp, mode="latex") if raw_dp else ""
    paginated = _should_paginate_latex(c_body)
    if eng_label == "Typst · MiTeX":
        c_exp = expand_user_latex_macros(c_body, ctx.macro_map)
        doc, lmap = _build_typst_wrapper_traced(
            _build_mitex_text_body(c_exp),
            style=ctx.style,
            imports=('#import "@preview/mitex:0.2.7": *',),
            header_tag=ctx.header_tag,
            paginated=False,
        )
        return doc, lmap, doc_pre, c_exp, paginated
    doc, lmap = _build_xelatex_doc_traced(
        c_body,
        style=ctx.style,
        macros=ctx.macro_map,
        user_preamble=clean_up,
        doc_preamble=doc_pre,
        header_tag=ctx.header_tag,
        paginated=paginated,
    )
    return doc, lmap, doc_pre, "", paginated


def _build_cached_result(
    ctx: _PipelineCtx,
    *,
    validated: str,
    clean_up: str,
    anomalies: tuple[EngineDiagnostic, ...],
    val_stage: StageTiming,
    digest: str,
    cached_pages: tuple[bytes, ...],
) -> RenderResult:
    eng_label = _cache_engine_label(ctx.cache_dir, digest)
    dims = tuple(d for b in cached_pages if (d := _png_dimensions(b)) is not None)
    c_doc, c_lmap, c_doc_pre, c_exp, paginated = _reconstruct_cached_wrapper(
        ctx, validated, clean_up, eng_label
    )
    trace = ctx.make_trace(
        engine=eng_label,
        status="ok",
        fault_stage="none",
        extracted=validated,
        expanded=c_exp,
        clean_up=clean_up,
        doc_pre=c_doc_pre,
        wrapped=c_doc,
        line_map=c_lmap,
        anomalies=anomalies,
        stages=(
            val_stage,
            StageTiming(
                stage="cache",
                ms=int((time.monotonic() - ctx.t0) * 1000),
                ok=True,
                detail=f"hit ({digest[:10]}) — click Fresh Compile for raw log",
            ),
        ),
        page_dims=dims,
        dpi=220 if paginated else 288,
        cached=True,
        paginated=paginated,
    )
    return RenderResult(
        pages=cached_pages,
        engine=eng_label,
        compile_ms=trace.total_ms,
        cached=True,
        trace=trace,
    )


async def _compile_typst_with_retry(
    doc: str,
    *,
    user_text: str,
    user_preamble: str,
    line_map: SourceLineMap,
    toolchain: RenderToolchain,
    ppi: int = 288,
    stage_name: str = "typst",
) -> tuple[_CompileOutcome, RenderToolchain]:
    out = await _compile_typst_traced(
        doc,
        user_text=user_text,
        user_preamble=user_preamble,
        line_map=line_map,
        toolchain=toolchain,
        ppi=ppi,
        stage_name=stage_name,
        run_cmd=_run_sandboxed_traced,
        invalidate_cache=invalidate_render_toolchain_cache,
    )
    if out.diagnostics and out.diagnostics[0].code == "toolchain-missing":
        toolchain = await resolve_render_toolchain(force=True)
        if toolchain.typst_bin:
            out = await _compile_typst_traced(
                doc,
                user_text=user_text,
                user_preamble=user_preamble,
                line_map=line_map,
                toolchain=toolchain,
                ppi=ppi,
                stage_name=stage_name,
                run_cmd=_run_sandboxed_traced,
                invalidate_cache=invalidate_render_toolchain_cache,
            )
    return out, toolchain


async def _compile_xelatex_with_retry(
    ctx: _PipelineCtx,
    *,
    body: str,
    clean_up: str,
    doc_preamble: str,
    paginated: bool,
    toolchain: RenderToolchain,
) -> tuple[str, SourceLineMap, _CompileOutcome, RenderToolchain]:
    tex_doc, tex_lmap, tex_out = await _compile_xelatex_traced(
        body,
        style=ctx.style,
        macros=ctx.macro_map,
        user_preamble=clean_up,
        doc_preamble=doc_preamble,
        header_tag=ctx.header_tag,
        paginated=paginated,
        toolchain=toolchain,
        visual_debug=ctx.visual_debug,
        run_cmd=_run_sandboxed_traced,
        invalidate_cache=invalidate_render_toolchain_cache,
    )
    if tex_out.diagnostics and tex_out.diagnostics[0].code == "toolchain-missing":
        toolchain = await resolve_render_toolchain(force=True)
        if toolchain.xelatex_bin and toolchain.pdftoppm_bin:
            tex_doc, tex_lmap, tex_out = await _compile_xelatex_traced(
                body,
                style=ctx.style,
                macros=ctx.macro_map,
                user_preamble=clean_up,
                doc_preamble=doc_preamble,
                header_tag=ctx.header_tag,
                paginated=paginated,
                toolchain=toolchain,
                visual_debug=ctx.visual_debug,
                run_cmd=_run_sandboxed_traced,
                invalidate_cache=invalidate_render_toolchain_cache,
            )
    return tex_doc, tex_lmap, tex_out, toolchain


async def _run_typst_pipeline(
    ctx: _PipelineCtx,
    *,
    validated: str,
    clean_up: str,
    anomalies: tuple[EngineDiagnostic, ...],
    val_stage: StageTiming,
    digest: str,
    toolchain: RenderToolchain,
) -> RenderResult:
    body, imports, paginated = _build_typst_inputs(validated, clean_up, ctx.macro_map)
    doc, lmap = _build_typst_wrapper_traced(
        body,
        style=ctx.style,
        imports=imports,
        user_preamble=clean_up,
        header_tag=ctx.header_tag,
        paginated=paginated,
        visual_debug=ctx.visual_debug,
    )
    out, toolchain = await _compile_typst_with_retry(
        doc,
        user_text=validated,
        user_preamble=clean_up,
        line_map=lmap,
        toolchain=toolchain,
        ppi=220 if paginated else 288,
        stage_name="typst",
    )
    trace = ctx.trace_from_outcome(
        out,
        engine="Typst",
        extracted=validated,
        clean_up=clean_up,
        wrapped=doc,
        line_map=lmap,
        anomalies=anomalies,
        prior_stages=(val_stage,),
        engine_version=toolchain.typst_version,
        paginated=paginated,
    )
    if out.fault_stage != "none":
        raise MathRenderError(
            format_primary_diagnostic(trace, include_debug_hint=False), trace=trace
        )
    if ctx.use_cache:
        _cache_save(ctx.cache_dir, digest, out.pages, "Typst")
    return RenderResult(
        pages=out.pages,
        engine="Typst",
        compile_ms=trace.total_ms,
        cached=False,
        trace=trace,
    )


def _split_and_validate_latex_doc(
    ctx: _PipelineCtx,
    *,
    validated: str,
    clean_up: str,
    anomalies: tuple[EngineDiagnostic, ...],
    val_stage: StageTiming,
) -> tuple[str, str]:
    raw_doc_preamble, body = split_full_latex_document(validated)
    try:
        doc_preamble = (
            validate_user_preamble(raw_doc_preamble, mode="latex")
            if raw_doc_preamble
            else ""
        )
    except MathRenderError as exc:
        raise ctx.validation_error(
            fault_stage="preamble",
            origin="doc_preamble",
            code="preamble-validation",
            message=str(exc),
            extracted=body,
            clean_up=clean_up,
            doc_pre=raw_doc_preamble,
            anomalies=anomalies,
            stages=(val_stage, StageTiming("doc-preamble", 0, False)),
        ) from exc

    if not body.strip():
        raise ctx.validation_error(
            fault_stage="input",
            origin="input",
            code="empty-body",
            message="Document body is empty.",
            extracted=validated,
            clean_up=clean_up,
            doc_pre=doc_preamble,
            anomalies=anomalies,
            stages=(val_stage,),
        )
    return doc_preamble, body


async def _try_mitex_fastpath(
    ctx: _PipelineCtx,
    *,
    body: str,
    clean_up: str,
    doc_preamble: str,
    anomalies: tuple[EngineDiagnostic, ...],
    prior_stages: list[StageTiming],
    prior_logs: list[str],
    digest: str,
    toolchain: RenderToolchain,
) -> tuple[RenderResult | None, RenderToolchain]:
    expanded = expand_user_latex_macros(body, ctx.macro_map)
    doc, lmap = _build_typst_wrapper_traced(
        _build_mitex_text_body(expanded),
        style=ctx.style,
        imports=('#import "@preview/mitex:0.2.7": *',),
        header_tag=ctx.header_tag,
        paginated=False,
        visual_debug=ctx.visual_debug,
    )
    out, toolchain = await _compile_typst_with_retry(
        doc,
        user_text=body,
        user_preamble="",
        line_map=lmap,
        toolchain=toolchain,
        stage_name="mitex",
    )
    if out.fault_stage == "none" or not (
        toolchain.xelatex_bin and toolchain.pdftoppm_bin
    ):
        trace = ctx.trace_from_outcome(
            out,
            engine="Typst · MiTeX",
            extracted=body,
            expanded=expanded if expanded != body else "",
            clean_up=clean_up,
            doc_pre=doc_preamble,
            wrapped=doc,
            line_map=lmap,
            anomalies=anomalies,
            prior_stages=tuple(prior_stages),
            engine_version=toolchain.typst_version,
            paginated=False,
        )
        if out.fault_stage != "none":
            raise MathRenderError(
                format_primary_diagnostic(trace, include_debug_hint=False), trace=trace
            )
        if ctx.use_cache:
            _cache_save(ctx.cache_dir, digest, out.pages, "Typst · MiTeX")
        return (
            RenderResult(out.pages, "Typst · MiTeX", trace.total_ms, False, trace),
            toolchain,
        )
    fb_reason = out.diagnostics[0].message[:80] if out.diagnostics else out.fault_stage
    prior_stages.append(
        StageTiming(
            "mitex (fallback → xelatex)",
            sum(s.ms for s in out.stages),
            False,
            exit_code=out.stages[0].exit_code if out.stages else None,
            detail=fb_reason,
        )
    )
    if out.redacted_log.strip():
        prior_logs.append(f"--- MiTeX fallback log ---\n{out.redacted_log}")
    return None, toolchain


async def _run_latex_pipeline(
    ctx: _PipelineCtx,
    *,
    validated: str,
    clean_up: str,
    anomalies: tuple[EngineDiagnostic, ...],
    val_stage: StageTiming,
    digest: str,
    toolchain: RenderToolchain,
) -> RenderResult:
    doc_preamble, body = _split_and_validate_latex_doc(
        ctx,
        validated=validated,
        clean_up=clean_up,
        anomalies=anomalies,
        val_stage=val_stage,
    )
    paginated = _should_paginate_latex(body)
    needs_xelatex = bool(
        ctx.visual_debug
        or paginated
        or clean_up
        or doc_preamble
        or _NEEDS_XELATEX_RE.search(body)
    )
    prior_stages: list[StageTiming] = [val_stage]
    prior_logs: list[str] = []

    if not needs_xelatex and toolchain.typst_bin:
        mitex_res, toolchain = await _try_mitex_fastpath(
            ctx,
            body=body,
            clean_up=clean_up,
            doc_preamble=doc_preamble,
            anomalies=anomalies,
            prior_stages=prior_stages,
            prior_logs=prior_logs,
            digest=digest,
            toolchain=toolchain,
        )
        if mitex_res is not None:
            return mitex_res

    tex_doc, tex_lmap, tex_out, toolchain = await _compile_xelatex_with_retry(
        ctx,
        body=body,
        clean_up=clean_up,
        doc_preamble=doc_preamble,
        paginated=paginated,
        toolchain=toolchain,
    )
    full_log = "\n\n".join(p for p in (*prior_logs, tex_out.redacted_log) if p.strip())
    trace = ctx.trace_from_outcome(
        tex_out,
        engine="XeLaTeX",
        extracted=body.strip(),
        clean_up=clean_up,
        doc_pre=doc_preamble,
        wrapped=tex_doc,
        line_map=tex_lmap,
        anomalies=anomalies,
        prior_stages=tuple(prior_stages),
        engine_version=toolchain.xelatex_version,
        paginated=paginated,
        redacted_log=full_log,
    )
    if tex_out.fault_stage != "none":
        raise MathRenderError(
            format_primary_diagnostic(trace, include_debug_hint=False), trace=trace
        )
    if ctx.use_cache:
        _cache_save(ctx.cache_dir, digest, tex_out.pages, "XeLaTeX")
    return RenderResult(
        pages=tex_out.pages,
        engine="XeLaTeX",
        compile_ms=trace.total_ms,
        cached=False,
        trace=trace,
    )


async def render_math_pipeline(
    raw_input: str,
    *,
    mode: str = "latex",
    style: MathStyle | None = None,
    macros: Mapping[str, str] | None = None,
    user_preamble: str = "",
    header_tag: str = "",
    cache_dir: Path | None = None,
    raw_discord_content: str = "",
    attached_text: str = "",
    user_id: int | None = None,
    visual_debug: bool = False,
    bypass_cache: bool = False,
) -> RenderResult:
    """Faithful text-mode-default dual-engine OS-sandboxed LaTeX & Typst compiler."""
    st = style or resolve_math_style()
    macro_map = dict(macros or {})
    ctx = _PipelineCtx(
        render_id=new_render_id(),
        t0=time.monotonic(),
        mode=mode,
        style=st,
        macro_map=macro_map,
        header_tag=header_tag,
        cache_dir=cache_dir,
        raw_discord=raw_discord_content or raw_input,
        attached_text=attached_text,
        user_id=user_id,
        visual_debug=visual_debug,
        use_cache=not visual_debug and not bypass_cache,
    )
    validated, clean_up, anomalies, val_stage = _validate_pipeline_inputs(
        ctx, raw_input, user_preamble
    )
    macro_sig = ";".join(f"{k}={v}" for k, v in sorted(macro_map.items()))
    cache_key = (
        f"{ENGINE_CACHE_VERSION}:{STYLE_VERSION}:{mode}:{st.theme.key}:"
        f"{st.math_font.key}:{st.text_font.key}:{header_tag}:{macro_sig}:"
        f"{clean_up}:{validated}"
    )
    digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()
    cached_pages = _cache_load(cache_dir, digest) if ctx.use_cache else None
    if cached_pages is not None:
        return _build_cached_result(
            ctx,
            validated=validated,
            clean_up=clean_up,
            anomalies=anomalies,
            val_stage=val_stage,
            digest=digest,
            cached_pages=cached_pages,
        )

    toolchain = await resolve_render_toolchain()
    if mode == "typst":
        return await _run_typst_pipeline(
            ctx,
            validated=validated,
            clean_up=clean_up,
            anomalies=anomalies,
            val_stage=val_stage,
            digest=digest,
            toolchain=toolchain,
        )
    return await _run_latex_pipeline(
        ctx,
        validated=validated,
        clean_up=clean_up,
        anomalies=anomalies,
        val_stage=val_stage,
        digest=digest,
        toolchain=toolchain,
    )
