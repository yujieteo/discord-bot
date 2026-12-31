"""Typst & MiTeX document wrapper builders and sandboxed PNG compiler."""
# ruff: noqa: RUF001

from __future__ import annotations

import re
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path

from friendbot.math_debug import (
    EngineDiagnostic,
    FaultStage,
    SourceLineMap,
    StageTiming,
    classify_exit_signal,
    parse_typst_diagnostics,
    redact_argv,
    redact_debug_text,
)
from friendbot.math_themes import STYLE_VERSION, MathRenderError, MathStyle
from friendbot.math_toolchain import (
    _COMPILE_SEMAPHORE,
    ENGINE_CACHE_VERSION,
    RenderToolchain,
    RunSandboxedFn,
    _collect_png_pages,
    _CompileOutcome,
    _err_diag,
    _run_sandboxed_traced,
    _typst_sandbox_env,
    invalidate_render_toolchain_cache,
)

_PAGINATE_TYPST_RE = re.compile(r"#pagebreak\s*\(|^==?\s+\S", re.M)
_MATH_SPAN_RE = re.compile(
    r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|\\\((.+?)\\\)|(?<!\\)\$(?!\s)(.+?)(?<!\s)(?<!\\)\$",
    re.S,
)
_ESCAPED_DELIM_RE = re.compile(r"\\\\([()\[\]])")


def format_typst_error(stderr: str, user_text: str, user_start_line: int) -> str:
    """Map Typst stderr diagnostics back to exact user-relative line & column."""
    err_m = re.search(r"error:\s*(.+)", stderr)
    if err_m:
        msg = err_m.group(1).strip()
    else:
        first_ln = next((ln.strip() for ln in stderr.splitlines() if ln.strip()), "")
        msg = first_ln or "Typst compilation failed."
    loc_m = re.search(r":(\d+):(\d+)", stderr)
    user_lines = user_text.splitlines() or [user_text]
    if loc_m:
        raw_line, col = int(loc_m.group(1)), max(1, int(loc_m.group(2)))
        u_line = raw_line - user_start_line + 1
        if 1 <= u_line <= len(user_lines):
            src_ln = user_lines[u_line - 1]
            caret = " " * min(col - 1, len(src_ln)) + "^"
            return (
                f"Typst error (line {u_line}, col {col}): {msg}\n"
                f"```\n{src_ln}\n{caret}\n```"
            )
    return f"Typst error: {msg[:200]}"


def _esc_typ(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def _mitex_raw_literal(tex: str) -> str:
    ticks = "`"
    while ticks in tex:
        ticks += "`"
    return f"{ticks}{tex}{ticks}"


def _escape_typst_prose(prose: str) -> str:
    return (
        prose.replace("\\", "\\\\")
        .replace("#", "\\#")
        .replace("$", "\\$")
        .replace("@", "\\@")
        .replace("<", "\\<")
        .replace(">", "\\>")
    )


def _build_mitex_text_body(raw_latex: str) -> str:
    """Render LaTeX text mode (prose + `$...$` / `$$...$$` / `\\[...\\]`) via MiTeX."""
    s = _ESCAPED_DELIM_RE.sub(r"\\\1", raw_latex.strip())
    parts: list[str] = []
    last = 0
    for m in _MATH_SPAN_RE.finditer(s):
        if prose := s[last : m.start()]:
            parts.append(_escape_typst_prose(prose))
        is_display = bool(m.group(1) or m.group(2))
        inner = (m.group(1) or m.group(2) or m.group(3) or m.group(4) or "").strip()
        parts.append(
            f"\n#mitex({_mitex_raw_literal(inner)})\n"
            if is_display
            else f"#mi({_mitex_raw_literal(inner)})"
        )
        last = m.end()
    if tail := s[last:]:
        parts.append(_escape_typst_prose(tail))
    return "".join(parts).strip()


def _should_paginate_typst(body: str) -> bool:
    return (
        len(body) >= 900
        or body.count("\n") >= 18
        or bool(_PAGINATE_TYPST_RE.search(body))
    )


def _build_typst_inputs(
    validated: str,
    clean_user_preamble: str,
    macro_map: Mapping[str, str],
) -> tuple[str, tuple[str, ...], bool]:
    combined_typ = f"{clean_user_preamble}\n{validated}"
    imports: list[str] = []
    if re.search(r"\b(?:diagram|fletcher|node|edge)\b", combined_typ):
        imports.append(
            '#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge'
        )
    if re.search(r"\b(?:prooftree|curryst|rule)\b", combined_typ):
        imports.append('#import "@preview/curryst:0.6.0" as curryst: prooftree, rule')
    if re.search(r"\bcetz\b", combined_typ):
        imports.append('#import "@preview/cetz:0.5.2" as cetz')
    for m_name, m_exp in sorted(macro_map.items()):
        ident = m_name.lstrip("\\")
        if re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,20}", ident) and "\\" not in m_exp:
            imports.append(f"#let {ident} = ${m_exp}$")

    body = validated
    if re.search(
        r"^\s*(?:diagram|prooftree)\s*\(", validated
    ) and not validated.startswith("#"):
        body = f"#{validated}"
    return body, tuple(imports), _should_paginate_typst(body)


def _build_typst_paginated_wrapper(
    body_lines: list[str],
    preamble_lines: list[str],
    *,
    style: MathStyle,
    imports: tuple[str, ...],
    visual_debug: bool,
) -> tuple[str, SourceLineMap]:
    th = style.theme
    math_fam = _esc_typ(style.math_font.typst_family)
    text_fam = _esc_typ(style.text_font.typst_family)
    bg_arg = (
        "background: box(width: 100%, height: 100%, inset: 2pt, "
        'stroke: (paint: rgb("#ff5555"), thickness: 0.75pt, dash: "dashed"))['
        "box(width: 100%, height: 100%, inset: 22pt, "
        'stroke: (paint: rgb("#38bdf8"), thickness: 0.6pt, dash: "dotted"))[]], '
        if visual_debug
        else ""
    )
    lines: list[str] = [
        f"// engine:{ENGINE_CACHE_VERSION}:{STYLE_VERSION}:paged:{th.key}",
        *imports,
        f"#set page(width: 450pt, height: 610pt, margin: 24pt, "
        f'{bg_arg}fill: rgb("{th.bg}"), '
        f'footer: context align(right, text(size: 8.5pt, fill: rgb("{th.muted}"))'
        '[#counter(page).display("1 / 1", both: true)]))',
        f'#set text(font: "{text_fam}", fill: rgb("{th.ink}"), size: 11.5pt)',
        "#set par(leading: 0.68em, justify: false)",
        f'#show math.equation: set text(font: "{math_fam}", size: 12pt)',
        f'#show heading: set text(fill: rgb("{th.accent}"))',
    ]
    up_start = len(lines) + 1 if preamble_lines else None
    lines.extend(preamble_lines)
    up_end = len(lines) if preamble_lines else None
    user_start = len(lines) + 1
    lines.extend(body_lines)
    return (
        "\n".join(lines) + "\n",
        SourceLineMap(
            user_start=user_start,
            user_end=len(lines),
            user_preamble_start=up_start,
            user_preamble_end=up_end,
        ),
    )


def _build_typst_inline_wrapper(
    body_lines: list[str],
    preamble_lines: list[str],
    *,
    style: MathStyle,
    imports: tuple[str, ...],
    header_tag: str,
    visual_debug: bool,
) -> tuple[str, SourceLineMap]:
    th = style.theme
    math_fam = _esc_typ(style.math_font.typst_family)
    text_fam = _esc_typ(style.text_font.typst_family)
    lines: list[str] = [
        f"// engine:{ENGINE_CACHE_VERSION}:{STYLE_VERSION}:{th.key}:"
        f"{style.math_font.key}:{style.text_font.key}",
        *imports,
        "#set page(width: auto, height: auto, margin: 2pt, fill: none)",
        f'#set text(font: "{text_fam}", fill: rgb("{th.ink}"), size: 13pt)',
        "#set par(leading: 0.72em)",
        f'#show math.equation: set text(font: "{math_fam}", size: 13.5pt)',
        f'#show heading: set text(fill: rgb("{th.accent}"))',
    ]
    up_start = len(lines) + 1 if preamble_lines else None
    lines.extend(preamble_lines)
    up_end = len(lines) if preamble_lines else None
    outer_stroke = (
        '(paint: rgb("#ff5555"), thickness: 1pt, dash: "dashed")'
        if visual_debug
        else f'0.75pt + rgb("{th.border}")'
    )
    lines.append(
        f'#block(fill: rgb("{th.bg}"), stroke: {outer_stroke}, '
        "radius: 9pt, inset: (x: 18pt, y: 14pt))["
    )
    if header_tag:
        lines.extend(
            [
                f'#text(size: 8.5pt, weight: "medium", fill: rgb("{th.muted}"))'
                f'["{_esc_typ(header_tag)}"]',
                "#v(4pt)",
            ]
        )
    lines.extend(["#context {", "  let c = ["])
    user_start = len(lines) + 1
    lines.extend(body_lines)
    user_end = len(lines)
    lines.extend(
        [
            "  ]",
            "  let m = measure(c)",
            "  let w = calc.max(96pt, calc.min(m.width + 2pt, 410pt))",
        ]
    )
    if visual_debug:
        lines.extend(
            [
                '  block(width: w, stroke: (paint: rgb("#38bdf8"), '
                'thickness: 0.6pt, dash: "dotted"), c)',
                "  v(4pt)",
                f'  text(size: 7.5pt, fill: rgb("{th.muted}"))['
                "DEBUG bbox: #(calc.round(m.width.pt(), digits: 1))×"
                "#(calc.round(m.height.pt(), digits: 1))pt · "
                "clamped w: #(calc.round(w.pt(), digits: 1))pt]",
            ]
        )
    else:
        lines.append("  block(width: w, c)")
    lines.extend(["}", "]"])
    return (
        "\n".join(lines) + "\n",
        SourceLineMap(
            user_start=user_start,
            user_end=user_end,
            user_preamble_start=up_start,
            user_preamble_end=up_end,
        ),
    )


def _build_typst_wrapper_traced(
    body: str,
    *,
    style: MathStyle,
    imports: tuple[str, ...] = (),
    user_preamble: str = "",
    header_tag: str = "",
    paginated: bool = False,
    visual_debug: bool = False,
) -> tuple[str, SourceLineMap]:
    """Return `(typst_source, SourceLineMap)` with exact preamble & body spans."""
    preamble_lines = user_preamble.splitlines() if user_preamble else []
    body_lines = body.splitlines() or [body]
    if paginated:
        return _build_typst_paginated_wrapper(
            body_lines,
            preamble_lines,
            style=style,
            imports=imports,
            visual_debug=visual_debug,
        )
    return _build_typst_inline_wrapper(
        body_lines,
        preamble_lines,
        style=style,
        imports=imports,
        header_tag=header_tag,
        visual_debug=visual_debug,
    )


def _build_typst_wrapper(
    body: str,
    *,
    style: MathStyle,
    imports: tuple[str, ...] = (),
    user_preamble: str = "",
    header_tag: str = "",
    paginated: bool = False,
) -> tuple[str, int]:
    """Return `(typst_source, user_body_start_line_1based)` in text mode by default."""
    doc, lmap = _build_typst_wrapper_traced(
        body,
        style=style,
        imports=imports,
        user_preamble=user_preamble,
        header_tag=header_tag,
        paginated=paginated,
    )
    return doc, lmap.user_start


def _typst_timeout_outcome(
    *,
    stage_name: str,
    elapsed_ms: int,
    rc: int,
    timeout_s: float,
    full_log: str,
    safe_argv: tuple[str, ...],
    ppi: int,
) -> _CompileOutcome:
    msg = f"Compilation timed out (>{timeout_s:.1f}s limit — check for loops)."
    return _CompileOutcome(
        diagnostics=(
            _err_diag(
                "sandbox",
                "sandbox-timeout",
                msg,
                ("Check for infinite recursion or unbounded layout loops.",),
            ),
        ),
        stages=(
            StageTiming(
                stage=stage_name,
                ms=elapsed_ms,
                ok=False,
                exit_code=rc,
                signal_name="SIGKILL",
                detail="timeout",
            ),
        ),
        redacted_log=full_log,
        argv=safe_argv,
        dpi=ppi,
        fault_stage="sandbox_timeout",
        error_message=msg,
    )


def _typst_error_outcome(
    *,
    rc: int,
    stage_name: str,
    elapsed_ms: int,
    diags: tuple[EngineDiagnostic, ...],
    redacted_stderr: str,
    full_log: str,
    safe_argv: tuple[str, ...],
    user_text: str,
    line_map: SourceLineMap,
    ppi: int,
) -> _CompileOutcome:
    sig_stage, sig_name = classify_exit_signal(rc)
    if sig_stage in {"sandbox_oom", "sandbox_timeout"}:
        msg = (
            "Typst was killed by the sandbox memory limit (OOM / SIGKILL)."
            if sig_stage == "sandbox_oom"
            else "Typst exceeded the sandbox CPU limit (SIGXCPU)."
        )
        return _CompileOutcome(
            diagnostics=(
                _err_diag("sandbox", sig_stage.replace("_", "-"), msg),
                *diags,
            ),
            stages=(
                StageTiming(
                    stage=stage_name,
                    ms=elapsed_ms,
                    ok=False,
                    exit_code=rc,
                    signal_name=sig_name,
                    detail=sig_stage,
                ),
            ),
            redacted_log=full_log,
            argv=safe_argv,
            dpi=ppi,
            fault_stage=sig_stage,
            error_message=msg,
        )

    fallback_msg = format_typst_error(redacted_stderr, user_text, line_map.user_start)
    final_diags = diags or (_err_diag("user", "typst-error", fallback_msg),)
    errs = [d for d in final_diags if d.severity == "error"]
    fault: FaultStage = (
        "preamble"
        if errs and all(d.origin == "user_preamble" for d in errs)
        else "compile"
    )
    return _CompileOutcome(
        diagnostics=final_diags,
        stages=(
            StageTiming(
                stage=stage_name,
                ms=elapsed_ms,
                ok=False,
                exit_code=rc,
                signal_name=sig_name,
            ),
        ),
        redacted_log=full_log,
        argv=safe_argv,
        dpi=ppi,
        fault_stage=fault,
        error_message=fallback_msg,
    )


def _build_typst_cmd(
    toolchain: RenderToolchain, tmp: str, src: Path, out_tpl: Path, ppi: int
) -> list[str]:
    assert toolchain.typst_bin is not None
    cmd = [
        toolchain.typst_bin,
        "compile",
        "--format",
        "png",
        "--ppi",
        str(ppi),
        "--root",
        tmp,
    ]
    if toolchain.font_dir:
        cmd.extend(["--ignore-system-fonts", "--font-path", toolchain.font_dir])
    cmd.extend([str(src), str(out_tpl)])
    return cmd


def _typst_missing_binary_outcome(
    stage_name: str, ppi: int, msg: str, *, argv: tuple[str, ...] = ()
) -> _CompileOutcome:
    return _CompileOutcome(
        diagnostics=(_err_diag("sandbox", "toolchain-missing", msg),),
        stages=(
            StageTiming(stage=stage_name, ms=0, ok=False, detail="missing binary"),
        ),
        argv=argv,
        dpi=ppi,
        fault_stage="compile",
        error_message=msg,
    )


def _finalize_typst_run(
    tmp: str,
    *,
    doc: str,
    user_text: str,
    user_preamble: str,
    line_map: SourceLineMap,
    font_dir: str | None,
    stage_name: str,
    ppi: int,
    timeout_s: float,
    safe_argv: tuple[str, ...],
    result: tuple[int, str, str, int, bool],
) -> _CompileOutcome:
    rc, stdout, stderr, elapsed_ms, timed_out = result
    red_err = redact_debug_text(stderr, sandbox_dir=tmp, font_dir=font_dir)
    red_out = redact_debug_text(stdout, sandbox_dir=tmp, font_dir=font_dir)
    full_log = "\n".join(p for p in (red_err, red_out) if p.strip())
    if timed_out:
        return _typst_timeout_outcome(
            stage_name=stage_name,
            elapsed_ms=elapsed_ms,
            rc=rc,
            timeout_s=timeout_s,
            full_log=full_log,
            safe_argv=safe_argv,
            ppi=ppi,
        )
    diags = parse_typst_diagnostics(
        red_err,
        user_text=user_text,
        user_preamble=user_preamble,
        wrapped_source=doc,
        line_map=line_map,
    )
    if rc != 0:
        return _typst_error_outcome(
            rc=rc,
            stage_name=stage_name,
            elapsed_ms=elapsed_ms,
            diags=diags,
            redacted_stderr=red_err,
            full_log=full_log,
            safe_argv=safe_argv,
            user_text=user_text,
            line_map=line_map,
            ppi=ppi,
        )
    return _collect_png_pages(
        Path(tmp),
        empty_msg="Typst compiled with zero output pages.",
        empty_stages=(
            StageTiming(
                stage_name, elapsed_ms, False, exit_code=0, detail="zero pages"
            ),
        ),
        ok_stages_fn=lambda n: (
            StageTiming(
                stage_name,
                elapsed_ms,
                True,
                exit_code=0,
                detail=f"{n} page(s) @ {ppi} ppi",
            ),
        ),
        diags=diags,
        full_log=full_log,
        safe_argv=safe_argv,
        dpi=ppi,
    )


async def _compile_typst_traced(
    doc: str,
    *,
    user_text: str,
    user_preamble: str,
    line_map: SourceLineMap,
    toolchain: RenderToolchain,
    ppi: int = 288,
    timeout_s: float = 8.0,
    stage_name: str = "typst",
    run_cmd: RunSandboxedFn = _run_sandboxed_traced,
    invalidate_cache: Callable[[], None] = invalidate_render_toolchain_cache,
) -> _CompileOutcome:
    if not toolchain.typst_bin:
        return _typst_missing_binary_outcome(
            stage_name, ppi, "Typst compiler is unavailable on this host."
        )

    with tempfile.TemporaryDirectory(prefix="capy-typ-") as tmp:
        src = Path(tmp) / "doc.typ"
        src.write_text(doc, encoding="utf-8")
        cmd = _build_typst_cmd(toolchain, tmp, src, Path(tmp) / "page-{0p}.png", ppi)
        safe_argv = redact_argv(cmd, sandbox_dir=tmp, font_dir=toolchain.font_dir)
        async with _COMPILE_SEMAPHORE:
            try:
                result = await run_cmd(
                    cmd,
                    cwd=tmp,
                    env=_typst_sandbox_env(tmp),
                    timeout_s=timeout_s,
                    cpu_secs=6,
                    mem_mb=2048,
                )
            except FileNotFoundError:
                invalidate_cache()
                return _typst_missing_binary_outcome(
                    stage_name,
                    ppi,
                    "Typst compiler binary disappeared (re-probing toolchain failed).",
                    argv=safe_argv,
                )

        return _finalize_typst_run(
            tmp,
            doc=doc,
            user_text=user_text,
            user_preamble=user_preamble,
            line_map=line_map,
            font_dir=toolchain.font_dir,
            stage_name=stage_name,
            ppi=ppi,
            timeout_s=timeout_s,
            safe_argv=safe_argv,
            result=result,
        )


async def _compile_typst_multi(
    doc: str,
    *,
    user_text: str,
    user_start_line: int,
    toolchain: RenderToolchain,
    ppi: int = 288,
    timeout_s: float = 8.0,
) -> tuple[bytes, ...]:
    lmap = SourceLineMap(
        user_start=user_start_line,
        user_end=user_start_line + max(1, len(user_text.splitlines())) - 1,
    )
    out = await _compile_typst_traced(
        doc,
        user_text=user_text,
        user_preamble="",
        line_map=lmap,
        toolchain=toolchain,
        ppi=ppi,
        timeout_s=timeout_s,
    )
    if out.fault_stage != "none":
        raise MathRenderError(out.error_message or "Typst compilation failed.")
    return out.pages
