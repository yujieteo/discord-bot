"""XeLaTeX document wrapper builder, error mapper, and sandboxed PDF->PNG compiler."""

from __future__ import annotations

import contextlib
import os
import re
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from friendbot.math_debug import (
    EngineDiagnostic,
    FaultStage,
    SourceLineMap,
    StageTiming,
    classify_exit_signal,
    parse_latex_log,
    redact_argv,
    redact_debug_text,
)
from friendbot.math_themes import MathRenderError, MathStyle
from friendbot.math_toolchain import (
    _COMPILE_SEMAPHORE,
    MAX_PAGES,
    RenderToolchain,
    RunSandboxedFn,
    _collect_png_pages,
    _CompileOutcome,
    _err_diag,
    _run_sandboxed_traced,
    invalidate_render_toolchain_cache,
)

_NEEDS_XELATEX_RE = re.compile(
    r"\\begin\{[A-Za-z*]+\}"
    r"|\\(?:section|subsection|subsubsection|paragraph|chapter|textbf|textit|emph|"
    r"texttt|textsc|textrm|underline|item|footnote|quote|center|newpage|pagebreak|"
    r"clearpage|maketitle|xymatrix|newcommand|renewcommand|providecommand|"
    r"DeclareMathOperator|cancel|bcancel|xcancel|cancelto|xRightarrow|xLeftarrow|"
    r"xleftrightarrow|xrightarrow\[|xleftarrow\[|infer|hypo|AxiomC|UnaryInfC|"
    r"BinaryInfC|TrinaryInfC|DisplayProof|documentclass|toprule|midrule|bottomrule|"
    r"qedhere|tag|label|ref|eqref|cite|hspace|vspace|noindent|par)\b",
    re.S,
)
_PAGINATE_LATEX_RE = re.compile(
    r"\\(?:newpage|pagebreak|clearpage|section|chapter)\b"
    r"|\\begin\{(?:proof|theorem|lemma|proposition|corollary|definition|enumerate)\}"
)

_LATEX_OPS = (
    "Spec",
    "Hom",
    "Ext",
    "Tor",
    "Gal",
    "Aut",
    "End",
    "Ker",
    "coker",
    "im",
    "colim",
)
_DEFAULT_LATEX_SHORTHANDS: tuple[str, ...] = (
    *(f"\\providecommand{{\\{k}}}{{\\mathbb{{{k}}}}}" for k in "RZQCNF"),
    *(f"\\providecommand{{\\{op}}}{{\\operatorname{{{op}}}}}" for op in _LATEX_OPS),
)
_DEFAULT_LATEX_THEOREMS: tuple[tuple[str, str, str], ...] = (
    ("theorem", "Theorem", "plain"),
    ("lemma", "Lemma", "plain"),
    ("proposition", "Proposition", "plain"),
    ("corollary", "Corollary", "plain"),
    ("conjecture", "Conjecture", "plain"),
    ("definition", "Definition", "definition"),
    ("remark", "Remark", "remark"),
    ("example", "Example", "definition"),
)


def _extract_latex_error_message(stdout: str, stderr: str) -> str:
    err_m = re.search(r"(?m)^!\s*(.+)", stdout)
    if err_m:
        msg = err_m.group(1).strip()
        if not msg.endswith(":"):
            return msg
        cont: list[str] = []
        for ln in stdout[err_m.end() :].splitlines():
            if m_cont := re.match(r"^\([^)]+\)\s+(.+)$", ln):
                cont.append(m_cont.group(1).strip())
            elif cont or ln.strip():
                break
        if cont:
            detail = " ".join(cont).split("; ", 1)[0].strip()
            return f"{msg} {detail[:180]}"
        return msg
    if stderr.strip():
        lines = stderr.splitlines()
        return next(
            (ln.strip() for ln in lines if ln.strip()), "LaTeX compilation failed."
        )[:200]
    return "LaTeX compilation failed."


def format_latex_error(
    stdout: str, user_text: str, user_start_line: int, *, stderr: str = ""
) -> str:
    """Map XeLaTeX `! ... l.<N>` log errors back to exact user-relative line."""
    msg = _extract_latex_error_message(stdout, stderr)
    loc_m = re.search(r"(?m)^l\.(\d+)\s*(.*)$", stdout)
    user_lines = user_text.splitlines() or [user_text]
    if loc_m:
        u_line = int(loc_m.group(1)) - user_start_line + 1
        if 1 <= u_line <= len(user_lines):
            src_ln = user_lines[u_line - 1]
            return f"LaTeX error (line {u_line}): {msg}\n```\n{src_ln}\n```"
        if ctx := loc_m.group(2).strip()[:120]:
            return f"LaTeX error: {msg}\n```\n{ctx}\n```"
    return f"LaTeX error: {msg[:200]}"


def _should_paginate_latex(body: str) -> bool:
    return (
        len(body) >= 900
        or body.count("\n") >= 18
        or bool(_PAGINATE_LATEX_RE.search(body))
    )


def _parse_pdfinfo_boxes(stdout: str) -> tuple[str, ...]:
    pat = re.compile(r"^\s*Page(?:\s+\d+)?\s+size:\s*(.+)$")
    return tuple(
        m.group(1).strip() for ln in stdout.splitlines() if (m := pat.match(ln))
    )[:MAX_PAGES]


def _xelatex_package_lines(
    *, use_buss: bool, use_xy: bool, paginated: bool, visual_debug: bool
) -> list[str]:
    geo = "paperwidth=470pt,paperheight=640pt,margin=26pt" + (
        ",showframe" if visual_debug else ""
    )
    return [
        "\\usepackage{amsmath,amssymb,amsthm,mathtools,stmaryrd,mathrsfs,"
        "dsfont,bm,cancel,booktabs,enumitem,array,xcolor}",
        "\\usepackage{tikz-cd}",
        "\\usepackage{bussproofs}" if use_buss else "\\usepackage{ebproof}",
        *([f"\\usepackage[{geo}]{{geometry}}"] if paginated else []),
        *(["\\usepackage[all]{xy}"] if use_xy else []),
        "\\usepackage{fontspec,unicode-math}",
    ]


def _xelatex_theorem_lines(user_preamble: str, doc_preamble: str) -> list[str]:
    declared = set(
        re.findall(
            r"\\newtheorem\*?\{([A-Za-z0-9_]+)\}", f"{user_preamble}\n{doc_preamble}"
        )
    )
    thm_lines: list[str] = []
    cur_style = ""
    for env_key, env_label, env_style in _DEFAULT_LATEX_THEOREMS:
        if env_key in declared:
            continue
        if env_style != cur_style:
            thm_lines.append(f"\\theoremstyle{{{env_style}}}")
            cur_style = env_style
        thm_lines.append(f"\\newtheorem{{{env_key}}}{{{env_label}}}")
    return thm_lines


def _xelatex_debug_lines(*, paginated: bool, visual_debug: bool) -> list[str]:
    if not visual_debug:
        return []
    frame = (
        "\\AddToHook{shipout/foreground}{\\put(0,0){\\tikz[overlay]{"
        "\\draw[capydebugouter,dashed,line width=0.8pt] "
        "(2pt,-2pt) rectangle (\\paperwidth-2pt,-\\paperheight+2pt);}}}"
        if paginated
        else "\\newsavebox{\\capydbgbox}"
    )
    return [
        "\\overfullrule=6pt",
        "\\definecolor{capydebugouter}{HTML}{FF5555}",
        "\\definecolor{capydebuginner}{HTML}{38BDF8}",
        frame,
    ]


def _append_span(lines: list[str], block: str) -> tuple[int | None, int | None]:
    if not block:
        return None, None
    start = len(lines) + 1
    lines.extend(block.splitlines())
    return start, len(lines)


def _append_xelatex_body(
    lines: list[str],
    body: str,
    *,
    header_tag: str,
    paginated: bool,
    visual_debug: bool,
) -> tuple[int, int]:
    if paginated:
        lines.append("\\pagestyle{empty}")
    if header_tag:
        safe_hdr = header_tag.replace("\\", "").replace("{", "").replace("}", "")
        lines.append(f"{{\\footnotesize\\color{{capymuted}} {safe_hdr}}}\\\\[4pt]")
    if visual_debug and not paginated:
        lines.append("\\begin{lrbox}{\\capydbgbox}\\begin{varwidth}{430pt}")
    stripped_body = body.strip()
    user_start = len(lines) + 1
    lines.extend(stripped_body.splitlines() or [stripped_body])
    user_end = len(lines)
    if visual_debug and not paginated:
        lines.extend(
            [
                "\\end{varwidth}\\end{lrbox}%",
                "\\begin{tikzpicture}[baseline=(n.base)]%",
                "\\node[inner sep=0pt,draw=capydebuginner,dotted,line width=0.8pt] "
                "(n) {\\usebox{\\capydbgbox}};%",
                "\\draw[capydebugouter,dashed,line width=0.8pt] "
                "([xshift=-10pt,yshift=10pt]n.north west) rectangle "
                "([xshift=10pt,yshift=-10pt]n.south east);%",
                "\\end{tikzpicture}",
            ]
        )
    lines.append("\\end{document}")
    return user_start, user_end


def _build_xelatex_doc_traced(
    body: str,
    *,
    style: MathStyle,
    macros: Mapping[str, str],
    user_preamble: str = "",
    doc_preamble: str = "",
    header_tag: str = "",
    paginated: bool = False,
    visual_debug: bool = False,
) -> tuple[str, SourceLineMap]:
    """Build themed XeLaTeX text-mode doc and return `(source, SourceLineMap)`."""
    th = style.theme
    combined_src = f"{user_preamble}\n{doc_preamble}\n{body}"
    use_buss = bool(
        re.search(
            r"\\(?:AxiomC|UnaryInfC|BinaryInfC|TrinaryInfC|DisplayProof)\b",
            combined_src,
        )
    )
    doc_class = (
        "\\documentclass[11pt]{article}"
        if paginated
        else "\\documentclass[border=14pt,varwidth=430pt]{standalone}"
    )
    pkg_lines = _xelatex_package_lines(
        use_buss=use_buss,
        use_xy=r"\xymatrix" in combined_src,
        paginated=paginated,
        visual_debug=visual_debug,
    )
    macro_lines = [
        f"\\providecommand{{{m if m.startswith('\\\\') else '\\\\' + m}}}{{{e}}}"
        for m, e in (macros or {}).items()
    ]
    lines: list[str] = [
        doc_class,
        *pkg_lines,
        f"\\setmainfont{{{style.text_font.latex_family}}}",
        f"\\setmathfont{{{style.math_font.latex_family}}}",
        f"\\definecolor{{capybg}}{{HTML}}{{{th.bg.lstrip('#').upper()}}}",
        f"\\definecolor{{capyink}}{{HTML}}{{{th.ink.lstrip('#').upper()}}}",
        f"\\definecolor{{capymuted}}{{HTML}}{{{th.muted.lstrip('#').upper()}}}",
        f"\\definecolor{{capyaccent}}{{HTML}}{{{th.accent.lstrip('#').upper()}}}",
        "\\pagecolor{capybg}\\color{capyink}",
        "\\tikzcdset{every arrow/.append style={draw=capyink},"
        "every label/.append style={text=capyink}}",
        *([] if use_buss else ["\\ebproofset{rule style=simple,rule thickness=0.6pt}"]),
        *_xelatex_debug_lines(paginated=paginated, visual_debug=visual_debug),
        *_xelatex_theorem_lines(user_preamble, doc_preamble),
    ]
    up_start, up_end = _append_span(lines, user_preamble)
    dp_start, dp_end = _append_span(lines, doc_preamble)
    lines.extend([*macro_lines, *_DEFAULT_LATEX_SHORTHANDS, "\\begin{document}"])
    u_start, u_end = _append_xelatex_body(
        lines,
        body,
        header_tag=header_tag,
        paginated=paginated,
        visual_debug=visual_debug,
    )
    return "\n".join(lines) + "\n", SourceLineMap(
        u_start, u_end, up_start, up_end, dp_start, dp_end
    )


def _build_xelatex_doc(
    body: str,
    *,
    style: MathStyle,
    macros: Mapping[str, str],
    user_preamble: str = "",
    doc_preamble: str = "",
    header_tag: str = "",
    paginated: bool = False,
) -> tuple[str, int]:
    """Build a themed XeLaTeX text-mode document (tight standalone or paginated)."""
    doc, lmap = _build_xelatex_doc_traced(
        body,
        style=style,
        macros=macros,
        user_preamble=user_preamble,
        doc_preamble=doc_preamble,
        header_tag=header_tag,
        paginated=paginated,
    )
    return doc, lmap.user_start


@dataclass(frozen=True, slots=True)
class _TexRun:
    tdir: Path
    tmp: str
    env: dict[str, str]
    toolchain: RenderToolchain
    dpi: int
    safe_argv: tuple[str, ...]
    tex_doc: str
    body: str
    user_preamble: str
    doc_preamble: str
    line_map: SourceLineMap
    run_cmd: RunSandboxedFn
    invalidate_cache: Callable[[], None]

    def fail(
        self,
        fault_stage: FaultStage,
        msg: str,
        diags: tuple[EngineDiagnostic, ...],
        stages: tuple[StageTiming, ...],
        log: str = "",
        pdf_boxes: tuple[str, ...] = (),
    ) -> _CompileOutcome:
        return _CompileOutcome(
            diags,
            stages,
            self.dpi,
            pdf_page_boxes=pdf_boxes,
            redacted_log=log,
            argv=self.safe_argv,
            fault_stage=fault_stage,
            error_message=msg,
        )

    def missing_bin(
        self,
        stage_name: str,
        fault_stage: FaultStage,
        msg: str,
        stages: tuple[StageTiming, ...] = (),
        log: str = "",
    ) -> _CompileOutcome:
        self.invalidate_cache()
        st = (*stages, StageTiming(stage_name, 0, False, detail="missing binary"))
        return self.fail(
            fault_stage, msg, (_err_diag("sandbox", "toolchain-missing", msg),), st, log
        )


def _xelatex_sandbox_env(tmp: str, font_dir: str | None) -> dict[str, str]:
    env = dict(os.environ)
    env["HOME"], env["openin_any"], env["openout_any"] = tmp, "p", "p"
    env["shell_escape"], env["max_print_line"] = "f", "10000"
    env["error_line"], env["half_error_line"] = "254", "238"
    if font_dir:
        fc = Path(tmp) / "fonts.conf"
        fc.write_text(
            f'<?xml version="1.0"?><fontconfig><dir>{font_dir}</dir>'
            "<selectfont><rejectfont>"
            '<pattern><patelt name="variable"><bool>true</bool></patelt></pattern>'
            "<glob>*[*]*</glob></rejectfont></selectfont></fontconfig>\n",
            encoding="utf-8",
        )
        env["FONTCONFIG_FILE"] = str(fc)
    return env


def _read_xelatex_logs(
    run: _TexRun, stdout: str, stderr: str
) -> tuple[str, str, str, str]:
    log_path = run.tdir / "doc.log"
    raw_log = ""
    if log_path.is_file():
        with contextlib.suppress(OSError):
            raw_log = log_path.read_text(encoding="utf-8", errors="replace")
    fd = run.toolchain.font_dir
    red_log = redact_debug_text(raw_log or stdout, sandbox_dir=run.tmp, font_dir=fd)
    red_out = redact_debug_text(stdout, sandbox_dir=run.tmp, font_dir=fd)
    red_err = redact_debug_text(stderr, sandbox_dir=run.tmp, font_dir=fd)
    combined = (
        f"{red_log}\n--- xelatex stderr ---\n{red_err}".strip()
        if red_err.strip()
        else red_log
    )
    return red_log, red_out, red_err, combined


def _xelatex_compile_failure(
    run: _TexRun,
    rc: int,
    tex_ms: int,
    diags: tuple[EngineDiagnostic, ...],
    logs: tuple[str, str, str, str],
) -> _CompileOutcome:
    red_log, red_out, red_err, combined_log = logs
    sig_stage, sig_name = classify_exit_signal(rc)
    if sig_stage in {"sandbox_oom", "sandbox_timeout"}:
        msg = (
            "XeLaTeX was killed by the sandbox memory limit (OOM)."
            if sig_stage == "sandbox_oom"
            else "XeLaTeX exceeded the sandbox CPU limit (SIGXCPU)."
        )
        st = StageTiming("xelatex", tex_ms, False, rc, sig_name, sig_stage)
        d = _err_diag("sandbox", sig_stage.replace("_", "-"), msg)
        return run.fail(sig_stage, msg, (d, *diags), (st,), combined_log)

    fallback = format_latex_error(
        red_out or red_log, run.body, run.line_map.user_start, stderr=red_err
    )
    errs = [d for d in diags if d.severity == "error"]
    final_diags = diags if errs else (_err_diag("user", "tex-error", fallback), *diags)
    errs = errs or [final_diags[0]]
    fault: FaultStage = (
        "preamble"
        if all(d.origin in {"user_preamble", "doc_preamble"} for d in errs)
        else "compile"
    )
    st = StageTiming("xelatex", tex_ms, False, rc, sig_name)
    return run.fail(fault, fallback, final_diags, (st,), combined_log)


async def _probe_pdfinfo_stage(
    run: _TexRun, pdf_path: Path, stages: list[StageTiming]
) -> tuple[str, ...]:
    if not run.toolchain.pdfinfo_bin:
        return ()
    try:
        rc_pi, pi_out, _, pi_ms, pi_to = await run.run_cmd(
            [run.toolchain.pdfinfo_bin, str(pdf_path)],
            cwd=run.tmp,
            env=run.env,
            timeout_s=2.0,
            cpu_secs=2,
            mem_mb=512,
        )
    except FileNotFoundError:
        run.invalidate_cache()
        return ()
    if pi_to or rc_pi != 0:
        return ()
    pdf_boxes = _parse_pdfinfo_boxes(pi_out)
    stages.append(
        StageTiming("pdfinfo", pi_ms, True, 0, detail=pdf_boxes[0] if pdf_boxes else "")
    )
    return pdf_boxes


def _rasterize_failure(
    run: _TexRun,
    ppm_res: tuple[int, str, int, bool],
    combined_log: str,
    pdf_boxes: tuple[str, ...],
    diags: tuple[EngineDiagnostic, ...],
    stages: list[StageTiming],
) -> _CompileOutcome:
    rc_ppm, red_err, ppm_ms, ppm_to = ppm_res
    sig_stage, sig_name = classify_exit_signal(rc_ppm)
    fault_s: FaultStage = (
        "sandbox_timeout"
        if ppm_to
        else (
            sig_stage
            if sig_stage in {"sandbox_oom", "sandbox_timeout"}
            else "rasterize"
        )
    )
    msg = (
        "PDF rasterization timed out."
        if ppm_to
        else f"PDF rasterization failed: {red_err[:160] or f'exit {rc_ppm}'}"
    )
    sig = sig_name or ("SIGKILL" if ppm_to else "")
    stages.append(StageTiming("pdftoppm", ppm_ms, False, rc_ppm, sig, fault_s))
    r_diag = _err_diag("rasterizer", "rasterizer-error", msg)
    return run.fail(
        fault_s, msg, (*diags, r_diag), tuple(stages), combined_log, pdf_boxes
    )


async def _rasterize_xelatex_pdf(
    run: _TexRun,
    pdf_path: Path,
    diags: tuple[EngineDiagnostic, ...],
    stages: list[StageTiming],
    combined_log: str,
) -> _CompileOutcome:
    pdf_boxes = await _probe_pdfinfo_stage(run, pdf_path, stages)
    assert run.toolchain.pdftoppm_bin is not None
    ppm_cmd = [
        run.toolchain.pdftoppm_bin,
        "-png",
        "-r",
        str(run.dpi),
        "-f",
        "1",
        "-l",
        str(MAX_PAGES),
        str(pdf_path),
        str(run.tdir / "page"),
    ]
    try:
        rc_ppm, _, err_ppm, ppm_ms, ppm_to = await run.run_cmd(
            ppm_cmd, cwd=run.tmp, env=run.env, timeout_s=6.0, cpu_secs=5, mem_mb=1536
        )
    except FileNotFoundError:
        msg = "pdftoppm rasterizer binary disappeared (re-probing toolchain failed)."
        return run.missing_bin(
            "pdftoppm", "rasterize", msg, tuple(stages), combined_log
        )

    red_err = redact_debug_text(
        err_ppm, sandbox_dir=run.tmp, font_dir=run.toolchain.font_dir
    )
    if red_err.strip():
        combined_log = f"{combined_log}\n--- pdftoppm stderr ---\n{red_err}".strip()
    if ppm_to or rc_ppm != 0:
        return _rasterize_failure(
            run,
            (rc_ppm, red_err, ppm_ms, ppm_to),
            combined_log,
            pdf_boxes,
            diags,
            stages,
        )
    stages.append(StageTiming("pdftoppm", ppm_ms, True, 0, detail=f"{run.dpi} dpi"))
    st_tup = tuple(stages)
    return _collect_png_pages(
        run.tdir,
        empty_msg="XeLaTeX produced zero rasterized pages.",
        empty_stages=st_tup,
        ok_stages_fn=lambda _n: st_tup,
        diags=diags,
        full_log=combined_log,
        safe_argv=run.safe_argv,
        dpi=run.dpi,
        pdf_boxes=pdf_boxes,
    )


async def _run_xelatex_in_sandbox(
    run: _TexRun, cmd: list[str], timeout_s: float
) -> _CompileOutcome:
    try:
        rc, stdout, stderr, tex_ms, timed_out = await run.run_cmd(
            cmd, cwd=run.tmp, env=run.env, timeout_s=timeout_s, cpu_secs=9, mem_mb=2048
        )
    except FileNotFoundError:
        msg = "XeLaTeX compiler binary disappeared (re-probing toolchain failed)."
        return run.missing_bin("xelatex", "compile", msg)

    logs = _read_xelatex_logs(run, stdout, stderr)
    red_log, red_out, red_err, combined_log = logs
    if timed_out:
        msg = f"Compilation timed out (>{timeout_s:.1f}s — check for loops)."
        hint = ("Check for infinite macro or TikZ loops.",)
        st = StageTiming("xelatex", tex_ms, False, rc, "SIGKILL", "timeout")
        d = _err_diag("sandbox", "sandbox-timeout", msg, hint)
        return run.fail("sandbox_timeout", msg, (d,), (st,), combined_log)

    diags = parse_latex_log(
        red_log,
        stdout=red_out,
        stderr=red_err,
        user_text=run.body.strip(),
        user_preamble=run.user_preamble,
        doc_preamble=run.doc_preamble,
        wrapped_source=run.tex_doc,
        line_map=run.line_map,
    )
    pdf_path = run.tdir / "doc.pdf"
    if rc != 0 or not pdf_path.is_file():
        return _xelatex_compile_failure(run, rc, tex_ms, diags, logs)
    return await _rasterize_xelatex_pdf(
        run, pdf_path, diags, [StageTiming("xelatex", tex_ms, True, 0)], combined_log
    )


async def _compile_xelatex_traced(
    body: str,
    *,
    style: MathStyle,
    macros: Mapping[str, str],
    user_preamble: str,
    doc_preamble: str,
    header_tag: str,
    paginated: bool,
    toolchain: RenderToolchain,
    visual_debug: bool = False,
    timeout_s: float = 12.0,
    run_cmd: RunSandboxedFn = _run_sandboxed_traced,
    invalidate_cache: Callable[[], None] = invalidate_render_toolchain_cache,
) -> tuple[str, SourceLineMap, _CompileOutcome]:
    tex_doc, line_map = _build_xelatex_doc_traced(
        body,
        style=style,
        macros=macros,
        user_preamble=user_preamble,
        doc_preamble=doc_preamble,
        header_tag=header_tag,
        paginated=paginated,
        visual_debug=visual_debug,
    )
    dpi = 220 if paginated else 288
    if not toolchain.xelatex_bin or not toolchain.pdftoppm_bin:
        msg = "XeLaTeX / pdftoppm toolchain is unavailable on this host."
        d = _err_diag("sandbox", "toolchain-missing", msg)
        st = StageTiming("xelatex", 0, False, detail="missing binary")
        return (
            tex_doc,
            line_map,
            _CompileOutcome((d,), (st,), dpi, fault_stage="compile", error_message=msg),
        )

    with tempfile.TemporaryDirectory(prefix="capy-tex-") as tmp:
        tdir = Path(tmp)
        tex_path = tdir / "doc.tex"
        tex_path.write_text(tex_doc, encoding="utf-8")
        cmd = [
            toolchain.xelatex_bin,
            "-no-shell-escape",
            "-interaction=nonstopmode",
            "-halt-on-error",
            "-file-line-error",
            f"-output-directory={tmp}",
            str(tex_path),
        ]
        safe_argv = redact_argv(cmd, sandbox_dir=tmp, font_dir=toolchain.font_dir)
        env = _xelatex_sandbox_env(tmp, toolchain.font_dir)
        run = _TexRun(
            tdir,
            tmp,
            env,
            toolchain,
            dpi,
            safe_argv,
            tex_doc,
            body,
            user_preamble,
            doc_preamble,
            line_map,
            run_cmd,
            invalidate_cache,
        )
        async with _COMPILE_SEMAPHORE:
            return tex_doc, line_map, await _run_xelatex_in_sandbox(run, cmd, timeout_s)


async def _compile_xelatex_multi(
    body: str,
    *,
    style: MathStyle,
    macros: Mapping[str, str],
    user_preamble: str,
    doc_preamble: str,
    header_tag: str,
    paginated: bool,
    toolchain: RenderToolchain,
    timeout_s: float = 12.0,
) -> tuple[bytes, ...]:
    _, _, out = await _compile_xelatex_traced(
        body,
        style=style,
        macros=macros,
        user_preamble=user_preamble,
        doc_preamble=doc_preamble,
        header_tag=header_tag,
        paginated=paginated,
        toolchain=toolchain,
        timeout_s=timeout_s,
    )
    if out.fault_stage != "none":
        raise MathRenderError(out.error_message or "LaTeX compilation failed.")
    return out.pages
