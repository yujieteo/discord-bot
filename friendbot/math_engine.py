"""Kernel-sandboxed dual-engine LaTeX (MiTeX + XeLaTeX) & Typst math compiler."""
# ruff: noqa: RUF001

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import re
import resource
import shutil
import signal
import struct
import sys
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from friendbot.math_themes import (
    MAX_RENDER_INPUT_LEN,
    STYLE_VERSION,
    MathRenderError,
    MathStyle,
    resolve_math_style,
)

ENGINE_CACHE_VERSION = "v3"
MAX_PAGES = 4
MAX_PIXEL_SIDE = 4200
MAX_MACROS_PER_USER = 40
MAX_MACRO_EXPANSION_LEN = 160

# Offline-vendored Typst packages pinned in flake.nix
ALLOWED_TYPST_PACKAGES: frozenset[str] = frozenset(
    {
        "@preview/mitex:0.2.7",
        "@preview/fletcher:0.5.8",
        "@preview/curryst:0.6.0",
        "@preview/cetz:0.5.2",
    }
)

# Defense-in-depth input guards (real isolation is enforced by OS/engine sandbox!)
_FORBIDDEN_TYPST_RE = re.compile(
    r"(?:^|[^A-Za-z0-9_])#?\s*(?:read|image|include|csv|json|toml|yaml|"
    r"xml|cbor|plugin|bibliography|eval)\s*\("
    r"|sys\s*\.\s*inputs"
    r"|#while\b"
    r"|#import\s+\"(?!@preview/(?:fletcher|curryst|cetz|mitex):)",
    re.I,
)
_FORBIDDEN_LATEX_RE = re.compile(
    r"\\(?:write18|immediate|openin|openout|read|readline|input|include|"
    r"verbatiminput|catcode|directlua|luaexec|luadirect|csname|expandafter|"
    r"newwrite|newread|closein|closeout|special|pdffile|shellescape)\b"
    r"|\^\^",
    re.I,
)
# LaTeX constructs that require real XeLaTeX (diagrams, proof trees, multi-line align)
_NEEDS_XELATEX_RE = re.compile(
    r"\\begin\{(?:tikzcd|tikzpicture|prooftree|ebproof|CD|align\*?|flalign\*?|"
    r"gather\*?|multline\*?|eqnarray\*?|enumerate|itemize|tabular)\}"
    r"|\\(?:xymatrix|newcommand|renewcommand|DeclareMathOperator|cancel|bcancel|"
    r"xcancel|cancelto|xRightarrow|xLeftarrow|xleftrightarrow|xrightarrow\[|"
    r"xleftarrow\[|infer|hypo|AxiomC|UnaryInfC|BinaryInfC|TrinaryInfC|"
    r"DisplayProof|documentclass)\b",
    re.S,
)
_MATH_SPAN_RE = re.compile(
    r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|\\\((.+?)\\\)|(?<!\\)\$(?!\s)(.+?)(?<!\s)(?<!\\)\$",
    re.S,
)
_ESCAPED_DELIM_RE = re.compile(r"\\\\([()\[\]])")
_MACRO_NAME_RE = re.compile(r"^\\?[A-Za-z]{1,24}$")


@dataclass(frozen=True)
class RenderToolchain:
    typst_bin: str | None
    font_dir: str | None
    xelatex_bin: str | None
    pdftoppm_bin: str | None


@dataclass(frozen=True)
class RenderResult:
    pages: tuple[bytes, ...]
    engine: str  # "Typst" | "Typst · MiTeX" | "XeLaTeX"
    compile_ms: int
    cached: bool = False


_TOOLCHAIN_CACHE: RenderToolchain | None = None


async def resolve_render_toolchain() -> RenderToolchain:
    """Resolve `typst`, `CAPY_TYPST_FONTS`, `xelatex`, and `pdftoppm` (Nix-safe)."""
    global _TOOLCHAIN_CACHE
    if _TOOLCHAIN_CACHE is not None:
        return _TOOLCHAIN_CACHE

    typst_bin = shutil.which("typst")
    font_dir = os.environ.get("CAPY_TYPST_FONTS", "").strip() or None
    xelatex_bin = shutil.which("xelatex")
    pdftoppm_bin = shutil.which("pdftoppm")
    if font_dir and not Path(font_dir).is_dir():
        font_dir = None

    if not (typst_bin and font_dir and xelatex_bin and pdftoppm_bin):
        nix_bin = shutil.which("nix")
        repo_root = Path(__file__).resolve().parent.parent
        if nix_bin and (repo_root / "flake.nix").is_file():
            for extra in (("--offline",), ()):
                try:
                    proc = await asyncio.create_subprocess_exec(
                        nix_bin,
                        "develop",
                        str(repo_root),
                        *extra,
                        "--command",
                        "sh",
                        "-c",
                        'printf "%s\n%s\n%s\n%s\n" '
                        '"$(command -v typst || true)" '
                        '"$CAPY_TYPST_FONTS" '
                        '"$(command -v xelatex || true)" '
                        '"$(command -v pdftoppm || true)"',
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.DEVNULL,
                    )
                    out, _ = await asyncio.wait_for(proc.communicate(), timeout=25.0)
                    lines = out.decode("utf-8", "replace").splitlines()
                    if proc.returncode == 0 and len(lines) >= 4:
                        tb = lines[0].strip() or typst_bin
                        fd = lines[1].strip() or font_dir
                        xe = lines[2].strip() or xelatex_bin
                        pp = lines[3].strip() or pdftoppm_bin
                        typst_bin = tb if tb and os.access(tb, os.X_OK) else typst_bin
                        font_dir = fd if fd and Path(fd).is_dir() else font_dir
                        xelatex_bin = (
                            xe if xe and os.access(xe, os.X_OK) else xelatex_bin
                        )
                        pdftoppm_bin = (
                            pp if pp and os.access(pp, os.X_OK) else pdftoppm_bin
                        )
                        break
                except (OSError, TimeoutError):
                    continue

    _TOOLCHAIN_CACHE = RenderToolchain(
        typst_bin=typst_bin,
        font_dir=font_dir,
        xelatex_bin=xelatex_bin,
        pdftoppm_bin=pdftoppm_bin,
    )
    return _TOOLCHAIN_CACHE


# ── Macro Validation & Expansion ─────────────────────────────────────────


def validate_macro(name: str, expansion: str) -> tuple[str, str]:
    """Validate a safe per-user math shorthand macro (e.g. `\\R` -> `\\mathbb{R}`)."""
    raw_name = name.strip()
    if not _MACRO_NAME_RE.fullmatch(raw_name):
        raise MathRenderError(
            "Macro name must be 1-24 ASCII letters (e.g. `\\R`, `Spec`, `\\cO`)."
        )
    canon = raw_name if raw_name.startswith("\\") else f"\\{raw_name}"
    exp = expansion.strip()
    if not exp or len(exp) > MAX_MACRO_EXPANSION_LEN:
        raise MathRenderError(
            f"Macro expansion must be 1-{MAX_MACRO_EXPANSION_LEN} characters."
        )
    if _FORBIDDEN_LATEX_RE.search(exp) or _FORBIDDEN_TYPST_RE.search(exp):
        raise MathRenderError("Macro expansion contains disallowed directives.")
    # Guard against direct self-recursion
    if re.search(rf"\\{re.escape(canon[1:])}(?![A-Za-z])", exp):
        raise MathRenderError("Self-referential macros are not allowed.")
    return canon, exp


def expand_user_latex_macros(text: str, macros: Mapping[str, str]) -> str:
    """Safely expand validated 0-arg user LaTeX macros (max 2 non-cyclic passes)."""
    if not macros or not text:
        return text
    ordered = sorted(macros.items(), key=lambda kv: -len(kv[0]))
    s = text
    for _ in range(2):
        prev = s
        for name, expansion in ordered:
            cmd = name[1:] if name.startswith("\\") else name
            s = re.sub(
                rf"\\{re.escape(cmd)}(?![A-Za-z])",
                lambda _m, rep=expansion: rep,
                s,
            )
        if s == prev:
            break
    return s


# ── Validation & OS Sandbox Process Runner ───────────────────────────────


def validate_engine_input(raw: str, *, mode: str) -> str:
    cleaned = raw.strip()
    if not cleaned:
        raise MathRenderError("Provide a LaTeX or Typst formula to render.")
    if len(cleaned) > MAX_RENDER_INPUT_LEN:
        raise MathRenderError(
            f"Input too long ({len(cleaned)} > {MAX_RENDER_INPUT_LEN} chars)."
        )
    if mode == "typst":
        if _FORBIDDEN_TYPST_RE.search(cleaned):
            raise MathRenderError(
                "Blocked unsafe Typst directive (file/network/eval/while disabled)."
            )
    else:
        if _FORBIDDEN_LATEX_RE.search(cleaned):
            raise MathRenderError(
                "Blocked unsafe LaTeX primitive (file I/O, shell-escape, catcode)."
            )
    return cleaned


def _make_rlimit_preexec(cpu_secs: int, mem_mb: int) -> object:
    def _apply() -> None:
        os.setsid()
        with contextlib.suppress(OSError, ValueError):
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_secs, cpu_secs))
        with contextlib.suppress(OSError, ValueError):
            fsize = 25 * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_FSIZE, (fsize, fsize))
        if sys.platform.startswith("linux"):
            with contextlib.suppress(OSError, ValueError):
                as_bytes = mem_mb * 1024 * 1024
                resource.setrlimit(resource.RLIMIT_AS, (as_bytes, as_bytes))

    return _apply


async def _run_sandboxed(
    cmd: list[str],
    *,
    cwd: str,
    env: dict[str, str],
    timeout_s: float,
    cpu_secs: int,
    mem_mb: int,
) -> tuple[int, str, str]:
    preexec = _make_rlimit_preexec(cpu_secs, mem_mb)
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=cwd,
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        preexec_fn=preexec,  # type: ignore[arg-type]
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(
            proc.communicate(), timeout=timeout_s
        )
    except TimeoutError as exc:
        with contextlib.suppress(ProcessLookupError, OSError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(Exception):
            await proc.wait()
        raise MathRenderError(
            f"Compilation timed out (>{timeout_s:.1f}s limit — check for loops)."
        ) from exc
    return (
        proc.returncode if proc.returncode is not None else -1,
        stdout_b.decode("utf-8", "replace"),
        stderr_b.decode("utf-8", "replace"),
    )


def _check_png_bounds(png_bytes: bytes) -> bytes:
    if not png_bytes.startswith(b"\x89PNG\r\n\x1a\n") or len(png_bytes) < 24:
        raise MathRenderError("Compiler produced an invalid PNG image.")
    w, h = struct.unpack(">II", png_bytes[16:24])
    if w < 16 or h < 16 or w > MAX_PIXEL_SIDE or h > MAX_PIXEL_SIDE:
        raise MathRenderError(
            f"Rendered canvas {w}×{h}px exceeds safe bounds (max {MAX_PIXEL_SIDE}px)."
        )
    return png_bytes


# ── Preamble-Offset Error Diagnostic Mappers ─────────────────────────────


def format_typst_error(stderr: str, user_text: str, user_start_line: int) -> str:
    """Map Typst stderr diagnostics back to exact user-relative line & column."""
    err_m = re.search(r"error:\s*(.+)", stderr)
    msg = err_m.group(1).strip() if err_m else "Typst compilation failed."
    loc_m = re.search(r":(\d+):(\d+)", stderr)
    user_lines = user_text.splitlines() or [user_text]
    if loc_m:
        raw_line = int(loc_m.group(1))
        col = max(1, int(loc_m.group(2)))
        u_line = raw_line - user_start_line + 1
        if 1 <= u_line <= len(user_lines):
            src_ln = user_lines[u_line - 1]
            caret = " " * min(col - 1, len(src_ln)) + "^"
            return (
                f"Typst error (line {u_line}, col {col}): {msg}\n"
                f"```\n{src_ln}\n{caret}\n```"
            )
    return f"Typst error: {msg[:200]}"


def format_latex_error(stdout: str, user_text: str, user_start_line: int) -> str:
    """Map XeLaTeX `! ... l.<N>` log errors back to exact user-relative line."""
    err_m = re.search(r"(?m)^!\s*(.+)", stdout)
    msg = err_m.group(1).strip() if err_m else "LaTeX compilation failed."
    loc_m = re.search(r"(?m)^l\.(\d+)\s*(.*)$", stdout)
    user_lines = user_text.splitlines() or [user_text]
    if loc_m:
        raw_line = int(loc_m.group(1))
        u_line = raw_line - user_start_line + 1
        if 1 <= u_line <= len(user_lines):
            src_ln = user_lines[u_line - 1]
            return f"LaTeX error (line {u_line}): {msg}\n```\n{src_ln}\n```"
        ctx = loc_m.group(2).strip()[:120]
        if ctx:
            return f"LaTeX error: {msg}\n```\n{ctx}\n```"
    return f"LaTeX error: {msg[:200]}"


# ── Typst Template Builders (Native Typst & MiTeX LaTeX) ─────────────────


def _esc_typ(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def _mitex_raw_literal(tex: str) -> str:
    """Safely fence arbitrary TeX inside a Typst raw string literal."""
    ticks = "`"
    while ticks in tex:
        ticks += "`"
    return f"{ticks}{tex}{ticks}"


def _build_mitex_body(raw_latex: str) -> str:
    """Build Typst markup using `@preview/mitex:0.2.7` for faithful LaTeX math."""
    s = _ESCAPED_DELIM_RE.sub(r"\\\1", raw_latex.strip())
    if not _MATH_SPAN_RE.search(s):
        return f"#mitex({_mitex_raw_literal(s)})"

    parts: list[str] = []
    last = 0
    for m in _MATH_SPAN_RE.finditer(s):
        prose = s[last : m.start()]
        if prose:
            esc = (
                prose.replace("\\", "\\\\")
                .replace("#", "\\#")
                .replace("$", "\\$")
                .replace("@", "\\@")
                .replace("<", "\\<")
                .replace(">", "\\>")
            )
            parts.append(esc)
        is_display = bool(m.group(1) or m.group(2))
        inner = (m.group(1) or m.group(2) or m.group(3) or m.group(4) or "").strip()
        if is_display:
            parts.append(f"\n#mitex({_mitex_raw_literal(inner)})\n")
        else:
            parts.append(f"#mi({_mitex_raw_literal(inner)})")
        last = m.end()
    tail = s[last:]
    if tail:
        parts.append(
            tail.replace("\\", "\\\\")
            .replace("#", "\\#")
            .replace("$", "\\$")
            .replace("@", "\\@")
            .replace("<", "\\<")
            .replace(">", "\\>")
        )
    return "".join(parts).strip()


def _build_typst_wrapper(
    body: str,
    *,
    style: MathStyle,
    imports: tuple[str, ...] = (),
    header_tag: str = "",
    center_body: bool = True,
) -> tuple[str, int]:
    """Return `(typst_source, user_body_start_line_1based)`."""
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
        f'#block(fill: rgb("{th.bg}"), stroke: 0.75pt + rgb("{th.border}"), '
        "radius: 9pt, inset: (x: 18pt, y: 14pt))[",
    ]
    if header_tag:
        lines.append(
            f'#text(size: 8.5pt, weight: "medium", fill: rgb("{th.muted}"))'
            f'["{_esc_typ(header_tag)}"]'
        )
        lines.append("#v(4pt)")
    align_expr = "align(center, c)" if center_body else "c"
    lines.append("#context {")
    lines.append("  let c = [")
    user_start_line = len(lines) + 1
    lines.append(body)
    lines.append("  ]")
    lines.append("  let m = measure(c)")
    lines.append("  let w = calc.max(96pt, calc.min(m.width + 2pt, 360pt))")
    lines.append(f"  block(width: w, {align_expr})")
    lines.append("}")
    lines.append("]")
    return "\n".join(lines) + "\n", user_start_line


# ── Hardened XeLaTeX Builder & Compiler ──────────────────────────────────


def _build_xelatex_doc(
    raw_latex: str,
    *,
    style: MathStyle,
    macros: Mapping[str, str] = (),  # type: ignore[assignment]
    header_tag: str = "",
) -> tuple[str, int]:
    """Build a themed XeLaTeX `standalone` document with exact user start line."""
    th = style.theme
    bg_hex = th.bg.lstrip("#").upper()
    ink_hex = th.ink.lstrip("#").upper()
    mut_hex = th.muted.lstrip("#").upper()
    acc_hex = th.accent.lstrip("#").upper()
    s = raw_latex.strip()

    # Auto-wrap bare math (no $ / \[ / \begin{...}) in display math \[ ... \]
    has_env_or_delim = bool(
        _MATH_SPAN_RE.search(s)
        or re.search(
            r"\\begin\{(?:align|flalign|gather|multline|eqnarray|equation|"
            r"tikzcd|tikzpicture|prooftree|ebproof|tabular|enumerate|itemize)",
            s,
        )
    )
    if re.search(r"\\begin\{(?:tikzcd|prooftree|ebproof)", s) and not re.search(
        r"\\\[|\$\$", s
    ):
        # tikzcd renders cleanly inside \[ ... \] unless already wrapped
        body = f"\\[\n{s}\n\\]" if r"\begin{tikzcd}" in s else s
    elif has_env_or_delim:
        body = s
    else:
        body = f"\\[\n{s}\n\\]"

    macro_lines: list[str] = []
    for m_name, m_exp in (macros or {}).items():
        cmd = m_name if m_name.startswith("\\") else f"\\{m_name}"
        macro_lines.append(f"\\providecommand{{{cmd}}}{{{m_exp}}}")

    use_buss = bool(
        re.search(r"\\(?:AxiomC|UnaryInfC|BinaryInfC|TrinaryInfC|DisplayProof)\b", s)
    )
    use_xy = r"\xymatrix" in s
    pkg_lines = [
        "\\usepackage{amsmath,amssymb,mathtools,stmaryrd,cancel,xcolor}",
        "\\usepackage{tikz-cd}",
        "\\usepackage{bussproofs}" if use_buss else "\\usepackage{ebproof}",
    ]
    if use_xy:
        pkg_lines.append("\\usepackage[all]{xy}")
    pkg_lines.append("\\usepackage{fontspec,unicode-math}")

    lines: list[str] = [
        "\\documentclass[border=14pt,varwidth=380pt]{standalone}",
        *pkg_lines,
        f"\\setmainfont{{{style.text_font.typst_family}}}",
        f"\\setmathfont{{{style.math_font.typst_family}}}",
        f"\\definecolor{{capybg}}{{HTML}}{{{bg_hex}}}",
        f"\\definecolor{{capyink}}{{HTML}}{{{ink_hex}}}",
        f"\\definecolor{{capymuted}}{{HTML}}{{{mut_hex}}}",
        f"\\definecolor{{capyaccent}}{{HTML}}{{{acc_hex}}}",
        "\\pagecolor{capybg}\\color{capyink}",
        "\\tikzcdset{every arrow/.append style={draw=capyink},"
        "every label/.append style={text=capyink}}",
        *([] if use_buss else ["\\ebproofset{rule style=simple,rule thickness=0.6pt}"]),
        *macro_lines,
        "\\begin{document}",
    ]
    if header_tag:
        safe_hdr = header_tag.replace("\\", "").replace("{", "").replace("}", "")
        lines.append(f"{{\\footnotesize\\color{{capymuted}} {safe_hdr}}}\\\\[4pt]")
    user_start_line = len(lines) + 1
    lines.append(body)
    lines.append("\\end{document}")
    return "\n".join(lines) + "\n", user_start_line


# ── Unified Compilation Pipelines ────────────────────────────────────────


async def _compile_typst_multi(
    doc: str,
    *,
    user_text: str,
    user_start_line: int,
    toolchain: RenderToolchain,
    timeout_s: float = 3.5,
) -> tuple[bytes, ...]:
    if not toolchain.typst_bin:
        raise MathRenderError("Typst compiler is unavailable on this host.")
    with tempfile.TemporaryDirectory(prefix="capy-typ-") as tmp:
        src = Path(tmp) / "doc.typ"
        out_tpl = Path(tmp) / "page-{0p}.png"
        src.write_text(doc, encoding="utf-8")
        cmd = [
            toolchain.typst_bin,
            "compile",
            "--format",
            "png",
            "--ppi",
            "288",
            "--root",
            tmp,
        ]
        if toolchain.font_dir:
            cmd.extend(["--ignore-system-fonts", "--font-path", toolchain.font_dir])
        cmd.extend([str(src), str(out_tpl)])
        env = dict(os.environ)
        env["HOME"] = tmp
        rc, _, stderr = await _run_sandboxed(
            cmd,
            cwd=tmp,
            env=env,
            timeout_s=timeout_s,
            cpu_secs=3,
            mem_mb=768,
        )
        if rc != 0:
            raise MathRenderError(
                format_typst_error(stderr, user_text, user_start_line)
            )
        png_files = sorted(Path(tmp).glob("page-*.png"))[:MAX_PAGES]
        if not png_files:
            raise MathRenderError("Typst compiled with zero output pages.")
        return tuple(_check_png_bounds(p.read_bytes()) for p in png_files)


async def _compile_xelatex_multi(
    raw_latex: str,
    *,
    style: MathStyle,
    macros: Mapping[str, str],
    header_tag: str,
    toolchain: RenderToolchain,
    timeout_s: float = 8.0,
) -> tuple[bytes, ...]:
    if not toolchain.xelatex_bin or not toolchain.pdftoppm_bin:
        raise MathRenderError(
            "XeLaTeX / pdftoppm toolchain is unavailable on this host."
        )
    tex_doc, user_start = _build_xelatex_doc(
        raw_latex, style=style, macros=macros, header_tag=header_tag
    )
    with tempfile.TemporaryDirectory(prefix="capy-tex-") as tmp:
        tdir = Path(tmp)
        tex_path = tdir / "doc.tex"
        tex_path.write_text(tex_doc, encoding="utf-8")
        env = dict(os.environ)
        env["HOME"] = tmp
        env["openin_any"] = "p"
        env["openout_any"] = "p"
        env["shell_escape"] = "f"
        if toolchain.font_dir:
            fc = tdir / "fonts.conf"
            fc.write_text(
                f'<?xml version="1.0"?><fontconfig><dir>{toolchain.font_dir}</dir>'
                "</fontconfig>\n",
                encoding="utf-8",
            )
            env["FONTCONFIG_FILE"] = str(fc)
        rc, stdout, _ = await _run_sandboxed(
            [
                toolchain.xelatex_bin,
                "-no-shell-escape",
                "-interaction=nonstopmode",
                "-halt-on-error",
                f"-output-directory={tmp}",
                str(tex_path),
            ],
            cwd=tmp,
            env=env,
            timeout_s=timeout_s,
            cpu_secs=6,
            mem_mb=1200,
        )
        pdf_path = tdir / "doc.pdf"
        if rc != 0 or not pdf_path.is_file():
            raise MathRenderError(format_latex_error(stdout, raw_latex, user_start))

        rc_ppm, _, err_ppm = await _run_sandboxed(
            [
                toolchain.pdftoppm_bin,
                "-png",
                "-r",
                "288",
                "-f",
                "1",
                "-l",
                str(MAX_PAGES),
                str(pdf_path),
                str(tdir / "page"),
            ],
            cwd=tmp,
            env=env,
            timeout_s=4.0,
            cpu_secs=3,
            mem_mb=768,
        )
        if rc_ppm != 0:
            raise MathRenderError(f"PDF rasterization failed: {err_ppm[:160]}")
        png_files = sorted(tdir.glob("page-*.png"))[:MAX_PAGES]
        if not png_files:
            raise MathRenderError("XeLaTeX produced zero rasterized pages.")
        return tuple(_check_png_bounds(p.read_bytes()) for p in png_files)


def _cache_load(cache_dir: Path | None, digest: str) -> tuple[bytes, ...] | None:
    if cache_dir is None:
        return None
    meta = cache_dir / f"{digest}.meta"
    if not meta.is_file():
        return None
    try:
        count = int(meta.read_text(encoding="utf-8").strip().split(":", 1)[0])
        pages: list[bytes] = []
        for idx in range(1, count + 1):
            p = cache_dir / f"{digest}-p{idx}.png"
            data = p.read_bytes()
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


async def render_math_pipeline(
    raw_input: str,
    *,
    mode: str = "latex",
    style: MathStyle | None = None,
    macros: Mapping[str, str] | None = None,
    header_tag: str = "",
    cache_dir: Path | None = None,
) -> RenderResult:
    """Faithful dual-engine OS-sandboxed LaTeX & Typst renderer with disk caching."""
    t0 = time.monotonic()
    validated = validate_engine_input(raw_input, mode=mode)
    st = style or resolve_math_style()
    macro_map = dict(macros or {})

    macro_sig = ";".join(f"{k}={v}" for k, v in sorted(macro_map.items()))
    cache_key = (
        f"{ENGINE_CACHE_VERSION}:{STYLE_VERSION}:{mode}:{st.theme.key}:"
        f"{st.math_font.key}:{st.text_font.key}:{header_tag}:{macro_sig}:{validated}"
    )
    digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()
    cached_pages = _cache_load(cache_dir, digest)
    if cached_pages is not None:
        return RenderResult(
            pages=cached_pages,
            engine=_cache_engine_label(cache_dir, digest),
            compile_ms=int((time.monotonic() - t0) * 1000),
            cached=True,
        )

    toolchain = await resolve_render_toolchain()

    # ── Native Typst Path (with offline fletcher / curryst / cetz helpers) ──
    if mode == "typst":
        imports: list[str] = []
        if re.search(r"\b(?:diagram|fletcher|node|edge)\b", validated):
            imports.append(
                '#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge'
            )
        if re.search(r"\b(?:prooftree|curryst|rule)\b", validated):
            imports.append(
                '#import "@preview/curryst:0.6.0" as curryst: prooftree, rule'
            )
        if re.search(r"\bcetz\b", validated):
            imports.append('#import "@preview/cetz:0.5.2" as cetz')
        # Expose user macros as Typst `#let` bindings when identifier-safe
        for m_name, m_exp in sorted(macro_map.items()):
            ident = m_name.lstrip("\\")
            if (
                re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,20}", ident)
                and "\\" not in m_exp
            ):
                imports.append(f"#let {ident} = ${m_exp}$")
        has_markup = (
            "$" in validated
            or bool(re.search(r"(?:^|\s)#[a-zA-Z]", validated))
            or validated.startswith(("=", "-", "+ "))
            or bool(re.search(r"\b(?:diagram|prooftree|cetz\.canvas)\s*\(", validated))
        )
        body = validated if has_markup else f"$ {validated} $"
        if re.search(
            r"^\s*(?:diagram|prooftree)\s*\(", validated
        ) and not validated.startswith("#"):
            body = f"#{validated}"
        center = body.startswith("$") and body.endswith("$") and body.count("$") == 2
        doc, u_line = _build_typst_wrapper(
            body,
            style=st,
            imports=tuple(imports),
            header_tag=header_tag,
            center_body=center,
        )
        pages = await _compile_typst_multi(
            doc, user_text=validated, user_start_line=u_line, toolchain=toolchain
        )
        _cache_save(cache_dir, digest, pages, "Typst")
        return RenderResult(
            pages=pages,
            engine="Typst",
            compile_ms=int((time.monotonic() - t0) * 1000),
            cached=False,
        )

    # ── LaTeX Path: Full XeLaTeX when needed, fast MiTeX WASM otherwise ──
    needs_xelatex = bool(_NEEDS_XELATEX_RE.search(validated))
    if not needs_xelatex and toolchain.typst_bin:
        expanded = expand_user_latex_macros(validated, macro_map)
        mitex_body = _build_mitex_body(expanded)
        center = mitex_body.startswith("#mitex(") and mitex_body.endswith(")")
        doc, u_line = _build_typst_wrapper(
            mitex_body,
            style=st,
            imports=('#import "@preview/mitex:0.2.7": *',),
            header_tag=header_tag,
            center_body=center,
        )
        try:
            pages = await _compile_typst_multi(
                doc,
                user_text=validated,
                user_start_line=u_line,
                toolchain=toolchain,
            )
            _cache_save(cache_dir, digest, pages, "Typst · MiTeX")
            return RenderResult(
                pages=pages,
                engine="Typst · MiTeX",
                compile_ms=int((time.monotonic() - t0) * 1000),
                cached=False,
            )
        except MathRenderError:
            # Fall through to full XeLaTeX if MiTeX hits an unsupported macro
            if not (toolchain.xelatex_bin and toolchain.pdftoppm_bin):
                raise

    pages = await _compile_xelatex_multi(
        validated,
        style=st,
        macros=macro_map,
        header_tag=header_tag,
        toolchain=toolchain,
    )
    _cache_save(cache_dir, digest, pages, "XeLaTeX")
    return RenderResult(
        pages=pages,
        engine="XeLaTeX",
        compile_ms=int((time.monotonic() - t0) * 1000),
        cached=False,
    )
