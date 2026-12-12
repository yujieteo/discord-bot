"""Kernel-sandboxed dual-engine LaTeX (MiTeX + XeLaTeX) & Typst document compiler."""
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

ENGINE_CACHE_VERSION = "v4"
MAX_PAGES = 10  # Discord's max attachments per message
MAX_PIXEL_SIDE = 4200
MAX_MACROS_PER_USER = 40
MAX_MACRO_EXPANSION_LEN = 160
MAX_PREAMBLE_LEN = 16_384

# Bounded compile concurrency semaphore so heavy multi-page docs never starve the host
_COMPILE_SEMAPHORE = asyncio.Semaphore(2)

# Offline-vendored Typst packages pinned in flake.nix
ALLOWED_TYPST_PACKAGES: frozenset[str] = frozenset(
    {
        "@preview/mitex:0.2.7",
        "@preview/fletcher:0.5.8",
        "@preview/curryst:0.6.0",
        "@preview/cetz:0.5.2",
    }
)

# Safe declarative LaTeX packages & preamble commands (zero-approval allowlist)
SAFE_LATEX_PACKAGES: frozenset[str] = frozenset(
    {
        "amsmath",
        "amssymb",
        "amsfonts",
        "amsthm",
        "mathtools",
        "stmaryrd",
        "mathrsfs",
        "dsfont",
        "bm",
        "cancel",
        "tikz",
        "tikz-cd",
        "ebproof",
        "bussproofs",
        "xy",
        "booktabs",
        "enumitem",
        "array",
        "xcolor",
        "varwidth",
        "geometry",
        "fontspec",
        "unicode-math",
        "inputenc",
        "fontenc",
        "lmodern",
        "hyperref",
        "cleveref",
        "microtype",
        "graphicx",
        "setspace",
        "parskip",
    }
)
# Already loaded or ignored safely in our sandboxed XeLaTeX wrapper
_PRELOADED_OR_IGNORED_PKGS: frozenset[str] = frozenset(
    {
        "amsmath",
        "amssymb",
        "amsfonts",
        "amsthm",
        "mathtools",
        "stmaryrd",
        "mathrsfs",
        "dsfont",
        "bm",
        "cancel",
        "tikz",
        "tikz-cd",
        "ebproof",
        "bussproofs",
        "xy",
        "booktabs",
        "enumitem",
        "array",
        "xcolor",
        "varwidth",
        "geometry",
        "fontspec",
        "unicode-math",
        "inputenc",
        "fontenc",
        "lmodern",
        "hyperref",
        "cleveref",
        "microtype",
        "graphicx",
        "setspace",
        "parskip",
    }
)
SAFE_LATEX_PREAMBLE_CMDS: frozenset[str] = frozenset(
    {
        "newcommand",
        "renewcommand",
        "providecommand",
        "DeclareMathOperator",
        "DeclarePairedDelimiter",
        "DeclareMathAlphabet",
        "SetMathAlphabet",
        "newtheorem",
        "theoremstyle",
        "numberwithin",
        "tikzset",
        "tikzcdset",
        "usetikzlibrary",
        "usepackage",
        "colorlet",
        "definecolor",
        "setlength",
        "setcounter",
        "allowdisplaybreaks",
        "title",
        "author",
        "date",
        "pagestyle",
        "thispagestyle",
        "hypersetup",
        "geometry",
        "linespread",
        "onehalfspacing",
        "doublespacing",
        "singlespacing",
    }
)
_SAFE_TIKZ_LIBS: frozenset[str] = frozenset(
    {
        "arrows",
        "arrows.meta",
        "babel",
        "calc",
        "cd",
        "decorations",
        "decorations.markings",
        "decorations.pathmorphing",
        "decorations.pathreplacing",
        "fit",
        "matrix",
        "patterns",
        "positioning",
        "shapes",
        "shapes.geometric",
        "shapes.misc",
    }
)
_BENIGN_DROP_PREAMBLE_CMDS: frozenset[str] = frozenset(
    {
        "documentclass",
        "title",
        "author",
        "date",
        "pagestyle",
        "thispagestyle",
        "hypersetup",
        "geometry",
        "setmainfont",
        "setmathfont",
        "setsansfont",
        "setmonofont",
        "bibliographystyle",
        "linespread",
        "onehalfspacing",
        "doublespacing",
        "singlespacing",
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
    r"newwrite|newread|closein|closeout|special|pdffile|shellescape|"
    r"def|edef|gdef|xdef|let|loop|repeat|everypar|output)\b"
    r"|\^\^",
    re.I,
)
# LaTeX constructs needing real XeLaTeX (text commands, environments, diagrams)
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
_PAGINATE_TYPST_RE = re.compile(r"#pagebreak\s*\(|^==?\s+\S", re.M)
_MATH_SPAN_RE = re.compile(
    r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|\\\((.+?)\\\)|(?<!\\)\$(?!\s)(.+?)(?<!\s)(?<!\\)\$",
    re.S,
)
_ESCAPED_DELIM_RE = re.compile(r"\\\\([()\[\]])")
_MACRO_NAME_RE = re.compile(r"^\\?[A-Za-z]{1,24}$")
_CODE_FENCE_RE = re.compile(r"^\s*```(?:[A-Za-z0-9_-]+)?\s*\n(.*?)\n?\s*```\s*$", re.S)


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


# ── Input Cleaning, Code-Fence Unwrapping & Full-Document Splitting ──────


def strip_code_fence(raw: str) -> str:
    """Unwrap ```tex / ```typst / ``` code fences cleanly if present."""
    m = _CODE_FENCE_RE.match(raw.strip())
    return m.group(1).strip() if m is not None else raw.strip()


def split_full_latex_document(raw: str) -> tuple[str, str]:
    """If input is a full LaTeX doc with \\begin{document}, split (preamble, body)."""
    m_begin = re.search(r"\\begin\{document\}", raw)
    if m_begin is None:
        return "", raw
    preamble_raw = raw[: m_begin.start()]
    rest = raw[m_begin.end() :]
    m_end = re.search(r"\\end\{document\}", rest)
    body = rest[: m_end.start()] if m_end is not None else rest
    # Drop \maketitle inside body since we don't emit title blocks
    body = re.sub(r"\\maketitle\b", "", body).strip()
    return preamble_raw.strip(), body


# ── Zero-Approval Declarative Preamble Validator ─────────────────────────


def _strip_tex_comments(src: str) -> str:
    return re.sub(r"(?m)(?<!\\)%[^\n]*", "", src)


def _skip_balanced(src: str, pos: int, open_ch: str, close_ch: str) -> int:
    if pos >= len(src) or src[pos] != open_ch:
        return pos
    depth = 1
    i = pos + 1
    while i < len(src) and depth > 0:
        if src[i] == "\\" and i + 1 < len(src):
            i += 2
            continue
        if src[i] == open_ch:
            depth += 1
        elif src[i] == close_ch:
            depth -= 1
        i += 1
    if depth != 0:
        raise MathRenderError(f"Unbalanced `{open_ch}...{close_ch}` in preamble.")
    return i


def validate_user_preamble(preamble: str, *, mode: str) -> str:
    """Declaratively validate a self-service user preamble (zero manual approval)."""
    cleaned = strip_code_fence(preamble)
    if not cleaned:
        return ""
    if len(cleaned) > MAX_PREAMBLE_LEN:
        raise MathRenderError(
            f"Preamble too long ({len(cleaned)} > {MAX_PREAMBLE_LEN} chars)."
        )

    if mode == "typst":
        if _FORBIDDEN_TYPST_RE.search(cleaned):
            raise MathRenderError(
                "Blocked unsafe directive in Typst preamble "
                "(read/eval/image/include/while/unlisted packages are disabled)."
            )
        return cleaned

    # LaTeX declarative AST scan
    no_comments = _strip_tex_comments(cleaned)
    if _FORBIDDEN_LATEX_RE.search(no_comments):
        raise MathRenderError(
            "Blocked unsafe LaTeX primitive in preamble "
            "(file I/O, shell-escape, catcode, csname, or raw \\def are disabled; "
            "use \\newcommand / \\DeclareMathOperator)."
        )

    out_chunks: list[str] = []
    i = 0
    n = len(no_comments)
    while i < n:
        while i < n and no_comments[i].isspace():
            i += 1
        if i >= n:
            break
        if no_comments[i] != "\\":
            raise MathRenderError(
                "LaTeX preamble may only contain declarative commands "
                "(\\newcommand, \\DeclareMathOperator, \\newtheorem, \\usepackage...)."
            )
        m_cmd = re.match(r"\\([A-Za-z]+)\*?", no_comments[i:])
        if m_cmd is None:
            raise MathRenderError("Invalid command token in LaTeX preamble.")
        start = i
        cmd_name = m_cmd.group(1)
        if (
            cmd_name not in SAFE_LATEX_PREAMBLE_CMDS
            and cmd_name not in _BENIGN_DROP_PREAMBLE_CMDS
        ):
            raise MathRenderError(
                f"Command `\\{cmd_name}` is not allowed in user preambles. "
                "Allowed: \\newcommand, \\providecommand, \\renewcommand, "
                "\\DeclareMathOperator, \\DeclarePairedDelimiter, \\newtheorem, "
                "\\theoremstyle, \\tikzset, \\tikzcdset, \\usetikzlibrary, "
                "\\usepackage."
            )
        i += len(m_cmd.group(0))
        # Consume optional [...] and mandatory {...} arguments of this directive
        args_text: list[str] = []
        while i < n:
            j = i
            while j < n and no_comments[j] in " \t":
                j += 1
            if j < n and no_comments[j] == "[":
                end_b = _skip_balanced(no_comments, j, "[", "]")
                i = end_b
                continue
            if j < n and no_comments[j] == "{":
                end_g = _skip_balanced(no_comments, j, "{", "}")
                args_text.append(no_comments[j + 1 : end_g - 1])
                i = end_g
                continue
            # Also handle `\newcommand\R{...}` where 1st arg is unbraced `\cmd`
            if (
                cmd_name in {"newcommand", "renewcommand", "providecommand"}
                and not args_text
                and j < n
                and no_comments[j] == "\\"
            ):
                m_arg = re.match(r"\\[A-Za-z]+", no_comments[j:])
                if m_arg:
                    args_text.append(m_arg.group(0))
                    i = j + len(m_arg.group(0))
                    continue
            break

        chunk = no_comments[start:i].strip()
        if cmd_name in _BENIGN_DROP_PREAMBLE_CMDS:
            continue
        if cmd_name == "usepackage":
            if not args_text:
                continue
            pkgs = [p.strip() for p in args_text[0].split(",") if p.strip()]
            bad_pkgs = [p for p in pkgs if p not in SAFE_LATEX_PACKAGES]
            if bad_pkgs:
                raise MathRenderError(
                    "Unsupported/disallowed package(s) in preamble: "
                    + ", ".join(f"`{p}`" for p in bad_pkgs[:5])
                )
            extra = [p for p in pkgs if p not in _PRELOADED_OR_IGNORED_PKGS]
            if extra:
                out_chunks.append(f"\\usepackage{{{','.join(extra)}}}")
            continue
        if cmd_name == "usetikzlibrary":
            if not args_text:
                continue
            libs = [lb.strip() for lb in args_text[0].split(",") if lb.strip()]
            bad_libs = [lb for lb in libs if lb not in _SAFE_TIKZ_LIBS]
            if bad_libs:
                raise MathRenderError(
                    "Unsupported TikZ library: "
                    + ", ".join(f"`{lb}`" for lb in bad_libs[:5])
                )
            out_chunks.append(chunk)
            continue
        out_chunks.append(chunk)

    return "\n".join(out_chunks)


async def validate_and_dryrun_preamble(
    preamble: str,
    *,
    mode: str,
    style: MathStyle | None = None,
) -> str:
    """Validate preamble declaratively AND dry-run compile a probe before saving."""
    sanitized = validate_user_preamble(preamble, mode=mode)
    if not sanitized:
        return ""
    probe = "Probe $x + 1$."
    await render_math_pipeline(
        probe,
        mode=mode,
        style=style,
        user_preamble=sanitized,
        cache_dir=None,
    )
    return sanitized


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
    cleaned = strip_code_fence(raw)
    if not cleaned:
        raise MathRenderError(
            "Provide LaTeX or Typst text (or attach a `.tex`/`.typ` file)."
        )
    if len(cleaned) > MAX_RENDER_INPUT_LEN:
        raise MathRenderError(
            f"Input too long ({len(cleaned):,} > {MAX_RENDER_INPUT_LEN:,} chars)."
        )
    if mode == "typst":
        if _FORBIDDEN_TYPST_RE.search(cleaned):
            raise MathRenderError(
                "Blocked unsafe Typst directive (file/network/eval/while disabled)."
            )
    else:
        if _FORBIDDEN_LATEX_RE.search(_strip_tex_comments(cleaned)):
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
            fsize = 40 * 1024 * 1024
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
    if err_m:
        msg = err_m.group(1).strip()
    else:
        first_ln = next((ln.strip() for ln in stderr.splitlines() if ln.strip()), "")
        msg = first_ln or "Typst compilation failed."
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


def format_latex_error(
    stdout: str, user_text: str, user_start_line: int, *, stderr: str = ""
) -> str:
    """Map XeLaTeX `! ... l.<N>` log errors back to exact user-relative line."""
    err_m = re.search(r"(?m)^!\s*(.+)", stdout)
    if err_m:
        msg = err_m.group(1).strip()
        if msg.endswith(":"):
            cont: list[str] = []
            for ln in stdout[err_m.end() :].splitlines():
                m_cont = re.match(r"^\([^)]+\)\s+(.+)$", ln)
                if m_cont:
                    cont.append(m_cont.group(1).strip())
                elif cont or ln.strip():
                    break
            if cont:
                detail = " ".join(cont)
                # Keep the first sentence/clause so Discord errors stay concise.
                detail = detail.split("; ", 1)[0].strip()
                msg = f"{msg} {detail[:180]}"
    elif stderr.strip():
        first_err = next(
            (ln.strip() for ln in stderr.splitlines() if ln.strip()),
            "LaTeX compilation failed.",
        )
        msg = first_err[:200]
    else:
        msg = "LaTeX compilation failed."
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


# ── Typst Template Builders (Text Mode Default + Paginated Long Docs) ────


def _esc_typ(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def _mitex_raw_literal(tex: str) -> str:
    ticks = "`"
    while ticks in tex:
        ticks += "`"
    return f"{ticks}{tex}{ticks}"


def _build_mitex_text_body(raw_latex: str) -> str:
    """Render LaTeX text mode (prose + `$...$` / `$$...$$` / `\\[...\\]`) via MiTeX."""
    s = _ESCAPED_DELIM_RE.sub(r"\\\1", raw_latex.strip())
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


def _should_paginate_typst(body: str) -> bool:
    return (
        len(body) >= 900
        or body.count("\n") >= 18
        or bool(_PAGINATE_TYPST_RE.search(body))
    )


def _should_paginate_latex(body: str) -> bool:
    return (
        len(body) >= 900
        or body.count("\n") >= 18
        or bool(_PAGINATE_LATEX_RE.search(body))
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
    th = style.theme
    math_fam = _esc_typ(style.math_font.typst_family)
    text_fam = _esc_typ(style.text_font.typst_family)
    preamble_lines = user_preamble.splitlines() if user_preamble else []

    if paginated:
        lines: list[str] = [
            f"// engine:{ENGINE_CACHE_VERSION}:{STYLE_VERSION}:paged:{th.key}",
            *imports,
            f"#set page(width: 450pt, height: 610pt, margin: 24pt, "
            f'fill: rgb("{th.bg}"), '
            f'footer: context align(right, text(size: 8.5pt, fill: rgb("{th.muted}"))'
            '[#counter(page).display("1 / 1", both: true)]))',
            f'#set text(font: "{text_fam}", fill: rgb("{th.ink}"), size: 11.5pt)',
            "#set par(leading: 0.68em, justify: false)",
            f'#show math.equation: set text(font: "{math_fam}", size: 12pt)',
            f'#show heading: set text(fill: rgb("{th.accent}"))',
            *preamble_lines,
        ]
        user_start_line = len(lines) + 1
        lines.append(body)
        return "\n".join(lines) + "\n", user_start_line

    lines = [
        f"// engine:{ENGINE_CACHE_VERSION}:{STYLE_VERSION}:{th.key}:"
        f"{style.math_font.key}:{style.text_font.key}",
        *imports,
        "#set page(width: auto, height: auto, margin: 2pt, fill: none)",
        f'#set text(font: "{text_fam}", fill: rgb("{th.ink}"), size: 13pt)',
        "#set par(leading: 0.72em)",
        f'#show math.equation: set text(font: "{math_fam}", size: 13.5pt)',
        f'#show heading: set text(fill: rgb("{th.accent}"))',
        *preamble_lines,
        f'#block(fill: rgb("{th.bg}"), stroke: 0.75pt + rgb("{th.border}"), '
        "radius: 9pt, inset: (x: 18pt, y: 14pt))[",
    ]
    if header_tag:
        lines.append(
            f'#text(size: 8.5pt, weight: "medium", fill: rgb("{th.muted}"))'
            f'["{_esc_typ(header_tag)}"]'
        )
        lines.append("#v(4pt)")
    lines.append("#context {")
    lines.append("  let c = [")
    user_start_line = len(lines) + 1
    lines.append(body)
    lines.append("  ]")
    lines.append("  let m = measure(c)")
    lines.append("  let w = calc.max(96pt, calc.min(m.width + 2pt, 410pt))")
    lines.append("  block(width: w, c)")
    lines.append("}")
    lines.append("]")
    return "\n".join(lines) + "\n", user_start_line


# ── Hardened XeLaTeX Builder (True Text Mode + Single/Paginated) ─────────

_DEFAULT_LATEX_SHORTHANDS: tuple[str, ...] = (
    r"\providecommand{\R}{\mathbb{R}}",
    r"\providecommand{\Z}{\mathbb{Z}}",
    r"\providecommand{\Q}{\mathbb{Q}}",
    r"\providecommand{\C}{\mathbb{C}}",
    r"\providecommand{\N}{\mathbb{N}}",
    r"\providecommand{\F}{\mathbb{F}}",
    r"\providecommand{\Spec}{\operatorname{Spec}}",
    r"\providecommand{\Hom}{\operatorname{Hom}}",
    r"\providecommand{\Ext}{\operatorname{Ext}}",
    r"\providecommand{\Tor}{\operatorname{Tor}}",
    r"\providecommand{\Gal}{\operatorname{Gal}}",
    r"\providecommand{\Aut}{\operatorname{Aut}}",
    r"\providecommand{\End}{\operatorname{End}}",
    r"\providecommand{\Ker}{\operatorname{Ker}}",
    r"\providecommand{\coker}{\operatorname{coker}}",
    r"\providecommand{\im}{\operatorname{im}}",
    r"\providecommand{\colim}{\operatorname{colim}}",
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
    th = style.theme
    bg_hex = th.bg.lstrip("#").upper()
    ink_hex = th.ink.lstrip("#").upper()
    mut_hex = th.muted.lstrip("#").upper()
    acc_hex = th.accent.lstrip("#").upper()

    combined_src = f"{user_preamble}\n{doc_preamble}\n{body}"
    use_buss = bool(
        re.search(
            r"\\(?:AxiomC|UnaryInfC|BinaryInfC|TrinaryInfC|DisplayProof)\b",
            combined_src,
        )
    )
    use_xy = r"\xymatrix" in combined_src

    doc_class = (
        "\\documentclass[11pt]{article}"
        if paginated
        else "\\documentclass[border=14pt,varwidth=430pt]{standalone}"
    )
    pkg_lines = [
        "\\usepackage{amsmath,amssymb,amsthm,mathtools,stmaryrd,mathrsfs,"
        "dsfont,bm,cancel,booktabs,enumitem,array,xcolor}",
        "\\usepackage{tikz-cd}",
        "\\usepackage{bussproofs}" if use_buss else "\\usepackage{ebproof}",
    ]
    if paginated:
        pkg_lines.append(
            "\\usepackage[paperwidth=470pt,paperheight=640pt,margin=26pt]{geometry}"
        )
    if use_xy:
        pkg_lines.append("\\usepackage[all]{xy}")
    pkg_lines.append("\\usepackage{fontspec,unicode-math}")

    # Only declare default theorem envs not already defined in user/doc preamble
    declared_envs = set(
        re.findall(
            r"\\newtheorem\*?\{([A-Za-z0-9_]+)\}", f"{user_preamble}\n{doc_preamble}"
        )
    )
    thm_lines: list[str] = []
    cur_style = ""
    for env_key, env_label, env_style in _DEFAULT_LATEX_THEOREMS:
        if env_key in declared_envs:
            continue
        if env_style != cur_style:
            thm_lines.append(f"\\theoremstyle{{{env_style}}}")
            cur_style = env_style
        thm_lines.append(f"\\newtheorem{{{env_key}}}{{{env_label}}}")

    macro_lines = [
        f"\\providecommand{{{m if m.startswith('\\\\') else '\\\\' + m}}}{{{e}}}"
        for m, e in (macros or {}).items()
    ]
    extra_preamble_lines: list[str] = []
    if user_preamble:
        extra_preamble_lines.extend(user_preamble.splitlines())
    if doc_preamble:
        extra_preamble_lines.extend(doc_preamble.splitlines())

    lines: list[str] = [
        doc_class,
        *pkg_lines,
        f"\\setmainfont{{{style.text_font.latex_family}}}",
        f"\\setmathfont{{{style.math_font.latex_family}}}",
        f"\\definecolor{{capybg}}{{HTML}}{{{bg_hex}}}",
        f"\\definecolor{{capyink}}{{HTML}}{{{ink_hex}}}",
        f"\\definecolor{{capymuted}}{{HTML}}{{{mut_hex}}}",
        f"\\definecolor{{capyaccent}}{{HTML}}{{{acc_hex}}}",
        "\\pagecolor{capybg}\\color{capyink}",
        "\\tikzcdset{every arrow/.append style={draw=capyink},"
        "every label/.append style={text=capyink}}",
        *([] if use_buss else ["\\ebproofset{rule style=simple,rule thickness=0.6pt}"]),
        *thm_lines,
        *extra_preamble_lines,
        *macro_lines,
        *_DEFAULT_LATEX_SHORTHANDS,
        "\\begin{document}",
    ]
    if paginated:
        lines.append("\\pagestyle{empty}")
    if header_tag:
        safe_hdr = header_tag.replace("\\", "").replace("{", "").replace("}", "")
        lines.append(f"{{\\footnotesize\\color{{capymuted}} {safe_hdr}}}\\\\[4pt]")
    user_start_line = len(lines) + 1
    lines.append(body.strip())
    lines.append("\\end{document}")
    return "\n".join(lines) + "\n", user_start_line


# ── Unified Compilation Pipelines ────────────────────────────────────────


async def _compile_typst_multi(
    doc: str,
    *,
    user_text: str,
    user_start_line: int,
    toolchain: RenderToolchain,
    ppi: int = 288,
    timeout_s: float = 8.0,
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
            str(ppi),
            "--root",
            tmp,
        ]
        if toolchain.font_dir:
            cmd.extend(["--ignore-system-fonts", "--font-path", toolchain.font_dir])
        cmd.extend([str(src), str(out_tpl)])
        env = dict(os.environ)
        env["HOME"] = tmp
        env["RAYON_NUM_THREADS"] = "2"
        async with _COMPILE_SEMAPHORE:
            rc, _, stderr = await _run_sandboxed(
                cmd,
                cwd=tmp,
                env=env,
                timeout_s=timeout_s,
                cpu_secs=6,
                mem_mb=2048,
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
    if not toolchain.xelatex_bin or not toolchain.pdftoppm_bin:
        raise MathRenderError(
            "XeLaTeX / pdftoppm toolchain is unavailable on this host."
        )
    tex_doc, user_start = _build_xelatex_doc(
        body,
        style=style,
        macros=macros,
        user_preamble=user_preamble,
        doc_preamble=doc_preamble,
        header_tag=header_tag,
        paginated=paginated,
    )
    dpi = 220 if paginated else 288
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
                '<?xml version="1.0"?><fontconfig>'
                f"<dir>{toolchain.font_dir}</dir>"
                "<selectfont><rejectfont>"
                '<pattern><patelt name="variable"><bool>true</bool></patelt></pattern>'
                "<glob>*[*]*</glob>"
                "</rejectfont></selectfont>"
                "</fontconfig>\n",
                encoding="utf-8",
            )
            env["FONTCONFIG_FILE"] = str(fc)
        async with _COMPILE_SEMAPHORE:
            rc, stdout, stderr = await _run_sandboxed(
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
                cpu_secs=9,
                mem_mb=2048,
            )
            pdf_path = tdir / "doc.pdf"
            if rc != 0 or not pdf_path.is_file():
                raise MathRenderError(
                    format_latex_error(stdout, body, user_start, stderr=stderr)
                )

            rc_ppm, _, err_ppm = await _run_sandboxed(
                [
                    toolchain.pdftoppm_bin,
                    "-png",
                    "-r",
                    str(dpi),
                    "-f",
                    "1",
                    "-l",
                    str(MAX_PAGES),
                    str(pdf_path),
                    str(tdir / "page"),
                ],
                cwd=tmp,
                env=env,
                timeout_s=6.0,
                cpu_secs=5,
                mem_mb=1536,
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
    user_preamble: str = "",
    header_tag: str = "",
    cache_dir: Path | None = None,
) -> RenderResult:
    """Faithful text-mode-default dual-engine OS-sandboxed LaTeX & Typst compiler."""
    t0 = time.monotonic()
    validated = validate_engine_input(raw_input, mode=mode)
    st = style or resolve_math_style()
    macro_map = dict(macros or {})
    clean_user_preamble = (
        validate_user_preamble(user_preamble, mode=mode) if user_preamble else ""
    )

    macro_sig = ";".join(f"{k}={v}" for k, v in sorted(macro_map.items()))
    cache_key = (
        f"{ENGINE_CACHE_VERSION}:{STYLE_VERSION}:{mode}:{st.theme.key}:"
        f"{st.math_font.key}:{st.text_font.key}:{header_tag}:{macro_sig}:"
        f"{clean_user_preamble}:{validated}"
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

    # ── Native Typst Path (TEXT MODE BY DEFAULT + offline fletcher/curryst/cetz) ──
    if mode == "typst":
        combined_typ = f"{clean_user_preamble}\n{validated}"
        imports: list[str] = []
        if re.search(r"\b(?:diagram|fletcher|node|edge)\b", combined_typ):
            imports.append(
                '#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge'
            )
        if re.search(r"\b(?:prooftree|curryst|rule)\b", combined_typ):
            imports.append(
                '#import "@preview/curryst:0.6.0" as curryst: prooftree, rule'
            )
        if re.search(r"\bcetz\b", combined_typ):
            imports.append('#import "@preview/cetz:0.5.2" as cetz')
        for m_name, m_exp in sorted(macro_map.items()):
            ident = m_name.lstrip("\\")
            if (
                re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,20}", ident)
                and "\\" not in m_exp
            ):
                imports.append(f"#let {ident} = ${m_exp}$")

        body = validated
        if re.search(
            r"^\s*(?:diagram|prooftree)\s*\(", validated
        ) and not validated.startswith("#"):
            body = f"#{validated}"
        paginated = _should_paginate_typst(body)
        doc, u_line = _build_typst_wrapper(
            body,
            style=st,
            imports=tuple(imports),
            user_preamble=clean_user_preamble,
            header_tag=header_tag,
            paginated=paginated,
        )
        pages = await _compile_typst_multi(
            doc,
            user_text=validated,
            user_start_line=u_line,
            toolchain=toolchain,
            ppi=220 if paginated else 288,
        )
        _cache_save(cache_dir, digest, pages, "Typst")
        return RenderResult(
            pages=pages,
            engine="Typst",
            compile_ms=int((time.monotonic() - t0) * 1000),
            cached=False,
        )

    # ── LaTeX Path (TEXT MODE BY DEFAULT) ──
    raw_doc_preamble, body = split_full_latex_document(validated)
    doc_preamble = (
        validate_user_preamble(raw_doc_preamble, mode="latex")
        if raw_doc_preamble
        else ""
    )
    if not body.strip():
        raise MathRenderError("Document body is empty.")

    paginated = _should_paginate_latex(body)
    needs_xelatex = bool(
        paginated
        or clean_user_preamble
        or doc_preamble
        or _NEEDS_XELATEX_RE.search(body)
    )

    if not needs_xelatex and toolchain.typst_bin:
        expanded = expand_user_latex_macros(body, macro_map)
        # In pure text mode, only route to fast MiTeX when text has no stray TeX macros
        mitex_body = _build_mitex_text_body(expanded)
        doc, u_line = _build_typst_wrapper(
            mitex_body,
            style=st,
            imports=('#import "@preview/mitex:0.2.7": *',),
            header_tag=header_tag,
            paginated=False,
        )
        try:
            pages = await _compile_typst_multi(
                doc,
                user_text=body,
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
            if not (toolchain.xelatex_bin and toolchain.pdftoppm_bin):
                raise

    pages = await _compile_xelatex_multi(
        body,
        style=st,
        macros=macro_map,
        user_preamble=clean_user_preamble,
        doc_preamble=doc_preamble,
        header_tag=header_tag,
        paginated=paginated,
        toolchain=toolchain,
    )
    _cache_save(cache_dir, digest, pages, "XeLaTeX")
    return RenderResult(
        pages=pages,
        engine="XeLaTeX",
        compile_ms=int((time.monotonic() - t0) * 1000),
        cached=False,
    )
