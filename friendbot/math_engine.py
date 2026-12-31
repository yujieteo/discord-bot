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

from friendbot.math_debug import (
    DiagOrigin,
    EngineDiagnostic,
    FaultStage,
    RenderTrace,
    SourceLineMap,
    StageTiming,
    classify_exit_signal,
    detect_input_anomalies,
    format_primary_diagnostic,
    new_render_id,
    parse_latex_log,
    parse_typst_diagnostics,
    redact_argv,
    redact_debug_text,
)
from friendbot.math_themes import (
    MAX_RENDER_INPUT_LEN,
    STYLE_VERSION,
    MathRenderError,
    MathStyle,
    resolve_math_style,
)
from friendbot.speculate import (
    communicate_cancel_safe,
    current_priority,
    default_governor,
    kill_process_group,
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


def _wordset(block: str) -> frozenset[str]:
    return frozenset(block.split())


# Safe declarative LaTeX packages & preamble commands (zero-approval allowlist)
SAFE_LATEX_PACKAGES: frozenset[str] = _wordset(
    """
    amsmath amssymb amsfonts amsthm mathtools stmaryrd mathrsfs dsfont bm cancel
    tikz tikz-cd ebproof bussproofs xy booktabs enumitem array xcolor varwidth
    geometry fontspec unicode-math inputenc fontenc lmodern hyperref cleveref
    microtype graphicx setspace parskip
    """
)
# Already loaded or ignored safely in our sandboxed XeLaTeX wrapper
_PRELOADED_OR_IGNORED_PKGS: frozenset[str] = SAFE_LATEX_PACKAGES
SAFE_LATEX_PREAMBLE_CMDS: frozenset[str] = _wordset(
    """
    newcommand renewcommand providecommand DeclareMathOperator
    DeclarePairedDelimiter DeclareMathAlphabet SetMathAlphabet newtheorem
    theoremstyle numberwithin tikzset tikzcdset usetikzlibrary usepackage
    colorlet definecolor setlength setcounter allowdisplaybreaks title author
    date pagestyle thispagestyle hypersetup geometry linespread onehalfspacing
    doublespacing singlespacing
    """
)
_SAFE_TIKZ_LIBS: frozenset[str] = _wordset(
    """
    arrows arrows.meta babel calc cd decorations decorations.markings
    decorations.pathmorphing decorations.pathreplacing fit matrix patterns
    positioning shapes shapes.geometric shapes.misc
    """
)
_BENIGN_DROP_PREAMBLE_CMDS: frozenset[str] = _wordset(
    """
    documentclass title author date pagestyle thispagestyle hypersetup geometry
    setmainfont setmathfont setsansfont setmonofont bibliographystyle linespread
    onehalfspacing doublespacing singlespacing
    """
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


@dataclass(frozen=True, slots=True)
class RenderToolchain:
    typst_bin: str | None
    font_dir: str | None
    xelatex_bin: str | None
    pdftoppm_bin: str | None
    pdfinfo_bin: str | None = None
    typst_version: str = ""
    xelatex_version: str = ""


@dataclass(frozen=True, slots=True)
class RenderResult:
    pages: tuple[bytes, ...]
    engine: str  # "Typst" | "Typst · MiTeX" | "XeLaTeX"
    compile_ms: int
    cached: bool = False
    trace: RenderTrace | None = None


_TOOLCHAIN_CACHE: RenderToolchain | None = None
_TOOLCHAIN_LOCK = asyncio.Lock()


def _toolchain_is_live(tc: RenderToolchain) -> bool:
    """Return True iff every resolved path in `tc` still exists on disk."""
    bins = (tc.typst_bin, tc.xelatex_bin, tc.pdftoppm_bin, tc.pdfinfo_bin)
    if not (tc.typst_bin or tc.xelatex_bin):
        return False
    for binary in bins:
        if binary is not None and not os.access(binary, os.X_OK):
            return False
    return not (tc.font_dir is not None and not Path(tc.font_dir).is_dir())


def invalidate_render_toolchain_cache() -> None:
    """Clear the cached render toolchain so the next lookup re-probes disk/Nix."""
    global _TOOLCHAIN_CACHE
    _TOOLCHAIN_CACHE = None


async def _probe_binary_version(binary: str | None) -> str:
    if not binary:
        return ""
    try:
        proc = await asyncio.create_subprocess_exec(
            binary,
            "--version",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )
        out, _ = await communicate_cancel_safe(proc, timeout_s=3.0)
        first = next(
            (
                ln.strip()
                for ln in out.decode("utf-8", "replace").splitlines()
                if ln.strip()
            ),
            "",
        )
        return first[:120]
    except (OSError, TimeoutError):
        return ""


async def resolve_render_toolchain(*, force: bool = False) -> RenderToolchain:
    """Resolve `typst`, `CAPY_TYPST_FONTS`, `xelatex`, `pdftoppm`, and `pdfinfo`."""
    global _TOOLCHAIN_CACHE
    if (
        not force
        and _TOOLCHAIN_CACHE is not None
        and _toolchain_is_live(_TOOLCHAIN_CACHE)
    ):
        return _TOOLCHAIN_CACHE

    async with _TOOLCHAIN_LOCK:
        if (
            not force
            and _TOOLCHAIN_CACHE is not None
            and _toolchain_is_live(_TOOLCHAIN_CACHE)
        ):
            return _TOOLCHAIN_CACHE

        typst_bin = shutil.which("typst")
        font_dir = os.environ.get("CAPY_TYPST_FONTS", "").strip() or None
        xelatex_bin = shutil.which("xelatex")
        pdftoppm_bin = shutil.which("pdftoppm")
        pdfinfo_bin = shutil.which("pdfinfo")
        if font_dir and not Path(font_dir).is_dir():
            font_dir = None

        nix_bin = shutil.which("nix")
        have_all = bool(
            typst_bin and font_dir and xelatex_bin and pdftoppm_bin and pdfinfo_bin
        )
        if not have_all:
            repo_root = Path(__file__).resolve().parent.parent
            if nix_bin and (repo_root / "flake.nix").is_file():
                for extra, probe_timeout in ((("--offline",), 25.0), ((), 120.0)):
                    proc: asyncio.subprocess.Process | None = None
                    try:
                        proc = await asyncio.create_subprocess_exec(
                            nix_bin,
                            "develop",
                            str(repo_root),
                            *extra,
                            "--command",
                            "sh",
                            "-c",
                            'printf "%s\n%s\n%s\n%s\n%s\n" '
                            '"$(command -v typst || true)" '
                            '"$CAPY_TYPST_FONTS" '
                            '"$(command -v xelatex || true)" '
                            '"$(command -v pdftoppm || true)" '
                            '"$(command -v pdfinfo || true)"',
                            stdout=asyncio.subprocess.PIPE,
                            stderr=asyncio.subprocess.DEVNULL,
                            start_new_session=True,
                        )
                        out, _ = await communicate_cancel_safe(
                            proc, timeout_s=probe_timeout
                        )
                    except (OSError, TimeoutError):
                        if proc is not None:
                            await kill_process_group(proc)
                        continue
                    lines = out.decode("utf-8", "replace").splitlines()
                    if proc.returncode == 0 and len(lines) >= 4:
                        tb = lines[0].strip() or typst_bin
                        fd = lines[1].strip() or font_dir
                        xe = lines[2].strip() or xelatex_bin
                        pp = lines[3].strip() or pdftoppm_bin
                        pi = (
                            lines[4].strip() if len(lines) >= 5 else ""
                        ) or pdfinfo_bin
                        typst_bin = tb if tb and os.access(tb, os.X_OK) else typst_bin
                        font_dir = fd if fd and Path(fd).is_dir() else font_dir
                        xelatex_bin = (
                            xe if xe and os.access(xe, os.X_OK) else xelatex_bin
                        )
                        pdftoppm_bin = (
                            pp if pp and os.access(pp, os.X_OK) else pdftoppm_bin
                        )
                        pdfinfo_bin = (
                            pi if pi and os.access(pi, os.X_OK) else pdfinfo_bin
                        )
                        if typst_bin or xelatex_bin:
                            break

        typst_ver, xelatex_ver = await asyncio.gather(
            _probe_binary_version(typst_bin),
            _probe_binary_version(xelatex_bin),
        )

        resolved = RenderToolchain(
            typst_bin=typst_bin,
            font_dir=font_dir,
            xelatex_bin=xelatex_bin,
            pdftoppm_bin=pdftoppm_bin,
            pdfinfo_bin=pdfinfo_bin,
            typst_version=typst_ver,
            xelatex_version=xelatex_ver,
        )
        # Only cache a live toolchain (never permanently pin a transient probe failure)
        _TOOLCHAIN_CACHE = resolved if _toolchain_is_live(resolved) else None
        return resolved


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


async def _run_sandboxed_traced(
    cmd: list[str],
    *,
    cwd: str,
    env: dict[str, str],
    timeout_s: float,
    cpu_secs: int,
    mem_mb: int,
) -> tuple[int, str, str, int, bool]:
    """Run subprocess with OS rlimits; return `(rc, stdout, stderr, ms, timed_out)`."""
    gov = default_governor()
    async with gov.gate_current("math_compiler", feature="math.compiler"):
        t0 = time.monotonic()
        t0_ns = time.perf_counter_ns()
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
        except TimeoutError:
            await kill_process_group(proc)
            elapsed = int((time.monotonic() - t0) * 1000)
            gov.spans.record(
                "math.compiler",
                "compute",
                (time.perf_counter_ns() - t0_ns) / 1_000_000.0,
                priority=current_priority(),
                outcome="timeout",
            )
            return -int(signal.SIGKILL), "", "", elapsed, True
        except BaseException:
            await kill_process_group(proc)
            gov.spans.record(
                "math.compiler",
                "compute",
                (time.perf_counter_ns() - t0_ns) / 1_000_000.0,
                priority=current_priority(),
                outcome="cancelled",
            )
            raise
        elapsed_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
        gov.spans.record(
            "math.compiler",
            "compute",
            elapsed_ms,
            priority=current_priority(),
            outcome="ok" if proc.returncode == 0 else "error",
        )
        elapsed = int((time.monotonic() - t0) * 1000)
        return (
            proc.returncode if proc.returncode is not None else -1,
            stdout_b.decode("utf-8", "replace"),
            stderr_b.decode("utf-8", "replace"),
            elapsed,
            False,
        )


async def _run_sandboxed(
    cmd: list[str],
    *,
    cwd: str,
    env: dict[str, str],
    timeout_s: float,
    cpu_secs: int,
    mem_mb: int,
) -> tuple[int, str, str]:
    rc, stdout, stderr, _, timed_out = await _run_sandboxed_traced(
        cmd,
        cwd=cwd,
        env=env,
        timeout_s=timeout_s,
        cpu_secs=cpu_secs,
        mem_mb=mem_mb,
    )
    if timed_out:
        raise MathRenderError(
            f"Compilation timed out (>{timeout_s:.1f}s limit — check for loops)."
        )
    return rc, stdout, stderr


def _png_dimensions(png_bytes: bytes) -> tuple[int, int] | None:
    if not png_bytes.startswith(b"\x89PNG\r\n\x1a\n") or len(png_bytes) < 24:
        return None
    w, h = struct.unpack(">II", png_bytes[16:24])
    return int(w), int(h)


def _check_png_bounds(png_bytes: bytes) -> bytes:
    dims = _png_dimensions(png_bytes)
    if dims is None:
        raise MathRenderError("Compiler produced an invalid PNG image.")
    w, h = dims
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
    th = style.theme
    math_fam = _esc_typ(style.math_font.typst_family)
    text_fam = _esc_typ(style.text_font.typst_family)
    preamble_lines = user_preamble.splitlines() if user_preamble else []
    body_lines = body.splitlines() or [body]

    if paginated:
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
        up_start: int | None = None
        up_end: int | None = None
        if preamble_lines:
            up_start = len(lines) + 1
            lines.extend(preamble_lines)
            up_end = len(lines)
        user_start_line = len(lines) + 1
        lines.extend(body_lines)
        user_end_line = len(lines)
        return (
            "\n".join(lines) + "\n",
            SourceLineMap(
                user_start=user_start_line,
                user_end=user_end_line,
                user_preamble_start=up_start,
                user_preamble_end=up_end,
            ),
        )

    lines = [
        f"// engine:{ENGINE_CACHE_VERSION}:{STYLE_VERSION}:{th.key}:"
        f"{style.math_font.key}:{style.text_font.key}",
        *imports,
        "#set page(width: auto, height: auto, margin: 2pt, fill: none)",
        f'#set text(font: "{text_fam}", fill: rgb("{th.ink}"), size: 13pt)',
        "#set par(leading: 0.72em)",
        f'#show math.equation: set text(font: "{math_fam}", size: 13.5pt)',
        f'#show heading: set text(fill: rgb("{th.accent}"))',
    ]
    up_start = None
    up_end = None
    if preamble_lines:
        up_start = len(lines) + 1
        lines.extend(preamble_lines)
        up_end = len(lines)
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
        lines.append(
            f'#text(size: 8.5pt, weight: "medium", fill: rgb("{th.muted}"))'
            f'["{_esc_typ(header_tag)}"]'
        )
        lines.append("#v(4pt)")
    lines.append("#context {")
    lines.append("  let c = [")
    user_start_line = len(lines) + 1
    lines.extend(body_lines)
    user_end_line = len(lines)
    lines.append("  ]")
    lines.append("  let m = measure(c)")
    lines.append("  let w = calc.max(96pt, calc.min(m.width + 2pt, 410pt))")
    if visual_debug:
        lines.append(
            '  block(width: w, stroke: (paint: rgb("#38bdf8"), '
            'thickness: 0.6pt, dash: "dotted"), c)'
        )
        lines.append("  v(4pt)")
        lines.append(
            f'  text(size: 7.5pt, fill: rgb("{th.muted}"))['
            "DEBUG bbox: #(calc.round(m.width.pt(), digits: 1))×"
            "#(calc.round(m.height.pt(), digits: 1))pt · "
            "clamped w: #(calc.round(w.pt(), digits: 1))pt]"
        )
    else:
        lines.append("  block(width: w, c)")
    lines.append("}")
    lines.append("]")
    return (
        "\n".join(lines) + "\n",
        SourceLineMap(
            user_start=user_start_line,
            user_end=user_end_line,
            user_preamble_start=up_start,
            user_preamble_end=up_end,
        ),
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
        geo_opts = (
            "paperwidth=470pt,paperheight=640pt,margin=26pt,showframe"
            if visual_debug
            else "paperwidth=470pt,paperheight=640pt,margin=26pt"
        )
        pkg_lines.append(f"\\usepackage[{geo_opts}]{{geometry}}")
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
    debug_lines: list[str] = []
    if visual_debug:
        debug_lines = [
            "\\overfullrule=6pt",
            "\\definecolor{capydebugouter}{HTML}{FF5555}",
            "\\definecolor{capydebuginner}{HTML}{38BDF8}",
        ]
        if paginated:
            debug_lines.append(
                "\\AddToHook{shipout/foreground}{\\put(0,0){\\tikz[overlay]{"
                "\\draw[capydebugouter,dashed,line width=0.8pt] "
                "(2pt,-2pt) rectangle (\\paperwidth-2pt,-\\paperheight+2pt);"
                "}}}"
            )
        else:
            debug_lines.append("\\newsavebox{\\capydbgbox}")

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
        *debug_lines,
        *thm_lines,
    ]
    up_start: int | None = None
    up_end: int | None = None
    if user_preamble:
        up_lines = user_preamble.splitlines()
        up_start = len(lines) + 1
        lines.extend(up_lines)
        up_end = len(lines)

    dp_start: int | None = None
    dp_end: int | None = None
    if doc_preamble:
        dp_lines = doc_preamble.splitlines()
        dp_start = len(lines) + 1
        lines.extend(dp_lines)
        dp_end = len(lines)

    lines.extend(
        [
            *macro_lines,
            *_DEFAULT_LATEX_SHORTHANDS,
            "\\begin{document}",
        ]
    )
    if paginated:
        lines.append("\\pagestyle{empty}")
    if header_tag:
        safe_hdr = header_tag.replace("\\", "").replace("{", "").replace("}", "")
        lines.append(f"{{\\footnotesize\\color{{capymuted}} {safe_hdr}}}\\\\[4pt]")

    if visual_debug and not paginated:
        lines.append("\\begin{lrbox}{\\capydbgbox}\\begin{varwidth}{430pt}")
    stripped_body = body.strip()
    body_lines = stripped_body.splitlines() or [stripped_body]
    user_start_line = len(lines) + 1
    lines.extend(body_lines)
    user_end_line = len(lines)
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
    return (
        "\n".join(lines) + "\n",
        SourceLineMap(
            user_start=user_start_line,
            user_end=user_end_line,
            user_preamble_start=up_start,
            user_preamble_end=up_end,
            doc_preamble_start=dp_start,
            doc_preamble_end=dp_end,
        ),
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


# ── Unified Compilation Pipelines ────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class _CompileOutcome:
    diagnostics: tuple[EngineDiagnostic, ...]
    stages: tuple[StageTiming, ...]
    dpi: int
    pages: tuple[bytes, ...] = ()
    page_dimensions: tuple[tuple[int, int], ...] = ()
    pdf_page_boxes: tuple[str, ...] = ()
    redacted_log: str = ""
    argv: tuple[str, ...] = ()
    fault_stage: FaultStage = "none"
    error_message: str = ""


def _err_diag(
    origin: DiagOrigin,
    code: str,
    message: str,
    hints: tuple[str, ...] = (),
) -> EngineDiagnostic:
    return EngineDiagnostic(
        severity="error", origin=origin, code=code, message=message, hints=hints
    )


def _parse_pdfinfo_boxes(stdout: str) -> tuple[str, ...]:
    boxes: list[str] = []
    for ln in stdout.splitlines():
        m = re.match(r"^\s*Page(?:\s+\d+)?\s+size:\s*(.+)$", ln)
        if m:
            boxes.append(m.group(1).strip())
    return tuple(boxes[:MAX_PAGES])


def _typst_sandbox_env(tmp: str) -> dict[str, str]:
    env = dict(os.environ)
    if not env.get("TYPST_PACKAGE_CACHE_PATH"):
        xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
        cache_root = (
            Path(xdg_cache).expanduser() if xdg_cache else Path.home() / ".cache"
        )
        typst_cache = cache_root / "typst" / "packages"
        if typst_cache.is_dir():
            env["TYPST_PACKAGE_CACHE_PATH"] = str(typst_cache)
    env["HOME"] = tmp
    env["RAYON_NUM_THREADS"] = "2"
    return env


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
) -> _CompileOutcome:
    if not toolchain.typst_bin:
        msg = "Typst compiler is unavailable on this host."
        return _CompileOutcome(
            diagnostics=(_err_diag("sandbox", "toolchain-missing", msg),),
            stages=(
                StageTiming(stage=stage_name, ms=0, ok=False, detail="missing binary"),
            ),
            dpi=ppi,
            fault_stage="compile",
            error_message=msg,
        )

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
        safe_argv = redact_argv(cmd, sandbox_dir=tmp, font_dir=toolchain.font_dir)
        env = _typst_sandbox_env(tmp)
        async with _COMPILE_SEMAPHORE:
            try:
                rc, stdout, stderr, elapsed_ms, timed_out = await _run_sandboxed_traced(
                    cmd,
                    cwd=tmp,
                    env=env,
                    timeout_s=timeout_s,
                    cpu_secs=6,
                    mem_mb=2048,
                )
            except FileNotFoundError:
                invalidate_render_toolchain_cache()
                msg = "Typst compiler binary disappeared (re-probing toolchain failed)."
                return _CompileOutcome(
                    diagnostics=(_err_diag("sandbox", "toolchain-missing", msg),),
                    stages=(
                        StageTiming(
                            stage=stage_name, ms=0, ok=False, detail="missing binary"
                        ),
                    ),
                    argv=safe_argv,
                    dpi=ppi,
                    fault_stage="compile",
                    error_message=msg,
                )

        redacted_stderr = redact_debug_text(
            stderr, sandbox_dir=tmp, font_dir=toolchain.font_dir
        )
        redacted_stdout = redact_debug_text(
            stdout, sandbox_dir=tmp, font_dir=toolchain.font_dir
        )
        full_log = "\n".join(p for p in (redacted_stderr, redacted_stdout) if p.strip())

        if timed_out:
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

        diags = parse_typst_diagnostics(
            redacted_stderr,
            user_text=user_text,
            user_preamble=user_preamble,
            wrapped_source=doc,
            line_map=line_map,
        )
        sig_stage, sig_name = classify_exit_signal(rc)

        if rc != 0:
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

            if not diags:
                fallback_msg = format_typst_error(
                    redacted_stderr, user_text, line_map.user_start
                )
                diags = (_err_diag("user", "typst-error", fallback_msg),)
            errs = [d for d in diags if d.severity == "error"]
            fault: FaultStage = (
                "preamble"
                if errs and all(d.origin == "user_preamble" for d in errs)
                else "compile"
            )
            return _CompileOutcome(
                diagnostics=diags,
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
                error_message=format_typst_error(
                    redacted_stderr, user_text, line_map.user_start
                ),
            )

        png_files = sorted(Path(tmp).glob("page-*.png"))[:MAX_PAGES]
        if not png_files:
            msg = "Typst compiled with zero output pages."
            return _CompileOutcome(
                diagnostics=(*diags, _err_diag("rasterizer", "empty-output", msg)),
                stages=(
                    StageTiming(
                        stage=stage_name,
                        ms=elapsed_ms,
                        ok=False,
                        exit_code=0,
                        detail="zero pages",
                    ),
                ),
                redacted_log=full_log,
                argv=safe_argv,
                dpi=ppi,
                fault_stage="rasterize",
                error_message=msg,
            )

        raw_pages = [p.read_bytes() for p in png_files]
        dims = tuple(d for b in raw_pages if (d := _png_dimensions(b)) is not None)
        checked: list[bytes] = []
        for raw_b in raw_pages:
            try:
                checked.append(_check_png_bounds(raw_b))
            except MathRenderError as exc:
                return _CompileOutcome(
                    page_dimensions=dims,
                    diagnostics=(
                        *diags,
                        _err_diag("rasterizer", "canvas-bounds", str(exc)),
                    ),
                    stages=(
                        StageTiming(
                            stage=stage_name,
                            ms=elapsed_ms,
                            ok=True,
                            exit_code=0,
                            detail=f"{len(raw_pages)} page(s)",
                        ),
                        StageTiming(stage="bounds", ms=0, ok=False, detail=str(exc)),
                    ),
                    redacted_log=full_log,
                    argv=safe_argv,
                    dpi=ppi,
                    fault_stage="bounds",
                    error_message=str(exc),
                )

        return _CompileOutcome(
            pages=tuple(checked),
            page_dimensions=dims,
            diagnostics=diags,
            stages=(
                StageTiming(
                    stage=stage_name,
                    ms=elapsed_ms,
                    ok=True,
                    exit_code=0,
                    detail=f"{len(checked)} page(s) @ {ppi} ppi",
                ),
            ),
            redacted_log=full_log,
            argv=safe_argv,
            dpi=ppi,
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
        return (
            tex_doc,
            line_map,
            _CompileOutcome(
                diagnostics=(_err_diag("sandbox", "toolchain-missing", msg),),
                stages=(
                    StageTiming(
                        stage="xelatex", ms=0, ok=False, detail="missing binary"
                    ),
                ),
                dpi=dpi,
                fault_stage="compile",
                error_message=msg,
            ),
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
        # Widen TeX log line wrap so paths, macros, and contexts never split at col 79.
        env["max_print_line"] = "10000"
        env["error_line"] = "254"
        env["half_error_line"] = "238"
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

        stages: list[StageTiming] = []
        pdf_boxes: tuple[str, ...] = ()
        async with _COMPILE_SEMAPHORE:
            try:
                rc, stdout, stderr, tex_ms, tex_timed_out = await _run_sandboxed_traced(
                    cmd,
                    cwd=tmp,
                    env=env,
                    timeout_s=timeout_s,
                    cpu_secs=9,
                    mem_mb=2048,
                )
            except FileNotFoundError:
                invalidate_render_toolchain_cache()
                msg = (
                    "XeLaTeX compiler binary disappeared (re-probing toolchain failed)."
                )
                return (
                    tex_doc,
                    line_map,
                    _CompileOutcome(
                        diagnostics=(_err_diag("sandbox", "toolchain-missing", msg),),
                        stages=(
                            StageTiming(
                                stage="xelatex", ms=0, ok=False, detail="missing binary"
                            ),
                        ),
                        argv=safe_argv,
                        dpi=dpi,
                        fault_stage="compile",
                        error_message=msg,
                    ),
                )

            log_path = tdir / "doc.log"
            raw_log = ""
            if log_path.is_file():
                with contextlib.suppress(OSError):
                    raw_log = log_path.read_text(encoding="utf-8", errors="replace")

            redacted_log = redact_debug_text(
                raw_log or stdout, sandbox_dir=tmp, font_dir=toolchain.font_dir
            )
            redacted_stdout = redact_debug_text(
                stdout, sandbox_dir=tmp, font_dir=toolchain.font_dir
            )
            redacted_stderr = redact_debug_text(
                stderr, sandbox_dir=tmp, font_dir=toolchain.font_dir
            )
            combined_log = redacted_log
            if redacted_stderr.strip():
                combined_log = (
                    f"{combined_log}\n--- xelatex stderr ---\n{redacted_stderr}".strip()
                )

            if tex_timed_out:
                msg = f"Compilation timed out (>{timeout_s:.1f}s — check for loops)."
                stages.append(
                    StageTiming(
                        stage="xelatex",
                        ms=tex_ms,
                        ok=False,
                        exit_code=rc,
                        signal_name="SIGKILL",
                        detail="timeout",
                    )
                )
                return (
                    tex_doc,
                    line_map,
                    _CompileOutcome(
                        diagnostics=(
                            _err_diag(
                                "sandbox",
                                "sandbox-timeout",
                                msg,
                                ("Check for infinite macro or TikZ loops.",),
                            ),
                        ),
                        stages=tuple(stages),
                        redacted_log=combined_log,
                        argv=safe_argv,
                        dpi=dpi,
                        fault_stage="sandbox_timeout",
                        error_message=msg,
                    ),
                )

            diags = parse_latex_log(
                redacted_log,
                stdout=redacted_stdout,
                stderr=redacted_stderr,
                user_text=body.strip(),
                user_preamble=user_preamble,
                doc_preamble=doc_preamble,
                wrapped_source=tex_doc,
                line_map=line_map,
            )

            pdf_path = tdir / "doc.pdf"
            sig_stage, sig_name = classify_exit_signal(rc)
            if rc != 0 or not pdf_path.is_file():
                if sig_stage in {"sandbox_oom", "sandbox_timeout"}:
                    msg = (
                        "XeLaTeX was killed by the sandbox memory limit (OOM)."
                        if sig_stage == "sandbox_oom"
                        else "XeLaTeX exceeded the sandbox CPU limit (SIGXCPU)."
                    )
                    stages.append(
                        StageTiming(
                            stage="xelatex",
                            ms=tex_ms,
                            ok=False,
                            exit_code=rc,
                            signal_name=sig_name,
                            detail=sig_stage,
                        )
                    )
                    return (
                        tex_doc,
                        line_map,
                        _CompileOutcome(
                            diagnostics=(
                                _err_diag("sandbox", sig_stage.replace("_", "-"), msg),
                                *diags,
                            ),
                            stages=tuple(stages),
                            redacted_log=combined_log,
                            argv=safe_argv,
                            dpi=dpi,
                            fault_stage=sig_stage,
                            error_message=msg,
                        ),
                    )

                stages.append(
                    StageTiming(
                        stage="xelatex",
                        ms=tex_ms,
                        ok=False,
                        exit_code=rc,
                        signal_name=sig_name,
                    )
                )
                errs = [d for d in diags if d.severity == "error"]
                if not errs:
                    fallback_msg = format_latex_error(
                        redacted_stdout or redacted_log,
                        body,
                        line_map.user_start,
                        stderr=redacted_stderr,
                    )
                    diags = (_err_diag("user", "tex-error", fallback_msg), *diags)
                    errs = [diags[0]]
                fault: FaultStage = (
                    "preamble"
                    if all(d.origin in {"user_preamble", "doc_preamble"} for d in errs)
                    else "compile"
                )
                return (
                    tex_doc,
                    line_map,
                    _CompileOutcome(
                        diagnostics=diags,
                        stages=tuple(stages),
                        redacted_log=combined_log,
                        argv=safe_argv,
                        dpi=dpi,
                        fault_stage=fault,
                        error_message=format_latex_error(
                            redacted_stdout or redacted_log,
                            body,
                            line_map.user_start,
                            stderr=redacted_stderr,
                        ),
                    ),
                )

            stages.append(StageTiming(stage="xelatex", ms=tex_ms, ok=True, exit_code=0))

            # Inspect PDF page boxes before rasterization
            if toolchain.pdfinfo_bin:
                try:
                    rc_pi, pi_out, _, pi_ms, pi_to = await _run_sandboxed_traced(
                        [toolchain.pdfinfo_bin, str(pdf_path)],
                        cwd=tmp,
                        env=env,
                        timeout_s=2.0,
                        cpu_secs=2,
                        mem_mb=512,
                    )
                except FileNotFoundError:
                    invalidate_render_toolchain_cache()
                    rc_pi, pi_out, pi_ms, pi_to = -1, "", 0, False
                if not pi_to and rc_pi == 0:
                    pdf_boxes = _parse_pdfinfo_boxes(pi_out)
                    stages.append(
                        StageTiming(
                            stage="pdfinfo",
                            ms=pi_ms,
                            ok=True,
                            exit_code=0,
                            detail=pdf_boxes[0] if pdf_boxes else "",
                        )
                    )

            try:
                rc_ppm, _, err_ppm, ppm_ms, ppm_to = await _run_sandboxed_traced(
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
            except FileNotFoundError:
                invalidate_render_toolchain_cache()
                msg = (
                    "pdftoppm rasterizer binary disappeared "
                    "(re-probing toolchain failed)."
                )
                stages.append(
                    StageTiming(
                        stage="pdftoppm", ms=0, ok=False, detail="missing binary"
                    )
                )
                return (
                    tex_doc,
                    line_map,
                    _CompileOutcome(
                        diagnostics=(_err_diag("sandbox", "toolchain-missing", msg),),
                        stages=tuple(stages),
                        redacted_log=combined_log,
                        argv=safe_argv,
                        dpi=dpi,
                        fault_stage="rasterize",
                        error_message=msg,
                    ),
                )

        redacted_ppm_err = redact_debug_text(
            err_ppm, sandbox_dir=tmp, font_dir=toolchain.font_dir
        )
        if redacted_ppm_err.strip():
            combined_log = (
                f"{combined_log}\n--- pdftoppm stderr ---\n{redacted_ppm_err}".strip()
            )
        if ppm_to or rc_ppm != 0:
            ppm_sig_stage, ppm_sig_name = classify_exit_signal(rc_ppm)
            fault_s: FaultStage = (
                "sandbox_timeout"
                if ppm_to
                else (
                    ppm_sig_stage
                    if ppm_sig_stage in {"sandbox_oom", "sandbox_timeout"}
                    else "rasterize"
                )
            )
            msg = (
                "PDF rasterization timed out."
                if ppm_to
                else (
                    "PDF rasterization failed: "
                    f"{redacted_ppm_err[:160] or f'exit {rc_ppm}'}"
                )
            )
            stages.append(
                StageTiming(
                    stage="pdftoppm",
                    ms=ppm_ms,
                    ok=False,
                    exit_code=rc_ppm,
                    signal_name=ppm_sig_name or ("SIGKILL" if ppm_to else ""),
                    detail=fault_s,
                )
            )
            return (
                tex_doc,
                line_map,
                _CompileOutcome(
                    pdf_page_boxes=pdf_boxes,
                    diagnostics=(
                        *diags,
                        _err_diag("rasterizer", "rasterizer-error", msg),
                    ),
                    stages=tuple(stages),
                    redacted_log=combined_log,
                    argv=safe_argv,
                    dpi=dpi,
                    fault_stage=fault_s,
                    error_message=msg,
                ),
            )

        stages.append(
            StageTiming(
                stage="pdftoppm",
                ms=ppm_ms,
                ok=True,
                exit_code=0,
                detail=f"{dpi} dpi",
            )
        )
        png_files = sorted(tdir.glob("page-*.png"))[:MAX_PAGES]
        if not png_files:
            msg = "XeLaTeX produced zero rasterized pages."
            return (
                tex_doc,
                line_map,
                _CompileOutcome(
                    pdf_page_boxes=pdf_boxes,
                    diagnostics=(*diags, _err_diag("rasterizer", "empty-output", msg)),
                    stages=tuple(stages),
                    redacted_log=combined_log,
                    argv=safe_argv,
                    dpi=dpi,
                    fault_stage="rasterize",
                    error_message=msg,
                ),
            )

        raw_pages = [p.read_bytes() for p in png_files]
        dims = tuple(d for b in raw_pages if (d := _png_dimensions(b)) is not None)
        checked: list[bytes] = []
        for raw_b in raw_pages:
            try:
                checked.append(_check_png_bounds(raw_b))
            except MathRenderError as exc:
                stages.append(
                    StageTiming(stage="bounds", ms=0, ok=False, detail=str(exc))
                )
                return (
                    tex_doc,
                    line_map,
                    _CompileOutcome(
                        page_dimensions=dims,
                        pdf_page_boxes=pdf_boxes,
                        diagnostics=(
                            *diags,
                            _err_diag("rasterizer", "canvas-bounds", str(exc)),
                        ),
                        stages=tuple(stages),
                        redacted_log=combined_log,
                        argv=safe_argv,
                        dpi=dpi,
                        fault_stage="bounds",
                        error_message=str(exc),
                    ),
                )

        return (
            tex_doc,
            line_map,
            _CompileOutcome(
                pages=tuple(checked),
                page_dimensions=dims,
                pdf_page_boxes=pdf_boxes,
                diagnostics=diags,
                stages=tuple(stages),
                redacted_log=combined_log,
                argv=safe_argv,
                dpi=dpi,
            ),
        )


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


def _style_summary(st: MathStyle) -> str:
    return (
        f"{st.theme.name} ({st.theme.key}) · "
        f"{st.math_font.label} + {st.text_font.label}"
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
    paginated = _should_paginate_typst(body)
    return body, tuple(imports), paginated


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
    t0 = time.monotonic()
    render_id = new_render_id()
    st = style or resolve_math_style()
    macro_map = dict(macros or {})
    raw_discord = raw_discord_content or raw_input
    t_val0 = time.monotonic()

    def _make_base_trace(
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
        return RenderTrace(
            render_id=render_id,
            created_at=t0,
            mode=mode,
            engine=engine,
            status="ok" if status == "ok" else "error",
            fault_stage=fault_stage,
            user_id=user_id,
            engine_version=engine_version,
            cached=cached,
            visual_debug=visual_debug,
            paginated=paginated,
            style_summary=_style_summary(st),
            theme_key=st.theme.key,
            math_font_key=st.math_font.key,
            text_font_key=st.text_font.key,
            raw_discord_content=raw_discord,
            attached_text=attached_text,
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
            total_ms=int((time.monotonic() - t0) * 1000),
        )

    try:
        validated = validate_engine_input(raw_input, mode=mode)
    except MathRenderError as exc:
        val_ms = int((time.monotonic() - t_val0) * 1000)
        extracted_fallback = strip_code_fence(raw_input)
        anomalies = detect_input_anomalies(raw_discord, extracted_fallback, mode=mode)
        trace = _make_base_trace(
            engine="Validation",
            status="error",
            fault_stage="input",
            extracted=extracted_fallback,
            anomalies=anomalies,
            diagnostics=(
                EngineDiagnostic(
                    severity="error",
                    origin="input",
                    code="input-validation",
                    message=str(exc),
                ),
            ),
            stages=(
                StageTiming(stage="validate", ms=val_ms, ok=False, detail=str(exc)),
            ),
            error_summary=str(exc),
        )
        raise MathRenderError(str(exc), trace=trace) from exc

    anomalies = detect_input_anomalies(raw_discord, validated, mode=mode)
    try:
        clean_user_preamble = (
            validate_user_preamble(user_preamble, mode=mode) if user_preamble else ""
        )
    except MathRenderError as exc:
        val_ms = int((time.monotonic() - t_val0) * 1000)
        trace = _make_base_trace(
            engine="Validation",
            status="error",
            fault_stage="preamble",
            extracted=validated,
            clean_up=user_preamble,
            anomalies=anomalies,
            diagnostics=(
                EngineDiagnostic(
                    severity="error",
                    origin="user_preamble",
                    code="preamble-validation",
                    message=str(exc),
                ),
            ),
            stages=(
                StageTiming(stage="validate", ms=val_ms, ok=False, detail="preamble"),
            ),
            error_summary=str(exc),
        )
        raise MathRenderError(str(exc), trace=trace) from exc

    val_stage = StageTiming(
        stage="validate",
        ms=int((time.monotonic() - t_val0) * 1000),
        ok=True,
        detail=f"{len(validated):,} chars",
    )

    macro_sig = ";".join(f"{k}={v}" for k, v in sorted(macro_map.items()))
    cache_key = (
        f"{ENGINE_CACHE_VERSION}:{STYLE_VERSION}:{mode}:{st.theme.key}:"
        f"{st.math_font.key}:{st.text_font.key}:{header_tag}:{macro_sig}:"
        f"{clean_user_preamble}:{validated}"
    )
    digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()
    use_cache = not visual_debug and not bypass_cache
    cached_pages = _cache_load(cache_dir, digest) if use_cache else None
    if cached_pages is not None:
        eng_label = _cache_engine_label(cache_dir, digest)
        dims = tuple(d for b in cached_pages if (d := _png_dimensions(b)) is not None)
        # Reconstruct exact wrapped source & line map for cache-hit inspection
        if mode == "typst":
            typ_body, typ_imports, typ_pag = _build_typst_inputs(
                validated, clean_user_preamble, macro_map
            )
            c_doc, c_lmap = _build_typst_wrapper_traced(
                typ_body,
                style=st,
                imports=typ_imports,
                user_preamble=clean_user_preamble,
                header_tag=header_tag,
                paginated=typ_pag,
            )
            c_doc_pre = ""
            c_exp = ""
        else:
            raw_dp, c_body = split_full_latex_document(validated)
            c_doc_pre = validate_user_preamble(raw_dp, mode="latex") if raw_dp else ""
            typ_pag = _should_paginate_latex(c_body)
            if eng_label == "Typst · MiTeX":
                c_exp = expand_user_latex_macros(c_body, macro_map)
                c_doc, c_lmap = _build_typst_wrapper_traced(
                    _build_mitex_text_body(c_exp),
                    style=st,
                    imports=('#import "@preview/mitex:0.2.7": *',),
                    header_tag=header_tag,
                    paginated=False,
                )
            else:
                c_exp = ""
                c_doc, c_lmap = _build_xelatex_doc_traced(
                    c_body,
                    style=st,
                    macros=macro_map,
                    user_preamble=clean_user_preamble,
                    doc_preamble=c_doc_pre,
                    header_tag=header_tag,
                    paginated=typ_pag,
                )
        trace = _make_base_trace(
            engine=eng_label,
            status="ok",
            fault_stage="none",
            extracted=validated,
            expanded=c_exp,
            clean_up=clean_user_preamble,
            doc_pre=c_doc_pre,
            wrapped=c_doc,
            line_map=c_lmap,
            anomalies=anomalies,
            stages=(
                val_stage,
                StageTiming(
                    stage="cache",
                    ms=int((time.monotonic() - t0) * 1000),
                    ok=True,
                    detail=f"hit ({digest[:10]}) — click Fresh Compile for raw log",
                ),
            ),
            page_dims=dims,
            dpi=220 if typ_pag else 288,
            cached=True,
            paginated=typ_pag,
        )
        return RenderResult(
            pages=cached_pages,
            engine=eng_label,
            compile_ms=trace.total_ms,
            cached=True,
            trace=trace,
        )

    toolchain = await resolve_render_toolchain()

    # ── Native Typst Path (TEXT MODE BY DEFAULT + offline fletcher/curryst/cetz) ──
    if mode == "typst":
        body, imports, paginated = _build_typst_inputs(
            validated, clean_user_preamble, macro_map
        )
        doc, lmap = _build_typst_wrapper_traced(
            body,
            style=st,
            imports=imports,
            user_preamble=clean_user_preamble,
            header_tag=header_tag,
            paginated=paginated,
            visual_debug=visual_debug,
        )
        out = await _compile_typst_traced(
            doc,
            user_text=validated,
            user_preamble=clean_user_preamble,
            line_map=lmap,
            toolchain=toolchain,
            ppi=220 if paginated else 288,
            stage_name="typst",
        )
        if out.diagnostics and out.diagnostics[0].code == "toolchain-missing":
            toolchain = await resolve_render_toolchain(force=True)
            if toolchain.typst_bin:
                out = await _compile_typst_traced(
                    doc,
                    user_text=validated,
                    user_preamble=clean_user_preamble,
                    line_map=lmap,
                    toolchain=toolchain,
                    ppi=220 if paginated else 288,
                    stage_name="typst",
                )
        trace = _make_base_trace(
            engine="Typst",
            status="ok" if out.fault_stage == "none" else "error",
            fault_stage=out.fault_stage,
            extracted=validated,
            clean_up=clean_user_preamble,
            wrapped=doc,
            line_map=lmap,
            anomalies=anomalies,
            diagnostics=out.diagnostics,
            stages=(val_stage, *out.stages),
            page_dims=out.page_dimensions,
            pdf_boxes=out.pdf_page_boxes,
            dpi=out.dpi,
            argv=out.argv,
            redacted_log=out.redacted_log,
            error_summary=out.error_message,
            engine_version=toolchain.typst_version,
            paginated=paginated,
        )
        if out.fault_stage != "none":
            raise MathRenderError(
                format_primary_diagnostic(trace, include_debug_hint=False),
                trace=trace,
            )
        if use_cache:
            _cache_save(cache_dir, digest, out.pages, "Typst")
        return RenderResult(
            pages=out.pages,
            engine="Typst",
            compile_ms=trace.total_ms,
            cached=False,
            trace=trace,
        )

    # ── LaTeX Path (TEXT MODE BY DEFAULT) ──
    raw_doc_preamble, body = split_full_latex_document(validated)
    try:
        doc_preamble = (
            validate_user_preamble(raw_doc_preamble, mode="latex")
            if raw_doc_preamble
            else ""
        )
    except MathRenderError as exc:
        trace = _make_base_trace(
            engine="Validation",
            status="error",
            fault_stage="preamble",
            extracted=body,
            clean_up=clean_user_preamble,
            doc_pre=raw_doc_preamble,
            anomalies=anomalies,
            diagnostics=(
                EngineDiagnostic(
                    severity="error",
                    origin="doc_preamble",
                    code="preamble-validation",
                    message=str(exc),
                ),
            ),
            stages=(val_stage, StageTiming(stage="doc-preamble", ms=0, ok=False)),
            error_summary=str(exc),
        )
        raise MathRenderError(str(exc), trace=trace) from exc

    if not body.strip():
        msg = "Document body is empty."
        trace = _make_base_trace(
            engine="Validation",
            status="error",
            fault_stage="input",
            extracted=validated,
            clean_up=clean_user_preamble,
            doc_pre=doc_preamble,
            anomalies=anomalies,
            diagnostics=(
                EngineDiagnostic(
                    severity="error",
                    origin="input",
                    code="empty-body",
                    message=msg,
                ),
            ),
            stages=(val_stage,),
            error_summary=msg,
        )
        raise MathRenderError(msg, trace=trace)

    paginated = _should_paginate_latex(body)
    needs_xelatex = bool(
        visual_debug
        or paginated
        or clean_user_preamble
        or doc_preamble
        or _NEEDS_XELATEX_RE.search(body)
    )

    prior_stages: list[StageTiming] = [val_stage]
    prior_logs: list[str] = []

    if not needs_xelatex and toolchain.typst_bin:
        expanded = expand_user_latex_macros(body, macro_map)
        mitex_body = _build_mitex_text_body(expanded)
        doc, lmap = _build_typst_wrapper_traced(
            mitex_body,
            style=st,
            imports=('#import "@preview/mitex:0.2.7": *',),
            header_tag=header_tag,
            paginated=False,
            visual_debug=visual_debug,
        )
        out = await _compile_typst_traced(
            doc,
            user_text=body,
            user_preamble="",
            line_map=lmap,
            toolchain=toolchain,
            stage_name="mitex",
        )
        if out.diagnostics and out.diagnostics[0].code == "toolchain-missing":
            toolchain = await resolve_render_toolchain(force=True)
            if toolchain.typst_bin:
                out = await _compile_typst_traced(
                    doc,
                    user_text=body,
                    user_preamble="",
                    line_map=lmap,
                    toolchain=toolchain,
                    stage_name="mitex",
                )
        if out.fault_stage == "none":
            trace = _make_base_trace(
                engine="Typst · MiTeX",
                status="ok",
                fault_stage="none",
                extracted=body,
                expanded=expanded if expanded != body else "",
                clean_up=clean_user_preamble,
                doc_pre=doc_preamble,
                wrapped=doc,
                line_map=lmap,
                anomalies=anomalies,
                diagnostics=out.diagnostics,
                stages=(*prior_stages, *out.stages),
                page_dims=out.page_dimensions,
                pdf_boxes=out.pdf_page_boxes,
                dpi=out.dpi,
                argv=out.argv,
                redacted_log=out.redacted_log,
                engine_version=toolchain.typst_version,
                paginated=False,
            )
            if use_cache:
                _cache_save(cache_dir, digest, out.pages, "Typst · MiTeX")
            return RenderResult(
                pages=out.pages,
                engine="Typst · MiTeX",
                compile_ms=trace.total_ms,
                cached=False,
                trace=trace,
            )

        if not (toolchain.xelatex_bin and toolchain.pdftoppm_bin):
            trace = _make_base_trace(
                engine="Typst · MiTeX",
                status="error",
                fault_stage=out.fault_stage,
                extracted=body,
                expanded=expanded if expanded != body else "",
                clean_up=clean_user_preamble,
                doc_pre=doc_preamble,
                wrapped=doc,
                line_map=lmap,
                anomalies=anomalies,
                diagnostics=out.diagnostics,
                stages=(*prior_stages, *out.stages),
                page_dims=out.page_dimensions,
                dpi=out.dpi,
                argv=out.argv,
                redacted_log=out.redacted_log,
                error_summary=out.error_message,
                engine_version=toolchain.typst_version,
                paginated=False,
            )
            raise MathRenderError(
                format_primary_diagnostic(trace, include_debug_hint=False),
                trace=trace,
            )

        # Record why MiTeX fell back to full XeLaTeX
        fb_reason = (
            out.diagnostics[0].message[:80] if out.diagnostics else out.fault_stage
        )
        prior_stages.append(
            StageTiming(
                stage="mitex (fallback → xelatex)",
                ms=sum(s.ms for s in out.stages),
                ok=False,
                exit_code=out.stages[0].exit_code if out.stages else None,
                detail=fb_reason,
            )
        )
        if out.redacted_log.strip():
            prior_logs.append(f"--- MiTeX fallback log ---\n{out.redacted_log}")

    tex_doc, tex_lmap, tex_out = await _compile_xelatex_traced(
        body,
        style=st,
        macros=macro_map,
        user_preamble=clean_user_preamble,
        doc_preamble=doc_preamble,
        header_tag=header_tag,
        paginated=paginated,
        toolchain=toolchain,
        visual_debug=visual_debug,
    )
    if tex_out.diagnostics and tex_out.diagnostics[0].code == "toolchain-missing":
        toolchain = await resolve_render_toolchain(force=True)
        if toolchain.xelatex_bin and toolchain.pdftoppm_bin:
            tex_doc, tex_lmap, tex_out = await _compile_xelatex_traced(
                body,
                style=st,
                macros=macro_map,
                user_preamble=clean_user_preamble,
                doc_preamble=doc_preamble,
                header_tag=header_tag,
                paginated=paginated,
                toolchain=toolchain,
                visual_debug=visual_debug,
            )
    full_log = "\n\n".join(p for p in (*prior_logs, tex_out.redacted_log) if p.strip())
    trace = _make_base_trace(
        engine="XeLaTeX",
        status="ok" if tex_out.fault_stage == "none" else "error",
        fault_stage=tex_out.fault_stage,
        extracted=body.strip(),
        clean_up=clean_user_preamble,
        doc_pre=doc_preamble,
        wrapped=tex_doc,
        line_map=tex_lmap,
        anomalies=anomalies,
        diagnostics=tex_out.diagnostics,
        stages=(*prior_stages, *tex_out.stages),
        page_dims=tex_out.page_dimensions,
        pdf_boxes=tex_out.pdf_page_boxes,
        dpi=tex_out.dpi,
        argv=tex_out.argv,
        redacted_log=full_log,
        error_summary=tex_out.error_message,
        engine_version=toolchain.xelatex_version,
        paginated=paginated,
    )
    if tex_out.fault_stage != "none":
        raise MathRenderError(
            format_primary_diagnostic(trace, include_debug_hint=False),
            trace=trace,
        )
    if use_cache:
        _cache_save(cache_dir, digest, tex_out.pages, "XeLaTeX")
    return RenderResult(
        pages=tex_out.pages,
        engine="XeLaTeX",
        compile_ms=trace.total_ms,
        cached=False,
        trace=trace,
    )
