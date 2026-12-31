"""Toolchain probing, preamble/macro validation, and OS-sandboxed process runner."""
# ruff: noqa: RUF001

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import resource
import shutil
import signal
import struct
import sys
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from friendbot.math_debug import (
    DiagOrigin,
    EngineDiagnostic,
    FaultStage,
    StageTiming,
)
from friendbot.math_themes import MAX_RENDER_INPUT_LEN, MathRenderError
from friendbot.speculate import (
    communicate_cancel_safe,
    current_priority,
    default_governor,
    kill_process_group,
)

ENGINE_CACHE_VERSION = "v4"
MAX_PAGES = 10
MAX_PIXEL_SIDE = 4200
MAX_MACROS_PER_USER = 40
MAX_MACRO_EXPANSION_LEN = 160
MAX_PREAMBLE_LEN = 16_384

_COMPILE_SEMAPHORE = asyncio.Semaphore(2)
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


SAFE_LATEX_PACKAGES: frozenset[str] = _wordset(
    "amsmath amssymb amsfonts amsthm mathtools stmaryrd mathrsfs dsfont bm cancel "
    "tikz tikz-cd ebproof bussproofs xy booktabs enumitem array xcolor varwidth "
    "geometry fontspec unicode-math inputenc fontenc lmodern hyperref cleveref "
    "microtype graphicx setspace parskip"
)
_PRELOADED_OR_IGNORED_PKGS: frozenset[str] = SAFE_LATEX_PACKAGES
SAFE_LATEX_PREAMBLE_CMDS: frozenset[str] = _wordset(
    "newcommand renewcommand providecommand DeclareMathOperator "
    "DeclarePairedDelimiter DeclareMathAlphabet SetMathAlphabet newtheorem "
    "theoremstyle numberwithin tikzset tikzcdset usetikzlibrary usepackage "
    "colorlet definecolor setlength setcounter allowdisplaybreaks title author "
    "date pagestyle thispagestyle hypersetup geometry linespread onehalfspacing "
    "doublespacing singlespacing"
)
_SAFE_TIKZ_LIBS: frozenset[str] = _wordset(
    "arrows arrows.meta babel calc cd decorations decorations.markings "
    "decorations.pathmorphing decorations.pathreplacing fit matrix patterns "
    "positioning shapes shapes.geometric shapes.misc"
)
_BENIGN_DROP_PREAMBLE_CMDS: frozenset[str] = _wordset(
    "documentclass title author date pagestyle thispagestyle hypersetup geometry "
    "setmainfont setmathfont setsansfont setmonofont bibliographystyle linespread "
    "onehalfspacing doublespacing singlespacing"
)

_FORBIDDEN_TYPST_RE = re.compile(
    r"(?:^|[^A-Za-z0-9_])#?\s*(?:read|image|include|csv|json|toml|yaml|"
    r"xml|cbor|plugin|bibliography|eval)\s*\("
    r"|sys\s*\.\s*inputs|#while\b"
    r"|#import\s+\"(?!@preview/(?:fletcher|curryst|cetz|mitex):)",
    re.I,
)
_FORBIDDEN_LATEX_RE = re.compile(
    r"\\(?:write18|immediate|openin|openout|read|readline|input|include|"
    r"verbatiminput|catcode|directlua|luaexec|luadirect|csname|expandafter|"
    r"newwrite|newread|closein|closeout|special|pdffile|shellescape|"
    r"def|edef|gdef|xdef|let|loop|repeat|everypar|output)\b|\^\^",
    re.I,
)
_MACRO_NAME_RE = re.compile(r"^\\?[A-Za-z]{1,24}$")
_CODE_FENCE_RE = re.compile(r"^\s*```(?:[A-Za-z0-9_-]+)?\s*\n(.*?)\n?\s*```\s*$", re.S)


class RunSandboxedFn(Protocol):
    def __call__(
        self,
        cmd: list[str],
        *,
        cwd: str,
        env: dict[str, str],
        timeout_s: float,
        cpu_secs: int,
        mem_mb: int,
    ) -> Awaitable[tuple[int, str, str, int, bool]]: ...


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
        lines = out.decode("utf-8", "replace").splitlines()
        return next((ln.strip() for ln in lines if ln.strip()), "")[:120]
    except (OSError, TimeoutError):
        return ""


def _pick_exec(cand: str, fallback: str | None) -> str | None:
    return cand if cand and os.access(cand, os.X_OK) else fallback


def _pick_dir(cand: str, fallback: str | None) -> str | None:
    return cand if cand and Path(cand).is_dir() else fallback


async def _probe_nix_develop_toolchain(
    nix_bin: str,
    repo_root: Path,
    current: tuple[str | None, str | None, str | None, str | None, str | None],
) -> tuple[str | None, str | None, str | None, str | None, str | None]:
    typst_bin, font_dir, xelatex_bin, pdftoppm_bin, pdfinfo_bin = current
    probe_cmd = (
        'printf "%s\n%s\n%s\n%s\n%s\n" '
        '"$(command -v typst || true)" "$CAPY_TYPST_FONTS" '
        '"$(command -v xelatex || true)" "$(command -v pdftoppm || true)" '
        '"$(command -v pdfinfo || true)"'
    )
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
                probe_cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                start_new_session=True,
            )
            out, _ = await communicate_cancel_safe(proc, timeout_s=probe_timeout)
        except (OSError, TimeoutError):
            if proc is not None:
                await kill_process_group(proc)
            continue
        lines = out.decode("utf-8", "replace").splitlines()
        if proc.returncode != 0 or len(lines) < 4:
            continue
        typst_bin = _pick_exec(lines[0].strip(), typst_bin)
        font_dir = _pick_dir(lines[1].strip(), font_dir)
        xelatex_bin = _pick_exec(lines[2].strip(), xelatex_bin)
        pdftoppm_bin = _pick_exec(lines[3].strip(), pdftoppm_bin)
        pdfinfo_bin = _pick_exec(
            lines[4].strip() if len(lines) >= 5 else "", pdfinfo_bin
        )
        if typst_bin or xelatex_bin:
            break
    return typst_bin, font_dir, xelatex_bin, pdftoppm_bin, pdfinfo_bin


def _cached_live_toolchain(*, force: bool) -> RenderToolchain | None:
    if (
        not force
        and _TOOLCHAIN_CACHE is not None
        and _toolchain_is_live(_TOOLCHAIN_CACHE)
    ):
        return _TOOLCHAIN_CACHE
    return None


async def resolve_render_toolchain(*, force: bool = False) -> RenderToolchain:
    """Resolve `typst`, `CAPY_TYPST_FONTS`, `xelatex`, `pdftoppm`, and `pdfinfo`."""
    global _TOOLCHAIN_CACHE
    if live := _cached_live_toolchain(force=force):
        return live

    async with _TOOLCHAIN_LOCK:
        if live := _cached_live_toolchain(force=force):
            return live
        typst_bin = shutil.which("typst")
        font_dir = os.environ.get("CAPY_TYPST_FONTS", "").strip() or None
        xelatex_bin = shutil.which("xelatex")
        pdftoppm_bin = shutil.which("pdftoppm")
        pdfinfo_bin = shutil.which("pdfinfo")
        if font_dir and not Path(font_dir).is_dir():
            font_dir = None

        have_all = all((typst_bin, font_dir, xelatex_bin, pdftoppm_bin, pdfinfo_bin))
        nix_bin = shutil.which("nix")
        repo_root = Path(__file__).resolve().parent.parent
        if not have_all and nix_bin and (repo_root / "flake.nix").is_file():
            probed = await _probe_nix_develop_toolchain(
                nix_bin,
                repo_root,
                (typst_bin, font_dir, xelatex_bin, pdftoppm_bin, pdfinfo_bin),
            )
            typst_bin, font_dir, xelatex_bin, pdftoppm_bin, pdfinfo_bin = probed

        typst_ver, xelatex_ver = await asyncio.gather(
            _probe_binary_version(typst_bin), _probe_binary_version(xelatex_bin)
        )
        resolved = RenderToolchain(
            typst_bin,
            font_dir,
            xelatex_bin,
            pdftoppm_bin,
            pdfinfo_bin,
            typst_ver,
            xelatex_ver,
        )
        _TOOLCHAIN_CACHE = resolved if _toolchain_is_live(resolved) else None
        return resolved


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
    return preamble_raw.strip(), re.sub(r"\\maketitle\b", "", body).strip()


def _strip_tex_comments(src: str) -> str:
    return re.sub(r"(?m)(?<!\\)%[^\n]*", "", src)


def _skip_balanced(src: str, pos: int, open_ch: str, close_ch: str) -> int:
    if pos >= len(src) or src[pos] != open_ch:
        return pos
    depth, i = 1, pos + 1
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


def _consume_latex_cmd_args(
    src: str, start_idx: int, cmd_name: str
) -> tuple[list[str], int]:
    args_text: list[str] = []
    i, n = start_idx, len(src)
    while i < n:
        j = i
        while j < n and src[j] in " \t":
            j += 1
        if j < n and src[j] == "[":
            i = _skip_balanced(src, j, "[", "]")
            continue
        if j < n and src[j] == "{":
            end_g = _skip_balanced(src, j, "{", "}")
            args_text.append(src[j + 1 : end_g - 1])
            i = end_g
            continue
        if (
            cmd_name in {"newcommand", "renewcommand", "providecommand"}
            and not args_text
            and j < n
            and src[j] == "\\"
        ) and (m_arg := re.match(r"\\[A-Za-z]+", src[j:])):
            args_text.append(m_arg.group(0))
            i = j + len(m_arg.group(0))
            continue
        break
    return args_text, i


def _validate_latex_directive(
    cmd_name: str, chunk: str, args_text: list[str]
) -> str | None:
    if cmd_name in _BENIGN_DROP_PREAMBLE_CMDS:
        return None
    if cmd_name == "usepackage":
        if not args_text:
            return None
        pkgs = [p.strip() for p in args_text[0].split(",") if p.strip()]
        if bad := [p for p in pkgs if p not in SAFE_LATEX_PACKAGES]:
            bad_s = ", ".join(f"`{p}`" for p in bad[:5])
            raise MathRenderError(
                f"Unsupported/disallowed package(s) in preamble: {bad_s}"
            )
        extra = [p for p in pkgs if p not in _PRELOADED_OR_IGNORED_PKGS]
        return f"\\usepackage{{{','.join(extra)}}}" if extra else None
    if cmd_name == "usetikzlibrary":
        if not args_text:
            return None
        libs = [lb.strip() for lb in args_text[0].split(",") if lb.strip()]
        if bad_libs := [lb for lb in libs if lb not in _SAFE_TIKZ_LIBS]:
            bad_s = ", ".join(f"`{lb}`" for lb in bad_libs[:5])
            raise MathRenderError(f"Unsupported TikZ library: {bad_s}")
    return chunk


def _validate_latex_preamble(cleaned: str) -> str:
    no_comments = _strip_tex_comments(cleaned)
    if _FORBIDDEN_LATEX_RE.search(no_comments):
        raise MathRenderError(
            "Blocked unsafe LaTeX primitive in preamble "
            "(file I/O, shell-escape, catcode, csname, or raw \\def are disabled; "
            "use \\newcommand / \\DeclareMathOperator)."
        )
    out_chunks: list[str] = []
    i, n = 0, len(no_comments)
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
        start, cmd_name = i, m_cmd.group(1)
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
        args_text, i = _consume_latex_cmd_args(
            no_comments, i + len(m_cmd.group(0)), cmd_name
        )
        chunk = _validate_latex_directive(
            cmd_name, no_comments[start:i].strip(), args_text
        )
        if chunk is not None:
            out_chunks.append(chunk)
    return "\n".join(out_chunks)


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
    return _validate_latex_preamble(cleaned)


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
                rf"\\{re.escape(cmd)}(?![A-Za-z])", lambda _m, rep=expansion: rep, s
            )
        if s == prev:
            break
    return s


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
    elif _FORBIDDEN_LATEX_RE.search(_strip_tex_comments(cleaned)):
        raise MathRenderError(
            "Blocked unsafe LaTeX primitive (file I/O, shell-escape, catcode)."
        )
    return cleaned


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


def _make_rlimit_preexec(cpu_secs: int, mem_mb: int) -> Callable[[], None]:
    fsize = 40 * 1024 * 1024
    as_bytes = mem_mb * 1024 * 1024

    def _apply() -> None:
        os.setsid()
        with contextlib.suppress(OSError, ValueError):
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_secs, cpu_secs))
        with contextlib.suppress(OSError, ValueError):
            resource.setrlimit(resource.RLIMIT_FSIZE, (fsize, fsize))
        if sys.platform.startswith("linux"):
            with contextlib.suppress(OSError, ValueError):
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
        t0, t0_ns = time.monotonic(), time.perf_counter_ns()
        outcome = "cancelled"
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=cwd,
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            preexec_fn=_make_rlimit_preexec(cpu_secs, mem_mb),
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=timeout_s
            )
            outcome = "ok" if proc.returncode == 0 else "error"
            return (
                proc.returncode if proc.returncode is not None else -1,
                stdout_b.decode("utf-8", "replace"),
                stderr_b.decode("utf-8", "replace"),
                int((time.monotonic() - t0) * 1000),
                False,
            )
        except TimeoutError:
            outcome = "timeout"
            await kill_process_group(proc)
            return (
                -int(signal.SIGKILL),
                "",
                "",
                int((time.monotonic() - t0) * 1000),
                True,
            )
        except BaseException:
            await kill_process_group(proc)
            raise
        finally:
            gov.spans.record(
                "math.compiler",
                "compute",
                (time.perf_counter_ns() - t0_ns) / 1_000_000.0,
                priority=current_priority(),
                outcome=outcome,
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
    rc, out, err, _, timed_out = await _run_sandboxed_traced(
        cmd, cwd=cwd, env=env, timeout_s=timeout_s, cpu_secs=cpu_secs, mem_mb=mem_mb
    )
    if timed_out:
        msg = f"Compilation timed out (>{timeout_s:.1f}s limit — check for loops)."
        raise MathRenderError(msg)
    return rc, out, err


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
    if not (16 <= w <= MAX_PIXEL_SIDE and 16 <= h <= MAX_PIXEL_SIDE):
        msg = f"Rendered canvas {w}×{h}px exceeds safe bounds (max {MAX_PIXEL_SIDE}px)."
        raise MathRenderError(msg)
    return png_bytes


def _err_diag(
    origin: DiagOrigin, code: str, message: str, hints: tuple[str, ...] = ()
) -> EngineDiagnostic:
    return EngineDiagnostic(
        severity="error", origin=origin, code=code, message=message, hints=hints
    )


def _collect_png_pages(
    out_dir: Path,
    *,
    empty_msg: str,
    empty_stages: tuple[StageTiming, ...],
    ok_stages_fn: Callable[[int], tuple[StageTiming, ...]],
    diags: tuple[EngineDiagnostic, ...],
    full_log: str,
    safe_argv: tuple[str, ...],
    dpi: int,
    pdf_boxes: tuple[str, ...] = (),
) -> _CompileOutcome:
    png_files = sorted(out_dir.glob("page-*.png"))[:MAX_PAGES]
    if not png_files:
        return _CompileOutcome(
            (*diags, _err_diag("rasterizer", "empty-output", empty_msg)),
            empty_stages,
            dpi,
            pdf_page_boxes=pdf_boxes,
            redacted_log=full_log,
            argv=safe_argv,
            fault_stage="rasterize",
            error_message=empty_msg,
        )
    raw_pages = [p.read_bytes() for p in png_files]
    dims = tuple(d for b in raw_pages if (d := _png_dimensions(b)) is not None)
    checked: list[bytes] = []
    for raw_b in raw_pages:
        try:
            checked.append(_check_png_bounds(raw_b))
        except MathRenderError as exc:
            b_stage = StageTiming("bounds", 0, False, detail=str(exc))
            return _CompileOutcome(
                (*diags, _err_diag("rasterizer", "canvas-bounds", str(exc))),
                (*ok_stages_fn(len(raw_pages)), b_stage),
                dpi,
                page_dimensions=dims,
                pdf_page_boxes=pdf_boxes,
                redacted_log=full_log,
                argv=safe_argv,
                fault_stage="bounds",
                error_message=str(exc),
            )
    return _CompileOutcome(
        diags,
        ok_stages_fn(len(checked)),
        dpi,
        pages=tuple(checked),
        page_dimensions=dims,
        pdf_page_boxes=pdf_boxes,
        redacted_log=full_log,
        argv=safe_argv,
    )
