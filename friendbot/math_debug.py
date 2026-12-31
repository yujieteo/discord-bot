"""Structured provenance traces, diagnostic parsers, and redaction for math debug."""
# ruff: noqa: RUF001

from __future__ import annotations

import os
import re
import signal
import time
import uuid
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

Severity = Literal["error", "warning", "info"]
DiagOrigin = Literal[
    "user",
    "user_preamble",
    "doc_preamble",
    "wrapper",
    "sandbox",
    "rasterizer",
    "input",
]
FaultStage = Literal[
    "none",
    "input",
    "preamble",
    "compile",
    "rasterize",
    "bounds",
    "sandbox_timeout",
    "sandbox_oom",
]

MAX_LOG_BYTES = 256_000
DEFAULT_TRACE_MAX_ITEMS = 256
DEFAULT_TRACE_TTL_S = 1800.0
DISCORD_TEXT_DISPLAY_LIMIT = 3900
DISCORD_MESSAGE_LIMIT = 1950


@dataclass(frozen=True, slots=True)
class EngineDiagnostic:
    """Single structured diagnostic remapped to user or wrapper coordinates."""

    severity: Severity
    origin: DiagOrigin
    message: str
    code: str = ""
    user_line: int | None = None
    user_col: int | None = None
    raw_line: int | None = None
    source_excerpt: str = ""
    hints: tuple[str, ...] = ()
    trace: tuple[str, ...] = ()

    def location_label(self) -> str:
        origin_prefix = {
            "user": "line",
            "user_preamble": "user preamble line",
            "doc_preamble": "document preamble line",
            "wrapper": "bot wrapper line",
            "input": "input line",
            "sandbox": "sandbox",
            "rasterizer": "rasterizer",
        }[self.origin]
        if self.user_line is not None:
            if self.user_col is not None:
                return f"{origin_prefix} {self.user_line}, col {self.user_col}"
            return f"{origin_prefix} {self.user_line}"
        if self.raw_line is not None and self.origin == "wrapper":
            return f"bot wrapper line {self.raw_line}"
        return origin_prefix


@dataclass(frozen=True, slots=True)
class StageTiming:
    """Per-stage execution telemetry inside a render pipeline run."""

    stage: str
    ms: int
    ok: bool
    exit_code: int | None = None
    signal_name: str = ""
    detail: str = ""


@dataclass(frozen=True, slots=True)
class SourceLineMap:
    """1-based inclusive line ranges inside the materialized `.tex`/`.typ` file."""

    user_start: int
    user_end: int
    user_preamble_start: int | None = None
    user_preamble_end: int | None = None
    doc_preamble_start: int | None = None
    doc_preamble_end: int | None = None

    def classify_line(self, raw_line: int) -> tuple[DiagOrigin, int | None]:
        if self.user_start <= raw_line <= self.user_end:
            return "user", raw_line - self.user_start + 1
        if (
            self.user_preamble_start is not None
            and self.user_preamble_end is not None
            and self.user_preamble_start <= raw_line <= self.user_preamble_end
        ):
            return "user_preamble", raw_line - self.user_preamble_start + 1
        if (
            self.doc_preamble_start is not None
            and self.doc_preamble_end is not None
            and self.doc_preamble_start <= raw_line <= self.doc_preamble_end
        ):
            return "doc_preamble", raw_line - self.doc_preamble_start + 1
        return "wrapper", None


@dataclass(slots=True)
class RenderTrace:
    """Short-TTL provenance manifest for a single LaTeX/Typst render attempt."""

    render_id: str
    created_at: float
    mode: str
    engine: str
    status: Literal["ok", "error"]
    fault_stage: FaultStage = "none"
    user_id: int | None = None
    engine_version: str = ""
    cached: bool = False
    visual_debug: bool = False
    paginated: bool = False
    style_summary: str = ""
    theme_key: str = "slate"
    math_font_key: str = "stix"
    text_font_key: str = "inter"
    raw_discord_content: str = ""
    attached_text: str = ""
    extracted_snippet: str = ""
    expanded_snippet: str = ""
    user_preamble: str = ""
    doc_preamble: str = ""
    wrapped_source: str = ""
    line_map: SourceLineMap = field(default_factory=lambda: SourceLineMap(1, 1))
    input_anomalies: tuple[EngineDiagnostic, ...] = ()
    diagnostics: tuple[EngineDiagnostic, ...] = ()
    stages: tuple[StageTiming, ...] = ()
    page_dimensions: tuple[tuple[int, int], ...] = ()
    pdf_page_boxes: tuple[str, ...] = ()
    dpi: int = 288
    invocation_argv: tuple[str, ...] = ()
    redacted_log: str = ""
    error_summary: str = ""
    total_ms: int = 0
    trigger_message_id: int | None = None
    reply_message_id: int | None = None

    @property
    def errors(self) -> tuple[EngineDiagnostic, ...]:
        return tuple(d for d in self.diagnostics if d.severity == "error")

    @property
    def warnings(self) -> tuple[EngineDiagnostic, ...]:
        return tuple(d for d in self.diagnostics if d.severity == "warning")


def new_render_id() -> str:
    return f"r-{uuid.uuid4().hex[:8]}"


class RenderTraceStore:
    """Bounded LRU + TTL store mapping render/message/user IDs to RenderTrace."""

    def __init__(
        self,
        *,
        max_items: int = DEFAULT_TRACE_MAX_ITEMS,
        ttl_s: float = DEFAULT_TRACE_TTL_S,
    ) -> None:
        self.max_items = max(8, max_items)
        self.ttl_s = max(10.0, ttl_s)
        self._by_id: OrderedDict[str, RenderTrace] = OrderedDict()
        self._by_message: dict[int, str] = {}
        self._last_by_user: dict[int, str] = {}

    def _prune(self, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else now
        for rid in [
            r for r, tr in self._by_id.items() if (ts - tr.created_at) > self.ttl_s
        ]:
            self._evict(rid)
        while len(self._by_id) > self.max_items:
            oldest_rid, _ = self._by_id.popitem(last=False)
            self._cleanup_refs(oldest_rid)

    def _cleanup_refs(self, render_id: str) -> None:
        for mid in [m for m, r in self._by_message.items() if r == render_id]:
            del self._by_message[mid]
        for uid in [u for u, r in self._last_by_user.items() if r == render_id]:
            del self._last_by_user[uid]

    def _evict(self, render_id: str) -> None:
        self._by_id.pop(render_id, None)
        self._cleanup_refs(render_id)

    def put(
        self,
        trace: RenderTrace,
        *,
        trigger_message_id: int | None = None,
        reply_message_id: int | None = None,
    ) -> RenderTrace:
        self._prune()
        self._by_id[trace.render_id] = trace
        self._by_id.move_to_end(trace.render_id)
        self.bind_messages(
            trace,
            trigger_message_id=trigger_message_id or trace.trigger_message_id,
            reply_message_id=reply_message_id or trace.reply_message_id,
        )
        if trace.user_id:
            self._last_by_user[trace.user_id] = trace.render_id
        self._prune()
        return trace

    def bind_messages(
        self,
        trace: RenderTrace,
        *,
        trigger_message_id: int | None = None,
        reply_message_id: int | None = None,
    ) -> None:
        if trigger_message_id:
            trace.trigger_message_id = trigger_message_id
            self._by_message[trigger_message_id] = trace.render_id
        if reply_message_id:
            trace.reply_message_id = reply_message_id
            self._by_message[reply_message_id] = trace.render_id

    def get_by_id(self, render_id: str) -> RenderTrace | None:
        self._prune()
        if (tr := self._by_id.get(render_id.strip())) is not None:
            self._by_id.move_to_end(tr.render_id)
        return tr

    def get_by_message(self, message_id: int) -> RenderTrace | None:
        self._prune()
        rid = self._by_message.get(message_id)
        return self.get_by_id(rid) if rid else None

    def get_last_for_user(self, user_id: int) -> RenderTrace | None:
        self._prune()
        rid = self._last_by_user.get(user_id)
        return self.get_by_id(rid) if rid else None


_NIX_STORE_RE = re.compile(r"/nix/store/[0-9a-z]{32}-([A-Za-z0-9._+-]+)")
_TMP_CAPY_RE = re.compile(
    r"(?:/private)?(?:/var/folders/[^\s\"'():;]+|/tmp)/capy-(?:tex|typ)-[A-Za-z0-9_-]+"
)
_GENERIC_HOME_RE = re.compile(r"/(?:Users|home)/[^/\s\"'():;]+")
_ENV_SECRET_RE = re.compile(
    r"(?i)\b(DISCORD_TOKEN|BOT_TOKEN|API_KEY|SECRET_KEY|PASSWORD|FONTCONFIG_FILE)\s*=\s*\S+"
)
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_SANDBOX_DOC_NAMES = ("doc.tex", "doc.typ", "doc.pdf", "doc.log")


def _replace_path_variants(
    text: str, raw_path: str | None, token: str, *, min_len: int = 1
) -> str:
    if not raw_path:
        return text
    real_p = os.path.realpath(raw_path)
    for cand in sorted({raw_path, real_p}, key=len, reverse=True):
        if len(cand) >= min_len:
            text = text.replace(cand, token)
    return text


def _replace_sandbox_paths(text: str, sandbox_dir: str | None) -> str:
    if not sandbox_dir:
        return text
    real_sb = os.path.realpath(sandbox_dir)
    for cand in sorted({sandbox_dir, real_sb}, key=len, reverse=True):
        if not cand:
            continue
        for fname in _SANDBOX_DOC_NAMES:
            text = text.replace(f"{cand}/{fname}", fname)
        text = text.replace(cand, "<sandbox>")
    return text


def redact_debug_text(
    text: str,
    *,
    sandbox_dir: str | None = None,
    font_dir: str | None = None,
    extra_paths: Sequence[str] = (),
) -> str:
    """Strip host paths, temp dirs, Nix hashes, home paths, and env secrets."""
    if not text:
        return ""
    s = _ANSI_RE.sub("", text)
    s = _replace_sandbox_paths(s, sandbox_dir)
    s = _replace_path_variants(s, font_dir, "<fonts>")
    repo_root = str(Path(__file__).resolve().parent.parent)
    replacements = (
        (repo_root, "<repo>"),
        (str(Path.home()), "<home>"),
        *((p, "<path>") for p in extra_paths if p),
    )
    for raw_p, token in replacements:
        s = _replace_path_variants(s, raw_p, token, min_len=2)
    s = _TMP_CAPY_RE.sub("<sandbox>", s)
    s = _NIX_STORE_RE.sub(r"<nix>/\1", s)
    s = _GENERIC_HOME_RE.sub("<home>", s)
    s = _ENV_SECRET_RE.sub(r"\1=<redacted>", s)
    for fname in _SANDBOX_DOC_NAMES:
        s = s.replace(f"<sandbox>/{fname}", fname)
    if len(s) > MAX_LOG_BYTES:
        head = s[: MAX_LOG_BYTES // 2]
        tail = s[-(MAX_LOG_BYTES // 2) :]
        s = f"{head}\n... [truncated {len(s) - MAX_LOG_BYTES:,} bytes] ...\n{tail}"
    return s


def redact_argv(
    argv: Sequence[str],
    *,
    sandbox_dir: str | None = None,
    font_dir: str | None = None,
) -> tuple[str, ...]:
    return tuple(
        Path(arg).name
        if idx == 0 and "/" in arg
        else redact_debug_text(arg, sandbox_dir=sandbox_dir, font_dir=font_dir)
        for idx, arg in enumerate(argv)
    )


def _signal_name(sig_num: int) -> str:
    try:
        return signal.Signals(sig_num).name
    except ValueError:
        return f"SIG{sig_num}"


def classify_exit_signal(rc: int) -> tuple[FaultStage | None, str]:
    """Classify subprocess return codes into OOM/signal/timeout fault stages."""
    if rc == 0:
        return None, ""
    if rc < 0:
        sig_num = -rc
    elif rc > 128:
        sig_num = rc - 128
    else:
        return None, ""
    sig_name = _signal_name(sig_num)
    if sig_num == signal.SIGKILL:
        return "sandbox_oom", sig_name
    if sig_num == signal.SIGXCPU:
        return "sandbox_timeout", sig_name
    return "compile", sig_name


_INVISIBLE_CHARS: dict[str, str] = {
    "\u200b": "ZERO WIDTH SPACE (U+200B)",
    "\u200c": "ZERO WIDTH NON-JOINER (U+200C)",
    "\u200d": "ZERO WIDTH JOINER (U+200D)",
    "\ufeff": "BYTE ORDER MARK / ZWNBSP (U+FEFF)",
    "\u00a0": "NO-BREAK SPACE (U+00A0)",
    "\u2060": "WORD JOINER (U+2060)",
}
_SMART_QUOTES: dict[str, str] = {
    "\u201c": '“ (left double curly quote; use ")',
    "\u201d": '” (right double curly quote; use ")',
    "\u2018": "‘ (left single curly quote; use ')",
    "\u2019": "’ (right single curly quote; use ')",
}
_LATEX_ENV_RE = re.compile(r"\\(begin|end)\{([A-Za-z0-9_*]+)\}")


def _excerpt_with_caret(text: str, line_1b: int, col_1b: int | None = None) -> str:
    lines = text.splitlines() or [text]
    if not (1 <= line_1b <= len(lines)):
        return ""
    src = lines[line_1b - 1]
    if len(src) > 120:
        src = src[:119] + "…"
    if col_1b is None:
        return src
    caret_pos = max(0, min(col_1b - 1, len(src)))
    return f"{src}\n{' ' * caret_pos}^"


def _input_diag(
    code: str,
    message: str,
    *,
    severity: Severity = "warning",
    user_line: int | None = None,
    user_col: int | None = None,
    source_excerpt: str = "",
    hints: tuple[str, ...] = (),
) -> EngineDiagnostic:
    return EngineDiagnostic(
        severity=severity,
        origin="input",
        code=code,
        message=message,
        user_line=user_line,
        user_col=user_col,
        source_excerpt=source_excerpt,
        hints=hints,
    )


def _detect_invisible_chars(
    lines: Sequence[str], extracted: str
) -> list[EngineDiagnostic]:
    diags: list[EngineDiagnostic] = []
    hint = (
        "Remove invisible copy-paste characters; TeX/Typst can "
        "reject them or render missing glyphs.",
    )
    for lno, line in enumerate(lines, start=1):
        for col, ch in enumerate(line, start=1):
            if ch not in _INVISIBLE_CHARS:
                continue
            diags.append(
                _input_diag(
                    "invisible-char",
                    f"Invisible character {_INVISIBLE_CHARS[ch]} in input.",
                    user_line=lno,
                    user_col=col,
                    source_excerpt=_excerpt_with_caret(extracted, lno, col),
                    hints=hint,
                )
            )
            if len(diags) >= 4:
                return diags
    return diags


def _detect_smart_quotes(
    lines: Sequence[str], extracted: str, *, mode: str
) -> list[EngineDiagnostic]:
    diags: list[EngineDiagnostic] = []
    hint = (
        "Mobile keyboards/Discord replace straight quotes "
        "with curly quotes, breaking Typst strings or TikZ.",
    )
    for lno, line in enumerate(lines, start=1):
        if mode != "typst" and "$" not in line and "\\" not in line:
            continue
        for col, ch in enumerate(line, start=1):
            if ch not in _SMART_QUOTES:
                continue
            diags.append(
                _input_diag(
                    "smart-quote",
                    f"Smart quote {_SMART_QUOTES[ch]} detected.",
                    user_line=lno,
                    user_col=col,
                    source_excerpt=_excerpt_with_caret(extracted, lno, col),
                    hints=hint,
                )
            )
            if len(diags) >= 2:
                return diags
    return diags


def _detect_discord_escapes(
    lines: Sequence[str], raw_discord: str, extracted: str, *, mode: str
) -> list[EngineDiagnostic]:
    if not raw_discord or (r"\_" not in extracted and r"\*" not in extracted):
        return []
    for lno, line in enumerate(lines, start=1):
        m = re.search(r"\\([_*])", line)
        if m and (mode == "typst" or "$" in line):
            return [
                _input_diag(
                    "discord-escape",
                    f"Found literal `\\{m.group(1)}` — check whether Discord "
                    "markdown escaping was intended.",
                    severity="info",
                    user_line=lno,
                    user_col=m.start() + 1,
                    source_excerpt=_excerpt_with_caret(extracted, lno, m.start() + 1),
                    hints=(
                        "Wrap code in a Discord code block (```tex ... ```) to "
                        "stop Discord from eating `*`, `_`, or `\\`.",
                    ),
                )
            ]
    return []


def _detect_latex_env_anomalies(
    lines: Sequence[str], extracted: str
) -> list[EngineDiagnostic]:
    diags: list[EngineDiagnostic] = []
    stack: list[tuple[str, int]] = []
    for lno, line in enumerate(lines, start=1):
        clean_ln = re.sub(r"(?<!\\)%.*$", "", line)
        for m in _LATEX_ENV_RE.finditer(clean_ln):
            kind, env_name = m.group(1), m.group(2)
            if kind == "begin":
                stack.append((env_name, lno))
            elif stack and stack[-1][0] == env_name:
                stack.pop()
            else:
                expected = stack[-1][0] if stack else "none"
                diags.append(
                    _input_diag(
                        "env-mismatch",
                        f"`\\end{{{env_name}}}` does not match open "
                        f"environment `{expected}`.",
                        user_line=lno,
                        user_col=m.start() + 1,
                        source_excerpt=_excerpt_with_caret(
                            extracted, lno, m.start() + 1
                        ),
                    )
                )
                break
    if stack:
        env_name, open_lno = stack[-1]
        diags.append(
            _input_diag(
                "env-unclosed",
                f"Unclosed LaTeX environment `\\begin{{{env_name}}}`.",
                user_line=open_lno,
                source_excerpt=_excerpt_with_caret(extracted, open_lno),
                hints=(f"Add a matching `\\end{{{env_name}}}`.",),
            )
        )
    return diags


def _detect_latex_delimiter_anomalies(
    lines: Sequence[str], extracted: str
) -> list[EngineDiagnostic]:
    diags: list[EngineDiagnostic] = []
    no_comments = re.sub(r"(?m)(?<!\\)%[^\n]*", "", extracted)
    dd_count = len(re.findall(r"(?<!\\)\$\$", no_comments))
    single_d_count = len(
        re.findall(r"(?<!\\)\$", re.sub(r"(?<!\\)\$\$", "", no_comments))
    )
    if dd_count % 2 != 0:
        diags.append(
            _input_diag(
                "unbalanced-dollar",
                "Odd number of `$$` display-math delimiters detected.",
                hints=("Close every `$$` display block (or use `\\[ ... \\]`).",),
            )
        )
    elif single_d_count % 2 != 0:
        diags.append(
            _input_diag(
                "unbalanced-dollar",
                "Odd number of unescaped `$` math delimiters detected.",
                hints=(
                    "Escape literal currency `$` as `\\$`, or close the open "
                    "inline math span.",
                ),
            )
        )
    diags.extend(_detect_latex_env_anomalies(lines, extracted))
    return diags


def _detect_typst_delimiter_anomalies(extracted: str) -> list[EngineDiagnostic]:
    no_raw = re.sub(r"`[^`]*`", "", re.sub(r"//[^\n]*", "", extracted))
    if len(re.findall(r"(?<!\\)\$", no_raw)) % 2 != 0:
        return [
            _input_diag(
                "unbalanced-dollar",
                "Odd number of unescaped `$` math delimiters in Typst.",
                hints=("Escape literal `$` as `\\$`, or close the math block.",),
            )
        ]
    return []


def detect_input_anomalies(
    raw_discord: str, extracted: str, *, mode: str
) -> tuple[EngineDiagnostic, ...]:
    """Detect Discord markdown mangling, invisible Unicode, and delimiter bugs."""
    lines = extracted.splitlines() or ([extracted] if extracted else [])
    diags: list[EngineDiagnostic] = [
        *_detect_invisible_chars(lines, extracted),
        *_detect_smart_quotes(lines, extracted, mode=mode),
        *_detect_discord_escapes(lines, raw_discord, extracted, mode=mode),
    ]
    if mode == "latex":
        diags.extend(_detect_latex_delimiter_anomalies(lines, extracted))
    else:
        diags.extend(_detect_typst_delimiter_anomalies(extracted))
    return tuple(diags)


_FLE_ERROR_RE = re.compile(r"^(?:(?:\./)?([^\s:()]+)):(\d+):\s*(.+)$")
_BANG_ERROR_RE = re.compile(r"^!\s*(.+)$")
_L_LINE_RE = re.compile(r"^l\.(\d+)\s*(.*)$")
_MISSING_CHAR_RE = re.compile(r"^Missing character:\s*(.+)$")
_BOX_WARN_RE = re.compile(
    r"^(Overfull|Underfull)\s+(\\[hv]box)\s+\(([^)]+)\)"
    r"\s+in paragraph at lines\s+(\d+)--(\d+)"
)
_BOX_WARN_SINGLE_RE = re.compile(
    r"^(Overfull|Underfull)\s+(\\[hv]box)\s+\(([^)]+)\)\s+.*?(?:at line\s+(\d+))?"
)
_LATEX_WARN_RE = re.compile(
    r"^(?:LaTeX|Package\s+([A-Za-z0-9_-]+)|LaTeX Font)\s+Warning:\s*(.+)$"
)
_INPUT_LINE_NUM_RE = re.compile(r"on input line (\d+)")
_DRIVER_FATAL_RE = re.compile(r"^(xdvipdfmx:\s*fatal:.*)$", re.I)
_TEX_WARN_NOISE = (
    "Rerun to get",
    "Label(s) may have changed",
    "Size substitutions with differences",
)


def _source_for_origin(
    origin: DiagOrigin,
    *,
    user_text: str,
    user_preamble: str,
    doc_preamble: str,
    wrapped_source: str,
) -> str:
    return {
        "user": user_text,
        "user_preamble": user_preamble,
        "doc_preamble": doc_preamble,
    }.get(origin, wrapped_source)


def _is_main_tex_file(path_tok: str) -> bool:
    norm = path_tok.strip().replace("\\", "/")
    return norm == "doc.tex" or norm.endswith("/doc.tex")


@dataclass(frozen=True, slots=True)
class _LatexLogContext:
    line_map: SourceLineMap
    user_text: str
    user_preamble: str
    doc_preamble: str
    wrapped_source: str


def _env_end_hint(
    excerpt: str, mapped_ln: int, user_text: str, ctx_lines: Sequence[str]
) -> str | None:
    if not excerpt.strip().startswith("\\end{") or not ctx_lines or not user_text:
        return None
    m_tok = re.search(r"(\\[A-Za-z@]+)\s*$", " ".join(ctx_lines))
    if not m_tok:
        return None
    bad_tok = m_tok.group(1)
    u_lines = user_text.splitlines()
    for cand_ln in range(mapped_ln - 1, 0, -1):
        if cand_ln <= len(u_lines) and bad_tok in u_lines[cand_ln - 1]:
            return (
                f"TeX evaluates this environment at `{excerpt.strip()}`; "
                f"`{bad_tok}` appears on line {cand_ln}."
            )
    return None


def _make_latex_diag(
    ctx: _LatexLogContext,
    severity: Severity,
    code: str,
    message: str,
    raw_line: int | None,
    *,
    ctx_lines: Sequence[str] = (),
    hints: Sequence[str] = (),
    in_main_file: bool = True,
) -> EngineDiagnostic:
    if raw_line is not None and in_main_file:
        origin, mapped_ln = ctx.line_map.classify_line(raw_line)
    elif raw_line is not None:
        origin, mapped_ln = "wrapper", None
    else:
        origin, mapped_ln = "user", None

    src_blob = _source_for_origin(
        origin,
        user_text=ctx.user_text,
        user_preamble=ctx.user_preamble,
        doc_preamble=ctx.doc_preamble,
        wrapped_source=ctx.wrapped_source,
    )
    if mapped_ln is not None:
        excerpt = _excerpt_with_caret(src_blob, mapped_ln)
    elif raw_line is not None and ctx.wrapped_source:
        excerpt = _excerpt_with_caret(ctx.wrapped_source, raw_line)
    else:
        excerpt = ctx_lines[0][:120] if ctx_lines else ""

    extra_hints = [h for h in hints if h]
    if (
        origin == "user"
        and mapped_ln is not None
        and (env_hint := _env_end_hint(excerpt, mapped_ln, ctx.user_text, ctx_lines))
    ):
        extra_hints.append(env_hint)

    return EngineDiagnostic(
        severity,
        origin,
        message.strip(),
        code,
        mapped_ln,
        None,
        raw_line,
        excerpt,
        tuple(extra_hints),
        tuple(c.strip() for c in ctx_lines if c.strip())[:4],
    )


def _append_tex_continuation(msg: str, nxt: str) -> str | None:
    if not (msg.endswith(":") or "Error" in msg):
        return None
    m_cont = re.match(r"^\([^)]+\)\s+(.+)$", nxt)
    if not m_cont:
        return None
    detail = m_cont.group(1).strip().split("; ", 1)[0]
    return msg if detail in msg else f"{msg} {detail}"


def _consume_tex_error_block(
    lines: Sequence[str],
    start_idx: int,
    msg: str,
    raw_line: int | None,
    *,
    max_lookahead: int,
    skip_blank: bool,
    max_ctx: int | None,
) -> tuple[str, int | None, list[str], int]:
    ctx_lines: list[str] = []
    n = len(lines)
    j = start_idx + 1
    limit = min(n, start_idx + max_lookahead)
    while j < limit:
        nxt = lines[j]
        if not nxt.strip():
            if not skip_blank:
                break
            j += 1
            continue
        cont_msg = _append_tex_continuation(msg, nxt)
        if cont_msg is not None:
            msg = cont_msg
            j += 1
            continue
        if m_l := _L_LINE_RE.match(nxt):
            raw_line = int(m_l.group(1))
            if m_l.group(2).strip():
                ctx_lines.append(m_l.group(2).strip())
            if j + 1 < n and lines[j + 1].strip():
                ctx_lines.append(lines[j + 1].strip())
            j += 1
            break
        if nxt.startswith(("!", "Type ", "See the ", "Here is how much")):
            break
        if max_ctx is None or len(ctx_lines) < max_ctx:
            ctx_lines.append(nxt.strip())
        j += 1
    return msg, raw_line, ctx_lines, max(start_idx + 1, j)


def _try_parse_tex_error_line(
    lines: Sequence[str], idx: int, ctx: _LatexLogContext
) -> tuple[EngineDiagnostic | None, int] | None:
    ln = lines[idx]
    m_fle = _FLE_ERROR_RE.match(ln)
    if m_fle and (
        _is_main_tex_file(m_fle.group(1))
        or m_fle.group(1).endswith((".tex", ".sty", ".cls"))
    ):
        msg, raw_line, ctx_lines, nxt = _consume_tex_error_block(
            lines,
            idx,
            m_fle.group(3).strip(),
            int(m_fle.group(2)),
            max_lookahead=10,
            skip_blank=False,
            max_ctx=None,
        )
        diag = _make_latex_diag(
            ctx,
            "error",
            "tex-error",
            msg,
            raw_line,
            ctx_lines=ctx_lines,
            in_main_file=_is_main_tex_file(m_fle.group(1)),
        )
        return diag, nxt

    m_bang = _BANG_ERROR_RE.match(ln)
    if not m_bang:
        return None
    head = m_bang.group(1).strip()
    if head.startswith("==> Fatal error occurred"):
        return None, idx + 1
    msg, raw_line, ctx_lines, nxt = _consume_tex_error_block(
        lines, idx, head, None, max_lookahead=12, skip_blank=True, max_ctx=3
    )
    return _make_latex_diag(
        ctx, "error", "tex-error", msg, raw_line, ctx_lines=ctx_lines
    ), nxt


def _try_parse_box_warning(ln: str, ctx: _LatexLogContext) -> EngineDiagnostic | None:
    if m_box := _BOX_WARN_RE.match(ln):
        if m_box.group(1) != "Overfull":
            return None
        msg = (
            f"{m_box.group(1)} {m_box.group(2)} ({m_box.group(3)}) "
            f"at wrapper lines {m_box.group(4)}–{m_box.group(5)}"
        )
        hint = (
            "Content is wider than the page/column width. Open "
            "Visual Overlay to see the red overfull bar.",
        )
        return _make_latex_diag(
            ctx, "warning", "overfull-hbox", msg, int(m_box.group(4)), hints=hint
        )
    if (m_box1 := _BOX_WARN_SINGLE_RE.match(ln)) and m_box1.group(1) == "Overfull":
        msg = f"Overfull {m_box1.group(2)} ({m_box1.group(3)})"
        raw_l = int(m_box1.group(4)) if m_box1.group(4) else None
        hint = (
            "Line exceeds the text width; try breaking the equation "
            "or using `aligned`/`split`.",
        )
        return _make_latex_diag(ctx, "warning", "overfull-hbox", msg, raw_l, hints=hint)
    return None


def _try_parse_tex_warning_line(
    ln: str, ctx: _LatexLogContext
) -> EngineDiagnostic | None:
    if m_mc := _MISSING_CHAR_RE.match(ln):
        hint = (
            "The selected OpenType font lacks this glyph. Switch fonts "
            "with `-f` / `-m` or replace the Unicode character.",
        )
        return _make_latex_diag(
            ctx,
            "warning",
            "missing-char",
            f"Missing character: {m_mc.group(1).strip()}",
            None,
            hints=hint,
        )
    if box_diag := _try_parse_box_warning(ln, ctx):
        return box_diag
    m_warn = _LATEX_WARN_RE.match(ln)
    if not m_warn:
        return None
    body = m_warn.group(2).strip()
    if any(skip in body for skip in _TEX_WARN_NOISE):
        return None
    pkg = m_warn.group(1)
    m_in = _INPUT_LINE_NUM_RE.search(body)
    label = f"Package {pkg} Warning: {body}" if pkg else f"LaTeX Warning: {body}"
    return _make_latex_diag(
        ctx, "warning", "latex-warning", label, int(m_in.group(1)) if m_in else None
    )


def parse_latex_log(
    log_text: str,
    *,
    stdout: str = "",
    stderr: str = "",
    user_text: str = "",
    user_preamble: str = "",
    doc_preamble: str = "",
    wrapped_source: str = "",
    line_map: SourceLineMap | None = None,
) -> tuple[EngineDiagnostic, ...]:
    """Stateful parser over full XeLaTeX `.log` + stdout/stderr with line remapping."""
    ctx = _LatexLogContext(
        line_map=line_map or SourceLineMap(1, max(1, len(user_text.splitlines()))),
        user_text=user_text,
        user_preamble=user_preamble,
        doc_preamble=doc_preamble,
        wrapped_source=wrapped_source,
    )
    lines = (log_text.strip() or stdout).splitlines()
    diags: list[EngineDiagnostic] = []
    seen_keys: set[tuple[str, str, int | None]] = set()

    def _add(diag: EngineDiagnostic | None) -> None:
        if diag is None:
            return
        key = (diag.severity, diag.message[:100], diag.user_line or diag.raw_line)
        if key not in seen_keys:
            seen_keys.add(key)
            diags.append(diag)

    i = 0
    while i < len(lines):
        parsed_err = _try_parse_tex_error_line(lines, i, ctx)
        if parsed_err is not None:
            diag, i = parsed_err
            _add(diag)
            continue
        _add(_try_parse_tex_warning_line(lines[i], ctx))
        i += 1

    for err_ln in stderr.splitlines():
        if m_drv := _DRIVER_FATAL_RE.match(err_ln.strip()):
            _add(
                EngineDiagnostic(
                    "error", "wrapper", m_drv.group(1).strip(), "tex-driver-fatal"
                )
            )
    return tuple(diags)


_TYPST_HEAD_RE = re.compile(r"^(error|warning):\s*(.+)$")
_TYPST_LOC_RE = re.compile(r"^\s*[┌╭├]─\s*(.+?):(\d+):(\d+)\s*$")
_TYPST_HINT_RE = re.compile(r"^\s*(?:=\s*hint|help):\s*(.+)$")
_TYPST_TRACE_CALL_RE = re.compile(
    r"^\s*(while calling .+?|in .+?)\s+at\s+(.+?):(\d+):(\d+)\s*$"
)
_TYPST_SHORT_RE = re.compile(r"^(.+?):(\d+):(\d+):\s*(error|warning):\s*(.+)$")
_TYPST_NOTE_RE = re.compile(r"^\s*│\s+\^+\s+(.+)$")


def _format_typst_loc(
    fpath: str, loc_line: int, loc_col: int, lmap: SourceLineMap
) -> str:
    if not fpath.endswith("doc.typ"):
        return f"{Path(fpath).name}:{loc_line}:{loc_col}"
    o2, m2 = lmap.classify_line(loc_line)
    return (
        f"{o2} line {m2}:{loc_col}"
        if m2 is not None
        else f"wrapper line {loc_line}:{loc_col}"
    )


@dataclass(frozen=True, slots=True)
class _TypstLogContext:
    line_map: SourceLineMap
    user_text: str
    user_preamble: str
    wrapped_source: str


def _build_typst_diag(
    ctx: _TypstLogContext,
    severity: Severity,
    message: str,
    raw_line: int | None,
    col: int | None,
    *,
    hints: Sequence[str] = (),
    traces: Sequence[str] = (),
    in_main: bool = True,
) -> EngineDiagnostic:
    if raw_line is not None and in_main:
        origin, mapped_ln = ctx.line_map.classify_line(raw_line)
    else:
        origin, mapped_ln = ("wrapper" if raw_line is not None else "user"), None
    src_blob = _source_for_origin(
        origin,
        user_text=ctx.user_text,
        user_preamble=ctx.user_preamble,
        doc_preamble="",
        wrapped_source=ctx.wrapped_source,
    )
    if mapped_ln is not None:
        excerpt = _excerpt_with_caret(src_blob, mapped_ln, col)
    elif raw_line is not None and ctx.wrapped_source:
        excerpt = _excerpt_with_caret(ctx.wrapped_source, raw_line, col)
    else:
        excerpt = ""
    return EngineDiagnostic(
        severity,
        origin,
        message.strip(),
        f"typst-{severity}",
        mapped_ln,
        col if mapped_ln is not None else None,
        raw_line,
        excerpt,
        tuple(hints),
        tuple(traces[:6]),
    )


def _consume_typst_human_block(
    lines: Sequence[str], start_idx: int, lmap: SourceLineMap
) -> tuple[int | None, int | None, bool, list[str], list[str], int]:
    raw_l: int | None = None
    col: int | None = None
    in_main = True
    hints: list[str] = []
    traces: list[str] = []
    j = start_idx + 1
    while j < len(lines):
        nxt = lines[j]
        if _TYPST_HEAD_RE.match(nxt) or _TYPST_SHORT_RE.match(nxt.strip()):
            break
        if m_loc := _TYPST_LOC_RE.match(nxt):
            fpath = m_loc.group(1).strip()
            loc_line, loc_col = int(m_loc.group(2)), max(1, int(m_loc.group(3)))
            if raw_l is None:
                raw_l, col, in_main = loc_line, loc_col, fpath.endswith("doc.typ")
            else:
                traces.append(
                    f"called from {_format_typst_loc(fpath, loc_line, loc_col, lmap)}"
                )
        elif m_hint := _TYPST_HINT_RE.match(nxt):
            hints.append(m_hint.group(1).strip())
        elif m_call := _TYPST_TRACE_CALL_RE.match(nxt):
            loc_s = _format_typst_loc(
                m_call.group(2).strip(),
                int(m_call.group(3)),
                int(m_call.group(4)),
                lmap,
            )
            traces.append(f"{m_call.group(1).strip()} at {loc_s}")
        elif (m_note := _TYPST_NOTE_RE.match(nxt)) and traces:
            traces[-1] = f"{traces[-1]} — {m_note.group(1).strip()}"
        j += 1
    return raw_l, col, in_main, hints, traces, j


def parse_typst_diagnostics(
    stderr: str,
    *,
    user_text: str = "",
    user_preamble: str = "",
    wrapped_source: str = "",
    line_map: SourceLineMap | None = None,
) -> tuple[EngineDiagnostic, ...]:
    """Parse Typst `human` (and `short`) stderr into span-remapped diagnostics."""
    lmap = line_map or SourceLineMap(1, max(1, len(user_text.splitlines())))
    ctx = _TypstLogContext(lmap, user_text, user_preamble, wrapped_source)
    lines = _ANSI_RE.sub("", stderr).splitlines()
    diags: list[EngineDiagnostic] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        if m_short := _TYPST_SHORT_RE.match(ln.strip()):
            sev: Severity = "error" if m_short.group(4) == "error" else "warning"
            in_main = m_short.group(1).strip().endswith("doc.typ")
            d = _build_typst_diag(
                ctx,
                sev,
                m_short.group(5).strip(),
                int(m_short.group(2)),
                max(1, int(m_short.group(3))),
                in_main=in_main,
            )
            diags.append(d)
            i += 1
            continue
        if m_head := _TYPST_HEAD_RE.match(ln):
            sev = "error" if m_head.group(1) == "error" else "warning"
            raw_l, col, in_main, hints, traces, i = _consume_typst_human_block(
                lines, i, lmap
            )
            d = _build_typst_diag(
                ctx,
                sev,
                m_head.group(2).strip(),
                raw_l,
                col,
                hints=hints,
                traces=traces,
                in_main=in_main,
            )
            diags.append(d)
            continue
        i += 1
    return tuple(diags)


def safe_code_block(text: str, *, lang: str = "", max_chars: int = 1500) -> str:
    """Wrap text in a Discord code fence guaranteed not to break out or overflow."""
    sanitized = text.replace("```", "`\u200b``")
    overhead = len(lang) + 8
    budget = max(32, max_chars - overhead)
    if len(sanitized) > budget:
        suffix = "\n… [truncated — click Download Log for full output]"
        cut = max(16, budget - len(suffix))
        sanitized = sanitized[:cut].rstrip() + suffix
    return f"```{lang}\n{sanitized}\n```"


def clamp_discord_text(text: str, *, limit: int = DISCORD_TEXT_DISPLAY_LIMIT) -> str:
    """Clamp markdown text cleanly below Discord's TextDisplay limit."""
    if len(text) <= limit:
        return text
    suffix = "\n… *(truncated — use Download Log)*"
    cut = max(64, limit - len(suffix))
    clipped = text[:cut].rstrip()
    if clipped.count("```") % 2 != 0:
        clipped = clipped.rstrip("`") + "\n```"
    return clipped + suffix


def format_primary_diagnostic(
    trace: RenderTrace, *, include_debug_hint: bool = True
) -> str:
    """Concise, accurate user-facing error message with remapped line/col & hint."""
    hint = (
        f"-# Inspect trace `{trace.render_id}`: right-click → Apps → "
        "**Debug Render** (or `/debug`)."
    )
    errs = trace.errors
    if errs:
        primary = errs[0]
        prefix = "Typst" if trace.mode == "typst" else "LaTeX"
        parts = [
            f"{prefix} error ({primary.location_label()}): {primary.message[:260]}"
        ]
        if primary.source_excerpt:
            parts.append(safe_code_block(primary.source_excerpt, max_chars=420))
        if primary.hints:
            parts.append(f"-# Hint: {primary.hints[0][:200]}")
        if len(errs) > 1:
            parts.append(
                f"-# +{len(errs) - 1} more error(s) in trace `{trace.render_id}`."
            )
        if include_debug_hint:
            parts.append(hint)
        return clamp_discord_text("\n".join(parts), limit=DISCORD_MESSAGE_LIMIT)

    base = trace.error_summary or f"{trace.engine} failed ({trace.fault_stage})."
    if include_debug_hint:
        base = f"{base}\n{hint}"
    return clamp_discord_text(base, limit=DISCORD_MESSAGE_LIMIT)


def format_wrapped_source_annotated(trace: RenderTrace) -> str:
    """Render wrapped `.tex`/`.typ` source with 1-based line numbers & region tags."""
    if not trace.wrapped_source:
        return "(No wrapped compilation unit was generated — failed before compile.)"
    lmap = trace.line_map
    out: list[str] = []
    tags = {"user": "U", "user_preamble": "P", "doc_preamble": "D"}
    for lno, ln in enumerate(trace.wrapped_source.splitlines(), start=1):
        origin, mapped = lmap.classify_line(lno)
        tag = (
            f"{tags[origin]}{mapped:<3d}"
            if origin in tags and mapped is not None
            else "W   "
        )
        out.append(f"{lno:3d} {tag}| {ln}")
    return "\n".join(out)
