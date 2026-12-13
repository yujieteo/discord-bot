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

# Discord Components v2 hard text limit per TextDisplay is 4000 chars.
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
    mode: str  # "latex" | "typst"
    engine: str  # "Typst" | "Typst · MiTeX" | "XeLaTeX" | "Validation"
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
        expired = [
            rid for rid, tr in self._by_id.items() if (ts - tr.created_at) > self.ttl_s
        ]
        for rid in expired:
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
        if trigger_message_id:
            trace.trigger_message_id = trigger_message_id
        if reply_message_id:
            trace.reply_message_id = reply_message_id
        self._by_id[trace.render_id] = trace
        self._by_id.move_to_end(trace.render_id)
        if trace.trigger_message_id:
            self._by_message[trace.trigger_message_id] = trace.render_id
        if trace.reply_message_id:
            self._by_message[trace.reply_message_id] = trace.render_id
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
        tr = self._by_id.get(render_id.strip())
        if tr is not None:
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


# ── Strict Path & Secret Redaction ────────────────────────────────────────

_NIX_STORE_RE = re.compile(r"/nix/store/[0-9a-z]{32}-([A-Za-z0-9._+-]+)")
_TMP_CAPY_RE = re.compile(
    r"(?:/private)?(?:/var/folders/[^\s\"'():;]+|/tmp)/capy-(?:tex|typ)-[A-Za-z0-9_-]+"
)
_GENERIC_HOME_RE = re.compile(r"/(?:Users|home)/[^/\s\"'():;]+")
_ENV_SECRET_RE = re.compile(
    r"(?i)\b(DISCORD_TOKEN|BOT_TOKEN|API_KEY|SECRET_KEY|PASSWORD|FONTCONFIG_FILE)\s*=\s*\S+"
)
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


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
    if sandbox_dir:
        real_sb = os.path.realpath(sandbox_dir)
        for cand in sorted({sandbox_dir, real_sb}, key=len, reverse=True):
            if cand:
                s = s.replace(cand + "/doc.tex", "doc.tex")
                s = s.replace(cand + "/doc.typ", "doc.typ")
                s = s.replace(cand + "/doc.pdf", "doc.pdf")
                s = s.replace(cand + "/doc.log", "doc.log")
                s = s.replace(cand, "<sandbox>")
    if font_dir:
        real_fd = os.path.realpath(font_dir)
        for cand in sorted({font_dir, real_fd}, key=len, reverse=True):
            if cand:
                s = s.replace(cand, "<fonts>")
    home = str(Path.home())
    repo_root = str(Path(__file__).resolve().parent.parent)
    for raw_p, token in (
        (repo_root, "<repo>"),
        (home, "<home>"),
        *((p, "<path>") for p in extra_paths if p),
    ):
        if raw_p:
            real_p = os.path.realpath(raw_p)
            for cand in sorted({raw_p, real_p}, key=len, reverse=True):
                if cand and len(cand) > 1:
                    s = s.replace(cand, token)
    s = _TMP_CAPY_RE.sub("<sandbox>", s)
    s = _NIX_STORE_RE.sub(r"<nix>/\1", s)
    s = _GENERIC_HOME_RE.sub("<home>", s)
    s = _ENV_SECRET_RE.sub(r"\1=<redacted>", s)
    # Collapse `<sandbox>/doc.tex` left over from regex replacement
    s = s.replace("<sandbox>/doc.tex", "doc.tex")
    s = s.replace("<sandbox>/doc.typ", "doc.typ")
    s = s.replace("<sandbox>/doc.pdf", "doc.pdf")
    s = s.replace("<sandbox>/doc.log", "doc.log")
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
    out: list[str] = []
    for idx, arg in enumerate(argv):
        if idx == 0 and "/" in arg:
            out.append(Path(arg).name)
        else:
            out.append(
                redact_debug_text(arg, sandbox_dir=sandbox_dir, font_dir=font_dir)
            )
    return tuple(out)


def classify_exit_signal(rc: int) -> tuple[FaultStage | None, str]:
    """Classify subprocess return codes into OOM/signal/timeout fault stages."""
    if rc == 0:
        return None, ""
    if rc < 0:
        sig_num = -rc
        try:
            sig_name = signal.Signals(sig_num).name
        except ValueError:
            sig_name = f"SIG{sig_num}"
        if sig_num == signal.SIGKILL:
            return "sandbox_oom", sig_name
        if sig_num == signal.SIGXCPU:
            return "sandbox_timeout", sig_name
        return "compile", sig_name
    if rc == 137:
        return "sandbox_oom", "SIGKILL"
    if rc == 152:
        return "sandbox_timeout", "SIGXCPU"
    if rc > 128:
        sig_num = rc - 128
        try:
            sig_name = signal.Signals(sig_num).name
        except ValueError:
            sig_name = f"SIG{sig_num}"
        return "compile", sig_name
    return None, ""


# ── Discord Input & Unicode Anomaly Detection ─────────────────────────────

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


def detect_input_anomalies(
    raw_discord: str, extracted: str, *, mode: str
) -> tuple[EngineDiagnostic, ...]:
    """Detect Discord markdown mangling, invisible Unicode, and delimiter bugs."""
    diags: list[EngineDiagnostic] = []
    lines = extracted.splitlines() or ([extracted] if extracted else [])

    # 1. Invisible / zero-width / NBSP characters pasted into Discord
    seen_inv = 0
    for lno, line in enumerate(lines, start=1):
        for col, ch in enumerate(line, start=1):
            if ch in _INVISIBLE_CHARS and seen_inv < 4:
                seen_inv += 1
                diags.append(
                    EngineDiagnostic(
                        severity="warning",
                        origin="input",
                        code="invisible-char",
                        message=f"Invisible character {_INVISIBLE_CHARS[ch]} in input.",
                        user_line=lno,
                        user_col=col,
                        source_excerpt=_excerpt_with_caret(extracted, lno, col),
                        hints=(
                            "Remove invisible copy-paste characters; TeX/Typst can "
                            "reject them or render missing glyphs.",
                        ),
                    )
                )

    # 2. Smart quotes inside Typst code or LaTeX math/arguments
    seen_q = 0
    for lno, line in enumerate(lines, start=1):
        for col, ch in enumerate(line, start=1):
            if (
                ch in _SMART_QUOTES
                and seen_q < 2
                and (mode == "typst" or "$" in line or "\\" in line)
            ):
                seen_q += 1
                diags.append(
                    EngineDiagnostic(
                        severity="warning",
                        origin="input",
                        code="smart-quote",
                        message=f"Smart quote {_SMART_QUOTES[ch]} detected.",
                        user_line=lno,
                        user_col=col,
                        source_excerpt=_excerpt_with_caret(extracted, lno, col),
                        hints=(
                            "Mobile keyboards/Discord replace straight quotes "
                            "with curly quotes, breaking Typst strings or TikZ.",
                        ),
                    )
                )

    # 3. Discord markdown backslash-escaping artifacts (`\_`, `\*` inside math or Typst)
    if raw_discord and (r"\_" in extracted or r"\*" in extracted):
        for lno, line in enumerate(lines, start=1):
            m = re.search(r"\\([_*])", line)
            if m and (mode == "typst" or "$" in line):
                diags.append(
                    EngineDiagnostic(
                        severity="info",
                        origin="input",
                        code="discord-escape",
                        message=(
                            f"Found literal `\\{m.group(1)}` — check whether Discord "
                            "markdown escaping was intended."
                        ),
                        user_line=lno,
                        user_col=m.start() + 1,
                        source_excerpt=_excerpt_with_caret(
                            extracted, lno, m.start() + 1
                        ),
                        hints=(
                            "Wrap code in a Discord code block (```tex ... ```) to "
                            "stop Discord from eating `*`, `_`, or `\\`.",
                        ),
                    )
                )
                break

    # 4. Unbalanced math `$` delimiters
    if mode == "latex":
        no_comments = re.sub(r"(?m)(?<!\\)%[^\n]*", "", extracted)
        # Count unescaped `$$` and single `$`
        dd_count = len(re.findall(r"(?<!\\)\$\$", no_comments))
        stripped_dd = re.sub(r"(?<!\\)\$\$", "", no_comments)
        single_d_count = len(re.findall(r"(?<!\\)\$", stripped_dd))
        if dd_count % 2 != 0:
            diags.append(
                EngineDiagnostic(
                    severity="warning",
                    origin="input",
                    code="unbalanced-dollar",
                    message="Odd number of `$$` display-math delimiters detected.",
                    hints=("Close every `$$` display block (or use `\\[ ... \\]`).",),
                )
            )
        elif single_d_count % 2 != 0:
            diags.append(
                EngineDiagnostic(
                    severity="warning",
                    origin="input",
                    code="unbalanced-dollar",
                    message="Odd number of unescaped `$` math delimiters detected.",
                    hints=(
                        "Escape literal currency `$` as `\\$`, or close the open "
                        "inline math span.",
                    ),
                )
            )

        # Unbalanced \begin{env} / \end{env}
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
                        EngineDiagnostic(
                            severity="warning",
                            origin="input",
                            code="env-mismatch",
                            message=(
                                f"`\\end{{{env_name}}}` does not match open "
                                f"environment `{expected}`."
                            ),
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
                EngineDiagnostic(
                    severity="warning",
                    origin="input",
                    code="env-unclosed",
                    message=f"Unclosed LaTeX environment `\\begin{{{env_name}}}`.",
                    user_line=open_lno,
                    source_excerpt=_excerpt_with_caret(extracted, open_lno),
                    hints=(f"Add a matching `\\end{{{env_name}}}`.",),
                )
            )
    else:
        # Typst: check unbalanced unescaped `$` outside comments/raw backticks
        no_line_comments = re.sub(r"//[^\n]*", "", extracted)
        no_raw = re.sub(r"`[^`]*`", "", no_line_comments)
        dollar_count = len(re.findall(r"(?<!\\)\$", no_raw))
        if dollar_count % 2 != 0:
            diags.append(
                EngineDiagnostic(
                    severity="warning",
                    origin="input",
                    code="unbalanced-dollar",
                    message="Odd number of unescaped `$` math delimiters in Typst.",
                    hints=("Escape literal `$` as `\\$`, or close the math block.",),
                )
            )

    return tuple(diags)


# ── Engine-Native Stateful LaTeX .log Parser ──────────────────────────────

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


def _source_for_origin(
    origin: DiagOrigin,
    *,
    user_text: str,
    user_preamble: str,
    doc_preamble: str,
    wrapped_source: str,
) -> str:
    if origin == "user":
        return user_text
    if origin == "user_preamble":
        return user_preamble
    if origin == "doc_preamble":
        return doc_preamble
    return wrapped_source


def _is_main_tex_file(path_tok: str) -> bool:
    norm = path_tok.strip().replace("\\", "/")
    return norm == "doc.tex" or norm.endswith("/doc.tex")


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
    lmap = line_map or SourceLineMap(1, max(1, len(user_text.splitlines())))
    source_log = log_text.strip() or stdout
    lines = source_log.splitlines()
    diags: list[EngineDiagnostic] = []
    seen_keys: set[tuple[str, str, int | None]] = set()

    def _add(diag: EngineDiagnostic) -> None:
        key = (diag.severity, diag.message[:100], diag.user_line or diag.raw_line)
        if key not in seen_keys:
            seen_keys.add(key)
            diags.append(diag)

    def _make_diag(
        *,
        severity: Severity,
        message: str,
        code: str,
        raw_line: int | None,
        ctx_lines: Sequence[str] = (),
        hints: Sequence[str] = (),
        in_main_file: bool = True,
    ) -> EngineDiagnostic:
        if raw_line is not None and in_main_file:
            origin, mapped_ln = lmap.classify_line(raw_line)
        elif raw_line is not None:
            origin, mapped_ln = "wrapper", None
        else:
            origin, mapped_ln = "user", None

        src_blob = _source_for_origin(
            origin,
            user_text=user_text,
            user_preamble=user_preamble,
            doc_preamble=doc_preamble,
            wrapped_source=wrapped_source,
        )
        excerpt = ""
        if mapped_ln is not None:
            excerpt = _excerpt_with_caret(src_blob, mapped_ln)
        elif raw_line is not None and wrapped_source:
            excerpt = _excerpt_with_caret(wrapped_source, raw_line)
        elif ctx_lines:
            excerpt = ctx_lines[0][:120]

        extra_hints = list(h for h in hints if h)
        if (
            origin == "user"
            and mapped_ln is not None
            and excerpt.strip().startswith("\\end{")
            and ctx_lines
        ):
            m_tok = re.search(
                r"(\\[A-Za-z@]+)\s*$",
                " ".join(ctx_lines),
            )
            if m_tok and user_text:
                bad_tok = m_tok.group(1)
                for cand_ln in range(mapped_ln - 1, 0, -1):
                    u_lines = user_text.splitlines()
                    if cand_ln <= len(u_lines) and bad_tok in u_lines[cand_ln - 1]:
                        extra_hints.append(
                            f"TeX evaluates this environment at `{excerpt.strip()}`; "
                            f"`{bad_tok}` appears on line {cand_ln}."
                        )
                        break

        return EngineDiagnostic(
            severity=severity,
            origin=origin,
            code=code,
            message=message.strip(),
            user_line=mapped_ln,
            raw_line=raw_line,
            source_excerpt=excerpt,
            hints=tuple(extra_hints),
            trace=tuple(c.strip() for c in ctx_lines if c.strip())[:4],
        )

    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]

        # 1. `-file-line-error` style: `doc.tex:42: Undefined control sequence.`
        m_fle = _FLE_ERROR_RE.match(ln)
        if m_fle and (
            _is_main_tex_file(m_fle.group(1))
            or m_fle.group(1).endswith((".tex", ".sty", ".cls"))
        ):
            fpath = m_fle.group(1)
            raw_line = int(m_fle.group(2))
            msg = m_fle.group(3).strip()
            in_main = _is_main_tex_file(fpath)
            ctx_lines: list[str] = []
            j = i + 1
            while j < min(n, i + 10):
                nxt = lines[j]
                if not nxt.strip():
                    break
                m_cont = re.match(r"^\([^)]+\)\s+(.+)$", nxt)
                if m_cont and (msg.endswith(":") or "Error" in msg):
                    detail = m_cont.group(1).strip().split("; ", 1)[0]
                    if detail not in msg:
                        msg = f"{msg} {detail}"
                    j += 1
                    continue
                m_l = _L_LINE_RE.match(nxt)
                if m_l:
                    raw_line = int(m_l.group(1))
                    if m_l.group(2).strip():
                        ctx_lines.append(m_l.group(2).strip())
                    if j + 1 < n and lines[j + 1].strip():
                        ctx_lines.append(lines[j + 1].strip())
                    j += 1
                    break
                if nxt.startswith(("!", "Type ", "See the ", "Here is how much")):
                    break
                ctx_lines.append(nxt.strip())
                j += 1
            _add(
                _make_diag(
                    severity="error",
                    message=msg,
                    code="tex-error",
                    raw_line=raw_line,
                    ctx_lines=ctx_lines,
                    in_main_file=in_main,
                )
            )
            i = max(i + 1, j)
            continue

        # 2. Classic `! Error` style (e.g. without -file-line-error or fatal stops)
        m_bang = _BANG_ERROR_RE.match(ln)
        if m_bang:
            msg = m_bang.group(1).strip()
            if msg.startswith("==> Fatal error occurred"):
                i += 1
                continue
            raw_line: int | None = None
            ctx_lines = []
            j = i + 1
            while j < min(n, i + 12):
                nxt = lines[j]
                if not nxt.strip():
                    j += 1
                    continue
                m_cont = re.match(r"^\([^)]+\)\s+(.+)$", nxt)
                if m_cont and (msg.endswith(":") or "Error" in msg):
                    detail = m_cont.group(1).strip().split("; ", 1)[0]
                    if detail not in msg:
                        msg = f"{msg} {detail}"
                    j += 1
                    continue
                m_l = _L_LINE_RE.match(nxt)
                if m_l:
                    raw_line = int(m_l.group(1))
                    if m_l.group(2).strip():
                        ctx_lines.append(m_l.group(2).strip())
                    if j + 1 < n and lines[j + 1].strip():
                        ctx_lines.append(lines[j + 1].strip())
                    j += 1
                    break
                if nxt.startswith(("!", "Type ", "See the ", "Here is how much")):
                    break
                if len(ctx_lines) < 3:
                    ctx_lines.append(nxt.strip())
                j += 1
            _add(
                _make_diag(
                    severity="error",
                    message=msg,
                    code="tex-error",
                    raw_line=raw_line,
                    ctx_lines=ctx_lines,
                    in_main_file=True,
                )
            )
            i = max(i + 1, j)
            continue

        # 3. Missing character warning (silent failure!)
        m_mc = _MISSING_CHAR_RE.match(ln)
        if m_mc:
            _add(
                _make_diag(
                    severity="warning",
                    message=f"Missing character: {m_mc.group(1).strip()}",
                    code="missing-char",
                    raw_line=None,
                    hints=(
                        "The selected OpenType font lacks this glyph. Switch fonts "
                        "with `-f` / `-m` or replace the Unicode character.",
                    ),
                )
            )
            i += 1
            continue

        # 4. Overfull / Underfull \hbox warnings
        m_box = _BOX_WARN_RE.match(ln)
        if m_box:
            kind, box_type, amount = m_box.group(1), m_box.group(2), m_box.group(3)
            raw_l1, raw_l2 = int(m_box.group(4)), int(m_box.group(5))
            # Only report significant Overfull boxes (>= 1pt) or bad Underfull
            if kind == "Overfull":
                _add(
                    _make_diag(
                        severity="warning",
                        message=(
                            f"{kind} {box_type} ({amount}) at wrapper lines "
                            f"{raw_l1}–{raw_l2}"
                        ),
                        code="overfull-hbox",
                        raw_line=raw_l1,
                        hints=(
                            "Content is wider than the page/column width. Open "
                            "Visual Overlay to see the red overfull bar.",
                        ),
                    )
                )
            i += 1
            continue

        m_box1 = _BOX_WARN_SINGLE_RE.match(ln)
        if m_box1 and m_box1.group(1) == "Overfull":
            raw_l = int(m_box1.group(4)) if m_box1.group(4) else None
            _add(
                _make_diag(
                    severity="warning",
                    message=f"Overfull {m_box1.group(2)} ({m_box1.group(3)})",
                    code="overfull-hbox",
                    raw_line=raw_l,
                    hints=(
                        "Line exceeds the text width; try breaking the equation "
                        "or using `aligned`/`split`.",
                    ),
                )
            )
            i += 1
            continue

        # 5. LaTeX / Package / Font warnings
        m_warn = _LATEX_WARN_RE.match(ln)
        if m_warn:
            pkg = m_warn.group(1)
            body = m_warn.group(2).strip()
            # Filter noisy harmless standalone/hyperref/fontspec chatter
            if any(
                skip in body
                for skip in (
                    "Rerun to get",
                    "Label(s) may have changed",
                    "Size substitutions with differences",
                )
            ):
                i += 1
                continue
            m_in = _INPUT_LINE_NUM_RE.search(body)
            raw_l = int(m_in.group(1)) if m_in else None
            label = (
                f"Package {pkg} Warning: {body}" if pkg else f"LaTeX Warning: {body}"
            )
            _add(
                _make_diag(
                    severity="warning",
                    message=label,
                    code="latex-warning",
                    raw_line=raw_l,
                )
            )
            i += 1
            continue

        i += 1

    # 6. Check stderr for xdvipdfmx / driver fatals not already captured
    for err_ln in stderr.splitlines():
        m_drv = _DRIVER_FATAL_RE.match(err_ln.strip())
        if m_drv:
            _add(
                EngineDiagnostic(
                    severity="error",
                    origin="wrapper",
                    code="tex-driver-fatal",
                    message=m_drv.group(1).strip(),
                )
            )

    return tuple(diags)


# ── Engine-Native Structured Typst Diagnostic Parser ─────────────────────

_TYPST_HEAD_RE = re.compile(r"^(error|warning):\s*(.+)$")
_TYPST_LOC_RE = re.compile(r"^\s*[┌╭├]─\s*(.+?):(\d+):(\d+)\s*$")
_TYPST_HINT_RE = re.compile(r"^\s*(?:=\s*hint|help):\s*(.+)$")
_TYPST_TRACE_CALL_RE = re.compile(
    r"^\s*(while calling .+?|in .+?)\s+at\s+(.+?):(\d+):(\d+)\s*$"
)
_TYPST_SHORT_RE = re.compile(r"^(.+?):(\d+):(\d+):\s*(error|warning):\s*(.+)$")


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
    clean = _ANSI_RE.sub("", stderr)
    lines = clean.splitlines()
    diags: list[EngineDiagnostic] = []

    def _build(
        severity: Severity,
        message: str,
        raw_line: int | None,
        col: int | None,
        hints: list[str],
        traces: list[str],
        in_main: bool,
    ) -> EngineDiagnostic:
        if raw_line is not None and in_main:
            origin, mapped_ln = lmap.classify_line(raw_line)
        elif raw_line is not None:
            origin, mapped_ln = "wrapper", None
        else:
            origin, mapped_ln = "user", None

        src_blob = _source_for_origin(
            origin,
            user_text=user_text,
            user_preamble=user_preamble,
            doc_preamble="",
            wrapped_source=wrapped_source,
        )
        excerpt = ""
        if mapped_ln is not None:
            excerpt = _excerpt_with_caret(src_blob, mapped_ln, col)
        elif raw_line is not None and wrapped_source:
            excerpt = _excerpt_with_caret(wrapped_source, raw_line, col)

        return EngineDiagnostic(
            severity=severity,
            origin=origin,
            code=f"typst-{severity}",
            message=message.strip(),
            user_line=mapped_ln,
            user_col=col if mapped_ln is not None else None,
            raw_line=raw_line,
            source_excerpt=excerpt,
            hints=tuple(hints),
            trace=tuple(traces[:6]),
        )

    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]

        # Short format: `doc.typ:12:5: error: unknown variable: foo`
        m_short = _TYPST_SHORT_RE.match(ln.strip())
        if m_short:
            fpath = m_short.group(1).strip()
            raw_l = int(m_short.group(2))
            col = max(1, int(m_short.group(3)))
            sev: Severity = "error" if m_short.group(4) == "error" else "warning"
            msg = m_short.group(5).strip()
            in_main = fpath.endswith("doc.typ")
            diags.append(_build(sev, msg, raw_l, col, [], [], in_main))
            i += 1
            continue

        # Human format block starting with `error: ...` or `warning: ...`
        m_head = _TYPST_HEAD_RE.match(ln)
        if m_head:
            sev = "error" if m_head.group(1) == "error" else "warning"
            msg = m_head.group(2).strip()
            raw_l: int | None = None
            col: int | None = None
            in_main = True
            hints: list[str] = []
            traces: list[str] = []
            j = i + 1
            while j < n:
                nxt = lines[j]
                if _TYPST_HEAD_RE.match(nxt) or _TYPST_SHORT_RE.match(nxt.strip()):
                    break
                m_loc = _TYPST_LOC_RE.match(nxt)
                if m_loc:
                    fpath = m_loc.group(1).strip()
                    loc_line = int(m_loc.group(2))
                    loc_col = max(1, int(m_loc.group(3)))
                    is_doc = fpath.endswith("doc.typ")
                    if raw_l is None:
                        raw_l = loc_line
                        col = loc_col
                        in_main = is_doc
                    else:
                        if is_doc:
                            o2, m2 = lmap.classify_line(loc_line)
                            loc_str = (
                                f"{o2} line {m2}:{loc_col}"
                                if m2 is not None
                                else f"wrapper line {loc_line}:{loc_col}"
                            )
                        else:
                            loc_str = f"{Path(fpath).name}:{loc_line}:{loc_col}"
                        traces.append(f"called from {loc_str}")
                    j += 1
                    continue
                m_hint = _TYPST_HINT_RE.match(nxt)
                if m_hint:
                    hints.append(m_hint.group(1).strip())
                    j += 1
                    continue
                m_call = _TYPST_TRACE_CALL_RE.match(nxt)
                if m_call:
                    prefix = m_call.group(1).strip()
                    fpath = m_call.group(2).strip()
                    loc_line = int(m_call.group(3))
                    loc_col = max(1, int(m_call.group(4)))
                    if fpath.endswith("doc.typ"):
                        o2, m2 = lmap.classify_line(loc_line)
                        loc_str = (
                            f"{o2} line {m2}:{loc_col}"
                            if m2 is not None
                            else f"wrapper line {loc_line}:{loc_col}"
                        )
                    else:
                        loc_str = f"{Path(fpath).name}:{loc_line}:{loc_col}"
                    traces.append(f"{prefix} at {loc_str}")
                    j += 1
                    continue
                # Capture stack-trace notes like `│   ^ Error occurred in this call`
                m_note = re.match(r"^\s*│\s+\^+\s+(.+)$", nxt)
                if m_note and traces:
                    traces[-1] = f"{traces[-1]} — {m_note.group(1).strip()}"
                j += 1
            diags.append(_build(sev, msg, raw_l, col, hints, traces, in_main))
            i = j
            continue

        i += 1

    return tuple(diags)


# ── Discord Payload-Budgeted Formatting Helpers ───────────────────────────


def safe_code_block(text: str, *, lang: str = "", max_chars: int = 1500) -> str:
    """Wrap text in a Discord code fence guaranteed not to break out or overflow."""
    # Neutralize embedded triple backticks with a zero-width space
    sanitized = text.replace("```", "`\u200b``")
    overhead = len(lang) + 8  # ```lang\n...\n```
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
    # Ensure we don't leave an unclosed code fence if truncation cut mid-block
    if clipped.count("```") % 2 != 0:
        clipped = clipped.rstrip("`") + "\n```"
    return clipped + suffix


def format_primary_diagnostic(
    trace: RenderTrace,
    *,
    include_debug_hint: bool = True,
) -> str:
    """Concise, accurate user-facing error message with remapped line/col & hint."""
    errs = trace.errors
    if errs:
        primary = errs[0]
        prefix = "Typst" if trace.mode == "typst" else "LaTeX"
        loc = primary.location_label()
        parts = [f"{prefix} error ({loc}): {primary.message[:260]}"]
        if primary.source_excerpt:
            parts.append(safe_code_block(primary.source_excerpt, max_chars=420))
        if primary.hints:
            parts.append(f"-# Hint: {primary.hints[0][:200]}")
        if len(errs) > 1:
            parts.append(
                f"-# +{len(errs) - 1} more error(s) in trace `{trace.render_id}`."
            )
        if include_debug_hint:
            parts.append(
                f"-# Inspect trace `{trace.render_id}`: right-click → Apps → "
                "**Debug Render** (or `/debug`)."
            )
        return clamp_discord_text("\n".join(parts), limit=DISCORD_MESSAGE_LIMIT)

    base = trace.error_summary or f"{trace.engine} failed ({trace.fault_stage})."
    if include_debug_hint:
        base = (
            f"{base}\n-# Inspect trace `{trace.render_id}`: right-click → Apps → "
            "**Debug Render** (or `/debug`)."
        )
    return clamp_discord_text(base, limit=DISCORD_MESSAGE_LIMIT)


def format_wrapped_source_annotated(trace: RenderTrace) -> str:
    """Render wrapped `.tex`/`.typ` source with 1-based line numbers & region tags."""
    if not trace.wrapped_source:
        return "(No wrapped compilation unit was generated — failed before compile.)"
    lmap = trace.line_map
    out: list[str] = []
    for lno, ln in enumerate(trace.wrapped_source.splitlines(), start=1):
        origin, mapped = lmap.classify_line(lno)
        if origin == "user":
            tag = f"U{mapped:<3d}"
        elif origin == "user_preamble":
            tag = f"P{mapped:<3d}"
        elif origin == "doc_preamble":
            tag = f"D{mapped:<3d}"
        else:
            tag = "W   "
        out.append(f"{lno:3d} {tag}| {ln}")
    return "\n".join(out)
