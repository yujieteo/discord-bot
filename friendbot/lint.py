import asyncio
import logging
import os
import re
import tempfile
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from friendbot.ask_errors import LlmError

log = logging.getLogger(__name__)

LINT_DIR = Path(__file__).resolve().parent.parent / "lint"
DEFAULT_BINARY = "goosemarklint"
IGNORED_PREFIXES = ("MD", "readme-", "skill-", "agents-")
IGNORED_RULES = frozenset(
    {"llm-bold-label", "llm-heavy-bold", "llm-heading-emoji", "llm-summary-heading"}
)
MARKDOWN_RULES = frozenset(
    {
        "MD011",
        "MD018",
        "MD019",
        "MD020",
        "MD021",
        "MD023",
        "MD037",
        "MD038",
        "MD039",
        "MD042",
        "MD052",
        "MD055",
        "MD056",
    }
)
FINDING = re.compile(r"^.+?:(\d+):(\d+): ([\w-]+): (warning: )?(.*)$")


@dataclass(frozen=True)
class Finding:
    line: int
    column: int
    rule: str
    message: str
    warning: bool


@dataclass(frozen=True)
class Report:
    findings: tuple[Finding, ...]

    @property
    def errors(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if not f.warning)


Linter = Callable[[str], Awaitable[Report | None]]
Retry = Callable[[Report], Awaitable[str | None]]


def binary_path() -> str:
    return os.environ.get("GOOSEMARKLINT", DEFAULT_BINARY)


def is_ignored(rule: str) -> bool:
    return rule in IGNORED_RULES or rule.startswith(IGNORED_PREFIXES)


def parse_report(output: str, *, markdown_only: bool = False) -> Report:
    findings: list[Finding] = []
    for raw in output.splitlines():
        match = FINDING.match(raw)
        if match is None:
            continue
        rule = match.group(3)
        skip = rule not in MARKDOWN_RULES if markdown_only else is_ignored(rule)
        if skip:
            continue
        line, column, rule, warning, message = match.groups()
        findings.append(Finding(int(line), int(column), rule, message, bool(warning)))
    return Report(tuple(findings))


def describe(report: Report) -> str:
    return "\n".join(f"- {f.message}" for f in report.errors)


async def lint_text(
    text: str, binary: str | None = None, *, markdown_only: bool = False
) -> Report | None:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "message.md"
        path.write_text(text + "\n", encoding="utf-8")
        try:
            process = await asyncio.create_subprocess_exec(
                binary or binary_path(),
                "check",
                str(path),
                cwd=LINT_DIR,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            out, err = await process.communicate()
        except OSError:
            log.exception("goosemarklint could not start")
            return None
    if process.returncode not in (0, 1):
        log.error("goosemarklint failed: %s", err.decode(errors="replace").strip())
        return None
    output = out.decode(errors="replace").replace(str(path), "message")
    return parse_report(output, markdown_only=markdown_only)


async def lint_markdown(text: str) -> Report | None:
    return await lint_text(text, markdown_only=True)


def choose_text(
    first: str, first_report: Report, second: str, second_report: Report
) -> str:
    if len(second_report.errors) < len(first_report.errors):
        return second
    return first


async def polish(text: str, retry: Retry, lint: Linter = lint_markdown) -> str:
    first_report = await lint(text)
    if first_report is None or not first_report.errors:
        return text
    try:
        second = await retry(first_report)
    except LlmError:
        log.exception("Style retry failed")
        return text
    if second is None:
        return text
    second_report = await lint(second)
    if second_report is None:
        return text
    return choose_text(text, first_report, second, second_report)
