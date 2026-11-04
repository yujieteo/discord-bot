import asyncio
from collections.abc import Mapping

from friendbot.ask_errors import LlmError
from friendbot.lint import (
    Finding,
    Report,
    choose_text,
    lint_text,
    parse_report,
    polish,
)


def report(errors: int, warnings: int = 0) -> Report:
    found = [Finding(1, 1, "ste-word", "x", warning=False)] * errors
    found += [Finding(1, 1, "ste-ing", "y", warning=True)] * warnings
    return Report(tuple(found))


def test_parse_report_keeps_ste_and_drops_document_rules() -> None:
    output = (
        "m.md:1:1: MD041: first line is not a level 1 heading: x\n"
        "m.md:1:43: MD047: file does not end with a newline: x\n"
        "m.md:2:5: llm-bold-label: each list item starts with bold: x\n"
        'm.md:2:31: ste-passive: "is dismissed" is passive voice: x\n'
        'm.md:3:9: ste-ing: warning: "walking" is an -ing word\n'
    )
    found = parse_report(output).findings
    assert [(f.rule, f.warning) for f in found] == [
        ("ste-passive", False),
        ("ste-ing", True),
    ]
    assert found[0].line == 2
    assert found[0].column == 31


def test_markdown_only_keeps_markdown_faults_and_drops_ste() -> None:
    output = (
        "m.md:1:1: MD041: first line is not a level 1 heading: x\n"
        "m.md:1:9: ste-contraction: x\n"
        "m.md:1:20: llm-hedge: x\n"
        "m.md:2:1: MD018: no space after the hash of a heading: x\n"
        "m.md:3:1: MD056: table row has 3 cells, the header has 2: x\n"
    )
    found = parse_report(output, markdown_only=True).findings
    assert [f.rule for f in found] == ["MD018", "MD056"]


def test_fewer_errors_wins_and_ties_keep_the_first() -> None:
    assert choose_text("a", report(2), "b", report(1)) == "b"
    assert choose_text("a", report(1), "b", report(2)) == "a"
    assert choose_text("a", report(1), "b", report(1)) == "a"


def test_warnings_do_not_count() -> None:
    assert choose_text("a", report(1, 0), "b", report(1, 9)) == "a"
    assert choose_text("a", report(1, 9), "b", report(0, 9)) == "b"


def run_polish(
    reports: Mapping[str, Report | None], retry_text: str | None
) -> tuple[str, int]:
    calls: list[Report] = []

    async def lint(text: str) -> Report | None:
        return reports[text]

    async def retry(found: Report) -> str | None:
        calls.append(found)
        return retry_text

    return asyncio.run(polish("first", retry, lint)), len(calls)


def test_polish_without_errors_does_not_retry() -> None:
    assert run_polish({"first": report(0, 3)}, "second") == ("first", 0)


def test_polish_sends_the_better_retry() -> None:
    reports = {"first": report(2), "second": report(1)}
    assert run_polish(reports, "second") == ("second", 1)


def test_polish_keeps_the_first_when_the_retry_is_worse() -> None:
    reports = {"first": report(1), "second": report(3)}
    assert run_polish(reports, "second") == ("first", 1)


def test_polish_keeps_the_first_when_the_linter_is_missing() -> None:
    assert run_polish({"first": None}, "second") == ("first", 0)
    assert run_polish({"first": report(1), "second": None}, "second") == ("first", 1)


def test_polish_keeps_the_first_when_the_retry_fails() -> None:
    async def lint(_: str) -> Report | None:
        return report(1)

    async def retry(_: Report) -> str | None:
        raise LlmError

    assert asyncio.run(polish("first", retry, lint)) == "first"
    assert run_polish({"first": report(1)}, None) == ("first", 1)


def test_missing_binary_returns_none() -> None:
    assert asyncio.run(lint_text("Hello.", "/nonexistent/goosemarklint")) is None
