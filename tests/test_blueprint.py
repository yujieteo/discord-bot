import asyncio
import json
import os
import shutil
from pathlib import Path

import pytest

from scripts.blueprint_source import FILES, record, source_errors
from scripts.no_comments import comment_lines

ROOT = Path(__file__).resolve().parent.parent


def checkout(path: Path) -> Path:
    for name in FILES | {"blueprint.lock", "rules.conf", "pyproject.toml"}:
        target = path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        _ = shutil.copyfile(ROOT / name, target)
    config = path / "pyproject.toml"
    text = config.read_text().replace(
        'include = ["bot.py", "friendbot", "scripts", "speech", "tests"]',
        'include = ["."]',
    )
    _ = config.write_text(text)
    return path


def command(root: Path, *args: str) -> tuple[int, str]:
    async def run() -> tuple[int, str]:
        process = await asyncio.create_subprocess_exec(
            *args,
            cwd=root,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        output, _ = await process.communicate()
        assert process.returncode is not None
        return process.returncode, output.decode()

    return asyncio.run(run())


def test_pinned_source_matches_all_required_files(tmp_path: Path) -> None:
    path = checkout(tmp_path)
    assert source_errors(path) == []
    _ = (path / "bin/rules").write_text("exit 0\n")
    assert source_errors(path) == ["bin/rules: differs from pinned Blueprint source"]


@pytest.mark.parametrize("change", ["missing", "extra", "empty"])
def test_incomplete_source_manifest_fails(tmp_path: Path, change: str) -> None:
    path = checkout(tmp_path)
    data = record(path)
    files = dict.fromkeys(FILES, "0" * 64)
    if change == "missing":
        _ = files.pop("bin/rules")
    elif change == "extra":
        files["../outside"] = "0" * 64
    else:
        files.clear()
    data["files"] = files
    _ = (path / "blueprint.lock").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="file list"):
        _ = source_errors(path)


@pytest.mark.parametrize("value", [None, "main", "", "x" * 40])
def test_unpinned_revision_fails(tmp_path: Path, value: str | None) -> None:
    path = checkout(tmp_path)
    data = record(path)
    data["commit"] = value
    _ = (path / "blueprint.lock").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="full source commit"):
        _ = source_errors(path)


def test_source_file_link_fails(tmp_path: Path) -> None:
    path = checkout(tmp_path)
    target = path / "bin/rules"
    target.unlink()
    target.symlink_to(ROOT / "bin/rules")
    assert source_errors(path) == ["bin/rules: missing source file or link"]


@pytest.mark.parametrize(
    ("text", "rule"),
    [
        ("value = 1\n" * 351, "filesize"),
        ("def too_long():\n" + "    value = 1\n" * 35, "fnsize"),
        ("while True:\n    break\n", "loop"),
        ("def self_call():\n    self_call()\n", "recurse"),
        ("value = 1  # no" + "qa\n", "suppress"),
    ],
)
def test_real_scanner_rejects_rule_breaks(tmp_path: Path, text: str, rule: str) -> None:
    path = checkout(tmp_path)
    _ = (path / "case.py").write_text(text)
    status, output = command(path, "bash", "bin/rules", "case.py")
    assert status == 1
    assert f": {rule}:" in output


def test_real_scanner_accepts_small_bounded_code(tmp_path: Path) -> None:
    path = checkout(tmp_path)
    _ = (path / "case.py").write_text("value = sum(range(3))\n")
    assert command(path, "bash", "bin/rules", "case.py") == (0, "")


def test_real_scanner_reads_new_untracked_code(tmp_path: Path) -> None:
    path = checkout(tmp_path)
    assert command(path, "git", "init", "-q")[0] == 0
    _ = (path / "case.py").write_text("while True:\n    break\n")
    status, output = command(path, "bash", "bin/rules")
    assert status == 1
    assert "case.py:1: loop:" in output


def test_new_files_beside_source_tools_are_still_checked(tmp_path: Path) -> None:
    path = checkout(tmp_path)
    assert command(path, "git", "init", "-q")[0] == 0
    _ = (path / "bin/new.py").write_text("while True:\n    break\n")
    status, output = command(path, "bash", "bin/rules")
    assert status == 1
    assert "bin/new.py:1: loop:" in output


def test_missing_scan_input_fails(tmp_path: Path) -> None:
    path = checkout(tmp_path)
    status, output = command(path, "bash", "bin/rules", "absent.py")
    assert status != 0
    assert "scanner failed" in output


@pytest.mark.parametrize(
    ("text", "status"),
    [("The cat sat. The dog ran.\n", 0), ("Institutionalization categorization.\n", 1)],
)
def test_real_markdown_grade_is_enforced(
    tmp_path: Path, text: str, status: int
) -> None:
    path = checkout(tmp_path)
    _ = (path / "case.md").write_text(text)
    actual, output = command(path, "bash", "bin/mdgrade", "case.md")
    assert actual == status
    if status:
        assert "reading grade" in output


def test_tokenizer_accepts_sql_strings_but_rejects_check_overrides(
    tmp_path: Path,
) -> None:
    path = tmp_path / "case.py"
    _ = path.write_text('SQL = """\nSELECT 1;\n"""\n')
    assert comment_lines(path) == []
    _ = path.write_text("value = 1  # no" + "qa\n")
    assert comment_lines(path) == [1]
    _ = path.write_text("# py" + "right: ignore\n")
    assert comment_lines(path) == [1]
    _ = path.write_text("# https://example.com/source\n")
    assert comment_lines(path) == []


def executable(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text("#!/bin/sh\n" + text)
    path.chmod(0o700)


def test_aggregate_reports_failure_and_still_runs_tests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert command(tmp_path, "git", "init", "-q")[0] == 0
    executable(tmp_path / "scripts/check.sh", "")
    _ = shutil.copyfile(ROOT / "scripts/check.sh", tmp_path / "scripts/check.sh")
    executable(
        tmp_path / "scripts/blueprint-check", "echo strict-size-failed; exit 1\n"
    )
    executable(tmp_path / "tests/test-git-version.sh", "echo version-ran\n")
    stubs = tmp_path / "tools"
    for name in ("ruff", "basedpyright", "python", "uvx"):
        executable(stubs / name, 'printf "%s\\n" "$0 $*"\n')
    monkeypatch.setenv("PATH", f"{stubs}{os.pathsep}{os.environ['PATH']}")
    status, output = command(tmp_path, "bash", "scripts/check.sh")
    assert status == 1
    assert "strict-size-failed" in output
    assert "python -m pytest -q" in output
    assert output.index("strict-size-failed") < output.index("python -m pytest -q")
    assert "checks: 1 step(s) failed" in output
