import shutil
from pathlib import Path

import pytest

from scripts.blueprint_python import function_errors
from scripts.blueprint_source import source_errors
from scripts.no_comments import comment_lines
from tests.test_blueprint import ROOT, checkout, command


@pytest.mark.parametrize("length", [34, 35, 36])
def test_ast_function_limit_counts_physical_lines(tmp_path: Path, length: int) -> None:
    path = tmp_path / "case.py"
    _ = path.write_text("def run():\n" + "    value = 1\n" * (length - 1))
    errors = function_errors(path)
    assert bool(errors) == (length > 35)
    if errors:
        assert f"run has {length} lines, limit 35" in errors[0]


def test_ast_checks_nested_functions_and_their_parent(tmp_path: Path) -> None:
    path = tmp_path / "case.py"
    _ = path.write_text(
        "def outer():\n    async def inner():\n" + "        value = 1\n" * 35
    )
    errors = function_errors(path)
    assert len(errors) == 2
    assert "outer has 37 lines" in errors[0]
    assert "inner has 36 lines" in errors[1]


def test_ast_counts_multiline_function_signatures(tmp_path: Path) -> None:
    path = tmp_path / "case.py"
    _ = path.write_text("def run(\n    value: int,\n):\n" + "    value += 1\n" * 33)
    assert "run has 36 lines" in function_errors(path)[0]


def test_ast_checks_methods_without_combining_the_class(tmp_path: Path) -> None:
    path = tmp_path / "case.py"
    _ = path.write_text(
        "class Thing:\n    def first(self):\n"
        + "        value = 1\n" * 34
        + "    async def second(self):\n"
        + "        value = 1\n" * 35
    )
    errors = function_errors(path)
    assert len(errors) == 1
    assert "second has 36 lines" in errors[0]


@pytest.mark.parametrize(
    "source",
    [
        '"module prose"\n',
        'class Thing:\n    "class prose"\n',
        'def run():\n    "function prose"\n',
        'async def run():\n    "async prose"\n',
    ],
)
def test_python_comments_reject_each_docstring_scope(
    tmp_path: Path, source: str
) -> None:
    path = tmp_path / "case.py"
    _ = path.write_text(source)
    assert len(comment_lines(path)) == 1


def test_python_comments_preserve_multiline_string_data(tmp_path: Path) -> None:
    path = tmp_path / "case.py"
    _ = path.write_text('SQL = """\nSELECT \'#data\';\n"""\n')
    assert comment_lines(path) == []


def test_ast_cli_reports_parse_errors(tmp_path: Path) -> None:
    path = tmp_path / "broken.py"
    _ = path.write_text("def broken(:\n")
    status, output = command(ROOT, "python", "scripts/blueprint_python.py", str(path))
    assert status == 1
    assert ": internal:" in output


def upstream_checkout(path: Path) -> Path:
    root = checkout(path)
    (root / "scripts").mkdir()
    for name in ("blueprint_source.py", "blueprint-upstream"):
        _ = shutil.copyfile(ROOT / "scripts" / name, root / "scripts" / name)
    _ = (root / "pyproject.toml").write_text('[tool.basedpyright]\ninclude = ["."]\n')
    assert command(root, "git", "init", "-q")[0] == 0
    return root


def test_full_upstream_rule_mode_accepts_small_project(tmp_path: Path) -> None:
    root = upstream_checkout(tmp_path)
    _ = (root / "case.py").write_text("value = sum(range(3))\n")
    before = (root / "rules.conf").read_bytes()
    status, output = command(root, "bash", "scripts/blueprint-upstream")
    assert status == 0, output
    assert (root / "rules.conf").read_bytes() == before
    assert source_errors(root) == []


@pytest.mark.parametrize(
    ("name", "source", "rule"),
    [
        ("test_case.py", "value = 1\n", "nativetest"),
        ("case.py", "import pytest\n", "nativetest"),
        ("case.py", "handler = lambda: 1\n", "fnvalue"),
        ("case.py", "# prose\nvalue = 1\n", "comment"),
    ],
)
def test_full_mode_does_not_hide_profile_incompatibilities(
    tmp_path: Path, name: str, source: str, rule: str
) -> None:
    root = upstream_checkout(tmp_path)
    _ = (root / name).write_text(source)
    status, output = command(root, "bash", "scripts/blueprint-upstream")
    assert status == 1
    assert f": {rule}:" in output
    assert source_errors(root) == []


@pytest.mark.parametrize(
    ("source", "finding"),
    [
        (
            "class Thing:\n    def read(self):\n        return 1\n",
            "case.py:2: fnvalue: a nested function",
        ),
        ("key = 1\n", "case.py:1: fnvalue: a function value"),
        ('SQL = """\nSELECT 1;\n"""\n', "case.py:3: comment:"),
    ],
)
def test_full_mode_preserves_upstream_lexical_false_positives(
    tmp_path: Path, source: str, finding: str
) -> None:
    root = upstream_checkout(tmp_path)
    _ = (root / "case.py").write_text(source)
    assert comment_lines(root / "case.py") == []
    assert command(root, "bash", "bin/rules", "case.py") == (0, "")
    status, output = command(root, "bash", "scripts/blueprint-upstream")
    assert status == 1
    assert finding in output


def test_upstream_type_coverage_rejects_an_uncovered_file(tmp_path: Path) -> None:
    root = upstream_checkout(tmp_path)
    _ = (root / "pyproject.toml").write_text('[tool.basedpyright]\ninclude = ["app"]\n')
    _ = (root / "case.py").write_text("value = 1\n")
    status, output = command(root, "bash", "bin/rules", "case.py")
    assert status == 1
    assert ": typecover:" in output
