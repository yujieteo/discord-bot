import ast
import sys
from pathlib import Path


def function_errors(path: Path, maximum: int = 35) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    errors: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        assert node.end_lineno is not None, "parsed functions have an end line"
        size = node.end_lineno - node.lineno + 1
        if size > maximum:
            errors.append(
                f"{path}:{node.lineno}: fnsize: function {node.name} has "
                f"{size} lines, limit {maximum}"
            )
    return errors


def main() -> int:
    errors: list[str] = []
    for name in sys.argv[1:]:
        try:
            errors.extend(function_errors(Path(name)))
        except (OSError, SyntaxError, UnicodeError) as error:
            errors.append(f"{name}:0: internal: {error}")
    for error in errors:
        _ = sys.stderr.write(error + "\n")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
