import hashlib
import json
import re
import sys
from pathlib import Path
from typing import cast

SOURCE = "https://github.com/yujieteo/blueprint"
FILES = frozenset(
    {
        "bin/rules",
        "bin/mdgrade",
        "bin/suppress.re",
        "bin/awk/cover.awk",
        "bin/awk/fn.awk",
        "bin/awk/grade.awk",
        "bin/awk/hot.awk",
        "bin/awk/lang.awk",
        "bin/awk/scan.awk",
        "bin/BLUEPRINT-LICENSE",
    }
)


def record(root: Path) -> dict[str, object]:
    data: object = json.loads((root / "blueprint.lock").read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        message = "Blueprint lock must be an object"
        raise TypeError(message)
    return cast("dict[str, object]", data)


def source_files(root: Path) -> dict[str, object]:
    data = record(root)
    if data.get("source") != SOURCE:
        message = "Blueprint source does not match its repository"
        raise ValueError(message)
    commit = data.get("commit")
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        message = "Blueprint needs a full source commit"
        raise ValueError(message)
    files = data.get("files")
    if not isinstance(files, dict):
        message = "Blueprint file hashes are missing"
        raise TypeError(message)
    hashes = cast("dict[str, object]", files)
    if frozenset(hashes) != FILES:
        message = "Blueprint file list is incomplete or has extra paths"
        raise ValueError(message)
    return hashes


def source_errors(root: Path) -> list[str]:
    errors: list[str] = []
    for name, expected in source_files(root).items():
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            errors.append(f"{name}: invalid source hash")
            continue
        path = root / name
        if path.is_symlink() or not path.is_file():
            errors.append(f"{name}: missing source file or link")
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            errors.append(f"{name}: differs from pinned Blueprint source")
    return errors


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    try:
        errors = source_errors(root)
    except (OSError, TypeError, ValueError) as error:
        errors = [str(error)]
    for error in errors:
        _ = sys.stderr.write(error + "\n")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
