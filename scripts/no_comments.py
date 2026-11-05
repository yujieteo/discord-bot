import sys
import tokenize
from pathlib import Path

ALLOWED_PREFIXES = ("#!", "# https://", "# pyright:", "# noqa")


def comment_lines(path: Path) -> list[int]:
    assert len(ALLOWED_PREFIXES) > 0, "allowed prefixes are set"
    with path.open("rb") as source:
        lines = [
            token.start[0]
            for token in tokenize.tokenize(source.readline)
            if token.type == tokenize.COMMENT
            and not token.string.startswith(ALLOWED_PREFIXES)
        ]
    assert all(line >= 1 for line in lines), "lines are numbered from one"
    return lines


def main() -> int:
    found = 0
    assert len(sys.argv) >= 1, "program name is present"
    for name in sys.argv[1:]:
        for line in comment_lines(Path(name)):
            _ = sys.stderr.write(f"{name}:{line}: comment not allowed\n")
            found += 1
    assert found >= 0, "found count is not negative"
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
