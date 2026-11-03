import sys
import tokenize
from pathlib import Path

ALLOWED_PREFIXES = ("#!", "# https://", "# pyright:", "# noqa")


def comment_lines(path: Path) -> list[int]:
    with path.open("rb") as source:
        return [
            token.start[0]
            for token in tokenize.tokenize(source.readline)
            if token.type == tokenize.COMMENT
            and not token.string.startswith(ALLOWED_PREFIXES)
        ]


def main() -> int:
    found = 0
    for name in sys.argv[1:]:
        for line in comment_lines(Path(name)):
            sys.stderr.write(f"{name}:{line}: comment not allowed\n")
            found += 1
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
