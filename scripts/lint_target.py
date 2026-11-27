import sys
from pathlib import Path

SWAPS = (
    ('target-version = "py312"', 'target-version = "py313"'),
    ('pythonVersion = "3.12"', 'pythonVersion = "3.13"'),
    ('  "S101",', '  "S101",\n  "TC001",\n  "TC002",\n  "TC003",'),
)
SPEECH = """
[tool.ruff.per-file-target-version]
"speech/**" = "py312"

[[tool.basedpyright.executionEnvironments]]
root = "speech"
pythonVersion = "3.12"
extraPaths = ["."]

[[tool.basedpyright.executionEnvironments]]
root = "."
"""


def main() -> None:
    path = Path(sys.argv[1])
    text = path.read_text()
    for old, new in SWAPS:
        if text.count(old) != 1:
            sys.exit(f"{path} does not have {old!r} once")
        text = text.replace(old, new)
    _ = path.write_text(text + SPEECH)


if __name__ == "__main__":
    main()
