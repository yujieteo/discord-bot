import re

FENCE = re.compile(r"^\s*(```|~~~)")
HTML_TAG = re.compile(r"</?[A-Za-z][A-Za-z0-9]*(?:\s[^>]*)?/?>")
IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)[^)]*\)")
RULE = re.compile(r"^\s*([-*_])(?:\s*\1){2,}\s*$")
FOOTNOTE_REF = re.compile(r"\[\^[^\]]+\]")
FOOTNOTE_DEF = re.compile(r"^\[\^[^\]]+\]:")
TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
TABLE_DIVIDER = re.compile(r"^\s*\|?(\s*:?-+:?\s*\|)+\s*:?-*:?\s*\|?\s*$")


def split_cells(row: str) -> list[str]:
    return [cell.strip() for cell in row.strip().strip("|").split("|")]


def table_to_list(rows: list[str]) -> list[str]:
    header = split_cells(rows[0])
    body = [r for r in rows[1:] if not TABLE_DIVIDER.match(r)]
    lines: list[str] = []
    for row in body:
        cells = split_cells(row)
        pairs = [f"{h}: {c}" for h, c in zip(header, cells, strict=False) if c]
        lines.append("- " + ", ".join(pairs))
    return lines


def image_text(match: re.Match[str]) -> str:
    alt, url = match.group(1).strip(), match.group(2)
    return f"[{alt}]({url})" if alt else url


def clean_line(line: str) -> str:
    line = IMAGE.sub(image_text, line)
    line = HTML_TAG.sub("", line)
    return FOOTNOTE_REF.sub("", line)


def to_discord(text: str) -> str:
    out: list[str] = []
    table: list[str] = []
    in_code = False

    def flush() -> None:
        if table:
            out.extend(table_to_list(table))
            table.clear()

    for line in text.splitlines():
        if FENCE.match(line):
            flush()
            in_code = not in_code
            out.append(line)
            continue
        if in_code:
            out.append(line)
            continue
        if TABLE_ROW.match(line):
            table.append(clean_line(line))
            continue
        flush()
        if RULE.match(line) or FOOTNOTE_DEF.match(line):
            continue
        out.append(clean_line(line))
    flush()
    return "\n".join(out).strip()
