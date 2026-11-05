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
    cells = [cell.strip() for cell in row.strip().strip("|").split("|")]
    assert cells, "split always yields a cell"
    assert all("|" not in cell for cell in cells), "cells hold no separator"
    return cells


def table_to_list(rows: list[str]) -> list[str]:
    assert rows, "a table has a header row"
    header = split_cells(rows[0])
    body = [r for r in rows[1:] if not TABLE_DIVIDER.match(r)]
    lines: list[str] = []
    for row in body:
        cells = split_cells(row)
        pairs = [f"{h}: {c}" for h, c in zip(header, cells, strict=False) if c]
        lines.append("- " + ", ".join(pairs))
    assert len(lines) == len(body), "one list line per body row"
    return lines


def image_text(match: re.Match[str]) -> str:
    alt, url = match.group(1).strip(), match.group(2)
    text = f"[{alt}]({url})" if alt else url
    assert url in text, "the url is kept"
    assert bool(text), "image text is non-empty"
    return text


def clean_line(line: str) -> str:
    line = IMAGE.sub(image_text, line)
    line = HTML_TAG.sub("", line)
    cleaned = FOOTNOTE_REF.sub("", line)
    assert len(cleaned) <= len(line), "cleaning never grows a line"
    assert cleaned.count("\n") <= line.count("\n"), "cleaning adds no newline"
    return cleaned


def to_discord(text: str) -> str:
    out: list[str] = []
    table: list[str] = []
    in_code = False

    def flush() -> None:
        assert all(table), "buffered table rows are non-empty"
        if table:
            out.extend(table_to_list(table))
            table.clear()
        assert not table, "table buffer is empty after flush"

    for line in text.splitlines():
        if FENCE.match(line):
            flush()
            in_code = not in_code
            out.append(line)
        elif in_code:
            out.append(line)
        elif TABLE_ROW.match(line):
            table.append(clean_line(line))
        else:
            flush()
            if RULE.match(line) or FOOTNOTE_DEF.match(line):
                continue
            out.append(clean_line(line))
    flush()
    result = "\n".join(out).strip()
    assert not table, "no table rows are left behind"
    assert result == result.strip(), "result is trimmed"
    return result
