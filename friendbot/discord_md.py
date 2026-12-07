import re
from collections.abc import Sequence

FENCE = re.compile(r"^\s*(```|~~~)")
HTML_TAG = re.compile(r"</?[A-Za-z][A-Za-z0-9]*(?:\s[^>]*)?/?>")
IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)[^)]*\)")
RULE = re.compile(r"^\s*([-*_])(?:\s*\1){2,}\s*$")
FOOTNOTE_REF = re.compile(r"\[\^[^\]]+\]")
FOOTNOTE_DEF = re.compile(r"^\[\^[^\]]+\]:")
TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
TABLE_DIVIDER = re.compile(r"^\s*\|?(\s*:?-+:?\s*\|)+\s*:?-*:?\s*\|?\s*$")
INLINE_CODE = re.compile(r"(`[^`]+`)")

THINK_PATTERN = re.compile(
    r"<(?:think|thinking|thought|reasoning)\b[^>]*>.*?"
    r"(?:</(?:think|thinking|thought|reasoning)>|$)",
    re.DOTALL | re.IGNORECASE,
)
THINK_OPEN = re.compile(r"<(?:think|thinking|thought|reasoning)\b[^>]*>", re.IGNORECASE)
THINK_CLOSE = re.compile(r"</(?:think|thinking|thought|reasoning)>", re.IGNORECASE)
META_PREAMBLE = re.compile(
    r"^(?:"
    r"(?:(?:sure|certainly|of course|okay|ok|alright|got it|understood)[,!.]?\s+)?"
    r"(?:here(?:'s|\u2019s|\s+is)\s+(?:a|an|the|my|your)\s+"
    r"(?:(?:short|brief|final|enhanced|revised|playful|funny|deadpan|suggested|"
    r"new|quick)\s+){0,2}"
    r"(?:response|reply|answer|prompt|image\s+prompt|line|reading|title|"
    r"honorary\s+title|skit|review|verdict|sentence|message|wish|scene|description)"
    r"(?:\s+(?:for|about)\s+[^:\n\uff1a]{1,40})?\s*[:\uff1a\-]\s*\n?)"
    r"|(?:(?:\*{0,2})(?:final\s+)?(?:response|reply|answer|output|capyslop)"
    r"(?:\*{0,2})\s*[:\uff1a](?:\*{0,2})\s*\n?)"
    r")",
    re.IGNORECASE,
)
META_FOOTER = re.compile(
    r"\n+\s*\(?\s*note\s*[:\uff1a]\s+"
    r"(?:i\s+(?:have\s+)?(?:kept|made|written|ensured|followed|stayed|used)"
    r"|this\s+(?:response|reply|prompt|title|skit|reading|line)\s+"
    r"(?:is|follows|stays|keeps))"
    r"[^\n]*\)?\s*$",
    re.IGNORECASE,
)

CUSTOM_EMOJI = re.compile(r"<a?:[A-Za-z0-9_]+:\d+>")
DISCORD_TOKEN = re.compile(
    r"<(?:a?:[A-Za-z0-9_]+:\d+|@[!&]?\d+|#\d+|t:\d+(?::[tTdDfFR])?|"
    r"/[A-Za-z0-9_ -]+:\d+)>"
)
CJK_CHAR = re.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]"
)
SENTENCE_SPLIT = re.compile(
    r"(?:"
    r"(?<=[.!?])\s+"
    r"|(?<=[\u3002\uff01\uff1f])"
    r"(?![\u3002\uff01\uff1f\u300d\u300f\u201d\u2019\uff09\)])\s*(?=\S)"
    r"|(?<=[\u3002\uff01\uff1f][\u300d\u300f\u201d\u2019\uff09\)])\s*(?=\S)"
    r")"
)
LINE_FENCE_TOKEN = re.compile(r"(?:^|\n)\s*(```|~~~)")
LATIN_ALNUM = re.compile(r"[A-Za-z0-9]")
CJK_BREAK_PUNCT = frozenset(
    "\u3002\uff01\uff1f\uff0c\u3001\uff1b\uff1a\u300d\u300f\uff09"
)
CJK_SENTENCE_END = frozenset("\u3002\uff01\uff1f\u300d\u300f")
CJK_OPEN_PUNCT = frozenset("\u300c\u300e\uff08")
WORD_CHARS = re.compile(r"\w")


def has_cjk(text: str) -> bool:
    return CJK_CHAR.search(text) is not None


def strip_discord_tokens(text: str) -> str:
    return DISCORD_TOKEN.sub(" ", text)


def count_words(text: str) -> int:
    if not text or not text.strip():
        return 0
    emojis = len(CUSTOM_EMOJI.findall(text))
    no_emojis = CUSTOM_EMOJI.sub(" ", text)
    cjk = len(CJK_CHAR.findall(no_emojis))
    rest = CJK_CHAR.sub(" ", no_emojis)
    tokens = [tok for tok in rest.split() if WORD_CHARS.search(tok)]
    total = emojis + cjk + len(tokens)
    if total == 0 and text.strip():
        return len(text.split())
    return total


def strip_think(text: str) -> str:
    """Strip <think>/<thinking>/<thought>/<reasoning> blocks outside code fences."""
    if not text or (not THINK_OPEN.search(text) and not THINK_CLOSE.search(text)):
        return text
    out: list[str] = []
    pos = 0
    n = len(text)
    in_think = False
    seen_fence = False
    while pos < n:
        if in_think:
            close_m = THINK_CLOSE.search(text, pos)
            if close_m is None:
                break
            pos = close_m.end()
            in_think = False
            continue
        open_m = THINK_OPEN.search(text, pos)
        close_m = None if seen_fence else THINK_CLOSE.search(text, pos)
        fence_m = LINE_FENCE_TOKEN.search(text, pos)
        candidates: list[tuple[int, str, re.Match[str]]] = []
        if open_m is not None:
            candidates.append((open_m.start(), "open", open_m))
        if close_m is not None:
            candidates.append((close_m.start(), "close", close_m))
        if fence_m is not None:
            candidates.append((fence_m.start(), "fence", fence_m))
        if not candidates:
            out.append(text[pos:])
            break
        _, kind, match = min(candidates, key=lambda item: item[0])
        if kind == "open":
            out.append(text[pos : match.start()])
            pos = match.end()
            in_think = True
        elif kind == "close":
            # Orphan closing tag (e.g. prompt-prefilled <think>): drop prior reasoning.
            out.clear()
            pos = match.end()
        else:
            seen_fence = True
            marker = match.group(1)
            line_end = text.find("\n", match.end())
            if line_end == -1:
                out.append(text[pos:])
                break
            close_fence = re.search(
                rf"(?:^|\n)\s*{re.escape(marker)}[^\n]*(?:\n|$)",
                text[line_end + 1 :],
            )
            if close_fence is None:
                out.append(text[pos:])
                break
            end_idx = line_end + 1 + close_fence.end()
            out.append(text[pos:end_idx])
            pos = end_idx
    return "".join(out)


def strip_meta_preamble(text: str) -> str:
    cleaned = text.strip()
    for _ in range(2):
        updated = META_PREAMBLE.sub("", cleaned, count=1).strip()
        if updated == cleaned:
            break
        cleaned = updated
    cleaned = META_FOOTER.sub("", cleaned).strip()
    return cleaned


def clean_llm_text(text: str) -> str:
    return strip_meta_preamble(strip_think(text))


def split_sentences(text: str) -> list[str]:
    return [s for s in SENTENCE_SPLIT.split(text.strip()) if s]


def join_sentences(parts: Sequence[str]) -> str:
    out = ""
    for part in parts:
        piece = part.strip()
        if not piece:
            continue
        if not out:
            out = piece
        elif out[-1] in CJK_SENTENCE_END and (
            CJK_CHAR.match(piece[0]) is not None or piece[0] in CJK_OPEN_PUNCT
        ):
            out += piece
        else:
            out += " " + piece
    return out


def truncate_safe(
    text: str,
    limit: int,
    *,
    ellipsis: str = "\N{HORIZONTAL ELLIPSIS}",
) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    if limit <= len(ellipsis):
        return ellipsis[:limit]
    cut = limit - len(ellipsis)
    # Never slice through a Discord custom emoji, mention, channel, or timestamp token.
    for match in DISCORD_TOKEN.finditer(text):
        if match.start() < cut < match.end():
            cut = match.start()
            break
    # Avoid splitting mid-ASCII-word when a nearby space or CJK punctuation exists.
    if (
        0 < cut < len(text)
        and LATIN_ALNUM.match(text[cut - 1])
        and LATIN_ALNUM.match(text[cut])
    ):
        window_start = max(0, cut - 24)
        best = -1
        for idx in range(cut - 1, window_start - 1, -1):
            ch = text[idx]
            if ch.isspace():
                best = idx
                break
            if ch in CJK_BREAK_PUNCT:
                best = idx + 1
                break
        if best > 0:
            cut = best
    prefix = text[:cut].rstrip()
    # Close an unclosed triple-backtick code fence if truncation cut inside one.
    if prefix.count("```") % 2 == 1:
        closer = "\n```"
        room = limit - len(ellipsis) - len(closer)
        if room > 0:
            prefix = prefix[:room].rstrip()
            if prefix.count("```") % 2 == 1:
                return prefix + ellipsis + closer
    if not prefix:
        return ellipsis
    return prefix + ellipsis


def split_cells(row: str) -> list[str]:
    return [cell.strip() for cell in row.strip().strip("|").split("|")]


def table_to_list(rows: list[str]) -> list[str]:
    if len(rows) == 1:
        return rows
    header = split_cells(rows[0])
    body = [r for r in rows[1:] if not TABLE_DIVIDER.match(r)]
    if not body:
        return [r for r in rows if not TABLE_DIVIDER.match(r)]
    lines: list[str] = []
    for row in body:
        cells = split_cells(row)
        pairs = [f"{h}: {c}" for h, c in zip(header, cells, strict=False) if c]
        if pairs:
            lines.append("- " + ", ".join(pairs))
    return lines


def image_text(match: re.Match[str]) -> str:
    alt, url = match.group(1).strip(), match.group(2)
    return f"[{alt}]({url})" if alt else url


def clean_line(line: str) -> str:
    parts = INLINE_CODE.split(line)
    for idx in range(0, len(parts), 2):
        chunk = IMAGE.sub(image_text, parts[idx])
        chunk = HTML_TAG.sub("", chunk)
        parts[idx] = FOOTNOTE_REF.sub("", chunk)
    return "".join(parts)


def to_discord(text: str) -> str:
    text = strip_think(text)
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
