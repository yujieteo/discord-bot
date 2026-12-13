#!/usr/bin/env python3
"""Computational-linguistics audit & benchmark harness for Capyslop's textual UI.

Boots the real Discord bot against a scratch SQLite DB, introspects every live
prefix command, slash command, Component V2 Card/Menu/Modal/Button, and
boundary-instantiated message template, and evaluates seven objective
linguistic dimensions:

  1. Dialectal & orthographic standardization (British English canonical)
  2. Morphological agreement across boundary counts (0, 1, 2, 5)
  3. Discord markdown & typographic hygiene
  4. Pragmatic repair, signature clarity, and natural idiomatic phrasing
  5. Controlled lexical ontology (terminology consistency)
  6. Syntactic & mobile-viewport (38-char) scannability + Discord API cap headroom
  7. Sociolinguistic register preservation (protecting in-character capy voice)

Usage:
  python scripts/bench_linguistics.py             # Print human report
  python scripts/bench_linguistics.py --json      # Emit machine-readable JSON
  python scripts/bench_linguistics.py --check     # Exit non-zero if gates fail
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import json
import math
import os
import re
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Discord hard API limits
DISCORD_BUTTON_LIMIT = 80
DISCORD_OPTION_LIMIT = 100
DISCORD_MODAL_LABEL_LIMIT = 45
DISCORD_SLASH_DESC_LIMIT = 100
DISCORD_PAGE_LIMIT = 3500
DISCORD_TEXT_DISPLAY_LIMIT = 4000
MOBILE_VIEWPORT_COLS = 38

# Canonical British English spelling rules: (us_variant, uk_canonical)
US_TO_UK: tuple[tuple[str, str], ...] = (
    ("color", "colour"),
    ("colors", "colours"),
    ("colored", "coloured"),
    ("favorite", "favourite"),
    ("favorites", "favourites"),
    ("defense", "defence"),
    ("honor", "honour"),
    ("honorable", "honourable"),
    ("canceled", "cancelled"),
    ("canceling", "cancelling"),
    ("neighbor", "neighbour"),
    ("neighbors", "neighbours"),
    ("flavor", "flavour"),
    ("flavors", "flavours"),
    ("center", "centre"),
    ("centers", "centres"),
    ("humor", "humour"),
    ("behavior", "behaviour"),
    ("anesthesia", "anaesthesia"),
    ("gray", "grey"),
    ("apologize", "apologise"),
    ("organize", "organise"),
)

# Files/regions that hold non-UI technical syntax (TeX/CSS/FFmpeg/API/code prompts)
# where US spellings like \color, color=c=0x..., "color" move keys are required.
_TECH_TOKENS_RE = re.compile(
    r"\\(?:page)?color|color=|bg_color|accent_color|text_color|hex_color|"
    r"border_color|fill_color|line_color|\"color\"|'color'|`color`|"
    r"rgb\(|rgba\(|#[0-9a-fA-F]{6}|\\begin\{center\}|\\centering|"
    r"text-align:\s*center|align-items:\s*center|justify-content:\s*center|"
    r"Triangle Centers|Encyclopedia of Triangle Centers|Center for|"
    r"color_scheme|colorscheme|facecolor|edgecolor|color_palette|"
    r"discord\.Color|Color\.|color:|colors:|center_x|center_y|center_freq|"
    r"center_hz|formant_center|center_pan|gray_code|grayscale",
    re.IGNORECASE,
)

# Regexes for markdown/typography checks
_BACKTICK_SPAN_RE = re.compile(r"```[\s\S]*?```|`[^`\n]+`")
_UNBACKTICKED_CMD_RE = re.compile(r"(?<![A-Za-z0-9_/`\"'])\?[a-z][a-z0-9_]{0,24}\b")
_DOUBLE_PUNCT_RE = re.compile(r"(?<!\.)\.\.(?!\.)(?![0-9])|[!?]\.(?!\.)|,\.|:\.")
_ASCII_ELLIPSIS_RE = re.compile(r"(?<!\.)\.\.\.(?!\.)")
_CODE_OR_MATH_SPAN_RE = re.compile(
    r"```[\s\S]*?```|`[^`\n]+`|\$\$[\s\S]*?\$\$|\$[^$\n]+\$"
)

# Opaque Python parameter names leaked into ?help signatures
_OPAQUE_PARAM_RE = re.compile(
    r"[<\[]\s*(?:spec|extra|rest|identifier|action_or_alias|args)(?:\.\.\.|=[^>\]]*)?\s*[>\]]"
)

# Stiff/unnatural ESL-calque phrases in system UI copy
_STIFF_PHRASES: tuple[tuple[str, str], ...] = (
    (
        "that waits for a defence",
        "awkward relative clause ('awaiting your defence' / 'waiting for a defence')",
    ),
    (
        "you already play with capy",
        "non-idiomatic present simple ('already playing with Capy')",
    ),
    ("takes picks here", "awkward calque ('is open for picks here')"),
    ("takes answers here", "awkward calque ('is accepting answers here')"),
    ("waits for you here", "awkward calque ('is waiting for you here')"),
    (
        "is already on in this channel",
        "stiff phrasing ('is already running in this channel')",
    ),
    ("is already on here", "stiff phrasing ('is running here')"),
    ("capy kills of ", "awkward 'of'-genitive"),
    ("in a field of ", "awkward 'a field of N by N' ('a NxN field')"),
    (
        "its row and its place in the row",
        "wordy coordinate instruction ('its row and column')",
    ),
    ("the way to the orange has ", "stiff phrasing ('takes N steps')"),
    ("has no open case in this channel", "check natural phrasing"),
    ("you picked already", "word-order calque ('you already picked')"),
    ("you voted already", "word-order calque ('you already voted')"),
    ("you answered already", "word-order calque ('you already answered')"),
    ("picked a duck already", "word-order calque ('already picked a duck')"),
    (
        "queue of drawings already",
        "word-order calque ('already has a queue of drawings')",
    ),
    ("this friend has no open case", "stiff demonstrative ('has no open case')"),
)

# Controlled lexical ontology drift checks (in system register)
_TERMINOLOGY_DRIFT: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bGuilds\b"), "Use 'Servers' instead of Discord API jargon 'Guilds'"),
    (re.compile(r"\bCommand [Cc]enter\b"), "Use British 'Command Centre'"),
    (re.compile(r"\bFour-in-a-Row\b"), "Standardize game title to 'Four in a Row'"),
    (
        re.compile(r"\bFour in a row\b"),
        "Standardize game title casing to 'Four in a Row'",
    ),
    (
        re.compile(r"\bWould you rather\b"),
        "Standardize game title casing to 'Would You Rather'",
    ),
    (
        re.compile(r"\bcapyslop\b"),
        "Capitalize bot name 'Capyslop' in system register headings/help",
    ),
)

# Passive voice heuristic for system instructions
_PASSIVE_RE = re.compile(
    r"\b(?:is|are|was|were|be|been|being)\s+"
    r"(?:[a-z]+ed|taken|given|shown|chosen|drawn|sent|made|kept|put|set|cut|left|done|read|heard|held|found)\b",
    re.IGNORECASE,
)

# Common imperative starter verbs for help summaries
_IMPERATIVE_VERBS = frozenset(
    {
        "add",
        "answer",
        "ask",
        "browse",
        "build",
        "cancel",
        "change",
        "chat",
        "check",
        "choose",
        "clear",
        "close",
        "configure",
        "count",
        "create",
        "cut",
        "debug",
        "defend",
        "delete",
        "disconnect",
        "display",
        "draw",
        "edit",
        "end",
        "explore",
        "feed",
        "find",
        "flip",
        "generate",
        "get",
        "give",
        "grade",
        "guess",
        "have",
        "help",
        "hold",
        "host",
        "inspect",
        "invite",
        "join",
        "judge",
        "launch",
        "leave",
        "let",
        "list",
        "look",
        "loop",
        "manage",
        "measure",
        "meet",
        "mix",
        "open",
        "paint",
        "pause",
        "permanently",
        "pick",
        "play",
        "pop",
        "post",
        "purge",
        "put",
        "queue",
        "race",
        "raise",
        "read",
        "record",
        "remix",
        "remove",
        "render",
        "replay",
        "reply",
        "reset",
        "restore",
        "resume",
        "review",
        "roll",
        "run",
        "save",
        "scratch",
        "search",
        "send",
        "set",
        "show",
        "shuffle",
        "sing",
        "skip",
        "soft-delete",
        "solve",
        "speak",
        "spin",
        "start",
        "stop",
        "sue",
        "switch",
        "sync",
        "toggle",
        "translate",
        "try",
        "turn",
        "unscramble",
        "update",
        "upgrade",
        "use",
        "view",
        "vote",
        "weigh",
        "write",
    }
)

# Singular-plural mismatch detector on rendered text (e.g. "1 seconds", "1 tries")
_SINGULAR_PLURAL_BUG_RE = re.compile(
    r"(?<![.\d-])\b1\s+"
    r"(?:seconds|minutes|hours|days|tries|steps|flowers|kills|capy kills|"
    r"rounds|players|cards|votes|answers|songs|clips|slices|picks|digs|"
    r"messages|items|results|words|lines|pages|times|pebbles|ducks|geese|gifts)\b",
    re.IGNORECASE,
)
_PLURAL_SINGULAR_BUG_RE = re.compile(
    r"(?<![.\d-])\b(?:0|[2-9]|[1-9]\d+)\s+"
    r"(?:second|minute|hour|day|try|step|flower|kill|capy kill|"
    r"round|player|card|vote|answer|song|clip|slice|pick|dig|"
    r"message|item|result|word|line|page|time|duck|gift)\b(?!\s+(?:left|ago|old|long|tall|wide|high|deep|away|mode|only|max|limit|per|of|for|in|to|at|by|on|or|and|is|are|was|were|game|race|card|box|line|word|song|clip|vote|turn|play|pick|step|try|dig|slice|sheet|pond|maze|flag|seal|sky|sign|bond|aura|case|rule|hint|clue|slot|seat|roll|flip|spin|quip))",
    re.IGNORECASE,
)

# Signature persona lexicon for preservation guard
_PERSONA_LEXICON = frozenset(
    {
        "capy",
        "orange",
        "oranges",
        "hot spring",
        "duck",
        "ducks",
        "goose",
        "geese",
        "melon",
        "watermelon",
        "nap",
        "soup",
        "pond",
        "towel",
        "spoon",
        "puddle",
        "crocodiles",
        "crocodile",
        "paws",
        "paw",
        "grass",
        "lettuce",
        "carrot",
        "stairs",
        "bad knee",
        "slowly",
    }
)


@dataclass
class Issue:
    category: str
    location: str
    detail: str
    sample: str = ""


@dataclass
class Report:
    corpus: dict[str, int] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    scannability: dict[str, float] = field(default_factory=dict)
    persona_fidelity: dict[str, float] = field(default_factory=dict)
    issues: list[Issue] = field(default_factory=list)


def _strip_code_spans(text: str) -> str:
    return _BACKTICK_SPAN_RE.sub(" ", text)


def _strip_code_and_math(text: str) -> str:
    return _CODE_OR_MATH_SPAN_RE.sub(" ", text)


def _mobile_wrapped_lines(text: str, cols: int = MOBILE_VIEWPORT_COLS) -> int:
    total = 0
    for line in text.splitlines():
        vis = len(line.strip())
        total += max(1, math.ceil(vis / cols)) if vis else 1
    return total


def _syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    groups = re.findall(r"[aeiouy]{1,2}", w)
    return max(1, len(groups))


def _flesch_reading_ease(texts: list[str]) -> float:
    total_sents = 0
    total_words = 0
    total_sylls = 0
    for text in texts:
        plain = _strip_code_spans(text)
        plain = re.sub(r"[*_~`>#|]", " ", plain)
        sents = [
            s.strip() for s in re.split(r"[.!?]+(?:\s+|$)|\n+", plain) if s.strip()
        ]
        for s in sents:
            words = re.findall(r"[A-Za-z]+", s)
            if words:
                total_sents += 1
                total_words += len(words)
                total_sylls += sum(_syllables(w) for w in words)
    if total_sents == 0 or total_words == 0:
        return 0.0
    asl = total_words / total_sents
    asw = total_sylls / total_words
    return round(206.835 - 1.015 * asl - 84.6 * asw, 2)


def _sentence_word_counts(text: str) -> list[int]:
    plain = _strip_code_spans(text)
    plain = re.sub(r"[*_~`>#|]", " ", plain)
    sents = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)|\n+", plain) if s.strip()]
    out: list[int] = []
    for s in sents:
        words = re.findall(r"[A-Za-z0-9']+", s)
        if words:
            out.append(len(words))
    return out


def _check_dialect(text: str, location: str, issues: list[Issue]) -> None:
    scrubbed = _TECH_TOKENS_RE.sub(" ", text) if _TECH_TOKENS_RE.search(text) else text
    scrubbed = _strip_code_and_math(scrubbed)
    for us, uk in US_TO_UK:
        if re.search(rf"\b{us}\b", scrubbed, re.IGNORECASE):
            issues.append(
                Issue(
                    category="dialect_mismatch",
                    location=location,
                    detail=f"American spelling '{us}' (canonical UK: '{uk}')",
                    sample=text[:120],
                )
            )


def _check_typography(
    text: str,
    location: str,
    issues: list[Issue],
    *,
    check_unbackticked: bool = True,
    check_ascii_ellipsis: bool = True,
) -> None:
    plain = _strip_code_spans(text)
    if check_unbackticked:
        for m in _UNBACKTICKED_CMD_RE.finditer(plain):
            # Ignore URL query strings like ?v=... or ?client_id=...
            before = plain[max(0, m.start() - 12) : m.start()]
            if "http" in before or "://" in before or "/" in before[-3:]:
                continue
            issues.append(
                Issue(
                    category="unbackticked_command",
                    location=location,
                    detail=f"Unbackticked command token '{m.group(0)}'",
                    sample=text[:120],
                )
            )
    if _DOUBLE_PUNCT_RE.search(plain):
        issues.append(
            Issue(
                category="double_punctuation",
                location=location,
                detail="Double punctuation artifact",
                sample=text[:120],
            )
        )
    if check_ascii_ellipsis:
        no_math = _strip_code_and_math(text)
        if _ASCII_ELLIPSIS_RE.search(no_math):
            issues.append(
                Issue(
                    category="ascii_ellipsis",
                    location=location,
                    detail="ASCII '...' instead of Unicode '…'",
                    sample=text[:120],
                )
            )
    # Check balanced inline backticks (excluding fenced blocks)
    no_fences = re.sub(r"```[\s\S]*?```", "", text)
    if no_fences.count("`") % 2 == 1:
        issues.append(
            Issue(
                category="unbalanced_markdown",
                location=location,
                detail="Unbalanced backtick in rendered output",
                sample=text[:120],
            )
        )


def _check_stiff_and_terminology(
    text: str,
    location: str,
    issues: list[Issue],
    *,
    check_capyslop_case: bool = True,
) -> None:
    low = text.lower()
    for phrase, reason in _STIFF_PHRASES:
        if phrase in low:
            issues.append(
                Issue(
                    category="stiff_phrasing",
                    location=location,
                    detail=f"Stiff/calque phrase '{phrase}': {reason}",
                    sample=text[:120],
                )
            )
    plain = _strip_code_spans(text)
    for pat, msg in _TERMINOLOGY_DRIFT:
        if not check_capyslop_case and pat.pattern == r"\bcapyslop\b":
            continue
        if pat.search(plain):
            issues.append(
                Issue(
                    category="terminology_drift",
                    location=location,
                    detail=msg,
                    sample=text[:120],
                )
            )


def _check_morphology(issues: list[Issue]) -> int:
    """Property-test plural() and boundary-instantiated templates (n=0,1,2,5)."""
    from friendbot import (
        about,
        arcade_text,
        art_text,
        capy_messages,
        game_text,
        message_text,
        party_text,
        quip_text,
        social_messages,
        tabletop_text,
    )

    checked = 0
    # 1. Property-test message_text.plural on tricky English morphology
    morph_cases: tuple[tuple[int, str, str], ...] = (
        (0, "second", "0 seconds"),
        (1, "second", "1 second"),
        (2, "second", "2 seconds"),
        (1, "try", "1 try"),
        (2, "try", "2 tries"),
        (0, "try", "0 tries"),
        (1, "story", "1 story"),
        (2, "story", "2 stories"),
        (1, "match", "1 match"),
        (2, "match", "2 matches"),
        (1, "box", "1 box"),
        (2, "box", "2 boxes"),
        (1, "guess", "1 guess"),
        (2, "guess", "2 guesses"),
        (1, "wish", "1 wish"),
        (2, "wish", "2 wishes"),
        (1, "goose", "1 goose"),
        (2, "goose", "2 geese"),
        (1, "day", "1 day"),
        (2, "day", "2 days"),
        (1, "key", "1 key"),
        (2, "key", "2 keys"),
        (1, "toy", "1 toy"),
        (2, "toy", "2 toys"),
    )
    for n, word, expected in morph_cases:
        checked += 1
        got = message_text.plural(n, word)
        if got != expected:
            issues.append(
                Issue(
                    category="morphology_error",
                    location=f"message_text.plural({n}, {word!r})",
                    detail=f"Expected {expected!r}, got {got!r}",
                )
            )

    # 2. Boundary-instantiate count-bearing formatters for n in (0, 1, 2, 5)
    rendered_samples: list[tuple[str, str]] = []
    for n in (0, 1, 2, 5):
        rendered_samples.extend(
            [
                (f"about.uptime_text({n}d)", about.uptime_text(n * 86400 + n * 3600)),
                (
                    f"capy_messages.capy_faint(n={n})",
                    capy_messages.capy_faint("Alex", n, max(1, n)),
                ),
                (
                    f"capy_messages.dream_reply(n={n})",
                    capy_messages.dream_reply(max(1, n), "capy dreamed."),
                ),
                (
                    f"capy_messages.capy_asleep(n={n})",
                    capy_messages.capy_asleep(max(1, n)),
                ),
                (
                    f"capy_messages.fetch_start(n={n})",
                    capy_messages.fetch_start(max(1, n)),
                ),
                (f"capy_messages.rps_start(n={n})", capy_messages.rps_start(max(1, n))),
                (
                    f"capy_messages.riddle_start(n={n})",
                    capy_messages.riddle_start("Why?", max(1, n)),
                ),
                (
                    f"capy_messages.scramble_start(n={n})",
                    capy_messages.scramble_start("ycap", max(1, n)),
                ),
                (
                    f"capy_messages.guess_start(tries={n})",
                    capy_messages.guess_start(20, max(1, n)),
                ),
                (
                    f"capy_messages.killer_item(kills={n})",
                    capy_messages.killer_item(1, "Alex", n),
                ),
                (
                    f"social_messages.court_open(min={n})",
                    social_messages.court_open("Bob", "Alex", "stole soup", max(1, n)),
                ),
                (
                    f"social_messages.defence_text(sec={n})",
                    social_messages.defence_text("Bob", "it was cold", max(1, n)),
                ),
                (
                    f"social_messages.museum_board(size={n})",
                    social_messages.museum_board([], max(1, n)),
                ),
                (
                    f"arcade_text.pond_text(geese={n})",
                    arcade_text.pond_text(["🟦🟦"], max(1, n)),
                ),
                (
                    f"arcade_text.ducks_open(sec={n})",
                    arcade_text.ducks_open(["Gerald", "Soup"], max(1, n)),
                ),
                (
                    f"arcade_text.scratch_text(lines={n})",
                    arcade_text.scratch_text(["🍊🍊🍊"], n),
                ),
                (
                    f"party_text.wyr_open(sec={n})",
                    party_text.wyr_open(("soup", "bread"), max(1, n)),
                ),
                (f"party_text.wyr_voted(cnt={n})", party_text.wyr_voted("Alex", n)),
                (
                    f"party_text.splash_open(sec={n})",
                    party_text.splash_open("Alex", "Bob", max(1, n)),
                ),
                (f"game_text.cups_start(sec={n})", game_text.cups_start(3, max(1, n))),
                (
                    f"game_text.highlow_start(sec={n})",
                    game_text.highlow_start(5, 10, max(1, n)),
                ),
                (
                    f"game_text.count_start(sec={n})",
                    game_text.count_start("🦆🐸", max(1, n)),
                ),
                (f"game_text.count_end(ducks={n})", game_text.count_end(n, won=True)),
                (
                    f"game_text.code_start(tries={n})",
                    game_text.code_start(3, 6, max(1, n), max(1, n)),
                ),
                (f"game_text.code_hint(tries={n})", game_text.code_hint(1, 1, 3, n)),
                (
                    f"game_text.odd_start(sec={n})",
                    game_text.odd_start(["🍊🍊"], max(1, n)),
                ),
                (
                    f"game_text.sum_start(have={n})",
                    game_text.sum_start(
                        (max(1, n), 2, 1), "orange", "A duck", max(1, n)
                    ),
                ),
                (
                    f"game_text.next_start(sec={n})",
                    game_text.next_start([2, 4, 6], max(1, n)),
                ),
                (
                    f"game_text.dig_start(tries={n})",
                    game_text.dig_start(4, max(1, n), max(1, n)),
                ),
                (
                    f"game_text.dig_hint(away={n})",
                    game_text.dig_hint(max(1, n), max(1, n)),
                ),
                (
                    f"game_text.fruits_start(sec={n})",
                    game_text.fruits_start(("🍊", "🍉"), (4, 7), max(1, n)),
                ),
                (
                    f"game_text.mirror_start(sec={n})",
                    game_text.mirror_start("melon", max(1, n)),
                ),
                (
                    f"tabletop_text.nibble_win(left={n})",
                    tabletop_text.nibble_win("Alex", "melon", max(1, n)),
                ),
                (
                    f"art_text.maze_text(steps={n})",
                    art_text.maze_text("warm soup", max(1, n), solved=True),
                ),
                (
                    f"art_text.flowers_text(cnt={n})",
                    art_text.flowers_text("Alex", "Bob", max(1, n), "k"),
                ),
                (
                    f"quip_text.quip_open(sec={n})",
                    quip_text.quip_open("A bad name:", max(1, n)),
                ),
                (
                    f"quip_text.quip_joined(cnt={n})",
                    quip_text.quip_joined("Alex", max(1, n)),
                ),
                (
                    f"quip_text.quip_ballot(sec={n})",
                    quip_text.quip_ballot("A bad name:", ["soup"], max(1, n)),
                ),
                (
                    f"quip_text.quip_voted(cnt={n})",
                    quip_text.quip_voted("Alex", max(1, n)),
                ),
                (
                    f"quip_text.quip_row(votes={n})",
                    quip_text.quip_row(0, "soup", "Alex", n, won=True),
                ),
            ]
        )

    for loc, rendered in rendered_samples:
        checked += 1
        m = _SINGULAR_PLURAL_BUG_RE.search(rendered)
        if m:
            issues.append(
                Issue(
                    category="morphology_error",
                    location=loc,
                    detail=f"Singular count with plural noun: {m.group(0)!r}",
                    sample=rendered[:120],
                )
            )
        m2 = _PLURAL_SINGULAR_BUG_RE.search(rendered)
        if m2:
            issues.append(
                Issue(
                    category="morphology_error",
                    location=loc,
                    detail=f"Plural count with singular noun: {m2.group(0)!r}",
                    sample=rendered[:120],
                )
            )
    return checked


def _check_static_text_modules(issues: list[Issue]) -> tuple[int, dict[str, float]]:
    """Audit system constants and verify persona-register preservation."""
    from friendbot import (
        arcade_text,
        art_text,
        capy_messages,
        execute_text,
        fortune_text,
        game_text,
        hanabi_text,
        hub,
        menus,
        message_text,
        party_text,
        quip_text,
        review_text,
        social_messages,
        tabletop_text,
    )

    system_strings: list[tuple[str, str]] = [
        ("message_text.PICK_OTHER", message_text.PICK_OTHER),
        ("message_text.COURT_OTHER", message_text.COURT_OTHER),
        ("message_text.NO_DEFENDER_CASE", message_text.NO_DEFENDER_CASE),
        ("message_text.NO_DEFENCE", message_text.NO_DEFENCE),
        ("message_text.NO_JURY_CASE", message_text.NO_JURY_CASE),
        ("message_text.JURY_USAGE", message_text.JURY_USAGE),
        ("message_text.JURY_PARTY", message_text.JURY_PARTY),
        ("message_text.JURY_VOTED", message_text.JURY_VOTED),
        ("message_text.ASLEEP_JUDGE", message_text.ASLEEP_JUDGE),
        ("message_text.SPEECH_BUSY", message_text.SPEECH_BUSY),
        ("message_text.SPEECH_PERMISSION", message_text.SPEECH_PERMISSION),
        ("message_text.SPEECH_FAILED", message_text.SPEECH_FAILED),
        ("message_text.AWARD_REMOVED", message_text.AWARD_REMOVED),
        ("message_text.AWARD_MISSING", message_text.AWARD_MISSING),
        ("message_text.NOT_OWNER", message_text.NOT_OWNER),
        ("message_text.GUILD_ONLY", message_text.GUILD_ONLY),
        ("message_text.BAD_ARGUMENT", message_text.BAD_ARGUMENT),
        ("message_text.UNREADABLE", message_text.UNREADABLE),
        ("message_text.COMMAND_FAILED", message_text.COMMAND_FAILED),
        ("message_text.CAPY_GIFT_USAGE", message_text.CAPY_GIFT_USAGE),
        ("message_text.CAPY_PLAY_BUSY", message_text.CAPY_PLAY_BUSY),
        ("message_text.AURA_USAGE", message_text.AURA_USAGE),
        ("message_text.MUSEUM_EMPTY", message_text.MUSEUM_EMPTY),
        ("message_text.ABOUT_HEAD", message_text.ABOUT_HEAD),
        ("message_text.BOT_DESCRIPTION", message_text.BOT_DESCRIPTION),
        ("message_text.DRAW_USAGE", message_text.DRAW_USAGE),
        ("message_text.DRAW_BUSY", message_text.DRAW_BUSY),
        ("message_text.DRAW_DOWN", message_text.DRAW_DOWN),
        ("arcade_text.POND_FOOTER", arcade_text.POND_FOOTER),
        ("arcade_text.SCRATCH_FOOTER", arcade_text.SCRATCH_FOOTER),
        ("arcade_text.POP_FOOTER", arcade_text.POP_FOOTER),
        ("arcade_text.DUCKS_BUSY", arcade_text.DUCKS_BUSY),
        ("arcade_text.DUCKS_NONE", arcade_text.DUCKS_NONE),
        ("arcade_text.DUCKS_PICKED", arcade_text.DUCKS_PICKED),
        ("arcade_text.DUCKS_NO_GO", arcade_text.DUCKS_NO_GO),
        ("arcade_text.DUCKS_NO_CANCEL", arcade_text.DUCKS_NO_CANCEL),
        ("arcade_text.ducks_invalid", arcade_text.ducks_invalid(5)),
        ("party_text.WYR_BUSY", party_text.WYR_BUSY),
        ("party_text.WYR_NONE", party_text.WYR_NONE),
        ("party_text.WYR_VOTED", party_text.WYR_VOTED),
        ("party_text.WYR_NO_GO", party_text.WYR_NO_GO),
        ("party_text.WYR_NO_CANCEL", party_text.WYR_NO_CANCEL),
        ("party_text.WYR_USAGE", party_text.WYR_USAGE),
        ("party_text.SPLASH_USAGE", party_text.SPLASH_USAGE),
        ("party_text.SPLASH_BUSY", party_text.SPLASH_BUSY),
        ("party_text.SPLASH_NONE", party_text.SPLASH_NONE),
        ("party_text.SPLASH_ALREADY_READY", party_text.SPLASH_ALREADY_READY),
        ("party_text.SPLASH_WAIT", party_text.SPLASH_WAIT),
        ("party_text.ROLL_USAGE", party_text.ROLL_USAGE),
        ("party_text.CHOOSE_USAGE", party_text.CHOOSE_USAGE),
        ("game_text.GAME_CANCELLED", game_text.GAME_CANCELLED),
        ("game_text.GAME_IGNORED_COMMAND", game_text.GAME_IGNORED_COMMAND),
        ("game_text.odd_start", game_text.odd_start(["🍊🍊"], 20)),
        ("game_text.dig_start", game_text.dig_start(4, 5, 20)),
        ("tabletop_text.FOUR_USAGE", tabletop_text.FOUR_USAGE),
        ("tabletop_text.FOUR_BUSY", tabletop_text.FOUR_BUSY),
        ("tabletop_text.FOUR_NONE", tabletop_text.FOUR_NONE),
        ("tabletop_text.FOUR_WAIT", tabletop_text.FOUR_WAIT),
        ("tabletop_text.FOUR_FULL", tabletop_text.FOUR_FULL),
        ("tabletop_text.NIBBLE_BUSY", tabletop_text.NIBBLE_BUSY),
        ("tabletop_text.NIBBLE_HELP", tabletop_text.NIBBLE_HELP),
        (
            "tabletop_text.four_text",
            tabletop_text.four_text(("Alex", "Bob"), ["1️⃣2️⃣"], "Pick"),
        ),
        ("quip_text.QUIP_BUSY", quip_text.QUIP_BUSY),
        ("quip_text.QUIP_NONE", quip_text.QUIP_NONE),
        ("quip_text.QUIP_NO_VOTE", quip_text.QUIP_NO_VOTE),
        ("quip_text.QUIP_ANSWERED", quip_text.QUIP_ANSWERED),
        ("quip_text.QUIP_FULL", quip_text.QUIP_FULL),
        ("quip_text.QUIP_OWN", quip_text.QUIP_OWN),
        ("quip_text.QUIP_VOTED", quip_text.QUIP_VOTED),
        ("quip_text.QUIP_EMPTY", quip_text.QUIP_EMPTY),
        ("quip_text.QUIP_NO_GO", quip_text.QUIP_NO_GO),
        ("quip_text.QUIP_NO_VOTE_GO", quip_text.QUIP_NO_VOTE_GO),
        ("quip_text.QUIP_NO_CANCEL", quip_text.QUIP_NO_CANCEL),
        ("quip_text.QUIP_USAGE", quip_text.QUIP_USAGE),
        ("review_text.USAGE", review_text.USAGE),
        ("fortune_text.ORACLE_USAGE", fortune_text.ORACLE_USAGE),
        ("fortune_text.HOROSCOPE_USAGE", fortune_text.HOROSCOPE_USAGE),
        ("fortune_text.BOND_USAGE", fortune_text.BOND_USAGE),
        ("art_text.ART_BUSY", art_text.ART_BUSY),
        ("art_text.maze_text", art_text.maze_text("warm soup", 12, solved=True)),
        ("hanabi_text.USAGE", hanabi_text.USAGE),
        ("hanabi_text.BUSY", hanabi_text.BUSY),
        ("hanabi_text.NONE", hanabi_text.NONE),
        ("hanabi_text.STALE_MENU", hanabi_text.STALE_MENU),
        ("capy_messages.capy_faint", capy_messages.capy_faint("Alex", 2, 30)),
        (
            "social_messages.court_open",
            social_messages.court_open("Bob", "Alex", "ate my soup", 2),
        ),
        (
            "social_messages.about_text",
            social_messages.about_text(
                [("Owner", "capyblud"), ("Servers", "2")], "https://example.com"
            ),
        ),
        ("party_text.wyr_open", party_text.wyr_open(("soup", "bread"), 30)),
        ("party_text.wyr_results", party_text.wyr_results(["A"], 0, "capy picked.")),
    ]

    # Add all quip prompts (check dialect consistency in prompts!)
    for idx, prompt in enumerate(quip_text.QUIP_PROMPTS):
        _check_dialect(prompt, f"quip_text.QUIP_PROMPTS[{idx}]", issues)

    # Check hub menu card pages and actions
    card = hub.menu_card(
        voice_label="Heart · warm female",
        filter_name="",
        super_allowed=True,
        super_on=True,
    )
    for idx, page in enumerate(card.pages):
        system_strings.append((f"hub.menu_card.pages[{idx}]", page))
        if len(page) > DISCORD_PAGE_LIMIT:
            issues.append(
                Issue(
                    category="api_cap_overflow",
                    location=f"hub.menu_card.pages[{idx}]",
                    detail=f"Page length {len(page)} exceeds {DISCORD_PAGE_LIMIT}",
                )
            )
    for idx, topic in enumerate(card.topics):
        system_strings.append((f"hub.menu_card.topics[{idx}]", topic))
        if len(topic) > DISCORD_OPTION_LIMIT:
            issues.append(
                Issue(
                    category="api_cap_overflow",
                    location=f"hub.menu_card.topics[{idx}]",
                    detail=f"Topic label {len(topic)} > {DISCORD_OPTION_LIMIT}",
                )
            )
    for row_idx, row in enumerate(card.page_actions):
        for act in row:
            if len(act.label) > DISCORD_BUTTON_LIMIT:
                issues.append(
                    Issue(
                        category="api_cap_overflow",
                        location=f"hub.menu_card.page_actions[{row_idx}]",
                        detail=f"Button '{act.label}' > {DISCORD_BUTTON_LIMIT}",
                    )
                )
            for f in act.fields:
                if len(f.label) > DISCORD_MODAL_LABEL_LIMIT:
                    issues.append(
                        Issue(
                            category="api_cap_overflow",
                            location=f"hub.menu_card.field[{f.label}]",
                            detail=(
                                f"Modal label {len(f.label)} > "
                                f"{DISCORD_MODAL_LABEL_LIMIT}"
                            ),
                        )
                    )

    # Check all menus.py Action / Field objects
    from friendbot import ui

    for attr_name in dir(menus):
        val = getattr(menus, attr_name)
        actions_to_check: list[tuple[str, ui.Action]] = []
        if isinstance(val, ui.Action):
            actions_to_check.append((f"menus.{attr_name}", val))
        elif isinstance(val, tuple) and val and isinstance(val[0], ui.Action):
            for i, item in enumerate(val):
                if isinstance(item, ui.Action):
                    actions_to_check.append((f"menus.{attr_name}[{i}]", item))
        for loc, act in actions_to_check:
            system_strings.append((loc, act.label))
            if len(act.label) > DISCORD_BUTTON_LIMIT:
                issues.append(
                    Issue(
                        category="api_cap_overflow",
                        location=loc,
                        detail=f"Action '{act.label}' > {DISCORD_BUTTON_LIMIT}",
                    )
                )
            for f in act.fields:
                if len(f.label) > DISCORD_MODAL_LABEL_LIMIT:
                    issues.append(
                        Issue(
                            category="api_cap_overflow",
                            location=f"{loc}.field({f.label})",
                            detail=(
                                f"Field label {len(f.label)} > "
                                f"{DISCORD_MODAL_LABEL_LIMIT}"
                            ),
                        )
                    )
                if len(f.hint) > DISCORD_OPTION_LIMIT:
                    issues.append(
                        Issue(
                            category="api_cap_overflow",
                            location=f"{loc}.hint({f.label})",
                            detail=f"Field hint {len(f.hint)} > {DISCORD_OPTION_LIMIT}",
                        )
                    )

    # Evaluate system strings
    for loc, text in system_strings:
        _check_dialect(text, loc, issues)
        _check_typography(text, loc, issues)
        _check_stiff_and_terminology(text, loc, issues)

    # Check pragmatic dead-end errors (must give concrete cause OR repair syntax)
    error_repair_checks = [
        ("message_text.UNREADABLE", message_text.UNREADABLE),
        ("message_text.COMMAND_FAILED", message_text.COMMAND_FAILED),
        ("message_text.BAD_ARGUMENT", message_text.BAD_ARGUMENT),
    ]
    repair_markers = re.compile(
        r"`\?|`\/|try |use |check |run |example|type |pick |mention ", re.I
    )
    for loc, text in error_repair_checks:
        if not repair_markers.search(text):
            issues.append(
                Issue(
                    category="dead_end_error",
                    location=loc,
                    detail="Error lacks concrete recovery action or ?help pointer",
                    sample=text,
                )
            )

    # Persona register preservation audit (MUST NOT be flattened!)
    persona_lines: list[str] = [
        *message_text.JUDGE_ASLEEP,
        *message_text.LAST_WORDS,
        *message_text.DREAM_LINES,
        *message_text.AURA_LINES,
        *message_text.DRAW_BLOCKED,
        *arcade_text.DUCK_LINES,
        *party_text.WYR_LINES,
        *party_text.CHOOSE_LINES,
        *quip_text.JUDGE_LINES,
        *quip_text.QUIP_LINES,
        *art_text.ART_LINES,
        *art_text.SEAL_LINES,
        *art_text.SKY_LINES,
        *art_text.MAZE_LINES,
        *art_text.FLOWER_LINES,
        *fortune_text.ADVICE,
        *fortune_text.ORACLE,
        *review_text.GOOD_FALLBACK_WHY,
        *review_text.BAD_FALLBACK_WHY,
        *review_text.FALLBACK_BETTER_WHY,
    ]
    lowercase_count = sum(
        1
        for line in persona_lines
        if line == line.lower() or line.startswith("i ") or line[0].islower()
    )
    lexicon_hits = sum(
        1
        for line in persona_lines
        if any(tok in line.lower() for tok in _PERSONA_LEXICON)
    )
    sent_lens = [w for line in persona_lines for w in _sentence_word_counts(line)]
    persona_metrics = {
        "persona_line_count": float(len(persona_lines)),
        "lowercase_cadence_ratio": round(
            lowercase_count / max(1, len(persona_lines)), 4
        ),
        "signature_lexicon_ratio": round(lexicon_hits / max(1, len(persona_lines)), 4),
        "mean_words_per_sentence": round(sum(sent_lens) / max(1, len(sent_lens)), 2),
    }
    # Check dialect in persona lines & execute_text (persona uses British English too)
    for idx, line in enumerate(persona_lines):
        _check_dialect(line, f"persona_lines[{idx}]", issues)
    for idx, line in enumerate(
        (*execute_text.VERDICTS, *execute_text.METHODS, *execute_text.AFTERMATH)
    ):
        _check_dialect(line, f"execute_text[{idx}]", issues)

    return len(system_strings), persona_metrics


def _scan_cog_sources_for_ui_issues(issues: list[Issue]) -> int:
    """AST scan of user-facing strings in cogs for dialect/ellipsis/jargon issues."""
    scanned = 0
    ui_files = sorted((ROOT / "friendbot").glob("*.py"))
    skip_files = {
        "conlangs.py",
        "math_engine.py",
        "math_themes.py",
        "karaoke_video.py",
        "karaoke_stage.py",
        "search_ref_seed.py",
        "search_refs.py",
        "search_sources.py",
        "search_math.py",
        "search_cas.py",
        "image_prompts.py",
        "personas.py",
        "continuity.py",
        "hanabi_engine.py",
        "wordle_engine.py",
        "adventure_art.py",
        "adventure_story.py",
        "parody.py",
        "parody_studio.py",
        "fast.py",
        "karaoke_dsp.py",
        "karaoke_ir.py",
        "karaoke_phonetics.py",
        "autotune.py",
        "voice_filters.py",
        "voice_mixer.py",
        "kokoro.py",
        "kokoro_audio.py",
        "sfx.py",
        "canvas.py",
        "art_faces.py",
        "art_flags.py",
        "art_gallery.py",
        "art_gifts.py",
        "art_marks.py",
        "art_palettes.py",
        "art_scenes.py",
        "art_sky.py",
        "art_styles.py",
    }
    for path in ui_files:
        if path.name in skip_files:
            continue
        src = path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src, filename=str(path))
        # Identify docstrings so we skip them
        docstring_nodes: set[int] = set()
        for node in ast.walk(tree):
            if (
                isinstance(
                    node,
                    (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef),
                )
                and node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                docstring_nodes.add(id(node.body[0].value))

        # Check UI label/placeholder/title literals & about.py rows
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = (
                    node.func.attr
                    if isinstance(node.func, ast.Attribute)
                    else (node.func.id if isinstance(node.func, ast.Name) else "")
                )
                if fn in ("Button", "Select", "SelectOption", "TextInput", "Modal"):
                    for kw in node.keywords:
                        if (
                            kw.arg in ("label", "placeholder", "title", "description")
                            and isinstance(kw.value, ast.Constant)
                            and isinstance(kw.value.value, str)
                        ):
                            val = kw.value.value
                            scanned += 1
                            loc = f"{path.name}:{node.lineno}:{fn}.{kw.arg}"
                            _check_dialect(val, loc, issues)
                            _check_typography(
                                val, loc, issues, check_unbackticked=False
                            )
                            limit = (
                                DISCORD_MODAL_LABEL_LIMIT
                                if fn in ("Modal", "TextInput")
                                and kw.arg in ("title", "label")
                                else (
                                    DISCORD_BUTTON_LIMIT
                                    if fn == "Button" and kw.arg == "label"
                                    else DISCORD_OPTION_LIMIT
                                )
                            )
                            if len(val) > limit:
                                issues.append(
                                    Issue(
                                        category="api_cap_overflow",
                                        location=loc,
                                        detail=f"Length {len(val)} > cap {limit}",
                                        sample=val[:80],
                                    )
                                )
        # Check about.py literal table labels for "Guilds"
        if path.name == "about.py" and '("Guilds",' in src:
            issues.append(
                Issue(
                    category="terminology_drift",
                    location="about.py",
                    detail="Use 'Servers' instead of Discord API jargon 'Guilds'",
                    sample='("Guilds", ...)',
                )
            )
    return scanned


async def _audit_live_bot(report: Report) -> None:
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        tmp_name = tmp.name
    prev_db = os.environ.get("DISCORD_BOT_DB")
    os.environ["DISCORD_BOT_DB"] = tmp_name
    try:
        from friendbot import help as help_mod
        from friendbot.app import build_bot

        bot = build_bot()
        await bot.setup_hook()
        try:
            top_cmds = sorted(bot.commands, key=lambda c: c.name)
            all_cmds = sorted(bot.walk_commands(), key=lambda c: c.qualified_name)
            slash_cmds = list(bot.tree.walk_commands())
            help_card = help_mod.help_card(top_cmds, bot.description)

            report.corpus["prefix_top_commands"] = len(top_cmds)
            report.corpus["prefix_all_commands"] = len(all_cmds)
            report.corpus["slash_commands"] = len(slash_cmds)
            report.corpus["help_pages"] = len(help_card.pages)

            summary_lens: list[int] = []
            imperative_hits = 0
            all_help_sents: list[int] = []
            passive_hits = 0

            # 1. Audit prefix command summaries, signatures, and help texts
            for cmd in top_cmds:
                s = help_mod.summary(cmd)
                summary_lens.append(len(s))
                first_word = re.findall(r"[A-Za-z-]+", s)
                if first_word and first_word[0].lower() in _IMPERATIVE_VERBS:
                    imperative_hits += 1
                loc = f"help.summary(?{cmd.name})"
                _check_dialect(s, loc, report.issues)
                _check_typography(s, loc, report.issues)
                _check_stiff_and_terminology(s, loc, report.issues)
                if len(s) > 100:
                    report.issues.append(
                        Issue(
                            category="long_summary",
                            location=loc,
                            detail=f"Summary is {len(s)} chars (target <= 100)",
                            sample=s[:120],
                        )
                    )
                if s and not s[0].isupper():
                    report.issues.append(
                        Issue(
                            category="case_error",
                            location=loc,
                            detail="Help summary must start with uppercase",
                            sample=s[:120],
                        )
                    )

            for cmd in all_cmds:
                sig = f"?{cmd.qualified_name} {cmd.signature}".rstrip()
                loc = f"command(?{cmd.qualified_name})"
                if _OPAQUE_PARAM_RE.search(sig):
                    report.issues.append(
                        Issue(
                            category="opaque_signature",
                            location=loc,
                            detail=f"Opaque Python parameter in signature: {sig}",
                            sample=sig,
                        )
                    )
                help_txt = (cmd.help or "").strip()
                if not help_txt:
                    report.issues.append(
                        Issue(
                            category="missing_help",
                            location=loc,
                            detail="Command has empty help text",
                        )
                    )
                else:
                    _check_dialect(help_txt, loc, report.issues)
                    _check_typography(help_txt, loc, report.issues)
                    _check_stiff_and_terminology(help_txt, loc, report.issues)
                    all_help_sents.extend(_sentence_word_counts(help_txt))
                    passive_hits += len(
                        _PASSIVE_RE.findall(_strip_code_spans(help_txt))
                    )
                    if "•" in help_txt and "\n- " in help_txt:
                        report.issues.append(
                            Issue(
                                category="bullet_inconsistency",
                                location=loc,
                                detail="Mixes '•' and '-' bullets in help text",
                                sample=help_txt[:120],
                            )
                        )

            # 2. Audit rendered help pages (API cap headroom & mobile viewport)
            page_lens: list[int] = []
            max_line_len = 0
            mobile_lines_per_page: list[int] = []
            for topic, page in zip(help_card.topics, help_card.pages, strict=False):
                page_lens.append(len(page))
                mobile_lines_per_page.append(_mobile_wrapped_lines(page))
                for line in page.splitlines():
                    max_line_len = max(max_line_len, len(line))
                if len(page) > DISCORD_PAGE_LIMIT:
                    report.issues.append(
                        Issue(
                            category="api_cap_overflow",
                            location=f"help_page({topic})",
                            detail=f"Page {len(page)} > {DISCORD_PAGE_LIMIT}",
                        )
                    )
                if "(" in topic and "/" in topic and len(page) < 400:
                    report.issues.append(
                        Issue(
                            category="orphan_help_page",
                            location=f"help_page({topic})",
                            detail=f"Split page has only {len(page)} chars (orphan)",
                        )
                    )
                if len(topic) > DISCORD_OPTION_LIMIT:
                    report.issues.append(
                        Issue(
                            category="api_cap_overflow",
                            location=f"help_topic({topic})",
                            detail=f"Topic {len(topic)} > {DISCORD_OPTION_LIMIT}",
                        )
                    )

            # 3. Audit all slash commands & parameters
            param_count = 0
            slash_imperative_hits = 0
            for sc in slash_cmds:
                desc = getattr(sc, "description", "") or ""
                loc = f"slash(/{sc.qualified_name})"
                s_first = re.findall(r"[A-Za-z-]+", desc)
                if s_first and s_first[0].lower() in _IMPERATIVE_VERBS:
                    slash_imperative_hits += 1
                if len(desc) > DISCORD_SLASH_DESC_LIMIT:
                    report.issues.append(
                        Issue(
                            category="api_cap_overflow",
                            location=loc,
                            detail=(
                                f"Slash desc {len(desc)} > {DISCORD_SLASH_DESC_LIMIT}"
                            ),
                            sample=desc,
                        )
                    )
                if desc and desc[-1] not in ".!?":
                    report.issues.append(
                        Issue(
                            category="slash_punctuation",
                            location=loc,
                            detail="Slash description missing terminal punctuation",
                            sample=desc,
                        )
                    )
                _check_dialect(desc, loc, report.issues)
                _check_typography(desc, loc, report.issues, check_unbackticked=False)
                _check_stiff_and_terminology(desc, loc, report.issues)
                for param in getattr(sc, "parameters", []):
                    param_count += 1
                    pdesc = param.description or ""
                    ploc = f"slash(/{sc.qualified_name} {param.name})"
                    if len(pdesc) > DISCORD_SLASH_DESC_LIMIT:
                        report.issues.append(
                            Issue(
                                category="api_cap_overflow",
                                location=ploc,
                                detail=(
                                    f"Param desc {len(pdesc)} > "
                                    f"{DISCORD_SLASH_DESC_LIMIT}"
                                ),
                                sample=pdesc,
                            )
                        )
                    _check_dialect(pdesc, ploc, report.issues)
                    _check_typography(
                        pdesc, ploc, report.issues, check_unbackticked=False
                    )
            report.corpus["slash_parameters"] = param_count

            sorted_sums = sorted(summary_lens)
            p95_idx = min(len(sorted_sums) - 1, int(0.95 * len(sorted_sums)))
            report.scannability = {
                "summary_mean_chars": round(
                    sum(summary_lens) / max(1, len(summary_lens)), 1
                ),
                "summary_p95_chars": float(sorted_sums[p95_idx])
                if sorted_sums
                else 0.0,
                "summary_max_chars": float(max(summary_lens, default=0)),
                "imperative_summary_ratio": round(
                    imperative_hits / max(1, len(top_cmds)), 4
                ),
                "slash_imperative_ratio": round(
                    slash_imperative_hits / max(1, len(slash_cmds)), 4
                ),
                "help_flesch_reading_ease": _flesch_reading_ease(
                    [(c.help or "") for c in all_cmds]
                ),
                "help_mean_words_per_sentence": round(
                    sum(all_help_sents) / max(1, len(all_help_sents)), 2
                ),
                "help_passive_constructions": float(passive_hits),
                "help_peak_page_chars": float(max(page_lens, default=0)),
                "help_peak_page_fill_ratio": round(
                    max(page_lens, default=0) / DISCORD_PAGE_LIMIT, 4
                ),
                "help_max_line_chars": float(max_line_len),
                "help_mean_mobile_lines_per_page": round(
                    sum(mobile_lines_per_page) / max(1, len(mobile_lines_per_page)), 1
                ),
            }
        finally:
            await bot.close()
    finally:
        if prev_db is None:
            os.environ.pop("DISCORD_BOT_DB", None)
        else:
            os.environ["DISCORD_BOT_DB"] = prev_db
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def run_benchmark() -> Report:
    report = Report()
    asyncio.run(_audit_live_bot(report))
    report.corpus["morphology_cases_checked"] = _check_morphology(report.issues)
    sys_count, persona_metrics = _check_static_text_modules(report.issues)
    report.corpus["system_templates_checked"] = sys_count
    report.corpus["cog_ui_controls_checked"] = _scan_cog_sources_for_ui_issues(
        report.issues
    )
    report.persona_fidelity = persona_metrics

    by_cat: dict[str, int] = {}
    for iss in report.issues:
        by_cat[iss.category] = by_cat.get(iss.category, 0) + 1
    report.counts = dict(sorted(by_cat.items()))
    report.counts["TOTAL_DEFECTS"] = len(report.issues)
    return report


def _print_human(report: Report, *, verbose: bool = False) -> None:
    print("=== Capyslop Computational-Linguistics Benchmark ===")
    print("\n[Corpus Coverage]")
    for k, v in report.corpus.items():
        print(f"  {k:32s}: {v}")
    print("\n[Objective Linguistic Defect Counts]")
    for k, v in report.counts.items():
        print(f"  {k:32s}: {v}")
    print("\n[Syntactic & Mobile-Viewport Scannability]")
    for k, v in report.scannability.items():
        print(f"  {k:32s}: {v}")
    print("\n[Persona Register Preservation Guard]")
    for k, v in report.persona_fidelity.items():
        print(f"  {k:32s}: {v}")
    if verbose and report.issues:
        print("\n[Detailed Issues]")
        for iss in report.issues:
            samp = f" | {iss.sample!r}" if iss.sample else ""
            print(f"  [{iss.category}] {iss.location}: {iss.detail}{samp}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark Capyslop textual readability"
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Print every issue"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if any objective linguistic defect or persona guard fails",
    )
    args = parser.parse_args()

    report = run_benchmark()
    if args.json:
        payload: dict[str, Any] = {
            "corpus": report.corpus,
            "counts": report.counts,
            "scannability": report.scannability,
            "persona_fidelity": report.persona_fidelity,
            "issues": [asdict(i) for i in report.issues],
        }
        print(json.dumps(payload, indent=2))
    else:
        _print_human(report, verbose=args.verbose)

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if summary_path:
        sc = report.scannability
        pf = report.persona_fidelity
        md = [
            "### Linguistic Readability Gate",
            f"- **Objective defects:** `{report.counts.get('TOTAL_DEFECTS', 0)}`",
            (
                "- **Help summaries:** "
                f"mean `{sc.get('summary_mean_chars', 0)}` chars, "
                f"max `{sc.get('summary_max_chars', 0)}` chars, "
                f"imperative `{sc.get('imperative_summary_ratio', 0) * 100:.0f}%` "
                f"(slash `{sc.get('slash_imperative_ratio', 0) * 100:.0f}%`)"
            ),
            (
                "- **Readability & layout:** "
                f"Flesch `{sc.get('help_flesch_reading_ease', 0)}`, "
                f"max line `{sc.get('help_max_line_chars', 0)}` chars, "
                f"peak page `{sc.get('help_peak_page_chars', 0)}/3500`"
            ),
            (
                "- **Persona guard:** "
                f"lowercase `{pf.get('lowercase_cadence_ratio', 0) * 100:.0f}%`, "
                f"lexicon `{pf.get('signature_lexicon_ratio', 0) * 100:.1f}%`, "
                f"`{pf.get('mean_words_per_sentence', 0)}` words/sent"
            ),
            "",
        ]
        try:
            with Path(summary_path).open("a", encoding="utf-8") as fh:
                fh.write("\n".join(md))
        except OSError:
            pass

    if args.check:
        failed = False
        if report.counts.get("TOTAL_DEFECTS", 0) > 0:
            failed = True
        if report.persona_fidelity.get("lowercase_cadence_ratio", 0.0) < 0.90:
            failed = True
        if report.persona_fidelity.get("signature_lexicon_ratio", 0.0) < 0.70:
            failed = True
        if report.scannability.get("imperative_summary_ratio", 0.0) < 0.95:
            failed = True
        return 1 if failed else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
