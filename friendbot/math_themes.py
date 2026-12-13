"""Calibrated programming & editorial colour themes and OpenType math/text fonts."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

STYLE_VERSION = "v3"
MAX_RENDER_INPUT_LEN = 65_536


@dataclass(frozen=True, slots=True)
class MathTheme:
    key: str
    name: str
    group: str  # "Programming" | "Editorial"
    is_dark: bool
    bg: str
    border: str
    ink: str
    muted: str
    accent: str
    default_math_font: str = "stix"
    default_text_font: str = "inter"


@dataclass(frozen=True, slots=True)
class FontChoice:
    key: str
    label: str
    typst_family: str
    note: str
    xelatex_family: str = ""

    @property
    def latex_family(self) -> str:
        return self.xelatex_family or self.typst_family


@dataclass(frozen=True, slots=True)
class MathStyle:
    theme: MathTheme
    math_font: FontChoice
    text_font: FontChoice


# ── Verified Offline OpenType Font Catalog (bundled via Nix flake) ───────

MATH_FONTS: dict[str, FontChoice] = {
    "stix": FontChoice(
        "stix",
        "STIX Two Math",
        "STIX Two Math",
        "Journal publishing standard; sturdy stems on dark screens",
    ),
    "newcm": FontChoice(
        "newcm",
        "New Computer Modern Math",
        "New Computer Modern Math",
        "Classic Knuth/LaTeX look with optical book weight",
        xelatex_family="NewComputerModern Math",
    ),
    "libertinus": FontChoice(
        "libertinus",
        "Libertinus Math",
        "Libertinus Math",
        "Warm humanist serif math; refined textbook feel",
    ),
    "fira": FontChoice(
        "fira",
        "Fira Math",
        "Fira Math",
        "Clean geometric sans-serif math; great on dark code themes",
    ),
    "plex": FontChoice(
        "plex",
        "IBM Plex Math",
        "IBM Plex Math",
        "Engineered modern sans math; crisp technical aesthetic",
    ),
    "newcm-sans": FontChoice(
        "newcm-sans",
        "NewCM Sans Math",
        "New Computer Modern Sans Math",
        "Classic Beamer / lecture-slide sans-serif math",
        xelatex_family="NewComputerModern Sans Math",
    ),
}

TEXT_FONTS: dict[str, FontChoice] = {
    "inter": FontChoice(
        "inter",
        "Inter",
        "Inter",
        "Clean modern UI & editorial sans",
    ),
    "stix": FontChoice(
        "stix",
        "STIX Two Text",
        "STIX Two Text",
        "Academic journal serif; native pair for STIX Two Math",
    ),
    "newcm": FontChoice(
        "newcm",
        "New Computer Modern",
        "New Computer Modern",
        "Classic LaTeX Computer Modern serif",
        xelatex_family="NewComputerModern",
    ),
    "libertinus": FontChoice(
        "libertinus",
        "Libertinus Serif",
        "Libertinus Serif",
        "Warm literary book serif",
    ),
    "garamond": FontChoice(
        "garamond",
        "EB Garamond",
        "EB Garamond 12",
        "Classical Renaissance book typography",
        xelatex_family="EB Garamond",
    ),
    "plex": FontChoice(
        "plex",
        "IBM Plex Sans",
        "IBM Plex Sans",
        "Crisp neo-grotesque technical sans",
    ),
    "plex-serif": FontChoice(
        "plex-serif",
        "IBM Plex Serif",
        "IBM Plex Serif",
        "Contemporary editorial serif",
    ),
    "jetbrains": FontChoice(
        "jetbrains",
        "JetBrains Mono",
        "JetBrains Mono",
        "Programming monospace aesthetic",
    ),
}

# ── 18 Curated Programming (Codex) & Editorial Colour Schemes ────────────
# Every palette is calibrated to APCA |Lc(ink, bg)| >= 75 and |Lc(muted, bg)| >= 55.

# key | name | group(E/P) | dark | bg border ink muted accent | math_font text_font
_THEME_ROWS: tuple[tuple[str, str, str, bool, str, str, str], ...] = (
    (
        "slate",
        "Discord Slate",
        "Editorial",
        True,
        "#1e1f22 #383a40 #f2f3f5 #b5bac1 #8093ff",
        "stix",
        "inter",
    ),
    (
        "nord",
        "Nord",
        "Programming",
        True,
        "#2e3440 #4c566a #eceff4 #b8c3d4 #88c0d0",
        "fira",
        "inter",
    ),
    (
        "catppuccin",
        "Catppuccin Mocha",
        "Programming",
        True,
        "#1e1e2e #45475a #cdd6f4 #a6adc8 #89b4fa",
        "stix",
        "inter",
    ),
    (
        "everforest",
        "Everforest Dark",
        "Programming",
        True,
        "#2d353b #4f585e #e4dac2 #b8c0b4 #a7c080",
        "libertinus",
        "libertinus",
    ),
    (
        "gruvbox",
        "Gruvbox Dark",
        "Programming",
        True,
        "#282828 #504945 #ebdbb2 #c5b89a #fabd2f",
        "stix",
        "plex-serif",
    ),
    (
        "tokyo-night",
        "Tokyo Night",
        "Programming",
        True,
        "#1a1b26 #3b4261 #d5defa #abb7df #7aa2f7",
        "plex",
        "plex",
    ),
    (
        "rose-pine",
        "Rosé Pine",
        "Programming",
        True,
        "#191724 #403d52 #e0def4 #b6b1cf #ebbcba",
        "libertinus",
        "garamond",
    ),
    (
        "dracula",
        "Dracula",
        "Programming",
        True,
        "#282a36 #44475a #f8f8f2 #b6c2e2 #bd93f9",
        "fira",
        "inter",
    ),
    (
        "solarized-dark",
        "Solarized Dark",
        "Programming",
        True,
        "#002b36 #24535f #eee8d5 #a9b7b7 #2aa198",
        "newcm",
        "newcm",
    ),
    (
        "kanagawa",
        "Kanagawa Wave",
        "Programming",
        True,
        "#1f1f28 #3b3b4f #dcd7ba #bfb9a6 #7e9cd8",
        "libertinus",
        "plex-serif",
    ),
    (
        "monokai",
        "Monokai",
        "Programming",
        True,
        "#272822 #49483e #f8f8f2 #bfbdb0 #a6e22e",
        "plex",
        "jetbrains",
    ),
    (
        "night-owl",
        "Night Owl",
        "Programming",
        True,
        "#011627 #1d3b53 #d6deeb #9db2c7 #82aaff",
        "fira",
        "inter",
    ),
    (
        "linear",
        "Linear Obsidian",
        "Editorial",
        True,
        "#14151a #2c2e38 #f4f5f8 #a6abbd #7c86f5",
        "plex",
        "inter",
    ),
    (
        "chalkboard",
        "Chalkboard",
        "Editorial",
        True,
        "#1b2a22 #354f40 #f4f1e8 #b7c9bc #a8d5a2",
        "newcm",
        "garamond",
    ),
    (
        "paper",
        "Warm Paper",
        "Editorial",
        False,
        "#fdfdfc #e2e1dc #21201c #585751 #0d74ce",
        "stix",
        "inter",
    ),
    (
        "catppuccin-latte",
        "Catppuccin Latte",
        "Programming",
        False,
        "#eff1f5 #ccd0da #2b2e42 #575b75 #1e66f5",
        "stix",
        "inter",
    ),
    (
        "everforest-light",
        "Everforest Light",
        "Programming",
        False,
        "#fdf6e3 #dfd8c2 #344046 #59666d #5c7a29",
        "libertinus",
        "libertinus",
    ),
    (
        "rose-pine-dawn",
        "Rosé Pine Dawn",
        "Programming",
        False,
        "#faf4ed #dfdad9 #373352 #625e7a #b4637a",
        "libertinus",
        "garamond",
    ),
)


def _make_theme(
    row: tuple[str, str, str, bool, str, str, str],
) -> tuple[str, MathTheme]:
    k, name, grp, dark, cols, mf, tf = row
    bg, border, ink, muted, accent = cols.split()
    return k, MathTheme(k, name, grp, dark, bg, border, ink, muted, accent, mf, tf)


MATH_THEMES: dict[str, MathTheme] = dict(_make_theme(row) for row in _THEME_ROWS)


def _alias_map(groups: dict[str, str]) -> dict[str, str]:
    return {a: canon for canon, aliases in groups.items() for a in aliases.split()}


THEME_ALIASES: dict[str, str] = _alias_map(
    {
        "slate": "default dark discord",
        "catppuccin": "cat mocha catppuccin-mocha",
        "catppuccin-latte": "latte",
        "everforest": "ef everforest-dark",
        "everforest-light": "ef-light",
        "gruvbox": "gruv gruvbox-dark",
        "tokyo-night": "tn tokyo tokyonight",
        "rose-pine": "rp rose rosepine",
        "rose-pine-dawn": "dawn",
        "dracula": "drac",
        "solarized-dark": "sol solarized",
        "kanagawa": "kana",
        "monokai": "mono",
        "night-owl": "owl nightowl",
        "chalkboard": "chalk",
        "paper": "light ivory notion",
    }
)
MATH_FONT_ALIASES: dict[str, str] = _alias_map(
    {
        "newcm": "cm cmr latex computer-modern",
        "stix": "stix2 stix-two",
        "libertinus": "lib",
        "fira": "fira-math sans",
        "plex": "ibm plex-math",
        "newcm-sans": "beamer",
    }
)
TEXT_FONT_ALIASES: dict[str, str] = _alias_map(
    {
        "newcm": "cm latex",
        "stix": "stix2",
        "libertinus": "lib",
        "garamond": "eb-garamond",
        "plex": "ibm plex-sans",
        "jetbrains": "jb mono code",
    }
)


def resolve_theme(name: str | None) -> MathTheme:
    if not name:
        return MATH_THEMES["slate"]
    k = name.strip().casefold().replace("_", "-").replace(" ", "-")
    k = THEME_ALIASES.get(k, k)
    return MATH_THEMES.get(k, MATH_THEMES["slate"])


def resolve_math_font(name: str | None, *, fallback: str = "stix") -> FontChoice:
    if not name:
        return MATH_FONTS.get(fallback, MATH_FONTS["stix"])
    k = name.strip().casefold().replace("_", "-").replace(" ", "-")
    k = MATH_FONT_ALIASES.get(k, k)
    return MATH_FONTS.get(k, MATH_FONTS.get(fallback, MATH_FONTS["stix"]))


def resolve_text_font(name: str | None, *, fallback: str = "inter") -> FontChoice:
    if not name:
        return TEXT_FONTS.get(fallback, TEXT_FONTS["inter"])
    k = name.strip().casefold().replace("_", "-").replace(" ", "-")
    k = TEXT_FONT_ALIASES.get(k, k)
    return TEXT_FONTS.get(k, TEXT_FONTS.get(fallback, TEXT_FONTS["inter"]))


def resolve_math_style(
    *,
    theme: str | None = None,
    math_font: str | None = None,
    text_font: str | None = None,
) -> MathStyle:
    th = resolve_theme(theme)
    mf = resolve_math_font(math_font, fallback=th.default_math_font)
    tf = resolve_text_font(text_font, fallback=th.default_text_font)
    return MathStyle(theme=th, math_font=mf, text_font=tf)


# ── APCA (WCAG 3 Perceptual Contrast) Calculator ─────────────────────────


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _apca_y(hex_color: str) -> float:
    r, g, b = _hex_to_rgb(hex_color)
    y = (
        0.2126729 * ((r / 255.0) ** 2.4)
        + 0.7151522 * ((g / 255.0) ** 2.4)
        + 0.0721750 * ((b / 255.0) ** 2.4)
    )
    if y < 0.022:
        y += (0.022 - y) ** 1.414
    return y


def apca_contrast(fg_hex: str, bg_hex: str) -> float:
    """Compute signed APCA Lc perceptual contrast (|Lc| >= 75 is body-text crisp)."""
    y_txt = _apca_y(fg_hex)
    y_bg = _apca_y(bg_hex)
    if abs(y_bg - y_txt) < 0.0005:
        return 0.0
    if y_bg > y_txt:  # dark text on light bg
        sapc = (y_bg**0.56 - y_txt**0.57) * 1.14
        return 0.0 if sapc < 0.1 else (sapc - 0.027) * 100.0
    # light text on dark bg
    sapc = (y_bg**0.65 - y_txt**0.62) * 1.14
    return 0.0 if sapc > -0.1 else (sapc + 0.027) * 100.0


# ── Strict Offline Typst Input Sandbox Validator ─────────────────────────

_FORBIDDEN_TYPST_RE = re.compile(
    r"(?:^|[^A-Za-z0-9_])#?\s*(?:import|include|read|image|csv|json|toml|yaml|"
    r"xml|cbor|plugin|bibliography|cite|eval)\s*(?:\(|\"|@)"
    r"|sys\s*\.\s*inputs"
    r"|@preview/"
    r"|#while\b",
    re.I,
)


class MathRenderError(Exception):
    """Raised when user LaTeX/Typst input violates sandbox bounds or fails compile."""

    def __init__(self, message: str, *, trace: Any = None) -> None:
        super().__init__(message)
        self.trace: Any = trace


def validate_render_input(raw: str) -> str:
    cleaned = raw.strip()
    if not cleaned:
        raise MathRenderError("Provide a LaTeX or Typst formula to render.")
    if len(cleaned) > MAX_RENDER_INPUT_LEN:
        raise MathRenderError(
            f"Input too long ({len(cleaned)} > {MAX_RENDER_INPUT_LEN} chars)."
        )
    if _FORBIDDEN_TYPST_RE.search(cleaned):
        raise MathRenderError(
            "Blocked unsafe Typst directive (file/package/loop builtins are disabled)."
        )
    return cleaned


def parse_style_flags(raw: str) -> tuple[str | None, str | None, str | None, str]:
    """Parse optional leading flags `-t/--theme`, `-m/--math`, `-f/--font` from args."""
    tokens = raw.strip().split()
    theme: str | None = None
    math_font: str | None = None
    text_font: str | None = None
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        low = tok.casefold()
        if low in {"-t", "--theme", "--color", "--colour"} and idx + 1 < len(tokens):
            theme = tokens[idx + 1]
            idx += 2
            continue
        if low.startswith(("--theme=", "-t=")):
            theme = tok.split("=", 1)[1]
            idx += 1
            continue
        if low in {"-m", "--math", "--math-font"} and idx + 1 < len(tokens):
            math_font = tokens[idx + 1]
            idx += 2
            continue
        if low.startswith(("--math=", "--math-font=", "-m=")):
            math_font = tok.split("=", 1)[1]
            idx += 1
            continue
        if low in {"-f", "--font", "--text", "--text-font"} and idx + 1 < len(tokens):
            text_font = tokens[idx + 1]
            idx += 2
            continue
        if low.startswith(("--font=", "--text-font=", "-f=")):
            text_font = tok.split("=", 1)[1]
            idx += 1
            continue
        break
    # Reconstruct remaining payload preserving internal spacing/newlines from `raw`
    if idx == 0:
        return None, None, None, raw.strip()
    rem = raw.strip()
    for consumed in tokens[:idx]:
        pos = rem.find(consumed)
        if pos != -1:
            rem = rem[pos + len(consumed) :].lstrip()
    return theme, math_font, text_font, rem
