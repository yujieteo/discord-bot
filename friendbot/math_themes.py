"""Calibrated programming & editorial colour themes and OpenType math/text fonts."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

STYLE_VERSION = "v3"
MAX_RENDER_INPUT_LEN = 65_536


@dataclass(frozen=True)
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


@dataclass(frozen=True)
class FontChoice:
    key: str
    label: str
    typst_family: str
    note: str
    xelatex_family: str = ""

    @property
    def latex_family(self) -> str:
        return self.xelatex_family or self.typst_family


@dataclass(frozen=True)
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

MATH_THEMES: dict[str, MathTheme] = {
    "slate": MathTheme(
        key="slate",
        name="Discord Slate",
        group="Editorial",
        is_dark=True,
        bg="#1e1f22",
        border="#383a40",
        ink="#f2f3f5",
        muted="#b5bac1",
        accent="#8093ff",
        default_math_font="stix",
        default_text_font="inter",
    ),
    "nord": MathTheme(
        key="nord",
        name="Nord",
        group="Programming",
        is_dark=True,
        bg="#2e3440",
        border="#4c566a",
        ink="#eceff4",
        muted="#b8c3d4",
        accent="#88c0d0",
        default_math_font="fira",
        default_text_font="inter",
    ),
    "catppuccin": MathTheme(
        key="catppuccin",
        name="Catppuccin Mocha",
        group="Programming",
        is_dark=True,
        bg="#1e1e2e",
        border="#45475a",
        ink="#cdd6f4",
        muted="#a6adc8",
        accent="#89b4fa",
        default_math_font="stix",
        default_text_font="inter",
    ),
    "everforest": MathTheme(
        key="everforest",
        name="Everforest Dark",
        group="Programming",
        is_dark=True,
        bg="#2d353b",
        border="#4f585e",
        ink="#e4dac2",
        muted="#b8c0b4",
        accent="#a7c080",
        default_math_font="libertinus",
        default_text_font="libertinus",
    ),
    "gruvbox": MathTheme(
        key="gruvbox",
        name="Gruvbox Dark",
        group="Programming",
        is_dark=True,
        bg="#282828",
        border="#504945",
        ink="#ebdbb2",
        muted="#c5b89a",
        accent="#fabd2f",
        default_math_font="stix",
        default_text_font="plex-serif",
    ),
    "tokyo-night": MathTheme(
        key="tokyo-night",
        name="Tokyo Night",
        group="Programming",
        is_dark=True,
        bg="#1a1b26",
        border="#3b4261",
        ink="#d5defa",
        muted="#abb7df",
        accent="#7aa2f7",
        default_math_font="plex",
        default_text_font="plex",
    ),
    "rose-pine": MathTheme(
        key="rose-pine",
        name="Rosé Pine",
        group="Programming",
        is_dark=True,
        bg="#191724",
        border="#403d52",
        ink="#e0def4",
        muted="#b6b1cf",
        accent="#ebbcba",
        default_math_font="libertinus",
        default_text_font="garamond",
    ),
    "dracula": MathTheme(
        key="dracula",
        name="Dracula",
        group="Programming",
        is_dark=True,
        bg="#282a36",
        border="#44475a",
        ink="#f8f8f2",
        muted="#b6c2e2",
        accent="#bd93f9",
        default_math_font="fira",
        default_text_font="inter",
    ),
    "solarized-dark": MathTheme(
        key="solarized-dark",
        name="Solarized Dark",
        group="Programming",
        is_dark=True,
        bg="#002b36",
        border="#24535f",
        ink="#eee8d5",
        muted="#a9b7b7",
        accent="#2aa198",
        default_math_font="newcm",
        default_text_font="newcm",
    ),
    "kanagawa": MathTheme(
        key="kanagawa",
        name="Kanagawa Wave",
        group="Programming",
        is_dark=True,
        bg="#1f1f28",
        border="#3b3b4f",
        ink="#dcd7ba",
        muted="#bfb9a6",
        accent="#7e9cd8",
        default_math_font="libertinus",
        default_text_font="plex-serif",
    ),
    "monokai": MathTheme(
        key="monokai",
        name="Monokai",
        group="Programming",
        is_dark=True,
        bg="#272822",
        border="#49483e",
        ink="#f8f8f2",
        muted="#bfbdb0",
        accent="#a6e22e",
        default_math_font="plex",
        default_text_font="jetbrains",
    ),
    "night-owl": MathTheme(
        key="night-owl",
        name="Night Owl",
        group="Programming",
        is_dark=True,
        bg="#011627",
        border="#1d3b53",
        ink="#d6deeb",
        muted="#9db2c7",
        accent="#82aaff",
        default_math_font="fira",
        default_text_font="inter",
    ),
    "linear": MathTheme(
        key="linear",
        name="Linear Obsidian",
        group="Editorial",
        is_dark=True,
        bg="#14151a",
        border="#2c2e38",
        ink="#f4f5f8",
        muted="#a6abbd",
        accent="#7c86f5",
        default_math_font="plex",
        default_text_font="inter",
    ),
    "chalkboard": MathTheme(
        key="chalkboard",
        name="Chalkboard",
        group="Editorial",
        is_dark=True,
        bg="#1b2a22",
        border="#354f40",
        ink="#f4f1e8",
        muted="#b7c9bc",
        accent="#a8d5a2",
        default_math_font="newcm",
        default_text_font="garamond",
    ),
    "paper": MathTheme(
        key="paper",
        name="Warm Paper",
        group="Editorial",
        is_dark=False,
        bg="#fdfdfc",
        border="#e2e1dc",
        ink="#21201c",
        muted="#585751",
        accent="#0d74ce",
        default_math_font="stix",
        default_text_font="inter",
    ),
    "catppuccin-latte": MathTheme(
        key="catppuccin-latte",
        name="Catppuccin Latte",
        group="Programming",
        is_dark=False,
        bg="#eff1f5",
        border="#ccd0da",
        ink="#2b2e42",
        muted="#575b75",
        accent="#1e66f5",
        default_math_font="stix",
        default_text_font="inter",
    ),
    "everforest-light": MathTheme(
        key="everforest-light",
        name="Everforest Light",
        group="Programming",
        is_dark=False,
        bg="#fdf6e3",
        border="#dfd8c2",
        ink="#344046",
        muted="#59666d",
        accent="#5c7a29",
        default_math_font="libertinus",
        default_text_font="libertinus",
    ),
    "rose-pine-dawn": MathTheme(
        key="rose-pine-dawn",
        name="Rosé Pine Dawn",
        group="Programming",
        is_dark=False,
        bg="#faf4ed",
        border="#dfdad9",
        ink="#373352",
        muted="#625e7a",
        accent="#b4637a",
        default_math_font="libertinus",
        default_text_font="garamond",
    ),
}

THEME_ALIASES: dict[str, str] = {
    "default": "slate",
    "dark": "slate",
    "discord": "slate",
    "cat": "catppuccin",
    "mocha": "catppuccin",
    "catppuccin-mocha": "catppuccin",
    "latte": "catppuccin-latte",
    "ef": "everforest",
    "everforest-dark": "everforest",
    "ef-light": "everforest-light",
    "gruv": "gruvbox",
    "gruvbox-dark": "gruvbox",
    "tn": "tokyo-night",
    "tokyo": "tokyo-night",
    "tokyonight": "tokyo-night",
    "rp": "rose-pine",
    "rose": "rose-pine",
    "rosepine": "rose-pine",
    "dawn": "rose-pine-dawn",
    "drac": "dracula",
    "sol": "solarized-dark",
    "solarized": "solarized-dark",
    "kana": "kanagawa",
    "mono": "monokai",
    "owl": "night-owl",
    "nightowl": "night-owl",
    "chalk": "chalkboard",
    "light": "paper",
    "ivory": "paper",
    "notion": "paper",
}

MATH_FONT_ALIASES: dict[str, str] = {
    "cm": "newcm",
    "cmr": "newcm",
    "latex": "newcm",
    "computer-modern": "newcm",
    "stix2": "stix",
    "stix-two": "stix",
    "lib": "libertinus",
    "fira-math": "fira",
    "sans": "fira",
    "ibm": "plex",
    "plex-math": "plex",
    "beamer": "newcm-sans",
}

TEXT_FONT_ALIASES: dict[str, str] = {
    "cm": "newcm",
    "latex": "newcm",
    "stix2": "stix",
    "lib": "libertinus",
    "eb-garamond": "garamond",
    "ibm": "plex",
    "plex-sans": "plex",
    "jb": "jetbrains",
    "mono": "jetbrains",
    "code": "jetbrains",
}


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
