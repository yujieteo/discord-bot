"""Free universal search cog (?s / /s) with tabbed source switcher & local CAS."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import override

import discord
from discord.ext import commands

from friendbot import ui
from friendbot.clips_payload import is_channel_nsfw
from friendbot.limits import can_post
from friendbot.math_debug import (
    RenderTrace,
    RenderTraceStore,
    format_primary_diagnostic,
)
from friendbot.math_debug_ui import (
    DebugTab,
    MathDebugView,
    infer_message_render_spec,
    parse_debug_target,
)
from friendbot.math_engine import (
    RenderResult,
    render_math_pipeline,
    resolve_render_toolchain,
    validate_and_dryrun_preamble,
    validate_macro,
)
from friendbot.math_themes import (
    MATH_FONTS,
    MATH_THEMES,
    MAX_RENDER_INPUT_LEN,
    TEXT_FONTS,
    MathRenderError,
    MathStyle,
    parse_style_flags,
    resolve_math_style,
)
from friendbot.search_math import (
    needs_typst_render,
    render_typst_png,
    render_user_math_png,
)
from friendbot.search_sources import (
    ALL_SYNC_SOURCES,
    NSFWRequiredError,
    SearchError,
    SearchHit,
    SearchHttpClient,
    SearchResponse,
    UniversalSearchEngine,
)
from friendbot.search_store import SearchStore
from friendbot.search_text import BANG_ALIASES, SOURCE_LABELS
from friendbot.search_views import (
    MAX_PAGE_CHARS,
    STUDIO_SAMPLE_LATEX,
    MathRenderCard,
    MathRenderOutput,
    MathStyleStudio,
    RenderMathButton,
    SearchCard,
    build_search_card,
    extract_hit_formulas,
    format_hit_page,
    should_auto_render_hit,
)
from friendbot.speculate import default_governor
from friendbot.storage import Store

__all__ = [
    "MATH_FONTS",
    "MATH_THEMES",
    "MAX_PAGE_CHARS",
    "MAX_RENDER_INPUT_LEN",
    "SEARCH_SOURCE_CHOICES",
    "SOURCE_LABELS",
    "STUDIO_SAMPLE_LATEX",
    "TEXT_FONTS",
    "MathRenderCard",
    "MathRenderOutput",
    "MathStyleStudio",
    "RenderMathButton",
    "Search",
    "SearchCard",
    "SearchHit",
    "SearchResponse",
    "build_search_card",
    "build_sources_card",
    "default_search_db_path",
    "format_hit_page",
    "needs_typst_render",
]

log = logging.getLogger(__name__)

_extract_hit_formulas = extract_hit_formulas
_should_auto_render_hit = should_auto_render_hit


async def _read_text_attachment(att: discord.Attachment) -> str | None:
    name = (att.filename or "").casefold()
    ctype = (att.content_type or "").casefold()
    is_text = name.endswith((".tex", ".typ", ".txt", ".md")) or ctype.startswith(
        "text/"
    )
    if not is_text:
        return None
    if att.size > MAX_RENDER_INPUT_LEN:
        raise MathRenderError(
            f"Attachment `{att.filename}` is too large "
            f"({att.size:,} > {MAX_RENDER_INPUT_LEN:,} bytes)."
        )
    data = await att.read()
    return data.decode("utf-8", "replace")


async def _first_text_attachment(attachments: Sequence[discord.Attachment]) -> str:
    for att in attachments:
        txt = await _read_text_attachment(att)
        if txt is not None:
            return txt
    return ""


async def _extract_message_source(
    message: discord.Message, inline_text: str
) -> tuple[str, str]:
    """Return `(inline_text, attachment_or_reply_text)` cleanly."""
    extra = await _first_text_attachment(message.attachments)
    if inline_text.strip() or extra or message.reference is None:
        return inline_text, extra
    ref = message.reference.resolved
    if ref is None and message.reference.message_id is not None:
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            ref = await message.channel.fetch_message(message.reference.message_id)
    if isinstance(ref, discord.Message):
        extra = await _first_text_attachment(ref.attachments)
        if not extra and ref.content.strip():
            extra = ref.content.strip()
    return inline_text, extra


extract_message_source = _extract_message_source


def build_sources_card(engine: UniversalSearchEngine) -> ui.Card:
    statuses = {s.source_id: s for s in engine.store.list_sync_statuses()}
    breakers = engine.http.breakers.snapshot()
    tier_a_lines = [
        "**Tier A — Local SQLite FTS5 & Offline CAS (< 50 ms, 100% free)**",
        "• `!cas` / `!calc` — Local sandboxed **SymPy CAS** *(replaces Wolfram|Alpha)*",
    ]
    for sid, bang in (
        ("oeis", "!oeis"),
        ("pibase", "!pi"),
        ("stacks", "!stacks"),
        ("adjectives", "!adj"),
        ("rmzoo", "!rmzoo"),
        ("czoo", "!czoo"),
        ("isgci", "!isgci"),
        ("nlab", "!nlab"),
    ):
        st = statuses.get(sid)
        cnt = f"{st.doc_count:,} docs" if st else "ready"
        tier_a_lines.append(f"• `{bang}` — **{SOURCE_LABELS[sid]}** ({cnt})")

    tier_b_lines = [
        "**Tier A2 — Open Math References & Databases (`!ref` / `!book`)**",
        "• `!kerodon` Kerodon · `!friedl` Friedl · `!gr` Gabber-Ramero "
        "· `!kennington` Kennington",
        "• `!hatcher` Hatcher · `!vakil` Vakil · `!riehl` Riehl "
        "· `!leinster` Leinster · `!milne` Milne",
        "• `!hott` HoTT · `!1lab` 1Lab · `!napkin` Napkin · `!olp` Open Logic "
        "· `!knot` KnotInfo · `!etc` Triangle Centers",
        "",
        "**Tier B — Free Zero-Key APIs (SQLite TTL/ETag cached, 1.8 s cutoff)**",
        "• `!w` Wikipedia · `!dict` Wiktionary/FreeDict *(replaces OED)* "
        "· `!wd` Wikidata",
        "• `!lmfdb` LMFDB · `!loogle` Lean 4/Mathlib · `!arxiv` arXiv "
        "· `!zb` zbMATH Open · `!mo` MathOverflow · `!mse` MathSE",
        "• `!dlmf` NIST DLMF · `!group` GroupNames "
        "· `!ud` Urban Dictionary *(NSFW only)*",
    ]
    open_breakers = [sid for sid, (is_open, *_) in breakers.items() if is_open]
    if open_breakers:
        tier_b_lines.append(
            f"-# Open circuit breakers (cooling down): {', '.join(open_breakers)}"
        )
    tier_b_lines.append(
        "-# Tip: `?s <query>` auto-routes IDs, sequences, traits, and math. "
        "Owners can refresh Tier A dumps with `?s sync <stacks|rmzoo|isgci|oeis>`."
    )
    return ui.card("\n".join([*tier_a_lines, "", *tier_b_lines]), ui.ART)


SEARCH_SOURCE_CHOICES: tuple[tuple[str, str], ...] = (
    ("Auto (smart routing)", ""),
    ("SymPy CAS (symbolic math)", "cas"),
    ("OEIS (integer sequences)", "oeis"),
    ("LMFDB (elliptic curves / number fields)", "lmfdb"),
    ("π-Base (topological spaces)", "pibase"),
    ("Stacks Project (algebraic geometry)", "stacks"),
    ("Kerodon (Lurie, ∞-categories)", "kerodon"),
    ("Adjectives Project (scheme morphisms)", "adjectives"),
    ("Computability / RM Zoo", "rmzoo"),
    ("Complexity Zoo", "czoo"),
    ("ISGCI (graph classes)", "isgci"),
    ("nLab (category theory)", "nlab"),
    ("KnotInfo (knots & invariants)", "knotinfo"),
    ("Triangle Centers (ETC X(n))", "etc"),
    ("Math Reference Books (Friedl, GR, Hatcher, Vakil…)", "refs"),
    ("Loogle (Lean 4 / Mathlib4)", "loogle"),
    ("arXiv (preprints)", "arxiv"),
    ("zbMATH Open (math reviews)", "zbmath"),
    ("MathOverflow", "mathoverflow"),
    ("Math StackExchange", "mathse"),
    ("NIST DLMF (special functions)", "dlmf"),
    ("GroupNames (finite groups)", "groupnames"),
    ("Wikipedia", "wikipedia"),
    ("Wiktionary (free dictionary)", "wiktionary"),
    ("Urban Dictionary (NSFW channels only)", "urbandict"),
)

_MATH_EDIT_PREFIXES: tuple[tuple[str, str], ...] = (
    ("?tex", "latex"),
    ("?latex", "latex"),
    ("?typst", "typst"),
    ("?typ", "typst"),
)


def default_search_db_path(store_path: Path | None) -> Path | str:
    override_path = os.environ.get("DISCORD_BOT_SEARCH_DB", "").strip()
    if override_path:
        return Path(override_path).expanduser()
    if store_path is not None:
        return store_path.parent / "search.db"
    return ":memory:"


def _parse_math_edit_prefix(content: str) -> tuple[str | None, str]:
    text = content.strip()
    folded = text.casefold()
    for pfx, mode in _MATH_EDIT_PREFIXES:
        if folded == pfx or folded.startswith(pfx + " "):
            return mode, text[len(pfx) :].strip()
    return None, ""


def _card_initial_file(card: ui.Card) -> discord.File | None:
    make_file = getattr(card, "make_initial_file", None)
    initial_file = make_file() if callable(make_file) else None
    return initial_file if isinstance(initial_file, discord.File) else None


class Search(commands.Cog):
    """Free universal math, CS, and reference search (?s / /s)."""

    def __init__(
        self,
        bot: commands.Bot,
        store: Store,
        *,
        search_store: SearchStore | None = None,
        engine: UniversalSearchEngine | None = None,
    ) -> None:
        self.bot = bot
        self.search_store: SearchStore = (
            search_store
            if search_store is not None
            else SearchStore(default_search_db_path(store.path))
        )
        self.math_cache_dir: Path | None = (
            store.path.parent / "math_png_cache" if store.path is not None else None
        )
        self._recent_renders: OrderedDict[int, discord.Message] = OrderedDict()
        self.render_traces: RenderTraceStore = RenderTraceStore()
        self.engine: UniversalSearchEngine = (
            engine
            if engine is not None
            else UniversalSearchEngine(
                self.search_store, SearchHttpClient(self.search_store)
            )
        )

    def prewarm_toolchain(self) -> None:
        """Speculatively resolve Typst/XeLaTeX toolchain paths once on startup."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        default_governor().submit(
            "math.toolchain_prewarm",
            "math:toolchain:resolve",
            resolve_render_toolchain,
            scope="math:toolchain",
            resource=None,
            ttl_s=3600.0,
        )

    async def shutdown(self) -> None:
        default_governor().cancel_scope("math:toolchain")
        await self.engine.close()
        self.search_store.close()

    @override
    async def cog_unload(self) -> None:
        await self.shutdown()

    def prune_cache(self) -> int:
        return self.search_store.prune_http_cache()

    def autocomplete_queries(self, current: str, *, limit: int = 25) -> list[str]:
        cleaned = current.strip()
        if cleaned.startswith("!"):
            needle = cleaned[1:].casefold()
            bangs = sorted(
                {f"!{b} " for b in BANG_ALIASES if not needle or needle in b}
            )
            return bangs[:limit]
        return self.search_store.autocomplete_titles(cleaned, limit=limit)

    def user_math_style(
        self,
        user_id: int | None,
        *,
        theme: str | None = None,
        math_font: str | None = None,
        text_font: str | None = None,
    ) -> MathStyle:
        saved_t, saved_m, saved_f = (
            self.search_store.get_user_math_style(user_id)
            if user_id is not None
            else (None, None, None)
        )
        return resolve_math_style(
            theme=theme or saved_t,
            math_font=math_font or saved_m,
            text_font=text_font or saved_f,
        )

    async def build_style_studio(self, user_id: int) -> ui.Card:
        style = self.user_math_style(user_id)
        header = (
            f"{style.theme.name} · {style.math_font.label} + {style.text_font.label}"
        )
        try:
            png = await render_user_math_png(
                STUDIO_SAMPLE_LATEX,
                mode="latex",
                style=style,
                header_tag=header,
                cache_dir=self.math_cache_dir,
            )
        except MathRenderError as exc:
            return ui.card(f"📐 {exc}", ui.ART)
        return MathStyleStudio(
            user_id=user_id,
            style=style,
            store=self.search_store,
            cache_dir=self.math_cache_dir,
            initial_png=png,
        )

    def _macro_list_card(self, user_id: int) -> ui.Card:
        macros = self.search_store.list_user_macros(user_id)
        if not macros:
            return ui.card(
                "🧩 **Your Math Macros** *(none saved yet)*\n"
                "Add shorthands with `?tex macro add \\R \\mathbb{R}` "
                "or `?tex macro add \\Spec \\operatorname{Spec}`.",
                ui.ART,
            )
        lines = [f"🧩 **Your Math Macros** ({len(macros)}/40)"]
        lines.extend(f"• `{k}` → `{v}`" for k, v in macros.items())
        lines.append("-# Remove with `?tex macro del \\name` or `?tex macro clear`.")
        return ui.card("\n".join(lines), ui.ART)

    def _macro_add_card(self, user_id: int, tokens: list[str]) -> ui.Card:
        if len(tokens) < 3:
            return ui.card(
                "Usage: `?tex macro add <\\name> <expansion>` "
                "(e.g. `?tex macro add \\R \\mathbb{R}`).",
                ui.ART,
            )
        try:
            canon, exp = validate_macro(tokens[1], tokens[2])
            count = self.search_store.set_user_macro(user_id, canon, exp)
        except (MathRenderError, ValueError) as exc:
            return ui.card(f"🧩 {exc}", ui.ART)
        return ui.card(
            f"🧩 Saved macro `{canon}` → `{exp}` ({count}/40 saved).",
            ui.ART,
        )

    def _macro_delete_card(self, user_id: int, tokens: list[str]) -> ui.Card:
        if len(tokens) < 2:
            return ui.card("Usage: `?tex macro del <\\name>`.", ui.ART)
        raw_n = tokens[1].strip()
        canon = raw_n if raw_n.startswith("\\") else f"\\{raw_n}"
        if self.search_store.delete_user_macro(user_id, canon):
            return ui.card(f"🧩 Deleted macro `{canon}`.", ui.ART)
        return ui.card(f"🧩 No saved macro named `{canon}`.", ui.ART)

    def _handle_macro_subcommand(self, user_id: int, rest: str) -> ui.Card:
        tokens = rest.strip().split(None, 2)
        action = tokens[0].casefold() if tokens else "list"
        if action in {"list", "ls", "show"}:
            return self._macro_list_card(user_id)
        if action in {"add", "set"}:
            return self._macro_add_card(user_id, tokens)
        if action in {"del", "rm", "remove", "delete"}:
            return self._macro_delete_card(user_id, tokens)
        if action == "clear":
            n = self.search_store.clear_user_macros(user_id)
            return ui.card(f"🧩 Cleared **{n}** saved macro(s).", ui.ART)
        return ui.card(
            "Macro commands: `?tex macro list`, `?tex macro add \\R \\mathbb{R}`, "
            "`?tex macro del \\R`, `?tex macro clear`.",
            ui.ART,
        )

    def _preamble_show_card(
        self, user_id: int, mode: str, label: str, cmd: str
    ) -> ui.Card:
        saved = self.search_store.get_user_preamble(user_id, mode)
        if not saved:
            return ui.card(
                f"📜 **Your {label} Preamble** *(using built-in defaults)*\n"
                f"Set your own instantly (no approval needed) with:\n"
                f"`{cmd} preamble set <declarations>` or attach a `.tex`/`.typ` "
                f"file with `{cmd} preamble set`.\n"
                "-# Built-in LaTeX includes `amsmath`, `amssymb`, `amsthm`, "
                "`mathtools`, `stmaryrd`, `mathrsfs`, `dsfont`, `bm`, `cancel`, "
                "`tikz-cd`, `ebproof`, `bussproofs`, `xypic`, `booktabs`, "
                "`enumitem`, and standard theorem/shorthand macros.",
                ui.ART,
            )
        preview = saved if len(saved) <= 1500 else saved[:1499] + "…"
        return ui.card(
            f"📜 **Your {label} Preamble** ({len(saved):,} chars)\n"
            f"```tex\n{preview}\n```\n"
            f"-# Update with `{cmd} preamble set …` or reset with "
            f"`{cmd} preamble clear`.",
            ui.ART,
        )

    async def _preamble_set_card(
        self,
        user_id: int,
        mode: str,
        label: str,
        cmd: str,
        candidate: str,
    ) -> ui.Card:
        if not candidate.strip():
            return ui.card(
                f"Provide preamble declarations after `{cmd} preamble set` "
                "or attach a `.tex`/`.typ` preamble file.",
                ui.ART,
            )
        style = self.user_math_style(user_id)
        try:
            sanitized = await validate_and_dryrun_preamble(
                candidate, mode=mode, style=style
            )
        except MathRenderError as exc:
            return ui.card(f"📜 Preamble rejected:\n{exc}", ui.ART)
        self.search_store.set_user_preamble(user_id, mode, sanitized)
        return ui.card(
            f"📜 Saved & verified your {label} preamble "
            f"({len(sanitized):,} chars — dry-run compile passed).",
            ui.ART,
        )

    async def _handle_preamble_subcommand(
        self,
        user_id: int,
        mode: str,
        rest: str,
        *,
        attached_text: str = "",
    ) -> ui.Card:
        label = "Typst" if mode == "typst" else "LaTeX"
        cmd = "?typst" if mode == "typst" else "?tex"
        tokens = rest.strip().split(None, 1)
        action = tokens[0].casefold() if tokens else "show"
        arg = tokens[1].strip() if len(tokens) > 1 else ""

        if action in {"show", "list", "view", "get"} and not attached_text:
            return self._preamble_show_card(user_id, mode, label, cmd)
        if action in {"clear", "reset", "del", "delete"}:
            cleared = self.search_store.clear_user_preamble(user_id, mode)
            msg = (
                f"📜 Cleared your custom {label} preamble."
                if cleared
                else f"📜 You don't have a custom {label} preamble saved."
            )
            return ui.card(msg, ui.ART)
        if action in {"set", "add", "update"} or attached_text:
            return await self._preamble_set_card(
                user_id, mode, label, cmd, attached_text or arg
            )
        return ui.card(
            f"Preamble commands: `{cmd} preamble`, `{cmd} preamble set <code>` "
            f"(or attach a file), `{cmd} preamble clear`.",
            ui.ART,
        )

    def _make_debug_recompile_fn(
        self,
        user_id: int,
        *,
        theme_key: str,
        math_font_key: str,
        text_font_key: str,
    ) -> Callable[
        [str, str, bool, bool], Awaitable[tuple[RenderResult | None, RenderTrace]]
    ]:
        async def _recompile(
            source: str,
            mode: str,
            visual_debug: bool,
            bypass_cache: bool,
        ) -> tuple[RenderResult | None, RenderTrace]:
            style = resolve_math_style(
                theme=theme_key,
                math_font=math_font_key,
                text_font=text_font_key,
            )
            macros = self.search_store.list_user_macros(user_id)
            user_preamble = self.search_store.get_user_preamble(user_id, mode)
            try:
                res = await render_math_pipeline(
                    source,
                    mode=mode,
                    style=style,
                    macros=macros,
                    user_preamble=user_preamble,
                    cache_dir=(
                        None if (visual_debug or bypass_cache) else self.math_cache_dir
                    ),
                    raw_discord_content=source,
                    user_id=user_id,
                    visual_debug=visual_debug,
                    bypass_cache=bypass_cache,
                )
            except MathRenderError as exc:
                trace = exc.trace
                if isinstance(trace, RenderTrace):
                    self.render_traces.put(trace)
                    return None, trace
                fallback = RenderTrace(
                    render_id="r-err",
                    created_at=0.0,
                    mode=mode,
                    engine="Validation",
                    status="error",
                    fault_stage="input",
                    user_id=user_id,
                    extracted_snippet=source,
                    raw_discord_content=source,
                    error_summary=str(exc),
                )
                return None, fallback
            trace = res.trace
            assert isinstance(trace, RenderTrace)
            self.render_traces.put(trace)
            return res, trace

        return _recompile

    def build_debug_view(
        self,
        trace: RenderTrace,
        *,
        owner_id: int,
        initial_tab: DebugTab = "diagnostics",
        overlay_png: bytes | None = None,
        preview_png: bytes | None = None,
    ) -> MathDebugView:
        recompile_fn = self._make_debug_recompile_fn(
            owner_id or (trace.user_id or 0),
            theme_key=trace.theme_key,
            math_font_key=trace.math_font_key,
            text_font_key=trace.text_font_key,
        )
        return MathDebugView(
            trace,
            owner_id=owner_id,
            recompile_fn=recompile_fn,
            initial_tab=initial_tab,
            overlay_png=overlay_png,
            preview_png=preview_png,
        )

    async def _compile_debug_trace(
        self,
        source: str,
        *,
        mode: str,
        user_id: int,
        raw_discord_content: str = "",
        attached_text: str = "",
        visual_debug: bool = False,
        trigger_message_id: int | None = None,
    ) -> tuple[RenderTrace, bytes | None]:
        flag_t, flag_m, flag_f, expr = parse_style_flags(source)
        body = attached_text if attached_text and not expr.strip() else expr
        if attached_text and expr.strip():
            body = f"{expr}\n{attached_text}"
        style = self.user_math_style(
            user_id,
            theme=flag_t,
            math_font=flag_m,
            text_font=flag_f,
        )
        macros = self.search_store.list_user_macros(user_id)
        user_preamble = self.search_store.get_user_preamble(user_id, mode)
        try:
            res = await render_math_pipeline(
                body,
                mode=mode,
                style=style,
                macros=macros,
                user_preamble=user_preamble,
                cache_dir=None,
                raw_discord_content=raw_discord_content or source,
                attached_text=attached_text,
                user_id=user_id,
                visual_debug=visual_debug,
                bypass_cache=True,
            )
            assert isinstance(res.trace, RenderTrace)
            self.render_traces.put(res.trace, trigger_message_id=trigger_message_id)
            png = res.pages[0] if res.pages else None
            return res.trace, png
        except MathRenderError as exc:
            if isinstance(exc.trace, RenderTrace):
                self.render_traces.put(exc.trace, trigger_message_id=trigger_message_id)
                return exc.trace, None
            raise

    async def _lookup_trace_from_target(
        self,
        target: str,
        *,
        user_id: int,
        mode: str | None,
        channel: object,
        source_msg: discord.Message | None,
        visual_debug: bool,
    ) -> tuple[
        RenderTrace | None, bytes | None, str | None, discord.Message | None, bool
    ]:
        parsed = parse_debug_target(target)
        if parsed.render_id:
            trace = self.render_traces.get_by_id(parsed.render_id)
            if trace is None:
                err = (
                    f"No active render trace found for `{parsed.render_id}` "
                    "(traces expire after 30 minutes)."
                )
                return None, None, err, source_msg, True
            return trace, None, None, source_msg, False
        if parsed.message_id:
            trace = self.render_traces.get_by_message(parsed.message_id)
            if trace is None and isinstance(channel, discord.abc.Messageable):
                with contextlib.suppress(discord.NotFound, discord.HTTPException):
                    source_msg = await channel.fetch_message(parsed.message_id)
            return trace, None, None, source_msg, False
        tr, png = await self._compile_debug_trace(
            target,
            mode=mode or "latex",
            user_id=user_id,
            raw_discord_content=target,
            visual_debug=visual_debug,
        )
        return tr, png, None, source_msg, True

    async def _resolve_trace_from_message(
        self,
        source_msg: discord.Message,
        *,
        user_id: int,
        mode: str | None,
        visual_debug: bool,
    ) -> tuple[RenderTrace | None, bytes | None, str | None, bool]:
        trace = self.render_traces.get_by_message(source_msg.id)
        if (
            trace is None
            and source_msg.reference is not None
            and source_msg.reference.message_id is not None
        ):
            trace = self.render_traces.get_by_message(source_msg.reference.message_id)
        if trace is not None:
            return trace, None, None, False
        inferred_mode, payload = infer_message_render_spec(source_msg.content)
        try:
            inline, extra = await extract_message_source(source_msg, payload)
        except MathRenderError as exc:
            return None, None, str(exc), True
        if not inline.strip() and not extra.strip():
            return (
                None,
                None,
                "No stored render trace or LaTeX/Typst source found on that message.",
                True,
            )
        tr, png = await self._compile_debug_trace(
            inline,
            mode=mode or inferred_mode,
            user_id=user_id,
            raw_discord_content=source_msg.content,
            attached_text=extra,
            visual_debug=visual_debug,
            trigger_message_id=source_msg.id,
        )
        return tr, png, None, True

    async def resolve_or_compile_debug_trace(
        self,
        user_id: int,
        *,
        target: str = "",
        mode: str | None = None,
        formula: str = "",
        channel: object = None,
        message: discord.Message | None = None,
        visual_debug: bool = False,
    ) -> tuple[RenderTrace | None, bytes | None, str | None]:
        """Resolve an existing RenderTrace or compile one freshly for inspection."""
        if formula.strip():
            tr, png = await self._compile_debug_trace(
                formula,
                mode=mode or "latex",
                user_id=user_id,
                raw_discord_content=formula,
                visual_debug=visual_debug,
            )
            return tr, png, None

        trace: RenderTrace | None = None
        source_msg: discord.Message | None = message
        if target.strip():
            trace, png, err, source_msg, done = await self._lookup_trace_from_target(
                target,
                user_id=user_id,
                mode=mode,
                channel=channel,
                source_msg=source_msg,
                visual_debug=visual_debug,
            )
            if done:
                return trace, png, err

        if trace is None and source_msg is not None:
            trace, png, err, done = await self._resolve_trace_from_message(
                source_msg, user_id=user_id, mode=mode, visual_debug=visual_debug
            )
            if done:
                return trace, png, err

        if trace is None and not target.strip():
            trace = self.render_traces.get_last_for_user(user_id)
        if trace is None:
            return (
                None,
                None,
                "No recent render trace found. Render something with `?tex` / `?typst` "
                "or pass a render ID, message link, or inline formula to `/debug`.",
            )
        if not visual_debug:
            return trace, None, None
        src = trace.extracted_snippet or trace.raw_discord_content
        vtrace, vpng = await self._compile_debug_trace(
            src,
            mode=trace.mode,
            user_id=user_id,
            raw_discord_content=trace.raw_discord_content,
            attached_text=trace.attached_text,
            visual_debug=True,
            trigger_message_id=trace.trigger_message_id,
        )
        return vtrace, vpng, None

    async def open_debug_from_context_menu(
        self, interaction: discord.Interaction, message: discord.Message
    ) -> None:
        if not can_post(interaction.channel):
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Capyslop isn't enabled in this channel.", ephemeral=True
                )
            return
        try:
            await interaction.response.defer(ephemeral=True)
        except discord.HTTPException:
            return
        trace, png, err = await self.resolve_or_compile_debug_trace(
            interaction.user.id,
            channel=interaction.channel,
            message=message,
            visual_debug=False,
        )
        if err is not None or trace is None:
            with contextlib.suppress(discord.HTTPException):
                await interaction.followup.send(
                    err or "Could not resolve a render trace for that message.",
                    ephemeral=True,
                    allowed_mentions=ui.NONE,
                )
            return
        view = self.build_debug_view(
            trace,
            owner_id=interaction.user.id,
            initial_tab="diagnostics",
            preview_png=png,
        )
        with contextlib.suppress(discord.HTTPException):
            await interaction.followup.send(
                view=view,
                files=view.make_initial_files(),
                ephemeral=True,
                allowed_mentions=ui.NONE,
            )

    async def open_debug_from_slash(
        self,
        interaction: discord.Interaction,
        *,
        target: str = "",
        mode: str = "",
        formula: str = "",
        visual: bool = False,
    ) -> None:
        if not can_post(interaction.channel):
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Capyslop isn't enabled in this channel.", ephemeral=True
                )
            return
        try:
            await interaction.response.defer(ephemeral=True)
        except discord.HTTPException:
            return
        trace, png, err = await self.resolve_or_compile_debug_trace(
            interaction.user.id,
            target=target,
            mode=mode or None,
            formula=formula,
            channel=interaction.channel,
            visual_debug=visual,
        )
        if err is not None or trace is None:
            with contextlib.suppress(discord.HTTPException):
                await interaction.followup.send(
                    err or "No render trace found.",
                    ephemeral=True,
                    allowed_mentions=ui.NONE,
                )
            return
        tab: DebugTab = "warnings" if visual else "diagnostics"
        view = self.build_debug_view(
            trace,
            owner_id=interaction.user.id,
            initial_tab=tab,
            overlay_png=png if visual else None,
            preview_png=None if visual else png,
        )
        if visual and png is not None:
            view.overlay_status = (
                "🎯 **Visual Debug Overlay** — red dashed = outer bounds, "
                "cyan dotted = content/margin box, solid bar = TeX `\\overfullrule`."
            )
            view.build()
        with contextlib.suppress(discord.HTTPException):
            await interaction.followup.send(
                view=view,
                files=view.make_initial_files(),
                ephemeral=True,
                allowed_mentions=ui.NONE,
            )

    async def _dispatch_math_subcommand(
        self,
        expr: str,
        *,
        mode: str,
        user_id: int,
        attached_text: str,
        visual_debug: bool,
    ) -> MathRenderOutput | None:
        low = expr.strip().casefold()
        if low in {"style", "styles", "theme", "themes", "font", "fonts"}:
            return MathRenderOutput(card=await self.build_style_studio(user_id))
        if low in {"macro", "macros"} or low.startswith(("macro ", "macros ")):
            rest = expr.strip().split(None, 1)[1] if " " in expr.strip() else "list"
            return MathRenderOutput(card=self._handle_macro_subcommand(user_id, rest))
        if low == "preamble" or low.startswith("preamble "):
            rest = expr.strip().split(None, 1)[1] if " " in expr.strip() else "show"
            return MathRenderOutput(
                card=await self._handle_preamble_subcommand(
                    user_id, mode, rest, attached_text=attached_text
                )
            )
        if low == "debug" or low.startswith(("debug ", "debug\n")):
            rest = expr.strip()[5:].strip()
            tr, png, err = await self.resolve_or_compile_debug_trace(
                user_id,
                target=rest,
                mode=mode,
                formula=attached_text if attached_text and not rest else "",
                visual_debug=visual_debug,
            )
            if err is not None or tr is None:
                return MathRenderOutput(error=err or "No render trace found.")
            dview = self.build_debug_view(
                tr,
                owner_id=user_id,
                initial_tab="warnings" if visual_debug else "diagnostics",
                overlay_png=png if visual_debug else None,
                preview_png=None if visual_debug else png,
            )
            return MathRenderOutput(debug_view=dview, trace=tr, engine=tr.engine)
        return None

    async def run_math_render(
        self,
        raw_input: str,
        *,
        mode: str,
        user_id: int | None = None,
        theme: str | None = None,
        math_font: str | None = None,
        text_font: str | None = None,
        attached_text: str = "",
        raw_discord_content: str = "",
        visual_debug: bool = False,
        bypass_cache: bool = False,
    ) -> MathRenderOutput:
        """Render LaTeX/Typst to bare PNG pages (or config/debug view / error)."""
        flag_t, flag_m, flag_f, expr = parse_style_flags(raw_input)
        sub_out = await self._dispatch_math_subcommand(
            expr,
            mode=mode,
            user_id=user_id or 0,
            attached_text=attached_text,
            visual_debug=visual_debug,
        )
        if sub_out is not None:
            return sub_out

        source_text = attached_text if attached_text and not expr.strip() else expr
        if attached_text and expr.strip():
            source_text = f"{expr}\n{attached_text}"
        if not source_text.strip():
            return MathRenderOutput(card=await self.build_style_studio(user_id or 0))

        style = self.user_math_style(
            user_id,
            theme=theme or flag_t,
            math_font=math_font or flag_m,
            text_font=text_font or flag_f,
        )
        macros = (
            self.search_store.list_user_macros(user_id) if user_id is not None else {}
        )
        user_preamble = (
            self.search_store.get_user_preamble(user_id, mode)
            if user_id is not None
            else ""
        )
        try:
            res = await render_math_pipeline(
                source_text,
                mode=mode,
                style=style,
                macros=macros,
                user_preamble=user_preamble,
                cache_dir=self.math_cache_dir,
                raw_discord_content=raw_discord_content or raw_input,
                attached_text=attached_text,
                user_id=user_id,
                visual_debug=visual_debug,
                bypass_cache=bypass_cache,
            )
        except MathRenderError as exc:
            trace = exc.trace if isinstance(exc.trace, RenderTrace) else None
            if trace is not None:
                self.render_traces.put(trace)
                return MathRenderOutput(
                    error=format_primary_diagnostic(trace, include_debug_hint=True),
                    engine=trace.engine,
                    trace=trace,
                )
            return MathRenderOutput(error=str(exc))
        trace = res.trace
        if trace is not None:
            self.render_traces.put(trace)
        return MathRenderOutput(png_pages=res.pages, engine=res.engine, trace=trace)

    async def run_math_render_card(
        self,
        raw_input: str,
        *,
        mode: str,
        user_id: int | None = None,
        theme: str | None = None,
        math_font: str | None = None,
        text_font: str | None = None,
    ) -> ui.Card:
        """Backward-compatible wrapper returning a card (used for config/tests)."""
        out = await self.run_math_render(
            raw_input,
            mode=mode,
            user_id=user_id,
            theme=theme,
            math_font=math_font,
            text_font=text_font,
        )
        if out.card is not None:
            return out.card
        if out.error is not None:
            return ui.card(f"📐 {out.error}", ui.ART)
        flag_t, flag_m, flag_f, expr = parse_style_flags(raw_input)
        style = self.user_math_style(
            user_id,
            theme=theme or flag_t,
            math_font=math_font or flag_m,
            text_font=text_font or flag_f,
        )
        return MathRenderCard(
            raw_input=expr,
            mode=mode,
            style=style,
            macros={},
            cache_dir=self.math_cache_dir,
            result=RenderResult(pages=out.png_pages, engine=out.engine, compile_ms=0),
        )

    def _track_render_reply(
        self,
        trigger_id: int,
        reply_msg: discord.Message | None,
        *,
        trace: RenderTrace | None = None,
    ) -> None:
        if trace is not None:
            self.render_traces.bind_messages(
                trace,
                trigger_message_id=trigger_id or None,
                reply_message_id=reply_msg.id if reply_msg is not None else None,
            )
        if reply_msg is None or not trigger_id:
            return
        self._recent_renders[trigger_id] = reply_msg
        self._recent_renders.move_to_end(trigger_id)
        while len(self._recent_renders) > 200:
            self._recent_renders.popitem(last=False)

    async def _send_debug_view_output(
        self, ctx: commands.Context[commands.Bot], dview: MathDebugView
    ) -> discord.Message:
        files = dview.make_initial_files()
        try:
            sent = (
                await ctx.reply(view=dview, files=files, allowed_mentions=ui.NONE)
                if files
                else await ctx.reply(view=dview, allowed_mentions=ui.NONE)
            )
        except discord.HTTPException:
            sent = (
                await ctx.send(view=dview, files=files, allowed_mentions=ui.NONE)
                if files
                else await ctx.send(view=dview, allowed_mentions=ui.NONE)
            )
        dview.message = sent
        return sent

    @staticmethod
    async def _reply_or_send(
        ctx: commands.Context[commands.Bot],
        *,
        content: str | None = None,
        files: list[discord.File] | None = None,
    ) -> discord.Message:
        try:
            if content is not None:
                return await ctx.reply(content, allowed_mentions=ui.NONE)
            return await ctx.reply(files=files or [], allowed_mentions=ui.NONE)
        except discord.HTTPException:
            if content is not None:
                return await ctx.send(content, allowed_mentions=ui.NONE)
            return await ctx.send(files=files or [], allowed_mentions=ui.NONE)

    async def _send_math_output(
        self,
        ctx: commands.Context[commands.Bot],
        out: MathRenderOutput,
    ) -> discord.Message | None:
        if out.debug_view is not None:
            return await self._send_debug_view_output(ctx, out.debug_view)
        if out.card is not None:
            await ui.show(ctx, out.card, file=_card_initial_file(out.card))
            return out.card.message
        if out.error is not None:
            return await self._reply_or_send(ctx, content=out.error[:1950])
        files = out.make_files()
        return await self._reply_or_send(ctx, files=files) if files else None

    async def _edit_reply_with_output(
        self, reply_msg: discord.Message, out: MathRenderOutput
    ) -> None:
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            if out.png_pages:
                await reply_msg.edit(
                    content="",
                    attachments=out.make_files(),
                    view=None,
                    allowed_mentions=ui.NONE,
                )
            elif out.error is not None:
                await reply_msg.edit(
                    content=out.error[:1950],
                    attachments=[],
                    view=None,
                    allowed_mentions=ui.NONE,
                )
            elif out.debug_view is not None:
                await reply_msg.edit(
                    content=None,
                    view=out.debug_view,
                    attachments=out.debug_view.make_initial_files(),
                    allowed_mentions=ui.NONE,
                )
                out.debug_view.message = reply_msg
            elif out.card is not None:
                initial_file = _card_initial_file(out.card)
                files = [initial_file] if initial_file is not None else []
                await reply_msg.edit(
                    content=None,
                    view=out.card,
                    attachments=files,
                    allowed_mentions=ui.NONE,
                )
                out.card.message = reply_msg

    @commands.Cog.listener("on_message_edit")
    async def on_math_message_edit(
        self, before: discord.Message, after: discord.Message
    ) -> None:
        if after.author.bot or before.content == after.content:
            return
        reply_msg = self._recent_renders.get(after.id)
        if reply_msg is None or not can_post(after.channel):
            return
        mode, payload = _parse_math_edit_prefix(after.content)
        if mode is None:
            return
        try:
            inline, extra = await extract_message_source(after, payload)
        except MathRenderError as exc:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await reply_msg.edit(
                    content=str(exc)[:1950],
                    attachments=[],
                    view=None,
                    allowed_mentions=ui.NONE,
                )
            return
        out = await self.run_math_render(
            inline,
            mode=mode,
            user_id=after.author.id,
            attached_text=extra,
            raw_discord_content=after.content,
        )
        if out.trace is not None:
            self.render_traces.bind_messages(
                out.trace,
                trigger_message_id=after.id,
                reply_message_id=reply_msg.id,
            )
        await self._edit_reply_with_output(reply_msg, out)

    @commands.Cog.listener("on_message_delete")
    async def on_math_message_delete(self, message: discord.Message) -> None:
        reply_msg = self._recent_renders.pop(message.id, None)
        if reply_msg is None:
            return
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await reply_msg.delete()

    async def run_search_card(
        self,
        raw_query: str,
        *,
        channel: object,
        forced_source: str | None = None,
        user_id: int | None = None,
    ) -> ui.Card:
        try:
            response = await self.engine.search(
                raw_query,
                is_nsfw_channel=is_channel_nsfw(channel),
                forced_source=forced_source or None,
            )
        except NSFWRequiredError as exc:
            return ui.card(f"🔞 {exc}", ui.ART)
        except SearchError as exc:
            return ui.card(f"🔍 {exc}", ui.ART)
        style = self.user_math_style(user_id)
        initial_png: bytes | None = None
        if response.hits and should_auto_render_hit(response.hits[0]):
            formulas = extract_hit_formulas(response.hits[0])
            if formulas:
                initial_png = await render_typst_png(
                    formulas, style=style, cache_dir=self.math_cache_dir
                )
        return build_search_card(
            response,
            cache_dir=self.math_cache_dir,
            initial_png=initial_png,
            style=style,
            search_store=self.search_store,
        )

    @commands.command(
        name="s",
        aliases=["search"],
        brief="Search math, CS, physics, and reference databases (plus SymPy CAS).",
        help=(
            "Search math, CS, and reference databases "
            "(plus local SymPy CAS and NSFW-only `!ud`).\n"
            "Sources: OEIS, LMFDB, π-Base, Stacks, nLab, Loogle, arXiv, zbMATH, "
            "DLMF, GroupNames, Wiki, and more.\n"
            "Examples: `?s A000108`, `?s compact + ~metrizable`, `?s Tag 001A`, "
            "`?s integrate x^2*exp(x) dx`, `?s sources`."
        ),
    )
    async def universal_search(
        self, ctx: commands.Context[commands.Bot], *, query: str = ""
    ) -> None:
        cleaned = query.strip()
        if not cleaned or cleaned.casefold() in {"sources", "help", "status"}:
            await ui.show(ctx, build_sources_card(self.engine))
            return

        if cleaned.casefold().startswith("sync"):
            if not await self.bot.is_owner(ctx.author):
                await ui.show(
                    ctx,
                    ui.card("Only the bot owner can run `?s sync`.", ui.ART),
                )
                return
            parts = cleaned.split()
            if len(parts) == 2 and parts[1].casefold() == "all":
                targets = list(ALL_SYNC_SOURCES)
            elif len(parts) > 1:
                targets = parts[1:]
            else:
                targets = [
                    "stacks",
                    "nlab",
                    "pibase",
                    "adjectives",
                    "rmzoo",
                    "czoo",
                    "isgci",
                ]
            lines = ["🔄 **Tier A Dump Sync Results**"]
            for src in targets:
                try:
                    cnt, detail = await self.engine.sync_source(src)
                    lines.append(
                        f"• **{src}**: indexed **{cnt:,}** entries (`{detail}`)"
                    )
                except SearchError as exc:
                    lines.append(f"• **{src}**: failed ({exc})")
            await ui.show(ctx, ui.card("\n".join(lines), ui.ART))
            return

        card = await self.run_search_card(
            cleaned, channel=ctx.channel, user_id=ctx.author.id
        )
        initial_file = (
            card.make_initial_file() if isinstance(card, SearchCard) else None
        )
        await ui.show(ctx, card, file=initial_file)

    async def _run_math_command(
        self, ctx: commands.Context[commands.Bot], mode: str, formula: str
    ) -> None:
        try:
            inline, extra = await extract_message_source(ctx.message, formula)
        except MathRenderError as exc:
            msg = await self._send_math_output(ctx, MathRenderOutput(error=str(exc)))
            self._track_render_reply(ctx.message.id, msg)
            return
        out = await self.run_math_render(
            inline,
            mode=mode,
            user_id=ctx.author.id,
            attached_text=extra,
            raw_discord_content=ctx.message.content,
        )
        msg = await self._send_math_output(ctx, out)
        self._track_render_reply(ctx.message.id, msg, trace=out.trace)

    @commands.command(
        name="tex",
        aliases=["latex"],
        brief="Render LaTeX (text mode by default) directly as clean PNG image(s).",
        help=(
            "Render LaTeX in text mode (`$...$` for inline math, `$$...$$`/`\\[...\\]` "
            "or environments for display math/diagrams) directly as plain PNGs.\n"
            "Supports long documents (attach `.tex` up to 64 KB, fenced code blocks, "
            "full `\\documentclass` pastes, reply-to-message, edit-in-place).\n"
            "Config: `?tex style` (themes/fonts), `?tex preamble set …` (no approval "
            "needed), `?tex macro add \\R \\mathbb{R}`, `?tex debug [formula|id]`."
        ),
    )
    async def render_latex_cmd(
        self, ctx: commands.Context[commands.Bot], *, formula: str = ""
    ) -> None:
        await self._run_math_command(ctx, "latex", formula)

    @commands.command(
        name="typst",
        aliases=["typ"],
        brief="Render Typst (text mode by default) directly as clean PNG image(s).",
        help=(
            "Render native Typst in text mode (`$...$` for math, `= Heading`, "
            "`#diagram(...)`, `#prooftree(...)`) directly as plain PNG image(s).\n"
            "Supports long `.typ` file uploads (up to 64 KB), edit-in-place, "
            "`?typst style`, `?typst preamble set …`, `?typst debug [formula|id]`."
        ),
    )
    async def render_typst_cmd(
        self, ctx: commands.Context[commands.Bot], *, formula: str = ""
    ) -> None:
        await self._run_math_command(ctx, "typst", formula)

    @commands.command(
        name="debug",
        aliases=["texdebug", "typstdebug"],
        brief="Inspect LaTeX/Typst diagnostics, warnings, wrapped source, and layout.",
        help=(
            "Open the interactive LaTeX & Typst render debugger for your most recent "
            "render, a replied-to message, link/ID, or trace ID (`r-xxxxxxxx`).\n"
            "Tip: Use `/debug` or right-click any render → Apps → **Debug Render** "
            "for a private ephemeral view with bbox overlays and edit-in-place."
        ),
    )
    async def debug_render_cmd(
        self, ctx: commands.Context[commands.Bot], *, target: str = ""
    ) -> None:
        ref_msg: discord.Message | None = None
        if not target.strip() and ctx.message.reference is not None:
            resolved = ctx.message.reference.resolved
            if isinstance(resolved, discord.Message):
                ref_msg = resolved
            elif ctx.message.reference.message_id is not None:
                with contextlib.suppress(discord.NotFound, discord.HTTPException):
                    ref_msg = await ctx.channel.fetch_message(
                        ctx.message.reference.message_id
                    )
        tr, png, err = await self.resolve_or_compile_debug_trace(
            ctx.author.id,
            target=target,
            channel=ctx.channel,
            message=ref_msg,
            visual_debug=False,
        )
        if err is not None or tr is None:
            await self._send_math_output(
                ctx, MathRenderOutput(error=err or "No render trace found.")
            )
            return
        view = self.build_debug_view(
            tr,
            owner_id=ctx.author.id,
            initial_tab="diagnostics",
            preview_png=png,
        )
        await self._send_math_output(ctx, MathRenderOutput(debug_view=view, trace=tr))
