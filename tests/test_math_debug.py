"""Fault-injection, redaction, conformance, and end-to-end tests for math debug."""

from __future__ import annotations

import asyncio
import signal
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import discord

from friendbot.app import FriendBot
from friendbot.math_debug import (
    EngineDiagnostic,
    RenderTrace,
    RenderTraceStore,
    SourceLineMap,
    StageTiming,
    classify_exit_signal,
    detect_input_anomalies,
    parse_latex_log,
    parse_typst_diagnostics,
    redact_debug_text,
    safe_code_block,
)
from friendbot.math_debug_ui import (
    DEBUG_TABS,
    MathDebugView,
    build_trace_log_files,
    infer_message_render_spec,
    parse_debug_target,
    render_debug_tab_text,
    validate_debug_view_conformance,
)
from friendbot.math_engine import render_math_pipeline, resolve_render_toolchain
from friendbot.math_themes import MathRenderError, resolve_math_style
from friendbot.search import Search
from friendbot.storage import Store


def _fake_interaction(user_id: int = 42, channel_id: int = 777) -> SimpleNamespace:
    channel = SimpleNamespace(id=channel_id, guild=None)
    response = SimpleNamespace(
        defer=AsyncMock(),
        send_message=AsyncMock(),
        edit_message=AsyncMock(),
        send_modal=AsyncMock(),
        is_done=lambda: False,
    )
    followup = SimpleNamespace(send=AsyncMock())
    return SimpleNamespace(
        user=SimpleNamespace(id=user_id, bot=False),
        channel=channel,
        guild=None,
        response=response,
        followup=followup,
        edit_original_response=AsyncMock(),
    )


class MathDebugTests(unittest.TestCase):
    def test_live_fault_injection_remapping_warnings_and_visual_overlays(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                cache = Path(tmp) / "cache"
                nord = resolve_math_style(theme="nord", math_font="stix")

                # 1. Typst error at exact user line 3, col 1 + hints/origin
                typ_bad = "First line $x + 1$.\nSecond line $y^2$.\n#no_such_ident_xyz"
                with self.assertRaises(MathRenderError) as cm_typ:
                    await render_math_pipeline(
                        typ_bad, mode="typst", style=nord, cache_dir=cache
                    )
                tr_typ = cm_typ.exception.trace
                assert isinstance(tr_typ, RenderTrace)
                assert tr_typ.status == "error"
                assert tr_typ.fault_stage == "compile"
                assert tr_typ.errors
                assert tr_typ.errors[0].origin == "user"
                assert tr_typ.errors[0].user_line == 3
                assert tr_typ.errors[0].user_col == 1
                assert "no_such_ident_xyz" in tr_typ.errors[0].source_excerpt

                # 2. Typst error inside user preamble -> attributed to user_preamble
                with self.assertRaises(MathRenderError) as cm_tpre:
                    await render_math_pipeline(
                        "Body $x + 1$.",
                        mode="typst",
                        style=nord,
                        user_preamble="#let good = 1\n#let bad = undefined_pre_sym",
                        cache_dir=None,
                    )
                tr_tpre = cm_tpre.exception.trace
                assert isinstance(tr_tpre, RenderTrace)
                assert tr_tpre.fault_stage == "preamble"
                assert tr_tpre.errors
                assert tr_tpre.errors[0].origin == "user_preamble"
                assert tr_tpre.errors[0].user_line == 2

                # 3. Typst call-stack trace preserved & remapped
                typ_trace_src = (
                    "#let inner(x) = x + nope_var\n#let outer(x) = inner(x)\n#outer(1)"
                )
                with self.assertRaises(MathRenderError) as cm_tstack:
                    await render_math_pipeline(
                        typ_trace_src, mode="typst", style=nord, cache_dir=None
                    )
                tr_stack = cm_tstack.exception.trace
                assert isinstance(tr_stack, RenderTrace)
                assert tr_stack.errors[0].user_line == 1
                assert tr_stack.errors[0].trace

                # 4a. XeLaTeX error at exact user line 3 -> remapped from full .log
                tex_thm_bad = (
                    "\\begin{theorem}\n"
                    "Line one $a = b$.\n"
                    "Line two $\\undefinedmacroname$.\n"
                    "\\end{theorem}"
                )
                with self.assertRaises(MathRenderError) as cm_tex:
                    await render_math_pipeline(
                        tex_thm_bad, mode="latex", style=nord, cache_dir=cache
                    )
                tr_tex = cm_tex.exception.trace
                assert isinstance(tr_tex, RenderTrace)
                assert tr_tex.engine == "XeLaTeX"
                assert tr_tex.fault_stage == "compile"
                assert tr_tex.errors
                assert tr_tex.errors[0].origin == "user"
                assert tr_tex.errors[0].user_line == 3
                assert "undefinedmacroname" in tr_tex.errors[0].source_excerpt
                assert "-file-line-error" in tr_tex.invocation_argv
                # Zero host path leaks in redacted logs
                home_s = str(Path.home())
                assert home_s not in tr_tex.redacted_log
                assert "/nix/store/" not in tr_tex.redacted_log
                assert "/tmp/capy-" not in tr_tex.redacted_log

                # 4b. Inside align*, TeX reports \end{align*} + our hint pins line 3
                tex_align_bad = (
                    "\\begin{align*}\n"
                    "a &= b \\\\\n"
                    "c &= \\undefinedmacroname\n"
                    "\\end{align*}"
                )
                with self.assertRaises(MathRenderError) as cm_align:
                    await render_math_pipeline(
                        tex_align_bad, mode="latex", style=nord, cache_dir=cache
                    )
                tr_align = cm_align.exception.trace
                assert isinstance(tr_align, RenderTrace)
                assert tr_align.errors
                assert tr_align.errors[0].user_line == 4
                assert any("line 3" in h for h in tr_align.errors[0].hints)

                # 5. XeLaTeX silent warnings on OK compile (Overfull + Missing char)
                tex_warn = (
                    "\\begin{theorem}\n"
                    "Wide box: \\hbox to 600pt{overflowing content} and glyph 𓀀.\n"
                    "\\end{theorem}"
                )
                res_warn = await render_math_pipeline(
                    tex_warn, mode="latex", style=nord, cache_dir=None
                )
                tr_warn = res_warn.trace
                assert isinstance(tr_warn, RenderTrace)
                assert tr_warn.status == "ok"
                assert tr_warn.pdf_page_boxes
                codes = {w.code for w in tr_warn.warnings}
                assert "overfull-hbox" in codes
                assert "missing-char" in codes

                # 6. MiTeX -> XeLaTeX fallback records BOTH stages in trace
                res_fb = await render_math_pipeline(
                    r"Check $\mathclap{x+y}$ fallback.",
                    mode="latex",
                    style=nord,
                    cache_dir=None,
                )
                assert res_fb.trace is not None
                stage_names = [s.stage for s in res_fb.trace.stages]
                assert any("mitex" in s for s in stage_names)

                # 7. Visual debug overlay renders cleanly for both Typst and XeLaTeX
                res_typ_norm = await render_math_pipeline(
                    "Normal $x^2 + y^2 = z^2$.",
                    mode="typst",
                    style=nord,
                    cache_dir=cache,
                )
                res_typ_vis = await render_math_pipeline(
                    "Normal $x^2 + y^2 = z^2$.",
                    mode="typst",
                    style=nord,
                    cache_dir=cache,
                    visual_debug=True,
                )
                assert res_typ_vis.trace is not None
                assert res_typ_vis.trace.visual_debug is True
                assert res_typ_vis.pages[0] != res_typ_norm.pages[0]

                res_tex_norm = await render_math_pipeline(
                    r"\begin{align*} x &= 1 + 2 \end{align*}",
                    mode="latex",
                    style=nord,
                    cache_dir=cache,
                )
                res_tex_vis = await render_math_pipeline(
                    r"\begin{align*} x &= 1 + 2 \end{align*}",
                    mode="latex",
                    style=nord,
                    cache_dir=cache,
                    visual_debug=True,
                )
                assert res_tex_vis.trace is not None
                assert res_tex_vis.trace.visual_debug is True
                assert res_tex_vis.trace.engine == "XeLaTeX"
                assert res_tex_vis.pages[0] != res_tex_norm.pages[0]

                # 8. Cache hit still populates a full RenderTrace with wrapper
                res_cached = await render_math_pipeline(
                    "Normal $x^2 + y^2 = z^2$.",
                    mode="typst",
                    style=nord,
                    cache_dir=cache,
                )
                assert res_cached.cached is True
                assert res_cached.trace is not None
                assert res_cached.trace.cached is True
                assert res_cached.trace.wrapped_source
                assert res_cached.trace.page_dimensions

                # 9. Oversized canvas classified as `bounds`
                with self.assertRaises(MathRenderError) as cm_bounds:
                    await render_math_pipeline(
                        "#box(height: 50000pt)[x]", mode="typst", style=nord
                    )
                assert cm_bounds.exception.trace is not None
                assert cm_bounds.exception.trace.fault_stage == "bounds"

        asyncio.run(_run())

    def test_sandbox_timeout_oom_and_rasterizer_fault_classification(self) -> None:
        assert classify_exit_signal(-int(signal.SIGKILL)) == ("sandbox_oom", "SIGKILL")
        assert classify_exit_signal(137) == ("sandbox_oom", "SIGKILL")
        assert classify_exit_signal(-int(signal.SIGXCPU)) == (
            "sandbox_timeout",
            "SIGXCPU",
        )
        assert classify_exit_signal(152) == ("sandbox_timeout", "SIGXCPU")

        async def _run() -> None:
            tc = await resolve_render_toolchain()
            nord = resolve_math_style(theme="nord")

            # Simulated timeout -> sandbox_timeout
            with (
                patch(
                    "friendbot.math_engine._run_sandboxed_traced",
                    new=AsyncMock(return_value=(-9, "", "", 8001, True)),
                ),
                self.assertRaises(MathRenderError) as cm_to,
            ):
                await render_math_pipeline(
                    "$x + 1$", mode="typst", style=nord, bypass_cache=True
                )
            assert cm_to.exception.trace is not None
            assert cm_to.exception.trace.fault_stage == "sandbox_timeout"
            assert cm_to.exception.trace.errors[0].origin == "sandbox"

            # Simulated OOM (exit 137) -> sandbox_oom
            with (
                patch(
                    "friendbot.math_engine._run_sandboxed_traced",
                    new=AsyncMock(return_value=(137, "", "", 412, False)),
                ),
                self.assertRaises(MathRenderError) as cm_oom,
            ):
                await render_math_pipeline(
                    "$x + 1$", mode="typst", style=nord, bypass_cache=True
                )
            assert cm_oom.exception.trace is not None
            assert cm_oom.exception.trace.fault_stage == "sandbox_oom"

            # Simulated pdftoppm rasterizer failure -> rasterize
            if tc.xelatex_bin and tc.pdftoppm_bin:
                orig_run = __import__(
                    "friendbot.math_engine", fromlist=["_run_sandboxed_traced"]
                )._run_sandboxed_traced

                async def _fail_ppm(cmd, **kwargs):
                    if cmd and Path(cmd[0]).name == "pdftoppm":
                        return (1, "", "Syntax Error: corrupted pdf stream", 12, False)
                    return await orig_run(cmd, **kwargs)

                with (
                    patch("friendbot.math_engine._run_sandboxed_traced", new=_fail_ppm),
                    self.assertRaises(MathRenderError) as cm_rast,
                ):
                    await render_math_pipeline(
                        r"\begin{align*} x &= 1 \end{align*}",
                        mode="latex",
                        style=nord,
                        bypass_cache=True,
                    )
                assert cm_rast.exception.trace is not None
                assert cm_rast.exception.trace.fault_stage == "rasterize"
                assert any(
                    d.origin == "rasterizer" for d in cm_rast.exception.trace.errors
                )

        asyncio.run(_run())

    def test_input_anomalies_redaction_and_discord_payload_fuzzing(self) -> None:
        # 1. Input anomalies: zero-width, smart quotes, \_ escape, unbalanced $ & \begin
        dirty_tex = (
            "Let $x\u200b_1 = “hi”$ and $\\_foo\n\\begin{align}\na &= b\n\\end{gather}"
        )
        anoms = detect_input_anomalies(dirty_tex, dirty_tex, mode="latex")
        codes = {a.code for a in anoms}
        assert "invisible-char" in codes
        assert "smart-quote" in codes
        assert "discord-escape" in codes
        assert "unbalanced-dollar" in codes
        assert "env-mismatch" in codes

        # 2. Strict path & secret redaction
        fake_sb = "/private/var/folders/ab/cd/T/capy-tex-secret123"
        fake_fd = (
            "/nix/store/0123456789abcdef0123456789abcdef-capybot-typst-fonts"
            "/share/fonts"
        )
        raw_log = (
            f"This is XeTeX in {fake_sb}/doc.tex\n"
            f"FONTCONFIG_FILE={fake_sb}/fonts.conf\n"
            f"HOME={Path.home()}/secret_dir\n"
            f"DISCORD_TOKEN=super-secret-token-value\n"
            f"font at {fake_fd}/STIXTwoMath.otf\n"
            f"pkg at /nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-texlive-2025/tex\n"
        )
        redacted = redact_debug_text(raw_log, sandbox_dir=fake_sb, font_dir=fake_fd)
        assert "secret123" not in redacted
        assert str(Path.home()) not in redacted
        assert "super-secret-token-value" not in redacted
        assert "0123456789abcdef0123456789abcdef" not in redacted
        assert "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" not in redacted
        assert "doc.tex" in redacted
        assert "<fonts>" in redacted
        assert "<nix>/texlive-2025" in redacted

        # 3. Payload conformance fuzzing with 120 KB log + nested triple backticks
        nasty_src = "```tex\n" + ("$x + ``` + y$\n" * 400) + "```"
        huge_log = "doc.tex:42: Error with ``` nested fence ```\n" * 3000
        assert len(huge_log) > 120_000
        fenced = safe_code_block(
            "before ``` middle ``` after", lang="tex", max_chars=200
        )
        assert fenced.count("```") == 2

        trace = RenderTrace(
            render_id="r-fuzz0001",
            created_at=100.0,
            mode="latex",
            engine="XeLaTeX",
            status="error",
            fault_stage="compile",
            style_summary="Nord · STIX Two Math + Inter",
            raw_discord_content=nasty_src,
            extracted_snippet=nasty_src,
            wrapped_source=nasty_src,
            line_map=SourceLineMap(1, 400),
            input_anomalies=anoms,
            diagnostics=tuple(
                EngineDiagnostic(
                    severity="error" if i < 10 else "warning",
                    origin="user",
                    code="tex-error",
                    message=f"Error #{i} with ``` backticks ``` " + ("z" * 180),
                    user_line=i + 1,
                    source_excerpt="bad ``` line " + ("x" * 150),
                    hints=("Try escaping ``` fences.",),
                    trace=("frame 1", "frame 2", "frame 3"),
                )
                for i in range(18)
            ),
            stages=(
                StageTiming("validate", 1, True, detail="ok"),
                StageTiming("xelatex", 240, False, exit_code=1, detail="failed"),
            ),
            redacted_log=redact_debug_text(huge_log),
            error_summary="Fatal compile error with ```",
            total_ms=245,
        )

        async def _verify_view() -> None:
            view = MathDebugView(trace, owner_id=42)
            problems = validate_debug_view_conformance(view)
            assert problems == [], problems
            for tab_key, _, _ in DEBUG_TABS:
                txt = render_debug_tab_text(trace, tab_key)
                assert len(txt) <= 4000
                assert txt.count("```") % 2 == 0
                assert str(Path.home()) not in txt
            files = build_trace_log_files(trace)
            assert len(files) == 2
            log_payload = files[0].fp.read().decode("utf-8")
            assert "=== Redacted Compiler Log ===" in log_payload
            assert len(log_payload) > 100_000

        asyncio.run(_verify_view())

    def test_parsers_and_target_helpers(self) -> None:
        # Target parsing
        assert parse_debug_target("r-deadbeef").render_id == "r-deadbeef"
        link = parse_debug_target(
            "https://discord.com/channels/111/222/333444555666777888"
        )
        assert link.channel_id == 222
        assert link.message_id == 333444555666777888
        assert parse_debug_target("333444555666777888").message_id == 333444555666777888

        # Message mode inference
        assert infer_message_render_spec("?tex $x^2$") == ("latex", "$x^2$")
        assert infer_message_render_spec("?typst #let x = 1") == ("typst", "#let x = 1")
        assert infer_message_render_spec("```typst\n$a + b$\n```")[0] == "typst"

        # Trace store lookup & TTL eviction
        now = time.monotonic()
        store = RenderTraceStore(max_items=10, ttl_s=10.0)
        tr = RenderTrace(
            render_id="r-11112222",
            created_at=now,
            mode="latex",
            engine="XeLaTeX",
            status="ok",
            user_id=99,
        )
        store.put(tr, trigger_message_id=5001, reply_message_id=5002)
        store._prune(now=now + 5.0)
        assert store.get_by_id("r-11112222") is tr
        assert store.get_by_message(5001) is tr
        assert store.get_by_message(5002) is tr
        store._prune(now=now + 20.0)
        assert "r-11112222" not in store._by_id
        assert 5001 not in store._by_message

        # Synthetic TeX & Typst parser checks
        lmap = SourceLineMap(
            user_start=31, user_end=34, user_preamble_start=20, user_preamble_end=22
        )
        tex_log = (
            "doc.tex:32: Undefined control sequence.\n"
            "l.32 \\badcmd\n"
            "Overfull \\hbox (12.5pt too wide) in paragraph at lines 33--33\n"
            "Missing character: There is no ☃ (U+2603) in font Inter!\n"
        )
        tex_diags = parse_latex_log(
            tex_log,
            user_text="ok\n\\badcmd\nwide\nsnowman",
            line_map=lmap,
        )
        assert tex_diags[0].severity == "error" and tex_diags[0].user_line == 2
        assert any(d.code == "overfull-hbox" and d.user_line == 3 for d in tex_diags)
        assert any(d.code == "missing-char" for d in tex_diags)

        typ_stderr = (
            "warning: unused variable\n"
            "  ┌─ doc.typ:31:5\n"
            "error: unknown variable: foo\n"
            "  ┌─ doc.typ:33:2\n"
            "  = hint: did you mean `for`?\n"
        )
        typ_diags = parse_typst_diagnostics(
            typ_stderr,
            user_text="line1\nline2\n#foo\nline4",
            line_map=lmap,
        )
        assert len(typ_diags) == 2
        assert typ_diags[0].severity == "warning" and typ_diags[0].user_line == 1
        assert typ_diags[1].severity == "error" and typ_diags[1].user_line == 3
        assert typ_diags[1].user_col == 2
        assert typ_diags[1].hints == ("did you mean `for`?",)

    def test_end_to_end_discord_commands_context_menu_and_modal_fix_loop(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                bot_store = Store(Path(tmp) / "bot.db")
                bot = FriendBot(bot_store)
                await bot.setup_hook()
                try:
                    # 1. Verify command, slash, and Message Context Menu registration
                    cmd_names = {c.name for c in bot.commands}
                    assert {"tex", "typst", "debug"} <= cmd_names
                    tree_cmds = bot.tree.get_commands()
                    slash_names = {
                        c.name
                        for c in tree_cmds
                        if not isinstance(c, discord.app_commands.ContextMenu)
                    }
                    ctx_names = {
                        c.name
                        for c in tree_cmds
                        if isinstance(c, discord.app_commands.ContextMenu)
                    }
                    assert {"tex", "typst", "debug"} <= slash_names
                    assert "Debug Render" in ctx_names

                    assert isinstance(bot.search, Search)

                    # 2. Failed render stores trace and binds message IDs
                    out = await bot.search.run_math_render(
                        "$x + 1$\n#unknown_sym_debug",
                        mode="typst",
                        user_id=42,
                        raw_discord_content="?typst $x + 1$\n#unknown_sym_debug",
                    )
                    assert out.error is not None
                    assert out.trace is not None
                    assert "Debug Render" in out.error
                    assert out.trace.render_id in out.error

                    fake_reply = SimpleNamespace(id=9002)
                    bot.search._track_render_reply(9001, fake_reply, trace=out.trace)  # type: ignore[arg-type]
                    assert bot.search.render_traces.get_by_message(9001) is out.trace
                    assert bot.search.render_traces.get_by_message(9002) is out.trace

                    # 3. Context menu on bot's reply opens ephemeral MathDebugView
                    inter_ctx = _fake_interaction(user_id=42)
                    target_msg = SimpleNamespace(
                        id=9002,
                        content=out.error,
                        attachments=[],
                        reference=None,
                    )
                    await bot.search.open_debug_from_context_menu(
                        inter_ctx,  # type: ignore[arg-type]
                        target_msg,  # type: ignore[arg-type]
                    )
                    inter_ctx.response.defer.assert_awaited_once_with(ephemeral=True)
                    inter_ctx.followup.send.assert_awaited_once()
                    send_kw = inter_ctx.followup.send.call_args.kwargs
                    assert send_kw["ephemeral"] is True
                    view = send_kw["view"]
                    assert isinstance(view, MathDebugView)
                    assert view.trace.render_id == out.trace.render_id

                    # 4. Tight-loop Modal edit fixes error and enables Post PNG
                    inter_modal = _fake_interaction(user_id=42)
                    await view.apply_modal_edit(
                        inter_modal,  # type: ignore[arg-type]
                        mode="typst",
                        source="$x + 1$\n$y^2 + 2$",
                    )
                    assert view.trace.status == "ok"
                    assert "errors `1 → 0`" in view.diff_note
                    assert len(view.edited_pages) == 1
                    assert view.edited_pages[0].startswith(b"\x89PNG\r\n\x1a\n")

                    # 5. Visual Overlay renders annotated PNG & opens warnings tab
                    inter_vis = _fake_interaction(user_id=42)
                    await view.run_visual_overlay(inter_vis)  # type: ignore[arg-type]
                    assert view.tab == "warnings"
                    assert view.overlay_png is not None
                    assert view.overlay_png.startswith(b"\x89PNG\r\n\x1a\n")
                    assert validate_debug_view_conformance(view) == []

                    # 6. `/debug` with visual=True works ephemerally for last render
                    inter_slash = _fake_interaction(user_id=42)
                    await bot.search.open_debug_from_slash(
                        inter_slash,  # type: ignore[arg-type]
                        visual=True,
                    )
                    slash_kw = inter_slash.followup.send.call_args.kwargs
                    assert slash_kw["ephemeral"] is True
                    assert isinstance(slash_kw["view"], MathDebugView)
                    assert slash_kw["view"].tab == "warnings"
                    assert slash_kw["files"]

                    # 7. `?typst debug <formula>` returns debug_view directly
                    out_sub = await bot.search.run_math_render(
                        "debug $a^2 + b^2 = c^2$", mode="typst", user_id=42
                    )
                    assert out_sub.debug_view is not None
                    assert out_sub.trace is not None
                    assert out_sub.trace.status == "ok"
                finally:
                    await bot.close()

        asyncio.run(_run())

    def test_stale_toolchain_caches_recover_after_gc(self) -> None:
        from friendbot import math_engine, search_cas, search_math, search_sources

        async def _run() -> None:
            # 1. Stale _TOOLCHAIN_CACHE at vanished /nix/store paths re-resolves
            stale = math_engine.RenderToolchain(
                typst_bin="/nix/store/00000000000000000000000000000000-typst/bin/typst",
                font_dir="/nix/store/00000000000000000000000000000000-fonts/share/fonts",
                xelatex_bin="/nix/store/00000000000000000000000000000000-texlive/bin/xelatex",
                pdftoppm_bin="/nix/store/00000000000000000000000000000000-poppler/bin/pdftoppm",
                pdfinfo_bin="/nix/store/00000000000000000000000000000000-poppler/bin/pdfinfo",
            )
            assert not math_engine._toolchain_is_live(stale)
            math_engine._TOOLCHAIN_CACHE = stale
            fresh = await resolve_render_toolchain()
            assert fresh is not stale
            assert fresh.typst_bin != stale.typst_bin
            assert fresh.typst_bin is not None

            # 2. TOCTOU FileNotFoundError triggers force re-resolve + retry
            nord = resolve_math_style(theme="nord")
            orig_run = math_engine._run_sandboxed_traced
            calls = 0

            async def _fail_once(cmd, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise FileNotFoundError(2, "No such file or directory", cmd[0])
                return await orig_run(cmd, **kwargs)

            with patch("friendbot.math_engine._run_sandboxed_traced", new=_fail_once):
                res = await render_math_pipeline(
                    "$x + 1$", mode="typst", style=nord, bypass_cache=True
                )
            assert calls == 2
            assert res.pages and res.pages[0].startswith(b"\x89PNG\r\n\x1a\n")

            # 3. Stale _TYPST_ENV_CACHE, _PDFTOTEXT_CACHE, and _CAS_PYTHON_CACHE recover
            vanished = "/nix/store/00000000000000000000000000000000-vanished/bin/tool"
            search_math._TYPST_ENV_CACHE = (vanished, "")
            tb, _ = await search_math._resolve_typst_env()
            assert tb != vanished

            search_sources._PDFTOTEXT_CACHE = vanished
            p2t = await search_sources._resolve_pdftotext()
            assert p2t != vanished

            search_cas._CAS_PYTHON_CACHE = vanished
            cas_py = await search_cas._resolve_cas_python()
            assert cas_py != vanished

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
