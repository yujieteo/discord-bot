import ast
import asyncio
import gc
import inspect
import os
import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import discord
from discord import app_commands
from discord.ext import commands

import bot as bot_entry
from friendbot import app, hub, menus, slash, ui
from friendbot import help as help_mod
from friendbot.storage import Store
from friendbot.storage_database import Database


def _make_not_found(code: int = 10062) -> discord.NotFound:
    resp = SimpleNamespace(status=404, reason="Not Found")
    return discord.NotFound(
        cast(Any, resp), {"code": code, "message": "Unknown interaction"}
    )


def _make_interaction(*, done: bool = False) -> MagicMock:
    interaction = MagicMock(spec=discord.Interaction)
    interaction.type = discord.InteractionType.component
    interaction.guild = MagicMock(id=1)
    interaction.channel = MagicMock(id=10, guild=interaction.guild)
    interaction.user = MagicMock(id=42)
    interaction.command = None
    interaction.response = MagicMock()
    interaction.response.is_done = MagicMock(return_value=done)
    interaction.response.send_message = AsyncMock()
    interaction.response.autocomplete = AsyncMock()
    interaction.followup = MagicMock()
    interaction.followup.send = AsyncMock()
    return interaction


class UIContractsTests(unittest.IsolatedAsyncioTestCase):
    async def test_single_source_of_truth_parity_and_retired_commands_absent(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "parity.db"
            with patch.dict(os.environ, {"DISCORD_BOT_DB": str(db)}):
                bot = app.build_bot()
                try:
                    await bot.setup_hook()
                    all_names: set[str] = set()
                    for cmd in bot.commands:
                        all_names.add(cmd.name)
                        all_names.update(cmd.aliases)

                    slash_names = {
                        sc.name
                        for sc in bot.tree.get_commands()
                        if not isinstance(sc, discord.app_commands.ContextMenu)
                    }

                    # 1. Zero retired commands remain registered anywhere.
                    leaked_prefix = all_names & app.RETIRED_COMMANDS
                    assert not leaked_prefix, f"Retired prefix leaked: {leaked_prefix}"
                    leaked_slash = slash_names & app.RETIRED_COMMANDS
                    assert not leaked_slash, f"Retired slash leaked: {leaked_slash}"

                    # 2. help.TOPICS covers every visible command with zero drift.
                    visible = {c.name for c in bot.commands if not c.hidden}
                    in_topics = {n for names in help_mod.TOPICS.values() for n in names}
                    assert in_topics == visible, (
                        f"extra={sorted(in_topics - visible)}, "
                        f"missing={sorted(visible - in_topics)}"
                    )
                    hc = help_mod.help_card(
                        [c for c in bot.commands if not c.hidden], bot.description
                    )
                    assert len(hc.pages) <= 10, f"Help grew to {len(hc.pages)} pages"
                    assert help_mod.OTHER not in hc.topics

                    # 3. Every action in hub.menu_card resolves to a live command.
                    mc = hub.menu_card(
                        voice_label="Heart",
                        filter_name="megaphone",
                        super_allowed=True,
                        super_on=True,
                    )
                    for idx in range(len(mc.pages)):
                        mc.page = idx
                        rows = mc.rows()
                        assert len(rows) <= 3, (
                            f"Menu page {idx} has {len(rows)} rows (cramped)"
                        )
                        button_rows = [
                            r
                            for r in rows
                            if r.children
                            and isinstance(r.children[0], discord.ui.Button)
                        ]
                        assert len(button_rows) == 1, (
                            f"Menu page {idx} split buttons across "
                            f"{len(button_rows)} rows"
                        )
                        assert len(button_rows[0].children) <= 5
                        for act in (*mc.page_actions[idx], *mc.picks[idx]):
                            head = act.command.split()[0]
                            assert head in all_names, (
                                f"Dead menu action {act.label!r} -> ?{act.command}"
                            )
                            assert len(act.label) <= 80
                            for fld in act.fields:
                                assert len(fld.label) <= 45
                                assert len(fld.hint) <= 100
                            if "Play Capy" in act.label:
                                assert act.command == "play capy"

                    assert menus.PLAY.command == "play capy"

                    # 4. Every surviving View/LayoutView in loaded cogs has on_timeout.
                    root = Path(__file__).resolve().parent.parent / "friendbot"
                    loaded_modules = {
                        inspect.getmodule(type(cog))
                        for cog in bot.cogs.values()
                        if inspect.getmodule(type(cog)) is not None
                    }
                    checked_files = {
                        Path(file_path)
                        for m in loaded_modules
                        if m is not None
                        and isinstance((file_path := getattr(m, "__file__", None)), str)
                    }
                    # Include companion UI modules used by loaded cogs.
                    for companion in (
                        "ui.py",
                        "priorities_ui.py",
                        "music_playlists.py",
                        "math_debug_ui.py",
                    ):
                        checked_files.add(root / companion)

                    missing_timeout: list[str] = []
                    for path in sorted(checked_files):
                        if not path.exists() or path.parent != root:
                            continue
                        tree = ast.parse(path.read_text(encoding="utf-8"))
                        for node in tree.body:
                            if not isinstance(node, ast.ClassDef):
                                continue
                            bases = [ast.unparse(b) for b in node.bases]
                            if not any(
                                b.endswith("View") or b.endswith("LayoutView")
                                for b in bases
                            ):
                                continue
                            methods = {
                                n.name
                                for n in node.body
                                if isinstance(
                                    n, (ast.FunctionDef, ast.AsyncFunctionDef)
                                )
                            }
                            if "on_timeout" not in methods:
                                missing_timeout.append(f"{path.name}:{node.name}")
                    assert not missing_timeout, (
                        f"Surviving views missing on_timeout: {missing_timeout}"
                    )
                finally:
                    await bot.close()

    async def test_pick_menu_clamps_to_discord_25_option_limit(self) -> None:
        many = [ui.Action(f"Item {i}", "menu") for i in range(40)]
        menu = ui.PickMenu(many, "Pick")
        assert len(menu.options) == 25
        assert len(menu.choices) == 25

    async def test_expire_view_disables_all_controls_and_edits_message(self) -> None:
        view = discord.ui.View(timeout=10.0)
        btn: discord.ui.Button[discord.ui.View] = discord.ui.Button(label="Go")
        view.add_item(btn)
        msg = MagicMock()
        msg.channel = MagicMock()
        msg.edit = AsyncMock()
        with patch("friendbot.ui.can_post", return_value=True):
            await ui.expire_view(view, msg)
        assert btn.disabled is True
        msg.edit.assert_awaited_once_with(view=view)

    async def test_ui_run_reports_unknown_command_ephemerally(self) -> None:
        interaction = MagicMock()
        interaction.channel = MagicMock()
        interaction.message = MagicMock()
        interaction.user = MagicMock()
        interaction.response = MagicMock()
        interaction.response.is_done.return_value = False
        interaction.response.defer = AsyncMock()
        interaction.followup = MagicMock()
        interaction.followup.send = AsyncMock()

        bot = MagicMock(spec=commands.Bot)
        ctx = MagicMock()
        ctx.command = None
        bot.get_context = AsyncMock(return_value=ctx)
        bot.invoke = AsyncMock()
        interaction.client = bot

        with patch("friendbot.ui.can_post", return_value=True):
            await ui.run(interaction, "nonexistent_cmd")
        bot.invoke.assert_not_awaited()
        interaction.followup.send.assert_awaited_once()
        await_args = interaction.followup.send.await_args
        assert await_args is not None
        assert await_args.kwargs.get("ephemeral") is True

    async def test_telemetry_aggregation_and_retired_tombstone_recording(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "telemetry.db"
            store = Store(db)
            try:
                # Privacy invariant: command_usage has zero user/guild PII columns.
                cols = {
                    r[1] for r in store.db.execute("PRAGMA table_info(command_usage)")
                }
                assert cols == {
                    "command_name",
                    "surface",
                    "ok_count",
                    "error_count",
                    "last_used_at",
                }
                store.record_command_usage("ask", "prefix", ok=True, now=100)
                store.record_command_usage("ask", "prefix", ok=False, now=200)
                store.record_command_usage("ask", "slash", ok=True, now=250)
                rows = {
                    (r.command_name, r.surface): r for r in store.command_usage_rows()
                }
                assert rows[("ask", "prefix")].ok_count == 1
                assert rows[("ask", "prefix")].error_count == 1
                assert rows[("ask", "prefix")].last_used_at == 200
                assert rows[("ask", "slash")].ok_count == 1
            finally:
                store.close()

            with patch.dict(os.environ, {"DISCORD_BOT_DB": str(db)}):
                bot = app.build_bot()
                try:
                    await bot.setup_hook()
                    msg = MagicMock()
                    msg.author = MagicMock(bot=False, id=42)
                    msg.channel = MagicMock(id=99)
                    msg.content = "?tarot will it rain"
                    fake_ctx = MagicMock()
                    fake_ctx.command = None
                    with (
                        patch("friendbot.app.can_post", return_value=True),
                        patch.object(
                            bot,
                            "get_context",
                            new=AsyncMock(return_value=fake_ctx),
                        ),
                    ):
                        await bot.process_commands(msg)
                    rows = {
                        (r.command_name, r.surface): r
                        for r in bot.store.command_usage_rows()
                    }
                    assert ("tarot", "tombstone") in rows
                    assert rows[("tarot", "tombstone")].total == 1
                finally:
                    await bot.close()

    async def test_ui_handle_view_error_and_deny_interaction_paths(self) -> None:
        card = ui.card("Hello", ui.CAPY)
        btn: discord.ui.Button[Any] = discord.ui.Button(label="Click")

        # 1. Un-deferred interaction receives ephemeral response.send_message
        ix1 = _make_interaction(done=False)
        with self.assertLogs(ui.log, level="ERROR"):
            await card.on_error(ix1, RuntimeError("boom"), btn)
        ix1.response.send_message.assert_awaited_once()
        assert ix1.response.send_message.await_args is not None
        assert ix1.response.send_message.await_args.kwargs["ephemeral"] is True

        # 2. Already-deferred interaction falls back to ephemeral followup.send
        ix2 = _make_interaction(done=True)
        with self.assertLogs(ui.log, level="ERROR"):
            await ui.handle_view_error(card, ix2, ValueError("bad"), btn)
        ix2.followup.send.assert_awaited_once()
        assert ix2.followup.send.await_args is not None
        assert ix2.followup.send.await_args.kwargs["ephemeral"] is True

        # 3. Race where response was answered concurrently falls back to followup.send
        ix3 = _make_interaction(done=False)
        ix3.response.send_message = AsyncMock(
            side_effect=discord.InteractionResponded(cast(Any, ix3))
        )
        with self.assertLogs(ui.log, level="ERROR"):
            await ui.handle_view_error(card, ix3, RuntimeError("race"), btn)
        ix3.followup.send.assert_awaited_once()

        # 4. Expired 10062 interaction logs warning only without doomed send
        ix4 = _make_interaction(done=False)
        with self.assertLogs(ui.log, level="WARNING"):
            await ui.handle_view_error(card, ix4, _make_not_found(10062), btn)
        ix4.response.send_message.assert_not_awaited()
        ix4.followup.send.assert_not_awaited()

        # 5. Modal Form.on_error delegates cleanly without item
        form = ui.Form(ui.Action("Ask", "ask", (ui.Field("Prompt"),)))
        ix5 = _make_interaction(done=False)
        with self.assertLogs(ui.log, level="ERROR"):
            await form.on_error(ix5, RuntimeError("modal crash"))
        ix5.response.send_message.assert_awaited_once()

        # 6. Card.interaction_check denies ephemerally instead of silent False
        ix6 = _make_interaction(done=False)
        with patch("friendbot.ui.can_post", return_value=False):
            allowed = await card.interaction_check(ix6)
        assert allowed is False
        ix6.response.send_message.assert_awaited_once()
        assert ix6.response.send_message.await_args is not None
        assert ix6.response.send_message.await_args.kwargs["ephemeral"] is True

        # 7. deny_interaction suppresses expired NotFound cleanly and returns False
        ix7 = _make_interaction(done=False)
        ix7.response.send_message = AsyncMock(side_effect=_make_not_found(10062))
        assert await ui.deny_interaction(ix7, "Nope.") is False

    async def test_slash_tree_on_error_records_usage_and_sends_ephemeral(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "slash_err.db"
            with patch.dict(os.environ, {"DISCORD_BOT_DB": str(db)}):
                bot = app.build_bot()
                try:
                    await bot.setup_hook()
                    slash_cog = cast(slash.Slash, bot.get_cog("Slash"))
                    assert slash_cog is not None
                    assert bot.tree.on_error == slash_cog.on_app_command_error

                    cmd = SimpleNamespace(name="ask", qualified_name="ask")

                    # 1. CommandInvokeError -> ephemeral error + error_count recorded
                    ix1 = _make_interaction(done=False)
                    ix1.type = discord.InteractionType.application_command
                    ix1.command = cmd
                    err1 = app_commands.CommandInvokeError(
                        cast(Any, cmd), RuntimeError("explode")
                    )
                    with self.assertLogs(slash.log, level="ERROR"):
                        await bot.tree.on_error(ix1, err1)
                    ix1.response.send_message.assert_awaited_once()
                    assert ix1.response.send_message.await_args is not None
                    assert (
                        ix1.response.send_message.await_args.kwargs["ephemeral"] is True
                    )

                    # 2. CheckFailure -> ephemeral reason + error_count incremented
                    ix2 = _make_interaction(done=False)
                    ix2.type = discord.InteractionType.application_command
                    ix2.command = cmd
                    await bot.tree.on_error(
                        ix2, app_commands.CheckFailure("Not allowed here.")
                    )
                    ix2.response.send_message.assert_awaited_once()
                    assert ix2.response.send_message.await_args is not None
                    assert (
                        "Not allowed here."
                        in ix2.response.send_message.await_args.args[0]
                    )

                    # 3. CommandOnCooldown -> cooldown seconds + error_count incremented
                    ix3 = _make_interaction(done=True)
                    ix3.type = discord.InteractionType.application_command
                    ix3.command = cmd
                    await bot.tree.on_error(
                        ix3,
                        app_commands.CommandOnCooldown(
                            app_commands.Cooldown(1, 5.0), 3.4
                        ),
                    )
                    ix3.followup.send.assert_awaited_once()
                    assert ix3.followup.send.await_args is not None
                    assert "3s" in ix3.followup.send.await_args.args[0]

                    # 4. Autocomplete error -> empty choices, never send_message
                    ix4 = _make_interaction(done=False)
                    ix4.type = discord.InteractionType.autocomplete
                    ix4.command = SimpleNamespace(name="c", qualified_name="c")
                    with self.assertLogs(slash.log, level="WARNING"):
                        await bot.tree.on_error(
                            ix4,
                            app_commands.CommandInvokeError(
                                cast(Any, ix4.command), RuntimeError("db busy")
                            ),
                        )
                    ix4.response.autocomplete.assert_awaited_once_with([])
                    ix4.response.send_message.assert_not_awaited()

                    # 5. Expired 10062 -> logs warning, no doomed reply
                    ix5 = _make_interaction(done=False)
                    ix5.type = discord.InteractionType.application_command
                    ix5.command = cmd
                    with self.assertLogs(slash.log, level="WARNING"):
                        await bot.tree.on_error(
                            ix5,
                            app_commands.CommandInvokeError(
                                cast(Any, cmd), _make_not_found(10062)
                            ),
                        )
                    ix5.response.send_message.assert_not_awaited()

                    # Verify telemetry recorded error_count for both ask and c
                    rows = {
                        (r.command_name, r.surface): r
                        for r in bot.store.command_usage_rows()
                    }
                    assert rows[("ask", "slash")].error_count == 4
                    assert rows[("c", "slash")].error_count == 1

                    # 6. _send_card_followup wires card.message via wait=True
                    card = ui.card("Search result", ui.ART)
                    sent_msg = MagicMock(spec=discord.Message)
                    ix_fu = _make_interaction(done=True)
                    ix_fu.followup.send = AsyncMock(return_value=sent_msg)
                    got = await slash._send_card_followup(ix_fu, card)
                    assert got is sent_msg
                    assert card.message is sent_msg
                    assert ix_fu.followup.send.await_args is not None
                    assert ix_fu.followup.send.await_args.kwargs.get("wait") is True

                    # 7. /clip delete in DM responds ephemerally instead of silent drop
                    ix_dm = _make_interaction(done=False)
                    ix_dm.guild = None
                    clip_del_cb: Any = slash_cog.slash_clip_delete.callback
                    await clip_del_cb(slash_cog, ix_dm, name="demo")
                    ix_dm.response.send_message.assert_awaited_once()

                    # 8. cog_unload restores previous tree.on_error
                    await slash_cog.cog_unload()
                    assert bot.tree.on_error != slash_cog.on_app_command_error
                finally:
                    await bot.close()

    async def test_maintenance_loop_zero_task_exception_and_zero_db_resource_warning(
        self,
    ) -> None:
        loop = asyncio.get_running_loop()
        loop_exceptions: list[dict[str, Any]] = []
        prev_handler = loop.get_exception_handler()
        loop.set_exception_handler(lambda _loop, ctx: loop_exceptions.append(ctx))
        try:
            with (
                tempfile.TemporaryDirectory() as folder,
                warnings.catch_warnings(record=True) as caught,
            ):
                warnings.simplefilter("always", ResourceWarning)
                db = Path(folder) / "lifecycle.db"
                with patch.dict(os.environ, {"DISCORD_BOT_DB": str(db)}):
                    bot = app.build_bot()
                    await bot.setup_hook()
                    # Must not start maintenance_loop before login / on_ready
                    assert not bot.maintenance_loop.is_running()
                    await asyncio.sleep(0.05)
                    # Calling before_maintenance_loop before login cancels cleanly
                    await bot.before_maintenance_loop()
                    # Even if a cog shutdown fails, bot.close() still closes store
                    assert bot.clips is not None
                    with (
                        patch.object(
                            bot.clips,
                            "shutdown",
                            new=AsyncMock(side_effect=RuntimeError("shutdown blip")),
                        ),
                        self.assertLogs(app.log, level="WARNING"),
                    ):
                        await bot.close()
                    await asyncio.sleep(0.05)
                    del bot
                gc.collect()

                # Also test on_ready starts maintenance_loop and close cancels cleanly
                db2 = Path(folder) / "ready.db"
                with patch.dict(os.environ, {"DISCORD_BOT_DB": str(db2)}):
                    bot2 = app.build_bot()
                    bot2.tree.sync = AsyncMock(return_value=[])
                    await bot2.setup_hook()
                    with (
                        patch.object(bot2, "is_ready", return_value=True),
                        patch.object(bot2.governor, "replay_persisted_gc"),
                        patch.object(bot2.governor, "start"),
                    ):
                        await bot2.on_ready()
                    assert bot2.maintenance_loop.is_running()
                    await asyncio.sleep(0.02)
                    await bot2.close()
                    await asyncio.sleep(0.02)
                    del bot2
                gc.collect()

                # Database.__init__ failure closes SQLite handle without leaking
                db3 = Path(folder) / "bad_init.db"
                with (
                    patch(
                        "friendbot.storage_database.require_retired",
                        side_effect=RuntimeError("bad schema"),
                    ),
                    self.assertRaises(RuntimeError),
                ):
                    Database(db3)
                gc.collect()

                db_warnings = [
                    w
                    for w in caught
                    if issubclass(w.category, ResourceWarning)
                    and "unclosed database" in str(w.message).lower()
                ]
                assert not db_warnings, f"Leaked SQLite handles: {db_warnings}"
                assert not loop_exceptions, (
                    f"Unhandled asyncio task exceptions: {loop_exceptions}"
                )
        finally:
            loop.set_exception_handler(prev_handler)

    def test_bot_startup_retries_transient_dns_and_fails_fast_on_login_failure(
        self,
    ) -> None:
        sleeps: list[float] = []
        closed_stores: list[int] = []
        attempts = 0

        def _make_fake_bot(*, outcome: str) -> Any:
            fake_store = MagicMock()

            def _close_store() -> None:
                closed_stores.append(1)

            fake_store.close = MagicMock(side_effect=_close_store)
            fake_bot = MagicMock()
            fake_bot.store = fake_store

            def _run(_token: str) -> None:
                nonlocal attempts
                attempts += 1
                if outcome == "login":
                    raise discord.LoginFailure("bad token")
                if attempts <= 2:
                    raise aiohttp.ClientError("Could not contact DNS servers")

            fake_bot.run = MagicMock(side_effect=_run)
            return fake_bot

        with self.assertLogs(bot_entry.log, level="WARNING"):
            bot_entry.run_bot(
                "fake-token",
                bot_factory=lambda: _make_fake_bot(outcome="transient"),
                sleep=sleeps.append,
                monotonic=lambda: 0.0,
                initial_backoff=2.0,
                max_backoff=60.0,
            )
        assert attempts == 3
        assert sleeps == [2.0, 4.0]
        assert len(closed_stores) == 3

        # Fatal LoginFailure does not retry and still closes Store
        attempts = 0
        sleeps.clear()
        closed_stores.clear()
        with (
            self.assertLogs(bot_entry.log, level="ERROR"),
            self.assertRaises(discord.LoginFailure),
        ):
            bot_entry.run_bot(
                "bad-token",
                bot_factory=lambda: _make_fake_bot(outcome="login"),
                sleep=sleeps.append,
            )
        assert attempts == 1
        assert sleeps == []
        assert len(closed_stores) == 1

    async def test_surviving_views_and_modals_have_error_handlers_and_message_wiring(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "view_contracts.db"
            with patch.dict(os.environ, {"DISCORD_BOT_DB": str(db)}):
                bot = app.build_bot()
                try:
                    await bot.setup_hook()
                    root = Path(__file__).resolve().parent.parent / "friendbot"
                    loaded_modules = {
                        inspect.getmodule(type(cog))
                        for cog in bot.cogs.values()
                        if inspect.getmodule(type(cog)) is not None
                    }
                    checked_files = {
                        Path(file_path)
                        for m in loaded_modules
                        if m is not None
                        and isinstance((file_path := getattr(m, "__file__", None)), str)
                    }
                    for companion in (
                        "ui.py",
                        "priorities_ui.py",
                        "music_playlists.py",
                        "math_debug_ui.py",
                    ):
                        checked_files.add(root / companion)

                    # Build runtime check over every surviving View/LayoutView/Modal
                    missing_on_error: list[str] = []
                    missing_on_timeout: list[str] = []
                    for path in sorted(checked_files):
                        if not path.exists() or path.parent != root:
                            continue
                        mod_name = f"friendbot.{path.stem}"
                        mod = __import__(mod_name, fromlist=["*"])
                        for name, obj in inspect.getmembers(mod, inspect.isclass):
                            if obj.__module__ != mod_name:
                                continue
                            is_view = issubclass(
                                obj, (discord.ui.View, discord.ui.LayoutView)
                            )
                            is_modal = issubclass(obj, discord.ui.Modal)
                            if not (is_view or is_modal):
                                continue
                            base_err = (
                                discord.ui.Modal.on_error
                                if is_modal
                                else (
                                    discord.ui.LayoutView.on_error
                                    if issubclass(obj, discord.ui.LayoutView)
                                    else discord.ui.View.on_error
                                )
                            )
                            if obj.on_error is base_err:
                                missing_on_error.append(f"{path.name}:{name}")
                            if is_view:
                                base_timeout = (
                                    discord.ui.LayoutView.on_timeout
                                    if issubclass(obj, discord.ui.LayoutView)
                                    else discord.ui.View.on_timeout
                                )
                                if obj.on_timeout is base_timeout:
                                    missing_on_timeout.append(f"{path.name}:{name}")

                    assert not missing_on_timeout, (
                        f"Surviving views missing on_timeout: {missing_on_timeout}"
                    )
                    assert not missing_on_error, (
                        f"Surviving views/modals missing on_error: {missing_on_error}"
                    )

                    # Every surviving module that defines views expiring via
                    # self.message must bind non-None `<view>.message = ...`
                    # either locally or via its paired cog / ui / slash sender.
                    paired_senders: dict[str, tuple[str, ...]] = {
                        "priorities_ui.py": ("priorities_ui.py", "priorities.py"),
                        "music_playlists.py": ("music_playlists.py", "music.py"),
                        "math_debug_ui.py": (
                            "math_debug_ui.py",
                            "search.py",
                            "slash.py",
                        ),
                        "ui.py": ("ui.py", "slash.py"),
                    }
                    has_non_none_msg_bind: dict[str, bool] = {}
                    for path in sorted(checked_files):
                        if not path.exists() or path.parent != root:
                            continue
                        tree = ast.parse(path.read_text(encoding="utf-8"))
                        bound = False
                        for node in ast.walk(tree):
                            if isinstance(node, ast.Assign):
                                is_none = (
                                    isinstance(node.value, ast.Constant)
                                    and node.value.value is None
                                )
                                if is_none:
                                    continue
                                for tgt in node.targets:
                                    if (
                                        isinstance(tgt, ast.Attribute)
                                        and tgt.attr == "message"
                                        and not (
                                            isinstance(tgt.value, ast.Name)
                                            and tgt.value.id == "self"
                                        )
                                    ):
                                        bound = True
                                        break
                        has_non_none_msg_bind[path.name] = bound

                    missing_msg_wiring: list[str] = []
                    for path in sorted(checked_files):
                        if not path.exists() or path.parent != root:
                            continue
                        src = path.read_text(encoding="utf-8")
                        tree = ast.parse(src)
                        uses_self_message = False
                        for node in tree.body:
                            if not isinstance(node, ast.ClassDef):
                                continue
                            bases = [ast.unparse(b) for b in node.bases]
                            if not any(
                                b.endswith(("View", "LayoutView")) for b in bases
                            ):
                                continue
                            for item in node.body:
                                if (
                                    isinstance(item, ast.AsyncFunctionDef)
                                    and item.name == "on_timeout"
                                ):
                                    body_src = ast.unparse(item)
                                    if (
                                        "self.message" in body_src
                                        or "expire_view(self)" in body_src
                                    ):
                                        uses_self_message = True
                        if not uses_self_message:
                            continue
                        senders = paired_senders.get(path.name, (path.name,))
                        if not any(
                            has_non_none_msg_bind.get(s, False) for s in senders
                        ):
                            missing_msg_wiring.append(path.name)

                    assert not missing_msg_wiring, (
                        f"Surviving view modules missing view.message wiring: "
                        f"{missing_msg_wiring}"
                    )

                    # Runtime verification: Card.on_timeout edits bound message
                    card = ui.card(
                        "Timed card",
                        ui.CAPY,
                        actions=(ui.Action("Refresh", "menu"),),
                    )
                    bound_msg = MagicMock(spec=discord.Message)
                    bound_msg.id = 777
                    bound_msg.channel = MagicMock(id=10, guild=None)
                    bound_msg.edit = AsyncMock()
                    card.message = bound_msg
                    await card.on_timeout()
                    assert card.closed is True
                    assert card.rows() == []
                    bound_msg.edit.assert_awaited_once()
                finally:
                    await bot.close()

    async def test_slash_playlist_import_cryptic_clips_math_and_ui_colours(
        self,
    ) -> None:
        from friendbot import ui_parts
        from friendbot.channel_governor import ChannelGovernor
        from friendbot.storage_tidy import ChannelTidyPolicy

        # 1. All active cogs have entries in ui_parts.COLOURS
        expected_cogs = {
            "Music",
            "Karaoke",
            "GameShow",
            "Priorities",
            "Wordle",
            "CapyWordle",
            "WordleAnalyse",
            "Cryptic",
            "Hub",
            "About",
            "Purge",
            "Tidy",
        }
        assert expected_cogs.issubset(ui_parts.COLOURS), (
            f"Missing COLOURS entries: {sorted(expected_cogs - set(ui_parts.COLOURS))}"
        )

        # 2. /playlist action Literal includes "import"
        playlist_param = slash.Slash.slash_playlist._params["action"]
        assert "import" in [c.value for c in playlist_param.choices]

        bot = MagicMock()
        bot.store = MagicMock()
        bot.store.record_command_usage = MagicMock()
        music_cog = MagicMock()
        music_cog.playlist = SimpleNamespace(callback=AsyncMock())
        cryptic_cog = MagicMock()
        cryptic_cog.cryptic = SimpleNamespace(callback=AsyncMock())
        search_cog = MagicMock()
        cog = slash.Slash(
            bot,
            hub=MagicMock(),
            ask=MagicMock(),
            draw=MagicMock(),
            tts=MagicMock(),
            music=music_cog,
            karaoke=MagicMock(),
            gameshow=MagicMock(),
            wordle=MagicMock(),
            cryptic=cryptic_cog,
            clips=None,
            search=search_cog,
        )

        # 3. /cryptic with BOTH trick and answer refuses instead of dropping answer
        inter_both = _make_interaction()
        inter_both.command = SimpleNamespace(qualified_name="cryptic")
        trick_choice = app_commands.Choice(name="Anagram", value="anagram")
        cryptic_cb: Any = cog.slash_cryptic.callback
        await cryptic_cb(cog, inter_both, trick=trick_choice, answer="CAPYBARA")
        inter_both.response.send_message.assert_awaited_once()
        assert inter_both.response.send_message.await_args is not None
        assert inter_both.response.send_message.await_args.kwargs.get("ephemeral")
        cryptic_cog.cryptic.callback.assert_not_awaited()

        # 4. /clip save/list/info/stats say "Clips are not enabled on this bot."
        clip_calls: tuple[tuple[Any, dict[str, Any]], ...] = (
            (
                cog.slash_clip_save.callback,
                {"name": "hi", "message": "123456789012345678"},
            ),
            (cog.slash_clip_list.callback, {}),
            (cog.slash_clip_info.callback, {"name": "hi"}),
            (cog.slash_clip_stats.callback, {}),
        )
        with patch("friendbot.slash.can_post", return_value=True):
            for cmd_fn, extra_kwargs in clip_calls:
                inter = _make_interaction()
                fn: Any = cmd_fn
                await fn(cog, inter, **extra_kwargs)
                inter.response.send_message.assert_awaited_once()
                call = inter.response.send_message.await_args
                assert call is not None
                assert call.kwargs.get("ephemeral") is True
                assert call.args == ("Clips are not enabled on this bot.",)

        # 5. _run_slash_math oversize file is ephemeral + records ok=False
        inter_math = _make_interaction()
        inter_math.command = SimpleNamespace(qualified_name="tex")
        inter_math.response.defer = AsyncMock()
        big_file = MagicMock(spec=discord.Attachment)
        big_file.size = 70_000
        big_file.filename = "huge.tex"
        with patch("friendbot.slash.can_post", return_value=True):
            await cog._run_slash_math(
                inter_math,
                mode="tex",
                formula="",
                file=big_file,
                theme=None,
                math_font=None,
                text_font=None,
            )
        inter_math.followup.send.assert_awaited_once()
        assert inter_math.followup.send.await_args is not None
        assert inter_math.followup.send.await_args.kwargs.get("ephemeral") is True
        bot.store.record_command_usage.assert_called_with("tex", "slash", ok=False)

        # 6. Slash._run does NOT lease plain discord.ui.View
        ch = MagicMock(id=555, guild=MagicMock(id=1, me=MagicMock(id=999)))
        ch.permissions_for.return_value = SimpleNamespace(manage_messages=True)
        gov = ChannelGovernor(bot)
        try:
            gov.set_policy(
                ChannelTidyPolicy(
                    channel_id=555, guild_id=1, enabled=True, delete_bot_after_s=30
                )
            )
            bot.governor = gov
            inter_view = _make_interaction()
            inter_view.channel = ch
            inter_view.guild = ch.guild
            inter_view.command = SimpleNamespace(qualified_name="play")
            inter_view.response.defer = AsyncMock()
            sent_msg = SimpleNamespace(id=987654321, channel=ch, pinned=False)
            inter_view.followup.send = AsyncMock(return_value=sent_msg)

            fake_ctx = SimpleNamespace(
                send=AsyncMock(return_value=sent_msg),
                channel=ch,
                guild=ch.guild,
                author=inter_view.user,
            )

            async def _send_plain(ctx: Any) -> None:
                v = discord.ui.View(timeout=60.0)
                await ctx.send("controls", view=v)
                v.stop()

            with (
                patch("friendbot.slash.can_post", return_value=True),
                patch.object(
                    commands.Context,
                    "from_interaction",
                    AsyncMock(return_value=fake_ctx),
                ),
            ):
                await cog._run(inter_view, _send_plain)
            assert sent_msg.id not in gov._leased_ids
        finally:
            await gov.shutdown()


if __name__ == "__main__":
    unittest.main()
