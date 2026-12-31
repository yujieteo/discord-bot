import ast
import inspect
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import discord
from discord.ext import commands

from friendbot import app, hub, menus, ui
from friendbot import help as help_mod
from friendbot.storage import Store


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


if __name__ == "__main__":
    unittest.main()
