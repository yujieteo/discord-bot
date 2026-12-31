import os
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import discord
from discord.ext import commands

from friendbot import about, app, menus, slash, ui, wordle
from friendbot.help import MAX_TOPICS, PAGE_LIMIT, Help, grouped, help_card
from friendbot.hub import menu_card
from friendbot.wordle_engine import ALL_GREEN, WordleBank


def _not_found(msg: str = "Unknown interaction") -> discord.NotFound:
    resp = MagicMock()
    resp.status = 404
    resp.reason = "Not Found"
    return discord.NotFound(resp, msg)


def _http_error(status: int = 400, msg: str = "Bad Request") -> discord.HTTPException:
    resp = MagicMock()
    resp.status = status
    resp.reason = msg
    return discord.HTTPException(resp, msg)


class HelpCardLimitsTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_bot_help_card_every_page_strictly_under_4000_chars(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "bot.db"
            with patch.dict(os.environ, {"DISCORD_BOT_DB": str(db)}):
                bot = app.build_bot()
                await bot.setup_hook()
                try:
                    found = sorted(
                        [c for c in bot.commands if not c.hidden],
                        key=lambda c: c.name,
                    )
                    card = help_card(found, bot.description)
                    groups = grouped(found)
                finally:
                    await bot.close()

        assert "stage" in [c.name for c in groups["🎵 Music & Stage"]]
        assert len(card.pages) >= 2
        assert len(card.topics) == len(card.pages)
        assert len(card.topics) <= MAX_TOPICS

        for idx, page in enumerate(card.pages):
            card.page = idx
            card.build()
            footer = card.footer()
            assert 1 <= len(page) <= PAGE_LIMIT, (
                f"Help page {idx} ({card.topics[idx]}) has length {len(page)}"
            )
            assert len(page) + len(footer) < 4000, (
                f"Help page {idx} total TextDisplay length exceeds 4000"
            )

        all_text = "\n".join(card.pages)
        for cmd in found:
            assert f"?{cmd.name}" in all_text

    def test_help_card_splits_huge_topics_and_handles_empty_commands(self) -> None:
        empty_card = help_card([], "Capyslop.")
        assert len(empty_card.pages) == 1
        assert 1 <= len(empty_card.pages[0]) < 4000

        async def _noop(_ctx: Any) -> None:
            return None

        many: list[commands.Command[Any, ..., Any]] = [
            commands.Command(
                _noop,
                name=f"cmd{i:03d}",
                help=("Detailed documentation for this command. " * 12).strip(),
            )
            for i in range(60)
        ]
        big_card = help_card(many, "Capyslop bot description.")
        assert len(big_card.pages) > 2
        for page in big_card.pages:
            assert 1 <= len(page) <= PAGE_LIMIT
        if len(big_card.pages) > MAX_TOPICS:
            assert big_card.topics == []

    async def test_send_command_help_splits_long_command_help(self) -> None:
        async def _noop(_ctx: Any) -> None:
            return None

        long_cmd: commands.Command[Any, ..., Any] = commands.Command(
            _noop,
            name="longhelp",
            help="\n".join(f"Line {i}: " + ("x" * 120) for i in range(50)),
        )
        helper = Help()
        ctx = MagicMock()
        helper.context = ctx
        with patch("friendbot.help.show", new_callable=AsyncMock) as mock_show:
            await helper.send_command_help(long_cmd)
        mock_show.assert_awaited_once()
        view = mock_show.call_args.args[1]
        assert isinstance(view, ui.Card)
        assert len(view.pages) >= 2
        for page in view.pages:
            assert 1 <= len(page) < 4000


class AppErrorHandlingTests(unittest.IsolatedAsyncioTestCase):
    def _dummy_command(self) -> commands.Command[Any, ..., Any]:
        async def _sample(_ctx: Any, target: str, count: int = 3) -> None:
            _ = target, count

        return commands.Command(_sample, name="sample")

    def test_error_reply_guidance_and_silent_command_not_found(self) -> None:
        cmd = self._dummy_command()
        assert app.error_reply(commands.CommandNotFound(), cmd) is None

        param = cmd.params["target"]
        missing = app.error_reply(commands.MissingRequiredArgument(param), cmd)
        assert missing is not None
        assert "`target`" in missing
        assert "?sample <target> [count=3]" in missing

        bad = app.error_reply(commands.BadArgument("nope"), cmd)
        assert bad is not None
        assert "?sample <target> [count=3]" in bad

        cd = app.error_reply(
            commands.CommandOnCooldown(
                commands.Cooldown(1, 5.0), 4.2, commands.BucketType.user
            ),
            cmd,
        )
        assert cd is not None and "4s" in cd

    async def test_on_command_error_survives_http_exception(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "bot.db"
            with patch.dict(os.environ, {"DISCORD_BOT_DB": str(db)}):
                bot = app.build_bot()
            try:
                ctx = MagicMock()
                ctx.command = self._dummy_command()
                ctx.channel = MagicMock(id=1)
                with (
                    patch("friendbot.app.can_post", return_value=True),
                    patch(
                        "friendbot.ui.show",
                        new_callable=AsyncMock,
                        side_effect=_http_error(403, "Forbidden"),
                    ) as mock_show,
                    self.assertLogs(app.log, level="WARNING"),
                ):
                    await bot.on_command_error(ctx, commands.BadArgument("bad"))
                mock_show.assert_awaited_once()
            finally:
                await bot.close()


class SlashGuardsTests(unittest.IsolatedAsyncioTestCase):
    def _make_slash(self) -> slash.Slash:
        gameshow = MagicMock()
        gameshow.gameshow = MagicMock()
        gameshow.gameshow.callback = AsyncMock()
        return slash.Slash(
            MagicMock(),
            hub=MagicMock(),
            ask=MagicMock(),
            draw=MagicMock(),
            tts=MagicMock(),
            music=MagicMock(),
            gameshow=gameshow,
            wordle=MagicMock(),
        )

    async def test_run_handles_expired_defer_and_followup_http_errors(self) -> None:
        cog = self._make_slash()
        ix = MagicMock()
        ix.guild = MagicMock(id=1)
        ix.channel = MagicMock(id=1)
        ix.command = "tts"
        ix.response.defer = AsyncMock(side_effect=_not_found())
        runner = AsyncMock()

        with (
            patch("friendbot.slash.can_post", return_value=True),
            self.assertLogs(slash.log, level="WARNING"),
        ):
            await cog._run(ix, runner)
        runner.assert_not_awaited()

        # Guild-only rejection with expired response does not raise
        ix_dm = MagicMock()
        ix_dm.guild = None
        ix_dm.channel = MagicMock(id=1)
        ix_dm.response.send_message = AsyncMock(side_effect=_not_found())
        await cog._run(ix_dm, runner, guild_only=True)

        # Followup HTTPException after runner completes does not raise
        ix_ok = MagicMock()
        ix_ok.guild = MagicMock(id=1)
        ix_ok.channel = MagicMock(id=1)
        ix_ok.response.defer = AsyncMock()
        ix_ok.followup.send = AsyncMock(side_effect=_not_found())
        fake_ctx = MagicMock()
        fake_ctx.send = AsyncMock()
        with (
            patch("friendbot.slash.can_post", return_value=True),
            patch(
                "friendbot.slash.commands.Context.from_interaction",
                new_callable=AsyncMock,
                return_value=fake_ctx,
            ),
        ):
            await cog._run(ix_ok, AsyncMock())
        ix_ok.followup.send.assert_awaited_once()

    async def test_slash_gameshow_description_and_bots_topic_args(self) -> None:
        cog = self._make_slash()
        assert "bots=N" in cog.slash_gameshow.description
        assert len(cog.slash_gameshow.description) <= 100

        captured: list[str] = []

        async def _fake_run(_interaction: Any, runner: Any, **_kwargs: Any) -> None:
            await runner(MagicMock())

        async def _fake_gs(_cog: Any, _ctx: Any, *, args: str = "") -> None:
            captured.append(args)

        cog.gameshow.gameshow.callback = _fake_gs  # type: ignore[assignment]
        gs_cb: Any = cog.slash_gameshow.callback
        with patch.object(cog, "_run", side_effect=_fake_run):
            await gs_cb(
                cog, MagicMock(), mode="trivia", rounds=5, bots=2, topic="  space  "
            )
            await gs_cb(cog, MagicMock(), mode="stop")
            await gs_cb(cog, MagicMock(), mode="menu")

        assert captured == ["trivia 5 bots=2 space", "stop", ""]


class HubMenusAboutTests(unittest.IsolatedAsyncioTestCase):
    def test_hub_tips_and_menus_actions(self) -> None:
        card = menu_card(
            voice_label="Heart",
            filter_name="megaphone",
            super_allowed=True,
            super_on=False,
        )
        all_pages = "\n".join(card.pages)
        assert "?filters" in all_pages
        assert "--clean" in all_pages
        assert "?skip all" in all_pages
        assert "?autotts" in all_pages
        assert "bots=N" in all_pages
        assert "?stage" in all_pages
        for page in card.pages:
            assert 1 <= len(page) < 4000

        assert menus.FILTERS.command == "filters"
        assert menus.SKIP_ALL.command == "skip all"
        assert menus.AUTOTTS.command == "autotts"
        assert menus.STAGE.command == "stage"
        assert menus.MENU.command == "menu"

    async def test_about_os_fallback_empty_models_and_allowed_mentions(self) -> None:
        with patch.object(
            about.platform, "freedesktop_os_release", side_effect=OSError("no file")
        ):
            name = about.os_name()
        assert name and name != ""
        assert about.model_id({"data": []}) == about.UNKNOWN

        bot = MagicMock()
        bot.guilds = []
        bot.commands = set()
        bot.application_id = 123
        cog = about.About(bot, url="http://127.0.0.1:1")
        ctx = MagicMock()
        ctx.guild = None
        ctx.send = AsyncMock()
        about_cb: Any = cog.about.callback
        with patch.object(about, "safe_model", AsyncMock(return_value="test-model")):
            await about_cb(cog, ctx)
        ctx.send.assert_awaited_once()
        kwargs = ctx.send.call_args.kwargs
        assert kwargs["suppress_embeds"] is True
        assert kwargs["allowed_mentions"] == ui.NONE


class WordleHardeningTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bank = WordleBank()

    def test_cjk_rejected_and_bayes_undo_and_long_history_capped(self) -> None:
        cog = wordle.Wordle(self.bank)
        session = cog.new_session(dict_id="nyt-3209", strategy="bayes")
        err = wordle.apply_step(self.bank, session, "你好世界啊", "00000")
        assert err == "Guess must be a 5-letter English word."

        action, _ = wordle.parse_wordle_args(self.bank, "你好世界啊", session)
        assert action == "error"

        assert wordle.apply_step(self.bank, session, "salet", "00000") is None
        assert session.belief.turns == 1
        assert wordle.undo_step(self.bank, session) is True
        assert session.history == []
        assert session.belief.turns == 0

        # Long history stays safely under Discord's 2000-char content limit
        long_session = cog.new_session(dict_id="nyt-3209", strategy="avg")
        for _ in range(30):
            long_session.history.append(("tarse", "00000"))
        board = wordle.evaluate_session(self.bank, long_session)
        rendered = wordle.render_board_text(self.bank, long_session, board)
        assert len(rendered) <= wordle.MAX_BOARD_CHARS < 2000
        assert "earlier turns hidden" in rendered

    async def test_wordle_modal_and_buttons_guard_expired_interactions_and_solved(
        self,
    ) -> None:
        cog = wordle.Wordle(self.bank)
        key = (10, 42)
        session = cog.new_session(dict_id="nyt-3209", strategy="avg")
        cog.save_session(key, session)

        # 1. Modal submit defers first, updates board via edit_original_response
        modal = wordle.WordleFeedbackModal(cog, key, "tarse")
        modal.guess_input._value = "tarse"
        modal.pattern_input._value = "01002"
        ix = MagicMock()
        ix.channel = MagicMock(id=10)
        ix.user = MagicMock(id=42)
        ix.response.is_done = MagicMock(side_effect=[False, True])
        ix.response.defer = AsyncMock()
        ix.edit_original_response = AsyncMock()
        with patch("friendbot.wordle.can_post", return_value=True):
            await modal.on_submit(ix)
        ix.response.defer.assert_awaited_once()
        ix.edit_original_response.assert_awaited_once()
        assert len(session.history) == 1

        # 2. Expired defer on modal submit aborts without mutating session
        modal2 = wordle.WordleFeedbackModal(cog, key, "crane")
        modal2.guess_input._value = "crane"
        modal2.pattern_input._value = "00000"
        ix_expired = MagicMock()
        ix_expired.channel = MagicMock(id=10)
        ix_expired.user = MagicMock(id=42)
        ix_expired.response.is_done = MagicMock(return_value=False)
        ix_expired.response.defer = AsyncMock(side_effect=_not_found())
        with patch("friendbot.wordle.can_post", return_value=True):
            await modal2.on_submit(ix_expired)
        assert len(session.history) == 1

        # 3. Solved board blocks further feedback submissions cleanly
        session.history.append(("cigar", ALL_GREEN))
        view = wordle.WordleView(cog, key, 42, "")
        ix_solved = MagicMock()
        ix_solved.channel = MagicMock(id=10)
        ix_solved.user = MagicMock(id=42)
        ix_solved.response.is_done = MagicMock(return_value=False)
        ix_solved.response.send_message = AsyncMock()
        with patch("friendbot.wordle.can_post", return_value=True):
            await view.feedback_btn.callback(ix_solved)
        ix_solved.response.send_message.assert_awaited_once()
        assert "already solved" in ix_solved.response.send_message.call_args.args[0]

        # 4. Expired interaction on undo/reset/send_modal never raises
        ix_dead = MagicMock()
        ix_dead.channel = MagicMock(id=10)
        ix_dead.user = MagicMock(id=42)
        ix_dead.response.is_done = MagicMock(return_value=False)
        ix_dead.response.defer = AsyncMock(side_effect=_not_found())
        ix_dead.response.send_message = AsyncMock(side_effect=_not_found())
        ix_dead.response.send_modal = AsyncMock(side_effect=_not_found())
        with patch("friendbot.wordle.can_post", return_value=True):
            await view.undo_btn.callback(ix_dead)
            await view.reset_btn.callback(ix_dead)


if __name__ == "__main__":
    unittest.main()
