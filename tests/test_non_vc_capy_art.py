import random
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import discord
from discord.ext import commands

from friendbot import art_text, capy_messages, capy_text, image_prompts
from friendbot.art import Art
from friendbot.ask import Ask
from friendbot.awards import UNAWARD_USAGE, Awards
from friendbot.capgames import (
    HighLow,
    Riddle,
    is_cancel_message,
    is_command_message,
)
from friendbot.capy import Capy
from friendbot.capy_commands import PLAY_CANCELLED, in_voice_text_channel
from friendbot.capy_judgement import clean_line, fallback_reaction, parse_gift
from friendbot.continuity import Callback, MemoryFact, memory_for, memory_tokens
from friendbot.engagement import is_closing
from friendbot.gemini_api import GeminiApi
from friendbot.gemini_live import GeminiQuotaError
from friendbot.image_worker import ImageWorker
from friendbot.imagegen import Draw
from friendbot.profiles import ProfileData, Profiles, format_profile
from friendbot.scenes import SCENE_FALLBACK, Scene, SceneGift
from friendbot.storage import Award, Dream, Store
from tests.test_super import TINY_PNG, make_ctx


def make_http_error() -> discord.HTTPException:
    resp = SimpleNamespace(status=404, reason="Not Found")
    return discord.HTTPException(cast("Any", resp), "Unknown Message")


class PlayRoutingAndCancelTests(unittest.IsolatedAsyncioTestCase):
    async def test_play_in_voice_channel_shows_disambiguation_card(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            store = Store(Path(folder) / "bot.db")
            ask = Ask(rng=random.Random(1))
            bot = SimpleNamespace(get_guild=lambda _gid: None)
            capy = Capy(cast("commands.Bot", bot), store, random.Random(1), ask)
            capy.play_game = AsyncMock()  # type: ignore[method-assign]
            capy.music_play = AsyncMock()

            ctx = make_ctx(content="?play")
            ctx.channel = SimpleNamespace(
                id=777,
                type=discord.ChannelType.voice,
                guild=ctx.guild,
                permissions_for=ctx.channel.permissions_for,
            )
            assert in_voice_text_channel(ctx) is True

            await cast("Any", capy.play.callback)(capy, ctx, query="")
            assert capy.play_game.await_count == 0
            assert capy.music_play.await_count == 0
            ctx.reply.assert_awaited_once()
            view = ctx.reply.await_args.kwargs["view"]
            assert "Play music or a capy mini-game?" in view.text
            cmds = [a.command for a in view.actions]
            assert "play" in cmds
            assert "play capy" in cmds

            # ?play capy launches the Capy mini-game even inside VC text channel
            await cast("Any", capy.play.callback)(capy, ctx, query="capy")
            assert capy.play_game.await_count == 1
            assert capy.music_play.await_count == 0

            # ?play <song> still routes to music
            await cast("Any", capy.play.callback)(capy, ctx, query="lofi beats")
            assert capy.music_play.await_count == 1

            await ask.cog_unload()
            store.close()

    async def test_play_in_text_channel_still_launches_minigame(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            store = Store(Path(folder) / "bot.db")
            ask = Ask(rng=random.Random(1))
            bot = SimpleNamespace(get_guild=lambda _gid: None)
            capy = Capy(cast("commands.Bot", bot), store, random.Random(1), ask)
            capy.play_game = AsyncMock()  # type: ignore[method-assign]
            capy.music_play = AsyncMock()

            ctx = make_ctx(content="?play")
            assert in_voice_text_channel(ctx) is False
            await cast("Any", capy.play.callback)(capy, ctx, query="")
            assert capy.play_game.await_count == 1
            assert capy.music_play.await_count == 0

            await ask.cog_unload()
            store.close()

    async def test_run_game_ignores_bot_commands_and_supports_clean_cancel(
        self,
    ) -> None:
        assert is_command_message("?help") is True
        assert is_command_message("  ?play song") is True
        assert is_command_message("higher") is False
        assert is_cancel_message("cancel") is True
        assert is_cancel_message("Stop!") is True
        assert is_cancel_message("quit?") is True
        assert is_cancel_message("higher") is False

        with tempfile.TemporaryDirectory() as folder:
            store = Store(Path(folder) / "bot.db")
            ask = Ask(rng=random.Random(1))
            ctx = make_ctx(content="?play")
            guild_id = ctx.guild.id
            hp_before = store.capy_state(guild_id, int(time.time())).hp

            # Feed ?help, empty message, wrong author, then "cancel"
            incoming = [
                SimpleNamespace(
                    author=SimpleNamespace(id=ctx.author.id),
                    channel=ctx.channel,
                    content="?help",
                ),
                SimpleNamespace(
                    author=SimpleNamespace(id=ctx.author.id),
                    channel=ctx.channel,
                    content="   ",
                ),
                SimpleNamespace(
                    author=SimpleNamespace(id=99999),
                    channel=ctx.channel,
                    content="higher",
                ),
                SimpleNamespace(
                    author=SimpleNamespace(id=ctx.author.id),
                    channel=ctx.channel,
                    content="cancel",
                ),
            ]
            seen_checks: list[tuple[str, bool]] = []

            async def fake_wait_for(event: str, *, check: Any, timeout: float) -> Any:
                assert event == "message"
                assert timeout > 0
                for msg in incoming:
                    ok = check(msg)
                    seen_checks.append((msg.content, ok))
                    if ok:
                        return msg
                raise TimeoutError

            bot = SimpleNamespace(
                get_guild=lambda _gid: None,
                wait_for=AsyncMock(side_effect=fake_wait_for),
            )
            capy = Capy(cast("commands.Bot", bot), store, random.Random(2), ask)

            with patch(
                "friendbot.capy_commands.pick_game",
                return_value=HighLow(random.Random(3)),
            ):
                await capy.play_game(ctx)

            assert seen_checks == [
                ("?help", False),
                ("   ", False),
                ("higher", False),
                ("cancel", True),
            ]
            # Cancelled game incurs zero HP change
            hp_after = store.capy_state(guild_id, int(time.time())).hp
            assert hp_after == hp_before
            last_view = ctx.send.await_args.kwargs["view"]
            assert PLAY_CANCELLED in last_view.text
            assert (guild_id, ctx.author.id) not in capy.players

            await ask.cog_unload()
            store.close()

    def test_capgames_trailing_question_and_unicode_riddle(self) -> None:
        game = HighLow(random.Random(5))
        word = "higher?" if game.second > game.first else "lower?"
        step = game.answer(word)
        assert step.done is True
        assert step.won is True
        assert step.cancelled is False

        riddle = Riddle("What is orange?", ("橘子", "orange"))
        assert riddle.answer("是 橘子 吗").won is True


class CjkAndLlmHygieneTests(unittest.IsolatedAsyncioTestCase):
    def test_gift_fallback_preserves_cjk_and_strips_mentions(self) -> None:
        rng = random.Random(1)
        out = fallback_reaction("抹茶拿铁", rng)
        assert '"抹茶拿铁"' in out

        out_jp = fallback_reaction("草莓ケーキ!", rng)
        assert '"草莓ケーキ"' in out_jp

        out_safe = fallback_reaction("@everyone <@123> 橘子**!", rng)
        assert "橘子" in out_safe
        assert "@" not in out_safe
        assert "<" not in out_safe
        assert "*" not in out_safe

        out_empty = fallback_reaction("!!!", rng)
        assert '"it"' in out_empty

    def test_parse_gift_strips_think_and_meta_commentary(self) -> None:
        # Unclosed <think> should not leak or fake SCORE
        unclosed = "<think>SCORE: 10\nFOOD: YES\nWISH: YES\nREACTION: leaked"
        assert parse_gift(unclosed) is None

        # Closed <THINK> + meta prefix + trailing Note:
        messy = (
            "<THINK>let me rate this gift</THINK>\n"
            "SCORE: 8\n"
            "FOOD: YES\n"
            "WISH: NO\n"
            'REACTION: Sure! Here is my reaction: "*sniffs* 一颗很圆的橘子。'
            '水豚决定先睡十分钟。\u3002多余的第三句。"\n'
            "Note: I scored it 8 because oranges are funny."
        )
        parsed = parse_gift(messy)
        assert parsed is not None
        assert parsed.score == 8
        assert parsed.food is True
        assert parsed.wish is False
        assert "<think" not in parsed.reaction.casefold()
        assert "Sure!" not in parsed.reaction
        assert "Note:" not in parsed.reaction
        assert "一颗很圆的橘子。" in parsed.reaction
        assert "多余的第三句" not in parsed.reaction

        # Stray closing tag + thought tag
        stray = "<thought>hmm</thought>hello</think>"
        assert clean_line(stray) == "hello"

    def test_cjk_dream_frames_split_on_cjk_punctuation(self) -> None:
        dream = "水豚梦见了巨大的橘子。鸭子递来一把汤勺\uff01温泉变成热汤\uff1f"
        parts = capy_text.dream_parts(dream)
        assert len(parts) == 3
        frames = capy_text.dream_frames(1, dream)
        assert dream in frames[-1]

    def test_image_prompts_cjk_clip_and_clean_enhanced(self) -> None:
        # Self-portrait detection for CJK
        prompt = image_prompts.request_for("画你自己", "old_man")
        assert "elderly male capybara" in prompt

        # Word-boundary clipping for long English prompts
        long_en = "cozy " * 50 + "lighthouse"
        clipped = image_prompts.clip_prompt(long_en, 25)
        assert len(clipped) <= 25
        assert clipped.endswith("cozy")

        # Clean enhanced prompt strips <think>, code fences, and meta prefixes
        messy_prompt = (
            "<think>choosing composition</think>\n"
            "```text\n"
            'Here is the enhanced prompt: "A warm lantern over a misty pond"\n'
            "```"
        )
        assert (
            image_prompts.clean_enhanced_prompt(messy_prompt)
            == "A warm lantern over a misty pond"
        )
        assert image_prompts.clean_enhanced_prompt("<think>never closed") == ""

    def test_art_text_preserves_cjk_and_combining_marks(self) -> None:
        sep = "\uff0c"
        excl = "\uff01"
        style, words = art_text.split_words(
            f"quilt 温暖的汤{sep}橘子{excl}", ("quilt",)
        )
        assert style == "quilt"
        assert words == f"温暖的汤{sep}橘子{excl}"

        # NFD accented letters survive via NFC normalization
        assert art_text.clean_name("Cafe\u0301 小明") == "Café 小明"
        assert art_text.clean_name("!!!") == "a friend"

    def test_continuity_cjk_memory_recall_and_engagement_closing(self) -> None:
        toks = memory_tokens("橘子")
        assert "橘子" in toks
        query_toks = memory_tokens("你还记得我送的橘子吗")
        assert "橘子" in query_toks

        now = 10_000
        fact = MemoryFact("gift:1", "gift", "一颗甜橘子", now - 60, score=9)

        class FakeMemoryStore:
            def memory_candidates(
                self, guild: int, user: int, now: int
            ) -> list[MemoryFact]:
                del guild, user, now
                return [fact]

            def recent_callbacks(self, guild: int, user: int) -> list[Callback]:
                del guild, user
                return []

        ctx_text, key = memory_for(FakeMemoryStore(), 1, 2, "你还记得我送的橘子吗", now)
        assert key == "gift:1"
        assert "一颗甜橘子" in ctx_text  # ensure_ascii=False preserves CJK

        assert is_closing("晚安") is True
        assert is_closing("拜拜") is True
        assert is_closing("ありがとう") is True
        assert is_closing("tell me a story") is False

    async def test_dream_and_scene_strip_leaked_thinking(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            store = Store(Path(folder) / "bot.db")
            ask = Ask(rng=random.Random(1))
            bot = SimpleNamespace(get_guild=lambda _gid: None)
            capy = Capy(cast("commands.Bot", bot), store, random.Random(1), ask)

            now = int(time.time())
            _ = store.capy_state(1, now)
            store.capy_set_dream(1, Dream(now + 60, now, "<think>oops</think>"))
            # Force fainted state so dream_reply reads stored dream
            store.db.execute("UPDATE capy SET fainted = ? WHERE guild_id = ?", (now, 1))
            store.db.commit()
            reply = capy.dream_reply(1)
            assert reply is not None
            _, text = reply
            assert "<think" not in text
            assert text != ""

            # Scene enrichment strips <think> and falls back if empty
            capy.voice.shared_scene = AsyncMock(return_value="<think>only thinking")  # type: ignore[method-assign]
            g1 = SceneGift(1, 10, "orange", now)
            g2 = SceneGift(2, 20, "spoon", now + 1)
            scene_id = store.capy_add_scene(1, g1, g2)
            scene = Scene(scene_id, g1, g2)
            frames = [
                f'#{scene_id}: <@10> gave "orange". '
                f'<@20> added "spoon". {SCENE_FALLBACK}'
            ]
            await capy.enrich_scene(1, scene, frames)
            assert "<think" not in frames[-1]
            assert SCENE_FALLBACK in frames[-1]

            await ask.cog_unload()
            store.close()


class SuperTransparencyAndSafetyTests(unittest.IsolatedAsyncioTestCase):
    async def test_draw_cjk_persona_separator_and_super_fallback_label(self) -> None:
        fake_gemini = MagicMock(spec=GeminiApi)
        fake_gemini.available.return_value = True
        fake_gemini.image_model = ""
        fake_gemini.enhance_draw_prompt = AsyncMock(side_effect=GeminiQuotaError("429"))
        painter = MagicMock()
        painter.paint = AsyncMock(return_value=TINY_PNG)
        painter.close = AsyncMock()

        draw = Draw(painter=painter, rng=random.Random(1), gemini=fake_gemini)

        # Fullwidth comma after persona name selects Pip and preserves CJK subject
        ctx = make_ctx(content="?draw Pip\uff0c一只橘子")
        await draw.run_draw(ctx, text="Pip\uff0c一只橘子", use_super=True)
        sent_prompt = painter.paint.await_args.args[0]
        assert "一只橘子" in sent_prompt
        assert "blue pencil inventor sketch" in sent_prompt
        card = ctx.reply.await_args.kwargs["view"]
        assert "✨" not in card.text
        assert "super unavailable" in card.text

        # Empty subject after persona name still shows clickable artist buttons
        ctx_empty = make_ctx(content="?draw Pip,")
        await draw.run_draw(ctx_empty, text="Pip,", use_super=False)
        empty_view = ctx_empty.reply.await_args.kwargs["view"]
        assert len(empty_view.actions) >= 5

        await draw.cog_unload()

    async def test_super_givecapy_fallback_transparency_and_super_remix_usage(
        self,
    ) -> None:
        fake_gemini = MagicMock(spec=GeminiApi)
        fake_gemini.available.return_value = True
        fake_gemini.generate_text = AsyncMock(side_effect=GeminiQuotaError("429"))
        fake_gemini.close = AsyncMock()

        with tempfile.TemporaryDirectory() as folder:
            store = Store(Path(folder) / "bot.db")
            ask = Ask(rng=random.Random(1), gemini=fake_gemini)
            ask.request = AsyncMock(  # type: ignore[method-assign]
                return_value=(
                    "SCORE: 7\nFOOD: YES\nWISH: NO\nREACTION: calm local nibbles."
                )
            )
            bot = SimpleNamespace(get_guild=lambda _gid: None)
            capy = Capy(cast("commands.Bot", bot), store, random.Random(1), ask)
            capy.pictures = AsyncMock()
            capy.super_pictures = AsyncMock()

            ctx = make_ctx(content="?super ?givecapy 抹茶橘子")
            await capy.super_givecapy(ctx, "抹茶橘子")
            gift_card = ctx.reply.await_args.kwargs["view"]
            assert "✨ super gift" not in gift_card.text
            assert "super unavailable" in gift_card.text

            # ?super ?remix with invalid scene shows helpful remix usage card
            ctx_remix = make_ctx(content="?super ?remix notanumber spoon")
            await capy.super_remix(ctx_remix, "notanumber spoon")
            remix_card = ctx_remix.reply.await_args.kwargs["view"]
            assert "?remix <scene number> <gift>" in remix_card.text

            await ask.cog_unload()
            store.close()

    async def test_awards_profiles_art_and_hp_bar_safety(self) -> None:
        # hp_bar clamps negative/overflow and avoids division by zero
        assert len(capy_messages.hp_bar(50, 0)) == 10
        assert capy_messages.hp_bar(-5, 100) == "░" * 10
        assert capy_messages.hp_bar(999, 100) == "█" * 10

        with tempfile.TemporaryDirectory() as folder:
            store = Store(Path(folder) / "bot.db")
            awards = Awards(store)
            profiles = Profiles(store)

            friend = SimpleNamespace(id=55, bot=False, display_name="alice_bob")
            ctx = make_ctx()
            ctx.bot = SimpleNamespace(is_owner=AsyncMock(return_value=False))

            # Whitespace collapsed & markdown escaped
            await cast("Any", awards.award.callback)(
                awards, ctx, cast("discord.Member", friend), name="Best   *Orange*  "
            )
            view = ctx.send.await_args.kwargs["view"]
            assert "alice\\_bob" in view.text
            assert "\\*Orange\\*" in view.text
            assert ctx.send.await_args.kwargs["allowed_mentions"] is not None

            # Empty unaward gives clear usage instead of "not found"
            await cast("Any", awards.unaward.callback)(
                awards, ctx, cast("discord.Member", friend), name="   "
            )
            assert ctx.send.await_args.kwargs["view"].text == UNAWARD_USAGE

            # Profile escapes markdown and handles HTTPException cleanly
            pdata = ProfileData(
                awards=[Award("Best *Orange*", 42, "2026-12-07")],
                verdicts={},
                capy_kills=2,
            )
            rendered = format_profile("alice_bob", pdata)
            assert "alice\\_bob" in rendered
            assert "\\*Orange\\*" in rendered

            ctx_fail = make_ctx()
            ctx_fail.send = AsyncMock(side_effect=make_http_error())
            await cast("Any", profiles.profile.callback)(
                profiles, ctx_fail, cast("discord.Member", friend)
            )

            # Art guards HTTPException cleanly
            art = Art(random.Random(1))
            ctx_art = make_ctx()
            ctx_art.send = AsyncMock(side_effect=make_http_error())
            await cast("Any", art.palette.callback)(art, ctx_art, words="温暖的汤")

            store.close()

    async def test_image_worker_client_recreates_closed_session(self) -> None:
        worker = ImageWorker(["true"])
        first = worker.client()
        await worker.close()
        assert worker.session is None
        second = worker.client()
        assert second is not first
        assert not second.closed
        await worker.close()
        assert worker.session is None


if __name__ == "__main__":
    unittest.main()
