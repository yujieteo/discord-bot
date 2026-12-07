import asyncio
import contextlib
import logging
import os
import random
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import discord
from aiohttp import web
from discord.ext import commands

from friendbot import (
    aura,
    court,
    fortune,
    fortune_text,
    messages,
    review,
    skit,
    tarot,
)
from friendbot.ask import Ask
from friendbot.ask_errors import LlmError
from friendbot.ask_text import (
    chill,
    clean_llm_reply,
    cut_reply,
    request_reply,
    strip_command,
    visible_text,
)
from friendbot.discord_md import (
    count_words,
    join_sentences,
    split_sentences,
    strip_meta_preamble,
    strip_think,
    to_discord,
    truncate_safe,
)
from friendbot.gemini_api import (
    GeminiApi,
    extract_image_bytes,
    extract_reply_text,
    parse_retry_after,
)
from friendbot.gemini_live import GeminiQuotaError
from friendbot.storage import Store
from friendbot.voice import clean_wish, first_sentences, wish_member_name


async def call_cmd(cmd: Any, cog: Any, *args: Any, **kwargs: Any) -> Any:
    return await cmd.callback(cog, *args, **kwargs)


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_http_error(status: int = 404) -> discord.HTTPException:
    resp = MagicMock()
    resp.status = status
    resp.reason = "Not Found"
    return discord.HTTPException(resp, "Unknown Message")


def make_member(uid: int, name: str, *, bot: bool = False) -> discord.Member:
    member = MagicMock(spec=discord.Member)
    member.id = uid
    member.display_name = name
    member.bot = bot
    return member


def make_ctx(
    *,
    guild_id: int | None = 10,
    channel_id: int = 20,
    author_id: int = 1,
    content: str = "",
    reference: Any = None,
    members: dict[int, discord.Member] | None = None,
) -> tuple[commands.Context[commands.Bot], list[dict[str, Any]]]:
    sent: list[dict[str, Any]] = []
    guild: Any = None
    if guild_id is not None:
        member_map = members or {}
        guild = SimpleNamespace(
            id=guild_id,
            me=SimpleNamespace(id=999, display_name="capyslop"),
            get_member=lambda uid: member_map.get(uid),
        )
    channel = SimpleNamespace(
        id=channel_id,
        guild=guild,
        fetch_message=AsyncMock(side_effect=make_http_error()),
    )
    author = make_member(author_id, f"User{author_id}")
    message = SimpleNamespace(
        id=1001,
        author=author,
        channel=channel,
        guild=guild,
        content=content,
        attachments=[],
        mentions=[],
        reference=reference,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        add_reaction=AsyncMock(),
        remove_reaction=AsyncMock(),
    )

    async def fake_post(*args: Any, **kwargs: Any) -> MagicMock:
        sent.append({"args": args, "kwargs": kwargs})
        return MagicMock(id=2002, edit=AsyncMock())

    ctx = SimpleNamespace(
        guild=guild,
        channel=channel,
        author=author,
        me=guild.me if guild is not None else SimpleNamespace(id=999),
        message=message,
        typing=lambda: contextlib.nullcontext(),
        reply=AsyncMock(side_effect=fake_post),
        send=AsyncMock(side_effect=fake_post),
    )
    return cast("commands.Context[commands.Bot]", ctx), sent


class GeminiQuotaCooldownTests(unittest.IsolatedAsyncioTestCase):
    async def test_per_model_429_cooldown_skips_requests_and_expires(self) -> None:
        calls: list[str] = []

        async def m1(_request: web.Request) -> web.Response:
            calls.append("m1")
            return web.Response(
                status=429,
                text="quota exceeded",
                headers={"Retry-After": "30"},
            )

        async def m2(_request: web.Request) -> web.Response:
            calls.append("m2")
            return web.json_response(
                {"candidates": [{"content": {"parts": [{"text": "backup ok"}]}}]}
            )

        app = web.Application()
        app.router.add_post("/v1beta/models/m1:generateContent", m1)
        app.router.add_post("/v1beta/models/m2:generateContent", m2)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

        clock = FakeClock(1000.0)
        api = GeminiApi(
            api_base=f"http://127.0.0.1:{port}/v1beta",
            text_models=("models/m1", "models/m2"),
            quota_cooldown=60.0,
            clock=clock,
        )
        try:
            with (
                patch.dict(os.environ, {"GEMINI_API_KEY": "k"}),
                self.assertLogs("friendbot.gemini_api", level=logging.WARNING) as logs,
            ):
                r1 = await api.generate_text([{"role": "user", "content": "hi"}])
                assert r1 == "backup ok"
                assert calls == ["m1", "m2"]
                assert api.is_cooling_down("models/m1")
                assert 29.0 <= api.quota_remaining("models/m1") <= 30.0

                # Second call during cooldown skips m1 completely (0 HTTP calls).
                clock.advance(10.0)
                r2 = await api.generate_text([{"role": "user", "content": "hi again"}])
                assert r2 == "backup ok"
                assert calls == ["m1", "m2", "m2"]

            warning_lines = [line for line in logs.output if "HTTP 429" in line]
            assert len(warning_lines) == 1

            # After cooldown expires, m1 is tried again.
            clock.advance(25.0)
            assert not api.is_cooling_down("models/m1")
            with patch.dict(os.environ, {"GEMINI_API_KEY": "k"}):
                r3 = await api.generate_text([{"role": "user", "content": "retry"}])
            assert r3 == "backup ok"
            assert calls == ["m1", "m2", "m2", "m1", "m2"]

            api.clear_quota_cooldown("models/m1")
            assert not api.is_cooling_down("models/m1")
        finally:
            await api.close()
            await runner.cleanup()

    async def test_all_models_cooling_down_raises_without_network(self) -> None:
        calls = 0

        async def m1(_request: web.Request) -> web.Response:
            nonlocal calls
            calls += 1
            return web.Response(status=429, text='{"retryDelay": "45s"}')

        app = web.Application()
        app.router.add_post("/v1beta/models/m1:generateContent", m1)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

        clock = FakeClock(500.0)
        api = GeminiApi(
            api_base=f"http://127.0.0.1:{port}/v1beta",
            text_models=("models/m1",),
            clock=clock,
        )
        try:
            with patch.dict(os.environ, {"GEMINI_API_KEY": "k"}):
                with self.assertRaises(GeminiQuotaError):
                    await api.generate_text([{"role": "user", "content": "first"}])
                assert calls == 1
                assert 44.0 <= api.quota_remaining("models/m1") <= 45.0

                # Repeated calls during cooldown hit zero network requests.
                for _ in range(5):
                    with self.assertRaises(GeminiQuotaError):
                        await api.generate_text([{"role": "user", "content": "next"}])
                assert calls == 1
        finally:
            await api.close()
            await runner.cleanup()

    async def test_search_429_cools_down_search_only_and_retries_plain(self) -> None:
        seen_search: list[bool] = []

        async def handler(request: web.Request) -> web.Response:
            body = await request.json()
            has_search = "tools" in body
            seen_search.append(has_search)
            if has_search:
                return web.Response(status=429, text="search quota exceeded")
            return web.json_response(
                {"candidates": [{"content": {"parts": [{"text": "plain reply"}]}}]}
            )

        app = web.Application()
        app.router.add_post("/v1beta/models/m1:generateContent", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

        clock = FakeClock(200.0)
        api = GeminiApi(
            api_base=f"http://127.0.0.1:{port}/v1beta",
            text_models=("models/m1",),
            enable_search=True,
            clock=clock,
        )
        try:
            with patch.dict(os.environ, {"GEMINI_API_KEY": "k"}):
                first = await api.generate_text(
                    [{"role": "user", "content": "news?"}], search=True
                )
                assert first == "plain reply"
                assert seen_search == [True, False]
                assert api.is_cooling_down("models/m1", search=True)
                assert not api.is_cooling_down("models/m1", search=False)

                # Next search call skips search straight to plain without extra 429.
                second = await api.generate_text(
                    [{"role": "user", "content": "more news?"}], search=True
                )
                assert second == "plain reply"
                assert seen_search == [True, False, False]
        finally:
            await api.close()
            await runner.cleanup()

    async def test_thinking_retry_failure_fails_over_to_next_model(self) -> None:
        calls: list[str] = []

        async def m1(_request: web.Request) -> web.Response:
            calls.append("m1")
            return web.Response(status=400, text="thinkingConfig not supported")

        async def m2(_request: web.Request) -> web.Response:
            calls.append("m2")
            return web.json_response(
                {"candidates": [{"content": {"parts": [{"text": "m2 ok"}]}}]}
            )

        app = web.Application()
        app.router.add_post("/v1beta/models/m1:generateContent", m1)
        app.router.add_post("/v1beta/models/m2:generateContent", m2)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

        api = GeminiApi(
            api_base=f"http://127.0.0.1:{port}/v1beta",
            text_models=("models/m1", "models/m2"),
        )
        try:
            with patch.dict(os.environ, {"GEMINI_API_KEY": "k"}):
                reply = await api.generate_text([{"role": "user", "content": "hi"}])
            assert reply == "m2 ok"
            assert calls == ["m1", "m1", "m2"]
        finally:
            await api.close()
            await runner.cleanup()

    async def test_gemini_extractors_and_prompt_enhancer_hygiene(self) -> None:
        assert parse_retry_after("12") == 12.0
        assert parse_retry_after("99999") == 3600.0
        assert parse_retry_after(None, '{"retryDelay": "18.5s"}') == 18.5
        assert parse_retry_after("not-a-number", "") is None

        bad_img = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "inlineData": {
                                    "mimeType": "image/png",
                                    "data": "!!!not-base64!!!",
                                }
                            }
                        ]
                    }
                }
            ]
        }
        assert extract_image_bytes(bad_img) is None

        thought_data = {
            "candidates": [
                {
                    "content": {
                        "parts": [{"text": "<think>secret plan</think>bright red duck"}]
                    }
                }
            ]
        }
        assert extract_reply_text(thought_data) == "bright red duck"

        api = GeminiApi(text_models=("models/m1",))
        api.generate_text = AsyncMock(  # type: ignore[method-assign]
            return_value=(
                "<think>compose lighting</think>\n"
                'Here is the enhanced prompt: Prompt: "warm sunlit duck by a pond"'
            )
        )
        enhanced = await api.enhance_draw_prompt("duck", "watercolor")
        assert enhanced == "warm sunlit duck by a pond"


class ThinkMetaAndMarkdownTests(unittest.TestCase):
    def test_strip_think_variants_and_code_fence_safety(self) -> None:
        assert strip_think("<think>hidden</think>hello").strip() == "hello"
        assert strip_think("<THINK>upper</THINK>world").strip() == "world"
        assert strip_think("<thinking>plan</thinking>ok").strip() == "ok"
        assert strip_think("<thought>hmm</thought>yes").strip() == "yes"
        assert strip_think("<reasoning>step 1</reasoning>42").strip() == "42"
        assert strip_think("<think>truncated mid thought").strip() == ""
        assert strip_think("prefilled reasoning\n</think>\nreal answer").strip() == (
            "real answer"
        )
        # Code block inside <think> is stripped too.
        nested = "<think>draft:\n```py\nsecret = 1\n```\n</think>\npublic reply"
        assert strip_think(nested).strip() == "public reply"
        # Literal <think> inside a real fenced code block is preserved.
        fenced = "```xml\n<think>example</think>\n```\nDone"
        assert to_discord(fenced) == fenced
        # Outside fences, to_discord must NOT leak <think> inner text!
        assert to_discord("<think>secret thoughts</think>\n*sighs* hello") == (
            "*sighs* hello"
        )

    def test_inline_code_and_pipe_edge_cases_in_to_discord(self) -> None:
        assert to_discord("Use `<b>bold</b>` not <b>raw</b>") == (
            "Use `<b>bold</b>` not raw"
        )
        assert to_discord("| just | pipes |") == "| just | pipes |"
        assert to_discord("| 名字 | 备注 |\n| --- | --- |\n| 卡皮巴拉 | 泡温泉 |") == (
            "- 名字: 卡皮巴拉, 备注: 泡温泉"
        )

    def test_strip_meta_preamble_surgical(self) -> None:
        assert (
            strip_meta_preamble("Sure! Here's a short reply: *sighs* warm water.")
            == "*sighs* warm water."
        )
        assert strip_meta_preamble("**Reply:** the orange rolled away.") == (
            "the orange rolled away."
        )
        assert strip_meta_preamble("Capyslop: sit down first.") == "sit down first."
        assert (
            strip_meta_preamble(
                "warm soup.\n\n(Note: I have kept this short and in character.)"
            )
            == "warm soup."
        )
        # Legitimate capybara lines must remain intact.
        assert (
            strip_meta_preamble("here is an orange for your head.")
            == "here is an orange for your head."
        )
        assert (
            strip_meta_preamble("sure, sit by the hot spring.")
            == "sure, sit by the hot spring."
        )
        assert clean_llm_reply("<think>hmm</think>\nReply: **你好** <:capy:123>") == (
            "**你好** <:capy:123>"
        )

    def test_cjk_sentences_word_count_and_custom_emoji_truncation(self) -> None:
        s1 = "第一句。第二句\uff01第三句\uff1f"
        assert split_sentences(s1) == ["第一句。", "第二句\uff01", "第三句\uff1f"]
        assert split_sentences("哈哈\uff01\uff1f真的吗。") == [
            "哈哈\uff01\uff1f",
            "真的吗。",
        ]
        assert split_sentences("他说\uff1a「不是我。」然后跑了。") == [
            "他说\uff1a「不是我。」",
            "然后跑了。",
        ]
        assert join_sentences(["第一句。", "第二句\uff01"]) == "第一句。第二句\uff01"
        assert join_sentences(["One.", "Two."]) == "One. Two."
        assert join_sentences(["中文句子。", "English next."]) == (
            "中文句子。 English next."
        )

        assert count_words("hello world") == 2
        assert count_words("今天天气真不错") == 7
        assert count_words("hello 世界\uff01") == 3
        assert count_words("<:a:1><:b:2>") == 2
        assert count_words("   ") == 0

        # Never slice a custom emoji in half!
        emoji_line = "hello <:capy_happy:123456789012345678>"
        truncated = truncate_safe(emoji_line, 20)
        assert "<:capy" not in truncated
        assert truncated == "hello\N{HORIZONTAL ELLIPSIS}"

        # Pure CJK without spaces truncates cleanly without dropping text.
        cjk_long = "今天天气真不错我们一起去泡温泉吧"
        cjk_cut = cut_reply(cjk_long, 10)
        assert len(cjk_cut) == 10
        assert cjk_cut.startswith("今天天气真不错")
        assert cjk_cut.endswith("\N{HORIZONTAL ELLIPSIS}")

        # Code block truncation closes the fence cleanly.
        code_long = "```python\n" + "x = 1\n" * 20 + "```"
        code_cut = truncate_safe(code_long, 40)
        assert len(code_cut) <= 40
        assert code_cut.count("```") == 2

        # chill preserves fenced code, custom emojis, and CJK.
        assert chill("```py\nClassName\n``` Hello <:BigCapy:123> 你好") == (
            "```py\nClassName\n``` hello <:BigCapy:123> 你好"
        )

        # strip_command handles ?ask, ?super ?ask, and doesn't mangle ?asking.
        assert strip_command("?ask hello") == "hello"
        assert strip_command("?super ?ask hello") == "hello"
        assert strip_command("?super ask hello") == "hello"
        assert strip_command("?asking something") == "?asking something"
        assert visible_text("\u200b\ufeff   ") == ""


class AskClientAndAskTests(unittest.IsolatedAsyncioTestCase):
    async def test_request_reply_rejects_think_only_output(self) -> None:
        async def llm_handler(_request: web.Request) -> web.Response:
            return web.json_response(
                {
                    "choices": [
                        {"message": {"content": "<think>only thinking no answer"}}
                    ]
                }
            )

        app = web.Application()
        app.router.add_post("/v1/chat/completions", llm_handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

        ask = Ask(url=f"http://127.0.0.1:{port}")
        try:
            with self.assertRaises(LlmError):
                await request_reply(
                    ask.client(), ask.url, [{"role": "user", "content": "hi"}]
                )
        finally:
            await ask.cog_unload()
            await runner.cleanup()

    async def test_ask_invisible_input_think_fallback_and_deleted_reply(self) -> None:
        fake_gemini = MagicMock(spec=GeminiApi)
        fake_gemini.available.return_value = True
        fake_gemini.generate_text = AsyncMock(
            return_value="<think>thinking forever without finishing"
        )
        fake_gemini.close = AsyncMock()

        ask = Ask(rng=random.Random(0), gemini=fake_gemini)
        ask.request = AsyncMock(  # type: ignore[method-assign]
            return_value="<think>hmm</think>\nSure! Here's a reply: warm bath."
        )

        # Zero-width-only text triggers EMPTY_REPLY instead of hitting the LLM.
        ctx_empty, sent_empty = make_ctx(content="?ask \u200b\u200b")
        await ask.run_ask(ctx_empty, text="\u200b\u200b")
        assert messages.EMPTY_REPLY in sent_empty[0]["kwargs"]["view"].text
        assert ask.request.await_count == 0

        # Gemini returning only <think> falls back cleanly to local LLM.
        ctx_super, sent_super = make_ctx(content="?super ?ask 你好世界今天去泡温泉吧")
        await ask.super_ask(ctx_super, "你好世界今天去泡温泉吧")
        body = sent_super[0]["kwargs"]["view"].text
        assert "✨" not in body
        assert "warm bath." in body
        assert "<think>" not in body

        # If local LLM also yields empty after stripping, returns ASLEEP_REPLY.
        ask.request = AsyncMock(return_value="<think>only thought</think>")  # type: ignore[method-assign]
        ctx_asleep, sent_asleep = make_ctx(content="?ask hello")
        await ask.run_ask(ctx_asleep, text="hello")
        assert messages.ASLEEP_REPLY in sent_asleep[0]["kwargs"]["view"].text

        # If ctx.reply fails (deleted original message), falls back to ctx.send.
        ctx_del, sent_del = make_ctx(content="?ask hi")
        ctx_del.reply = AsyncMock(side_effect=make_http_error(404))  # type: ignore[method-assign]
        await ask.reply_with_speech(ctx_del, "still here")
        assert len(sent_del) == 1
        assert "still here" in sent_del[0]["kwargs"]["view"].text

        # CJK message gets accurate word count in plan().
        turn = await ask.plan(ctx_super, [(False, "今天天气真不错我们一起去泡温泉")])
        assert turn is not None
        assert turn.words == 15
        await ask.cog_unload()


class CourtReviewFortuneAuraSkitTests(unittest.IsolatedAsyncioTestCase):
    async def test_court_cjk_parsing_missing_target_reply_and_defend_race(self) -> None:
        # CJK + full-width colon + prefilled </think>
        raw = (
            "reasoning...\n</think>\n"
            "VERDICT\uff1aGUILTY\n"
            "EXPLANATION\uff1a他偷吃了最后一个橘子。证据确凿\uff01第三句不应出现。"
        )
        parsed = court.parse_judgement(raw)
        assert parsed is not None
        assert parsed.verdict == "GUILTY"
        assert parsed.explanation == "他偷吃了最后一个橘子。证据确凿\uff01"

        assert court.is_one_sentence("我当时在温泉里睡觉。")
        assert not court.is_one_sentence("我当时在睡觉。真的不是我\uff01")
        assert court.parse_vote("guilty\uff01") is True
        assert court.parse_vote("not guilty。") is False

        with tempfile.TemporaryDirectory() as folder:
            store = Store(Path(folder) / "court.db")
            ask = Ask(store=store)
            cog = court.Court(store, random.Random(0), ask)

            # Missing target without reply -> helpful COURT_USAGE.
            ctx_no_target, sent_no_target = make_ctx()
            await call_cmd(cog.court, cog, ctx_no_target, None, claim="")
            assert sent_no_target[0]["kwargs"]["view"].text == court.COURT_USAGE

            # Missing target WITH reply -> resolves replied-to member!
            bob = make_member(2, "Bob")
            parent_msg = MagicMock(spec=discord.Message)
            parent_msg.id = 500
            parent_msg.author = bob
            parent_msg.channel = SimpleNamespace(id=20)
            ref = SimpleNamespace(message_id=500, resolved=parent_msg)
            ctx_reply, _ = make_ctx(reference=ref, members={2: bob})
            resolved: list[tuple[int, str]] = []

            async def fake_run(
                _ctx: Any, defendant: discord.Member, claim: str, **_kw: Any
            ) -> None:
                resolved.append((defendant.id, claim))

            with patch.object(cog, "run_court", side_effect=fake_run):
                await call_cmd(cog.court, cog, ctx_reply, None, claim="stole the yuzu")
            assert resolved == [(2, "stole the yuzu")]

            # super_court with empty args -> SUPER_COURT_USAGE.
            ctx_sc, sent_sc = make_ctx()
            await cog.super_court(ctx_sc, "")
            assert sent_sc[0]["kwargs"]["view"].text == court.SUPER_COURT_USAGE

            # Defend race when future is already done -> no InvalidStateError.
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[str] = loop.create_future()
            fut.set_result("already answered")
            cog.cases[(10, 1)] = court.Case(
                cast("discord.abc.Messageable", ctx_no_target.channel), fut, accuser=2
            )
            ctx_race, sent_race = make_ctx(guild_id=10, channel_id=20, author_id=1)
            await call_cmd(cog.defend, cog, ctx_race, defence="One more try.")
            assert sent_race[0]["kwargs"]["view"].text == messages.NO_DEFENDER_CASE

            # Jury without mentioning defendant infers the single open case in channel.
            cog.cases.clear()
            fut2: asyncio.Future[str] = loop.create_future()
            cog.cases[(10, 2)] = court.Case(
                cast("discord.abc.Messageable", ctx_no_target.channel), fut2, accuser=3
            )
            ctx_juror, sent_juror = make_ctx(guild_id=10, channel_id=20, author_id=4)
            await call_cmd(cog.jury, cog, ctx_juror, None, vote="guilty\uff01")
            assert cog.cases[(10, 2)].votes == {4: True}
            assert "GUILTY" in sent_juror[0]["kwargs"]["view"].text
            store.close()

    async def test_review_cjk_fullwidth_and_custom_emoji_shortening(self) -> None:
        raw = (
            "<think>analyzing move</think>\n"
            "WHY\uff1a这步棋直接放弃了温泉中心。橘子都滚掉了\uff01多余的第三句。\n"
            "BETTER\uff1a「不如大家一起泡温泉」\n"
            "BETTER-WHY\uff1a这样大家都能开心。第二句忽略。"
        )
        verdict = review.parse_verdict(raw, "blunder")
        assert verdict is not None
        assert verdict.why == "这步棋直接放弃了温泉中心。橘子都滚掉了\uff01"
        assert verdict.better == "不如大家一起泡温泉"
        assert verdict.better_why == "这样大家都能开心。"

        shortened = review.short("hi <:capy_wow:123456789012345678>", 12)
        assert "<:capy" not in shortened

    async def test_fortune_tarot_cjk_emoji_and_bond_ergonomics(self) -> None:
        # Custom emoji walls don't turn into snowflake IDs in tarot/oracle.
        assert tarot.clean_question("<:capy:1234567890><a:spin:9876543210>") == ""
        cjk_q = "今天运势怎么样\uff1f"
        assert tarot.clean_question(f"<:capy:123> {cjk_q}") == cjk_q
        assert tarot.clean_question("will <@123456> win?") == "will win?"

        # Horoscope accepts emojis, 3-letter prefixes, and Chinese zodiac signs.
        assert fortune_text.find_sign("leo") == 4
        assert fortune_text.find_sign("♌") == 4
        assert fortune_text.find_sign("sag") == 8
        assert fortune_text.find_sign("狮子座") == 4
        assert fortune_text.find_sign("天蝎") == 7
        assert fortune_text.find_sign("potato") is None

        ask = Ask()
        cog = fortune.Fortune(random.Random(0), ask)

        # Unknown sign gives helpful hint instead of silent generic menu.
        ctx_h, sent_h = make_ctx()
        await call_cmd(cog.horoscope, cog, ctx_h, sign="potato")
        assert "Unknown sign `potato`" in sent_h[0]["kwargs"]["view"].text

        # ?bond without argument shows BOND_USAGE.
        ctx_b, sent_b = make_ctx()
        await call_cmd(cog.bond, cog, ctx_b, None)
        assert sent_b[0]["kwargs"]["view"].text == fortune_text.BOND_USAGE

        # ?bond replying to a friend resolves that friend!
        alice = make_member(2, "Alice")
        parent_msg = MagicMock(spec=discord.Message)
        parent_msg.id = 600
        parent_msg.author = alice
        parent_msg.channel = SimpleNamespace(id=20)
        ctx_br, sent_br = make_ctx(
            reference=SimpleNamespace(message_id=600, resolved=parent_msg),
            members={2: alice},
        )
        await call_cmd(cog.bond, cog, ctx_br, None)
        assert "Bond of User1 and Alice" in sent_br[0]["kwargs"]["view"].text

    async def test_aura_cjk_title_meta_stripping_and_emoji_fallback(self) -> None:
        assert aura.parse_rating("<think>maybe 9") is None
        assert aura.parse_rating("thinking...\n</think>\n8/10") == 8

        assert (
            aura.clean_title(
                "<think>fun title</think>\n"
                "Here is the honorary title:\n"
                "Royal Auditor of Suspicious Ducks"
            )
            == "Royal Auditor of Suspicious Ducks"
        )
        assert aura.clean_title("Title\uff1a橘子之王") == "橘子之王"
        assert aura.clean_title("Duke") == ""

        # Custom-emoji-only description falls back to funny title (no snowflake IDs).
        fb = aura.fallback_title(random.Random(0), "<:capy_dance:123456789012345678>")
        assert "123456789012345678" not in fb

        with tempfile.TemporaryDirectory() as folder:
            store = Store(Path(folder) / "aura.db")
            ask = Ask(store=store)
            cog = aura.Aura(store, random.Random(0), ask)

            # DM auraboard sends GUILD_ONLY instead of silent return.
            ctx_dm, sent_dm = make_ctx(guild_id=None)
            await call_cmd(cog.auraboard, cog, ctx_dm)
            assert sent_dm[0]["kwargs"]["view"].text == messages.GUILD_ONLY
            store.close()

    async def test_skit_and_voice_hygiene(self) -> None:
        # CJK topic without spaces around English cast names.
        cast_found = skit.pick_skit_cast("Karen检查Pip的烤面包机", random.Random(0))
        assert "karen" in cast_found
        assert "young_male" in cast_found

        # Substring false positive guard ("pipe" != "pip").
        cast_pipe = skit.pick_skit_cast("fixing a water pipe", random.Random(4))
        assert len(cast_pipe) == 2

        # Colon inside bold (**Grandpa:**), full-width colon, bullets, and <think>.
        raw_skit = (
            "<think>write comedy</think>\n"
            "Sure! Here's a skit:\n"
            "- **Grandpa:** **i just wanted a nap.**\n"
            "2. Karen\uff1a「热水温度不达标\uff01」\n"
            "Pip\uff1a我造了一个橘子加热器。"
        )
        lines = skit.parse_skit(raw_skit, ("old_man", "karen", "young_male"))
        assert len(lines) == 3
        assert lines[0] == skit.SkitLine("old_man", "Grandpa", "i just wanted a nap.")
        assert lines[1] == skit.SkitLine("karen", "Karen", "热水温度不达标\uff01")
        assert lines[2] == skit.SkitLine("young_male", "Pip", "我造了一个橘子加热器。")

        card = skit.format_skit_card("line1\n**line2**", lines)
        assert card.splitlines()[0] == "🎭 **Capy Skit — line1 line2**"

        # Voice helpers
        cjk_line = "<think>hmm</think>\nHere is a line: 第一句。第二句\uff01第三句。"
        assert first_sentences(cjk_line, 2) == "第一句。第二句\uff01"
        wish_raw = "<think>x</think>\nHere is my wish:\nWish: A warm spoon."
        assert clean_wish(wish_raw) == "a warm spoon"
        assert wish_member_name("Pip <:star:1234567890>") == "Pip"


if __name__ == "__main__":
    unittest.main()
