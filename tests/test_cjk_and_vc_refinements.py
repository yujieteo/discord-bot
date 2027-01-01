# ruff: noqa: RUF001
import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import discord
from discord.ext import commands

from friendbot import (
    gameshow,
    gemini_live,
    kokoro,
    quip_engine,
    speech,
    tts,
    tts_presets,
    tts_translate,
    ui,
    voice_filters,
)
from friendbot.personas import Voice


def _load_speech_worker() -> Any:
    worker_path = Path(__file__).resolve().parent.parent / "speech" / "worker.py"
    spec = importlib.util.spec_from_file_location("speech_worker_test", worker_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


WORKER = _load_speech_worker()


class SpeechWorkerCJKTests(unittest.TestCase):
    def test_kana_to_ipa_preserves_vowels_and_digraphs(self) -> None:
        ipa_hello = WORKER.kana_to_ipa("こんにちは")
        self.assertIn("a", ipa_hello)
        self.assertTrue(ipa_hello.endswith("wa"))

        ipa_bye = WORKER.kana_to_ipa("さようなら")
        self.assertEqual(ipa_bye, "sajoɯnaɾa")

        ipa_kata = WORKER.kana_to_ipa("アイウエオ")
        self.assertEqual(ipa_kata, "aiɯeo")

        ipa_yoon = WORKER.kana_to_ipa("きゃしゃちゃ")
        self.assertEqual(ipa_yoon, "kʲaɕatɕa")

    def test_clean_espeak_ipa_strips_tags_and_retroflex_dots(self) -> None:
        raw = "(en)həlˈəʊ(cmn) ni2χɑu2 s.i.5 tɕiɛ5 ts.ha2n"
        cleaned = WORKER.clean_espeak_ipa(raw, "cmn")
        self.assertNotIn("(en)", cleaned)
        self.assertNotIn("(cmn)", cleaned)
        self.assertNotIn(".", cleaned)
        self.assertIn("ʂɨ", cleaned)
        self.assertIn("ʈʂʰ", cleaned)

        ja_raw = "säjo̞ɯᵝnäɽä"
        self.assertEqual(WORKER.clean_espeak_ipa(ja_raw, "ja"), "sajoɯᵝnaɽa")

    def test_phonemize_multilingual_routes_scripts(self) -> None:
        calls: list[tuple[str, str]] = []

        class FakeTokenizer:
            def phonemize(self, text: str, lang: str = "en-us") -> str:
                calls.append((text, lang))
                return f"ph_{lang}_{len(text)}"

        engine = SimpleNamespace(tokenizer=FakeTokenizer())

        # Cantonese markers route to yue
        out_yue = WORKER.phonemize_multilingual(engine, "屌你老母個仆街冚家鏟", "en-us")
        self.assertIn("ph_yue_", out_yue)
        self.assertTrue(all(lang == "yue" for _, lang in calls))

        calls.clear()
        # Mandarin routes to cmn, embedded Latin routes to en-us
        out_mix = WORKER.phonemize_multilingual(engine, "hello 你好 world", "en-us")
        self.assertIn("ph_cmn_", out_mix)
        self.assertIn("ph_en-us_", out_mix)
        langs = [lang for _, lang in calls]
        self.assertIn("cmn", langs)
        self.assertIn("en-us", langs)

        calls.clear()
        # Korean Hangul routes to ko
        out_ko = WORKER.phonemize_multilingual(engine, "안녕하세요", "en-us")
        self.assertIn("ph_ko_", out_ko)
        self.assertEqual(calls, [("안녕하세요", "ko")])

        calls.clear()
        # Japanese kana + common kanji never calls espeak with en-us or ja!
        out_ja = WORKER.phonemize_multilingual(engine, "こんにちは世界", "en-us")
        self.assertIn("sekai", out_ja)
        self.assertEqual(calls, [])


class KokoroCJKRoutingTests(unittest.TestCase):
    def test_detect_cjk_language(self) -> None:
        self.assertEqual(kokoro.detect_cjk_language("你好世界"), "cmn")
        self.assertEqual(kokoro.detect_cjk_language("屌你老母個仆街冚家鏟"), "yue")
        self.assertEqual(kokoro.detect_cjk_language("撚"), "yue")
        self.assertEqual(kokoro.detect_cjk_language("こんにちは世界"), "ja")
        self.assertEqual(kokoro.detect_cjk_language("안녕하세요"), "ko")
        self.assertIsNone(kokoro.detect_cjk_language("hello world"))

    def test_resolve_voice_and_lang_switches_to_native_cjk_voice(self) -> None:
        v_fem, lang_yue = kokoro.resolve_voice_and_lang(
            "屌你老母", Voice("af_bella", 0, 1.0)
        )
        self.assertEqual(v_fem.name, "zf_xiaobei")
        self.assertEqual(lang_yue, "yue")

        v_male, lang_cmn = kokoro.resolve_voice_and_lang(
            "你好世界", Voice("am_michael", 0, 1.0)
        )
        self.assertEqual(v_male.name, "zm_yunxi")
        self.assertEqual(lang_cmn, "cmn")

        v_ja, lang_ja = kokoro.resolve_voice_and_lang(
            "こんにちは", Voice("af_heart", 0, 1.0)
        )
        self.assertEqual(v_ja.name, "jf_alpha")
        self.assertEqual(lang_ja, "ja")


class SpeechHygieneTests(unittest.TestCase):
    def test_custom_emoji_walls_deduped_and_capped(self) -> None:
        # 6 identical emojis collapse to 1
        repeated = " ".join(["<a:catplosion:1537461559906009148>"] * 6)
        self.assertEqual(speech.speech_text(repeated, {}), "catplosion")

        # 5 distinct concatenated emojis are space-separated and capped at 3
        wall = "<:More:1><:approve:2><:delete_source:3><:cancel:4><:botmanager:5>"
        cleaned = speech.speech_text(wall, {})
        self.assertEqual(cleaned, "More approve delete source")

    def test_spam_runs_collapsed(self) -> None:
        screams = "A" * 60
        self.assertEqual(speech.collapse_spam_runs(screams), "AAAA")

        word_spam = " ".join(["a"] * 40)
        self.assertEqual(speech.collapse_spam_runs(word_spam), "a a a")


class GeminiLiveRefinementTests(unittest.IsolatedAsyncioTestCase):
    def test_meta_leak_catches_real_leaks_even_with_stage_cue(self) -> None:
        expected = "(enthusiastic game show host) Round 1! Which planet is red?"
        self.assertTrue(
            gemini_live.looks_like_meta_leak(
                "enthusiastic tone of a game show host.", expected
            )
        )
        self.assertTrue(gemini_live.looks_like_meta_leak("as requested.", expected))
        self.assertTrue(
            gemini_live.looks_like_meta_leak(
                "Based on the user's instructions, I will perform the dialogue.",
                expected,
            )
        )
        # Valid delivery passes
        self.assertFalse(
            gemini_live.looks_like_meta_leak("Round 1! Which planet is red?", expected)
        )

    def test_meta_leak_handles_cjk(self) -> None:
        self.assertFalse(gemini_live.looks_like_meta_leak("你好世界", "你好世界"))
        self.assertTrue(
            gemini_live.looks_like_meta_leak(
                "I cannot fulfill this request as requested.", "你好世界"
            )
        )

    async def test_collect_mono_pcm_raises_when_all_attempts_leak(self) -> None:
        client = gemini_live.GeminiLive()
        client._collect_mono_pcm_once = AsyncMock(  # type: ignore[method-assign]
            return_value=(b"\x00\x00" * 100, 24000, "as requested, word-for-word.")
        )
        with self.assertRaises(gemini_live.GeminiLiveError):
            await client._collect_mono_pcm(
                "(enthusiastic game show host) Hello friends!", "Puck"
            )
        self.assertEqual(client._collect_mono_pcm_once.await_count, 2)

    async def test_rest_tts_429_triggers_cooldown(self) -> None:
        client = gemini_live.GeminiLive(rest_tts_model="models/test-rest-tts")
        client._synthesize_rest_mono_pcm = AsyncMock(  # type: ignore[method-assign]
            side_effect=gemini_live.GeminiQuotaError("HTTP 429")
        )
        client._collect_mono_pcm = AsyncMock(  # type: ignore[method-assign]
            return_value=(b"\x01\x00" * 480, 24000)
        )
        voice = Voice("am_puck", 0, 1.0)
        await client.synthesize_pcm("First line", voice)
        await client.synthesize_pcm("Second line", voice)
        # REST TTS was called only ONCE; second call skipped due to 429 cooldown
        self.assertEqual(client._synthesize_rest_mono_pcm.await_count, 1)
        self.assertEqual(client._collect_mono_pcm.await_count, 2)


class VoiceFilterAndTTSTests(unittest.IsolatedAsyncioTestCase):
    def test_clear_filter_aliases(self) -> None:
        for flag in ("--clear", "--off", "--none", "--clean"):
            parsed = voice_filters.parse_voice_flags(f"{flag} hello world")
            self.assertTrue(parsed.clear_filter, flag)
            self.assertEqual(parsed.text, "hello world")

    def test_cjk_clause_splitting(self) -> None:
        text = "今天天气真好。我们来玩游戏吧！你准备好了吗？"
        clauses = tts_presets.split_clauses(text, max_clause=12)
        self.assertGreaterEqual(len(clauses), 2)

    def test_trim_autotts_text(self) -> None:
        long_text = " ".join(["word"] * 150)
        trimmed, was_trimmed = tts_presets.trim_autotts_text(long_text, limit=50)
        self.assertTrue(was_trimmed)
        self.assertLessEqual(len(trimmed), 50)

    def test_parse_translate_spec_all_way(self) -> None:
        # Auto-detect foreign text -> English
        self.assertEqual(
            tts_translate.parse_translate_spec("喉糖"), ("", "english", "喉糖")
        )
        self.assertEqual(
            tts_translate.parse_translate_spec("bonjour tout le monde"),
            ("", "english", "bonjour tout le monde"),
        )
        # Explicit source -> target pairs
        self.assertEqual(
            tts_translate.parse_translate_spec("zh->en 喉糖"), ("zh", "en", "喉糖")
        )
        self.assertEqual(
            tts_translate.parse_translate_spec("yue->ja 屌你老母"),
            ("yue", "ja", "屌你老母"),
        )
        self.assertEqual(
            tts_translate.parse_translate_spec("chinese to french 你好"),
            ("chinese", "french", "你好"),
        )
        self.assertEqual(
            tts_translate.parse_translate_spec("from cantonese to english 喉糖"),
            ("cantonese", "english", "喉糖"),
        )
        # Arbitrary target with "to <lang>"
        self.assertEqual(
            tts_translate.parse_translate_spec("to klingon hello"),
            ("", "klingon", "hello"),
        )
        # Standard target language + text (backwards compatible)
        self.assertEqual(
            tts_translate.parse_translate_spec("japanese hello everyone"),
            ("", "japanese", "hello everyone"),
        )
        # Bare known language (for reply-to-message or help)
        self.assertEqual(
            tts_translate.parse_translate_spec("spanish"), ("", "spanish", "")
        )
        self.assertEqual(tts_translate.parse_translate_spec("zh->ja"), ("zh", "ja", ""))

    async def test_translate_supports_auto_english_and_replied_message(self) -> None:
        worker = MagicMock()
        worker.start = AsyncMock()
        worker.synthesize_tts_ogg = AsyncMock(
            return_value=speech.Clip(b"OggS", 1.0, b"\x40" * 16)
        )
        ask = MagicMock()
        ask.lock = __import__("asyncio").Lock()
        ask.request = AsyncMock(return_value="throat lozenge")
        cog = tts.TTS(worker, ask=ask)

        replied = MagicMock(spec=discord.Message)
        replied.content = "喉糖"

        ctx = MagicMock()
        ctx.guild = MagicMock(spec=discord.Guild)
        ctx.guild.id = 999
        ctx.guild.me = MagicMock()
        ctx.author = MagicMock(spec=discord.Member)
        ctx.author.id = 7
        ctx.author.voice = None
        ctx.channel = MagicMock(spec=discord.TextChannel)
        ctx.channel.id = 888
        ctx.channel.guild = ctx.guild
        ctx.channel.permissions_for.return_value = SimpleNamespace(
            view_channel=True,
            send_messages=True,
            attach_files=True,
            send_voice_messages=True,
        )
        ctx.typing = MagicMock(
            return_value=MagicMock(
                __aenter__=AsyncMock(return_value=None),
                __aexit__=AsyncMock(return_value=None),
            )
        )
        ctx.message = MagicMock()
        ctx.message.id = 12345
        ctx.message.mentions = []
        ctx.message.reference = SimpleNamespace(resolved=replied, message_id=99)
        ctx.reply = AsyncMock()
        ctx.send = AsyncMock()

        orig_upload = tts.upload
        tts.upload = AsyncMock()
        try:
            # Reply to foreign message with bare ?translate -> English!
            await cog._run_translate(ctx, "", use_super=False)
        finally:
            tts.upload = orig_upload

        ask.request.assert_awaited_once()
        ctx.reply.assert_awaited()
        worker.synthesize_tts_ogg.assert_awaited_once()
        self.assertEqual(worker.synthesize_tts_ogg.await_args.args[0], "throat lozenge")

    async def test_connect_channel_cleans_up_stale_disconnected_vc(self) -> None:
        worker = MagicMock()
        worker.start = AsyncMock()
        cog = tts.TTS(worker)
        stale_vc = MagicMock(spec=discord.VoiceClient)
        stale_vc.is_connected.return_value = False
        stale_vc.disconnect = AsyncMock()
        new_vc = MagicMock(spec=discord.VoiceClient)
        new_vc.is_connected.return_value = True

        guild = MagicMock(spec=discord.Guild)
        guild.id = 123
        guild.voice_client = stale_vc
        guild.me = MagicMock()

        channel = MagicMock(spec=discord.VoiceChannel)
        channel.id = 456
        channel.permissions_for.return_value = SimpleNamespace(
            view_channel=True, connect=True, speak=True
        )
        channel.connect = AsyncMock(return_value=new_vc)

        original_can_post = tts.can_post
        tts.can_post = lambda _ch: True
        try:
            connected = await cog._connect_channel(guild, channel)
        finally:
            tts.can_post = original_can_post

        self.assertIs(connected, new_vc)
        stale_vc.disconnect.assert_awaited_once_with(force=True)
        channel.connect.assert_awaited_once_with(self_deaf=True)


class GameShowAndQuipRefinementTests(unittest.IsolatedAsyncioTestCase):
    def test_parse_bot_count_and_host_style_flags(self) -> None:
        bots, rest = gameshow.parse_bot_count("--bots=2 space trivia")
        self.assertEqual(bots, 2)
        self.assertEqual(rest, "space trivia")

        bots2, rest2 = gameshow.parse_bot_count("--bot=3 cats")
        self.assertEqual(bots2, 3)
        self.assertEqual(rest2, "cats")

        style, rest3 = gameshow.parse_host_style("--host=unenthusiastic cats")
        self.assertEqual(style, "unenthusiastic")
        self.assertEqual(rest3, "cats")

    def test_schedule_round_matchups_avoids_bot_vs_bot_duels(self) -> None:
        humans = [1, 2, 3, 4, 5]
        bots = [-1, -2, -3, -4, -5]
        prompts = [f"Prompt {i}" for i in range(10)]
        matchups = quip_engine.schedule_round_matchups(
            humans + bots, prompts, bot_ids=bots
        )
        self.assertEqual(len(matchups), 10)
        bot_set = set(bots)
        for m in matchups:
            self.assertFalse(
                m.author_a in bot_set and m.author_b in bot_set,
                f"Unexpected bot-vs-bot duel: {m.authors}",
            )

    async def test_choice_vote_view_sets_all_voted(self) -> None:
        view = gameshow.ChoiceVoteView(
            ("A", "B"), timeout=10, expected_voters=frozenset({10, 20})
        )
        self.assertFalse(view.all_voted.is_set())
        cb_a = view.children[0].callback  # type: ignore[attr-defined]
        for uid in (10, 20):
            interaction = MagicMock()
            interaction.channel = MagicMock()
            interaction.user = SimpleNamespace(id=uid, display_name=f"User{uid}")
            interaction.response = MagicMock()
            interaction.response.send_message = AsyncMock()
            orig = gameshow.can_post
            gameshow.can_post = lambda _ch: True
            try:
                await cb_a(interaction)
            finally:
                gameshow.can_post = orig
        self.assertTrue(view.all_voted.is_set())


class UIHardeningTests(unittest.IsolatedAsyncioTestCase):
    async def test_card_clamps_text_display_to_4000_chars(self) -> None:
        card = ui.Card(["x" * 5000], ui.CAPY)
        container = card.children[0]
        text_item = container.children[0]  # type: ignore[attr-defined]
        self.assertLessEqual(len(text_item.content), 4000)
        self.assertTrue(text_item.content.endswith("…"))

    async def test_ui_run_ignores_expired_interaction(self) -> None:
        interaction = MagicMock()
        interaction.channel = MagicMock()
        interaction.message = MagicMock()
        interaction.client = MagicMock(spec=commands.Bot)
        interaction.response = MagicMock()
        interaction.response.is_done.return_value = False
        resp = SimpleNamespace(status=404, reason="Not Found")
        interaction.response.defer = AsyncMock(
            side_effect=discord.NotFound(resp, "Unknown interaction")  # type: ignore[arg-type]
        )
        orig = ui.can_post
        ui.can_post = lambda _ch: True
        try:
            await ui.run(interaction, "filters")
        finally:
            ui.can_post = orig
        interaction.client.invoke.assert_not_called()


if __name__ == "__main__":
    unittest.main()
