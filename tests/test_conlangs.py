# ruff: noqa: RUF001, RUF003
import asyncio
import unittest
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import discord

from friendbot import conlangs, gemini_live, kokoro, slash
from friendbot.personas import Voice
from friendbot.speech import Clip
from friendbot.tts import TTS
from friendbot.tts_translate import parse_translate_spec
from speech import conlang_g2p
from speech import worker as speech_worker


class ConlangG2PTests(unittest.TestCase):
    def test_all_eight_conlangs_present(self) -> None:
        keys = {spec.key for spec in conlangs.all_conlangs()}
        self.assertEqual(
            keys,
            {
                "klingon",
                "high_valyrian",
                "dothraki",
                "quenya",
                "sindarin",
                "navi",
                "belter",
                "lojban",
            },
        )
        for spec in conlangs.all_conlangs():
            self.assertTrue(conlang_g2p.is_conlang_code(spec.lang_code))
            self.assertIsNotNone(speech_worker.LANG_PATTERN.fullmatch(spec.lang_code))

    def test_100_percent_kokoro_vocab_coverage_across_all_lexicons_and_corpora(
        self,
    ) -> None:
        """Every lexicon word & corpus sentence across all 8 conlangs is Kokoro-safe."""
        for spec in conlangs.all_conlangs():
            for entry in spec.lexicon:
                ipa = conlang_g2p.text_to_kokoro_ipa(entry.word, spec.lang_code)
                self.assertTrue(
                    ipa.strip(),
                    f"Empty Kokoro IPA for {spec.key}:{entry.word!r}",
                )
                bad = set(ipa) - conlang_g2p.KOKORO_VOCAB
                self.assertEqual(
                    bad,
                    set(),
                    f"OOV Kokoro symbols {bad!r} for {spec.key}:{entry.word!r}",
                )
                self.assertNotIn(
                    "g",
                    ipa,
                    f"ASCII 'g' leaked for {spec.key}:{entry.word!r} -> {ipa!r}",
                )
            for pair in spec.corpus:
                ipa = conlang_g2p.text_to_kokoro_ipa(pair.dst, spec.lang_code)
                self.assertTrue(
                    ipa.strip(),
                    f"Empty Kokoro IPA for corpus {spec.key}:{pair.dst!r}",
                )
                bad = set(ipa) - conlang_g2p.KOKORO_VOCAB
                self.assertEqual(
                    bad,
                    set(),
                    f"OOV Kokoro symbols {bad!r} for {spec.key}:{pair.dst!r}",
                )

    def test_phonological_minimal_pair_contrasts(self) -> None:
        # Klingon: q (/q/) vs Q (/q͡χ/), n vs ng, ' (/ʔ/), tlh (/t͡ɬ/)
        self.assertNotEqual(
            conlang_g2p.text_to_phonemic_ipa("qab", "x-tlh"),
            conlang_g2p.text_to_phonemic_ipa("Qab", "x-tlh"),
        )
        self.assertIn("ŋ", conlang_g2p.text_to_phonemic_ipa("tlhIngan", "x-tlh"))
        self.assertIn("ʔ", conlang_g2p.text_to_phonemic_ipa("Qapla'", "x-tlh"))
        self.assertIn("ɬ", conlang_g2p.text_to_phonemic_ipa("tlhIngan", "x-tlh"))

        # High Valyrian: vowel length contrast a vs ā, ñ -> ɲ
        hv_short = conlang_g2p.text_to_kokoro_ipa("vala", "x-hv")
        hv_long = conlang_g2p.text_to_kokoro_ipa("vālā", "x-hv")
        self.assertNotEqual(hv_short, hv_long)
        self.assertIn("ː", hv_long)
        self.assertIn("ɲ", conlang_g2p.text_to_phonemic_ipa("ñuha", "x-hv"))

        # Dothraki: k vs kh vs q
        d_k = conlang_g2p.text_to_phonemic_ipa("ka", "x-doth")
        d_kh = conlang_g2p.text_to_phonemic_ipa("kha", "x-doth")
        d_q = conlang_g2p.text_to_phonemic_ipa("qa", "x-doth")
        self.assertEqual(len({d_k, d_kh, d_q}), 3)

        # Sindarin: final f -> v vs initial f -> f
        self.assertTrue(conlang_g2p.text_to_phonemic_ipa("nef", "x-sjn").endswith("v"))
        self.assertTrue(
            conlang_g2p.text_to_phonemic_ipa("far", "x-sjn").startswith("f")
        )

        # Na'vi: ejective px/tx/kx vs plain p/t/k
        self.assertIn("ʼ", conlang_g2p.text_to_phonemic_ipa("pxim", "x-navi"))
        self.assertNotIn("ʼ", conlang_g2p.text_to_phonemic_ipa("pim", "x-navi"))
        self.assertIn("æ", conlang_g2p.text_to_phonemic_ipa("ä", "x-navi"))

        # Lojban: c -> ʃ, j -> ʒ, x -> x, ' -> h
        self.assertIn("ʃ", conlang_g2p.text_to_phonemic_ipa("coi", "x-jbo"))
        self.assertIn("ʒ", conlang_g2p.text_to_phonemic_ipa("jinga", "x-jbo"))
        self.assertIn("h", conlang_g2p.text_to_phonemic_ipa("co'o", "x-jbo"))

    def test_speech_worker_routes_conlang_through_is_phonemes_true(self) -> None:
        calls: list[dict[str, Any]] = []

        class FakeSamples:
            def __len__(self) -> int:
                return 2

            def clip(self, _lo: float, _hi: float) -> "FakeSamples":
                return self

            def __mul__(self, _scale: float) -> "FakeSamples":
                return self

            def astype(self, _dtype: str) -> "FakeSamples":
                return self

            def tobytes(self) -> bytes:
                return b"\x00\x00\x01\x00"

        class FakeEngine:
            def create(
                self,
                text: str,
                *,
                voice: str,
                speed: float,
                lang: str,
                is_phonemes: bool = False,
            ) -> tuple[FakeSamples, int]:
                calls.append(
                    {
                        "text": text,
                        "voice": voice,
                        "speed": speed,
                        "lang": lang,
                        "is_phonemes": is_phonemes,
                    }
                )
                return FakeSamples(), 24000

        w = speech_worker.Worker(lambda: FakeEngine())
        w._engine = FakeEngine()
        res = w._synthesize("Heghlu'meH QaQ jajvam.", "am_fenrir", 1.0, "x-tlh")
        self.assertTrue(res["wav_base64"])
        self.assertEqual(res["sample_rate"], 24000)
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0]["is_phonemes"])
        self.assertEqual(calls[0]["voice"], "am_fenrir")
        self.assertEqual(set(calls[0]["text"]) - conlang_g2p.KOKORO_VOCAB, set())


class KlingonValidatorTests(unittest.TestCase):
    def test_canonical_okrand_corpus_all_valid(self) -> None:
        spec = conlangs.get_conlang("klingon")
        assert spec is not None
        for pair in spec.corpus:
            res = conlangs.validate_klingon(pair.dst)
            self.assertTrue(
                res.valid,
                f"Expected valid Klingon for {pair.dst!r}, got {res.errors}",
            )

    def test_invalid_casing_detected_and_normalized(self) -> None:
        res = conlangs.validate_klingon("qapla', tlhingan jup!")
        self.assertFalse(res.valid)
        self.assertEqual(res.normalized, "Qapla', tlhIngan jup!")
        self.assertTrue(conlangs.validate_klingon(res.normalized).valid)

    def test_forbidden_letters_rejected(self) -> None:
        res = conlangs.validate_klingon("klingon fox")
        self.assertFalse(res.valid)
        self.assertTrue(any("invalid Klingon orthography" in e for e in res.errors))

    def test_verb_suffix_type_ordering_enforced(self) -> None:
        # Valid: Hegh (die) + nIS (Type 2) + pu' (Type 7)
        self.assertTrue(conlangs.validate_klingon("HeghnISpu'").valid)
        # Valid: jI- (1SG) + Sop (eat) + laH (Type 5) + be' (rover)
        self.assertTrue(conlangs.validate_klingon("jISoplaHbe'").valid)
        # Invalid: Type 7 (-pu') before Type 2 (-nIS)
        bad_order = conlangs.validate_klingon("Heghpu'nIS")
        self.assertFalse(bad_order.valid)
        self.assertTrue(any("Type 2" in e and "Type 7" in e for e in bad_order.errors))
        # Invalid: duplicate Type 7 suffixes (-taH and -pu')
        dup_type = conlangs.validate_klingon("jISoptaHpu'")
        self.assertFalse(dup_type.valid)
        self.assertTrue(any("duplicate Type 7" in e for e in dup_type.errors))


class ConlangDetectionAndRAGTests(unittest.TestCase):
    def test_detect_conlang_on_canonical_phrases(self) -> None:
        cases = [
            ("nuqneH?", "klingon"),
            ("Heghlu'meH QaQ jajvam.", "klingon"),
            ("Valar morghulis.", "high_valyrian"),
            ("Dracarys!", "high_valyrian"),
            ("Hash yer dothrae chek?", "dothraki"),
            ("Elen síla lúmenn' omentielvo.", "quenya"),
            ("Pedo mellon a minno.", "sindarin"),
            ("Oel ngati kameie.", "navi"),
            ("Sasa ke, beratna?", "belter"),
            ("coi rodo mi prami do", "lojban"),
        ]
        for phrase, expected_key in cases:
            found = conlangs.detect_conlang(phrase)
            self.assertIsNotNone(
                found, f"Failed to detect {expected_key} in {phrase!r}"
            )
            assert found is not None
            self.assertEqual(found.key, expected_key, f"Misdetected {phrase!r}")

    def test_no_false_positives_on_natural_languages(self) -> None:
        natural = [
            "Hello everyone, how are you today?",
            "I love my friend and I am happy.",
            "Good morning, let's go eat food.",
            "Bonjour tout le monde, comment allez-vous?",
            "Buenos días amigos, qué tal?",
            "Guten Morgen zusammen!",
            "喉糖",
            "こんにちはみんな",
        ]
        for phrase in natural:
            self.assertIsNone(
                conlangs.detect_conlang(phrase),
                f"False positive conlang detection on {phrase!r}",
            )

    def test_rag_retrieves_attested_roots_both_directions(self) -> None:
        klingon = conlangs.get_conlang("klingon")
        assert klingon is not None
        to_ctx = conlangs.retrieve_lexicon_context(
            klingon, "Today is a good day to die.", direction="to_conlang"
        )
        self.assertIn("Heghlu'meH QaQ jajvam.", to_ctx)
        self.assertIn("Hegh", to_ctx)
        self.assertIn("QaQ", to_ctx)

        from_ctx = conlangs.retrieve_lexicon_context(
            klingon, "jIyajbe'", direction="from_conlang"
        )
        self.assertIn("yaj", from_ctx)
        self.assertIn("jIyajbe'.", from_ctx)

    def test_parse_translate_spec_multiword_and_conlang_pairs(self) -> None:
        self.assertEqual(
            parse_translate_spec("high valyrian all men must die"),
            ("", "high valyrian", "all men must die"),
        )
        self.assertEqual(
            parse_translate_spec("high valyrian -> klingon Valar morghulis"),
            ("high valyrian", "klingon", "Valar morghulis"),
        )
        self.assertEqual(
            parse_translate_spec("from high valyrian to belter creole Valar morghulis"),
            ("high valyrian", "belter creole", "Valar morghulis"),
        )
        self.assertEqual(
            parse_translate_spec("to na'vi I see you"),
            ("", "na'vi", "I see you"),
        )
        self.assertEqual(
            parse_translate_spec("na'vi->en Oel ngati kameie"),
            ("na'vi", "en", "Oel ngati kameie"),
        )
        self.assertEqual(
            parse_translate_spec("nuqneH?"),
            ("", "english", "nuqneH?"),
        )

    def test_kokoro_voice_and_lang_routing(self) -> None:
        default = Voice("af_heart", 0, 1.0)
        kv = kokoro.voice_for_language("klingon", default)
        self.assertEqual(kv.name, "am_fenrir")
        self.assertEqual(kokoro.lang_for_language("klingon"), "x-tlh")
        self.assertEqual(kokoro.lang_for_language("high valyrian"), "x-hv")
        self.assertEqual(kokoro.lang_for_language("na'vi"), "x-navi")
        resolved_v, resolved_lang = kokoro.resolve_voice_and_lang(
            "Heghlu'meH QaQ jajvam.", kv, explicit_lang="x-tlh"
        )
        self.assertEqual(resolved_v, kv)
        self.assertEqual(resolved_lang, "x-tlh")

    def test_slash_autocomplete_lists_all_conlangs(self) -> None:
        for name in (
            "Klingon",
            "High Valyrian",
            "Dothraki",
            "Quenya",
            "Sindarin",
            "Na'vi",
            "Belter Creole",
            "Lojban",
        ):
            self.assertIn(name, slash.POPULAR_LANGUAGES)


class GeminiConlangPayloadsAndLeakGuardTests(unittest.TestCase):
    def test_conlang_ipa_setup_and_turn_payloads(self) -> None:
        setup = gemini_live.build_setup_payload(
            gemini_live.DEFAULT_MODEL,
            "Fenrir",
            pronunciation_ipa="xɛɣluʔmɛx q͡χɑq͡χ d͡ʒɑd͡ʒvɑm",
            pronunciation_lang="Klingon",
        )
        instr = setup["setup"]["systemInstruction"]["parts"][0]["text"]
        self.assertIn("Klingon", instr)
        self.assertIn("<ipa>", instr)

        turn = gemini_live.build_turn_payload(
            "Heghlu'meH QaQ jajvam.",
            pronunciation_ipa="xɛɣluʔmɛx q͡χɑq͡χ d͡ʒɑd͡ʒvɑm",
            pronunciation_lang="Klingon",
        )
        prompt = turn["clientContent"]["turns"][0]["parts"][0]["text"]
        self.assertIn("<line>Heghlu'meH QaQ jajvam.</line>", prompt)
        self.assertIn("<ipa>/xɛɣluʔmɛx q͡χɑq͡χ d͡ʒɑd͡ʒvɑm/</ipa>", prompt)

    def test_phonetic_mode_leak_guard_tolerates_asr_approx_but_blocks_meta_chatter(
        self,
    ) -> None:
        # Gemini ASR approximates Klingon phonetically — must NOT false-positive
        self.assertFalse(
            gemini_live.looks_like_meta_leak(
                "Heglumeh kak jajvam",
                "Heghlu'meH QaQ jajvam.",
                phonetic_mode=True,
            )
        )
        # Actual meta-commentary MUST still be blocked
        self.assertTrue(
            gemini_live.looks_like_meta_leak(
                "Sure, I'll read that Klingon phrase for you.",
                "Heghlu'meH QaQ jajvam.",
                phonetic_mode=True,
            )
        )


def _fake_ctx(
    *,
    in_vc: bool = False,
    guild_id: int = 1,
    user_id: int = 42,
) -> tuple[Any, list[str]]:
    replies: list[str] = []
    guild = MagicMock(spec=discord.Guild)
    guild.id = guild_id
    guild.voice_client = None
    guild.me = MagicMock()
    guild.me.id = 999

    channel = MagicMock(spec=discord.TextChannel)
    channel.id = 100
    channel.name = "general"
    channel.guild = guild
    perms = MagicMock()
    perms.attach_files = True
    perms.send_messages = True
    perms.view_channel = True
    channel.permissions_for = MagicMock(return_value=perms)

    author = MagicMock(spec=discord.Member)
    author.id = user_id
    author.display_name = "Tester"
    if in_vc:
        vc_chan = MagicMock(spec=discord.VoiceChannel)
        vc_chan.id = 200
        vc_chan.name = "VC"
        vc_chan.guild = guild
        vc_perms = MagicMock()
        vc_perms.view_channel = True
        vc_perms.connect = True
        vc_perms.speak = True
        vc_chan.permissions_for = MagicMock(return_value=vc_perms)
        author.voice = MagicMock()
        author.voice.channel = vc_chan
    else:
        author.voice = None

    ctx = MagicMock()
    ctx.guild = guild
    ctx.channel = channel
    ctx.author = author
    ctx.message = MagicMock()
    ctx.message.id = 555
    ctx.message.reference = None
    ctx.typing = MagicMock(
        return_value=AsyncMock(__aenter__=AsyncMock(), __aexit__=AsyncMock())
    )

    async def fake_reply(*args: Any, **kwargs: Any) -> MagicMock:
        view = kwargs.get("view")
        if view is not None:
            replies.append(str(getattr(view, "_test_text", "")))
        return MagicMock()

    ctx.reply = AsyncMock(side_effect=fake_reply)
    return ctx, replies


class EndToEndConlangTranslateTests(unittest.IsolatedAsyncioTestCase):
    async def test_local_klingon_translate_self_repairs_and_routes_x_tlh(self) -> None:
        ask = MagicMock()
        ask.lock = asyncio.Lock()
        # First reply has out-of-order Klingon suffix (-pu' Type 7 before -nIS Type 2);
        # second reply (self-repair) fixes it to HeghnISpu'.
        ask.request = AsyncMock(
            side_effect=[
                "TRANSLATION: Heghpu'nIS.\nGLOSS: die-PERF-need\nNOTES: none",
                "TRANSLATION: HeghnISpu'.\nGLOSS: die-need-PERF\nNOTES: none",
            ]
        )
        worker = MagicMock()
        worker.start = AsyncMock()
        seen_ogg: list[tuple[str, Voice, str | None]] = []

        async def fake_ogg(
            text: str,
            voice: Voice,
            *,
            filter_name: str = "",
            lang: str | None = None,
        ) -> Clip:
            seen_ogg.append((text, voice, lang))
            return Clip(b"ogg", 1.0, b"\x01")

        worker.synthesize_tts_ogg = AsyncMock(side_effect=fake_ogg)
        tts = TTS(worker, ask=ask)
        ctx, _ = _fake_ctx(in_vc=False)

        shown_cards: list[str] = []

        async def capture_show(_ctx: Any, card: Any) -> None:
            texts = [
                str(c.content)
                for c in card.walk_children()
                if getattr(c, "content", None)
            ]
            shown_cards.append("\n".join(texts))

        from friendbot import tts as tts_mod

        orig_show = tts_mod.ui.show
        orig_upload = tts_mod.upload
        orig_perm = tts_mod.permitted
        tts_mod.ui.show = capture_show  # type: ignore[assignment]
        tts_mod.upload = AsyncMock()  # type: ignore[assignment]
        tts_mod.permitted = lambda _ctx: True  # type: ignore[assignment]
        try:
            await tts._run_translate(ctx, "klingon he needed to die", use_super=False)
        finally:
            tts_mod.ui.show = orig_show
            tts_mod.upload = orig_upload
            tts_mod.permitted = orig_perm

        # Verify self-repair ran (2 calls) and output repaired Klingon + IPA + Gloss
        self.assertEqual(ask.request.await_count, 2)
        self.assertTrue(shown_cards)
        self.assertIn("Klingon (tlhIngan Hol)", shown_cards[0])
        self.assertIn("HeghnISpu'.", shown_cards[0])
        self.assertIn("IPA:", shown_cards[0])
        self.assertIn("Gloss: die-need-PERF", shown_cards[0])

        # Verify local Kokoro received lang="x-tlh" and am_fenrir voice
        self.assertEqual(len(seen_ogg), 1)
        self.assertEqual(seen_ogg[0][0], "HeghnISpu'.")
        self.assertEqual(seen_ogg[0][1].name, "am_fenrir")
        self.assertEqual(seen_ogg[0][2], "x-tlh")

    async def test_super_high_valyrian_uses_gemini_rag_and_ipa_live_voicing(
        self,
    ) -> None:
        ask = MagicMock()
        ask.lock = asyncio.Lock()
        ask.request_gemini = AsyncMock(
            return_value=(
                "TRANSLATION: Valar morghulis.\n"
                "GLOSS: man.COLL.NOM die-OBLIG.3PL\n"
                "NOTES: none"
            )
        )
        worker = MagicMock()
        worker.start = AsyncMock()
        gemini = MagicMock()
        gemini.available = MagicMock(return_value=True)
        seen_gem: list[dict[str, Any]] = []

        async def fake_gem_ogg(text: str, **kwargs: Any) -> Clip:
            seen_gem.append({"text": text, **kwargs})
            return Clip(b"ogg", 1.2, b"\x02")

        gemini.synthesize_ogg = AsyncMock(side_effect=fake_gem_ogg)
        tts = TTS(worker, gemini=gemini, ask=ask)
        ctx, _ = _fake_ctx(in_vc=False)

        shown_cards: list[str] = []

        async def capture_show(_ctx: Any, card: Any) -> None:
            texts = [
                str(c.content)
                for c in card.walk_children()
                if getattr(c, "content", None)
            ]
            shown_cards.append("\n".join(texts))

        from friendbot import tts as tts_mod

        orig_show = tts_mod.ui.show
        orig_upload = tts_mod.upload
        orig_perm = tts_mod.permitted
        tts_mod.ui.show = capture_show  # type: ignore[assignment]
        tts_mod.upload = AsyncMock()  # type: ignore[assignment]
        tts_mod.permitted = lambda _ctx: True  # type: ignore[assignment]
        try:
            await tts._run_translate(
                ctx, "high valyrian All men must die.", use_super=True
            )
        finally:
            tts_mod.ui.show = orig_show
            tts_mod.upload = orig_upload
            tts_mod.permitted = orig_perm

        # Gemini text RAG was called with High Valyrian primary lexicon context
        self.assertEqual(ask.request_gemini.await_count, 1)
        prompt_sent = ask.request_gemini.await_args.args[0][0]["content"]
        self.assertIn("High Valyrian (Valyrio Udrir)", prompt_sent)
        self.assertIn("Valar morghulis.", prompt_sent)

        # Card shows High Valyrian + IPA + Gloss
        self.assertIn("High Valyrian (Valyrio Udrir)", shown_cards[0])
        self.assertIn("Valar morghulis.", shown_cards[0])
        self.assertIn("IPA:", shown_cards[0])
        self.assertIn("Gloss: man.COLL.NOM die-OBLIG.3PL", shown_cards[0])

        # Gemini Live received exact validated text + deterministic IPA guide!
        self.assertEqual(len(seen_gem), 1)
        self.assertEqual(seen_gem[0]["text"], "Valar morghulis.")
        self.assertEqual(seen_gem[0]["pronunciation_lang"], "High Valyrian")
        self.assertTrue(seen_gem[0]["pronunciation_ipa"])
        self.assertEqual(seen_gem[0]["voice"].name, "bm_george")

    async def test_super_conlang_quota_falls_back_to_kokoro_x_lang(self) -> None:
        ask = MagicMock()
        ask.lock = asyncio.Lock()
        ask.request_gemini = AsyncMock(
            return_value=(
                "TRANSLATION: Valar morghulis.\nGLOSS: man.COLL die-OBLIG\nNOTES: none"
            )
        )
        worker = MagicMock()
        worker.start = AsyncMock()
        seen_local: list[tuple[str, Voice, str | None]] = []

        async def fake_local_ogg(
            text: str,
            voice: Voice,
            *,
            filter_name: str = "",
            lang: str | None = None,
        ) -> Clip:
            seen_local.append((text, voice, lang))
            return Clip(b"ogg", 1.0, b"\x03")

        worker.synthesize_tts_ogg = AsyncMock(side_effect=fake_local_ogg)
        gemini = MagicMock()
        gemini.available = MagicMock(return_value=True)
        gemini.synthesize_ogg = AsyncMock(
            side_effect=gemini_live.GeminiQuotaError("429 quota")
        )
        tts = TTS(worker, gemini=gemini, ask=ask)
        ctx, _ = _fake_ctx(in_vc=False)

        from friendbot import tts as tts_mod

        orig_show = tts_mod.ui.show
        orig_upload = tts_mod.upload
        orig_perm = tts_mod.permitted
        tts_mod.ui.show = AsyncMock()  # type: ignore[assignment]
        tts_mod.upload = AsyncMock()  # type: ignore[assignment]
        tts_mod.permitted = lambda _ctx: True  # type: ignore[assignment]
        try:
            await tts._run_translate(
                ctx, "high valyrian All men must die.", use_super=True
            )
        finally:
            tts_mod.ui.show = orig_show
            tts_mod.upload = orig_upload
            tts_mod.permitted = orig_perm

        # Fallback synthesized the exact validated Valyrian text with lang="x-hv"
        self.assertEqual(len(seen_local), 1)
        self.assertEqual(seen_local[0][0], "Valar morghulis.")
        self.assertEqual(seen_local[0][1].name, "bm_george")
        self.assertEqual(seen_local[0][2], "x-hv")

    async def test_conlang_autodetect_to_english_and_conlang_to_conlang(self) -> None:
        ask = MagicMock()
        ask.lock = asyncio.Lock()
        ask.request = AsyncMock(
            side_effect=[
                "TRANSLATION: What do you want?\nGLOSS: what.want\nNOTES: none",
                "TRANSLATION: HeghnIS Hoch loD.\nGLOSS: die-need all man\nNOTES: none",
            ]
        )
        worker = MagicMock()
        worker.start = AsyncMock()
        worker.synthesize_tts_ogg = AsyncMock(return_value=Clip(b"ogg", 1.0, b"\x01"))
        tts = TTS(worker, ask=ask)
        ctx, _ = _fake_ctx(in_vc=False)

        shown_cards: list[str] = []

        async def capture_show(_ctx: Any, card: Any) -> None:
            texts = [
                str(c.content)
                for c in card.walk_children()
                if getattr(c, "content", None)
            ]
            shown_cards.append("\n".join(texts))

        from friendbot import tts as tts_mod

        orig_show = tts_mod.ui.show
        orig_upload = tts_mod.upload
        orig_perm = tts_mod.permitted
        tts_mod.ui.show = capture_show  # type: ignore[assignment]
        tts_mod.upload = AsyncMock()  # type: ignore[assignment]
        tts_mod.permitted = lambda _ctx: True  # type: ignore[assignment]
        try:
            # 1. Auto-detect Klingon -> English
            await tts._run_translate(ctx, "nuqneH?", use_super=False)
            # 2. High Valyrian -> Klingon (both lexicons injected!)
            await tts._run_translate(
                ctx, "high valyrian -> klingon Valar morghulis.", use_super=False
            )
        finally:
            tts_mod.ui.show = orig_show
            tts_mod.upload = orig_upload
            tts_mod.permitted = orig_perm

        self.assertIn("*(from Klingon)*", shown_cards[0])
        self.assertIn("What do you want?", shown_cards[0])

        # Second call had BOTH High Valyrian and Klingon lexicon contexts injected
        second_sys = ask.request.await_args_list[1].args[0][0]["content"]
        self.assertIn("High Valyrian (Valyrio Udrir)", second_sys)
        self.assertIn("Klingon (tlhIngan Hol)", second_sys)
        self.assertIn("*(from High Valyrian)*", shown_cards[1])
        self.assertIn("Klingon (tlhIngan Hol)", shown_cards[1])


if __name__ == "__main__":
    unittest.main()
