# ruff: noqa: RUF001
from __future__ import annotations

import asyncio
import json
import math
import random
import threading
import time
import unittest
from array import array

import aiohttp

from friendbot import karaoke, karaoke_dsp, karaoke_video, music
from friendbot.karaoke_dsp import LyricLine, WordTiming
from friendbot.karaoke_ir import EditOp, KaraokeDocument
from friendbot.karaoke_phonetics import (
    analyze_phrase,
    apply_korean_phonology,
    fold_for_search,
    phoneme_error_rate,
)
from friendbot.karaoke_search import (
    IndexedTrack,
    KaraokeSearchIndex,
    LatencyHidingSearchCoordinator,
    search_lines_in_document,
)
from friendbot.karaoke_stage import (
    ClockSyncClient,
    KaraokeBeamServer,
    KaraokeBeamSession,
)
from friendbot.voice_mixer import VoiceMixer
from tests.test_karaoke_oracles import _encode_wav_bytes


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


class PhonologicalGoldSetTests(unittest.TestCase):
    """Oracle 1: Adversarial Japanese & Korean karaoke phonology gold sets."""

    def test_korean_standard_pronunciation_law_gold_set(self) -> None:
        # (surface, expected_pronounced_hangul, expected_singable_romaji)
        gold: list[tuple[str, str, str]] = [
            # Liaison (연음)
            ("한국어", "한구거", "han-gu-geo"),
            ("음악", "으막", "eu-mak"),
            ("꽃이", "꼬치", "kko-chi"),
            ("사랑이", "사랑이", "sa-rang-i"),
            ("사랑해요", "사랑해요", "sa-rang-hae-yo"),
            ("부엌에", "부어케", "bu-eo-ke"),
            ("옷을", "오슬", "o-seul"),
            # Palatalization (구개음화)
            ("같이", "가치", "ga-chi"),
            ("굳이", "구지", "gu-ji"),
            ("해돋이", "해도지", "hae-do-ji"),
            ("붙이다", "부치다", "bu-chi-da"),
            # Nasalization (비음화)
            ("없는", "엄는", "eom-neun"),
            ("있는", "인는", "in-neun"),
            ("국민", "궁민", "gung-min"),
            ("작년", "장년", "jang-nyeon"),
            ("합니다", "함니다", "ham-ni-da"),
            ("종로", "종노", "jong-no"),
            ("국립", "궁닙", "gung-nip"),
            # Aspiration & ㅎ-deletion (거센소리되기 & ㅎ 탈락)
            ("좋다", "조타", "jo-ta"),
            ("좋아", "조아", "jo-a"),
            ("많다", "만타", "man-ta"),
            ("많아", "마나", "ma-na"),
            ("축하", "추카", "chu-ka"),
            ("입학", "이팍", "i-pak"),
            # Liquidization (유음화)
            ("신라", "실라", "sil-la"),
            ("설날", "설랄", "seol-lal"),
            # Complex codas & tensification (겹받침 & 경음화)
            ("없어", "업써", "eop-sseo"),
            ("있고", "읻꼬", "it-kko"),
            ("닭이", "달기", "dal-gi"),
            ("닭도", "닥또", "dak-tto"),
            ("읽고", "일꼬", "il-kko"),
            ("삶", "삼", "sam"),
            ("삶이", "살미", "sal-mi"),
        ]
        exact_hits = 0
        pers: list[float] = []
        for surf, exp_pron, exp_rom in gold:
            pron, rom, _ipa = apply_korean_phonology(surf)
            per = phoneme_error_rate(rom, exp_rom)
            pers.append(per)
            if pron == exp_pron and rom == exp_rom:
                exact_hits += 1
            else:
                self.fail(
                    f"Korean gold mismatch for {surf}: "
                    f"got ({pron}, {rom}), expected ({exp_pron}, {exp_rom})"
                )

        self.assertEqual(exact_hits, len(gold))
        self.assertEqual(sum(pers) / len(pers), 0.0)

    def test_japanese_morphology_particles_gikun_and_heteronym_gold_set(self) -> None:
        gold: list[tuple[str, str]] = [
            ("私は明日空へ行く", "watashi wa ashita sora e iku"),
            ("花は綺麗だね", "hana wa kirei dane"),
            ("はなはきれい", "hana wa kirei"),
            ("へやへいく", "heya e iku"),
            ("はるはあけぼの", "haru wa akebono"),
            ("こんにちは", "konnichiwa"),
            ("こんばんは", "konbanwa"),
            ("運命(さだめ)を信じて", "sadame o shinjite"),
            ("明日《あす》へ走る", "asu e hashiru"),
            ("今夜音楽を聴く", "kon'ya ongaku o kiku"),
            ("何だこれは", "nan da kore wa"),
            ("何を見てる", "nani o miteru"),
            ("夜に駆ける", "yoru ni kakeru"),
            ("きっとまた会える", "kitto mata aeru"),
            ("マッチ", "matchi"),
            ("ヒーロー", "hiiroo"),
        ]
        exact = 0
        pers: list[float] = []
        for surf, exp_rom in gold:
            analyzed = analyze_phrase(surf)
            per = phoneme_error_rate(analyzed.romaji, exp_rom)
            pers.append(per)
            if analyzed.romaji == exp_rom:
                exact += 1
            else:
                self.fail(
                    f"Japanese gold mismatch for {surf}: "
                    f"got {analyzed.romaji!r}, expected {exp_rom!r}"
                )

        mean_per = sum(pers) / len(pers)
        self.assertEqual(exact, len(gold))
        self.assertLessEqual(mean_per, 0.02)

        # Verify heteronyms expose explicit singing alternatives (gikun)
        heteronym_phrase = analyze_phrase("明日運命と永遠の宇宙へ行く")
        by_surf = {t.surface: t for t in heteronym_phrase.tokens}
        self.assertIn("asu", {a.romaji for a in by_surf["明日"].alternatives})
        self.assertIn("sadame", {a.romaji for a in by_surf["運命"].alternatives})
        self.assertIn("towa", {a.romaji for a in by_surf["永遠"].alternatives})
        self.assertIn("sora", {a.romaji for a in by_surf["宇宙"].alternatives})
        self.assertIn("yuku", {a.romaji for a in by_surf["行く"].alternatives})

    def test_acoustic_mora_duration_disambiguates_sung_ashita_vs_asu(self) -> None:
        # Singing tempo = 0.20 s/mora:
        # 2-mora 'asu' burst (0.39 s) vs 3-mora 'ashita' burst (0.61 s)
        # Neighbor unambiguous tokens: 君(2m=0.40s), と(1m=0.20s), 歌おう(4m=0.80s)
        line_asu = LyricLine(
            text="明日君と歌おう",
            start_sec=0.0,
            end_sec=1.80,
            words=(
                WordTiming("明日", 0.00, 0.39),
                WordTiming("君", 0.40, 0.80),
                WordTiming("と", 0.80, 1.00),
                WordTiming("歌おう", 1.00, 1.80),
            ),
        )
        doc_asu = KaraokeDocument.from_lyric_lines(
            track_id="ja-asu", title="Asu Test", lines=(line_asu,), duration_sec=2.0
        )
        changed = doc_asu.disambiguate_with_vocal_timings()
        self.assertGreaterEqual(changed, 1)
        self.assertEqual(doc_asu.phrases[0].tokens[0].romaji, "asu")

        # Now pin a human override ('ashita') and verify acoustic pass respects pins!
        doc_asu.override_token_reading(0, "明日", "あした", "ashita")
        doc_asu.disambiguate_with_vocal_timings()
        self.assertEqual(doc_asu.phrases[0].tokens[0].romaji, "ashita")
        self.assertTrue(doc_asu.phrases[0].tokens[0].override_pinned)

        # Longer 3-mora burst (0.62 s) keeps 'ashita'
        line_ashita = LyricLine(
            text="明日君と歌おう",
            start_sec=0.0,
            end_sec=2.02,
            words=(
                WordTiming("明日", 0.00, 0.62),
                WordTiming("君", 0.62, 1.02),
                WordTiming("と", 1.02, 1.22),
                WordTiming("歌おう", 1.22, 2.02),
            ),
        )
        doc_ashita = KaraokeDocument.from_lyric_lines(
            track_id="ja-ashita",
            title="Ashita Test",
            lines=(line_ashita,),
            duration_sec=2.2,
        )
        doc_ashita.disambiguate_with_vocal_timings()
        self.assertEqual(doc_ashita.phrases[0].tokens[0].romaji, "ashita")


class EditFoldingPropertyFuzzTests(unittest.TestCase):
    """Oracle 2: Property-based fuzzing of edit folding, overrides, & search sync."""

    def _assert_document_invariants(
        self, doc: KaraokeDocument, index: KaraokeSearchIndex
    ) -> None:
        # 1. Exact cold-rebuild equivalence
        cold = doc.rebuild_cold()
        self.assertEqual(len(doc.phrases), len(cold.phrases))
        self.assertEqual(doc.fold_groups, cold.fold_groups)

        prev_phrase_end = 0.0
        for inc_ph, cold_ph in zip(doc.phrases, cold.phrases, strict=True):
            self.assertEqual(inc_ph.surface, cold_ph.surface)
            self.assertEqual(inc_ph.romaji, cold_ph.romaji)
            self.assertEqual(inc_ph.phonemes, cold_ph.phonemes)
            self.assertEqual(inc_ph.fold_group, cold_ph.fold_group)
            self.assertEqual(inc_ph.folded, cold_ph.folded)
            self.assertGreaterEqual(inc_ph.start_sec, prev_phrase_end - 1e-6)
            self.assertGreater(inc_ph.end_sec, inc_ph.start_sec)
            prev_phrase_end = inc_ph.end_sec

            self.assertEqual(len(inc_ph.tokens), len(cold_ph.tokens))
            prev_tok_end = inc_ph.start_sec
            for it, ct in zip(inc_ph.tokens, cold_ph.tokens, strict=True):
                self.assertEqual(it.surface, ct.surface)
                self.assertEqual(it.reading, ct.reading)
                self.assertEqual(it.romaji, ct.romaji)
                self.assertEqual(it.phonemes, ct.phonemes)
                self.assertEqual(it.override_pinned, ct.override_pinned)
                # 2. Monotonic, non-overlapping timestamps inside phrase bounds
                self.assertGreaterEqual(it.start_sec, prev_tok_end - 1e-6)
                self.assertGreater(it.end_sec, it.start_sec)
                self.assertLessEqual(it.end_sec, inc_ph.end_sec + 1e-5)
                prev_tok_end = it.end_sec

        # 3. Search index reflects live document version
        self.assertGreaterEqual(len(index), 1)

    def test_property_based_fuzz_200_edit_override_fold_undo_steps(self) -> None:
        rng = random.Random(20261209)
        base_lines = (
            LyricLine("私は明日空へ行く", 0.5, 3.0, ()),
            LyricLine("夜に駆ける夢を見て", 3.2, 5.8, ()),
            LyricLine("사랑해요 없는 꿈", 6.0, 8.6, ()),
            LyricLine("私は明日空へ行く", 9.0, 11.5, ()),  # Chorus repeat!
            LyricLine("運命を信じて歌おう", 11.8, 14.5, ()),
            LyricLine("같이 걸어가요 음악처럼", 14.8, 17.4, ()),
            LyricLine("私は明日空へ行く", 17.8, 20.3, ()),  # Chorus repeat 2!
            LyricLine("Starlight fades into dawn", 20.6, 23.0, ()),
        )
        doc = KaraokeDocument.from_lyric_lines(
            track_id="fuzz-001",
            title="Fuzz Track",
            artist="Tester",
            lines=base_lines,
            duration_sec=24.0,
        )
        index = KaraokeSearchIndex()
        index.upsert_document(doc)
        try:
            # Verify initial chorus fold group detected (lines 0, 3, 6)
            self.assertEqual(doc.fold_groups.get("fg1"), [0, 3, 6])

            # Pin an override on '明日' in line 0 and verify fold propagation
            p0 = doc.override_token_reading(
                0, "明日", "あす", "asu", propagate_fold=True
            )
            self.assertEqual(p0.touched_lines, (0, 3, 6))
            for l_idx in (0, 3, 6):
                tok = next(t for t in doc.phrases[l_idx].tokens if t.surface == "明日")
                self.assertEqual(tok.romaji, "asu")
                self.assertTrue(tok.override_pinned)

            # Edit line 0 changing ONLY '空' -> '海': pinned '明日(asu)' MUST survive!
            p1 = doc.edit_line(0, "私は明日海へ行く", propagate_fold=False)
            self.assertEqual(p1.reanalyzed_phrases, 1)
            self.assertGreaterEqual(p1.preserved_overrides, 1)
            tok_after = next(t for t in doc.phrases[0].tokens if t.surface == "明日")
            self.assertEqual(tok_after.romaji, "asu")
            self.assertTrue(tok_after.override_pinned)
            self.assertIn("umi", doc.phrases[0].romaji)

            # Undo restores chorus fold group cleanly
            self.assertTrue(doc.undo())
            self.assertEqual(doc.fold_groups.get("fg1"), [0, 3, 6])

            # Now run 200 randomized steps checking all invariants at every step
            candidate_lines = [
                "私は明日空へ行く",
                "私は明日海へ行く",
                "君と明日夜空へ行く",
                "運命を信じて歌おう",
                "永遠の奇跡を探して",
                "사랑해요 없는 꿈",
                "같이 걸어가요 음악처럼",
                "좋아 많이 웃어요",
                "Blinding lights at midnight",
                "Starlight fades into dawn",
            ]
            override_choices = [
                ("明日", "あす", "asu"),
                ("明日", "あした", "ashita"),
                ("運命", "さだめ", "sadame"),
                ("永遠", "とわ", "towa"),
                ("行く", "ゆく", "yuku"),
            ]

            for step in range(200):
                action = rng.choice(
                    ["edit", "edit", "override", "coalesce", "fold", "undo", "redo"]
                )
                if action == "edit":
                    li = rng.randrange(len(doc.phrases))
                    txt = rng.choice(candidate_lines)
                    prop = rng.random() < 0.4
                    doc.edit_line(li, txt, propagate_fold=prop)
                elif action == "override":
                    li = rng.randrange(len(doc.phrases))
                    ph = doc.phrases[li]
                    if ph.tokens:
                        surf, rd, rom = rng.choice(override_choices)
                        matches = [t for t in ph.tokens if t.surface == surf]
                        if matches:
                            doc.override_token_reading(
                                li, surf, rd, rom, propagate_fold=rng.random() < 0.6
                            )
                        else:
                            ti = rng.randrange(len(ph.tokens))
                            doc.override_token_reading(
                                li, ti, "custom", f"c{step}", propagate_fold=False
                            )
                elif action == "coalesce":
                    li = rng.randrange(len(doc.phrases))
                    ops = [
                        EditOp(
                            "edit_line", line_index=li, text=rng.choice(candidate_lines)
                        )
                        for _ in range(rng.randint(2, 6))
                    ]
                    patch = doc.coalesce_edits(ops)
                    # Burst edits on one line must coalesce to exactly 1 re-analysis!
                    self.assertEqual(patch.reanalyzed_phrases, 1)
                elif action == "fold" and doc.fold_groups:
                    gid = rng.choice(list(doc.fold_groups))
                    doc.toggle_fold_group(gid)
                elif action == "undo":
                    doc.undo()
                elif action == "redo":
                    doc.redo()

                index.upsert_document(doc)
                self._assert_document_invariants(doc, index)

            # Verify zero ghost hits after replacing a unique sentinel word
            doc.edit_line(7, "zephyrcapybara shimmering skyline")
            index.upsert_document(doc)
            self.assertTrue(index.search("zephyrcapybara"))
            doc.edit_line(7, "moonlightcapybara quiet harbor")
            index.upsert_document(doc)
            self.assertFalse(index.search("zephyrcapybara"))
            self.assertTrue(index.search("moonlightcapybara"))
        finally:
            index.close()

    def test_dirty_phrase_invalidation_is_o_phrase_not_o_song(self) -> None:
        lines = tuple(
            LyricLine(f"私は明日空へ行く {i}", i * 2.0, i * 2.0 + 1.8, ())
            for i in range(60)
        )
        doc = KaraokeDocument.from_lyric_lines(
            track_id="big-60", title="60-Line Track", lines=lines, duration_sec=120.0
        )
        patch = doc.edit_line(30, "君と海へ走る")
        self.assertEqual(patch.reanalyzed_phrases, 1)
        self.assertEqual(patch.touched_lines, (30,))
        # Burst of 12 edits on line 30 folds into 1 re-analysis
        burst = [
            EditOp("edit_line", line_index=30, text=f"夜に駆ける {k}")
            for k in range(12)
        ]
        burst_patch = doc.coalesce_edits(burst)
        self.assertEqual(burst_patch.reanalyzed_phrases, 1)


class MultilingualIRBenchmarkTests(unittest.TestCase):
    """Oracle 3: Noisy-query multilingual IR benchmark (MRR@5, Recall@10, 0-result)."""

    def _build_benchmark_index(self) -> KaraokeSearchIndex:
        idx = KaraokeSearchIndex()
        corpus: list[tuple[str, str, str, str]] = [
            (
                "ja1",
                "夜に駆ける",
                "YOASOBI",
                "沈むように溶けてゆくように 二人だけの空が広がる夜に",
            ),
            (
                "ja2",
                "アイドル",
                "YOASOBI",
                "無敵の笑顔で荒らすメディア 誰しも目を奪われてく",
            ),
            (
                "ja3",
                "残酷な天使のテーゼ",
                "高橋洋子",
                "残酷な天使のように 少年よ神話になれ",
            ),
            ("ja4", "紅蓮華", "LiSA", "強くなれる理由を知った 僕を連れて進め"),
            (
                "ja5",
                "Lemon",
                "米津玄師",
                "夢ならばどれほどよかったでしょう 未だにあなたのことを夢にみる",
            ),
            (
                "ja6",
                "Pretender",
                "Official髭男dism",
                "君とのラブストーリー それは予想通り",
            ),
            (
                "ja7",
                "打上花火",
                "DAOKO × 米津玄師",
                "あの日見渡した渚を 今も思い出すんだ",
            ),
            (
                "ja8",
                "明日への扉",
                "I WiSH",
                "光る汗Tシャツ出会った恋 誰よりも輝く君を見て",
            ),
            ("ja9", "桜坂", "福山雅治", "君よずっと幸せに 風にそっと歌うよ"),
            (
                "ja10",
                "小さな恋のうた",
                "MONGOL800",
                "広い宇宙の数ある一つ 青い地球の広い世界で",
            ),
            ("ja11", "ハナミズキ", "一青窈", "空を押し上げて 手を伸ばす君"),
            ("ja12", "粉雪", "レミオロメン", "粉雪ねえ心まで白く染められたなら"),
            (
                "ja13",
                "世界が終わるまでは",
                "WANDS",
                "大都会に僕はもう一人で 投げ捨てられた空き缶のようだ",
            ),
            (
                "ja14",
                "運命のルーレット廻して",
                "ZARD",
                "運命(さだめ)のルーレット廻して ずっと君を見ていた",
            ),
            ("ko1", "좋은 날", "아이유", "어쩌면 이렇게 하늘은 더 파란 건지 사랑해요"),
            (
                "ko2",
                "밤편지",
                "아이유",
                "이 밤 그날의 반딧불을 당신의 창 가까이 보낼게요",
            ),
            ("ko3", "봄날", "방탄소년단", "보고 싶다 이렇게 말하니까 더 보고 싶다"),
            (
                "ko4",
                "사랑을 했다",
                "iKON",
                "사랑을 했다 우리가 만나 지우지 못할 추억이 됐다",
            ),
            (
                "ko5",
                "강남스타일",
                "싸이",
                "오빤 강남스타일 낮에는 따사로운 인간적인 여자",
            ),
            (
                "ko6",
                "어떻게 이별까지 사랑하겠어",
                "악동뮤지션",
                "일부러 몇 발자국 물러나 내가 없이 혼자 걷는 널 바라본다",
            ),
            (
                "ko7",
                "첫눈처럼 너에게 가겠다",
                "에일리",
                "널 품기 전 알지 못했다 내 머문 세상 이토록 찬란한 것을",
            ),
            (
                "ko8",
                "없는 번호",
                "김범수",
                "없는 번호라고 말해줘 같이 웃던 날이 그리워",
            ),
            ("ko9", "신라의 달밤", "현인", "아 신라의 밤이여 불국사의 종소리 들려온다"),
            (
                "ko10",
                "한국을 빛낸 100명의 위인들",
                "최영준",
                "아름다운 이 땅에 금수강산에 한국어 노래 불러요",
            ),
            ("ko11", "초혼", "장윤정", "살아서는 못다한 사랑이 좋아서 울어요"),
            ("ko12", "입학식 노래", "동요", "축하해요 입학식 설날처럼 기쁜 날"),
            (
                "en1",
                "Blinding Lights",
                "The Weeknd",
                "I have been tryna call on my own for long enough",
            ),
            (
                "en2",
                "Bohemian Rhapsody",
                "Queen",
                "Is this the real life is this just fantasy",
            ),
            (
                "en3",
                "Jingle Bells",
                "Michael Bublé",
                "Dashing through the snow in a one horse open sleigh",
            ),
            (
                "en4",
                "Jingle Bells",
                "Frank Sinatra",
                "Dashing through the snow laughing all the way",
            ),
            (
                "en5",
                "Never Gonna Give You Up",
                "Rick Astley",
                "We are no strangers to love you know the rules",
            ),
            (
                "en6",
                "Hotel California",
                "Eagles",
                "On a dark desert highway cool wind in my hair",
            ),
            (
                "en7",
                "Shape of You",
                "Ed Sheeran",
                "The club is not the best place to find a lover",
            ),
            (
                "en8",
                "Take On Me",
                "a-ha",
                "Talking away I do not know what I am to say",
            ),
            (
                "en9",
                "Sweet Caroline",
                "Neil Diamond",
                "Where it began I cannot begin to knowing",
            ),
            (
                "en10",
                "Mr. Brightside",
                "The Killers",
                "Coming out of my cage and I have been doing just fine",
            ),
            (
                "en11",
                "Fly Me to the Moon",
                "Frank Sinatra",
                "Fly me to the moon let me play among the stars",
            ),
            (
                "en12",
                "Rolling in the Deep",
                "Adele",
                "There is a fire starting in my heart",
            ),
            (
                "en13",
                "Shallow",
                "Lady Gaga",
                "Tell me something girl are you happy in this modern world",
            ),
            (
                "en14",
                "Despacito",
                "Luis Fonsi",
                "Si sabes que ya llevo un rato mirandote",
            ),
        ]
        for tid, title, artist, lyrics in corpus:
            idx.upsert_track(
                IndexedTrack(
                    track_id=tid,
                    title=title,
                    artist=artist,
                    duration_sec=210,
                    synced_lyrics=f"[00:05.00] {lyrics}",
                    plain_lyrics=lyrics,
                )
            )
        return idx

    def test_noisy_multilingual_ir_mrr5_recall10_and_zero_result_rate(self) -> None:
        idx = self._build_benchmark_index()
        try:
            # (noisy_query, expected_track_id)
            queries: list[tuple[str, str]] = [
                # Japanese native, Hepburn, Kunrei, sloppy, spaceless, gikun
                ("夜に駆ける", "ja1"),
                ("yoru ni kakeru", "ja1"),
                ("yorunikakeru", "ja1"),
                ("yorunikakeu", "ja1"),  # 1-char typo spaceless!
                ("aidoru yoasobi", "ja2"),
                ("asita e no tobira", "ja8"),  # Kunrei 'si' -> 'shi'
                ("ashita no tobira", "ja8"),
                ("sadame no ruuretto", "ja14"),  # inline gikun reading!
                ("sekai ga owaru made", "ja13"),
                ("uchiage hanabi", "ja7"),
                ("sakurazaka", "ja9"),
                ("hanamizuki", "ja11"),
                # Korean native, assimilated romaji, sloppy, spaceless
                ("사랑해요", "ko1"),
                ("sarangheyo", "ko1"),  # sloppy 'he' vs 'hae', spaceless!
                ("eomneun", "ko8"),  # assimilated 없는 -> eom-neun!
                ("gachi", "ko8"),  # palatalized 같이 -> ga-chi!
                ("silla", "ko9"),  # liquidized 신라 -> sil-la!
                ("hangugo", "ko10"),  # liaised 한국어 -> han-gu-geo!
                ("chuka", "ko12"),  # aspirated 축하 -> chu-ka!
                ("seollal", "ko12"),  # liquidized 설날 -> seol-lal!
                ("gangnamseutail", "ko5"),
                ("bomnal", "ko3"),
                # Diacritics, typos, spaceless, mid-lyric fragments (English/Spanish)
                ("michael buble jingle bells", "en3"),  # diacritic stripped Bublé
                ("blidning ligths", "en1"),  # 2 transposition typos!
                ("blindinglights", "en1"),  # spaceless
                ("bohemian rapsody", "en2"),  # 1 typo
                ("never gonna give", "en5"),  # prefix
                ("dark desert highway", "en6"),  # mid-lyric fragment
                ("fly me to the moon", "en11"),
                ("despasito", "en14"),  # phonetic s/c typo
            ]

            rr_sum = 0.0
            recall10_hits = 0
            zero_results = 0
            failures: list[str] = []

            for q, expected_tid in queries:
                hits = idx.search(q, limit=10)
                if not hits:
                    zero_results += 1
                    failures.append(f"{q!r} -> 0 hits (expected {expected_tid})")
                    continue
                tids = [h.track.track_id for h in hits]
                if expected_tid in tids:
                    recall10_hits += 1
                    rank = tids.index(expected_tid) + 1
                    if rank <= 5:
                        rr_sum += 1.0 / rank
                else:
                    failures.append(
                        f"{q!r} -> top3={tids[:3]} (expected {expected_tid})"
                    )

            n = len(queries)
            mrr5 = rr_sum / n
            recall10 = recall10_hits / n
            zero_rate = zero_results / n

            self.assertGreaterEqual(
                mrr5, 0.85, f"MRR@5={mrr5:.3f} < 0.85; misses={failures}"
            )
            self.assertGreaterEqual(
                recall10, 0.95, f"Recall@10={recall10:.3f} < 0.95; misses={failures}"
            )
            self.assertLessEqual(
                zero_rate, 0.05, f"zero_result_rate={zero_rate:.3f} > 0.05"
            )
        finally:
            idx.close()

    def test_cjk_korean_dedup_picker_and_youtube_scoring_fixed(self) -> None:
        """Verify Korean/CJK artists are no longer collapsed to ('', '')."""
        raw_ko = [
            {
                "trackName": "좋은 날",
                "artistName": "아이유",
                "albumName": "Real",
                "duration": 234.0,
                "syncedLyrics": "[00:10.00] 사랑해요",
                "plainLyrics": "사랑해요",
            },
            {
                "trackName": "좋은 날",
                "artistName": "김범수",
                "albumName": "Live",
                "duration": 240.0,
                "syncedLyrics": "[00:10.00] 사랑해요",
                "plainLyrics": "사랑해요",
            },
        ]
        cands = karaoke.deduplicate_lrc_candidates(raw_ko)
        self.assertEqual(len(cands), 2)
        self.assertTrue(karaoke.should_offer_version_picker("좋은 날", cands))
        self.assertFalse(karaoke.should_offer_version_picker("아이유 좋은 날", cands))

        # YouTube scoring matches romanized/native CJK artist & title properly
        yt = [
            music.SearchCandidate(
                "Random Piano Cover", "https://youtu.be/bad", 235, "Piano Guy"
            ),
            music.SearchCandidate(
                "YOASOBI - 夜に駆ける (Official Audio)",
                "https://youtu.be/good",
                261,
                "YOASOBI - Topic",
            ),
        ]
        yt.sort(
            key=lambda c: karaoke.score_youtube_candidate(
                c,
                track_name="夜に駆ける",
                artist_name="YOASOBI",
                target_duration=260,
            ),
            reverse=True,
        )
        self.assertEqual(yt[0].url, "https://youtu.be/good")

    def test_in_document_phonetic_line_search(self) -> None:
        doc = KaraokeDocument.from_lyric_lines(
            track_id="line-srch",
            title="Mixed",
            lines=(
                LyricLine("私は明日空へ行く", 0.0, 2.0, ()),
                LyricLine("없는 번호라고 말해줘", 2.0, 4.0, ()),
                LyricLine("夜に駆ける", 4.0, 6.0, ()),
            ),
            duration_sec=6.0,
        )
        self.assertEqual(search_lines_in_document(doc, "eomneun")[0][0], 1)
        self.assertEqual(search_lines_in_document(doc, "yorunikakeru")[0][0], 2)
        self.assertEqual(search_lines_in_document(doc, "asita sora")[0][0], 0)


class LatencyConcurrencyAndLivePatchTests(unittest.IsolatedAsyncioTestCase):
    """Oracle 4: p95 latency SLOs, jitter race elimination, & live WS patch sync."""

    def test_latency_slos_local_search_under_16ms_and_incremental_edit_under_50ms(
        self,
    ) -> None:
        bench = MultilingualIRBenchmarkTests()
        idx = bench._build_benchmark_index()
        lines = tuple(
            LyricLine(
                f"私は明日空へ行く 없는 꿈 {i}",
                i * 2.0,
                i * 2.0 + 1.8,
                (),
            )
            for i in range(60)
        )
        doc = KaraokeDocument.from_lyric_lines(
            track_id="perf-60",
            title="Perf 60",
            artist="YOASOBI",
            lines=lines,
            duration_sec=120.0,
        )
        idx.upsert_document(doc)
        try:
            # 1. Measure local phonetic search latency over 200 queries
            probe_queries = [
                "yorunikakeru",
                "sarangheyo",
                "eomneun",
                "blidning ligths",
                "michael buble",
                "asita e no tobira",
                "sadame",
                "夜に駆ける",
            ]
            search_ms: list[float] = []
            for i in range(200):
                q = probe_queries[i % len(probe_queries)]
                t0 = time.perf_counter()
                res = idx.search(q, limit=8)
                search_ms.append((time.perf_counter() - t0) * 1000.0)
                self.assertTrue(res)

            p95_search = _percentile(search_ms, 95)
            self.assertLess(
                p95_search,
                16.0,
                f"Local phonetic search p95={p95_search:.2f} ms >= 16 ms",
            )

            # 2. Measure incremental single-phrase edit + re-romanization + index patch
            edit_ms: list[float] = []
            variants = [
                "私は明日海へ行く",
                "君と夜に駆ける",
                "같이 걸어가요 없는 꿈",
                "運命を信じて歌おう",
            ]
            for i in range(200):
                li = i % len(doc.phrases)
                txt = f"{variants[i % len(variants)]} {i}"
                t0 = time.perf_counter()
                doc.edit_line(li, txt)
                idx.upsert_document(doc)
                edit_ms.append((time.perf_counter() - t0) * 1000.0)

            p95_edit = _percentile(edit_ms, 95)
            self.assertLess(
                p95_edit,
                50.0,
                f"Incremental lyric edit + index patch p95={p95_edit:.2f} ms >= 50 ms",
            )
        finally:
            idx.close()

    async def test_zero_out_of_order_regressions_under_randomized_network_jitter(
        self,
    ) -> None:
        idx = KaraokeSearchIndex()
        coord = LatencyHidingSearchCoordinator(idx)
        rng = random.Random(777)
        emitted: list[tuple[int, str, bool]] = []
        tasks: list[asyncio.Task[object]] = []

        async def _jittery_remote(query: str) -> list[IndexedTrack]:
            # Deliberately invert delays: earlier queries lag longer!
            delay = rng.uniform(0.015, 0.140)
            await asyncio.sleep(delay)
            return [
                IndexedTrack(
                    track_id=f"rem:{query}",
                    title=f"Song {query}",
                    artist="Remote",
                    plain_lyrics=f"Lyrics for {query}",
                )
            ]

        try:
            queries = [f"query{i:02d}" for i in range(40)]
            for q in queries:
                _local, t = coord.search_optimistic(
                    "guild:1",
                    q,
                    remote_fetch=_jittery_remote,
                    on_update=lambda snap: emitted.append(
                        (snap.seq, snap.query, snap.is_final)
                    ),
                )
                tasks.append(t)  # type: ignore[arg-type]
                await asyncio.sleep(0.002)

            await asyncio.gather(*tasks, return_exceptions=True)

            # Sequence numbers of emitted updates MUST be strictly non-decreasing!
            seqs = [s for s, _q, _f in emitted]
            self.assertEqual(seqs, sorted(seqs))
            # Final update MUST be the last query (never overwritten by an older one)
            self.assertEqual(emitted[-1][1], queries[-1])
            self.assertTrue(emitted[-1][2])
            self.assertGreater(coord.dropped_stale_responses, 20)

            # Speculative prefetcher hides latency and cancels unused prefetches
            started: list[str] = []

            async def _slow_fetch(tag: str) -> str:
                started.append(tag)
                await asyncio.sleep(0.03)
                return f"track:{tag}"

            coord.prefetcher.prefetch("top", lambda: _slow_fetch("top"))
            coord.prefetcher.prefetch("alt", lambda: _slow_fetch("alt"))
            await asyncio.sleep(0.04)
            t0 = time.perf_counter()
            val = await coord.prefetcher.consume("top")
            consume_ms = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(val, "track:top")
            self.assertLess(consume_ms, 5.0)
            coord.prefetcher.cancel_all()
        finally:
            await coord.close()
            idx.close()

    async def test_live_websocket_patch_and_clock_sync_during_edits(self) -> None:
        idx = KaraokeSearchIndex()
        doc = KaraokeDocument.from_lyric_lines(
            track_id="ws-ja-01",
            title="YOASOBI - 夜に駆ける",
            artist="YOASOBI",
            lines=(
                LyricLine("私は明日空へ行く", 0.30, 1.80, ()),
                LyricLine("私は明日空へ行く", 2.00, 3.60, ()),
            ),
            duration_sec=6.0,
        )
        idx.upsert_document(doc)
        server = KaraokeBeamServer(host="127.0.0.1", port=0, search_index=idx)
        await server.start()
        try:
            guild_id = 424242
            session = KaraokeBeamSession.from_document(
                guild_id=guild_id,
                doc=doc,
                mode="vc",
            )
            server.set_session(session)

            sync_client = ClockSyncClient(window_size=8)
            async with aiohttp.ClientSession() as http:
                ws_url = f"ws://127.0.0.1:{server.bound_port}/ws/karaoke/{guild_id}"
                async with http.ws_connect(ws_url) as ws:
                    init_msg = json.loads(await ws.receive_str())
                    self.assertEqual(init_msg["type"], "state")
                    self.assertEqual(init_msg["doc_version"], 1)
                    self.assertIn("ashita", init_msg["lines"][0]["romaji"])
                    sync_client.apply_anchor(
                        emitted_music_frame=int(init_msg["emitted_music_frame"]),
                        server_monotonic_ms=float(init_msg["server_monotonic_ms"]),
                        paused=bool(init_msg["paused"]),
                    )

                    # Calibrate clock
                    for _ in range(5):
                        t0 = time.monotonic() * 1000.0
                        await ws.send_str(json.dumps({"type": "ping", "t0": t0}))
                        pong = json.loads(await ws.receive_str())
                        sync_client.record_pong(
                            float(pong["t0"]),
                            time.monotonic() * 1000.0,
                            float(pong["server_monotonic_ms"]),
                        )

                    # Start VoiceMixer clock updates
                    mixer = VoiceMixer()
                    mixer.set_karaoke_mode(True)
                    mixer.set_clock_callback(
                        lambda snap: server.update_clock(guild_id, snap)
                    )
                    silent = _encode_wav_bytes(
                        array("h", (0,)) * (48000 * 2 * 2), 48000, 2
                    )
                    mixer.set_music(karaoke.PCM48AudioSource(silent))

                    play_origin_mono = time.monotonic()

                    def _pump() -> None:
                        nxt = play_origin_mono
                        for _ in range(45):
                            mixer.read()
                            nxt += 0.020
                            w = nxt - time.monotonic()
                            if w > 0:
                                time.sleep(w)

                    th = threading.Thread(target=_pump, daemon=True)
                    th.start()
                    try:
                        # Live override: pin 明日 -> asu across chorus repeats!
                        async with http.post(
                            f"{server.base_url}/api/karaoke/{guild_id}/override",
                            json={
                                "line_index": 0,
                                "token_ref": "明日",
                                "reading": "あす",
                                "romaji": "asu",
                                "propagate_fold": True,
                            },
                        ) as resp:
                            self.assertEqual(resp.status, 200)
                            ov_body = await resp.json()
                            self.assertTrue(ov_body["ok"])

                        # Live edit on line 0: change 空 -> 海 (must preserve asu!)
                        async with http.post(
                            f"{server.base_url}/api/karaoke/{guild_id}/edit",
                            json={
                                "line_index": 0,
                                "text": "私は明日海へ行く",
                                "propagate_fold": False,
                            },
                        ) as resp:
                            self.assertEqual(resp.status, 200)
                            ed_body = await resp.json()
                            self.assertEqual(ed_body["reanalyzed_phrases"], 1)
                            self.assertGreaterEqual(ed_body["preserved_overrides"], 1)

                        # Instant phonetic search API hits the newly edited lyric!
                        async with http.get(
                            f"{server.base_url}/api/karaoke/search",
                            params={"q": "umi", "seq": "7"},
                        ) as resp:
                            self.assertEqual(resp.status, 200)
                            s_body = await resp.json()
                            self.assertEqual(s_body["seq"], 7)
                            self.assertLess(s_body["elapsed_ms"], 16.0)
                            self.assertEqual(s_body["hits"][0]["track_id"], "ws-ja-01")

                        # Drain WS patches & clock frames, check sync drift <= 15 ms
                        patches_seen: list[dict[str, object]] = []
                        drifts_ms: list[float] = []
                        deadline = time.monotonic() + 0.70
                        while time.monotonic() < deadline:
                            try:
                                m = json.loads(
                                    await asyncio.wait_for(
                                        ws.receive_str(), timeout=0.05
                                    )
                                )
                            except TimeoutError:
                                continue
                            if m.get("type") == "patch":
                                patches_seen.append(m)
                            elif m.get("type") == "clock":
                                sync_client.apply_anchor(
                                    emitted_music_frame=int(m["emitted_music_frame"]),
                                    server_monotonic_ms=float(m["server_monotonic_ms"]),
                                    paused=bool(m["paused"]),
                                )
                                continuous_ms = min(
                                    900.0,
                                    (time.monotonic() - play_origin_mono) * 1000.0,
                                )
                                est_ms = sync_client.estimate_audio_ms(
                                    time.monotonic() * 1000.0
                                )
                                if 40.0 <= continuous_ms <= 840.0:
                                    drifts_ms.append(abs(est_ms - continuous_ms))
                    finally:
                        th.join(timeout=2.0)

                    self.assertGreaterEqual(len(patches_seen), 2)
                    last_patch = patches_seen[-1]
                    lp = last_patch["lines_patch"]
                    assert isinstance(lp, dict)
                    self.assertIn("asu", lp["0"]["romaji"])
                    self.assertIn("umi", lp["0"]["romaji"])
                    self.assertTrue(drifts_ms)
                    self.assertLessEqual(
                        _percentile(drifts_ms, 95),
                        15.0,
                        f"Audio-highlight drift p95 exceeded 15 ms: {drifts_ms}",
                    )
        finally:
            await server.stop()
            idx.close()

    def test_ass_video_renders_dual_script_and_romaji_sweep_for_ja_ko_only(
        self,
    ) -> None:
        doc_ja = KaraokeDocument.from_lyric_lines(
            track_id="ass-ja",
            title="YOASOBI - 夜に駆ける",
            lines=(
                LyricLine("私は明日空へ行く", 1.0, 3.0, ()),
                LyricLine("없는 꿈을 꿔요", 3.5, 5.5, ()),
            ),
            duration_sec=6.0,
        )
        doc_ja.override_token_reading(0, "明日", "あす", "asu")
        ass_ja = karaoke_video.build_karaoke_ass(
            doc_ja.title, doc_ja.to_lyric_lines(), doc_ja.duration_sec
        )
        self.assertIn("Style: Romaji", ass_ja)
        self.assertIn(",Romaji,,0,0,0,,", ass_ja)
        self.assertIn("asu", ass_ja)
        self.assertIn("eom-neun", ass_ja)

        # Pure English track does NOT emit redundant Romaji lines
        doc_en = KaraokeDocument.from_lyric_lines(
            track_id="ass-en",
            title="Demo EN",
            lines=(LyricLine("happy birthday to you", 1.0, 3.0, ()),),
            duration_sec=4.0,
        )
        ass_en = karaoke_video.build_karaoke_ass(
            doc_en.title, doc_en.to_lyric_lines(), doc_en.duration_sec
        )
        self.assertNotIn(",Romaji,,0,0,0,,", ass_en)

    def test_cjk_dsp_line_tokenization_splits_into_morpheme_spans(self) -> None:
        parsed = karaoke_dsp.parse_lyrics_input(
            "[00:01.00] 私は明日空へ行く\n[00:04.00] 없는 꿈을 꿔요\n",
            default_duration_sec=7.0,
        )
        # Japanese line without spaces splits into 6 morpheme spans, not 1 blob!
        self.assertEqual(len(parsed.lines[0].words), 6)
        self.assertEqual(
            [w.romaji for w in parsed.lines[0].words],
            ["watashi", "wa", "ashita", "sora", "e", "iku"],
        )
        # Korean line carries assimilated romaji per eojeol!
        self.assertEqual(parsed.lines[1].words[0].romaji, "eom-neun")
        _ = fold_for_search("test")


if __name__ == "__main__":
    unittest.main()
