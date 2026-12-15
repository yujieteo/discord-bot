import tempfile
import unittest
from pathlib import Path

from friendbot import wordle_exact
from friendbot.wordle import (
    Wordle,
    apply_step,
    evaluate_session,
    parse_wordle_args,
    render_board_text,
    undo_step,
)
from friendbot.wordle_engine import (
    ALL_GREEN,
    WordleBank,
    bayes_posterior,
    compute_score,
    compute_score_int,
    create_bayes_belief,
    filter_candidates,
    format_pattern_emoji,
    hard_compatible,
    int_from_pattern,
    parse_pattern,
    pattern_from_int,
    rank_live_guesses,
    update_bayes_belief,
)
from tests.test_super import make_ctx


class WordleEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bank = WordleBank()

    def test_scoring_and_duplicate_letters(self) -> None:
        assert compute_score("cigar", "cigar") == ALL_GREEN
        assert compute_score("abide", "speed") == "00101"
        assert compute_score("floor", "robot") == "11020"
        assert compute_score("mamma", "maxim") == "22001"
        assert compute_score("erase", "speed") == "10110"
        for pat_int in (0, 1, 42, 121, 242):
            pat = pattern_from_int(pat_int)
            assert int_from_pattern(pat) == pat_int
        assert compute_score_int("cigar", "cigar") == 242

    def test_pattern_parsing_digits_letters_and_emoji(self) -> None:
        assert parse_pattern("01200") == "01200"
        assert parse_pattern("bygbw") == "01200"
        assert parse_pattern("..g.y") == "00201"
        assert parse_pattern("⬛🟨🟩⬛⬜") == "01200"
        assert parse_pattern("🟩🟩🟩🟩🟩") == ALL_GREEN
        assert format_pattern_emoji("01200") == "⬛🟨🟩⬛⬛"
        assert parse_pattern("0120") is None
        assert parse_pattern("01203") is None
        assert parse_pattern("hello") is None

    def test_hard_mode_compatibility(self) -> None:
        assert hard_compatible("crane", "trace", "02202") is True
        assert hard_compatible("brace", "trace", "02202") is True
        assert hard_compatible("slate", "trace", "02202") is False
        # Duplicate yellow/green letter requirement
        assert hard_compatible("eerie", "geese", "01002") is True
        assert hard_compatible("taste", "geese", "01002") is False

    def test_packaged_dictionaries_and_115_trees(self) -> None:
        assert len(self.bank.trees) == 115
        assert self.bank.updated_at != ""
        assert len(self.bank.words_for("nyt-3209")) == 3209
        assert len(self.bank.words_for("nyt-2983")) == 2983
        assert len(self.bank.words_for("orig-2315")) == 2315
        assert len(self.bank.words_for("all-14855")) == 14855
        assert self.bank.is_valid_guess("salet")
        assert not self.bank.is_valid_guess("zzzzz")

        t_avg = self.bank.pick_tree("nyt-3209", "avg")
        assert t_avg is not None
        assert t_avg.word == "tarse"
        assert t_avg.total == 11412
        assert t_avg.max_depth == 6
        assert t_avg.exact

        t_hard_3209 = self.bank.pick_tree("nyt-3209", "avg", hard=True)
        assert t_hard_3209 is not None
        assert t_hard_3209.word == "tarse"
        assert t_hard_3209.total == 11832
        assert t_hard_3209.max_depth == 6
        assert t_hard_3209.exact

        t_salet_3209 = self.bank.pick_tree("nyt-3209", "avg", starter="salet")
        assert t_salet_3209 is not None
        assert t_salet_3209.total == 11433

        t_salet_2983 = self.bank.pick_tree("nyt-2983", "avg", starter="salet")
        assert t_salet_2983 is not None
        assert t_salet_2983.total == 10504

        t_hard_2983 = self.bank.pick_tree("nyt-2983", "avg", hard=True)
        assert t_hard_2983 is not None
        assert t_hard_2983.word == "least"
        assert t_hard_2983.total == 10789
        assert t_hard_2983.max_depth == 6
        assert t_hard_2983.exact

        t_hard5_2983 = self.bank.pick_tree("nyt-2983", "minimax", hard=True)
        assert t_hard5_2983 is not None
        assert t_hard5_2983.word == "slipt"
        assert t_hard5_2983.total == 10965
        assert t_hard5_2983.max_depth == 5
        assert t_hard5_2983.exact

        t_orig = self.bank.pick_tree("orig-2315", "avg")
        assert t_orig is not None
        assert t_orig.word == "tarse"
        assert t_orig.total == 7907
        assert t_orig.exact

        t_orig_hard = self.bank.pick_tree("orig-2315", "avg", hard=True)
        assert t_orig_hard is not None
        assert t_orig_hard.word == "salet"
        assert t_orig_hard.total == 8120
        assert t_orig_hard.max_depth == 6
        assert t_orig_hard.exact

        t_orig_hard5 = self.bank.pick_tree("orig-2315", "minimax", hard=True)
        assert t_orig_hard5 is not None
        assert t_orig_hard5.word == "palet"
        assert t_orig_hard5.total == 8199
        assert t_orig_hard5.max_depth == 5
        assert t_orig_hard5.exact

        t_adv = self.bank.pick_tree("nyt-3209", "minimax")
        assert t_adv is not None
        assert t_adv.word == "rated"
        assert t_adv.max_depth == 5

        t_adv_tarse = self.bank.pick_tree("nyt-3209", "minimax", starter="tarse")
        assert t_adv_tarse is not None
        assert t_adv_tarse.total == 11425
        assert t_adv_tarse.max_depth == 5

        t_adv_14k = self.bank.pick_tree("all-14855", "minimax")
        assert t_adv_14k is not None
        assert t_adv_14k.word == "larnt"
        assert t_adv_14k.max_depth == 6

        t_hard_14k = self.bank.pick_tree("all-14855", "avg", hard=True)
        assert t_hard_14k is not None
        assert t_hard_14k.word == "tromp"
        assert t_hard_14k.max_depth == 12

        t_adv_hard_14k = self.bank.pick_tree("all-14855", "minimax", hard=True)
        assert t_adv_hard_14k is not None
        assert t_adv_hard_14k.word == "thumb"
        assert t_adv_hard_14k.max_depth == 11

        t_greedy = self.bank.pick_tree("nyt-3209", "greedy")
        assert t_greedy is not None
        assert t_greedy.word == "layer"
        assert "4-guess" in t_greedy.label

    def test_exact_minisum_oracle_cache_and_off_tree_recovery(self) -> None:
        if not wordle_exact.is_available():
            self.skipTest("libcapywordle native library not built")
        with tempfile.TemporaryDirectory() as td:
            cache_dir = Path(td)
            bank = WordleBank(exact_cache_dir=cache_dir)
            g_path = bank.data_dir / "words-all-14855.txt"
            a_path = bank.data_dir / "words-orig-2315.txt"
            assert bank.exact_cache.self_test(g_path, a_path)

            # 1. Custom starter exact solve + memory hit + disk persistence
            r1 = bank.solve_exact_starter("orig-2315", "reast")
            assert r1 is not None
            assert r1.total == 7919
            assert r1.max_depth == 6
            assert not r1.from_cache

            r2 = bank.solve_exact_starter("orig-2315", "reast")
            assert r2 is not None
            assert r2.total == 7919
            assert r2.from_cache

            bank2 = WordleBank(exact_cache_dir=cache_dir)
            r3 = bank2.solve_exact_starter("orig-2315", "reast")
            assert r3 is not None
            assert r3.total == 7919
            assert r3.from_cache
            assert bank2.exact_cache.cache_stats()["disk_hits"] == 1

            # 2. Off-tree custom starter session attaches cached exact tree & walks O(1)
            cog = Wordle(bank)
            session = cog.new_session(
                dict_id="orig-2315", strategy="avg", starter="reast"
            )
            assert session.tree_meta is None
            for target in ("cigar", "jazzy", "vivid"):
                sess = cog.new_session(
                    dict_id="orig-2315", strategy="avg", starter="reast"
                )
                for _ in range(6):
                    board = evaluate_session(bank, sess)
                    assert board.on_tree
                    assert board.exact_cached
                    guess = board.recommended
                    pat = compute_score(target, guess)
                    assert apply_step(bank, sess, guess, pat) is None
                    if pat == ALL_GREEN:
                        break
                assert evaluate_session(bank, sess).solved

            # 3. Mid-game off-tree deviation recovers exact subtree & handles undo
            dev_sess = cog.new_session(dict_id="orig-2315", strategy="avg")
            assert apply_step(bank, dev_sess, "crane", "00000") is None
            board_dev = evaluate_session(bank, dev_sess)
            assert board_dev.on_tree
            assert board_dev.exact_cached
            assert board_dev.subtree_stats is not None
            assert "Exact tree (cached)" in render_board_text(bank, dev_sess, board_dev)
            assert undo_step(bank, dev_sess)
            assert dev_sess.exact_tree is None

            # 4. Hard-mode off-tree subset solves with strict hard-mode legality
            hard_sess = cog.new_session(
                dict_id="orig-2315", strategy="avg", hard=True, starter="crane"
            )
            assert apply_step(bank, hard_sess, "crane", "00102") is None
            board_hard = evaluate_session(bank, hard_sess)
            assert board_hard.on_tree
            assert board_hard.exact_cached
            assert hard_compatible(board_hard.recommended, "crane", "00102")

    def test_tree_solves_sample_words_within_guaranteed_depth(self) -> None:
        cog = Wordle(self.bank)
        for target in ("cigar", "jazzy", "proxy", "vivid", "crane"):
            session = cog.new_session(dict_id="nyt-3209", strategy="minimax")
            for _ in range(5):
                board = evaluate_session(self.bank, session)
                assert board.on_tree
                guess = board.recommended
                pat = compute_score(target, guess)
                assert apply_step(self.bank, session, guess, pat) is None
                if pat == ALL_GREEN:
                    break
            final = evaluate_session(self.bank, session)
            assert final.solved, f"Failed to solve {target} in <=5 guesses"

    def test_live_solver_and_bayesian_belief_update(self) -> None:
        cands = filter_candidates(self.bank.words_for("nyt-3209"), "tarse", "00000")
        ranked = rank_live_guesses(
            cands, self.bank.valid_guesses(), limit=5, strategy="avg"
        )
        assert len(ranked) == 5
        assert ranked[0].entropy > 0

        # Repeatedly picking the largest bucket shifts Bayes posterior toward greedy
        belief = create_bayes_belief()
        pool = list(self.bank.words_for("nyt-3209"))
        for guess in ("salet", "crony"):
            buckets: dict[str, list[str]] = {}
            for w in pool:
                p = compute_score(w, guess)
                if p != ALL_GREEN:
                    buckets.setdefault(p, []).append(w)
            largest_pat = max(buckets, key=lambda p: len(buckets[p]))
            belief = update_bayes_belief(belief, pool, guess, largest_pat)
            pool = buckets[largest_pat]
        post = bayes_posterior(belief)
        assert post["greedy"] > post["uniform"]
        assert belief.turns == 2


class WordleCogTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bank = WordleBank()

    async def test_wordle_command_flow_and_hard_mode_guard(self) -> None:
        cog = Wordle(self.bank)
        ctx = make_ctx(content="?wordle")

        # 1. Start default session
        await cog.wordle.callback(cog, ctx, args="")
        text1 = ctx.reply.await_args.kwargs["content"]
        assert "TARSE" in text1
        assert "Optimal tree" in text1

        # 2. Submit feedback with emoji directly
        await cog.wordle.callback(cog, ctx, args="⬛🟨⬛🟩⬛")
        text2 = ctx.reply.await_args.kwargs["content"]
        assert "1." in text2
        assert "TARSE" in text2
        assert "⬛🟨⬛🟩⬛" in text2

        # 3. Undo returns to 0 turns
        await cog.wordle.callback(cog, ctx, args="undo")
        session = cog.sessions[(ctx.channel.id, ctx.author.id)]
        assert len(session.history) == 0

        # 4. One-shot custom starter + feedback switches smoothly
        await cog.wordle.callback(cog, ctx, args="salet 01002 crane 00212")
        text4 = ctx.reply.await_args.kwargs["content"]
        assert "SALET" in text4
        assert "CRANE" in text4

        # 5. Hard mode rejects illegal guess
        await cog.wordle.callback(cog, ctx, args="hard tarse 20000")
        await cog.wordle.callback(cog, ctx, args="crane 00000")
        card = ctx.reply.await_args.kwargs["view"]
        assert "Hard Mode" in card.text

        # 6. Trees benchmark summary
        await cog.wordle.callback(cog, ctx, args="trees")
        trees_card = ctx.reply.await_args.kwargs["view"]
        assert "TARSE" in trees_card.text
        assert "RATED" in trees_card.text

        # 7. Reset clears board
        await cog.wordle.callback(cog, ctx, args="reset")
        session_after = cog.sessions[(ctx.channel.id, ctx.author.id)]
        assert len(session_after.history) == 0

        # 8. Parser sanity
        action, _ = parse_wordle_args(self.bank, "adv hard", None)
        assert action == "run"
        board = evaluate_session(self.bank, session_after)
        rendered = render_board_text(self.bank, session_after, board)
        assert "Wordle Solver" in rendered


if __name__ == "__main__":
    unittest.main()
