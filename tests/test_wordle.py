import unittest

from friendbot.wordle import (
    Wordle,
    apply_step,
    evaluate_session,
    parse_wordle_args,
    render_board_text,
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

    def test_packaged_dictionaries_and_97_trees(self) -> None:
        assert len(self.bank.trees) == 97
        assert len(self.bank.words_for("nyt-3209")) == 3209
        assert len(self.bank.words_for("nyt-2983")) == 2983
        assert len(self.bank.words_for("all-14855")) == 14855
        assert self.bank.is_valid_guess("salet")
        assert not self.bank.is_valid_guess("zzzzz")

        t_avg = self.bank.pick_tree("nyt-3209", "avg")
        assert t_avg is not None
        assert t_avg.word == "tarse"
        assert t_avg.max_depth == 6

        t_adv = self.bank.pick_tree("nyt-3209", "minimax")
        assert t_adv is not None
        assert t_adv.word == "rated"
        assert t_adv.max_depth == 5

        t_greedy = self.bank.pick_tree("nyt-3209", "greedy")
        assert t_greedy is not None
        assert t_greedy.word == "layer"
        assert "4-guess" in t_greedy.label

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
