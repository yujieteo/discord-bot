"""Tests for ?wordle_analyse (Human + Machine scoring, Hard Mode auto-detect)."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from friendbot import help as help_mod
from friendbot.capywordle import CapyWordle
from friendbot.capywordle_engine import submit_guess
from friendbot.wordle import Wordle
from friendbot.wordle_analyse import (
    WordleAnalyse,
    WordleAnalyseView,
    parse_analyse_args,
    render_analysis_report,
)
from friendbot.wordle_analyse_engine import (
    analyse_wordle_game,
    detect_hard_mode,
)
from friendbot.wordle_engine import DEFAULT_DICT, WordleBank
from tests.test_super import make_ctx


class WordleAnalyseEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bank = WordleBank()
        cls.everyday = frozenset(cls.bank.words_for(DEFAULT_DICT))

    def test_auto_detect_hard_mode_true_and_false(self) -> None:
        # All turns obey locked clues (C, R, A, E) -> auto-detected Hard Mode!
        det_hard = detect_hard_mode(("trace", "crane"), "crane")
        assert det_hard.hard is True
        assert det_hard.source == "auto"
        assert det_hard.violations == ()

        # Turn 2 "sloth" drops green/yellow clues from "crane" -> auto Normal Mode!
        det_norm = detect_hard_mode(("crane", "sloth", "crisp"), "crisp")
        assert det_norm.hard is False
        assert det_norm.source == "auto"
        assert len(det_norm.violations) >= 1
        assert det_norm.violations[0][0] == 2
        assert det_norm.violations[0][1] == "sloth"

        # Explicit --hard override forces Hard Mode and records violations
        det_forced = detect_hard_mode(
            ("crane", "sloth", "crisp"), "crisp", hard_override=True
        )
        assert det_forced.hard is True
        assert det_forced.source == "explicit"
        assert len(det_forced.violations) >= 1

    def test_classic_analysis_human_vs_machine_optimal_and_scoring(self) -> None:
        # Strong classic game vs weak opener
        good, err = analyse_wordle_game(self.bank, ("crane", "sloth", "dumpy", "crisp"))
        assert err is None and good is not None
        assert good.won is True
        assert good.answer == "crisp"
        assert good.hard_info.hard is False  # auto-detected Normal
        assert len(good.turns) == 4
        assert 0 <= good.overall_skill <= 99
        assert 0 <= good.overall_luck <= 99
        assert good.human_path.solved
        assert good.machine_path.solved
        assert good.human_path.guesses[-1] == "crisp"
        assert good.machine_path.guesses[-1] == "crisp"

        # Every human_best word must be an everyday nyt-3209 word
        for t in good.turns:
            assert t.human_best.word in self.everyday
            assert 0 <= t.human_best.skill <= 99
            assert 0 <= t.machine_best.skill <= 99

        # Weak opener ("fuzzy") must score far lower than "crane" on Turn 1
        weak, err2 = analyse_wordle_game(self.bank, ("fuzzy", "crisp"))
        assert err2 is None and weak is not None
        assert weak.turns[0].skill < good.turns[0].skill - 40

        rendered = render_analysis_report(good)
        assert "Wordle Analysis" in rendered
        assert "Human-Optimal (vs CRISP)" in rendered
        assert "Machine-Optimal (vs CRISP)" in rendered
        assert len(rendered) <= 1950

    def test_adversarial_paths_have_zero_hindsight_and_obey_minimax_bounds(
        self,
    ) -> None:
        # Even if the player's answer happens to be RATED, CRIMP, or BOXER,
        # adversarial optimal paths must use true omniscient-adversary minimax
        # (never peeking at the player's answer and never exploiting a myopic
        # greedy bot with LAYER -> 4!).
        a_rated, err1 = analyse_wordle_game(
            self.bank, ("audio", "stern", "clamp", "rated"), adversarial=True
        )
        a_crimp, err2 = analyse_wordle_game(
            self.bank, ("layer", "shunt", "crimp"), adversarial=True
        )
        a_boxer, err3 = analyse_wordle_game(
            self.bank, ("crane", "sloth", "dumpy", "boxer"), adversarial=True
        )
        assert err1 is None and a_rated is not None
        assert err2 is None and a_crimp is not None
        assert err3 is None and a_boxer is not None

        # Zero hindsight: identical (dict_id, adversarial=True, hard=False)
        # must produce identical optimal paths regardless of player's final word
        assert a_rated.human_path == a_crimp.human_path == a_boxer.human_path
        assert a_rated.machine_path == a_crimp.machine_path == a_boxer.machine_path

        # Omniscient adversary minimax bounds on nyt-3209 Normal Mode:
        # Machine proven minimum is 5 (RATED opener, NEVER LAYER and NEVER 4!).
        # Human (everyday 1-ply minimax) worst-case is >= 6.
        assert a_rated.machine_path.solved
        assert a_rated.human_path.solved
        assert len(a_rated.machine_path.guesses) == 5
        assert a_rated.machine_path.guesses[0] == "rated"
        assert a_rated.machine_path.guesses[0] != "layer"
        assert len(a_rated.human_path.guesses) >= 6
        for w in a_rated.human_path.guesses:
            assert w in self.everyday

        # Hard Mode omniscient adversary minimax bounds on nyt-3209:
        # Machine proven minimum is 6 (CLAMP opener, NEVER LAYER and NEVER <= 5!).
        # Human (everyday 1-ply minimax) worst-case is >= 8.
        a_hard, err_h = analyse_wordle_game(
            self.bank,
            ("clamp", "rents", "fried", "bower", "hover", "joker"),
            adversarial=True,
            hard_override=True,
        )
        assert err_h is None and a_hard is not None
        assert a_hard.machine_path.solved
        assert len(a_hard.machine_path.guesses) == 6
        assert a_hard.machine_path.guesses[0] == "clamp"
        assert len(a_hard.human_path.guesses) >= 8
        for w in a_hard.human_path.guesses:
            assert w in self.everyday

        # Hard Mode Turn-1 scoring: proven optimal CLAMP gets 99/99 while
        # greedy-trap opener LAYER (worst-case 10 in Hard Mode) is penalized!
        assert a_hard.turns[0].skill == 99
        a_layer_hard, err_lh = analyse_wordle_game(
            self.bank,
            ("layer", "tonus", "whomp", "kiddo"),
            adversarial=True,
            hard_override=True,
        )
        assert err_lh is None and a_layer_hard is not None
        assert a_layer_hard.turns[0].skill <= 70
        assert a_layer_hard.turns[0].machine_best.word == "clamp"

        rendered = render_analysis_report(a_rated)
        assert "Human-Optimal (worst-case vs Omniscient Adversary)" in rendered
        assert "Machine-Optimal (worst-case vs Omniscient Adversary)" in rendered
        assert "Scoring rationale:" in rendered
        assert len(rendered) <= 1950

    def test_strict_dominance_invariants_no_score_inversions(self) -> None:
        cases = [
            (("audio", "stern", "clamp", "rated"), True, None),
            (("layer", "tonus", "whomp", "kiddo"), True, None),
            (("crane", "sloth", "dumpy", "boxer"), True, None),
            (("stare", "cloud", "nymph", "fuzzy"), True, None),
            (("clamp", "rents", "fried", "bower", "hover", "joker"), True, True),
            (("crane", "sloth", "dumpy", "crisp"), False, None),
            (("trace", "crane"), False, True),
        ]
        for words, adv, hard in cases:
            res, err = analyse_wordle_game(
                self.bank, words, adversarial=adv, hard_override=hard
            )
            assert err is None and res is not None
            assert res.machine_skill_avg == 99
            assert res.machine_skill_avg >= res.human_skill_avg
            assert res.machine_skill_avg >= res.overall_skill
            for t in res.turns:
                assert t.machine_best.skill == 99
                assert t.machine_best.skill >= t.human_best.skill
                assert t.machine_best.skill >= t.skill
                if t.hard_violation is None and t.guess in self.everyday:
                    assert t.human_best.skill >= t.skill

        # Exact tied-optimal endgame: player's own optimal pick ("fuzzy") is credited
        fuz, err_f = analyse_wordle_game(
            self.bank, ("stare", "cloud", "nymph", "fuzzy"), adversarial=True
        )
        assert err_f is None and fuz is not None
        last_turn = fuz.turns[-1]
        assert last_turn.candidates_before == 3
        assert last_turn.guess == "fuzzy"
        assert last_turn.human_best.word == "fuzzy"
        assert last_turn.machine_best.word == "fuzzy"

    def test_adversarial_flag_scoring_and_loss_mode(self) -> None:
        # Adversarial mode: LAYER is top-tier opener; AUDIO leaves a huge max_bucket
        adv_good, err1 = analyse_wordle_game(
            self.bank, ("layer", "shunt", "crimp"), adversarial=True
        )
        assert err1 is None and adv_good is not None
        assert adv_good.adversarial is True
        assert adv_good.turns[0].skill >= 90

        adv_weak, err2 = analyse_wordle_game(
            self.bank, ("fuzzy", "shunt", "crimp"), adversarial=True
        )
        assert err2 is None and adv_weak is not None
        assert adv_weak.turns[0].skill < 35

        # --loss mode treats last word as missed answer, not a winning guess
        lost, err3 = analyse_wordle_game(
            self.bank,
            ("crane", "sloth", "dumpy", "vivid"),
            is_loss=True,
        )
        assert err3 is None and lost is not None
        assert lost.won is False
        assert lost.answer == "vivid"
        assert lost.guesses == ("crane", "sloth", "dumpy")
        assert len(lost.turns) == 3

    def test_invalid_inputs_rejected_cleanly(self) -> None:
        res, err = analyse_wordle_game(self.bank, ("zzzzz", "crane"))
        assert res is None and err is not None
        assert "ZZZZZ" in err


class WordleAnalyseCogTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bank = WordleBank()

    async def test_command_flags_capywordle_autolink_and_wordle_delegate(self) -> None:
        cw = CapyWordle(self.bank)
        cog = WordleAnalyse(self.bank, capywordle=cw)
        w_cog = Wordle(self.bank)
        w_cog.wordle_analyse = cog

        # 1. Direct ?wordle_analyse --adv LAYER SHUNT CRIMP
        ctx = make_ctx(content="?wordle_analyse --adv LAYER SHUNT CRIMP")
        ctx.reply = AsyncMock(return_value=SimpleNamespace(id=101))
        await cog.handle_command(ctx, args="--adv LAYER SHUNT CRIMP")
        assert ctx.reply.await_args is not None
        body = ctx.reply.await_args.kwargs["content"]
        view = ctx.reply.await_args.kwargs["view"]
        assert "Adversarial" in body
        assert "CRIMP" in body
        assert isinstance(view, WordleAnalyseView)

        # 2. ?wordle_analyse with no words auto-analyses channel's finished CapyWordle
        game = cw.start_game(ctx.channel.id, adversarial=False, hard=True)
        game.secret = "crane"
        submit_guess(self.bank, game, "trace")
        submit_guess(self.bank, game, "crane")
        assert game.won
        await cog.handle_command(ctx, args="")
        assert ctx.reply.await_args is not None
        body2 = ctx.reply.await_args.kwargs["content"]
        assert "CRANE" in body2
        assert "Hard Mode" in body2

        # 3. ?wordle analyse delegates cleanly
        ctx2 = make_ctx(content="?wordle analyse crane sloth crisp")
        ctx2.reply = AsyncMock(return_value=SimpleNamespace(id=102))
        await w_cog.wordle.callback(w_cog, ctx2, args="analyse crane sloth crisp")  # type: ignore[arg-type]
        assert ctx2.reply.await_args is not None
        assert "CRISP" in ctx2.reply.await_args.kwargs["content"]

    def test_parser_and_help_wiring(self) -> None:
        act, data = parse_analyse_args("--adv --hard CLAMP SHUNT CRISP")
        assert act == "analyse"
        assert data["adversarial"] is True
        assert data["hard_override"] is True
        assert data["words"] == ["clamp", "shunt", "crisp"]

        act2, data2 = parse_analyse_args("CRANE, SLOTH -> CRISP")
        assert act2 == "analyse"
        assert data2["adversarial"] is False
        assert data2["hard_override"] is None
        assert data2["words"] == ["crane", "sloth", "crisp"]

        assert "wordle_analyse" in help_mod.TOPICS["🎲 Games"]


if __name__ == "__main__":
    unittest.main()
