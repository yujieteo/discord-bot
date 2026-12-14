"""Tests for CapyWordle (Adversarial & Classic Wordle with Capybara hints)."""

from __future__ import annotations

import random
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

from friendbot import capywordle_text as cw_text
from friendbot import help as help_mod
from friendbot import hub
from friendbot.capywordle import (
    CapyWordle,
    CapyWordleView,
    parse_capywordle_args,
)
from friendbot.capywordle_engine import (
    ADVERSARIAL_MAX_GUESSES,
    CLASSIC_MAX_GUESSES,
    build_capy_hint,
    choose_adversarial_pattern,
    compute_keyboard_state,
    create_game,
    detect_word_trap,
    explain_hard_mode_violation,
    submit_guess,
    suggest_splitting_letters,
)
from friendbot.wordle import Wordle
from friendbot.wordle_engine import (
    ALL_GREEN,
    DEFAULT_DICT,
    WordleBank,
    compute_score,
    hard_compatible,
)
from tests.test_super import make_ctx


class CapyWordleEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bank = WordleBank()
        cls.everyday = frozenset(cls.bank.words_for(DEFAULT_DICT))

    def test_adversarial_honesty_and_cornering_win(self) -> None:
        game = create_game(self.bank, adversarial=True, hard=False)
        assert game.max_guesses == ADVERSARIAL_MAX_GUESSES
        assert len(game.candidates) == 3209

        # Play the verified 4-guess greedy-Absurdle tree to corner Capy completely
        tree = self.bank.pick_tree(DEFAULT_DICT, "greedy", hard=False)
        assert tree is not None
        node = self.bank.load_tree(tree.file)
        for _ in range(ADVERSARIAL_MAX_GUESSES):
            guess = node if isinstance(node, str) else node[0]
            turn, err = submit_guess(self.bank, game, guess, author_name="tester")
            assert err is None and turn is not None
            # Every surviving word must be 100% consistent with every previous turn
            for w in game.candidates[:50]:
                for hist in game.history:
                    assert compute_score(w, hist.word) == hist.pattern
            if game.won:
                break
            assert not isinstance(node, str)
            node = node[1][turn.pattern]

        assert game.won
        assert game.guesses_used <= 4
        assert game.candidates == (game.revealed_answer(),)

    def test_adversarial_tie_break_prefers_largest_then_fewest_greens(self) -> None:
        # Pool where guess "cigar" has 1 exact match (excluded), 2 words with 22000,
        # and 2 words with 00000 -> tie-break picks 00000 (0 greens < 2 greens).
        pool = ("cigar", "civic", "civil", "plumb", "blunt")
        pat, surv = choose_adversarial_pattern(pool, "cigar")
        assert pat != ALL_GREEN
        assert len(surv) == 2
        assert pat == "00000"

        # When cornered to 1 word, Capy must concede 22222
        pat_win, surv_win = choose_adversarial_pattern(("cigar",), "cigar")
        assert pat_win == ALL_GREEN
        assert surv_win == ["cigar"]

    def test_hard_mode_enforcement_and_human_friendly_explanation(self) -> None:
        game = create_game(
            self.bank,
            adversarial=False,
            hard=True,
            rng=random.Random(42),
        )
        game.secret = "crane"
        turn1, err1 = submit_guess(self.bank, game, "trace")
        assert err1 is None and turn1 is not None
        assert turn1.pattern == "02212"  # _ R A (C yellow) E locked

        # Violating green position 2 ('r') gives clear spot-number explanation
        _, err_bad = submit_guess(self.bank, game, "slate")
        assert err_bad is not None
        assert "Hard Mode" in err_bad
        assert "spot **2**" in err_bad
        assert "`R`" in err_bad

        # Violating yellow letter requirement gives clear letter explanation
        game2 = create_game(self.bank, adversarial=False, hard=True)
        game2.secret = "crane"
        submit_guess(self.bank, game2, "audio")  # 'a' is yellow at pos 0
        msg = explain_hard_mode_violation("blimp", game2.history)
        assert msg is not None
        assert "`A`" in msg

        # Legal Hard Mode guess succeeds
        turn2, err2 = submit_guess(self.bank, game, "crane")
        assert err2 is None and turn2 is not None
        assert game.won

    def test_classic_mode_budget_and_loss(self) -> None:
        game = create_game(self.bank, adversarial=False, hard=False)
        game.secret = "vivid"
        assert game.max_guesses == CLASSIC_MAX_GUESSES
        for w in ("crane", "sloth", "bumpy", "fudge", "grasp", "knelt"):
            turn, err = submit_guess(self.bank, game, w)
            assert err is None and turn is not None
        assert game.lost and not game.won
        assert game.revealed_answer() == "vivid"
        # Cannot guess after loss
        _, err_after = submit_guess(self.bank, game, "vivid")
        assert err_after is not None

    def test_word_trap_detection_and_human_friendly_hints(self) -> None:
        # Classic _IGHT rhyme trap
        trap_pool = ("fight", "light", "might", "night", "right", "sight", "tight")
        trap = detect_word_trap(trap_pool)
        assert trap is not None
        assert trap.mask_display == "_ I G H T"
        assert set("flmnrst").issubset(set(trap.varying_letters))

        # Mid-game hints MUST only suggest everyday nyt-3209 words (never obscure words)
        game = create_game(self.bank, adversarial=True, hard=False)
        submit_guess(self.bank, game, "stare")
        bundle = build_capy_hint(self.bank, game)
        assert bundle.suggestions
        for h in bundle.suggestions:
            assert h.word in self.everyday, f"Hint {h.word} is not an everyday word!"
            assert h.reason

        # Hard Mode hints MUST all be everyday AND Hard-Mode legal!
        game_h = create_game(self.bank, adversarial=True, hard=True)
        submit_guess(self.bank, game_h, "clamp")
        submit_guess(self.bank, game_h, "shunt")
        bundle_h = build_capy_hint(self.bank, game_h)
        assert bundle_h.suggestions
        for h in bundle_h.suggestions:
            assert h.word in self.everyday
            for prev in game_h.history:
                assert hard_compatible(h.word, prev.word, prev.pattern)

        # Turn-0 hints are curated everyday openers
        fresh_game = create_game(self.bank, adversarial=True, hard=True)
        b0 = build_capy_hint(self.bank, fresh_game)
        assert b0.suggestions[0].word == "clamp"

        # Splitting letters & keyboard state sanity
        splits = suggest_splitting_letters(game.candidates, game.history)
        assert splits
        kb = compute_keyboard_state(game.history)
        assert all(kb[ch] != "untried" for ch in "stare")

        # Gentle vs Strong hint rendering + Strategy guide rendering
        gentle_txt = cw_text.render_hint_card(game, bundle, strong=False)
        strong_txt = cw_text.render_hint_card(game, bundle, strong=True)
        guide_normal = cw_text.render_how_to_play(game)
        guide_hard = cw_text.render_how_to_play(game_h)
        assert "Gentle Hint" in gentle_txt
        assert "Stronger Word Hints" in strong_txt
        assert "Normal Mode superpower" in guide_normal
        assert "Hard Mode tip" in guide_hard

    def test_last_word_hint_gives_gentle_riddle_before_spoiling(self) -> None:
        game = create_game(self.bank, adversarial=True, hard=False)
        game.candidates = ("crisp",)
        bundle = build_capy_hint(self.bank, game)
        gentle = cw_text.render_hint_card(game, bundle, strong=False)
        strong = cw_text.render_hint_card(game, bundle, strong=True)
        assert "CRISP" not in gentle
        assert "`C`" in gentle and "`P`" in gentle
        assert "CRISP" in strong


class CapyWordleCogTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bank = WordleBank()

    async def test_full_discord_command_multiplayer_and_reply_flow(self) -> None:
        cog = CapyWordle(self.bank, rng=random.Random(7))

        # 1. Player 1 opens board (?cw)
        ctx1 = make_ctx(content="?cw")
        ctx1.author.id = 1001
        ctx1.author.display_name = "Alice"
        sent_msg = SimpleNamespace(id=55501, edit=AsyncMock(), add_reaction=AsyncMock())
        ctx1.reply = AsyncMock(return_value=sent_msg)

        await cog.handle_command(ctx1, args="")
        assert ctx1.reply.await_args is not None
        body1 = ctx1.reply.await_args.kwargs["content"]
        view1 = ctx1.reply.await_args.kwargs["view"]
        assert "CapyWordle" in body1
        assert "Adversarial" in body1
        assert "Normal Mode" in body1
        assert isinstance(view1, CapyWordleView)

        # 2. Player 1 submits a guess via ?cw layer
        await cog.handle_command(ctx1, args="layer")
        game = cog.games[ctx1.channel.id]
        assert game.guesses_used == 1
        assert game.history[0].word == "layer"

        # 3. Player 2 replies directly to the board message with a 5-letter word!
        reply_msg: Any = SimpleNamespace(
            author=SimpleNamespace(id=2002, bot=False, display_name="Bob", name="Bob"),
            channel=ctx1.channel,
            content="shunt",
            reference=SimpleNamespace(message_id=sent_msg.id),
            reply=AsyncMock(),
            add_reaction=AsyncMock(),
        )
        await cog.on_reply_guess(reply_msg)
        assert game.guesses_used == 2
        assert game.history[1].word == "shunt"
        assert game.history[1].author_name == "Bob"
        sent_msg.edit.assert_awaited()

        # 4. Toggle Hard Mode mid-game via ?cw hard (keeps board, switches flag)
        await cog.handle_command(ctx1, args="hard")
        assert game.hard is True
        assert game.guesses_used == 2

        # 5. Ask Capy for a hint & strategy guide
        await cog.handle_command(ctx1, args="hint")
        assert ctx1.reply.await_args is not None
        hint_out = ctx1.reply.await_args.kwargs["content"]
        assert "Capy's Gentle Hint" in hint_out
        assert game.hints_used == 1

        await cog.handle_command(ctx1, args="guide")
        assert ctx1.reply.await_args is not None
        guide_out = ctx1.reply.await_args.kwargs["content"]
        assert "Grandpa Capy's Guide" in guide_out

        # 6. Give up & share result
        await cog.handle_command(ctx1, args="giveup")
        assert game.lost and game.gave_up
        await cog.handle_command(ctx1, args="share")
        assert ctx1.reply.await_args is not None
        share_out = ctx1.reply.await_args.kwargs["content"]
        assert "CapyWordle" in share_out
        assert "X/8" in share_out

        # 7. ?wordle play hard delegates seamlessly to CapyWordle
        w_cog = Wordle(self.bank)
        w_cog.capywordle = cog
        ctx2 = make_ctx(content="?wordle play hard")
        ctx2.channel.id = 99999
        ctx2.reply = AsyncMock(return_value=SimpleNamespace(id=77701))
        await w_cog.wordle.callback(w_cog, ctx2, args="play hard")  # type: ignore[arg-type]
        assert 99999 in cog.games
        assert cog.games[99999].hard is True
        assert cog.games[99999].adversarial is True

    def test_parser_and_help_hub_wiring(self) -> None:
        act, data = parse_capywordle_args("hard classic crane")
        assert act == "play"
        assert data["hard"] is True
        assert data["adversarial"] is False
        assert data["guesses"] == ["crane"]

        act_err, _ = parse_capywordle_args("notaword123")
        assert act_err == "error"

        assert "capywordle" in help_mod.TOPICS["🎲 Games"]
        card = hub.menu_card(
            voice_label="Grandpa",
            filter_name="",
            super_allowed=False,
            super_on=False,
        )
        assert "CapyWordle" in "\n".join(card.pages)


if __name__ == "__main__":
    unittest.main()
