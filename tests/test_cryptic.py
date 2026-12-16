"""Tests for ?cryptic (single-word cryptic crosswords with adaptive progression)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import discord

from friendbot import help as help_mod
from friendbot import hub
from friendbot.cryptic import (
    AUTO_BUMP_MESSAGES,
    Cryptic,
    CrypticView,
    parse_cryptic_args,
)
from friendbot.cryptic_engine import (
    NODE_BY_ID,
    SYLLABUS_NODES,
    UserProgress,
    downward_encompassings,
    is_node_unlocked,
    load_corpus,
    record_outcome,
    render_round,
    render_trick_list,
    resolve_trick_name,
    select_next_clue,
)
from friendbot.limits import CAPYSLOP_ONLY
from friendbot.storage import Store
from tests.test_super import make_ctx


class CrypticEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.corpus = load_corpus()

    def test_corpus_covers_all_18_syllabus_nodes(self) -> None:
        self.assertEqual(len(self.corpus), 10_000)
        nodes_present = {c.node for c in self.corpus}
        self.assertEqual(nodes_present, {n.id for n in SYLLABUS_NODES})
        self.assertGreater(sum(1 for c in self.corpus if c.proven), 4000)

    def test_trick_name_resolution_and_arg_parser(self) -> None:
        self.assertEqual(resolve_trick_name("anagram"), "anagram")
        self.assertEqual(resolve_trick_name("anag"), "anagram")
        self.assertEqual(resolve_trick_name("dd"), "double-def")
        self.assertEqual(resolve_trick_name("spooner"), "spoonerism")
        self.assertEqual(resolve_trick_name("container+"), "compound-container")
        self.assertIsNone(resolve_trick_name("xylophone"))

        self.assertEqual(parse_cryptic_args(""), ("show", ""))
        self.assertEqual(parse_cryptic_args("def"), ("def", ""))
        self.assertEqual(parse_cryptic_args("trick"), ("trick", ""))
        self.assertEqual(parse_cryptic_args("rule"), ("rule", ""))
        self.assertEqual(parse_cryptic_args("reveal"), ("reveal", ""))
        self.assertEqual(parse_cryptic_args("next"), ("next", ""))
        self.assertEqual(parse_cryptic_args("auto"), ("auto", ""))
        self.assertEqual(parse_cryptic_args("tricks"), ("tricks", ""))
        self.assertEqual(parse_cryptic_args("anagram"), ("focus", "anagram"))
        self.assertEqual(
            parse_cryptic_args("practice spoonerism"), ("focus", "spoonerism")
        )
        self.assertEqual(parse_cryptic_args("arbiter"), ("guess", "ARBITER"))

    def test_adaptive_difficulty_scales_per_user_and_propagates_credit(self) -> None:
        now = 1_765_000_000_000
        beginner = UserProgress()
        first = select_next_clue(beginner, self.corpus, now_ms=now)
        self.assertEqual(NODE_BY_ID[first.node].tier, 1)
        self.assertEqual(first.difficulty, 1)

        # Master all Tier 1 & Tier 2 nodes for an experienced player
        expert = UserProgress()
        for node in SYLLABUS_NODES:
            if node.tier <= 2:
                expert.nodes[node.id].reps = 3.0
                expert.nodes[node.id].stability_days = 14.0
                expert.nodes[node.id].last_review_ms = now
        self.assertTrue(is_node_unlocked(expert, "compound-container"))
        expert_clue = select_next_clue(expert, self.corpus, now_ms=now)
        self.assertEqual(NODE_BY_ID[expert_clue.node].tier, 3)

        # Downward credit flows from compound-container to its prerequisites
        fresh = UserProgress()
        venom = next(c for c in self.corpus if c.answer == "VENOM")
        self.assertIn("container", downward_encompassings(venom.node))
        record_outcome(fresh, venom, passed=True, quality=1.0, now_ms=now)
        self.assertGreater(fresh.nodes["container"].reps, 0.7)
        self.assertGreater(fresh.nodes["abbreviations"].reps, 0.5)

        # Failing a compound clue schedules targeted prerequisite remediation
        record_outcome(fresh, venom, passed=False, quality=0.0, now_ms=now + 60_000)
        self.assertTrue(
            any(
                fresh.nodes[cid].needs_remediation
                for cid, _ in NODE_BY_ID[venom.node].encompasses
            )
        )

    def test_interleaving_avoids_consecutive_same_trick(self) -> None:
        import random

        state = UserProgress()
        now = 1_765_000_000_000
        rng = random.Random(42)
        prev: str | None = None
        for _ in range(10):
            clue = select_next_clue(state, self.corpus, now_ms=now, rng=rng)
            self.assertNotEqual(clue.node, prev)
            prev = clue.node
            record_outcome(state, clue, passed=True, quality=1.0, now_ms=now)
            now += 60_000

    def test_random_selection_varies_clues_and_avoids_fixed_order(self) -> None:
        import random

        now = 1_765_000_000_000
        fresh_picks = {
            select_next_clue(
                UserProgress(),
                self.corpus,
                focus_node="anagram",
                now_ms=now,
                rng=random.Random(seed),
            ).id
            for seed in range(25)
        }
        self.assertGreater(len(fresh_picks), 15)

        start_nodes = {
            select_next_clue(
                UserProgress(),
                self.corpus,
                now_ms=now,
                rng=random.Random(seed),
            ).node
            for seed in range(30)
        }
        self.assertGreater(len(start_nodes), 4)

    def test_user_facing_text_omits_distracting_framework_names(self) -> None:
        from friendbot.cryptic_engine import CrypticRound

        clue = self.corpus[0]
        rnd = CrypticRound(
            clue=clue,
            channel_id=1,
            started_by_id=1,
            started_by_name="Alice",
            show_definition=True,
            show_trick=True,
            show_rule=True,
        )
        texts = [
            render_round(rnd),
            render_trick_list(self.corpus),
        ]
        rnd.solved = True
        rnd.solver_name = "Alice"
        texts.append(render_round(rnd))
        combined = "\n".join(texts).lower()
        for forbidden in (
            "joe hudson",
            "golden algorithm",
            "double blind",
            "alan connor",
            "math academy",
            "skycak",
            "fire",
        ):
            self.assertNotIn(forbidden, combined)


class CrypticCogTests(unittest.IsolatedAsyncioTestCase):
    async def test_full_discord_flow_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "bot.db")
            try:
                cog = Cryptic(store)
                channel_id = CAPYSLOP_ONLY

                sent_msg = SimpleNamespace(id=55501, edit=AsyncMock())
                ctx = make_ctx(content="?cryptic anagram")
                ctx.channel.id = channel_id
                ctx.author.id = 1001
                ctx.author.display_name = "Alice"
                ctx.send = AsyncMock(return_value=sent_msg)

                # 1. Start a focused anagram clue
                await cog.handle_command(ctx, args="anagram")
                rnd = cog.rounds[channel_id]
                self.assertEqual(rnd.clue.node, "anagram")
                self.assertFalse(rnd.over)

                # 2. Reveal definition, trick, rule progressively
                await cog.handle_command(ctx, args="def")
                self.assertTrue(rnd.show_definition)
                self.assertFalse(rnd.show_trick)

                await cog.handle_command(ctx, args="trick")
                self.assertTrue(rnd.show_trick)
                self.assertFalse(rnd.show_rule)

                await cog.handle_command(ctx, args="rule")
                self.assertTrue(rnd.show_rule)
                rendered = render_round(rnd)
                self.assertIn("**Definition:**", rendered)
                self.assertIn("**Trick:**", rendered)
                self.assertIn("**Rule:**", rendered)

                # 3. Wrong ?cryptic <guess> reacts X on the command message
                wrong_word = (
                    "Z" * len(rnd.clue.answer)
                    if rnd.clue.answer != "Z" * len(rnd.clue.answer)
                    else "A" * len(rnd.clue.answer)
                )
                await cog.handle_command(ctx, args=wrong_word.lower())
                ctx.message.add_reaction.assert_awaited_with("❌")
                self.assertFalse(rnd.over)

                # 4. Different-length casual chat is ignored (no X, no reply)
                chatter = SimpleNamespace(
                    author=SimpleNamespace(
                        bot=False, id=1002, display_name="Bob", name="bob"
                    ),
                    channel=ctx.channel,
                    content="hi",
                    reference=None,
                    reply=AsyncMock(),
                    add_reaction=AsyncMock(),
                )
                await cog.on_chat_answer(chatter)  # type: ignore[arg-type]
                self.assertFalse(rnd.over)
                self.assertEqual(rnd.messages_since_board, 1)
                chatter.add_reaction.assert_not_awaited()
                chatter.reply.assert_not_awaited()

                # 5. Same-length wrong single-word chat guess gets ❌ (no reply spam)
                wrong_chat = SimpleNamespace(
                    author=SimpleNamespace(
                        bot=False, id=1002, display_name="Bob", name="bob"
                    ),
                    channel=ctx.channel,
                    content=wrong_word.lower(),
                    reference=None,
                    reply=AsyncMock(),
                    add_reaction=AsyncMock(),
                )
                await cog.on_chat_answer(wrong_chat)  # type: ignore[arg-type]
                self.assertFalse(rnd.over)
                wrong_chat.add_reaction.assert_awaited_once_with("❌")
                wrong_chat.reply.assert_not_awaited()

                # 6. Direct reply to the card with wrong length gets ❌ + length note
                wrong_reply = SimpleNamespace(
                    author=SimpleNamespace(
                        bot=False, id=1002, display_name="Bob", name="bob"
                    ),
                    channel=ctx.channel,
                    content="hi",
                    reference=SimpleNamespace(message_id=sent_msg.id),
                    reply=AsyncMock(),
                    add_reaction=AsyncMock(),
                )
                await cog.on_chat_answer(wrong_reply)  # type: ignore[arg-type]
                wrong_reply.add_reaction.assert_awaited_once_with("❌")
                wrong_reply.reply.assert_awaited_once()
                self.assertIn(
                    f"`{len(rnd.clue.answer)}` letters",
                    wrong_reply.reply.call_args.args[0],
                )

                # 7. Direct chat answer solves, detaches old board buttons, and posts
                # the solved card + parse at the bottom as a reply
                solved_board = SimpleNamespace(id=55502, edit=AsyncMock())
                answer_msg = SimpleNamespace(
                    author=SimpleNamespace(
                        bot=False, id=1002, display_name="Bob", name="bob"
                    ),
                    channel=ctx.channel,
                    content=rnd.clue.answer.lower(),
                    reference=None,
                    reply=AsyncMock(return_value=solved_board),
                    add_reaction=AsyncMock(),
                )
                sent_msg.edit.reset_mock()
                await cog.on_chat_answer(answer_msg)  # type: ignore[arg-type]
                self.assertTrue(rnd.solved)
                self.assertEqual(rnd.solver_name, "Bob")
                answer_msg.add_reaction.assert_awaited_once_with("✅")
                sent_msg.edit.assert_awaited_once()
                self.assertIsNone(sent_msg.edit.call_args.kwargs.get("view"))
                answer_msg.reply.assert_awaited_once()
                self.assertIn(
                    rnd.clue.answer, answer_msg.reply.call_args.kwargs["content"]
                )
                self.assertEqual(rnd.message_id, solved_board.id)
                self.assertEqual(rnd.messages_since_board, 0)

                saved = cog.load_progress(1002)
                self.assertIn(rnd.clue.id, saved.solved_clue_ids)
                self.assertGreater(saved.nodes["anagram"].reps, 0.0)

                # 8. Help & Hub wiring
                self.assertIn("cryptic", help_mod.TOPICS["🎲 Games"])
                card = hub.menu_card(
                    voice_label="Grandpa",
                    filter_name="",
                    super_allowed=False,
                    super_on=False,
                )
                self.assertIn("?cryptic", "\n".join(card.pages))
            finally:
                store.close()

    async def test_sticky_bottom_repost_and_auto_bump(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "bot.db")
            try:
                cog = Cryptic(store)
                channel_id = CAPYSLOP_ONLY

                ch = MagicMock(spec=discord.TextChannel)
                ch.id = channel_id
                ch.guild = SimpleNamespace(id=123456)
                ch.send = AsyncMock()

                rnd = cog.start_round(
                    channel_id, user_id=1001, user_name="Alice", focus_node="anagram"
                )
                board1 = SimpleNamespace(id=70001, edit=AsyncMock())
                cog.track_board(channel_id, rnd, board1)  # type: ignore[arg-type]

                # In-place edit when board is already at bottom (repost=False)
                interaction = SimpleNamespace(
                    channel=ch,
                    message=board1,
                    response=SimpleNamespace(
                        is_done=lambda: True,
                        edit_message=AsyncMock(),
                    ),
                    edit_original_response=AsyncMock(),
                )
                view = CrypticView(cog, channel_id, rnd)
                await cog.publish_board(
                    interaction,  # type: ignore[arg-type]
                    rnd,
                    content=render_round(rnd),
                    view=view,
                    repost=False,
                    old_board=board1,  # type: ignore[arg-type]
                )
                ch.send.assert_not_awaited()
                board1.edit.assert_awaited_once()
                view.stop()

                # Repost at bottom when scrolled (repost=True) detaches old board
                board2 = SimpleNamespace(id=70002, edit=AsyncMock())
                ch.send.return_value = board2
                board1.edit.reset_mock()
                view2 = CrypticView(cog, channel_id, rnd)
                await cog.publish_board(
                    interaction,  # type: ignore[arg-type]
                    rnd,
                    content=render_round(rnd),
                    view=view2,
                    repost=True,
                    old_board=board1,  # type: ignore[arg-type]
                )
                board1.edit.assert_awaited_once()
                self.assertIsNone(board1.edit.call_args.kwargs.get("view"))
                ch.send.assert_awaited_once()
                self.assertEqual(rnd.message_id, board2.id)
                self.assertEqual(rnd.messages_since_board, 0)
                view2.stop()

                # After AUTO_BUMP_MESSAGES chat messages, an active wrong guess
                # marks ❌ and auto-bumps the clue card to the bottom
                board3 = SimpleNamespace(id=70003, edit=AsyncMock())
                ch.send.reset_mock()
                ch.send.return_value = board3
                for _ in range(AUTO_BUMP_MESSAGES - 1):
                    noise = SimpleNamespace(
                        author=SimpleNamespace(
                            bot=False, id=1002, display_name="Bob", name="bob"
                        ),
                        channel=ch,
                        content="still thinking about this one",
                        reference=None,
                        reply=AsyncMock(),
                        add_reaction=AsyncMock(),
                    )
                    await cog.on_chat_answer(noise)  # type: ignore[arg-type]
                ch.send.assert_not_awaited()

                wrong_word = (
                    "Q" * len(rnd.clue.answer)
                    if rnd.clue.answer != "Q" * len(rnd.clue.answer)
                    else "M" * len(rnd.clue.answer)
                )
                late_guess = SimpleNamespace(
                    author=SimpleNamespace(
                        bot=False, id=1002, display_name="Bob", name="bob"
                    ),
                    channel=ch,
                    content=wrong_word.lower(),
                    reference=None,
                    reply=AsyncMock(),
                    add_reaction=AsyncMock(),
                )
                await cog.on_chat_answer(late_guess)  # type: ignore[arg-type]
                late_guess.add_reaction.assert_awaited_once_with("❌")
                board2.edit.assert_awaited_once()
                self.assertIsNone(board2.edit.call_args.kwargs.get("view"))
                ch.send.assert_awaited_once()
                self.assertEqual(rnd.message_id, board3.id)
                self.assertEqual(rnd.messages_since_board, 0)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
