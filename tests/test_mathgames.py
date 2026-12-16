"""Tests and automated mathematical audits for ?mathgame / /mathgame."""
# ruff: noqa: RUF001

from __future__ import annotations

import random
import time
import unittest
from unittest.mock import AsyncMock, MagicMock

import discord

from friendbot.limits import CAPYSLOP_ONLY
from friendbot.mathgames import MATHGAME_CHOICES, MathGames, MathGameView
from friendbot.mathgames_engine import (
    ALL_GAME_KEYS,
    apply_probe,
    generate_round,
    parse_mathgame_args,
    render_game_list,
    render_round,
    reveal_round,
    submit_choice,
)
from friendbot.mathgames_extras import (
    _lis_length,
    _sidon_collision,
    _winding_in_box,
)
from friendbot.mathgames_inv import get_graphs, get_groups
from friendbot.mathgames_tail import compute_diagnostics, sample_law
from friendbot.mathgames_topo import get_kb
from friendbot.mathgames_types import CHOICE_KEYS, GAME_SPECS, resolve_game_key
from tests.test_super import make_ctx


class MathGamesEngineAuditTests(unittest.TestCase):
    def test_topology_kb_is_consistent_and_rich(self) -> None:
        kb = get_kb()
        self.assertEqual(kb.contradictions, [])
        self.assertGreaterEqual(len(kb.spaces), 30)
        # Spot-check iconic pi-Base deductions
        self.assertTrue(
            kb.spaces["S06"].traits["Para"]
        )  # Sorgenfrey line is paracompact
        self.assertFalse(
            kb.spaces["S07"].traits["Para"]
        )  # Sorgenfrey plane is not paracompact
        self.assertTrue(kb.spaces["S26"].traits["Comp"])  # [0,1]^R is compact
        self.assertFalse(
            kb.spaces["S26"].traits["SComp"]
        )  # [0,1]^R is not seq. compact

    def test_group_and_graph_invariants_exact_from_raw_tables(self) -> None:
        groups = get_groups()
        g8 = {g.gid: g for g in groups[8]}
        # Classic D8 vs Q8 twin trap: identical |Z| and |G'|, different involutions
        self.assertFalse(g8["G8_D8"].abelian)
        self.assertFalse(g8["G8_Q8"].abelian)
        self.assertEqual(g8["G8_D8"].centre_size, 2)
        self.assertEqual(g8["G8_Q8"].centre_size, 2)
        self.assertEqual(g8["G8_D8"].commutator_size, 2)
        self.assertEqual(g8["G8_Q8"].commutator_size, 2)
        self.assertEqual(g8["G8_D8"].involutions, 5)
        self.assertEqual(g8["G8_Q8"].involutions, 1)

        # Classic D8xC2 vs Q8xC2 order-16 twin trap
        g16 = {g.gid: g for g in groups[16]}
        self.assertEqual(g16["G16_D8C2"].centre_size, 4)
        self.assertEqual(g16["G16_Q8C2"].centre_size, 4)
        self.assertNotEqual(g16["G16_D8C2"].involutions, g16["G16_Q8C2"].involutions)

        # Classic Saltire cospectral pair K_{1,4} vs C_4 U K_1
        clusters = get_graphs()
        g5 = {g.gid: g for g in clusters[0][1]}
        self.assertEqual(g5["GR5_STAR"].spectrum, g5["GR5_C4K1"].spectrum)
        self.assertTrue(g5["GR5_STAR"].connected)
        self.assertFalse(g5["GR5_C4K1"].connected)

    def test_100_round_audit_across_all_games(self) -> None:
        rng = random.Random(2026)
        latencies_ms: list[float] = []
        distinct_prompts: set[str] = set()

        for i in range(120):
            key = ALL_GAME_KEYS[i % len(ALL_GAME_KEYS)]
            t0 = time.perf_counter()
            rnd = generate_round(key, rng=rng)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            distinct_prompts.add(
                (rnd.game, rnd.prompt, rnd.options[0].label).__repr__()
            )
            self.assertEqual(rnd.game, key)
            self.assertEqual(len(rnd.options), 4)
            self.assertEqual(tuple(o.key for o in rnd.options), CHOICE_KEYS)
            self.assertIn(rnd.correct_key, CHOICE_KEYS)
            self.assertEqual(len({o.label for o in rnd.options}), 4)

            for opt in rnd.options:
                self.assertLessEqual(len(f"{opt.key} · {opt.button_label}"), 80)
                self.assertTrue(rnd.explanations[opt.key].strip())

            # Probes stay within Discord 1-row budget (<= 4 probes + 1 Reveal = 5)
            self.assertLessEqual(len(rnd.probes), 4)
            for p in rnd.probes:
                self.assertIn(p.key, rnd.probe_outputs)
                self.assertLessEqual(len(f"{p.label} (−{p.cost})"), 80)

            # Rendered Discord card is short, mobile-readable, and under 1900 chars
            rendered = render_round(rnd)
            self.assertLessEqual(len(rendered), 1900)
            self.assertEqual(rendered.count("```") % 2, 0)

            if rnd.image_png is not None:
                self.assertTrue(rnd.image_png.startswith(b"\x89PNG\r\n\x1a\n"))

            # Exercising probes and answering transitions cleanly
            for p in rnd.probes:
                self.assertTrue(apply_probe(rnd, p.key))
                self.assertFalse(apply_probe(rnd, p.key))
            if rnd.active_image_png is not None:
                self.assertTrue(rnd.active_image_png.startswith(b"\x89PNG\r\n\x1a\n"))

            wrong_key = next(k for k in CHOICE_KEYS if k != rnd.correct_key)
            ok, fb = submit_choice(rnd, wrong_key, user_id=1, user_name="Tester")
            self.assertFalse(ok)
            self.assertFalse(rnd.over)
            self.assertTrue(fb)

            ok2, fb2 = submit_choice(
                rnd, rnd.correct_key, user_id=1, user_name="Tester"
            )
            self.assertTrue(ok2)
            self.assertTrue(rnd.over)
            self.assertTrue(fb2)
            self.assertLessEqual(len(render_round(rnd)), 1950)

        latencies_ms.sort()
        p95 = latencies_ms[int(0.95 * len(latencies_ms))]
        self.assertLess(p95, 250.0, f"p95 latency too high: {p95:.1f}ms")
        self.assertGreaterEqual(len(distinct_prompts), 80)

    def test_tail_diagnostic_separates_laws_far_above_random(self) -> None:
        """Principled diagnostic classifier beats naive 25% baseline decisively."""
        rng = random.Random(99)
        laws = ("uniform", "normal", "cauchy", "lognormal")
        correct = 0
        trials = 80
        for i in range(trials):
            law = laws[i % len(laws)]
            xs = sample_law(law, 500, rng)
            d = compute_diagnostics(xs)
            if d["skew"] > 1.1 and d["tail_ratio"] < 15.0:
                pred = "lognormal"
            elif d["tail_ratio"] > 12.0:
                pred = "cauchy"
            elif d["tail_ratio"] < 2.5 and d["kurt"] < -0.6:
                pred = "uniform"
            else:
                pred = "normal"
            if pred == law:
                correct += 1
        self.assertGreaterEqual(correct / trials, 0.85)

    def test_extras_exact_verifiers(self) -> None:
        self.assertIsNone(_sidon_collision((1, 2, 5, 10, 12)))
        self.assertIsNotNone(_sidon_collision((1, 2, 3, 7, 11)))
        self.assertEqual(_lis_length([3, 2, 1, 6, 5, 4]), 2)
        # Cauchy Argument Principle numerical check: 1 zero in Q1, 2 poles in Q2
        w1 = _winding_in_box(
            [complex(1.5, 1.5)],
            [complex(-1.5, 1.5), complex(-1.5, 1.5)],
            0.0,
            3.0,
            0.0,
            3.0,
        )
        w2 = _winding_in_box(
            [complex(1.5, 1.5)],
            [complex(-1.5, 1.5), complex(-1.5, 1.5)],
            -3.0,
            0.0,
            0.0,
            3.0,
        )
        self.assertEqual(w1, 1)
        self.assertEqual(w2, -2)

    def test_arg_parser_and_aliases(self) -> None:
        self.assertEqual(parse_mathgame_args(""), ("show", ""))
        self.assertEqual(parse_mathgame_args("list"), ("list", ""))
        self.assertEqual(parse_mathgame_args("next"), ("next", ""))
        self.assertEqual(parse_mathgame_args("reveal"), ("reveal", ""))
        self.assertEqual(parse_mathgame_args("auto"), ("auto", ""))
        self.assertEqual(parse_mathgame_args("b"), ("guess", "B"))
        self.assertEqual(parse_mathgame_args("topo"), ("focus", "forge"))
        self.assertEqual(parse_mathgame_args("repair"), ("focus", "repair"))
        self.assertEqual(parse_mathgame_args("oeis"), ("focus", "seq"))
        self.assertEqual(parse_mathgame_args("spectral"), ("focus", "krylov"))
        self.assertEqual(parse_mathgame_args("nonsense")[0], "error")
        self.assertEqual(resolve_game_key("putnam"), "bound")
        self.assertIn("Counterexample Forge", render_game_list())
        self.assertEqual(len(MATHGAME_CHOICES), len(GAME_SPECS) + 1)


class MathGamesDiscordCogTests(unittest.IsolatedAsyncioTestCase):
    async def test_prefix_commands_and_view_components(self) -> None:
        cog = MathGames(rng=random.Random(7))
        channel_id = CAPYSLOP_ONLY
        ctx = make_ctx(content="?mathgame forge")
        ctx.channel.id = channel_id
        ctx.author.id = 99
        ctx.author.display_name = "Alice"
        ctx.send = AsyncMock(return_value=MagicMock(id=777, edit=AsyncMock()))

        # Start a Topology Forge round
        await cog.handle_command(ctx, args="forge")
        self.assertIn(channel_id, cog.rounds)
        rnd = cog.rounds[channel_id]
        self.assertEqual(rnd.game, "forge")

        # Validate Discord View limits while open
        view = MathGameView(cog, channel_id, rnd)
        buttons = [i for i in view.children if isinstance(i, discord.ui.Button)]
        selects = [i for i in view.children if isinstance(i, discord.ui.Select)]
        self.assertGreaterEqual(len(buttons), 5)  # 4 MCQ + Reveal (+ probes)
        self.assertEqual(len(selects), 1)
        for btn in buttons:
            self.assertLessEqual(len(btn.label or ""), 80)
        for opt in selects[0].options:
            self.assertLessEqual(len(opt.label), 100)
            self.assertLessEqual(len(opt.description or ""), 100)

        # Answer via command
        await cog.handle_command(ctx, args=rnd.correct_key.lower())
        self.assertTrue(rnd.over)
        self.assertEqual(rnd.winner_name, "Alice")

        # Visual game attaches PNG file
        await cog.handle_command(ctx, args="tail")
        self.assertEqual(cog.rounds[channel_id].game, "tail")
        _, kwargs = ctx.send.call_args
        self.assertIsInstance(kwargs.get("file"), discord.File)

        # Reveal works cleanly
        await cog.handle_command(ctx, args="reveal")
        self.assertTrue(cog.rounds[channel_id].over)
        self.assertTrue(cog.rounds[channel_id].revealed)

        # Reveal when already over sends recovery hint
        reveal_round(cog.rounds[channel_id])
        await cog.handle_command(ctx, args="reveal")
        last_text = ctx.send.call_args.args[0]
        self.assertIn("?mathgame", last_text)

        # List command
        await cog.handle_command(ctx, args="list")
        self.assertIn("Counterexample Repair", ctx.send.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
