"""Computational-linguistics & Discord UI readability invariant tests.

Locks in zero-defect gates for:
- British English orthographic standardization across system & persona prose
- Inflectional morphology & singular/plural agreement across counts 0, 1, 2, 5
- Discord markdown hygiene (backticked commands, Unicode ellipses, balanced spans)
- Pragmatic clarity (human-readable ?help signatures, actionable error messages)
- Discord API hard length caps (modals <= 45, buttons <= 80, selects/slash <= 100)
- Mobile viewport scannability & zero orphan help pages
- Sociolinguistic register preservation (protecting Capyslop's deadpan voice)
"""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

from friendbot import (
    about,
    arcade_text,
    art_text,
    capy_messages,
    clips,
    hub,
    message_text,
    party_text,
    quip_text,
    social_messages,
    tabletop_text,
)
from scripts.bench_linguistics import (
    DISCORD_BUTTON_LIMIT,
    DISCORD_MODAL_LABEL_LIMIT,
    DISCORD_OPTION_LIMIT,
    DISCORD_PAGE_LIMIT,
    run_benchmark,
)


class LinguisticReadabilityOracleTests(unittest.TestCase):
    def test_zero_objective_linguistic_defects_and_persona_preservation(self) -> None:
        report = run_benchmark()
        details = "\n".join(
            f"  [{i.category}] {i.location}: {i.detail} ({i.sample!r})"
            for i in report.issues[:20]
        )
        total = report.counts.get("TOTAL_DEFECTS", 0)
        self.assertEqual(
            total,
            0,
            f"Found {total} linguistic defects:\n{details}",
        )
        # Scannability bounds
        self.assertGreaterEqual(report.scannability["imperative_summary_ratio"], 0.98)
        self.assertGreaterEqual(report.scannability["slash_imperative_ratio"], 0.98)
        self.assertLessEqual(report.scannability["summary_max_chars"], 95.0)
        self.assertLessEqual(report.scannability["help_max_line_chars"], 190.0)
        self.assertEqual(report.scannability["help_passive_constructions"], 0.0)
        self.assertGreaterEqual(report.scannability["help_flesch_reading_ease"], 75.0)
        # Persona register preservation (do NOT flatten Capyslop's deadpan voice)
        self.assertGreaterEqual(
            report.persona_fidelity["lowercase_cadence_ratio"], 0.95
        )
        self.assertGreaterEqual(
            report.persona_fidelity["signature_lexicon_ratio"], 0.80
        )
        self.assertLessEqual(report.persona_fidelity["mean_words_per_sentence"], 7.5)

    def test_english_inflectional_morphology_plural(self) -> None:
        cases = (
            (0, "second", "0 seconds"),
            (1, "second", "1 second"),
            (2, "second", "2 seconds"),
            (0, "try", "0 tries"),
            (1, "try", "1 try"),
            (2, "try", "2 tries"),
            (1, "day", "1 day"),
            (2, "day", "2 days"),
            (1, "match", "1 match"),
            (2, "match", "2 matches"),
            (1, "box", "1 box"),
            (2, "box", "2 boxes"),
            (1, "guess", "1 guess"),
            (2, "guess", "2 guesses"),
            (1, "wish", "1 wish"),
            (2, "wish", "2 wishes"),
            (1, "goose", "1 goose"),
            (2, "goose", "2 geese"),
            (2, "Goose", "2 Geese"),
            (1, "capy", "1 capy"),
            (2, "capy", "2 capys"),
            (1, "capy kill", "1 capy kill"),
            (2, "capy kill", "2 capy kills"),
        )
        for count, word, expected in cases:
            with self.subTest(count=count, word=word):
                self.assertEqual(message_text.plural(count, word), expected)

    def test_boundary_singular_agreement_across_templates(self) -> None:
        self.assertIn("1 try.", capy_messages.guess_start(10, 1))
        self.assertIn("2 tries.", capy_messages.guess_start(10, 2))
        self.assertIn("1 capy kill", capy_messages.killer_item(1, "Alex", 1))
        self.assertIn("2 capy kills", capy_messages.killer_item(1, "Alex", 2))
        self.assertIn("1 second.", social_messages.defence_text("Alex", "nope", 1))
        self.assertIn("1 goose hides", arcade_text.pond_text(["🟦"], 1))
        self.assertIn("2 geese hide", arcade_text.pond_text(["🟦"], 2))
        self.assertIn("1 step.", art_text.maze_text("soup", 1, solved=True))
        self.assertIn("1 flower ", art_text.flowers_text("Alex", "Alex", 1, "k"))
        self.assertIn("1 second.", quip_text.quip_open("Prompt:", 1))
        self.assertIn("1 second.", quip_text.quip_ballot("Prompt:", ["a"], 1))
        self.assertIn("1 day 1 hour", about.uptime_text(86400 + 3600))

    def test_discord_modal_and_hub_component_api_limits(self) -> None:
        # SaveClipModal previously exceeded Discord's 45-char TextInput label cap!
        modal = clips.SaveClipModal(MagicMock(), MagicMock())
        self.assertLessEqual(len(modal.title), DISCORD_MODAL_LABEL_LIMIT)
        for field in (modal.clip_name, modal.aliases_input, modal.overwrite_input):
            self.assertLessEqual(
                len(field.label),
                DISCORD_MODAL_LABEL_LIMIT,
                f"Modal label > {DISCORD_MODAL_LABEL_LIMIT}: {field.label!r}",
            )
            if field.placeholder:
                self.assertLessEqual(len(field.placeholder), DISCORD_OPTION_LIMIT)

        # Verify hub.menu_card stays strictly inside all Discord caps and UK dialect
        card = hub.menu_card(
            voice_label="Heart · warm female",
            filter_name="megaphone",
            super_allowed=True,
            super_on=True,
        )
        self.assertIn("Command Centre", card.pages[0])
        self.assertNotIn("Command Center", "\n".join(card.pages))
        for page in card.pages:
            self.assertLessEqual(len(page), DISCORD_PAGE_LIMIT)
        for row in card.page_actions:
            for act in row:
                self.assertLessEqual(len(act.label), DISCORD_BUTTON_LIMIT)
                for fld in act.fields:
                    self.assertLessEqual(len(fld.label), DISCORD_MODAL_LABEL_LIMIT)
                    self.assertLessEqual(len(fld.hint), DISCORD_OPTION_LIMIT)

    def test_controlled_ontology_and_titles(self) -> None:
        self.assertIn("Four in a Row", tabletop_text.four_text(("A", "B"), ["1️⃣"], "Go"))
        self.assertIn("Would You Rather", party_text.wyr_open(("a", "b"), 30))
        self.assertIn("Would You Rather", party_text.wyr_results(["A"], 0, "capy."))
        self.assertIn("Capyslop", message_text.ABOUT_HEAD)
        self.assertIn("`?help`", message_text.UNREADABLE)
        self.assertIn("`?help`", message_text.BAD_ARGUMENT)


if __name__ == "__main__":
    unittest.main()
