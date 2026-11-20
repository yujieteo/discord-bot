"""Run with python -m unittest discover -s tests."""
import unittest

from friendbot.art_gallery import STYLES, split_style
from friendbot.art_text import MAX_WORDS, SOLVED, clean_words, split_words

TITLE = "abcdefghijklmnopqrstuvwxyz abcdefghijklmnopqrstuvwxyz abcdef"


class ArtWordsTest(unittest.TestCase):
    def test_showing_the_maze_solution_preserves_the_original_title(self) -> None:
        self.assertEqual(len(TITLE), MAX_WORDS)
        plain = split_words(TITLE, (SOLVED,))
        solved = split_words(f"{SOLVED} {TITLE}", (SOLVED,))
        self.assertEqual(plain, (None, TITLE))
        self.assertEqual(solved, (SOLVED, plain[1]))

    def test_switching_art_styles_preserves_the_original_title(self) -> None:
        _, original = split_style(TITLE)
        for style in STYLES:
            with self.subTest(style=style):
                self.assertEqual(split_style(f"{style} {original}"), (style, TITLE))

    def test_title_limit_still_applies_after_the_prefix(self) -> None:
        self.assertEqual(split_words(f" SOLVED   {TITLE.upper()}extra ", (SOLVED,)), (SOLVED, TITLE))
        self.assertEqual(split_style(f"quilt {TITLE}extra"), ("quilt", TITLE))
        self.assertEqual(clean_words(f"  {TITLE.upper()}extra  "), TITLE)

    def test_prefix_requires_a_complete_recognized_word(self) -> None:
        self.assertEqual(split_words("solvedish garden", (SOLVED,)), (None, "solvedish garden"))
        self.assertEqual(split_style("quilted garden"), (None, "quilted garden"))
        self.assertEqual(split_style("  QUILT  "), ("quilt", ""))
