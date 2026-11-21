import unittest

from friendbot.art_gallery import STYLES, split_style
from friendbot.art_text import MAX_WORDS, SOLVED, clean_words, split_words

TITLE = "abcdefghijklmnopqrstuvwxyz abcdefghijklmnopqrstuvwxyz abcdef"


class ArtWordsTest(unittest.TestCase):
    def test_showing_the_maze_solution_preserves_the_original_title(self) -> None:
        assert len(TITLE) == MAX_WORDS
        plain = split_words(TITLE, (SOLVED,))
        solved = split_words(f"{SOLVED} {TITLE}", (SOLVED,))
        assert plain == (None, TITLE)
        assert solved == (SOLVED, plain[1])

    def test_switching_art_styles_preserves_the_original_title(self) -> None:
        _, original = split_style(TITLE)
        for style in STYLES:
            with self.subTest(style=style):
                assert split_style(f"{style} {original}") == (style, TITLE)

    def test_title_limit_still_applies_after_the_prefix(self) -> None:
        long_solved = f" SOLVED   {TITLE.upper()}extra "
        assert split_words(long_solved, (SOLVED,)) == (SOLVED, TITLE)
        assert split_style(f"quilt {TITLE}extra") == ("quilt", TITLE)
        assert clean_words(f"  {TITLE.upper()}extra  ") == TITLE

    def test_prefix_requires_a_complete_recognized_word(self) -> None:
        assert split_words("solvedish garden", (SOLVED,)) == (None, "solvedish garden")
        assert split_style("quilted garden") == (None, "quilted garden")
        assert split_style("  QUILT  ") == ("quilt", "")
