import unittest

from friendbot.discord_md import to_discord


class DiscordMdCharacterizationTests(unittest.TestCase):
    def test_strips_html_rules_footnotes_and_rewrites_images(self) -> None:
        raw = (
            "Hello <b>world</b>[^1]\n"
            "---\n"
            "See ![capy](https://example.org/c.png 'title') and ![](https://example.org/raw.png)\n"
            "***\n"
            "[^1]: footnote body\n"
        )
        expected = (
            "Hello world\n"
            "See [capy](https://example.org/c.png) and https://example.org/raw.png"
        )
        self.assertEqual(to_discord(raw), expected)

    def test_converts_tables_and_flushes_before_text_fences_and_eof(self) -> None:
        raw = (
            "| Name | Note |\n"
            "| --- | :---: |\n"
            "| <i>Ada</i>[^a] | ![pic](https://x.test/a.png) |\n"
            "| Ben |  |\n"
            "After table\n"
            "| K | V |\n"
            "|---|---|\n"
            "| 1 | 2 |\n"
            "```md\n"
            "| not | a table |\n"
            "---\n"
            "<b>kept</b> ![alt](https://x.test/b.png)[^2]\n"
            "```\n"
            "| End | Val |\n"
            "|-----|-----|\n"
            "| x   | y   |\n"
        )
        expected = (
            "- Name: Ada, Note: [pic](https://x.test/a.png)\n"
            "- Name: Ben\n"
            "After table\n"
            "- K: 1, V: 2\n"
            "```md\n"
            "| not | a table |\n"
            "---\n"
            "<b>kept</b> ![alt](https://x.test/b.png)[^2]\n"
            "```\n"
            "- End: x, Val: y"
        )
        self.assertEqual(to_discord(raw), expected)

    def test_tilde_code_fence_preserves_contents(self) -> None:
        raw = "~~~\n---\n[^1]: keep me\n~~~\n___\nDone"
        self.assertEqual(to_discord(raw), "~~~\n---\n[^1]: keep me\n~~~\nDone")


if __name__ == "__main__":
    unittest.main()
