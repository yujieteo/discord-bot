from friendbot.discord_md import to_discord


def test_discord_syntax_is_kept() -> None:
    text = "**b** *i* __u__ ~~s~~ ||x|| `c`\n> quote\n- item\n1. one\n## Head\n-# small"
    assert to_discord(text) == text


def test_table_becomes_list() -> None:
    table = "| Name | Age |\n| --- | :-: |\n| Sam | 5 |\n| Bo | 7 |"
    assert to_discord(f"Intro\n{table}\nEnd") == (
        "Intro\n- Name: Sam, Age: 5\n- Name: Bo, Age: 7\nEnd"
    )


def test_html_images_rules_and_footnotes_are_removed() -> None:
    text = (
        "Hi <b>there</b><br/>\n---\n![cat](http://x.y/c.png) ![](http://x.y/d.png)\n"
        "Fact[^1]\n[^1]: note\n***"
    )
    assert (
        to_discord(text) == "Hi there\n[cat](http://x.y/c.png) http://x.y/d.png\nFact"
    )


def test_mentions_and_code_blocks_are_untouched() -> None:
    text = "<@123> <#4> <:cap:5> <t:99>\n```\n<b>x</b>\n---\n| a | b |\n```"
    assert to_discord(text) == text
