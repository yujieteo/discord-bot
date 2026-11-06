from tests.engagement_replay import replay

A_PROMPT = "Sometimes end by saying what you want next."
B_PROMPT = (
    "Only when it fits the conversation, occasionally suggest one existing "
    "command: ?play, ?givecapy, or ?draw. Never pressure them."
)


def test_replay_pins_the_engagement_requirements() -> None:
    expected = [
        {
            "case": "engaged_deep",
            "assignment": "A",
            "inherited_wording": "A",
            "prompt": A_PROMPT,
            "fading": False,
            "hook": False,
            "gap": 30,
        },
        {
            "case": "short_reply",
            "assignment": "B",
            "inherited_wording": "B",
            "prompt": B_PROMPT,
            "fading": True,
            "hook": True,
            "gap": 30,
        },
        {
            "case": "long_gap",
            "assignment": "B",
            "inherited_wording": "A",
            "prompt": A_PROMPT,
            "fading": True,
            "hook": True,
            "gap": 601,
        },
        {
            "case": "first_message",
            "assignment": "A",
            "inherited_wording": "A",
            "prompt": A_PROMPT,
            "fading": False,
            "hook": False,
            "gap": 0,
        },
        {"case": "previous_hook", "fading": True, "hook": False},
    ]
    assert replay() == expected
    assert replay() == replay()
