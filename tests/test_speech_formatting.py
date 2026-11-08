import pytest

from friendbot.speech import (
    Clip,
    Part,
    speech_parts,
    speech_text,
    voice_payload,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "*sinks into the hot spring.* **hello** <@7>.",
            "sinks into the hot spring. hello Sam.",
        ),
        ("use `?givecapy` at https://example.com.", "use at"),
        ("```python\nprint('hello')\n```", ""),
        ("`unfinished code", ""),
        ("``use `code` here`` capy floats.", "capy floats."),
        ("[the spring](https://example.com) ~~is~~ warm", "the spring is warm"),
        ("<@!7> <@&8> <#9> <:capy:10>", "Sam friends capyslop-only capy"),
        ("***", ""),
    ],
)
def test_sanitization_preserves_actions_not_markup(text: str, expected: str) -> None:
    assert (
        speech_text(text, {"7": "Sam", "8": "friends", "9": "capyslop-only"})
        == expected
    )


def test_invalid_native_metadata_is_rejected_before_upload() -> None:
    with pytest.raises(ValueError, match="metadata"):
        _ = voice_payload(Clip(b"", 0, b""), 7)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "*stares at the orange.* the orange has hired a lawyer. *looks away.*",
            (
                Part(narrator=True, text="stares at the orange."),
                Part(narrator=False, text="the orange has hired a lawyer."),
                Part(narrator=True, text="looks away."),
            ),
        ),
        (
            "yes, the water is always warm. *sinks deeper into the hot spring*",
            (
                Part(narrator=False, text="yes, the water is always warm."),
                Part(narrator=True, text="sinks deeper into the hot spring"),
            ),
        ),
        (
            "**warm water.** `*not an action*`",
            (Part(narrator=False, text="warm water."),),
        ),
        ("```*not speech*```", ()),
    ],
)
def test_captain_requested_narrator_actions_keep_their_order(
    text: str,
    expected: tuple[Part, ...],
) -> None:
    assert speech_parts(text, {}) == expected
