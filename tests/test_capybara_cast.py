import asyncio
from typing import Any, cast

import pytest

from friendbot.imagegen import MAX_PROMPT, SKILL, STYLE, Draw, request_for
from friendbot.lint import lint_text
from friendbot.personas import (
    DEFAULT_PERSONA,
    PERSONAS,
    drawing_text,
    persona_choices,
    persona_of,
    requested_persona,
)
from tests.test_imagegen import PNG, FakeContext, FakePainter, as_ctx


@pytest.mark.parametrize(
    ("text", "persona", "body"),
    [
        ("Grandpa, draw a duck", DEFAULT_PERSONA, "draw a duck"),
        ("grandpa capy: tell me a story", DEFAULT_PERSONA, "tell me a story"),
        ("Hey Pip, explain gears", "young_male", "explain gears"),
        ("Mabel, draw a shell", "young_female", "draw a shell"),
        ("Pebble: hello!", "baby", "hello!"),
        ("draw a duck, karen", "karen", "draw a duck"),
        ("Please draw a duck, Karen!", "karen", "Please draw a duck"),
        ("switch to Pip", "young_male", ""),
        ("Please switch to Mabel: draw a stone", "young_female", "draw a stone"),
        ("can I talk to Pebble?", "baby", ""),
        ("can Karen answer?", "karen", ""),
        ("I want the old man capybara", DEFAULT_PERSONA, ""),
        ("baby capy, hello", "baby", "hello"),
        ("young female capybara, hello", "young_female", "hello"),
        ("switch to the young inventor", "young_male", ""),
        ("collector capy, draw a duck", "young_female", "draw a duck"),
        ("could I speak to the baby capy?", "baby", ""),
        ("I would like to talk to Grandpa please.", DEFAULT_PERSONA, ""),
        ("ask Karen to draw a duck", "karen", "draw a duck"),
        ("Pip, tell me about Karen", "young_male", "tell me about Karen"),
        ("Pip, draw Mabel", "young_male", "draw Mabel"),
        ("Pip, I don't understand this", "young_male", "I don't understand this"),
        ("Karen, can you help?", "karen", "can you help?"),
        ("Karen, draw a duck, Karen", "karen", "draw a duck"),
    ],
)
def test_explicit_persona_requests_preserve_the_message(
    text: str, persona: str, body: str
) -> None:
    assert requested_persona(text) == persona
    assert drawing_text(text) == body


@pytest.mark.parametrize(
    "text",
    [
        "grandpa",
        "baby",
        "my grandpa is tired",
        "my baby likes ducks",
        "draw a baby",
        "draw my grandpa",
        "draw a picture of Karen",
        "draw my friend, Karen",
        "draw a portrait of my boss, Karen",
        "Karen, who works with me, likes oranges",
        "tell me about my colleague, Mabel",
        "what is Pip's phone number?",
        "Karen's address is private",
        "my friend asked for Karen",
        "I met my friend, Karen",
        "Karen, my colleague, likes capybaras",
        "Karen, is a nice person",
        "Karen: said she would draw a duck",
        "Pip, would draw this differently",
        "do not switch to Karen",
        "don't choose Pip",
        "I do not want Mabel",
        "not Grandpa, draw a duck",
        "if Karen answered, what would she say?",
        "could Karen draw a duck?",
        "what if I asked Pip to draw?",
        "I want Karen or Pip",
        "Pip and Mabel, draw a duck",
        "Pip, Mabel, draw a duck",
        "Pip, or Mabel, draw a duck",
        "Pip, draw a duck, Karen",
        "draw a duck, Pip, Karen",
        "draw a duck, Karen, Pip",
        "draw a duck, Karen or Pip",
        "draw a duck, not Karen",
        "switch to Karen, not Pip",
        '"Karen, draw a duck"',
        "`Pip, draw a duck`",
        "my friend said 'Mabel, draw a duck'",
        "Pip, 'draw a duck'",
        "a" * 4001 + ", Karen",
    ],
)
def test_mentions_negation_quotes_and_ambiguity_do_not_select(text: str) -> None:
    assert requested_persona(text) is None
    assert drawing_text(text) == text


@pytest.mark.parametrize("name", ["Grandpa", "Pip", "Mabel", "Pebble", "Karen"])
def test_address_removal_allows_drawing_skill_matching(name: str) -> None:
    match = SKILL.match(drawing_text(f"{name}, please draw a duck"))
    assert match is not None
    assert match["text"] == "a duck"


def test_cast_has_named_roles_distinct_styles_and_compatible_keys() -> None:
    assert set(PERSONAS) == {"old_man", "young_male", "young_female", "baby", "karen"}
    assert len({persona.label for persona in PERSONAS.values()}) == 5
    assert len({persona.style for persona in PERSONAS.values()}) == 5
    assert len({persona.drawing for persona in PERSONAS.values()}) == 5
    assert all(persona.label in persona_choices() for persona in PERSONAS.values())
    assert persona_of("unknown") == persona_of(DEFAULT_PERSONA)


def test_character_goals_and_safety_are_specific() -> None:
    assert "treasure the odd gifts" in persona_of(DEFAULT_PERSONA).style
    assert "inventor" in persona_of("young_male").style
    assert "collector" in persona_of("young_female").style
    assert "cannot speak words" in persona_of("baby").style
    assert "standards inspector" in persona_of("karen").style
    assert "not the person asking for help" in persona_of("karen").note


def test_every_character_changes_the_actual_image_prompt() -> None:
    prompts = {request_for("a duck", key) for key in PERSONAS}
    assert len(prompts) == 5
    assert all(prompt.startswith("a duck, ") for prompt in prompts)
    assert request_for("a duck") == f"a duck, {STYLE}"
    assert request_for("a duck", "unknown") == request_for("a duck", DEFAULT_PERSONA)


@pytest.mark.parametrize("persona", PERSONAS)
def test_persona_prompt_truncates_only_the_user_subject(persona: str) -> None:
    style = persona_of(persona).drawing
    prompt = request_for("x" * 5000, persona)
    assert prompt == f"{'x' * MAX_PROMPT}, {style}"
    assert prompt.endswith(style)


@pytest.mark.parametrize("persona", PERSONAS)
def test_selected_artist_reaches_painter_and_labels_image(persona: str) -> None:
    painter = FakePainter()
    ctx = FakeContext()
    sent = asyncio.run(Draw(painter).skill(as_ctx(ctx), "a duck", persona))
    assert sent is not None
    assert painter.prompts == [request_for("a duck", persona)]
    assert ctx.sent == [f"-# {persona_of(persona).label} · drawing"]
    assert ctx.files == [PNG]


@pytest.mark.parametrize("persona", PERSONAS)
def test_persona_does_not_bypass_drawing_filter(persona: str) -> None:
    painter = FakePainter()
    ctx = FakeContext()
    sent = asyncio.run(Draw(painter).skill(as_ctx(ctx), "naked capy", persona))
    assert sent is not None
    assert painter.prompts == []
    assert ctx.files == []


@pytest.mark.parametrize(
    ("text", "persona", "subject"),
    [
        ("a duck", DEFAULT_PERSONA, "a duck"),
        ("Pip, a duck", "young_male", "a duck"),
        ("a duck, Mabel", "young_female", "a duck"),
        ("Karen, draw a duck", "karen", "a duck"),
        ("Grandpa, a duck", DEFAULT_PERSONA, "a duck"),
        ("a picture of Karen", DEFAULT_PERSONA, "a picture of Karen"),
        ("my friend, Karen", DEFAULT_PERSONA, "my friend, Karen"),
        ("Pip, a duck, Karen", DEFAULT_PERSONA, "Pip, a duck, Karen"),
        ("a duck, Pip, Karen", DEFAULT_PERSONA, "a duck, Pip, Karen"),
        ("not Pip, a duck, Karen", DEFAULT_PERSONA, "not Pip, a duck, Karen"),
    ],
)
def test_draw_command_resolves_only_requested_artists(
    text: str, persona: str, subject: str
) -> None:
    painter = FakePainter()
    ctx = FakeContext()
    cog = Draw(painter)
    asyncio.run(cast("Any", Draw.draw.callback)(cog, as_ctx(ctx), text=text))
    assert painter.prompts == [request_for(subject, persona)]
    assert ctx.sent == [f"-# {persona_of(persona).label} · drawing"]


@pytest.mark.parametrize("persona", PERSONAS)
def test_self_portraits_include_selected_capybaras_visible_features(
    persona: str,
) -> None:
    chosen = persona_of(persona)
    prompt = request_for("yourself in the hot spring", persona)
    assert chosen.appearance in prompt
    assert chosen.drawing in prompt
    assert chosen.appearance not in request_for("a duck", persona)


def test_cast_menu_passes_the_real_discord_text_linter() -> None:
    report = asyncio.run(lint_text(persona_choices()))
    assert report is not None
    assert not report.errors
