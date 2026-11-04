from friendbot.court import (
    JUDGE_PROMPT,
    cut_explanation,
    fallback_judgement,
    is_one_sentence,
    parse_judgement,
)
from friendbot.messages import FALLBACK_TEXT


def test_judge_prompt_leans_guilty() -> None:
    assert "Presume that the defendant is guilty" in JUDGE_PROMPT
    assert "missing defence means GUILTY" in JUDGE_PROMPT
    assert "NOT GUILTY only when the defence is strong" in JUDGE_PROMPT
    assert "at most 2 short sentences" in JUDGE_PROMPT


def test_parse_each_verdict() -> None:
    for verdict in ("NOT GUILTY", "GUILTY", "GUILTY DEATH PENALTY"):
        parsed = parse_judgement(f"VERDICT: {verdict}\nEXPLANATION: Because.")
        assert parsed is not None
        assert parsed.verdict == verdict
        assert parsed.explanation == "Because."


def test_parse_tolerates_case_think_and_markup() -> None:
    text = (
        "<think>hmm\nVERDICT: GUILTY</think>\n"
        "**Verdict:** not guilty\nExplanation: Fine."
    )
    parsed = parse_judgement(text)
    assert parsed is not None
    assert parsed.verdict == "NOT GUILTY"


def test_parse_rejects_bad_output() -> None:
    assert parse_judgement("I think he is guilty.") is None
    assert parse_judgement("VERDICT: MAYBE\nEXPLANATION: x.") is None
    assert parse_judgement("VERDICT: GUILTY") is None
    assert parse_judgement("VERDICT: GUILTY and more\nEXPLANATION: x.") is None


def test_explanation_cut_to_two_sentences() -> None:
    parsed = parse_judgement("VERDICT: GUILTY\nEXPLANATION: One. Two! Three? Four.")
    assert parsed is not None
    assert parsed.explanation == "One. Two!"
    assert cut_explanation("A\n\nb. C.") == "A b. C."


def test_fallback() -> None:
    fallback = fallback_judgement()
    assert fallback.verdict == "GUILTY"
    assert fallback.explanation == FALLBACK_TEXT


def test_one_sentence_defence() -> None:
    assert is_one_sentence("I was asleep.")
    assert is_one_sentence("No full stop here")
    assert not is_one_sentence("I was asleep. Really.")
    assert not is_one_sentence("   ")
    assert not is_one_sentence("x" * 301)
