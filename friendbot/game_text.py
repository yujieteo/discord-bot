from friendbot.message_text import plural

CUPS_WIN = "🥤 The orange! Capy claps very slowly."
CUPS_UNKNOWN = "🥤 That is not a cup. Capy keeps the orange."
HIGHLOW_UNKNOWN = "🃏 That is not `higher` or `lower`. Capy keeps the cards."
DUCKS = "🦆"
DECOYS = ("🐸", "🐢", "🐟", "🐥", "🦢")


def cups_start(cups: int, seconds: int) -> str:
    text = (
        f"🥤 Capy hides the orange under one of {cups} cups. "
        f"Type a number from 1 to {cups} in {plural(seconds, 'second')}."
    )
    assert text.startswith("🥤"), "cups_start starts with its mark"
    assert text.endswith(("second.", "seconds.")), "cups_start ends with the time"
    return text


def cups_loss(cup: int) -> str:
    text = f"🥤 Empty. The orange was under cup **{cup}**."
    assert text.startswith("🥤"), "cups_loss starts with its mark"
    assert str(cup) in text, "cups_loss shows the cup"
    return text


def highlow_start(card: int, high: int, seconds: int) -> str:
    text = (
        f"🃏 Capy draws a **{card}** from 1 to {high}. Is the next card "
        f"`higher` or `lower`? You have {plural(seconds, 'second')}."
    )
    assert text.startswith("🃏"), "highlow_start starts with its mark"
    assert text.endswith(("second.", "seconds.")), "highlow_start ends with the time"
    return text


def highlow_end(card: int, *, won: bool) -> str:
    end = "Correct! Capy saw it coming." if won else "Wrong. Capy shrugs slowly."
    text = f"🃏 The next card is **{card}**. {end}"
    assert text.startswith("🃏"), "highlow_end starts with its mark"
    assert str(card) in text, "highlow_end shows the card"
    return text


def count_start(row: str, seconds: int) -> str:
    text = f"🦆 Count the ducks in {plural(seconds, 'second')}. Type the number.\n{row}"
    assert text.startswith("🦆"), "count_start starts with its mark"
    assert text.endswith(row), "count_start ends with the row"
    return text


def count_end(ducks: int, *, won: bool) -> str:
    text = (
        f"🦆 Correct! {plural(ducks, 'duck')}. Capy knows each one by name."
        if won
        else f"🦆 Wrong. Capy counts **{plural(ducks, 'duck')}**."
    )
    assert text.startswith("🦆"), "count_end starts with its mark"
    assert str(ducks) in text, "count_end shows the count"
    return text
