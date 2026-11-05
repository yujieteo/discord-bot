def gift_news(name: str, gift: str, change: int, *, fainted: bool) -> str:
    text = f'{name} gave capy "{gift}" ({change:+d} HP).'
    assert text.startswith(name), "news starts with the giver"
    if fainted:
        text += f" The gift made capy faint. {name} is the killer."
    assert text.endswith((".", "killer.")), "news ends with a full stop"
    return text


def verdict_news(name: str, verdict: str, claim: str) -> str:
    text = f'The court gave {name} the verdict {verdict} for "{claim}".'
    assert text.startswith("The court"), "verdict news starts with the court"
    assert text.endswith('".'), "verdict news ends with the quoted claim"
    return text
