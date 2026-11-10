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


def quip_news(name: str, prompt: str, answer: str) -> str:
    text = (
        f'{name} won the quip game. The prompt was "{prompt}". '
        f'The answer was "{answer}".'
    )
    assert text.startswith(name), "quip news starts with the winner"
    assert text.endswith('".'), "quip news ends with the quoted answer"
    return text
