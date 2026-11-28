def gift_news(name: str, gift: str, change: int, *, fainted: bool) -> str:
    text = f'{name} gave capy "{gift}" ({change:+d} HP).'
    if fainted:
        text += f" The gift made capy faint. {name} is the killer."
    return text


def verdict_news(name: str, verdict: str, claim: str) -> str:
    return f'The court gave {name} the verdict {verdict} for "{claim}".'


def quip_news(name: str, prompt: str, answer: str) -> str:
    return (
        f'{name} won the quip game. The prompt was "{prompt}". '
        f'The answer was "{answer}".'
    )
