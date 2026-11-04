def gift_news(name: str, gift: str, change: int, *, fainted: bool) -> str:
    text = f'{name} gave capy "{gift}" ({change:+d} HP).'
    if fainted:
        text += f" The gift made capy faint. {name} is the killer."
    return text


def duel_news(winner: str, loser: str) -> str:
    return f"{winner} won a duel against {loser}."


def verdict_news(name: str, verdict: str, claim: str) -> str:
    return f'The court gave {name} the verdict {verdict} for "{claim}".'
