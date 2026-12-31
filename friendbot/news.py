def gift_news(name: str, gift: str, change: int, *, fainted: bool) -> str:
    text = f'{name} gave capy "{gift}" ({change:+d} HP).'
    if fainted:
        text += f" The gift made capy faint. {name} is the killer."
    return text
