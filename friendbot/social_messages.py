from friendbot.message_text import (
    ABOUT_HEAD,
    DISCORD_LIMIT,
    MUSEUM_EMPTY,
)


def about_text(rows: list[tuple[str, str]], invite: str) -> str:
    lines = [ABOUT_HEAD, *(f"`{label:>10}:` {value}" for label, value in rows)]
    lines.append(f"-# [Invite me]({invite})")
    return "\n".join(lines)


def museum_item(rank: int, gift: str, giver: str, score: int, day: str) -> str:
    return f'{rank}. "{gift}" from {giver}: {score}/10, {day}'


def museum_board(items: list[str], size: int) -> str:
    lines = [
        f"## 🏛️ Capy museum: the {size} funniest gifts",
        *(items or [MUSEUM_EMPTY]),
    ]
    return "\n".join(lines)[:DISCORD_LIMIT]


def scene_board(items: list[str]) -> str:
    return "\n".join(["## 🎨 Shared scenes", *items, "-# Use Remix to add a gift."])
