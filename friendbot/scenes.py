from dataclasses import dataclass

import discord

SCENE_WINDOW = 24 * 60 * 60
SCENE_LIMIT = 1
MAX_GIFT_TEXT = 100
SCENE_TEXT_MAX = 100
SCENE_FALLBACK = "Capy seats both gifts at a very formal picnic."


@dataclass(frozen=True)
class SceneGift:
    id: int
    user: int
    text: str
    at: int


@dataclass(frozen=True)
class Scene:
    id: int
    first: SceneGift
    second: SceneGift
    story: str = ""


@dataclass(frozen=True)
class Remix:
    gift: SceneGift
    story: str = ""


def scene_context(scene: Scene) -> str:
    facts = [scene.first.text, scene.second.text]
    if scene.story:
        facts.append(scene.story)
    context = "; ".join(facts)
    assert scene.first.text in context, "first gift is context"
    assert scene.second.text in context, "second gift is context"
    return context


def can_pair(first: SceneGift | None, second: SceneGift) -> bool:
    assert SCENE_WINDOW > 0, "scene window is positive"
    if first is None or first.user == second.user:
        return False
    elapsed = second.at - first.at
    assert elapsed == second.at - first.at, "elapsed time follows gift order"
    return 0 <= elapsed <= SCENE_WINDOW


def gift_text(text: str) -> str:
    text = " ".join(text.split())[:MAX_GIFT_TEXT]
    safe = discord.utils.escape_markdown(discord.utils.escape_mentions(text))
    assert "\n" not in safe, "gifts are on one line"
    assert len(safe) >= len(text), "escaping preserves text"
    return safe


def scene_text(scene: Scene) -> str:
    first, second = scene.first, scene.second
    text = (
        f'#{scene.id}: <@{first.user}> gave "{gift_text(first.text)}". '
        f'<@{second.user}> added "{gift_text(second.text)}". '
        f"{gift_text(scene.story) if scene.story else SCENE_FALLBACK}"
    )
    assert scene.id > 0, "scene has a stable id"
    assert first.user != second.user, "a scene has two contributors"
    return text


def remix_text(remix: Remix) -> str:
    gift = remix.gift
    text = f'↳ <@{gift.user}> added "{gift_text(gift.text)}" from this scene.'
    if remix.story:
        text += " " + gift_text(remix.story)
    assert gift.id > 0, "remix gift has an id"
    assert bool(text), "remix line is not empty"
    return text
