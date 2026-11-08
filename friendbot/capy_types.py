from dataclasses import dataclass

from discord.ext import commands

from friendbot import menus, ui
from friendbot.scenes import (
    Scene,
    SceneGift,
)
from friendbot.storage import CapyEvent

MAX_GIFT = 100
GIFT_TOKENS = 200
TOP_FEEDERS = 5
TOP_KILLERS = 5
MUSEUM_SIZE = 10
RECENT_EVENTS = 3
HUNGRY_HP = 40
BEG_MINUTES = 5
DREAM_FRAME_SECONDS = 1.0
MAX_GAME_ANSWERS = 10
DREAM_MUSEUM = 3


@dataclass(frozen=True)
class GiftJudgement:
    score: int
    food: bool
    wish: bool
    reaction: str


@dataclass(frozen=True)
class GiftResult:
    frames: list[str]
    change: int = 0
    fainted: bool = False
    applied: bool = True
    scene: Scene | None = None
    remix: tuple[Scene, SceneGift] | None = None


@dataclass(frozen=True)
class Snapshot:
    hp: int
    max_hp: int
    wish: str
    mood: str
    level: int
    xp: int
    name: str
    wake: int | None
    best: CapyEvent | None
    worst: CapyEvent | None


def gift_actions(result: GiftResult) -> list[ui.Action]:
    actions = [menus.GIVE, menus.WANTS, menus.MUSEUM]
    assert actions[0] == menus.GIVE, "give is the first action"
    assert menus.MUSEUM in actions, "normal gifts offer the museum"
    if not result.applied or result.fainted:
        return [menus.GIVE]
    if result.scene is not None:
        actions.insert(1, menus.remix_scene(result.scene.id))
    return actions


def guild_id(ctx: commands.Context[commands.Bot]) -> int:
    assert MAX_GIFT > 0, "gift limit must be positive"
    assert GIFT_TOKENS > 0, "gift token budget must be positive"
    if ctx.guild is None:
        raise commands.NoPrivateMessage
    return ctx.guild.id
