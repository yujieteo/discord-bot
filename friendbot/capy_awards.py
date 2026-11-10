from dataclasses import dataclass
from typing import TYPE_CHECKING

from friendbot import messages
from friendbot.caprules import (
    COMBO_MULTIPLIERS,
    FAINT_SECONDS,
    Combo,
    gift_xp,
    level,
    level_name,
    max_hp,
)
from friendbot.capy_context import CapyContext
from friendbot.capy_judgement import pick_wish
from friendbot.capy_types import GiftJudgement, GiftResult
from friendbot.scenes import SceneGift, scene_text
from friendbot.storage import CapyEvent, CapyState

if TYPE_CHECKING:
    from friendbot.continuity import ProjectEvent


@dataclass(frozen=True)
class GiftAward:
    event: CapyEvent
    judgement: GiftJudgement
    state: CapyState
    combo: Combo
    now: int
    hp: int
    fainted: bool


def award_lines(
    capy: CapyContext, guild: int, award: GiftAward, new_wish: str | None
) -> list[str]:
    xp = gift_xp(award.judgement.score)
    after = level(award.state.xp + xp)
    change = award.event.hp
    lines = [
        messages.gift_result(
            award.judgement.reaction, change, award.hp, max_hp(after), xp
        )
    ]
    if award.combo.step and change > 0:
        shout = messages.COMBO_SHOUTS[award.combo.step - 1]
        lines.append(messages.combo_line(shout, COMBO_MULTIPLIERS[award.combo.step]))
    if award.judgement.wish:
        new_wish = new_wish or pick_wish(capy.rng, award.state.wish)
        capy.store.capy_set_wish(guild, new_wish)
        lines.append(messages.wish_granted(new_wish))
    if after > award.state.level:
        lines.append(messages.level_up(after, level_name(after)))
    return lines


def finish_gift(
    capy: CapyContext,
    guild: int,
    award: GiftAward,
    previous: SceneGift | None,
    new_wish: str | None,
) -> GiftResult:
    lines = award_lines(capy, guild, award, new_wish)
    scene = None if award.fainted else capy.record_scene(guild, previous)
    user = award.event.user_id
    if award.fainted:
        kills = capy.store.capy_kills_for(user, guild)
        lines.append(messages.capy_faint(f"<@{user}>", kills, FAINT_SECONDS))
    elif scene is not None:
        lines.append(scene_text(scene))
    events: list[ProjectEvent] = ["gift"]
    if award.judgement.wish:
        events.append("wish")
    if scene is not None:
        events.append("museum")
    lines.extend(capy.advance_projects(guild, user, events, award.now))
    result = GiftResult(
        ["\n".join(lines)], award.event.hp, fainted=award.fainted, scene=scene
    )
    assert len(result.frames) == 1, "a gift gives one frame"
    assert result.applied, "an applied gift is marked applied"
    return result
