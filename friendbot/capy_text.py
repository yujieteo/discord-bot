import re

from friendbot import messages
from friendbot.caprules import (
    level_name,
    max_hp,
    mood,
    next_level_xp,
)
from friendbot.capy_types import (
    RECENT_EVENTS,
    Snapshot,
)
from friendbot.discord_md import split_sentences
from friendbot.storage import CapyEvent, CapyState, Store

CJK_SENTENCE_ENDS = "\u3002\uff01\uff1f"
CJK_SENTENCE_SPLIT = re.compile(rf"(?<=[{CJK_SENTENCE_ENDS}])\s*")


def snapshot(store: Store, guild: int, now: int) -> Snapshot:
    state = store.capy_state(guild, now)
    recent = [e.hp for e in store.capy_recent(guild, RECENT_EVENTS)]
    number = state.level
    return Snapshot(
        hp=state.hp,
        max_hp=max_hp(number),
        wish=state.wish,
        mood=mood(state.hp, recent, number),
        level=number,
        xp=state.xp,
        name=level_name(number),
        wake=state.wake,
        best=store.capy_extreme_gift(guild, best=True),
        worst=store.capy_extreme_gift(guild, best=False),
    )


def minutes_left(wake: int, now: int) -> int:
    return max(1, -(-(wake - now) // 60))


def summary(snap: Snapshot) -> str:
    return messages.capy_line(snap.name, snap.level, snap.hp, snap.max_hp, snap.mood)


def xp_text(xp: int, number: int) -> str:
    need = next_level_xp(number)
    if need is None:
        return messages.xp_max(xp)
    return messages.xp_line(xp, need - xp, number + 1)


def asleep_text(state: CapyState, now: int) -> str | None:
    if state.wake is None:
        return None
    return messages.capy_asleep(minutes_left(state.wake, now))


def dream_parts(text: str) -> list[str]:
    parts = split_sentences(text)
    if len(parts) > 1:
        return parts
    cjk_parts = [p for p in CJK_SENTENCE_SPLIT.split(text.strip()) if p]
    if len(cjk_parts) > 1:
        return cjk_parts
    words = text.split()
    half = len(words) // 2
    if not half:
        return [text]
    return [" ".join(words[:half]), " ".join(words[half:])]


def _join_dream_parts(parts: list[str]) -> str:
    joined = ""
    for part in parts:
        if not joined:
            joined = part
        elif joined[-1] in CJK_SENTENCE_ENDS:
            joined += part
        else:
            joined += " " + part
    return joined


def dream_frames(minutes: int, text: str) -> list[str]:
    parts = dream_parts(text)
    frames = [messages.dream_reply(minutes, messages.DREAM_START)]
    for count in range(1, len(parts) + 1):
        shown = _join_dream_parts(parts[:count])
        if count < len(parts):
            shown += messages.DREAM_MORE
        frames.append(messages.dream_reply(minutes, shown))
    return frames


def gift_text(event: CapyEvent | None) -> str:
    if event is None:
        return messages.NONE_YET
    return messages.gift_item(f"<@{event.user_id}>", event.text, event.hp)
