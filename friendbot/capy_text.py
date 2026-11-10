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
from friendbot.court import split_sentences
from friendbot.storage import CapyEvent, CapyState, Store


def snapshot(store: Store, guild: int, now: int) -> Snapshot:
    state = store.capy_state(guild, now)
    recent = [e.hp for e in store.capy_recent(guild, RECENT_EVENTS)]
    assert len(recent) <= RECENT_EVENTS, "recent events are capped"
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
    minutes = max(1, -(-(wake - now) // 60))
    assert minutes >= 1, "at least one minute is shown"
    assert wake - now <= minutes * 60, "minutes cover the wait"
    return minutes


def summary(snap: Snapshot) -> str:
    line = messages.capy_line(snap.name, snap.level, snap.hp, snap.max_hp, snap.mood)
    assert bool(line), "summary must not be empty"
    return line


def xp_text(xp: int, number: int) -> str:
    need = next_level_xp(number)
    if need is None:
        return messages.xp_max(xp)
    text = messages.xp_line(xp, need - xp, number + 1)
    assert bool(text), "xp text must not be empty"
    return text


def asleep_text(state: CapyState, now: int) -> str | None:
    if state.wake is None:
        return None
    text = messages.capy_asleep(minutes_left(state.wake, now))
    assert bool(text), "asleep text must not be empty"
    return text


def dream_parts(text: str) -> list[str]:
    parts = split_sentences(text)
    if len(parts) > 1:
        return parts
    words = text.split()
    half = len(words) // 2
    if not half:
        return [text]
    return [" ".join(words[:half]), " ".join(words[half:])]


def dream_frames(minutes: int, text: str) -> list[str]:
    parts = dream_parts(text)
    frames = [messages.dream_reply(minutes, messages.DREAM_START)]
    for count in range(1, len(parts) + 1):
        shown = " ".join(parts[:count])
        if count < len(parts):
            shown += messages.DREAM_MORE
        frames.append(messages.dream_reply(minutes, shown))
    assert len(frames) == len(parts) + 1, "one frame per part plus the start"
    return frames


def gift_text(event: CapyEvent | None) -> str:
    if event is None:
        return messages.NONE_YET
    text = messages.gift_item(f"<@{event.user_id}>", event.text, event.hp)
    assert bool(text), "gift text must not be empty"
    return text
