from friendbot import messages
from friendbot.caprules import (
    MAX_SCORE,
    level_name,
    max_hp,
    mood,
    next_level_xp,
    scale,
)
from friendbot.capy_types import (
    BEG_MINUTES,
    DREAM_FRAME_SECONDS,
    DREAM_MUSEUM,
    HUNGRY_HP,
    MUSEUM_SIZE,
    RECENT_EVENTS,
    Snapshot,
)
from friendbot.court import split_sentences
from friendbot.storage import CapyEvent, CapyState, Friend, Store


def snapshot(store: Store, guild: int, now: int) -> Snapshot:
    state = store.capy_state(guild, now)
    recent = [e.hp for e in store.capy_recent(guild, RECENT_EVENTS)]
    assert RECENT_EVENTS > 0, "recent window must be positive"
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
    assert MAX_SCORE > 0, "max score must be positive"
    return line


def friend_lines(friend: Friend) -> list[str]:
    lines: list[str] = []
    if friend.gifts:
        gifts = "; ".join(f'"{g}"' for g in friend.gifts)
        lines.append(f"The friend talking to you last gave you: {gifts}.")
    if friend.favourite:
        lines.append(f'Their gift you liked most: "{friend.favourite}".')
    if friend.faints:
        lines.append(f"They have made you faint {friend.faints} times.")
    assert len(lines) <= len(("gifts", "favourite", "faints")), "capped lines"
    assert all(lines), "friend lines are not empty"
    return lines


def status_prompt(snap: Snapshot, friend: Friend | None = None) -> str:
    lines = [
        f"Your status now: you are {snap.name}, level {snap.level}.",
        f"You have {snap.hp} of {snap.max_hp} HP. Your mood is {snap.mood}.",
        f"Your current wish is {snap.wish}.",
    ]
    if snap.wake is not None:
        lines.append("You fainted and you are asleep.")
    elif snap.hp < scale(HUNGRY_HP, snap.level):
        lines.append("You are very hungry and weak.")
    if snap.best:
        lines.append(f'Your favourite gift so far: "{snap.best.text}".')
    if snap.worst and snap.worst != snap.best:
        lines.append(f'Your worst gift so far: "{snap.worst.text}".')
    if friend is not None:
        lines.extend(friend_lines(friend))
    assert len(lines) > 1, "status has its base lines"
    assert HUNGRY_HP > 0, "hungry hp must be positive"
    return "\n".join(lines)


def xp_text(xp: int, number: int) -> str:
    assert MAX_SCORE > 0, "max score must be positive"
    need = next_level_xp(number)
    if need is None:
        return messages.xp_max(xp)
    text = messages.xp_line(xp, need - xp, number + 1)
    assert bool(text), "xp text must not be empty"
    return text


def asleep_text(state: CapyState, now: int) -> str | None:
    assert BEG_MINUTES > 0, "beg interval must be positive"
    if state.wake is None:
        return None
    text = messages.capy_asleep(minutes_left(state.wake, now))
    assert bool(text), "asleep text must not be empty"
    return text


def dream_parts(text: str) -> list[str]:
    assert DREAM_MUSEUM > 0, "dream museum picks must be positive"
    assert DREAM_FRAME_SECONDS > 0, "dream frame delay must be positive"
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
    assert DREAM_FRAME_SECONDS > 0, "dream frame delay must be positive"
    return frames


def gift_text(event: CapyEvent | None) -> str:
    assert MUSEUM_SIZE > 0, "museum size must be positive"
    if event is None:
        return messages.NONE_YET
    text = messages.gift_item(f"<@{event.user_id}>", event.text, event.hp)
    assert bool(text), "gift text must not be empty"
    return text
