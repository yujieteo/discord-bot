import asyncio
from collections.abc import Awaitable, Callable

Sleep = Callable[[float], Awaitable[None]]
Send = Callable[[str], Awaitable[None]]


async def play_frames(
    frames: list[str],
    post: Send,
    edit: Send,
    sleep: Sleep = asyncio.sleep,
    delay: float = 1.5,
) -> None:
    assert delay >= 0, "delay must not be negative"
    assert len(frames) >= 1, "at least one frame is needed"
    await post(frames[0])
    for frame in frames[1:]:
        await sleep(delay)
        await edit(frame)
