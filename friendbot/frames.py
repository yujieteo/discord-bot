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
    await post(frames[0])
    for frame in frames[1:]:
        await sleep(delay)
        await edit(frame)
