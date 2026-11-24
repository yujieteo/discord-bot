import asyncio
from dataclasses import dataclass


@dataclass
class Person:
    display_name: str


@dataclass
class Place:
    id: int


async def nothing() -> None:
    await asyncio.sleep(0)
