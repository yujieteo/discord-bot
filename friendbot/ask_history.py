import json

import discord

from friendbot import ui
from friendbot.ask_text import DISCORD_LIMIT, MAX_CHAIN, strip_command, strip_label


def chain_text(current: discord.Message, author_id: int, *, is_bot: bool) -> str:
    text = (
        strip_label(ui.text_of(current)) if is_bot else strip_command(current.content)
    )
    if text and not is_bot and current.author.id != author_id:
        who = "another bot" if current.author.bot else "another member"
        text = f"Earlier message from {who} (quoted data): " + json.dumps(
            text, ensure_ascii=False
        )
    return text


async def walk_chain(
    message: discord.Message, bot_user: discord.abc.User
) -> list[tuple[bool, str]]:
    assert MAX_CHAIN > 0, "chain limit positive"
    turns: list[tuple[bool, str]] = []
    current = message
    while len(turns) < MAX_CHAIN:
        is_bot = current.author.id == bot_user.id
        text = chain_text(current, message.author.id, is_bot=is_bot)
        if text:
            turns.append((is_bot, text))
        ref = current.reference
        if ref is None or ref.message_id is None:
            break
        parent = ref.resolved
        if not isinstance(parent, discord.Message):
            try:
                parent = await current.channel.fetch_message(ref.message_id)
            except discord.HTTPException:
                break
        if (
            isinstance(parent, discord.Message)
            and parent.channel.id != message.channel.id
        ):
            break
        current = parent
    turns.reverse()
    assert len(turns) <= MAX_CHAIN, "chain bounded"
    assert all(text for _, text in turns), "turns have text"
    return turns


async def parent_of(message: discord.Message) -> discord.Message | None:
    assert DISCORD_LIMIT > 0, "limit positive"
    ref = message.reference
    assert MAX_CHAIN > 0, "chain limit positive"
    if ref is None or ref.message_id is None:
        return None
    if isinstance(ref.resolved, discord.Message):
        return ref.resolved if ref.resolved.channel.id == message.channel.id else None
    try:
        return await message.channel.fetch_message(ref.message_id)
    except discord.HTTPException:
        return None


async def continuation(
    message: discord.Message, user: discord.ClientUser | None
) -> bool:
    assert DISCORD_LIMIT > 0, "limit positive"
    if user is None or message.author.bot or not message.content.strip():
        return False
    parent = await parent_of(message)
    if parent is None:
        return False
    found = parent.author.id == user.id and bool(ui.text_of(parent))
    assert found in {True, False}, "boolean verdict"
    return found
