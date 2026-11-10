import json

import discord

from friendbot import ui
from friendbot.ask_text import LABEL_MARK, MAX_CHAIN, strip_command, strip_label
from friendbot.capy_messages import CHAT_MARK
from friendbot.personas import PERSONAS

MAX_FETCHED = 64
FETCHED: dict[int, discord.Message | None] = {}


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
    ref = message.reference
    if ref is None or ref.message_id is None:
        return None
    if isinstance(ref.resolved, discord.Message):
        return ref.resolved if ref.resolved.channel.id == message.channel.id else None
    if message.id in FETCHED:
        return FETCHED[message.id]
    try:
        parent = await message.channel.fetch_message(ref.message_id)
    except discord.HTTPException:
        parent = None
    FETCHED[message.id] = parent
    if len(FETCHED) > MAX_FETCHED:
        del FETCHED[next(iter(FETCHED))]
    assert len(FETCHED) <= MAX_FETCHED, "fetched parents stay bounded"
    return parent


def is_chat_reply(text: str) -> bool:
    head = text.partition("\n")[0]
    labelled = head.startswith(LABEL_MARK) and head[len(LABEL_MARK) :].startswith(
        tuple(persona.label for persona in PERSONAS.values())
    )
    found = labelled or head.startswith(CHAT_MARK)
    assert not found or bool(head), "a chat reply has a first line"
    return found


async def continuation(
    message: discord.Message, user: discord.ClientUser | None
) -> bool:
    if user is None or message.author.bot or not message.content.strip():
        return False
    parent = await parent_of(message)
    if parent is None:
        return False
    found = parent.author.id == user.id and is_chat_reply(ui.text_of(parent))
    assert found in {True, False}, "boolean verdict"
    return found
