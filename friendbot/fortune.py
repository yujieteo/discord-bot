import hashlib
from datetime import datetime

from discord.ext import commands

from friendbot import menus, ui
from friendbot.capy_messages import hp_bar

MAX_LUCK = 10
MAX_NUMBER = 99
MAX_NAME = 80
ISO_DAY = 10
DRAWS = 5
DRAW_BYTES = 4
FOOTER = "-# One fortune per day. Capy reads the hot spring again tomorrow."

OMENS = (
    "A warm puddle waits for you.",
    "A duck will look at you for too long.",
    "Someone will agree with you by accident.",
    "A small snack will change your plans.",
    "Your chair will feel correct today.",
    "A message will arrive late and be worth it.",
    "You will find the good spoon.",
    "A door will open the right way on the first try.",
    "The clouds are on your side, more or less.",
    "A nap will solve one problem and start no new ones.",
    "Today a pigeon respects you.",
    "Your socks will match in spirit.",
    "A melon somewhere thinks of you.",
    "The kettle will boil faster when you look away.",
    "You will remember why you walked into the room.",
    "A friend will laugh at the right moment.",
)
OBJECTS = (
    "a slightly warm rock",
    "the second orange",
    "a towel with opinions",
    "a spoon that remembers you",
    "one sock",
    "a very round pebble",
    "a hat that is too small",
    "the last slice of melon",
    "a leaf shaped like a bigger leaf",
    "a bucket",
    "a calm duck",
    "a blanket from the dryer",
    "a carrot from next Tuesday",
    "a puddle you can trust",
    "the good chair",
    "a teapot with a secret",
)
ADVICE = (
    "sit down first. decide later.",
    "eat the snack now. the future has its own snacks.",
    "do one thing slowly and call it a plan.",
    "say thank you to a door.",
    "drink water. capy checks.",
    "stay near the warm part of the room.",
    "do not argue with a goose today.",
    "send the message. then nap.",
    "trust the towel.",
    "if it floats, let it float.",
    "close one tab. only one. be brave.",
    "stand in the sun for one minute like a professional.",
    "carry an orange. nobody will ask questions.",
    "let the small thing be small.",
    "go to bed before the internet ends.",
    "tell a friend they did a good job at something tiny.",
)


def fortune_draws(user: int, day: str) -> list[int]:
    digest = hashlib.sha256(f"{user}:{day}".encode("ascii")).digest()
    draws = [
        int.from_bytes(digest[n : n + DRAW_BYTES], "big")
        for n in range(0, DRAWS * DRAW_BYTES, DRAW_BYTES)
    ]
    assert len(draws) == DRAWS, "one draw per fortune part"
    assert all(d >= 0 for d in draws), "draws are not negative"
    return draws


def fortune_text(name: str, user: int, day: str) -> str:
    omen, luck_draw, item, number, advice = fortune_draws(user, day)
    luck = luck_draw % MAX_LUCK + 1
    lines = [
        f"## 🔮 Fortune of {name[:MAX_NAME]}",
        OMENS[omen % len(OMENS)],
        f"🍀 **Luck:** {hp_bar(luck, MAX_LUCK)} {luck}/{MAX_LUCK}",
        f"🎁 **Lucky object:** {OBJECTS[item % len(OBJECTS)]}",
        f"🔢 **Lucky number:** {number % MAX_NUMBER + 1}",
        f"🦫 **Capy says:** {ADVICE[advice % len(ADVICE)]}",
        FOOTER,
    ]
    text = "\n".join(lines)
    assert text.startswith("## 🔮 "), "fortune starts with its heading"
    assert text.endswith(FOOTER), "fortune ends with the footer"
    return text


class Fortune(commands.Cog):
    def __init__(self) -> None:
        super().__init__()
        assert len(OMENS) >= 1, "omens exist"
        assert len(ADVICE) >= 1, "advice exists"

    @commands.command(help="Read your capy fortune for today. It changes each day.")
    async def fortune(self, ctx: commands.Context[commands.Bot]) -> None:
        day = datetime.now().astimezone().date().isoformat()
        text = fortune_text(ctx.author.display_name, ctx.author.id, day)
        assert len(day) == ISO_DAY, "day is an ISO date"
        assert text, "fortune has text"
        await ui.show(ctx, ui.card(text, ui.CAPY, actions=[menus.FORTUNE]), reply=False)
