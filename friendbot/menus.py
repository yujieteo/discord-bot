"""Reusable button/modal Action definitions for interactive cards.

Partitioned into:
- Active cog actions (used by cogs loaded in ``friendbot/app.py``).
- Legacy cog actions (kept for retired cog modules and their unit tests).
"""

from collections.abc import Sequence

from friendbot.ui import Action, Field

# ---------------------------------------------------------------------------
# Active cog actions (app, capy, hub)
# ---------------------------------------------------------------------------

GIVE = Action(
    "🎁 Give a gift",
    "givecapy",
    (Field("Gift", "a big watermelon", long=True),),
    main=True,
)
PLAY = Action("🎲 Play", "play capy")
WANTS = Action("✨ Wish", "wants")
MUSEUM = Action("🏛️ Museum", "museum")
REMIX = Action(
    "🎨 Remix a scene",
    "remix",
    (Field("Scene number", "1"), Field("New gift", "a tiny spoon", long=True)),
)
MENU = Action("🦫 Command Centre", "menu")
FILTERS = Action("🎛️ Voice filters", "filters")
SKIP_ALL = Action("⏭️ Skip all queued", "skip all")
AUTOTTS = Action("🎙️ Toggle auto-TTS", "autotts")
STAGE = Action("📺 Open VC stage", "stage")


def remix_scene(scene_id: int) -> Action:
    return Action(
        "🎨 Remix this scene",
        f"remix {scene_id}",
        (Field("New gift", "a tiny spoon", long=True),),
    )


def help_for(command: str) -> Action:
    return Action("❔ Help", f"help {command}")


# ---------------------------------------------------------------------------
# Legacy cog actions (kept for retired cog modules and unit tests)
# ---------------------------------------------------------------------------

AURA = Action(
    "✨ Give an aura title",
    "aura",
    (
        Field("Friend", 'User ID or "Display Name"'),
        Field("What they did", "gave a duck a receipt", long=True),
    ),
)
AURABOARD = Action("👑 Aura board", "auraboard")
FORTUNE = Action("🔮 My fortune", "fortune")
TAROT = Action(
    "🃏 Draw tarot cards",
    "tarot",
    (Field("Question", "will the duck forgive me", long=True),),
)
ORACLE = Action(
    "🍊 Ask the orange",
    "oracle",
    (Field("Yes or no question", "will it rain soup", long=True),),
)
HOROSCOPE = Action("✨ Another sign", "horoscope")
WYR = Action("🤔 New question", "wyr")
WYR_VOTES = (Action("🅰️ A", "wyr a"), Action("🅱️ B", "wyr b"))
SPLASH_READY = Action("💦 I am ready", "splash ready", main=True)
SPLASH_HIT = Action("💦 SPLASH", "splash hit", main=True)
FLIP = Action("🪙 Flip again", "flip")
QUIP = Action("🎭 New quip round", "quip")
QUIP_ANSWER = Action(
    "✍️ Answer in secret",
    "quip answer",
    (Field("Your answer", "something funny", long=True),),
    main=True,
)
QUIP_GO = Action("⏩ Close answers", "quip go")
ART = Action("🎨 Paint another", "art", main=True)
ART_WORDS = Action("✏️ Paint my words", "art", (Field("Words", "warm soup"),))
SEAL = Action("🔏 My seal", "seal")
MAZE = Action("🌀 New maze", "maze")
POND = Action("🪿 New pond", "pond")
DUCKS = Action("🦆 New race", "ducks")
CAPYSONA = Action("🦫 My capy", "capysona")
FLAG = Action("🏳️ New flag", "flag")
FLAG_WORDS = Action("✏️ Flag of my words", "flag", (Field("Words", "warm soup"),))
PALETTE = Action("🎨 New colours", "palette")
FLOWERS = Action("💐 Flowers for me", "flowers")
SPIN = Action("🎰 Spin again", "spin")
SCRATCH = Action("🎟️ New card", "scratch")
POP = Action("🫧 New sheet", "pop")
NIBBLE = Action("🍉 New word", "nibble")
DEFEND = Action(
    "🛡️ Defend",
    "defend",
    (Field("Defence", "one sentence", long=True),),
    main=True,
)


def roll_again(dice: str) -> Action:
    return Action("🎲 Roll again", f"roll {dice}")


def maze_way(words: str) -> Action:
    return Action("🍊 Show the way", f"maze solved {words}", main=True)


def art_styles(styles: Sequence[str], words: str) -> list[Action]:
    return [Action(f"🎨 {style}", f"art {style} {words}") for style in styles]


def duck_picks(names: Sequence[str]) -> list[Action]:
    return [
        Action(f"🦆 {lane}. {name}", f"ducks {lane}")
        for lane, name in enumerate(names, 1)
    ]


def four_moves(columns: int) -> list[Action]:
    return [Action(f"{n}", f"four {n}") for n in range(1, columns + 1)]


def sue(user: int) -> Action:
    claim = Field("Claim", "what they did", long=True)
    return Action("⚖️ Sue", f"court <@{user}>", (claim,))


def jury(user: int) -> list[Action]:
    return [
        Action("🔨 Guilty", f"jury <@{user}> guilty"),
        Action("🕊️ Not guilty", f"jury <@{user}> not guilty"),
    ]
