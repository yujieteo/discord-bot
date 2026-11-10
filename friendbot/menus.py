from collections.abc import Sequence

from friendbot.ui import Action, Field

GIVE = Action(
    "🎁 Give a gift",
    "givecapy",
    (Field("Gift", "a big watermelon", long=True),),
    main=True,
)
PLAY = Action("🎲 Play", "play")
WANTS = Action("✨ Wish", "wants")
MUSEUM = Action("🏛️ Museum", "museum")
REMIX = Action(
    "🎨 Remix a scene",
    "remix",
    (Field("Scene number", "1"), Field("New gift", "a tiny spoon", long=True)),
)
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
PICTURES = (ART, ART_WORDS, SEAL, MAZE, POND, DUCKS, CAPYSONA, FLAG, FLAG_WORDS)
TOYS = (PALETTE, FLOWERS, SPIN, SCRATCH, POP, NIBBLE)
DEFEND = Action(
    "🛡️ Defend",
    "defend",
    (Field("Defence", "one sentence", long=True),),
    main=True,
)


def roll_again(dice: str) -> Action:
    action = Action("🎲 Roll again", f"roll {dice}")
    assert dice, "the roll has dice"
    assert not action.fields, "roll again is one click"
    return action


def maze_way(words: str) -> Action:
    action = Action("🍊 Show the way", f"maze solved {words}", main=True)
    assert words, "the maze has words"
    assert not action.fields, "the way is one click"
    return action


def art_styles(styles: Sequence[str], words: str) -> list[Action]:
    actions = [Action(f"🎨 {style}", f"art {style} {words}") for style in styles]
    assert len(actions) == len(styles), "one action per style"
    assert all(not a.fields for a in actions), "a style is one click"
    return actions


def duck_picks(names: Sequence[str]) -> list[Action]:
    actions = [
        Action(f"🦆 {lane}. {name}", f"ducks {lane}")
        for lane, name in enumerate(names, 1)
    ]
    assert len(actions) == len(names), "one action per duck"
    assert all(not a.fields for a in actions), "a pick is one click"
    return actions


def four_moves(columns: int) -> list[Action]:
    actions = [Action(f"{n}", f"four {n}") for n in range(1, columns + 1)]
    assert len(actions) == columns, "one action per column"
    assert all(not a.fields for a in actions), "a move is one click"
    return actions


def remix_scene(scene_id: int) -> Action:
    action = Action(
        "🎨 Remix this scene",
        f"remix {scene_id}",
        (Field("New gift", "a tiny spoon", long=True),),
    )
    assert scene_id > 0, "scene has an id"
    assert len(action.fields) == 1, "the scene number is already selected"
    return action


def sue(user: int) -> Action:
    claim = Field("Claim", "what they did", long=True)
    action = Action("⚖️ Sue", f"court <@{user}>", (claim,))
    assert len(action.fields) == 1, "sue has exactly one field"
    assert bool(action.label), "sue needs a label"
    return action


def jury(user: int) -> list[Action]:
    actions = [
        Action("🔨 Guilty", f"jury <@{user}> guilty"),
        Action("🕊️ Not guilty", f"jury <@{user}> not guilty"),
    ]
    assert len({a.command for a in actions}) == len(actions), "votes differ"
    assert all(a.label and not a.fields for a in actions), "votes are one click"
    return actions


def help_for(command: str) -> Action:
    action = Action("❔ Help", f"help {command}")
    assert not action.fields, "help has no fields"
    assert bool(action.label), "help needs a label"
    return action


SAMPLES = (
    maze_way("x"),
    *art_styles(("x",), "x"),
    *duck_picks(("x",)),
    *four_moves(1),
    *jury(1),
    remix_scene(1),
    roll_again("1d6"),
    sue(1),
    help_for("x"),
)


def texts() -> list[str]:
    fixed = [
        GIVE,
        PLAY,
        WANTS,
        MUSEUM,
        REMIX,
        DEFEND,
        AURA,
        AURABOARD,
        FORTUNE,
        TAROT,
        ORACLE,
        HOROSCOPE,
        WYR,
        *WYR_VOTES,
        SPLASH_READY,
        SPLASH_HIT,
        FLIP,
        QUIP,
        QUIP_ANSWER,
        QUIP_GO,
        *PICTURES,
        *TOYS,
        *SAMPLES,
    ]
    found: list[str] = []
    for action in fixed:
        found.append(action.label)
        found.extend(f"{f.label}: {f.hint}" for f in action.fields)
    assert len(found) >= len(fixed), "every action contributes a label"
    assert all(found), "every text must be non-empty"
    return found
