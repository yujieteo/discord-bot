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
        *jury(1),
        remix_scene(1),
        roll_again("1d6"),
        sue(1),
        help_for("x"),
    ]
    found: list[str] = []
    for action in fixed:
        found.append(action.label)
        found.extend(f"{f.label}: {f.hint}" for f in action.fields)
    assert len(found) >= len(fixed), "every action contributes a label"
    assert all(found), "every text must be non-empty"
    return found
