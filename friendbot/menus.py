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
DEFEND = Action(
    "🛡️ Defend",
    "defend",
    (Field("Defence", "one sentence", long=True),),
    main=True,
)


def sue(user: int) -> Action:
    claim = Field("Claim", "what they did", long=True)
    action = Action("⚖️ Sue", f"court <@{user}>", (claim,))
    assert len(action.fields) == 1, "sue has exactly one field"
    assert bool(action.label), "sue needs a label"
    return action


def help_for(command: str) -> Action:
    action = Action("❔ Help", f"help {command}")
    assert not action.fields, "help has no fields"
    assert bool(action.label), "help needs a label"
    return action


def texts() -> list[str]:
    fixed = [GIVE, PLAY, WANTS, MUSEUM, DEFEND, sue(1), help_for("x")]
    found: list[str] = []
    for action in fixed:
        found.append(action.label)
        found.extend(f"{f.label}: {f.hint}" for f in action.fields)
    assert len(found) >= len(fixed), "every action contributes a label"
    assert all(found), "every text must be non-empty"
    return found
