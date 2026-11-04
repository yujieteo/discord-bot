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
    return Action("⚖️ Sue", f"court <@{user}>", (claim,))


def help_for(command: str) -> Action:
    return Action("❔ Help", f"help {command}")


def texts() -> list[str]:
    fixed = [GIVE, PLAY, WANTS, MUSEUM, DEFEND, sue(1), help_for("x")]
    found: list[str] = []
    for action in fixed:
        found.append(action.label)
        found.extend(f"{f.label}: {f.hint}" for f in action.fields)
    return found
