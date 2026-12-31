"""Reusable button/modal Action definitions for interactive cards."""

from friendbot.ui import Action, Field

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
