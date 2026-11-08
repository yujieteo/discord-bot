from friendbot.storage_activity import ActivityStorage
from friendbot.storage_awards import AwardStorage
from friendbot.storage_capy import RECENT_GIFTS, CapyStorage
from friendbot.storage_memory import MEMORY_MUSEUM_SIZE, MemoryStorage
from friendbot.storage_models import (
    AuraTitle,
    Award,
    CapyEvent,
    CapyState,
    Dream,
    Friend,
    MuseumGift,
)
from friendbot.storage_projects import ProjectStorage
from friendbot.storage_scenes import SceneStorage
from friendbot.storage_schema import (
    NEW_COLUMNS,
    RESILIENT,
    SCHEMA,
)

__all__ = [
    "MEMORY_MUSEUM_SIZE",
    "NEW_COLUMNS",
    "RECENT_GIFTS",
    "RESILIENT",
    "SCHEMA",
    "AuraTitle",
    "Award",
    "CapyEvent",
    "CapyState",
    "Dream",
    "Friend",
    "MuseumGift",
    "Store",
]


class Store(
    AwardStorage,
    CapyStorage,
    ActivityStorage,
    SceneStorage,
    MemoryStorage,
    ProjectStorage,
):
    pass
