from friendbot.adventure_store import AdventureSaveRecord, AdventureStorage
from friendbot.storage_activity import ActivityStorage
from friendbot.storage_awards import AwardStorage
from friendbot.storage_capy import CapyStorage
from friendbot.storage_clips import (
    ClipAttachmentRecord,
    ClipAuditRecord,
    ClipRecord,
    ClipSearchHit,
    ClipStorage,
    GuildClipSettings,
    GuildClipStats,
    MediaBlobRecord,
    NewClipAttachment,
)
from friendbot.storage_memory import MemoryStorage
from friendbot.storage_models import (
    AuraTitle,
    Award,
    CapyEvent,
    CapyState,
    Dream,
)
from friendbot.storage_projects import ProjectStorage
from friendbot.storage_scenes import SceneStorage
from friendbot.storage_voice import (
    SavedMusicSession,
    VoiceIntro,
    VoicePrefs,
    VoiceStorage,
)

__all__ = [
    "AdventureSaveRecord",
    "AuraTitle",
    "Award",
    "CapyEvent",
    "CapyState",
    "ClipAttachmentRecord",
    "ClipAuditRecord",
    "ClipRecord",
    "ClipSearchHit",
    "Dream",
    "GuildClipSettings",
    "GuildClipStats",
    "MediaBlobRecord",
    "NewClipAttachment",
    "SavedMusicSession",
    "Store",
    "VoiceIntro",
    "VoicePrefs",
]


class Store(
    AdventureStorage,
    AwardStorage,
    CapyStorage,
    ClipStorage,
    ActivityStorage,
    SceneStorage,
    MemoryStorage,
    ProjectStorage,
    VoiceStorage,
):
    pass
