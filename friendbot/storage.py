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
from friendbot.storage_cryptic import CrypticStorage
from friendbot.storage_memory import MemoryStorage
from friendbot.storage_models import (
    AuraTitle,
    Award,
    CapyEvent,
    CapyState,
    Dream,
)
from friendbot.storage_projects import ProjectStorage
from friendbot.storage_samsara import (
    SamsaraGuildRecord,
    SamsaraScoreRow,
    SamsaraStorage,
)
from friendbot.storage_scenes import SceneStorage
from friendbot.storage_tidy import (
    GC_KIND_BOT,
    GC_KIND_ERROR_NOTICE,
    GC_KIND_USER_TRIGGER,
    ChannelTidyPolicy,
    PersistedGcEntry,
    TidyStorage,
)
from friendbot.storage_usage import CommandUsageRow, UsageStorage
from friendbot.storage_voice import (
    MusicPlaylist,
    PlaylistTrackRecord,
    SavedMusicSession,
    VoiceIntro,
    VoicePrefs,
    VoiceStorage,
    normalize_playlist_slug,
)

__all__ = [
    "GC_KIND_BOT",
    "GC_KIND_ERROR_NOTICE",
    "GC_KIND_USER_TRIGGER",
    "AdventureSaveRecord",
    "AuraTitle",
    "Award",
    "CapyEvent",
    "CapyState",
    "ChannelTidyPolicy",
    "ClipAttachmentRecord",
    "ClipAuditRecord",
    "ClipRecord",
    "ClipSearchHit",
    "CommandUsageRow",
    "Dream",
    "GuildClipSettings",
    "GuildClipStats",
    "MediaBlobRecord",
    "MusicPlaylist",
    "NewClipAttachment",
    "PersistedGcEntry",
    "PlaylistTrackRecord",
    "SamsaraGuildRecord",
    "SamsaraScoreRow",
    "SavedMusicSession",
    "Store",
    "VoiceIntro",
    "VoicePrefs",
    "normalize_playlist_slug",
]


class Store(
    AdventureStorage,
    AwardStorage,
    CapyStorage,
    ClipStorage,
    CrypticStorage,
    ActivityStorage,
    SceneStorage,
    MemoryStorage,
    ProjectStorage,
    SamsaraStorage,
    TidyStorage,
    UsageStorage,
    VoiceStorage,
):
    pass
