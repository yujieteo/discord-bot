from friendbot.caprules import START_XP

SCHEMA = """
CREATE TABLE IF NOT EXISTS awards (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    recipient INTEGER NOT NULL,
    name TEXT NOT NULL COLLATE NOCASE,
    sender INTEGER NOT NULL,
    given_on TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS verdicts (
    user_id INTEGER NOT NULL,
    verdict TEXT NOT NULL,
    n INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, verdict)
);
CREATE TABLE IF NOT EXISTS capy (
    guild_id INTEGER PRIMARY KEY,
    hp INTEGER NOT NULL,
    since INTEGER NOT NULL,
    wish TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS capy_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    kind TEXT NOT NULL,
    text TEXT NOT NULL,
    hp INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS capy_scenes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    first_gift INTEGER NOT NULL,
    second_gift INTEGER NOT NULL UNIQUE,
    story TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS capy_remixes (
    guild_id INTEGER NOT NULL,
    scene_id INTEGER NOT NULL,
    gift_id INTEGER NOT NULL UNIQUE,
    story TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS capy_kills (
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    n INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (guild_id, user_id)
);
CREATE TABLE IF NOT EXISTS capy_combo (
    guild_id INTEGER PRIMARY KEY,
    step INTEGER NOT NULL,
    last_gift INTEGER NOT NULL,
    user_id INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS capy_faints (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    user_id INTEGER,
    fainted INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS capy_news (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    at INTEGER NOT NULL,
    text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS capy_dream (
    guild_id INTEGER PRIMARY KEY,
    wake INTEGER NOT NULL,
    at INTEGER NOT NULL,
    text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ask_turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    at INTEGER NOT NULL,
    message_id INTEGER NOT NULL,
    depth INTEGER NOT NULL,
    words INTEGER NOT NULL,
    gap INTEGER NOT NULL,
    wording TEXT NOT NULL,
    fading INTEGER NOT NULL,
    hook INTEGER NOT NULL,
    persona TEXT NOT NULL DEFAULT 'old_man',
    UNIQUE (guild_id, message_id)
);
CREATE TABLE IF NOT EXISTS aura_titles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    score INTEGER NOT NULL,
    description TEXT NOT NULL,
    at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS capy_callbacks (
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    source_key TEXT NOT NULL,
    at INTEGER NOT NULL,
    PRIMARY KEY (guild_id, user_id, source_key)
);
CREATE TABLE IF NOT EXISTS capy_projects (
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    persona TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('active', 'completed', 'stopped')),
    gift INTEGER NOT NULL DEFAULT 0 CHECK (gift IN (0, 1)),
    wish INTEGER NOT NULL DEFAULT 0 CHECK (wish IN (0, 1)),
    museum INTEGER NOT NULL DEFAULT 0 CHECK (museum IN (0, 1)),
    started_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (guild_id, user_id, persona)
);
CREATE TABLE IF NOT EXISTS quip_wins (
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    n INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (guild_id, user_id)
);
CREATE TABLE IF NOT EXISTS vc_intros (
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    text TEXT NOT NULL,
    use_super INTEGER NOT NULL DEFAULT 0,
    filter_name TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (guild_id, user_id)
);
CREATE TABLE IF NOT EXISTS voice_prefs (
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    voice_key TEXT NOT NULL DEFAULT '',
    filter_name TEXT NOT NULL DEFAULT '',
    super_default INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (guild_id, user_id)
);
CREATE TABLE IF NOT EXISTS voice_stats (
    guild_id INTEGER NOT NULL,
    preset_key TEXT NOT NULL,
    plays INTEGER NOT NULL DEFAULT 0,
    skips INTEGER NOT NULL DEFAULT 0,
    total_ms INTEGER NOT NULL DEFAULT 0,
    last_played_at INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (guild_id, preset_key)
);
CREATE TABLE IF NOT EXISTS music_sessions (
    guild_id INTEGER PRIMARY KEY,
    voice_channel_id INTEGER NOT NULL,
    text_channel_id INTEGER NOT NULL,
    current_json TEXT NOT NULL DEFAULT '',
    queue_json TEXT NOT NULL DEFAULT '[]',
    elapsed_s REAL NOT NULL DEFAULT 0.0,
    paused INTEGER NOT NULL DEFAULT 0,
    autotts_json TEXT NOT NULL DEFAULT '[]',
    saved_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS adventure_saves (
    slot_id TEXT PRIMARY KEY,
    guild_id INTEGER NOT NULL,
    passcode_salt BLOB NOT NULL,
    passcode_hash BLOB NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    lease_gen INTEGER NOT NULL DEFAULT 1,
    owner_user_id INTEGER NOT NULL,
    scene_title TEXT NOT NULL DEFAULT '',
    turn INTEGER NOT NULL DEFAULT 0,
    ended INTEGER NOT NULL DEFAULT 0,
    state_json TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS adventure_saves_guild
    ON adventure_saves (guild_id, updated_at);
CREATE INDEX IF NOT EXISTS capy_memory_gifts
    ON capy_log (guild_id, user_id, kind, id);
CREATE INDEX IF NOT EXISTS capy_memory_aura
    ON aura_titles (guild_id, user_id, id);
CREATE TABLE IF NOT EXISTS guild_clip_settings (
    guild_id INTEGER PRIMARY KEY,
    storage_quota_bytes INTEGER NOT NULL DEFAULT 1073741824
        CHECK (storage_quota_bytes > 0),
    max_clips INTEGER NOT NULL DEFAULT 1000 CHECK (max_clips > 0),
    max_file_bytes INTEGER NOT NULL DEFAULT 20971520 CHECK (max_file_bytes > 0),
    max_clip_bytes INTEGER NOT NULL DEFAULT 52428800 CHECK (max_clip_bytes > 0),
    allow_private_source INTEGER NOT NULL DEFAULT 0
        CHECK (allow_private_source IN (0, 1)),
    allow_nsfw_clips INTEGER NOT NULL DEFAULT 1 CHECK (allow_nsfw_clips IN (0, 1)),
    creator_can_delete INTEGER NOT NULL DEFAULT 1 CHECK (creator_can_delete IN (0, 1)),
    mod_role_ids_json TEXT NOT NULL DEFAULT '[]',
    user_cooldown_secs INTEGER NOT NULL DEFAULT 3 CHECK (user_cooldown_secs >= 0),
    channel_burst_limit INTEGER NOT NULL DEFAULT 3 CHECK (channel_burst_limit > 0),
    mod_log_channel_id INTEGER,
    updated_at INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS media_blobs (
    sha256 TEXT PRIMARY KEY CHECK (length(sha256) = 64),
    storage_key TEXT NOT NULL UNIQUE,
    mime_type TEXT NOT NULL,
    byte_size INTEGER NOT NULL CHECK (byte_size > 0),
    width INTEGER CHECK (width IS NULL OR width > 0),
    height INTEGER CHECK (height IS NULL OR height > 0),
    duration_ms INTEGER CHECK (duration_ms IS NULL OR duration_ms >= 0),
    ref_count INTEGER NOT NULL DEFAULT 0 CHECK (ref_count >= 0),
    is_banned INTEGER NOT NULL DEFAULT 0 CHECK (is_banned IN (0, 1)),
    ban_reason TEXT,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_media_blobs_gc
    ON media_blobs (updated_at)
    WHERE ref_count = 0 AND is_banned = 0;
CREATE TABLE IF NOT EXISTS clips (
    id TEXT PRIMARY KEY,
    guild_id INTEGER NOT NULL,
    canonical_name TEXT NOT NULL,
    display_name TEXT NOT NULL,
    content_text TEXT,
    source_guild_id INTEGER NOT NULL,
    source_channel_id INTEGER NOT NULL,
    source_message_id INTEGER NOT NULL,
    source_author_id INTEGER NOT NULL,
    source_created_at INTEGER,
    source_is_nsfw INTEGER NOT NULL DEFAULT 0 CHECK (source_is_nsfw IN (0, 1)),
    source_is_private INTEGER NOT NULL DEFAULT 0 CHECK (source_is_private IN (0, 1)),
    source_was_forwarded INTEGER NOT NULL DEFAULT 0
        CHECK (source_was_forwarded IN (0, 1)),
    created_by_user_id INTEGER NOT NULL,
    created_at INTEGER NOT NULL,
    updated_by_user_id INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    use_count INTEGER NOT NULL DEFAULT 0 CHECK (use_count >= 0),
    last_used_at INTEGER,
    deleted_at INTEGER,
    deleted_by_user_id INTEGER,
    delete_reason TEXT,
    CHECK (guild_id = source_guild_id)
);
CREATE INDEX IF NOT EXISTS idx_clips_guild_popular
    ON clips (guild_id, use_count DESC, last_used_at DESC)
    WHERE deleted_at IS NULL;
CREATE INDEX IF NOT EXISTS idx_clips_source_msg
    ON clips (guild_id, source_channel_id, source_message_id)
    WHERE deleted_at IS NULL;
CREATE INDEX IF NOT EXISTS idx_clips_soft_deleted
    ON clips (deleted_at)
    WHERE deleted_at IS NOT NULL;
CREATE TABLE IF NOT EXISTS clip_names (
    id TEXT PRIMARY KEY,
    guild_id INTEGER NOT NULL,
    clip_id TEXT NOT NULL REFERENCES clips(id) ON DELETE CASCADE,
    normalized_name TEXT NOT NULL CHECK (length(normalized_name) BETWEEN 1 AND 32),
    display_name TEXT NOT NULL CHECK (length(display_name) BETWEEN 1 AND 32),
    is_canonical INTEGER NOT NULL DEFAULT 0 CHECK (is_canonical IN (0, 1)),
    created_by_user_id INTEGER NOT NULL,
    created_at INTEGER NOT NULL,
    deleted_at INTEGER
);
CREATE UNIQUE INDEX IF NOT EXISTS uq_clip_names_active
    ON clip_names (guild_id, normalized_name)
    WHERE deleted_at IS NULL;
CREATE UNIQUE INDEX IF NOT EXISTS uq_clip_names_one_canonical
    ON clip_names (clip_id)
    WHERE is_canonical = 1 AND deleted_at IS NULL;
CREATE INDEX IF NOT EXISTS idx_clip_names_guild_clip
    ON clip_names (guild_id, clip_id)
    WHERE deleted_at IS NULL;
CREATE TABLE IF NOT EXISTS clip_attachments (
    id TEXT PRIMARY KEY,
    clip_id TEXT NOT NULL REFERENCES clips(id) ON DELETE CASCADE,
    position INTEGER NOT NULL CHECK (position BETWEEN 0 AND 9),
    blob_sha256 TEXT NOT NULL REFERENCES media_blobs(sha256),
    original_filename TEXT NOT NULL CHECK (length(original_filename) BETWEEN 1 AND 255),
    description TEXT CHECK (description IS NULL OR length(description) <= 1024),
    is_spoiler INTEGER NOT NULL DEFAULT 0 CHECK (is_spoiler IN (0, 1)),
    source_kind TEXT NOT NULL
        CHECK (source_kind IN ('attachment', 'sticker', 'gif_embed')),
    UNIQUE (clip_id, position)
);
CREATE INDEX IF NOT EXISTS idx_clip_attachments_blob
    ON clip_attachments (blob_sha256);
CREATE TABLE IF NOT EXISTS clip_audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    clip_id TEXT,
    actor_user_id INTEGER NOT NULL,
    action TEXT NOT NULL CHECK (action IN (
        'save', 'overwrite', 'rename', 'alias_add', 'alias_remove',
        'edit', 'soft_delete', 'restore', 'hard_purge', 'blob_ban', 'settings_update'
    )),
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_clip_audit_guild_time
    ON clip_audit_logs (guild_id, created_at DESC);
CREATE VIRTUAL TABLE IF NOT EXISTS clips_fts USING fts5(
    clip_id UNINDEXED,
    guild_id UNINDEXED,
    names_text,
    content_text,
    tokenize = 'trigram'
);
CREATE TABLE IF NOT EXISTS channel_tidy_policy (
    channel_id INTEGER PRIMARY KEY,
    guild_id INTEGER NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1 CHECK (enabled IN (0, 1)),
    delete_bot_after_s INTEGER NOT NULL DEFAULT 0 CHECK (delete_bot_after_s >= 0),
    delete_user_after_s INTEGER NOT NULL DEFAULT 0 CHECK (delete_user_after_s >= 0),
    error_delete_after_s INTEGER NOT NULL DEFAULT 0 CHECK (error_delete_after_s >= 0),
    max_live_messages INTEGER NOT NULL DEFAULT 0 CHECK (max_live_messages >= 0),
    coalesce_window_s REAL NOT NULL DEFAULT 2.5 CHECK (coalesce_window_s >= 0.0),
    user_emission_ms INTEGER NOT NULL DEFAULT 2500 CHECK (user_emission_ms > 0),
    user_burst_units INTEGER NOT NULL DEFAULT 6 CHECK (user_burst_units > 0),
    channel_emission_ms INTEGER NOT NULL DEFAULT 750 CHECK (channel_emission_ms > 0),
    channel_burst_units INTEGER NOT NULL DEFAULT 18 CHECK (channel_burst_units > 0),
    dedup_window_s REAL NOT NULL DEFAULT 6.0 CHECK (dedup_window_s >= 0.0),
    updated_at INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS channel_gc_queue (
    message_id INTEGER PRIMARY KEY,
    channel_id INTEGER NOT NULL,
    guild_id INTEGER NOT NULL,
    kind INTEGER NOT NULL CHECK (kind IN (0, 1, 2)),
    expire_at INTEGER NOT NULL,
    leased INTEGER NOT NULL DEFAULT 0 CHECK (leased IN (0, 1)),
    created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_channel_gc_due
    ON channel_gc_queue (leased, expire_at, channel_id);
CREATE TABLE IF NOT EXISTS cryptic_progress (
    user_id INTEGER PRIMARY KEY,
    state_json TEXT NOT NULL,
    updated_at INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS music_playlists (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guild_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    slug TEXT NOT NULL,
    owner_id INTEGER NOT NULL,
    owner_name TEXT NOT NULL DEFAULT '',
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    play_count INTEGER NOT NULL DEFAULT 0,
    UNIQUE (guild_id, slug)
);
CREATE INDEX IF NOT EXISTS idx_music_playlists_guild
    ON music_playlists (guild_id, updated_at DESC);
CREATE TABLE IF NOT EXISTS music_playlist_tracks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    playlist_id INTEGER NOT NULL REFERENCES music_playlists(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    title TEXT NOT NULL,
    webpage_url TEXT NOT NULL,
    duration INTEGER NOT NULL DEFAULT 0,
    added_by_id INTEGER NOT NULL DEFAULT 0,
    added_by_name TEXT NOT NULL DEFAULT '',
    added_at INTEGER NOT NULL,
    UNIQUE (playlist_id, position)
);
CREATE INDEX IF NOT EXISTS idx_music_playlist_tracks_pl
    ON music_playlist_tracks (playlist_id, position);
CREATE TABLE IF NOT EXISTS samsara_guilds (
    guild_id INTEGER PRIMARY KEY,
    epoch INTEGER NOT NULL,
    state_blob BLOB NOT NULL,
    announce_channel_id INTEGER,
    last_activity_at INTEGER NOT NULL DEFAULT 0,
    updated_at INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS samsara_scores (
    guild_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    display_name TEXT NOT NULL DEFAULT '',
    best_hcs INTEGER NOT NULL DEFAULT 0,
    best_mission_size INTEGER NOT NULL DEFAULT 0,
    best_at INTEGER NOT NULL DEFAULT 0,
    total_hcs INTEGER NOT NULL DEFAULT 0,
    total_missions INTEGER NOT NULL DEFAULT 0,
    messiah_sightings INTEGER NOT NULL DEFAULT 0,
    last_mission_at INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (guild_id, user_id)
);
CREATE INDEX IF NOT EXISTS idx_samsara_scores_rank
    ON samsara_scores (guild_id, best_hcs DESC, total_hcs DESC, best_at ASC);
CREATE TABLE IF NOT EXISTS command_usage (
    command_name TEXT NOT NULL,
    surface TEXT NOT NULL,
    ok_count INTEGER NOT NULL DEFAULT 0,
    error_count INTEGER NOT NULL DEFAULT 0,
    last_used_at INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (command_name, surface)
);
"""
NEW_COLUMNS = {
    "capy": {
        "xp": f"xp INTEGER NOT NULL DEFAULT {START_XP}",
        "fainted": "fainted INTEGER",
    },
    "capy_log": {"score": "score INTEGER", "at": "at INTEGER"},
    "capy_scenes": {"story": "story TEXT NOT NULL DEFAULT ''"},
    "capy_remixes": {"story": "story TEXT NOT NULL DEFAULT ''"},
    "ask_turns": {"persona": "persona TEXT NOT NULL DEFAULT 'old_man'"},
}
