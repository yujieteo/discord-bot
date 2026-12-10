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
