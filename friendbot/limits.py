import os

TEXACKERS = 846677253290983444
PHILOSOPHICS = 1566530130279399539
CAPYSLOP_ONLY = 1567345080560259213
ALL_BOTS = 963345689008541726
CORDEX_AND_FRIENDS = 1509954650072158502
GENERAL_VOICE = 846677253761007616
GENERAL_VOICE_2 = 1423913602909470801

ALLOWED_CHANNELS: dict[int, frozenset[int]] = {
    TEXACKERS: frozenset(
        {
            CAPYSLOP_ONLY,
            ALL_BOTS,
            CORDEX_AND_FRIENDS,
            GENERAL_VOICE,
            GENERAL_VOICE_2,
        }
    ),
}
DEFAULT_SUPER_GUILDS: frozenset[int] = frozenset({TEXACKERS, PHILOSOPHICS})


def can_post(channel: object) -> bool:
    guild = getattr(channel, "guild", None)
    allowed = ALLOWED_CHANNELS.get(getattr(guild, "id", 0))
    return allowed is None or getattr(channel, "id", None) in allowed


def can_use_super(guild_id: int) -> bool:
    extra = os.environ.get("SUPER_GUILD_IDS", "").strip()
    if not extra:
        return guild_id in DEFAULT_SUPER_GUILDS
    allowed = set(DEFAULT_SUPER_GUILDS)
    for part in extra.split(","):
        cleaned = part.strip()
        if cleaned.isdigit():
            allowed.add(int(cleaned))
    return guild_id in allowed
