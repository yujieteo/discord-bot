from friendbot import config

TEXACKERS = 846677253290983444
PHILOSOPHICS = 1566530130279399539
CAPYSLOP_ONLY = 1567345080560259213
ALL_BOTS = 963345689008541726
BOT_TESTING = 1467176443833483410
GENERAL_VOICE = 846677253761007616
GENERAL_VOICE_2 = 1423913602909470801

ALLOWED_CHANNELS: dict[int, frozenset[int]] = {
    TEXACKERS: frozenset(
        {
            CAPYSLOP_ONLY,
            ALL_BOTS,
            BOT_TESTING,
            GENERAL_VOICE,
            GENERAL_VOICE_2,
        }
    ),
}
DEFAULT_SUPER_GUILDS: frozenset[int] = frozenset({TEXACKERS, PHILOSOPHICS})


def active_allowed_channels() -> dict[int, frozenset[int]]:
    return config.allowed_channels_map(ALLOWED_CHANNELS)


def can_post(channel: object) -> bool:
    guild = getattr(channel, "guild", None)
    allowed = active_allowed_channels().get(getattr(guild, "id", 0))
    return allowed is None or getattr(channel, "id", None) in allowed


def can_use_super(guild_id: int) -> bool:
    allow_all, allowed = config.super_guilds_config(DEFAULT_SUPER_GUILDS)
    return allow_all or guild_id in allowed
