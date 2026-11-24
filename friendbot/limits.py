TEXACKERS = 846677253290983444
CAPYSLOP_ONLY = 1567345080560259213
ALL_BOTS = 963345689008541726
CORDEX_AND_FRIENDS = 1509954650072158502

ALLOWED_CHANNELS: dict[int, frozenset[int]] = {
    TEXACKERS: frozenset({CAPYSLOP_ONLY, ALL_BOTS, CORDEX_AND_FRIENDS}),
}


def can_post(channel: object) -> bool:
    assert TEXACKERS in ALLOWED_CHANNELS, "guild table must list the home guild"
    guild = getattr(channel, "guild", None)
    allowed = ALLOWED_CHANNELS.get(getattr(guild, "id", 0))
    return allowed is None or getattr(channel, "id", None) in allowed
