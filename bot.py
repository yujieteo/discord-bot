import contextlib
import logging
import os
import sys
import time
from collections.abc import Callable

import aiohttp
import discord

from friendbot.app import FriendBot, build_bot

log = logging.getLogger("friendbot.startup")

INITIAL_BACKOFF_S = 2.0
MAX_BACKOFF_S = 60.0
HEALTHY_UPTIME_S = 60.0

TRANSIENT_STARTUP_ERRORS = (
    aiohttp.ClientError,
    OSError,
    TimeoutError,
    discord.GatewayNotFound,
    discord.DiscordServerError,
)
FATAL_STARTUP_ERRORS = (
    discord.LoginFailure,
    discord.PrivilegedIntentsRequired,
)


def configure_logging() -> None:
    logger = logging.getLogger("friendbot")
    if logger.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter(
            "[%(asctime)s] [%(levelname)-8s] %(name)s: %(message)s",
            "%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def run_bot(
    token: str,
    *,
    bot_factory: Callable[[], FriendBot] = build_bot,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
    initial_backoff: float = INITIAL_BACKOFF_S,
    max_backoff: float = MAX_BACKOFF_S,
    max_attempts: int | None = None,
) -> None:
    backoff = initial_backoff
    attempt = 0
    while True:
        attempt += 1
        started = monotonic()
        bot = bot_factory()
        try:
            bot.run(token)
            return
        except FATAL_STARTUP_ERRORS:
            log.error("Fatal Discord startup error; not retrying", exc_info=True)
            raise
        except TRANSIENT_STARTUP_ERRORS as exc:
            if monotonic() - started >= HEALTHY_UPTIME_S:
                backoff = initial_backoff
            if max_attempts is not None and attempt >= max_attempts:
                log.error(
                    "Transient startup/connection error (%s: %s) after %d attempts",
                    type(exc).__name__,
                    exc,
                    attempt,
                )
                raise
            log.warning(
                "Transient startup/connection error (%s: %s) — retrying in %.0fs",
                type(exc).__name__,
                exc,
                backoff,
            )
            sleep(backoff)
            backoff = min(backoff * 2.0, max_backoff)
        finally:
            with contextlib.suppress(Exception):
                bot.store.close()


if __name__ == "__main__":
    configure_logging()
    token = os.environ.get("DISCORD_TOKEN", "").strip()
    if not token:
        log.error("DISCORD_TOKEN is not set; exiting.")
        sys.exit(1)
    run_bot(token)
