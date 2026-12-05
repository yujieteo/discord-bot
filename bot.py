import logging
import os

from friendbot.app import build_bot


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


if __name__ == "__main__":
    configure_logging()
    build_bot().run(os.environ["DISCORD_TOKEN"])
