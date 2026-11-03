import os

from friendbot.app import build_bot

if __name__ == "__main__":
    build_bot().run(os.environ["DISCORD_TOKEN"])
