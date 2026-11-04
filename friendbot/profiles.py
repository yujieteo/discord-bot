from dataclasses import dataclass

import discord
from discord.ext import commands

from friendbot import messages
from friendbot.court import DEATH, VERDICTS
from friendbot.storage import Award, Record, Rivalry, Store


@dataclass(frozen=True)
class ProfileData:
    record: Record
    awards: list[Award]
    rivalries: list[Rivalry]
    missions: int
    verdicts: dict[str, int]
    boss_kills: int


def format_rivalry(rivalry: Rivalry) -> str:
    latest = {True: "won", False: "lost", None: "none"}[rivalry.last_won]
    return messages.rivalry_item(
        f"<@{rivalry.opponent}>", rivalry.wins, rivalry.losses, latest
    )


def format_profile(name: str, data: ProfileData) -> str:
    record = data.record
    stats = f"Wins {record.wins}, Losses {record.losses}"
    if record.draws:
        stats += f", Draws {record.draws}"
    court = ", ".join(f"{v} {data.verdicts.get(v, 0)}" for v in VERDICTS)
    return messages.profile_text(
        name,
        duels=stats,
        rivalries=[format_rivalry(r) for r in data.rivalries],
        missions=data.missions,
        boss_kills=data.boss_kills,
        court=court,
        death_marks=data.verdicts.get(DEATH, 0),
        awards=[
            messages.award_item(a.name, f"<@{a.sender}>", a.given_on)
            for a in data.awards
        ],
    )


class Profiles(commands.Cog):
    def __init__(self, store: Store) -> None:
        self.store = store

    @commands.command(help="Show the stats of a friend.")
    async def profile(
        self,
        ctx: commands.Context[commands.Bot],
        friend: discord.Member | None = None,
    ) -> None:
        member = friend or ctx.author
        uid = member.id
        data = ProfileData(
            self.store.record_for(uid),
            self.store.awards_for(uid),
            self.store.rivalries_for(uid),
            self.store.missions_done(uid),
            self.store.verdicts_for(uid),
            self.store.boss_kills_for(uid),
        )
        await ctx.send(
            format_profile(member.display_name, data),
            allowed_mentions=discord.AllowedMentions.none(),
        )
