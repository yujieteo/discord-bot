from dataclasses import dataclass

import discord
from discord.ext import commands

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
    return (
        f"- <@{rivalry.opponent}>: {rivalry.wins}-{rivalry.losses} (latest: {latest})"
    )


def format_profile(name: str, data: ProfileData) -> str:
    record = data.record
    stats = f"Wins: {record.wins} | Losses: {record.losses}"
    if record.draws:
        stats += f" | Draws: {record.draws}"
    lines = [f"**{name}**", stats]
    if data.rivalries:
        lines.append("Rivalries:")
        lines.extend(format_rivalry(r) for r in data.rivalries)
    lines.append(f"Missions: {data.missions} | Boss kills: {data.boss_kills}")
    counts = " | ".join(f"{v}: {data.verdicts.get(v, 0)}" for v in VERDICTS)
    lines.append(f"Court: {counts}")
    lines.append(f"Death marks: {data.verdicts.get(DEATH, 0)}")
    if data.awards:
        lines.append("Awards:")
        lines.extend(
            f"- {a.name} (from <@{a.sender}> on {a.given_on})" for a in data.awards
        )
    else:
        lines.append("Awards: none")
    return "\n".join(lines)[:2000]


class Profiles(commands.Cog):
    def __init__(self, store: Store) -> None:
        self.store = store

    @commands.command()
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
