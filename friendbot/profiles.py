import discord
from discord.ext import commands

from friendbot.storage import Award, Record, Store


def format_profile(name: str, record: Record, awards: list[Award]) -> str:
    lines = [
        f"**{name}**",
        f"Wins: {record.wins} | Losses: {record.losses} | Draws: {record.draws}",
    ]
    if awards:
        lines.append("Awards:")
        lines.extend(f"- {a.name} (from <@{a.sender}> on {a.given_on})" for a in awards)
    else:
        lines.append("Awards: none")
    return "\n".join(lines)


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
        text = format_profile(
            member.display_name,
            self.store.record_for(member.id),
            self.store.awards_for(member.id),
        )
        await ctx.send(text, allowed_mentions=discord.AllowedMentions.none())
