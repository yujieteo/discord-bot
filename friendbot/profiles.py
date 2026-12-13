import logging
from dataclasses import dataclass

import discord
from discord.ext import commands

from friendbot import menus, messages, ui
from friendbot.court import DEATH, VERDICTS
from friendbot.storage import Award, Store

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ProfileData:
    awards: list[Award]
    verdicts: dict[str, int]
    capy_kills: int


def award_items(data: ProfileData) -> list[str]:
    return [
        messages.award_item(
            discord.utils.escape_markdown(a.name), f"<@{a.sender}>", a.given_on
        )
        for a in data.awards
    ]


def format_profile(
    name: str, data: ProfileData, awards: list[str] | None = None
) -> str:
    court = ", ".join(f"{v} {data.verdicts.get(v, 0)}" for v in VERDICTS)
    safe_name = discord.utils.escape_markdown(name)
    return messages.profile_text(
        safe_name,
        court=court,
        death_marks=data.verdicts.get(DEATH, 0),
        capy_kills=data.capy_kills,
        awards=award_items(data) if awards is None else awards,
    )


class Profiles(commands.Cog):
    def __init__(self, store: Store) -> None:
        super().__init__()
        self.store = store

    @commands.command(help="Show the stats of a friend, with the capy kills.")
    @commands.guild_only()
    async def profile(
        self,
        ctx: commands.Context[commands.Bot],
        friend: discord.Member | None = None,
    ) -> None:
        member = friend or ctx.author
        uid = member.id
        data = ProfileData(
            self.store.awards_for(uid),
            self.store.verdicts_for(uid),
            self.store.capy_kills_for(uid, ctx.guild.id if ctx.guild else None),
        )
        actions = []
        if uid != ctx.author.id and not member.bot:
            actions = [menus.sue(uid)]

        def render(chunk: list[str]) -> str:
            return format_profile(member.display_name, data, chunk)

        view = ui.paged(render, award_items(data), ui.FRIENDS, actions=actions)
        try:
            await ui.show(ctx, view, reply=False)
        except discord.HTTPException:
            log.warning("Could not send profile card", exc_info=True)
