from dataclasses import dataclass

import discord
from discord.ext import commands

from friendbot import menus, messages, ui
from friendbot.court import DEATH, VERDICTS
from friendbot.storage import Award, Store


@dataclass(frozen=True)
class ProfileData:
    awards: list[Award]
    verdicts: dict[str, int]
    capy_kills: int


def award_items(data: ProfileData) -> list[str]:
    items = [
        messages.award_item(a.name, f"<@{a.sender}>", a.given_on) for a in data.awards
    ]
    assert len(items) == len(data.awards), "one item per award"
    assert all(items), "every item has text"
    return items


def format_profile(
    name: str, data: ProfileData, awards: list[str] | None = None
) -> str:
    court = ", ".join(f"{v} {data.verdicts.get(v, 0)}" for v in VERDICTS)
    text = messages.profile_text(
        name,
        court=court,
        death_marks=data.verdicts.get(DEATH, 0),
        capy_kills=data.capy_kills,
        awards=award_items(data) if awards is None else awards,
    )
    assert len(text) <= messages.DISCORD_LIMIT, "profile fits one message"
    assert text.startswith("## 👤 "), "profile starts with its heading"
    return text


class Profiles(commands.Cog):
    def __init__(self, store: Store) -> None:
        super().__init__()
        self.store = store
        assert self.store is store, "store is kept"
        assert self.qualified_name == "Profiles", "cog has its name"

    @commands.command(help="Show the stats of a friend, with the capy kills.")
    @commands.guild_only()
    async def profile(
        self,
        ctx: commands.Context[commands.Bot],
        friend: discord.Member | None = None,
    ) -> None:
        member = friend or ctx.author
        uid = member.id
        assert uid > 0, "member ids are positive"
        data = ProfileData(
            self.store.awards_for(uid),
            self.store.verdicts_for(uid),
            self.store.capy_kills_for(uid, ctx.guild.id if ctx.guild else None),
        )
        actions = []
        if uid != ctx.author.id and not member.bot:
            actions = [menus.sue(uid)]
        assert len(actions) <= 1, "at most one action"

        def render(chunk: list[str]) -> str:
            assert len(chunk) <= len(data.awards), "a page holds some awards"
            text = format_profile(member.display_name, data, chunk)
            assert len(text) <= messages.DISCORD_LIMIT, "page fits one message"
            return text

        view = ui.paged(render, award_items(data), ui.FRIENDS, actions=actions)
        await ui.show(ctx, view, reply=False)
