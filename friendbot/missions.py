import hashlib
import random
from datetime import UTC, datetime, timedelta, timezone

import discord
from discord.ext import commands

from friendbot import messages
from friendbot.storage import Mission, Store

SINGAPORE = timezone(timedelta(hours=8))
WITNESS_SECONDS = 24 * 60 * 60
MAX_MISSION = 200


def mission_day(now: datetime) -> str:
    return now.astimezone(SINGAPORE).date().isoformat()


def pick_mission(missions: list[Mission], user: int, day: str) -> Mission | None:
    if not missions:
        return None
    digest = hashlib.sha256(f"{user}:{day}".encode()).digest()
    return missions[int.from_bytes(digest[:8], "big") % len(missions)]


def pick_witness(
    candidates: list[int], known: set[int], claimant: int, rng: random.Random
) -> int | None:
    others = [c for c in candidates if c != claimant]
    pool = [c for c in others if c in known] or others
    return rng.choice(pool) if pool else None


def pick_target(
    candidates: list[int], known: set[int], user: int, day: str
) -> int | None:
    others = sorted(c for c in candidates if c != user)
    pool = [c for c in others if c in known] or others
    if not pool:
        return None
    digest = hashlib.sha256(f"{user}:{day}:target".encode()).digest()
    return pool[int.from_bytes(digest[:8], "big") % len(pool)]


class WitnessView(discord.ui.View):
    def __init__(
        self,
        store: Store,
        claimant: discord.User | discord.Member,
        witness: discord.Member,
        day: str,
        channel: discord.abc.Messageable,
    ) -> None:
        super().__init__(timeout=WITNESS_SECONDS)
        self.store = store
        self.channel = channel
        self.claimant = claimant
        self.witness = witness
        self.day = day
        self.message: discord.Message | None = None

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if interaction.user.id == self.witness.id:
            return True
        await interaction.response.send_message(messages.ONLY_WITNESS, ephemeral=True)
        return False

    async def finish(self, interaction: discord.Interaction, *, approved: bool) -> None:
        self.store.resolve_claim(self.claimant.id, self.day, approved=approved)
        text = messages.claim_result(
            self.witness.display_name, self.claimant.display_name, approved=approved
        )
        self.stop()
        await interaction.response.edit_message(content=text, view=None)
        await self.channel.send(text)

    @discord.ui.button(label="Approve", style=discord.ButtonStyle.success)
    async def approve(
        self, interaction: discord.Interaction, _: discord.ui.Button[discord.ui.View]
    ) -> None:
        await self.finish(interaction, approved=True)

    @discord.ui.button(label="Reject", style=discord.ButtonStyle.danger)
    async def reject(
        self, interaction: discord.Interaction, _: discord.ui.Button[discord.ui.View]
    ) -> None:
        await self.finish(interaction, approved=False)

    async def on_timeout(self) -> None:
        self.store.resolve_claim(self.claimant.id, self.day, approved=False)
        text = messages.claim_timeout(self.claimant.display_name)
        if self.message:
            await self.message.edit(content=text, view=None)
        await self.channel.send(text)


class Missions(commands.Cog):
    def __init__(self, store: Store, rng: random.Random) -> None:
        self.store = store
        self.rng = rng

    def target_of(
        self, guild: discord.Guild, user: int, day: str
    ) -> discord.Member | None:
        humans = [m.id for m in guild.members if not m.bot]
        picked = pick_target(humans, self.store.known_users(), user, day)
        if picked is None:
            return None
        return guild.get_member(self.store.fix_target(user, day, picked))

    @commands.group(
        invoke_without_command=True, help="Get today's secret mission by DM."
    )
    @commands.guild_only()
    async def mission(self, ctx: commands.Context[commands.Bot]) -> None:
        guild = ctx.guild
        if guild is None:
            return
        day = mission_day(datetime.now(UTC))
        chosen = pick_mission(self.store.list_missions(), ctx.author.id, day)
        if chosen is None:
            await ctx.send(messages.MISSIONS_NONE)
            return
        target = self.target_of(guild, ctx.author.id, day)
        name = target.display_name if target else None
        try:
            await ctx.author.send(
                messages.mission_secret(day, messages.mission_text(chosen.text, name))
            )
        except discord.Forbidden:
            await ctx.send(messages.MISSION_DM_FAILED)
            return
        await ctx.send(messages.MISSION_SENT)

    @mission.command(name="add", help="Add a mission (owner only).")
    @commands.is_owner()
    async def add(self, ctx: commands.Context[commands.Bot], *, text: str) -> None:
        text = text.strip()
        if not text or len(text) > MAX_MISSION:
            await ctx.send(messages.mission_length(MAX_MISSION))
            return
        await ctx.send(messages.mission_added(self.store.add_mission(text)))

    @mission.command(name="remove", help="Remove a mission (owner only).")
    @commands.is_owner()
    async def remove(
        self, ctx: commands.Context[commands.Bot], mission_id: int
    ) -> None:
        removed = self.store.remove_mission(mission_id)
        await ctx.send(
            messages.MISSION_REMOVED if removed else messages.MISSION_MISSING
        )

    @mission.command(name="list", help="List the missions (owner only).")
    @commands.is_owner()
    async def list_missions(self, ctx: commands.Context[commands.Bot]) -> None:
        missions = self.store.list_missions()
        if not missions:
            await ctx.send(messages.MISSION_LIST_EMPTY)
            return
        await ctx.send("\n".join(f"{m.id}. {m.text}" for m in missions)[:2000])

    @commands.command(help="Claim today's mission. A witness checks it.")
    @commands.guild_only()
    async def claim(self, ctx: commands.Context[commands.Bot]) -> None:
        guild = ctx.guild
        if guild is None:
            return
        day = mission_day(datetime.now(UTC))
        chosen = pick_mission(self.store.list_missions(), ctx.author.id, day)
        if chosen is None:
            await ctx.send(messages.MISSIONS_NONE)
            return
        target = self.target_of(guild, ctx.author.id, day)
        humans = [m.id for m in guild.members if not m.bot and m != target]
        witness_id = pick_witness(
            humans, self.store.known_users(), ctx.author.id, self.rng
        )
        witness = guild.get_member(witness_id) if witness_id else None
        if witness is None:
            await ctx.send(messages.NO_WITNESS)
            return
        if not self.store.start_claim(ctx.author.id, day, witness.id):
            await ctx.send(messages.CLAIM_USED)
            return
        view = WitnessView(self.store, ctx.author, witness, day, ctx.channel)
        try:
            view.message = await witness.send(
                messages.claim_request(
                    ctx.author.display_name,
                    day,
                    messages.mission_text(
                        chosen.text, target.display_name if target else None
                    ),
                ),
                view=view,
            )
        except discord.Forbidden:
            view.stop()
            self.store.cancel_claim(ctx.author.id, day)
            await ctx.send(messages.witness_dm_failed(witness.display_name))
            return
        await ctx.send(
            messages.claim_asked(witness.mention, ctx.author.display_name),
            allowed_mentions=discord.AllowedMentions(users=[witness]),
        )
