import hashlib
import random
from datetime import UTC, datetime, timedelta, timezone

import discord
from discord.ext import commands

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


class WitnessView(discord.ui.View):
    def __init__(
        self,
        store: Store,
        claimant: discord.User | discord.Member,
        witness: discord.Member,
        day: str,
    ) -> None:
        super().__init__(timeout=WITNESS_SECONDS)
        self.store = store
        self.claimant = claimant
        self.witness = witness
        self.day = day
        self.message: discord.Message | None = None

    async def interaction_check(self, interaction: discord.Interaction) -> bool:
        if interaction.user.id == self.witness.id:
            return True
        await interaction.response.send_message(
            "Only the witness can press this.", ephemeral=True
        )
        return False

    async def finish(self, interaction: discord.Interaction, *, approved: bool) -> None:
        self.store.resolve_claim(self.claimant.id, self.day, approved=approved)
        verdict = "approved" if approved else "rejected"
        text = (
            f"{self.witness.display_name} {verdict} the mission claim of"
            f" {self.claimant.display_name}."
        )
        self.stop()
        await interaction.response.edit_message(content=text, view=None)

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
        if self.message:
            text = (
                "No answer in 24 hours. The claim of"
                f" {self.claimant.display_name} counts as rejected."
            )
            await self.message.edit(content=text, view=None)


class Missions(commands.Cog):
    def __init__(self, store: Store, rng: random.Random) -> None:
        self.store = store
        self.rng = rng

    @commands.group(invoke_without_command=True)
    @commands.guild_only()
    async def mission(self, ctx: commands.Context[commands.Bot]) -> None:
        day = mission_day(datetime.now(UTC))
        chosen = pick_mission(self.store.list_missions(), ctx.author.id, day)
        if chosen is None:
            await ctx.send("There are no missions yet. The owner can add some.")
            return
        try:
            await ctx.author.send(f"Your secret mission for {day}: {chosen.text}")
        except discord.Forbidden:
            await ctx.send("I cannot send you a DM. Open your DMs and try again.")
            return
        await ctx.send("I sent your mission by DM.")

    @mission.command(name="add")
    @commands.is_owner()
    async def add(self, ctx: commands.Context[commands.Bot], *, text: str) -> None:
        text = text.strip()
        if not text or len(text) > MAX_MISSION:
            await ctx.send(f"A mission must have 1 to {MAX_MISSION} characters.")
            return
        await ctx.send(f"Mission {self.store.add_mission(text)} added.")

    @mission.command(name="remove")
    @commands.is_owner()
    async def remove(
        self, ctx: commands.Context[commands.Bot], mission_id: int
    ) -> None:
        removed = self.store.remove_mission(mission_id)
        await ctx.send("Mission removed." if removed else "No such mission.")

    @mission.command(name="list")
    @commands.is_owner()
    async def list_missions(self, ctx: commands.Context[commands.Bot]) -> None:
        missions = self.store.list_missions()
        if not missions:
            await ctx.send("The mission list is empty.")
            return
        await ctx.send("\n".join(f"{m.id}. {m.text}" for m in missions)[:2000])

    @commands.command()
    @commands.guild_only()
    async def claim(self, ctx: commands.Context[commands.Bot]) -> None:
        guild = ctx.guild
        if guild is None:
            return
        if not self.store.list_missions():
            await ctx.send("There are no missions yet. The owner can add some.")
            return
        humans = [m.id for m in guild.members if not m.bot]
        witness_id = pick_witness(
            humans, self.store.known_users(), ctx.author.id, self.rng
        )
        witness = guild.get_member(witness_id) if witness_id else None
        if witness is None:
            await ctx.send("I found no witness in this server.")
            return
        day = mission_day(datetime.now(UTC))
        if not self.store.start_claim(ctx.author.id, day, witness.id):
            await ctx.send("You already used your claim attempt today.")
            return
        view = WitnessView(self.store, ctx.author, witness, day)
        view.message = await ctx.send(
            f"{witness.mention}, {ctx.author.display_name} claims to have done"
            " the secret mission today. Do you approve?",
            view=view,
            allowed_mentions=discord.AllowedMentions(users=[witness]),
        )
