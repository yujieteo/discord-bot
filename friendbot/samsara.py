"""Discord cog and interactive views for Capyslop's ``?samsara`` ritual game."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, override

import discord
from discord.ext import commands, tasks

from friendbot import samsara_engine as engine
from friendbot import samsara_text as text
from friendbot import ui
from friendbot.channel_governor import ChannelGovernor
from friendbot.limits import can_post
from friendbot.storage import Store

log = logging.getLogger(__name__)

MISSION_CARD_TIMEOUT = 300.0
ACTIVE_GUILD_WINDOW = 12 * 3600  # Only auto-announce to channels active within 12h.
TICK_POLL_SECONDS = 45.0


@dataclass(slots=True)
class NamingOffer:
    guild_id: int
    user_id: int
    mission_id: int
    candidate_ids: frozenset[int]
    expires_at: int
    resolved: bool = False


class NameCapyModal(discord.ui.Modal):
    """Modal that prompts the player for their chosen capybara's name."""

    def __init__(
        self,
        view: SamsaraMissionView,
        candidate: engine.UnnamedCandidate,
    ) -> None:
        super().__init__(title="✍️ Name a Capybara", timeout=180.0)
        self.mission_view = view
        self.candidate = candidate
        tier = engine.TIERS[candidate.tier]
        self.name_input: discord.ui.TextInput[NameCapyModal] = discord.ui.TextInput(
            label="Capybara name (max 32 characters)",
            placeholder=f"e.g. Gorb the {tier.name}",
            max_length=engine.MAX_NAME_LENGTH,
            required=True,
        )
        self.add_item(self.name_input)

    @override
    async def on_submit(self, interaction: discord.Interaction) -> None:
        await self.mission_view.handle_name_submit(
            interaction, self.candidate.capy_id, self.name_input.value
        )


class CandidatePickMenu(discord.ui.Select["SamsaraMissionView"]):
    def __init__(self, candidates: tuple[engine.UnnamedCandidate, ...]) -> None:
        options: list[discord.SelectOption] = []
        for cand in candidates[: engine.CANDIDATE_SHORTLIST]:
            label, desc = text.format_candidate_option(cand)
            options.append(
                discord.SelectOption(
                    label=label,
                    description=desc,
                    value=str(cand.capy_id),
                )
            )
        super().__init__(
            placeholder="🪷 Choose an unnamed capybara to name…",
            options=options,
            min_values=1,
            max_values=1,
        )
        self._by_id = {c.capy_id: c for c in candidates}

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        view = self.view
        if view is None:
            return
        if interaction.user.id != view.caller_id:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "🙏 Only the pilgrim who sent this mission may name its capybaras.",
                    ephemeral=True,
                )
            return
        if view.closed or view.offer.resolved:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "⏳ This mission's naming offer has already closed.",
                    ephemeral=True,
                )
            return
        chosen = self._by_id.get(int(self.values[0]))
        if chosen is None:
            return
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.send_modal(NameCapyModal(view, chosen))


class UnattachedButton(discord.ui.Button["SamsaraMissionView"]):
    def __init__(self) -> None:
        super().__init__(
            label="🙏 Stay Unattached",
            style=discord.ButtonStyle.secondary,
        )

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        view = self.view
        if view is None:
            return
        await view.handle_stay_unattached(interaction)


class InspectButton(discord.ui.Button["SamsaraMissionView"]):
    def __init__(self, label: str, mode: str) -> None:
        super().__init__(label=label, style=discord.ButtonStyle.secondary)
        self.mode = mode

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        view = self.view
        if view is None:
            return
        await view.cog.show_inspection_ephemeral(interaction, view.guild_id, self.mode)


class SamsaraMissionView(discord.ui.LayoutView):
    """Interactive mission card with candidate picker and inspection buttons."""

    def __init__(
        self,
        cog: Samsara,
        *,
        guild_id: int,
        caller_id: int,
        caller_name: str,
        result: engine.MissionResult,
        offer: NamingOffer,
        owner_lookup: text.NameLookup,
        is_new_best: bool,
        previous_best: int,
        server_rank: int | None,
    ) -> None:
        super().__init__(timeout=MISSION_CARD_TIMEOUT)
        self.cog = cog
        self.guild_id = guild_id
        self.caller_id = caller_id
        self.caller_name = caller_name
        self.result = result
        self.offer = offer
        self.owner_lookup = owner_lookup
        self.is_new_best = is_new_best
        self.previous_best = previous_best
        self.server_rank = server_rank
        self.naming_note = ""
        self.closed = False
        self.message: discord.Message | None = None
        self._governor: ChannelGovernor | None = None
        self.build()

    def build(self) -> None:
        self.clear_items()
        offer_open = not self.closed and not self.offer.resolved
        body = text.render_mission(
            self.result,
            caller_name=self.caller_name,
            owner_lookup=self.owner_lookup,
            is_new_best=self.is_new_best,
            previous_best=self.previous_best,
            server_rank=self.server_rank,
            naming_note=self.naming_note,
            offer_open=offer_open,
        )
        if len(body) > 4000:
            body = body[:3999].rstrip() + "…"

        parts: list[discord.ui.Item[SamsaraMissionView]] = [
            discord.ui.TextDisplay(body)
        ]
        if not self.closed:
            rows: list[discord.ui.ActionRow[SamsaraMissionView]] = []
            if offer_open and self.result.candidates:
                rows.append(
                    discord.ui.ActionRow(CandidatePickMenu(self.result.candidates))
                )
            btn_row: list[discord.ui.Button[SamsaraMissionView]] = []
            if offer_open and self.result.candidates:
                btn_row.append(UnattachedButton())
            btn_row.extend(
                [
                    InspectButton("🏆 Leaderboard", "board"),
                    InspectButton("🌳 Hierarchy", "tree"),
                    InspectButton("🦫 My Flock", "flock"),
                    InspectButton("📜 Chronicle", "chronicle"),
                ]
            )
            rows.append(discord.ui.ActionRow(*btn_row[:5]))
            parts.append(discord.ui.Separator(visible=False))
            parts.extend(rows)

        self.add_item(
            discord.ui.Container(*parts, accent_colour=text.mission_colour(self.result))
        )

    @override
    async def interaction_check(self, interaction: discord.Interaction, /) -> bool:
        return can_post(interaction.channel)

    async def handle_name_submit(
        self, interaction: discord.Interaction, capy_id: int, raw_name: str
    ) -> None:
        if interaction.user.id != self.caller_id:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "🙏 Only the mission's caller may name its capybaras.",
                    ephemeral=True,
                )
            return
        outcome = await self.cog.commit_naming(
            guild_id=self.guild_id,
            user_id=self.caller_id,
            mission_id=self.offer.mission_id,
            capy_id=capy_id,
            raw_name=raw_name,
        )
        if not outcome.ok:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    f"⚠️ {outcome.message}", ephemeral=True
                )
            return
        self.offer.resolved = True
        self.naming_note = text.render_naming_confirmation(outcome)
        self.build()
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.edit_message(view=self, allowed_mentions=ui.NONE)

    async def handle_stay_unattached(self, interaction: discord.Interaction) -> None:
        if interaction.user.id != self.caller_id:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "🙏 Only the mission's caller may resolve this offer.",
                    ephemeral=True,
                )
            return
        if self.closed or self.offer.resolved:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.defer()
            return
        self.offer.resolved = True
        self.cog.clear_offer(self.guild_id, self.caller_id, self.offer.mission_id)
        self.naming_note = (
            "🙏🍃 **Unattached:** You left every pilgrim unnamed "
            "and preserved your karmic clarity."
        )
        self.build()
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.edit_message(view=self, allowed_mentions=ui.NONE)

    @override
    async def on_timeout(self) -> None:
        self.closed = True
        self.offer.resolved = True
        self.cog.clear_offer(self.guild_id, self.caller_id, self.offer.mission_id)
        self.build()
        msg = self.message
        gov = self._governor
        if msg is None or not can_post(msg.channel):
            if gov is not None and msg is not None:
                gov.release_lease(msg.id)
            return
        with contextlib.suppress(discord.HTTPException):
            await msg.edit(view=self, allowed_mentions=ui.NONE)
        if gov is not None:
            gov.release_lease(msg.id)


class Samsara(commands.Cog):
    """Persistent 6,767-capybara Wheel of Samsara ritual game."""

    def __init__(
        self,
        bot: commands.Bot,
        store: Store,
        rng: random.Random,
        clock: Callable[[], int] | None = None,
    ) -> None:
        super().__init__()
        self.bot = bot
        self.store = store
        self.rng = rng
        self.clock: Callable[[], int] = clock or (lambda: int(time.time()))
        self._locks: dict[int, asyncio.Lock] = {}
        self._worlds: dict[int, engine.SamsaraWorld] = {}
        self._offers: dict[tuple[int, int], NamingOffer] = {}

    def _lock_for(self, guild_id: int) -> asyncio.Lock:
        lock = self._locks.get(guild_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[guild_id] = lock
        return lock

    def _load_or_init_world(self, guild_id: int, now: int) -> engine.SamsaraWorld:
        cached = self._worlds.get(guild_id)
        if cached is not None:
            return cached
        rec = self.store.load_samsara_guild(guild_id)
        if rec is not None:
            world = engine.SamsaraWorld.from_blob(rec.state_blob)
        else:
            world = engine.new_world(guild_id, now, self.rng)
            self.store.save_samsara_guild(
                guild_id,
                world.epoch,
                world.to_blob(),
                now=now,
            )
        self._worlds[guild_id] = world
        return world

    def _owner_lookup(self, guild: discord.Guild | None) -> text.NameLookup:
        score_names: dict[int, str] = {}
        if guild is not None:
            for row in self.store.samsara_leaderboard(guild.id, limit=200):
                score_names[row.user_id] = row.display_name

        def lookup(user_id: int) -> str:
            if guild is not None:
                member = guild.get_member(user_id)
                if member is not None:
                    return member.display_name
            return score_names.get(user_id, f"Pilgrim {user_id % 10000:04d}")

        return lookup

    def clear_offer(self, guild_id: int, user_id: int, mission_id: int) -> None:
        key = (guild_id, user_id)
        offer = self._offers.get(key)
        if offer is not None and offer.mission_id == mission_id:
            self._offers.pop(key, None)

    async def commit_naming(
        self,
        *,
        guild_id: int,
        user_id: int,
        mission_id: int,
        capy_id: int,
        raw_name: str,
    ) -> engine.NameOutcome:
        now = self.clock()
        async with self._lock_for(guild_id):
            key = (guild_id, user_id)
            offer = self._offers.get(key)
            if offer is None or offer.mission_id != mission_id or offer.resolved:
                return engine.NameOutcome(
                    ok=False,
                    message="That mission's naming window is already closed.",
                )
            if capy_id not in offer.candidate_ids:
                return engine.NameOutcome(
                    ok=False,
                    message="That capybara was not offered on your mission.",
                )
            world = self._load_or_init_world(guild_id, now)
            outcome = engine.name_capybara(world, user_id, capy_id, raw_name)
            if outcome.ok:
                offer.resolved = True
                self._offers.pop(key, None)
                self.store.save_samsara_guild(
                    guild_id, world.epoch, world.to_blob(), now=now
                )
            return outcome

    def start_loop(self) -> None:
        if not self.nirvana_tick_loop.is_running():
            self.nirvana_tick_loop.start()

    def stop_loop(self) -> None:
        if self.nirvana_tick_loop.is_running():
            self.nirvana_tick_loop.cancel()

    @override
    async def cog_unload(self) -> None:
        self.stop_loop()

    @tasks.loop(seconds=TICK_POLL_SECONDS)
    async def nirvana_tick_loop(self) -> None:
        await self.poll_nirvana_waves()

    @nirvana_tick_loop.before_loop
    async def _before_nirvana_loop(self) -> None:
        await self.bot.wait_until_ready()

    async def poll_nirvana_waves(self) -> int:
        """Reconcile any elapsed 67-minute Nirvana waves for recently active guilds."""
        now = self.clock()
        current_epoch = engine.epoch_for(now)
        active = self.store.list_active_samsara_guilds(now - ACTIVE_GUILD_WINDOW)
        announced = 0
        for rec in active:
            if rec.epoch >= current_epoch:
                continue
            async with self._lock_for(rec.guild_id):
                world = self._load_or_init_world(rec.guild_id, now)
                if world.epoch >= current_epoch:
                    continue
                reports = engine.reconcile_epochs(world, now, self.rng)
                if not reports:
                    continue
                self.store.save_samsara_guild(
                    rec.guild_id,
                    world.epoch,
                    world.to_blob(),
                    now=now,
                )
            if rec.announce_channel_id is not None:
                sent = await self._announce_decree(
                    rec.guild_id, rec.announce_channel_id, reports, now
                )
                if sent:
                    announced += 1
        return announced

    async def _announce_decree(
        self,
        guild_id: int,
        channel_id: int,
        reports: tuple[engine.EpochReport, ...],
        now: int,
    ) -> bool:
        channel = self.bot.get_channel(channel_id)
        if channel is None or not can_post(channel):
            return False
        if not isinstance(channel, (discord.TextChannel, discord.Thread)):
            return False
        guild = self.bot.get_guild(guild_id)
        decree = text.render_epoch_decree(
            reports,
            owner_lookup=self._owner_lookup(guild),
            now=now,
        )
        if not decree:
            return False
        card = ui.card(decree, text.MESSIAH_COLOUR)
        try:
            await channel.send(view=card, allowed_mentions=ui.NONE)
            return True
        except discord.HTTPException:
            log.warning(
                "Could not post Samsara Nirvana decree to channel %s",
                channel_id,
                exc_info=True,
            )
            return False

    async def _render_inspection_text(
        self,
        guild: discord.Guild | None,
        guild_id: int,
        user_id: int,
        user_name: str,
        mode: str,
    ) -> tuple[str, int]:
        now = self.clock()
        async with self._lock_for(guild_id):
            world = self._load_or_init_world(guild_id, now)
            reports = engine.reconcile_epochs(world, now, self.rng)
            if reports:
                self.store.save_samsara_guild(
                    guild_id, world.epoch, world.to_blob(), now=now
                )
            lookup = self._owner_lookup(guild)
            next_wave = engine.next_epoch_at(now)
            if mode in ("board", "leaderboard", "lb", "top"):
                rows = self.store.samsara_leaderboard(guild_id, limit=12)
                caller_rank = self.store.samsara_user_rank(guild_id, user_id)
                gname = guild.name if guild is not None else "This Server"
                return (
                    text.render_leaderboard(
                        rows,
                        guild_name=gname,
                        epoch=world.epoch,
                        next_wave=next_wave,
                        caller_id=user_id,
                        caller_rank=caller_rank,
                    ),
                    text.MESSIAH_COLOUR,
                )
            if mode in ("tree", "hierarchy", "ranks", "rank"):
                snap = engine.hierarchy_snapshot(world)
                return (
                    text.render_hierarchy(snap, owner_lookup=lookup, now=now),
                    text.DEFAULT_COLOUR,
                )
            if mode in ("flock", "mine", "capys", "named"):
                owned = world.owned_by(user_id)
                return (
                    text.render_flock(owned, owner_name=user_name, now=now),
                    text.DEFAULT_COLOUR,
                )
            return (
                text.render_chronicle(
                    world.chronicle,
                    epoch=world.epoch,
                    owner_lookup=lookup,
                    now=now,
                ),
                text.SHADOW_COLOUR,
            )

    async def show_inspection_ephemeral(
        self, interaction: discord.Interaction, guild_id: int, mode: str
    ) -> None:
        if not can_post(interaction.channel):
            return
        body, colour = await self._render_inspection_text(
            interaction.guild,
            guild_id,
            interaction.user.id,
            interaction.user.display_name,
            mode,
        )
        card = ui.card(body, colour)
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.send_message(
                view=card, ephemeral=True, allowed_mentions=ui.NONE
            )

    async def _release_by_name(
        self, guild_id: int, user_id: int, raw_name: str
    ) -> engine.NameOutcome:
        query = engine.sanitise_capy_name(raw_name).casefold()
        if not query:
            return engine.NameOutcome(
                ok=False,
                message="Name the capybara to release, e.g. `?samsara release Gorb`.",
            )
        now = self.clock()
        async with self._lock_for(guild_id):
            world = self._load_or_init_world(guild_id, now)
            reconciled = engine.reconcile_epochs(world, now, self.rng)
            owned = world.owned_by(user_id)
            match = next(
                (a for a in owned if a.name is not None and a.name.casefold() == query),
                None,
            )
            if match is None:
                if reconciled:
                    self.store.save_samsara_guild(
                        guild_id, world.epoch, world.to_blob(), now=now
                    )
                return engine.NameOutcome(
                    ok=False,
                    message=f"You do not hold a live capybara named **{raw_name}**.",
                )
            outcome = engine.release_capybara(world, user_id, match.capy_id)
            self.store.save_samsara_guild(
                guild_id, world.epoch, world.to_blob(), now=now
            )
            return outcome

    async def _dispatch_mission(
        self,
        *,
        guild: discord.Guild,
        channel_id: int,
        user: discord.abc.User,
    ) -> tuple[
        SamsaraMissionView | ui.Card,
        tuple[engine.EpochReport, ...],
    ]:
        now = self.clock()
        async with self._lock_for(guild.id):
            world = self._load_or_init_world(guild.id, now)
            outcome = engine.run_mission(world, user.id, now, self.rng)
            if isinstance(outcome, engine.CooldownBlocked):
                if outcome.epoch_reports:
                    self.store.save_samsara_guild(
                        guild.id,
                        world.epoch,
                        world.to_blob(),
                        announce_channel_id=channel_id,
                        last_activity_at=now,
                        now=now,
                    )
                msg = text.render_cooldown(
                    outcome.retry_after, next_wave=engine.next_epoch_at(now)
                )
                return ui.card(msg, text.DEFAULT_COLOUR), outcome.epoch_reports

            is_new_best, prev_best = self.store.record_samsara_mission(
                guild_id=guild.id,
                epoch=world.epoch,
                state_blob=world.to_blob(),
                announce_channel_id=channel_id,
                user_id=user.id,
                display_name=user.display_name,
                hcs=outcome.hcs,
                mission_size=outcome.size,
                messiah_present=outcome.messiah_present,
                now=now,
            )
            rank_info = self.store.samsara_user_rank(guild.id, user.id)
            server_rank = rank_info[0] if rank_info is not None else None
            offer = NamingOffer(
                guild_id=guild.id,
                user_id=user.id,
                mission_id=outcome.mission_id,
                candidate_ids=frozenset(c.capy_id for c in outcome.candidates),
                expires_at=now + int(MISSION_CARD_TIMEOUT),
            )
            self._offers[(guild.id, user.id)] = offer
            lookup = self._owner_lookup(guild)
            view = SamsaraMissionView(
                self,
                guild_id=guild.id,
                caller_id=user.id,
                caller_name=user.display_name,
                result=outcome,
                offer=offer,
                owner_lookup=lookup,
                is_new_best=is_new_best,
                previous_best=prev_best,
                server_rank=server_rank,
            )
            return view, outcome.epoch_reports

    async def _send_view_ctx(
        self, ctx: commands.Context[Any], view: SamsaraMissionView | ui.Card
    ) -> None:
        if isinstance(view, ui.Card):
            await ui.show(ctx, view)
            return
        sent: discord.Message | None = None
        try:
            sent = await ctx.reply(view=view, allowed_mentions=ui.NONE)
        except discord.HTTPException:
            sent = None
        if sent is None:
            sent = await ctx.send(view=view, allowed_mentions=ui.NONE)
        view.message = sent
        gov = getattr(ctx.bot, "governor", None)
        if isinstance(gov, ChannelGovernor) and sent is not None:
            slot_key = getattr(ctx, "_capy_slot_key", None)
            if gov.track_bot_message(sent, leased=True, slot_key=slot_key):
                view._governor = gov

    @commands.guild_only()
    @commands.command(
        name="samsara",
        help=(
            "Send a capybara mission through the 6,767-seat wheel of samsara. "
            "Use `?samsara board`, `tree`, `flock`, `chronicle`, or `release <name>`."
        ),
    )
    async def samsara_cmd(
        self, ctx: commands.Context[commands.Bot], *, action: str = ""
    ) -> None:
        if ctx.guild is None:
            return
        parts = action.strip().split(maxsplit=1)
        sub = parts[0].casefold() if parts else ""
        rest = parts[1].strip() if len(parts) > 1 else ""

        if sub in (
            "board",
            "leaderboard",
            "lb",
            "top",
            "tree",
            "hierarchy",
            "ranks",
            "rank",
            "flock",
            "mine",
            "capys",
            "named",
            "chronicle",
            "log",
            "news",
        ):
            body, colour = await self._render_inspection_text(
                ctx.guild,
                ctx.guild.id,
                ctx.author.id,
                ctx.author.display_name,
                sub,
            )
            await ui.show(ctx, ui.card(body, colour))
            return

        if sub == "release":
            outcome = await self._release_by_name(ctx.guild.id, ctx.author.id, rest)
            icon = "🍃✨" if outcome.ok else "⚠️"
            await ui.show(
                ctx, ui.card(f"{icon} {outcome.message}", text.DEFAULT_COLOUR)
            )
            return

        view, reports = await self._dispatch_mission(
            guild=ctx.guild,
            channel_id=ctx.channel.id,
            user=ctx.author,
        )
        if reports:
            decree = text.render_epoch_decree(
                reports,
                owner_lookup=self._owner_lookup(ctx.guild),
                now=self.clock(),
            )
            if decree:
                await ui.show(ctx, ui.card(decree, text.MESSIAH_COLOUR), reply=False)
        await self._send_view_ctx(ctx, view)

    async def open_from_slash(
        self, interaction: discord.Interaction, mode: str = "mission"
    ) -> None:
        if interaction.guild is None or interaction.channel is None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "☸️ Run `/samsara` inside a server channel.", ephemeral=True
                )
            return
        if not can_post(interaction.channel):
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "🙏 Capyslop cannot post in this channel.", ephemeral=True
                )
            return
        if mode != "mission":
            await self.show_inspection_ephemeral(
                interaction, interaction.guild.id, mode
            )
            return

        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.defer()
        view, reports = await self._dispatch_mission(
            guild=interaction.guild,
            channel_id=interaction.channel.id,
            user=interaction.user,
        )
        if reports:
            decree = text.render_epoch_decree(
                reports,
                owner_lookup=self._owner_lookup(interaction.guild),
                now=self.clock(),
            )
            if decree:
                with contextlib.suppress(discord.HTTPException):
                    await interaction.followup.send(
                        view=ui.card(decree, text.MESSIAH_COLOUR),
                        allowed_mentions=ui.NONE,
                    )
        with contextlib.suppress(discord.HTTPException):
            sent = await interaction.followup.send(
                view=view, allowed_mentions=ui.NONE, wait=True
            )
            if isinstance(view, SamsaraMissionView):
                view.message = sent
