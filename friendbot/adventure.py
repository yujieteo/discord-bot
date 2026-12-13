"""Discord Cog, Components V2 cards, and Modals for The Sunken Bell of Reedmire.

Thin imperative shell over ``adventure_engine``, ``adventure_art``, and
``adventure_store``. Passcodes are entered exclusively via Discord Modals,
never echoed publicly, never logged, and every live play card is protected by
per-slot locking, owner verification, ``expected_turn``, and ``lease_gen``.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import random
import secrets
from pathlib import Path
from typing import Any, override

import discord
from discord.ext import commands

from friendbot import ui
from friendbot.adventure_art import render_adventure_frame, render_title_frame
from friendbot.adventure_engine import (
    AdventureState,
    CombatState,
    EndingState,
    StepRejected,
    StoryBeat,
    available_choices,
    can_bookmark,
    current_intent,
    current_monster,
    current_scene,
    new_run,
    render_prose,
    step_choice,
    step_combat,
)
from friendbot.adventure_store import (
    AdventureSaveRecord,
    DuplicatePasscodeError,
    InvalidPasscodeError,
    PasscodeFormatError,
    PasscodeRateLimiter,
    RateLimitedError,
    StaleSaveError,
    generate_passcode,
)
from friendbot.adventure_story import MOVES
from friendbot.limits import can_post
from friendbot.speculate import default_governor
from friendbot.storage import Store

log = logging.getLogger(__name__)

IMAGE_FILENAME = "adventure.png"
PLAY_TIMEOUT = 900.0
LAUNCHER_TIMEOUT = 300.0
MODAL_TIMEOUT = 300.0

RELIC_LABELS: dict[str, str] = {
    "lantern_lit": "🏮 Amber Lantern",
    "knows_chime": "🔔 Bell-Chime",
    "swift_foot": "🌫️ Swift Foot",
    "copper_wire": "🧵 Copper Wire",
    "brass_clapper": "⚱️ Brass Clapper",
    "tuning_fork": "🎶 Tuning Fork",
    "blessed_tide": "🌊 Tide Ward",
    "knows_true_name": "📜 Orin's Name",
    "bell_attuned": "✨ Bell Attuned",
    "reinforced_guard": "🛡️ Copper-Wrapped Oar",
    "wounded": "🩹 Wounded",
}

INTENT_ICON: dict[str, str] = {
    "attack": "🔴",
    "heavy": "🔶",
    "ward": "🔷",
    "hex": "🟣",
}


def _relic_summary(flags: frozenset[str]) -> str:
    items = [label for key, label in RELIC_LABELS.items() if key in flags]
    return ", ".join(items) if items else "Cedar Oar"


def _png_file(data: bytes) -> discord.File:
    return discord.File(io.BytesIO(data), filename=IMAGE_FILENAME)


def _guild_id_of(interaction_or_ctx: Any) -> int:
    guild = getattr(interaction_or_ctx, "guild", None)
    return int(guild.id) if guild is not None else 0


async def _send_ephemeral(interaction: discord.Interaction, text: str) -> None:
    with contextlib.suppress(discord.NotFound, discord.HTTPException):
        if interaction.response.is_done():
            await interaction.followup.send(
                text, ephemeral=True, allowed_mentions=ui.NONE
            )
        else:
            await interaction.response.send_message(
                text, ephemeral=True, allowed_mentions=ui.NONE
            )


def _format_play_body(state: AdventureState) -> tuple[str, int]:
    """Build markdown text and accent colour for the current adventure state."""
    relics = _relic_summary(state.flags)
    if isinstance(state.phase, StoryBeat):
        scene = current_scene(state)
        assert scene is not None
        prose = render_prose(state)
        body = "\n".join(
            [
                f"-# {scene.act}",
                f"## {scene.title}",
                prose,
                "",
                (
                    f"-# ❤️ {state.hp}/{state.max_hp} · ✨ Focus {state.focus}/3 · "
                    f"{relics} · Turn {state.turn} · Auto-saved"
                ),
            ]
        )
        return body, scene.storyboard.accent_hex

    if isinstance(state.phase, EndingState):
        scene = current_scene(state)
        assert scene is not None
        prose = render_prose(state)
        body = "\n".join(
            [
                f"-# {scene.act}",
                f"## {scene.title}",
                prose,
                "",
                (
                    f"-# Journey complete in {state.turn} turns · "
                    f"❤️ {state.hp}/{state.max_hp} · {relics}"
                ),
            ]
        )
        return body, scene.storyboard.accent_hex

    assert isinstance(state.phase, CombatState)
    combat = state.phase
    monster = current_monster(combat)
    intent = current_intent(combat)
    icon = INTENT_ICON.get(intent.kind, "🔴")
    exposed_note = (
        f" · ⚡ Exposed (+{combat.enemy_exposed} dmg)"
        if combat.enemy_exposed > 0
        else ""
    )
    mercy_ready = " ✨ READY TO SPARE!" if combat.mercy >= combat.mercy_target else ""
    move_lines = [
        f"- **{MOVES[mid].emoji} {MOVES[mid].label}** — {MOVES[mid].summary}"
        for mid in combat.hand
    ]
    body = "\n".join(
        [
            f"-# ⚔️ Encounter · Round {combat.round_num} · {monster.title}",
            f"## {monster.name}",
            combat.last_log,
            "",
            f"**Telegraphed Next Intent:** {icon} **{intent.label}**{exposed_note}",
            (
                f"**You:** ❤️ {state.hp}/{state.max_hp} · "
                f"✨ Focus {state.focus}/3 | "
                f"**{monster.name}:** 👹 {combat.enemy_hp}/{combat.enemy_max_hp} HP · "
                f"🛡️ {combat.enemy_guard} Guard · "
                f"🌿 Calm {combat.mercy}/{combat.mercy_target}{mercy_ready}"
            ),
            "",
            "**Dealt Move Buttons:**",
            *move_lines,
        ]
    )
    return body, monster.accent_hex


# ---------------------------------------------------------------------------
# Modals (zero-echo passcode entry)
# ---------------------------------------------------------------------------


class NewStoryModal(discord.ui.Modal):
    def __init__(self, cog: Adventure) -> None:
        super().__init__(title="Start a New Adventure Save", timeout=MODAL_TIMEOUT)
        self.cog = cog
        self.passcode_input: discord.ui.TextInput[NewStoryModal] = discord.ui.TextInput(
            label="Optional custom passcode (blank = auto)",
            placeholder="Leave empty for a memorable auto-generated passcode",
            required=False,
            max_length=64,
            style=discord.TextStyle.short,
        )
        self.add_item(self.passcode_input)

    @override
    async def on_submit(self, interaction: discord.Interaction) -> None:
        await self.cog.submit_new_story(interaction, self.passcode_input.value)


class LoadSaveModal(discord.ui.Modal):
    def __init__(self, cog: Adventure) -> None:
        super().__init__(title="Load Adventure Save by Passcode", timeout=MODAL_TIMEOUT)
        self.cog = cog
        self.passcode_input: discord.ui.TextInput[LoadSaveModal] = discord.ui.TextInput(
            label="Save passcode",
            placeholder="Enter your secret save passcode (e.g. REED-4821-MOSS-BELL)",
            required=True,
            min_length=4,
            max_length=64,
            style=discord.TextStyle.short,
        )
        self.add_item(self.passcode_input)

    @override
    async def on_submit(self, interaction: discord.Interaction) -> None:
        await self.cog.submit_load_save(interaction, self.passcode_input.value)


class BookmarkModal(discord.ui.Modal):
    def __init__(self, cog: Adventure, view: AdventurePlayView) -> None:
        super().__init__(
            title="Bookmark / Fork Save to New Passcode", timeout=MODAL_TIMEOUT
        )
        self.cog = cog
        self.play_view = view
        self.passcode_input: discord.ui.TextInput[BookmarkModal] = discord.ui.TextInput(
            label="New bookmark passcode (blank = auto)",
            placeholder="Clones your current story position under a new passcode",
            required=False,
            max_length=64,
            style=discord.TextStyle.short,
        )
        self.add_item(self.passcode_input)

    @override
    async def on_submit(self, interaction: discord.Interaction) -> None:
        await self.cog.submit_bookmark(
            interaction, self.play_view, self.passcode_input.value
        )


# ---------------------------------------------------------------------------
# Launcher View (Vault Entry Card)
# ---------------------------------------------------------------------------


class _NewStoryButton(discord.ui.Button["AdventureLauncherView"]):
    def __init__(self, cog: Adventure) -> None:
        super().__init__(
            label="New Story", emoji="✨", style=discord.ButtonStyle.primary
        )
        self.cog = cog

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        if not can_post(interaction.channel):
            return
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.send_modal(NewStoryModal(self.cog))


class _LoadSaveButton(discord.ui.Button["AdventureLauncherView"]):
    def __init__(self, cog: Adventure) -> None:
        super().__init__(
            label="Load Passcode", emoji="🔑", style=discord.ButtonStyle.secondary
        )
        self.cog = cog

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        if not can_post(interaction.channel):
            return
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.send_modal(LoadSaveModal(self.cog))


class AdventureLauncherView(discord.ui.LayoutView):
    """Vault launcher card with cover illustration and private modal triggers."""

    def __init__(self, cog: Adventure, *, warning: str = "") -> None:
        super().__init__(timeout=LAUNCHER_TIMEOUT)
        self.cog = cog
        self.warning = warning
        self.closed = False
        self.message: discord.Message | None = None
        self.build()

    def build(self) -> None:
        self.clear_items()
        lines = [
            "-# 📖 Visual Choose-Your-Own-Adventure · Passcode Save Vault",
            "## 🔔 The Sunken Bell of Reedmire",
            (
                "A branching illustrated folk-fantasy story with deck-dealt monster "
                "fights, telegraphed intents, and **passcode-bound saves**."
            ),
            (
                "- **✨ New Story** — starts a fresh run and issues a secret "
                "save passcode (only you see it)"
            ),
            (
                "- **🔑 Load Passcode** — resumes any saved run or bookmarked branch "
                "at its exact scene and turn"
            ),
        ]
        if self.warning:
            lines.extend(["", f"> ⚠️ {self.warning}"])
        parts: list[discord.ui.Item[AdventureLauncherView]] = [
            discord.ui.TextDisplay("\n".join(lines)),
            discord.ui.MediaGallery(
                discord.MediaGalleryItem(f"attachment://{IMAGE_FILENAME}")
            ),
        ]
        if not self.closed:
            parts.append(discord.ui.Separator(visible=False))
            parts.append(
                discord.ui.ActionRow(
                    _NewStoryButton(self.cog),
                    _LoadSaveButton(self.cog),
                )
            )
        self.add_item(discord.ui.Container(*parts, accent_colour=0xC88A3B))

    @override
    async def interaction_check(self, interaction: discord.Interaction, /) -> bool:
        return can_post(interaction.channel)

    @override
    async def on_timeout(self) -> None:
        self.closed = True
        self.build()
        message = self.message
        if message is None or not can_post(message.channel):
            return
        with contextlib.suppress(discord.HTTPException):
            await message.edit(view=self, allowed_mentions=ui.NONE)


# ---------------------------------------------------------------------------
# Live Play View (Story Beat / Combat Arena / Ending Card)
# ---------------------------------------------------------------------------


class _StoryChoiceButton(discord.ui.Button["AdventurePlayView"]):
    def __init__(
        self,
        *,
        choice_id: str,
        label: str,
        emoji: str,
        expected_turn: int,
        expected_lease: int,
        highlighted: bool,
    ) -> None:
        super().__init__(
            label=label[: ui.BUTTON],
            emoji=emoji or None,
            style=discord.ButtonStyle.primary
            if highlighted
            else discord.ButtonStyle.secondary,
        )
        self.choice_id = choice_id
        self.expected_turn = expected_turn
        self.expected_lease = expected_lease

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        if self.view is None:
            return
        await self.view.cog.handle_story_choice(
            interaction,
            self.view,
            self.choice_id,
            expected_turn=self.expected_turn,
            expected_lease=self.expected_lease,
        )


class _CombatActionButton(discord.ui.Button["AdventurePlayView"]):
    def __init__(
        self,
        *,
        action_id: str,
        label: str,
        emoji: str,
        style: discord.ButtonStyle,
        expected_turn: int,
        expected_lease: int,
        disabled: bool = False,
    ) -> None:
        super().__init__(
            label=label[: ui.BUTTON],
            emoji=emoji or None,
            style=style,
            disabled=disabled,
        )
        self.action_id = action_id
        self.expected_turn = expected_turn
        self.expected_lease = expected_lease

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        if self.view is None:
            return
        await self.view.cog.handle_combat_action(
            interaction,
            self.view,
            self.action_id,
            expected_turn=self.expected_turn,
            expected_lease=self.expected_lease,
        )


class _BookmarkButton(discord.ui.Button["AdventurePlayView"]):
    def __init__(self) -> None:
        super().__init__(
            label="Bookmark Fork", emoji="🔖", style=discord.ButtonStyle.secondary
        )

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        if self.view is None or not can_post(interaction.channel):
            return
        if not await self.view.verify_owner(interaction):
            return
        if not can_bookmark(self.view.state):
            await _send_ephemeral(
                interaction, "Bookmarking is available at story scenes between battles."
            )
            return
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.send_modal(
                BookmarkModal(self.view.cog, self.view)
            )


class _JournalButton(discord.ui.Button["AdventurePlayView"]):
    def __init__(self) -> None:
        super().__init__(
            label="Journal", emoji="📜", style=discord.ButtonStyle.secondary
        )

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        if self.view is None or not can_post(interaction.channel):
            return
        entries = self.view.state.journal or ("No entries yet.",)
        lines = [f"- {entry}" for entry in entries]
        await _send_ephemeral(
            interaction,
            f"**Journey Log (Turn {self.view.state.turn})**\n" + "\n".join(lines),
        )


class _SwitchSaveButton(discord.ui.Button["AdventurePlayView"]):
    def __init__(self, *, new_story: bool = False) -> None:
        super().__init__(
            label="New Story" if new_story else "Load Passcode",
            emoji="✨" if new_story else "🔑",
            style=discord.ButtonStyle.primary
            if new_story
            else discord.ButtonStyle.secondary,
        )
        self.new_story = new_story

    @override
    async def callback(self, interaction: discord.Interaction) -> None:
        if self.view is None or not can_post(interaction.channel):
            return
        modal: discord.ui.Modal = (
            NewStoryModal(self.view.cog)
            if self.new_story
            else LoadSaveModal(self.view.cog)
        )
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.send_modal(modal)


class AdventurePlayView(discord.ui.LayoutView):
    """Single-message live illustrated card bound to one passcode save lease."""

    def __init__(self, cog: Adventure, record: AdventureSaveRecord) -> None:
        super().__init__(timeout=PLAY_TIMEOUT)
        self.cog = cog
        self.slot_id = record.slot_id
        self.guild_id = record.guild_id
        self.owner_user_id = record.owner_user_id
        self.version = record.version
        self.lease_gen = record.lease_gen
        self.state = record.state
        self.closed = False
        self.message: discord.Message | None = None
        self.build()

    async def verify_owner(self, interaction: discord.Interaction) -> bool:
        if interaction.user.id != self.owner_user_id:
            await _send_ephemeral(
                interaction,
                "Only the player holding this save's active lease can click "
                "these buttons. Use **Load Passcode** or `?adventure` to open "
                "your own save.",
            )
            return False
        return True

    def _control_rows(self) -> list[discord.ui.ActionRow[AdventurePlayView]]:
        if self.closed:
            return []
        turn = self.state.turn
        lease = self.lease_gen
        rows: list[discord.ui.ActionRow[AdventurePlayView]] = []

        if isinstance(self.state.phase, StoryBeat):
            choices = available_choices(self.state)
            choice_btns: list[discord.ui.Button[AdventurePlayView]] = [
                _StoryChoiceButton(
                    choice_id=c.id,
                    label=c.label,
                    emoji=c.emoji,
                    expected_turn=turn,
                    expected_lease=lease,
                    highlighted=bool(c.requires_all),
                )
                for c in choices[: ui.ROW]
            ]
            if choice_btns:
                rows.append(discord.ui.ActionRow(*choice_btns))
            rows.append(
                discord.ui.ActionRow(
                    _BookmarkButton(),
                    _JournalButton(),
                    _SwitchSaveButton(new_story=False),
                )
            )
            return rows

        if isinstance(self.state.phase, CombatState):
            combat = self.state.phase
            move_btns: list[discord.ui.Button[AdventurePlayView]] = []
            for mid in combat.hand[: ui.ROW]:
                move = MOVES[mid]
                style = (
                    discord.ButtonStyle.danger
                    if move.role == "attack"
                    else (
                        discord.ButtonStyle.primary
                        if move.role == "defense"
                        else discord.ButtonStyle.secondary
                    )
                )
                move_btns.append(
                    _CombatActionButton(
                        action_id=mid,
                        label=move.label,
                        emoji=move.emoji,
                        style=style,
                        expected_turn=turn,
                        expected_lease=lease,
                    )
                )
            if move_btns:
                rows.append(discord.ui.ActionRow(*move_btns))

            can_spare = combat.mercy >= combat.mercy_target
            spare_label = (
                "Spare / Unbind!"
                if can_spare
                else f"Calm {combat.mercy}/{combat.mercy_target}"
            )
            rows.append(
                discord.ui.ActionRow(
                    _CombatActionButton(
                        action_id="spare",
                        label=spare_label,
                        emoji="🕊️",
                        style=discord.ButtonStyle.success
                        if can_spare
                        else discord.ButtonStyle.secondary,
                        expected_turn=turn,
                        expected_lease=lease,
                        disabled=not can_spare,
                    ),
                    _CombatActionButton(
                        action_id="flee",
                        label="Flee (-3 HP)",
                        emoji="🏃",
                        style=discord.ButtonStyle.secondary,
                        expected_turn=turn,
                        expected_lease=lease,
                    ),
                    _SwitchSaveButton(new_story=False),
                )
            )
            return rows

        # EndingState
        rows.append(
            discord.ui.ActionRow(
                _SwitchSaveButton(new_story=True),
                _SwitchSaveButton(new_story=False),
                _JournalButton(),
            )
        )
        return rows

    def build(self) -> None:
        self.clear_items()
        body, accent = _format_play_body(self.state)
        parts: list[discord.ui.Item[AdventurePlayView]] = [
            discord.ui.TextDisplay(body),
            discord.ui.MediaGallery(
                discord.MediaGalleryItem(f"attachment://{IMAGE_FILENAME}")
            ),
        ]
        controls = self._control_rows()
        if controls:
            parts.append(discord.ui.Separator(visible=False))
            parts.extend(controls)
        self.add_item(discord.ui.Container(*parts, accent_colour=accent))

    @override
    async def interaction_check(self, interaction: discord.Interaction, /) -> bool:
        return can_post(interaction.channel)

    @override
    async def on_timeout(self) -> None:
        self.closed = True
        self.build()
        self.cog.release_view(self)
        message = self.message
        if message is None or not can_post(message.channel):
            return
        with contextlib.suppress(discord.HTTPException):
            await message.edit(view=self, allowed_mentions=ui.NONE)


async def close_adventure_view(
    view: AdventurePlayView | AdventureLauncherView,
) -> None:
    """Stop a live adventure view and strip its buttons on Discord."""
    view.stop()
    await view.on_timeout()


# ---------------------------------------------------------------------------
# Adventure Cog
# ---------------------------------------------------------------------------


class Adventure(commands.Cog):
    """Passcode-gated illustrated Choose-Your-Own-Adventure with monster combat."""

    def __init__(
        self,
        store: Store,
        rng: random.Random | None = None,
        *,
        rate_limiter: PasscodeRateLimiter | None = None,
        pepper: bytes | None = None,
        plates_dir: Path | None = None,
    ) -> None:
        super().__init__()
        self.store = store
        self.rng = rng if rng is not None else secrets.SystemRandom()
        self.rate_limiter = (
            rate_limiter if rate_limiter is not None else PasscodeRateLimiter()
        )
        self.pepper = pepper
        self.plates_dir = plates_dir
        self._active_views: dict[str, AdventurePlayView] = {}
        self._slot_locks: dict[str, asyncio.Lock] = {}

    def _slot_lock(self, slot_id: str) -> asyncio.Lock:
        lock = self._slot_locks.get(slot_id)
        if lock is None:
            lock = asyncio.Lock()
            self._slot_locks[slot_id] = lock
        return lock

    def release_view(self, view: AdventurePlayView) -> None:
        if self._active_views.get(view.slot_id) is view:
            self._active_views.pop(view.slot_id, None)
            default_governor().cancel_scope(self._spec_scope(view.slot_id))

    @override
    async def cog_unload(self) -> None:
        for slot_id in list(self._active_views):
            default_governor().cancel_scope(self._spec_scope(slot_id))

    def _spec_scope(self, slot_id: str) -> str:
        return f"adventure:{slot_id}"

    @staticmethod
    def _spec_epoch(lease_gen: int, turn: int) -> int:
        return (lease_gen << 20) | (turn & 0xFFFFF)

    @staticmethod
    def _spec_key(
        slot_id: str, lease_gen: int, turn: int, kind: str, action_id: str
    ) -> str:
        return f"adventure:{slot_id}:{lease_gen}:{turn}:{kind}:{action_id}"

    def _schedule_next_frames(self, view: AdventurePlayView) -> None:
        """Purely speculatively pre-render next choice/combat PNG frames (no DB I/O)."""
        if view.closed:
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        state = view.state
        scope = self._spec_scope(view.slot_id)
        epoch = self._spec_epoch(view.lease_gen, state.turn)
        gov = default_governor()
        candidates: list[tuple[str, str, AdventureState]] = []
        if isinstance(state.phase, StoryBeat):
            for choice in available_choices(state)[: ui.ROW]:
                res = step_choice(state, choice.id, expected_turn=state.turn)
                if not isinstance(res, StepRejected):
                    candidates.append(("choice", choice.id, res.state))
        elif isinstance(state.phase, CombatState):
            combat = state.phase
            actions: list[str] = list(combat.hand[: ui.ROW])
            if combat.mercy >= combat.mercy_target:
                actions.append("spare")
            actions.append("flee")
            for act_id in actions:
                res = step_combat(state, act_id, expected_turn=state.turn)
                if not isinstance(res, StepRejected):
                    candidates.append(("combat", act_id, res.state))
        for kind, act_id, next_state in candidates:
            key = self._spec_key(view.slot_id, view.lease_gen, state.turn, kind, act_id)
            gov.submit(
                "adventure.next_frame",
                key,
                lambda st=next_state: asyncio.to_thread(
                    render_adventure_frame, st, plates_dir=self.plates_dir
                ),
                scope=scope,
                epoch=epoch,
                resource="adventure_art",
                ttl_s=PLAY_TIMEOUT,
            )

    async def _register_leased_view(self, view: AdventurePlayView) -> None:
        prior = self._active_views.get(view.slot_id)
        self._active_views[view.slot_id] = view
        default_governor().cancel_scope(self._spec_scope(view.slot_id))
        if prior is not None and prior is not view:
            await close_adventure_view(prior)

    async def _post_play_card(
        self,
        interaction: discord.Interaction,
        record: AdventureSaveRecord,
        *,
        ephemeral_notice: str,
    ) -> AdventurePlayView:
        png = render_adventure_frame(record.state, plates_dir=self.plates_dir)
        view = AdventurePlayView(self, record)
        await self._register_leased_view(view)
        await _send_ephemeral(interaction, ephemeral_notice)
        channel = interaction.channel
        if channel is not None and can_post(channel):
            send_fn: Any = getattr(channel, "send", None)
            if send_fn is not None:
                try:
                    view.message = await send_fn(
                        view=view,
                        file=_png_file(png),
                        allowed_mentions=ui.NONE,
                    )
                except discord.HTTPException:
                    log.warning("Failed to post adventure play card", exc_info=True)
        self._schedule_next_frames(view)
        return view

    async def open_launcher_from_slash(self, interaction: discord.Interaction) -> None:
        if not can_post(interaction.channel):
            return
        view = AdventureLauncherView(self)
        png = render_title_frame()
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.send_message(
                view=view,
                file=_png_file(png),
                allowed_mentions=ui.NONE,
            )
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                view.message = await interaction.original_response()

    @commands.command(
        name="adventure",
        aliases=("cyoa", "quest"),
        usage="[passcode]",
        brief="Play an illustrated Choose-Your-Own-Adventure with passcode saves.",
    )
    async def adventure(
        self,
        ctx: commands.Context[commands.Bot],
        *,
        extra: str = "",
    ) -> None:
        """Open the Reedmire adventure vault card and enter passcodes privately."""
        if not can_post(ctx.channel):
            return
        warning = ""
        if extra.strip():
            # Never echo user-typed text in case they typed a secret passcode in chat
            with contextlib.suppress(discord.Forbidden, discord.HTTPException):
                await ctx.message.delete()
            warning = (
                "Do not type passcodes in public chat — use the private "
                "**New Story** or **Load Passcode** buttons below."
            )
        view = AdventureLauncherView(self, warning=warning)
        png = render_title_frame()
        try:
            view.message = await ctx.reply(
                view=view,
                file=_png_file(png),
                allowed_mentions=ui.NONE,
            )
        except discord.HTTPException:
            view.message = await ctx.send(
                view=view,
                file=_png_file(png),
                allowed_mentions=ui.NONE,
            )

    async def submit_new_story(
        self, interaction: discord.Interaction, raw_passcode: str
    ) -> AdventurePlayView | None:
        if not can_post(interaction.channel):
            return None
        guild_id = _guild_id_of(interaction)
        user_id = int(interaction.user.id)
        passcode = raw_passcode.strip() or generate_passcode(self.rng)
        seed = secrets.token_hex(8)
        state = new_run(seed)
        try:
            record = self.store.create_adventure_save(
                guild_id=guild_id,
                user_id=user_id,
                passcode=passcode,
                state=state,
                pepper=self.pepper,
            )
        except (PasscodeFormatError, DuplicatePasscodeError) as exc:
            await _send_ephemeral(interaction, str(exc))
            return None

        notice = (
            f"🔐 **New Adventure Save Created**\n"
            f"Your private save passcode: `{passcode}`\n"
            "Keep this passcode safe — enter it anytime via **Load Passcode** "
            "to resume or hand off this exact playthrough."
        )
        return await self._post_play_card(interaction, record, ephemeral_notice=notice)

    async def submit_load_save(
        self, interaction: discord.Interaction, raw_passcode: str
    ) -> AdventurePlayView | None:
        if not can_post(interaction.channel):
            return None
        guild_id = _guild_id_of(interaction)
        user_id = int(interaction.user.id)
        try:
            record = self.store.load_adventure_save(
                guild_id=guild_id,
                user_id=user_id,
                passcode=raw_passcode,
                rate_limiter=self.rate_limiter,
                pepper=self.pepper,
            )
        except RateLimitedError as exc:
            await _send_ephemeral(
                interaction,
                "Too many failed passcode attempts — "
                f"please wait {int(exc.retry_after)}s.",
            )
            return None
        except InvalidPasscodeError:
            await _send_ephemeral(interaction, "No save matched that passcode.")
            return None

        notice = (
            f"🔑 **Save Loaded:** {record.scene_title} (Turn {record.turn}). "
            "Any older live card for this save has been closed."
        )
        return await self._post_play_card(interaction, record, ephemeral_notice=notice)

    async def submit_bookmark(
        self,
        interaction: discord.Interaction,
        view: AdventurePlayView,
        raw_passcode: str,
    ) -> AdventureSaveRecord | None:
        if not can_post(interaction.channel):
            return None
        if not await view.verify_owner(interaction):
            return None
        lock = self._slot_lock(view.slot_id)
        async with lock:
            if view.closed or self._active_views.get(view.slot_id) is not view:
                await _send_ephemeral(interaction, "This card is no longer active.")
                return None
            if not can_bookmark(view.state):
                await _send_ephemeral(
                    interaction, "Bookmarking is only available during story scenes."
                )
                return None
            passcode = raw_passcode.strip() or generate_passcode(self.rng)
            try:
                forked = self.store.fork_adventure_save(
                    guild_id=view.guild_id,
                    user_id=int(interaction.user.id),
                    new_passcode=passcode,
                    state=view.state,
                    pepper=self.pepper,
                )
            except (PasscodeFormatError, DuplicatePasscodeError) as exc:
                await _send_ephemeral(interaction, str(exc))
                return None

        await _send_ephemeral(
            interaction,
            f"🔖 **Bookmark Fork Created**\n"
            f"Cloned **{forked.scene_title}** (Turn {forked.turn}) into new passcode: "
            f"`{passcode}`\nYour current save remains untouched.",
        )
        return forked

    async def handle_story_choice(
        self,
        interaction: discord.Interaction,
        view: AdventurePlayView,
        choice_id: str,
        *,
        expected_turn: int,
        expected_lease: int,
    ) -> bool:
        return await self._apply_turn(
            interaction,
            view,
            expected_turn=expected_turn,
            expected_lease=expected_lease,
            stepper=lambda st: step_choice(st, choice_id, expected_turn=expected_turn),
            action_key=("choice", choice_id),
        )

    async def handle_combat_action(
        self,
        interaction: discord.Interaction,
        view: AdventurePlayView,
        action_id: str,
        *,
        expected_turn: int,
        expected_lease: int,
    ) -> bool:
        return await self._apply_turn(
            interaction,
            view,
            expected_turn=expected_turn,
            expected_lease=expected_lease,
            stepper=lambda st: step_combat(st, action_id, expected_turn=expected_turn),
            action_key=("combat", action_id),
        )

    async def _apply_turn(
        self,
        interaction: discord.Interaction,
        view: AdventurePlayView,
        *,
        expected_turn: int,
        expected_lease: int,
        stepper: Any,
        action_key: tuple[str, str] | None = None,
    ) -> bool:
        if not can_post(interaction.channel):
            return False
        if not await view.verify_owner(interaction):
            return False

        lock = self._slot_lock(view.slot_id)
        async with lock:
            if (
                view.closed
                or self._active_views.get(view.slot_id) is not view
                or view.lease_gen != expected_lease
                or view.state.turn != expected_turn
            ):
                await _send_ephemeral(
                    interaction,
                    "That button is out of date — use the newest card or "
                    "reload your passcode.",
                )
                return False

            result = stepper(view.state)
            if isinstance(result, StepRejected):
                await _send_ephemeral(interaction, result.reason)
                return False

            try:
                saved = self.store.commit_adventure_save(
                    slot_id=view.slot_id,
                    expected_version=view.version,
                    expected_lease=view.lease_gen,
                    state=result.state,
                )
            except StaleSaveError as exc:
                await close_adventure_view(view)
                await _send_ephemeral(interaction, str(exc))
                return False

            view.state = saved.state
            view.version = saved.version
            png: bytes | None = None
            scope = self._spec_scope(view.slot_id)
            prev_epoch = self._spec_epoch(expected_lease, expected_turn)
            if action_key is not None:
                spec_key = self._spec_key(
                    view.slot_id,
                    expected_lease,
                    expected_turn,
                    action_key[0],
                    action_key[1],
                )
                got = await default_governor().consume(
                    spec_key, scope=scope, expected_epoch=prev_epoch
                )
                if isinstance(got, bytes) and got:
                    png = got
            default_governor().cancel_scope(scope)
            if png is None:
                png = render_adventure_frame(view.state, plates_dir=self.plates_dir)
            view.build()

        file = _png_file(png)
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            if not interaction.response.is_done():
                await interaction.response.edit_message(
                    view=view,
                    attachments=[file],
                    allowed_mentions=ui.NONE,
                )
            else:
                await interaction.edit_original_response(
                    view=view,
                    attachments=[file],
                    allowed_mentions=ui.NONE,
                )
        self._schedule_next_frames(view)
        return True
