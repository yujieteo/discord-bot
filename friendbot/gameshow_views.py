from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable, Sequence
from typing import override

import discord

from friendbot import bot_players, quip_engine, ui
from friendbot.gameshow_types import can_post_in, trim_clean
from friendbot.message_text import plural
from friendbot.quip_judge import clean_answer


class ChoiceVoteView(discord.ui.View):
    def __init__(
        self,
        labels: Sequence[str],
        *,
        timeout: float,
        expected_voters: Sequence[int] | frozenset[int] = (),
    ) -> None:
        super().__init__(timeout=timeout)
        self.picks: dict[int, int] = {}
        self.names: dict[int, str] = {}
        self.expected_voters = frozenset(expected_voters)
        self.all_voted = asyncio.Event()
        self.message: discord.Message | None = None
        for idx, label in enumerate(labels):
            btn: discord.ui.Button[ChoiceVoteView] = discord.ui.Button(
                label=trim_clean(label, 80),
                style=discord.ButtonStyle.primary
                if idx % 2 == 0
                else discord.ButtonStyle.secondary,
            )
            btn.callback = self._make_cb(idx, label)
            self.add_item(btn)

    def _make_cb(self, idx: int, label: str):
        async def callback(interaction: discord.Interaction) -> None:
            if not can_post_in(interaction.channel):
                return
            uid = interaction.user.id
            self.picks[uid] = idx
            self.names[uid] = interaction.user.display_name
            if self.expected_voters and self.expected_voters <= set(self.picks):
                self.all_voted.set()
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    f"Locked in **{label}**!", ephemeral=True
                )

        return callback

    @override
    async def interaction_check(self, interaction: discord.Interaction, /) -> bool:
        if not can_post_in(interaction.channel):
            return await ui.deny_interaction(
                interaction, "Capyslop isn't enabled in this channel."
            )
        return True

    @override
    async def on_error(
        self,
        interaction: discord.Interaction,
        error: Exception,
        item: discord.ui.Item[ChoiceVoteView],
        /,
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            item,
            message="⚠️ That vote button hit a snag — try clicking again.",
        )

    @override
    async def on_timeout(self) -> None:
        await ui.expire_view(self)


class QuipLobbyView(discord.ui.View):
    def __init__(
        self,
        *,
        host_id: int,
        host_name: str,
        vc_human_ids: set[int],
        rounds: int,
        timeout: float,
        initial_bots: Sequence[bot_players.BotContestant] = (),
        on_update: Callable[[dict[int, str]], None] | None = None,
    ) -> None:
        super().__init__(timeout=timeout)
        self.host_id = host_id
        self.vc_human_ids = set(vc_human_ids)
        self.rounds = rounds
        self.players: dict[int, str] = {host_id: host_name}
        self.bots: dict[int, bot_players.BotContestant] = {
            b.bot_id: b for b in initial_bots
        }
        self.on_update = on_update
        self.ready = asyncio.Event()
        self.message: discord.Message | None = None

    def all_players(self) -> dict[int, str]:
        combined = dict(self.players)
        for bid, bot in self.bots.items():
            combined[bid] = bot.display_name
        return combined

    def _notify_update(self) -> None:
        if self.on_update is not None:
            self.on_update(self.all_players())

    def render_text(self) -> str:
        humans = ", ".join(f"**{n}**" for n in self.players.values())
        bot_str = (
            "\nBots on stage: "
            + ", ".join(f"**{b.display_name}**" for b in self.bots.values())
            if self.bots
            else ""
        )
        vc_note = (
            f" ({len(self.players)}/{len(self.vc_human_ids)} in VC)"
            if len(self.vc_human_ids) > 1
            else ""
        )
        total_players = len(self.players) + len(self.bots)
        matchups_per_round = 1 if total_players <= 2 else total_players
        pace_note = (
            f"\n-# {matchups_per_round} matchups/round · "
            "Click **Join** to write quips or **+Bot** to add capybara rivals — "
            "everyone else in VC votes as the Live Audience!"
        )
        return (
            f"## 🎭 Live Quiplash — Join the Stage! ({plural(self.rounds, 'round')})\n"
            f"Humans in{vc_note}: {humans}{bot_str}{pace_note}"
        )

    @discord.ui.button(label="🎭 Join", style=discord.ButtonStyle.primary)
    async def join_btn(
        self,
        interaction: discord.Interaction,
        _button: discord.ui.Button[QuipLobbyView],
    ) -> None:
        if not can_post_in(interaction.channel):
            return
        uid = interaction.user.id
        self.players[uid] = clean_answer(interaction.user.display_name) or "Friend"
        if len(self.vc_human_ids) >= 2 and self.vc_human_ids <= set(self.players):
            self.ready.set()
        self._notify_update()
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.edit_message(
                content=self.render_text(), view=self
            )

    @discord.ui.button(label="🚪 Leave", style=discord.ButtonStyle.secondary)
    async def leave_btn(
        self,
        interaction: discord.Interaction,
        _button: discord.ui.Button[QuipLobbyView],
    ) -> None:
        if not can_post_in(interaction.channel):
            return
        uid = interaction.user.id
        if uid == self.host_id:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "You started the show — click **Start Now** or `?gameshow stop`!",
                    ephemeral=True,
                )
            return
        self.players.pop(uid, None)
        self._notify_update()
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.edit_message(
                content=self.render_text(), view=self
            )

    @discord.ui.button(label="🤖 +Bot", style=discord.ButtonStyle.secondary)
    async def add_bot_btn(
        self,
        interaction: discord.Interaction,
        _button: discord.ui.Button[QuipLobbyView],
    ) -> None:
        if not can_post_in(interaction.channel):
            return
        nxt = bot_players.pick_bots(1, exclude=self.bots)
        if not nxt:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "All 5 capybara bots are already on stage!", ephemeral=True
                )
            return
        bot = nxt[0]
        self.bots[bot.bot_id] = bot
        self._notify_update()
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.edit_message(
                content=self.render_text(), view=self
            )

    @discord.ui.button(label="🧹 Clear Bots", style=discord.ButtonStyle.secondary)
    async def clear_bots_btn(
        self,
        interaction: discord.Interaction,
        _button: discord.ui.Button[QuipLobbyView],
    ) -> None:
        if not can_post_in(interaction.channel):
            return
        self.bots.clear()
        self._notify_update()
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.edit_message(
                content=self.render_text(), view=self
            )

    @discord.ui.button(label="🚀 Start Now", style=discord.ButtonStyle.success)
    async def start_btn(
        self,
        interaction: discord.Interaction,
        _button: discord.ui.Button[QuipLobbyView],
    ) -> None:
        if not can_post_in(interaction.channel):
            return
        if interaction.user.id != self.host_id:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Only the host who started the show can launch early!",
                    ephemeral=True,
                )
            return
        self.ready.set()
        self._notify_update()
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.edit_message(
                content=self.render_text() + "\n✅ **Stage locked — starting now!**",
                view=None,
            )

    @override
    async def interaction_check(self, interaction: discord.Interaction, /) -> bool:
        if not can_post_in(interaction.channel):
            return await ui.deny_interaction(
                interaction, "Capyslop isn't enabled in this channel."
            )
        return True

    @override
    async def on_error(
        self,
        interaction: discord.Interaction,
        error: Exception,
        item: discord.ui.Item[QuipLobbyView],
        /,
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            item,
            message="⚠️ That Quiplash lobby button hit a snag — try again.",
        )

    @override
    async def on_timeout(self) -> None:
        await ui.expire_view(self)


class QuipAnswerModal(discord.ui.Modal):
    def __init__(
        self,
        *,
        title: str,
        prompt: str,
        existing: str,
        on_save: Callable[[int, str, str], Awaitable[str]],
    ) -> None:
        super().__init__(title=trim_clean(title, 45))
        self.on_save = on_save
        self.answer: discord.ui.TextInput[QuipAnswerModal] = discord.ui.TextInput(
            label=trim_clean(prompt, 45) or "Your funniest answer",
            placeholder=trim_clean(prompt, 100) or "Keep it punchy and safe for work!",
            default=existing[:100] if existing else None,
            max_length=100,
        )
        self.add_item(self.answer)

    @override
    async def on_submit(self, interaction: discord.Interaction) -> None:
        cleaned = clean_answer(self.answer.value)
        if not cleaned:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Give me an answer with words!", ephemeral=True
                )
            return
        try:
            await interaction.response.defer(ephemeral=True)
        except (discord.NotFound, discord.HTTPException):
            return
        name = clean_answer(interaction.user.display_name) or "Friend"
        reply = await self.on_save(interaction.user.id, name, cleaned)
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.followup.send(reply, ephemeral=True)

    @override
    async def on_error(
        self, interaction: discord.Interaction, error: Exception, /
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            message="⚠️ Could not save your quip — try submitting again.",
        )


class QuipPromptSheetView(discord.ui.View):
    """Ephemeral private sheet showing a player's full untruncated duel prompts."""

    def __init__(
        self,
        parent: QuipSubmitView,
        user_id: int,
        prompts: Sequence[tuple[int, str]],
        *,
        timeout: float,
    ) -> None:
        super().__init__(timeout=timeout)
        self.parent = parent
        self.user_id = user_id
        self.prompts = list(prompts)
        for idx, (matchup_id, prompt) in enumerate(self.prompts, start=1):
            answered = (matchup_id, user_id) in parent.answers
            btn: discord.ui.Button[QuipPromptSheetView] = discord.ui.Button(
                label=(
                    f"✅ Edit Prompt {idx}" if answered else f"✍️ Answer Prompt {idx}"
                ),
                style=(
                    discord.ButtonStyle.success
                    if answered
                    else discord.ButtonStyle.primary
                ),
            )
            btn.callback = self._make_cb(idx, matchup_id, prompt)
            self.add_item(btn)

    def _make_cb(self, idx: int, matchup_id: int, prompt: str):
        async def callback(interaction: discord.Interaction) -> None:
            if not can_post_in(interaction.channel):
                return
            if self.parent.closed:
                with contextlib.suppress(discord.NotFound, discord.HTTPException):
                    await interaction.response.send_message(
                        "Time's up — answers for this round are already locked!",
                        ephemeral=True,
                    )
                return
            existing = self.parent.answers.get((matchup_id, self.user_id), "")

            async def _save(uid: int, name: str, text: str) -> str:
                return await self.parent.record_answer(matchup_id, uid, name, text)

            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_modal(
                    QuipAnswerModal(
                        title=f"Secret Quip — Prompt {idx}/{len(self.prompts)}",
                        prompt=prompt,
                        existing=existing,
                        on_save=_save,
                    )
                )

        return callback

    @override
    async def interaction_check(self, interaction: discord.Interaction, /) -> bool:
        if not can_post_in(interaction.channel):
            return await ui.deny_interaction(
                interaction, "Capyslop isn't enabled in this channel."
            )
        return True

    @override
    async def on_error(
        self,
        interaction: discord.Interaction,
        error: Exception,
        item: discord.ui.Item[QuipPromptSheetView],
        /,
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            item,
            message="⚠️ Could not open that prompt — try tapping again.",
        )

    @override
    async def on_timeout(self) -> None:
        await ui.expire_view(self)


class QuipSubmitView(discord.ui.View):
    def __init__(
        self,
        *,
        assignments: dict[int, list[tuple[int, str]]],
        host_id: int,
        header: str,
        seconds: float,
        shared_prompt: str | None = None,
        timeout: float,
    ) -> None:
        super().__init__(timeout=timeout)
        self.assignments = {uid: list(items) for uid, items in assignments.items()}
        self.host_id = host_id
        self.header = header
        self.seconds = seconds
        self.shared_prompt = shared_prompt
        self.answers: dict[tuple[int, int], str] = {}
        self.names: dict[int, str] = {}
        self.skip_votes: set[int] = set()
        self.early_done = asyncio.Event()
        self.closed = False
        self.message: discord.Message | None = None

        main_label = (
            "✍️ Submit Final Quip"
            if shared_prompt is not None
            else "✍️ Get My Secret Prompts"
        )
        main_btn: discord.ui.Button[QuipSubmitView] = discord.ui.Button(
            label=main_label, style=discord.ButtonStyle.primary
        )
        main_btn.callback = self._open_prompts
        self.add_item(main_btn)

        skip_btn: discord.ui.Button[QuipSubmitView] = discord.ui.Button(
            label="⏭️ Skip Timer", style=discord.ButtonStyle.secondary
        )
        skip_btn.callback = self._skip_timer
        self.add_item(skip_btn)

    def finished_players(self) -> set[int]:
        done: set[int] = set()
        for uid, items in self.assignments.items():
            if items and all((mid, uid) in self.answers for mid, _ in items):
                done.add(uid)
        return done

    def render_text(self) -> str:
        done = len(self.finished_players())
        total_players = len(self.assignments)
        total_slots = sum(len(items) for items in self.assignments.values())
        filled_slots = len(self.answers)
        lines = [self.header]
        if self.shared_prompt is not None:
            lines.append(f"**{self.shared_prompt}**")
        else:
            per_player = (
                len(next(iter(self.assignments.values()))) if self.assignments else 0
            )
            lines.append(
                f"Each player has **{per_player} secret matchup"
                f"{'s' if per_player != 1 else ''}** — click below to see yours!"
            )
        lines.append(
            f"Progress: **{done}/{total_players} players locked in** "
            f"({filled_slots}/{total_slots} answers)"
        )
        if self.skip_votes:
            needed = quip_engine.skip_votes_needed(total_players)
            lines.append(f"-# Skip votes: {len(self.skip_votes)}/{needed} needed")
        lines.append(
            f"-# {int(self.seconds)}s to write • Auto-advances when everyone finishes"
        )
        return "\n".join(lines)

    async def _refresh_card(self) -> None:
        if self.message is None or self.closed:
            return
        with contextlib.suppress(discord.HTTPException):
            await self.message.edit(content=self.render_text(), view=self)

    async def record_answer(
        self, matchup_id: int, uid: int, name: str, text: str
    ) -> str:
        if self.closed:
            return "Time's up — answers for this round are already locked!"
        self.answers[(matchup_id, uid)] = text
        self.names[uid] = name
        assigned = self.assignments.get(uid, [])
        user_done = sum(1 for mid, _ in assigned if (mid, uid) in self.answers)
        all_players = set(self.assignments)
        if all_players and self.finished_players() >= all_players:
            self.early_done.set()
        await self._refresh_card()
        if user_done >= len(assigned):
            return (
                f"Locked in secretly! All **{user_done}/{len(assigned)}** of your "
                "prompts are ready."
            )
        return (
            f"Locked in secretly (**{user_done}/{len(assigned)}** done) — "
            "don't forget your other prompt!"
        )

    def _resolve_user_prompts(self, uid: int) -> list[tuple[int, str]] | None:
        assigned = self.assignments.get(uid)
        if not assigned and self.shared_prompt is not None:
            self.assignments[uid] = [(0, self.shared_prompt)]
            return self.assignments[uid]
        return assigned

    async def _open_prompts(self, interaction: discord.Interaction) -> None:
        if not can_post_in(interaction.channel):
            return
        if self.closed:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Submissions for this round are already closed!", ephemeral=True
                )
            return
        uid = interaction.user.id
        assigned = self._resolve_user_prompts(uid)
        if not assigned:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "You're in the **Live Audience** for this round — sit tight "
                    "and get ready to vote on every 1v1 matchup!",
                    ephemeral=True,
                )
            return
        if self.shared_prompt is not None:
            await self._send_shared_modal(interaction, uid, assigned[0])
            return
        sheet = QuipPromptSheetView(
            self, uid, assigned, timeout=max(30.0, self.seconds + 15)
        )
        prompt_lines = [
            f"🔒 **Your Secret Prompts** ({self.header.lstrip('# ')})",
            *(f"**{idx}.** {p}" for idx, (_, p) in enumerate(assigned, start=1)),
            "-# Only you can see this message. "
            "You can edit answers until time runs out!",
        ]
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.send_message(
                "\n".join(prompt_lines), view=sheet, ephemeral=True
            )

    async def _send_shared_modal(
        self,
        interaction: discord.Interaction,
        uid: int,
        item: tuple[int, str],
    ) -> None:
        mid, prompt = item
        existing = self.answers.get((mid, uid), "")

        async def _save(u: int, name: str, text: str) -> str:
            return await self.record_answer(mid, u, name, text)

        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.send_modal(
                QuipAnswerModal(
                    title="The Last Lash — Final Quip",
                    prompt=prompt,
                    existing=existing,
                    on_save=_save,
                )
            )

    async def _skip_timer(self, interaction: discord.Interaction) -> None:
        if not can_post_in(interaction.channel):
            return
        uid = interaction.user.id
        accepted, advance = quip_engine.can_skip_early(
            user_id=uid,
            host_id=self.host_id,
            joined_players=self.assignments,
            finished_players=self.finished_players(),
            skip_votes=self.skip_votes,
        )
        if not accepted:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Finish all your own prompts first before voting to skip "
                    "the timer!",
                    ephemeral=True,
                )
            return
        if advance:
            self.early_done.set()
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Timer skipped — moving straight to the voice readings!",
                    ephemeral=True,
                )
            await self._refresh_card()
            return
        needed = quip_engine.skip_votes_needed(len(self.assignments))
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.send_message(
                f"Skip vote recorded (**{len(self.skip_votes)}/{needed}** "
                "needed to advance early).",
                ephemeral=True,
            )
        await self._refresh_card()

    @override
    async def interaction_check(self, interaction: discord.Interaction, /) -> bool:
        if not can_post_in(interaction.channel):
            return await ui.deny_interaction(
                interaction, "Capyslop isn't enabled in this channel."
            )
        return True

    @override
    async def on_error(
        self,
        interaction: discord.Interaction,
        error: Exception,
        item: discord.ui.Item[QuipSubmitView],
        /,
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            item,
            message="⚠️ That prompt button hit a snag — try again.",
        )

    @override
    async def on_timeout(self) -> None:
        await ui.expire_view(self)
