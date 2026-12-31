from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Sequence
from typing import override

import discord

from friendbot import quip_engine, ui
from friendbot.gameshow_types import MEDAL_ICONS, MEDAL_NAMES, can_post_in, trim_clean


class QuipVoteView(discord.ui.View):
    def __init__(
        self,
        matchup: quip_engine.DuelMatchup,
        answers: tuple[str, str],
        *,
        expected_voters: frozenset[int],
        base_content: str,
        timeout: float,
    ) -> None:
        super().__init__(timeout=timeout)
        self.matchup = matchup
        self.answers = answers
        self.expected_voters = frozenset(expected_voters)
        self.base_content = base_content
        self.votes: dict[int, int] = {}
        self.all_voted = asyncio.Event()
        self.message: discord.Message | None = None

        for label_prefix, author_id, ans in (
            ("🅰️", matchup.author_a, answers[0]),
            ("🅱️", matchup.author_b, answers[1]),
        ):
            btn: discord.ui.Button[QuipVoteView] = discord.ui.Button(
                label=trim_clean(f"{label_prefix} {ans}", 80),
                style=discord.ButtonStyle.primary
                if label_prefix == "🅰️"
                else discord.ButtonStyle.secondary,
            )
            btn.callback = self._make_cb(label_prefix, author_id)
            self.add_item(btn)

    def render_text(self) -> str:
        if self.expected_voters:
            done = len(self.expected_voters & set(self.votes))
            extra = len(set(self.votes) - self.expected_voters)
            aud = f" (+{extra} audience)" if extra else ""
            status = f"🗳️ Votes locked in: **{done}/{len(self.expected_voters)}**{aud}"
        else:
            status = f"🗳️ Audience votes so far: **{len(self.votes)}**"
        return f"{self.base_content}\n{status}"

    def _make_cb(self, tag: str, author_id: int):
        async def callback(interaction: discord.Interaction) -> None:
            if not can_post_in(interaction.channel):
                return
            uid = interaction.user.id
            if not self.matchup.can_vote(uid):
                with contextlib.suppress(discord.NotFound, discord.HTTPException):
                    await interaction.response.send_message(
                        "Sit tight — you're in this matchup! Let the room decide.",
                        ephemeral=True,
                    )
                return
            self.votes[uid] = author_id
            if self.expected_voters and self.expected_voters <= set(self.votes):
                self.all_voted.set()
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    f"Locked in your vote for **{tag}**!", ephemeral=True
                )
            if self.message is not None:
                with contextlib.suppress(discord.HTTPException):
                    await self.message.edit(content=self.render_text(), view=self)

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
        item: discord.ui.Item[QuipVoteView],
        /,
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            item,
            message="⚠️ That vote button hit a snag — try voting again.",
        )

    @override
    async def on_timeout(self) -> None:
        await ui.expire_view(self)


class QuipLastLashVoteView(discord.ui.View):
    """Ranked medal voting (🥇 Gold, 🥈 Silver, 🥉 Bronze) for The Last Lash."""

    def __init__(
        self,
        order: Sequence[int],
        answers: dict[int, str],
        *,
        expected_voters: frozenset[int],
        base_content: str,
        timeout: float,
    ) -> None:
        super().__init__(timeout=timeout)
        self.order = list(order)
        self.answers = dict(answers)
        self.expected_voters = frozenset(expected_voters)
        self.base_content = base_content
        self.ballots: dict[int, list[int]] = {}
        self.all_voted = asyncio.Event()
        self.message: discord.Message | None = None

        for idx, author_id in enumerate(self.order[:20], start=1):
            btn: discord.ui.Button[QuipLastLashVoteView] = discord.ui.Button(
                label=trim_clean(f"{idx}. {self.answers[author_id]}", 80),
                style=discord.ButtonStyle.secondary,
            )
            btn.callback = self._make_pick_cb(idx, author_id)
            self.add_item(btn)

        reset_btn: discord.ui.Button[QuipLastLashVoteView] = discord.ui.Button(
            label="🔄 Reset My Medals", style=discord.ButtonStyle.danger
        )
        reset_btn.callback = self._reset_cb
        self.add_item(reset_btn)

    def _medals_needed_for(self, voter_id: int) -> int:
        eligible = sum(1 for u in self.order if u != voter_id)
        return len(quip_engine.last_lash_medal_weights(eligible))

    def _is_complete(self, voter_id: int) -> bool:
        need = self._medals_needed_for(voter_id)
        return need > 0 and len(self.ballots.get(voter_id, ())) >= need

    def render_text(self) -> str:
        if self.expected_voters:
            done = sum(1 for u in self.expected_voters if self._is_complete(u))
            status = (
                f"🏅 Medal ballots locked in: **{done}/{len(self.expected_voters)}** "
                "(click answers in order for 🥇 🥈 🥉)"
            )
        else:
            status = f"🏅 Medal ballots cast: **{len(self.ballots)}**"
        return f"{self.base_content}\n{status}"

    def _medal_pick_error(
        self, uid: int, num: int, author_id: int, picks: list[int], need: int
    ) -> str | None:
        if uid == author_id:
            return "Nice try — you cannot award a medal to your own quip!"
        if author_id in picks:
            return (
                f"You already gave a medal to **#{num}**! "
                "Click **Reset My Medals** to redo."
            )
        if len(picks) >= need:
            return (
                "All your medals are already placed! "
                "Click **Reset My Medals** to change them."
            )
        return None

    def _format_medal_reply(
        self, num: int, rank: int, picks: list[int], need: int
    ) -> str:
        icon = MEDAL_ICONS[rank]
        medal_name = MEDAL_NAMES[rank]
        if len(picks) < need:
            next_icon = MEDAL_ICONS[len(picks)]
            next_name = MEDAL_NAMES[len(picks)]
            return (
                f"Awarded {icon} **{medal_name}** to **#{num}**! "
                f"Now pick your {next_icon} **{next_name}**."
            )
        summary = ", ".join(
            f"{MEDAL_ICONS[i]} #{self.order.index(u) + 1}" for i, u in enumerate(picks)
        )
        return (
            f"Awarded {icon} **{medal_name}** to **#{num}**! Ballot locked: {summary}"
        )

    def _make_pick_cb(self, num: int, author_id: int):
        async def callback(interaction: discord.Interaction) -> None:
            if not can_post_in(interaction.channel):
                return
            uid = interaction.user.id
            need = self._medals_needed_for(uid)
            picks = self.ballots.setdefault(uid, [])
            err = self._medal_pick_error(uid, num, author_id, picks, need)
            if err is not None:
                with contextlib.suppress(discord.NotFound, discord.HTTPException):
                    await interaction.response.send_message(err, ephemeral=True)
                return
            rank = len(picks)
            picks.append(author_id)
            if self.expected_voters and all(
                self._is_complete(u) for u in self.expected_voters
            ):
                self.all_voted.set()
            msg = self._format_medal_reply(num, rank, picks, need)
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(msg, ephemeral=True)
            if self.message is not None:
                with contextlib.suppress(discord.HTTPException):
                    await self.message.edit(content=self.render_text(), view=self)

        return callback

    async def _reset_cb(self, interaction: discord.Interaction) -> None:
        if not can_post_in(interaction.channel):
            return
        self.ballots.pop(interaction.user.id, None)
        with contextlib.suppress(discord.NotFound, discord.HTTPException):
            await interaction.response.send_message(
                "Cleared your medals — pick your 🥇 **Gold** first!", ephemeral=True
            )
        if self.message is not None:
            with contextlib.suppress(discord.HTTPException):
                await self.message.edit(content=self.render_text(), view=self)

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
        item: discord.ui.Item[QuipLastLashVoteView],
        /,
    ) -> None:
        await ui.handle_view_error(
            self,
            interaction,
            error,
            item,
            message="⚠️ That medal vote button hit a snag — try again.",
        )

    @override
    async def on_timeout(self) -> None:
        await ui.expire_view(self)
