"""Typed cross-cog protocols for Wordle, CapyWordle, and WordleAnalyse."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

import discord
from discord.ext import commands

from friendbot.capywordle_engine import CapyWordleGame


class CommandHandlerCog(Protocol):
    async def handle_command(
        self, ctx: commands.Context[commands.Bot], *, args: str = ""
    ) -> None: ...


class CapyWordleGamesCog(Protocol):
    @property
    def games(self) -> Mapping[int, CapyWordleGame]: ...


class WordleAnalyseCog(Protocol):
    async def post_analysis_for_game(
        self, interaction: discord.Interaction, game: object
    ) -> None: ...
