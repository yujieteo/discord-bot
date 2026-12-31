import contextlib
import logging
from collections.abc import Awaitable, Callable
from typing import TypeVar

import discord
from discord import app_commands
from discord.ext import commands

from friendbot import ui
from friendbot.ask import Ask
from friendbot.capywordle import CapyWordle
from friendbot.channel_governor import AdmissionDecision, ChannelGovernor
from friendbot.clips import Clips
from friendbot.cryptic import Cryptic
from friendbot.gameshow import GameShow
from friendbot.hub import Hub
from friendbot.imagegen import Draw
from friendbot.karaoke import Karaoke
from friendbot.limits import can_post
from friendbot.music import Music
from friendbot.search import Search
from friendbot.slash_games import (
    ANALYSE_HARD_CHOICES,
    CAPY_CHOICES,
    CAPYWORDLE_MODE_CHOICES,
    WORDLE_PRESET_CHOICES,
    SlashGamesMixin,
)
from friendbot.slash_media import (
    CHOIR_STYLE_CHOICES,
    FILTER_CHOICES,
    OUTPUT_CHOICES,
    PARODY_SONG_CHOICES,
    POPULAR_LANGUAGES,
    SING_STYLE_CHOICES,
    VOICE_PRESET_CHOICES,
    SlashMediaMixin,
    build_flag_prefix,
    call_cmd,
    language_autocomplete,
    parody_song_autocomplete,
)
from friendbot.slash_tools import SlashToolsMixin, _send_card_followup
from friendbot.tts import TTS
from friendbot.wordle import Wordle
from friendbot.wordle_analyse import WordleAnalyse

__all__ = [
    "ANALYSE_HARD_CHOICES",
    "CAPYWORDLE_MODE_CHOICES",
    "CAPY_CHOICES",
    "CHOIR_STYLE_CHOICES",
    "FILTER_CHOICES",
    "OUTPUT_CHOICES",
    "PARODY_SONG_CHOICES",
    "POPULAR_LANGUAGES",
    "SING_STYLE_CHOICES",
    "VOICE_PRESET_CHOICES",
    "WORDLE_PRESET_CHOICES",
    "Slash",
    "_send_card_followup",
    "build_flag_prefix",
    "call_cmd",
    "language_autocomplete",
    "parody_song_autocomplete",
]

log = logging.getLogger(__name__)
_T = TypeVar("_T")


def _bind_attr(target: object, name: str, value: object) -> None:
    setattr(target, name, value)


async def _ephemeral(interaction: discord.Interaction, msg: str) -> None:
    with contextlib.suppress(discord.NotFound, discord.HTTPException):
        await interaction.response.send_message(msg, ephemeral=True)


def _command_name(interaction: discord.Interaction, default: str = "slash") -> str:
    cmd_obj = interaction.command
    return (
        getattr(cmd_obj, "qualified_name", None)
        or getattr(cmd_obj, "name", None)
        or (str(cmd_obj) if cmd_obj else default)
    )


def _format_error_message(
    error: app_commands.AppCommandError,
    original: Exception,
    cmd_name: str,
) -> str:
    if isinstance(error, app_commands.CommandOnCooldown):
        wait = max(1, round(error.retry_after))
        return f"Slow down — try again in {wait}s."
    if isinstance(error, app_commands.CheckFailure):
        return str(error) or "You can't use that command here."
    if isinstance(error, app_commands.TransformerError):
        return "I couldn't read one of those options — check the values and try again."
    log.error(
        "Slash command %s failed",
        cmd_name,
        exc_info=(type(original), original, original.__traceback__),
    )
    return "Something went wrong — please try again."


class Slash(SlashMediaMixin, SlashGamesMixin, SlashToolsMixin):
    def __init__(
        self,
        bot: commands.Bot,
        *,
        hub: Hub,
        ask: Ask,
        draw: Draw,
        tts: TTS,
        music: Music,
        karaoke: Karaoke | None = None,
        gameshow: GameShow,
        wordle: Wordle,
        capywordle: CapyWordle | None = None,
        wordle_analyse: WordleAnalyse | None = None,
        cryptic: Cryptic | None = None,
        clips: Clips | None = None,
        search: Search | None = None,
    ) -> None:
        super().__init__()
        self.bot = bot
        self.hub = hub
        self.ask = ask
        self.draw = draw
        self.tts = tts
        self.music = music
        self.karaoke = karaoke
        self.gameshow = gameshow
        self.wordle = wordle
        self.capywordle = capywordle
        self.wordle_analyse = wordle_analyse
        self.cryptic = cryptic
        self.clips = clips
        self.search = search
        self._ctx_menus: list[app_commands.ContextMenu] = []
        for enabled, name, cb in (
            (clips is not None, "Save as Clip", self._ctx_save_clip),
            (search is not None, "Debug Render", self._ctx_debug_render),
        ):
            if enabled:
                menu = app_commands.ContextMenu(name=name, callback=cb)
                self._ctx_menus.append(menu)
                self.bot.tree.add_command(menu)
        self._prev_tree_on_error = self.bot.tree.on_error
        self.bot.tree.error(self.on_app_command_error)

    async def cog_unload(self) -> None:
        if self.bot.tree.on_error == self.on_app_command_error:
            self.bot.tree.error(self._prev_tree_on_error)
        for menu in self._ctx_menus:
            self.bot.tree.remove_command(menu.name, type=menu.type)

    def _record_usage(
        self, interaction: discord.Interaction, *, ok: bool, fallback: str = ""
    ) -> None:
        cmd_name = _command_name(interaction, fallback)
        store = getattr(self.bot, "store", None)
        record = getattr(store, "record_command_usage", None)
        if cmd_name and callable(record):
            with contextlib.suppress(Exception):
                record(cmd_name, "slash", ok=ok)

    async def on_app_command_error(
        self,
        interaction: discord.Interaction,
        error: app_commands.AppCommandError,
    ) -> None:
        original: Exception = (
            error.original
            if isinstance(error, app_commands.CommandInvokeError)
            else error
        )
        cmd_name = _command_name(interaction)
        if interaction.type is discord.InteractionType.autocomplete:
            log.warning(
                "Slash autocomplete failed for %s: %s",
                cmd_name,
                original,
                exc_info=(type(original), original, original.__traceback__),
            )
            self._record_usage(interaction, ok=False, fallback=cmd_name)
            if not interaction.response.is_done():
                with contextlib.suppress(discord.NotFound, discord.HTTPException):
                    await interaction.response.autocomplete([])
            return
        self._record_usage(interaction, ok=False, fallback=cmd_name)
        if (
            isinstance(original, discord.NotFound)
            and getattr(original, "code", None) == 10062
        ):
            log.warning("Slash interaction expired for %s", cmd_name)
            return
        msg = _format_error_message(error, original, cmd_name)
        await ui.deny_interaction(interaction, msg)

    async def _require(
        self,
        interaction: discord.Interaction,
        cog: _T | None,
        disabled_msg: str,
        *,
        guild_msg: str | None = None,
        check_channel: bool = False,
    ) -> _T | None:
        if cog is None:
            await _ephemeral(interaction, disabled_msg)
            return None
        if guild_msg is not None and interaction.guild is None:
            await _ephemeral(interaction, guild_msg)
            return None
        if check_channel and not can_post(interaction.channel):
            await _ephemeral(interaction, "Capyslop isn't enabled in this channel.")
            return None
        return cog

    async def _admit_governor(
        self, interaction: discord.Interaction
    ) -> tuple[ChannelGovernor | None, AdmissionDecision | None, bool]:
        gov = getattr(self.bot, "governor", None)
        if not isinstance(gov, ChannelGovernor):
            return None, None, True
        cmd_obj = interaction.command
        cmd_name = (
            getattr(cmd_obj, "name", None) or str(cmd_obj) if cmd_obj else "slash"
        )
        ns = getattr(interaction, "namespace", None)
        decision = gov.admit_call(
            channel=interaction.channel,
            user_id=interaction.user.id,
            command_name=cmd_name,
            raw_args=repr(ns) if ns is not None else "",
        )
        if not decision.allowed:
            await _ephemeral(interaction, gov.rejection_message(decision))
            return gov, decision, False
        return gov, decision, True

    async def _defer_or_release(
        self,
        interaction: discord.Interaction,
        gov: ChannelGovernor | None,
        decision: AdmissionDecision | None,
        *,
        ephemeral: bool,
    ) -> bool:
        try:
            if ephemeral:
                await interaction.response.defer(ephemeral=True)
            else:
                await interaction.response.defer()
            return True
        except discord.NotFound:
            if gov is not None and decision is not None:
                gov.finish_call(decision.mshr_key, succeeded=False)
            log.warning(
                "Slash interaction expired before defer: %s", interaction.command
            )
            return False
        except discord.HTTPException:
            if gov is not None and decision is not None:
                gov.finish_call(decision.mshr_key, succeeded=False)
            log.warning(
                "Slash interaction failed to defer: %s",
                interaction.command,
                exc_info=True,
            )
            return False

    async def _send_fallback_card(
        self,
        interaction: discord.Interaction,
        text: str,
        gov: ChannelGovernor | None,
        *,
        ephemeral: bool,
    ) -> None:
        with contextlib.suppress(discord.HTTPException):
            fb = await interaction.followup.send(
                view=ui.card(text, ui.CAPY),
                ephemeral=ephemeral,
                allowed_mentions=ui.NONE,
            )
            if not ephemeral and gov is not None and fb is not None:
                gov.track_bot_message(fb, is_error=True)

    def _wrap_tracked_send(
        self,
        ctx: commands.Context[commands.Bot],
        gov: ChannelGovernor | None,
        slot_key: str | None,
        *,
        ephemeral: bool,
    ) -> list[bool]:
        sent_flag = [False]
        orig_send: Callable[..., Awaitable[discord.Message]] = ctx.send

        async def tracked_send(*args: object, **kwargs: object) -> discord.Message:
            sent_flag[0] = True
            if ephemeral and "ephemeral" not in kwargs:
                kwargs["ephemeral"] = True
            msg = await orig_send(*args, **kwargs)
            if not ephemeral and gov is not None and msg is not None:
                view = kwargs.get("view")
                is_card = isinstance(view, ui.Card)
                leased = bool(
                    is_card
                    and getattr(view, "timeout", None) is not None
                    and not getattr(view, "closed", False)
                )
                if (
                    gov.track_bot_message(msg, leased=leased, slot_key=slot_key)
                    and is_card
                ):
                    view._governor = gov
            return msg

        _bind_attr(ctx, "send", tracked_send)
        return sent_flag

    async def _run(
        self,
        interaction: discord.Interaction,
        runner: Callable[[commands.Context[commands.Bot]], Awaitable[None]],
        *,
        guild_only: bool = True,
        ack: str = "Done!",
        ephemeral: bool = False,
    ) -> None:
        if guild_only and interaction.guild is None:
            await _ephemeral(interaction, "Use this command inside a server channel.")
            return
        if not can_post(interaction.channel):
            await _ephemeral(interaction, "Capyslop isn't enabled in this channel.")
            return
        gov, decision, allowed = await self._admit_governor(interaction)
        if not allowed:
            return
        if not await self._defer_or_release(
            interaction, gov, decision, ephemeral=ephemeral
        ):
            return
        ctx = await commands.Context.from_interaction(interaction)
        slot_key = decision.slot_key if decision is not None else None
        _bind_attr(ctx, "_capy_slot_key", slot_key)
        sent_flag = self._wrap_tracked_send(ctx, gov, slot_key, ephemeral=ephemeral)
        succeeded = False
        try:
            await runner(ctx)
            succeeded = True
        except Exception:
            log.exception("Slash command %s failed", interaction.command)
            if not sent_flag[0]:
                await self._send_fallback_card(
                    interaction,
                    "Something went wrong — try again!",
                    gov,
                    ephemeral=ephemeral,
                )
            return
        finally:
            if gov is not None and decision is not None:
                gov.finish_call(decision.mshr_key, succeeded=succeeded)
            self._record_usage(interaction, ok=succeeded)
        if not sent_flag[0]:
            await self._send_fallback_card(interaction, ack, gov, ephemeral=ephemeral)

    @commands.command(hidden=True, help="Sync Discord slash commands (owner only).")
    @commands.is_owner()
    async def sync(self, ctx: commands.Context[commands.Bot]) -> None:
        synced = await self.bot.tree.sync()
        await ui.show(
            ctx,
            ui.card(f"Synced **{len(synced)}** slash commands globally.", ui.OTHER),
        )
