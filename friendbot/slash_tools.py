import contextlib
import logging
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Literal, TypeVar

import discord
from discord import app_commands
from discord.ext import commands

from friendbot import ui
from friendbot.clips_media import MediaError
from friendbot.clips_payload import (
    ClipPermissionError,
    ClipRateLimitError,
    is_channel_nsfw,
    parse_message_target,
)
from friendbot.math_themes import MATH_FONTS, MATH_THEMES, TEXT_FONTS
from friendbot.search import SEARCH_SOURCE_CHOICES
from friendbot.slash_media import call_cmd, make_choices
from friendbot.storage_clips import ClipStorageError

if TYPE_CHECKING:
    from friendbot.clips import Clips
    from friendbot.search import MathRenderOutput, Search

log = logging.getLogger(__name__)
_T = TypeVar("_T")

_MATH_THEME_CHOICES = make_choices((th.name, th.key) for th in MATH_THEMES.values())
_MATH_FONT_CHOICES = make_choices((f.label, f.key) for f in MATH_FONTS.values())
_TEXT_FONT_CHOICES = make_choices((f.label, f.key) for f in TEXT_FONTS.values())
_SEARCH_CHOICES = make_choices(SEARCH_SOURCE_CHOICES)
_DEBUG_MODE_CHOICES = make_choices((("LaTeX", "latex"), ("Typst", "typst")))
_CLIP_ERRORS = (ClipPermissionError, ClipRateLimitError, ClipStorageError, MediaError)
_MAX_MATH_FILE_BYTES = 65_536


def _bind_attr(target: object, name: str, value: object) -> None:
    setattr(target, name, value)


async def _ephemeral(interaction: discord.Interaction, msg: str) -> None:
    with contextlib.suppress(discord.NotFound, discord.HTTPException):
        await interaction.response.send_message(msg, ephemeral=True)


async def _followup_ephemeral(interaction: discord.Interaction, msg: str) -> None:
    with contextlib.suppress(discord.HTTPException):
        await interaction.followup.send(msg, ephemeral=True, allowed_mentions=ui.NONE)


async def _send_ephemeral_card(interaction: discord.Interaction, card: ui.Card) -> None:
    with contextlib.suppress(discord.HTTPException):
        await interaction.response.send_message(
            view=card, ephemeral=True, allowed_mentions=ui.NONE
        )
        if card.timeout is not None:
            with contextlib.suppress(discord.HTTPException):
                card.message = await interaction.original_response()


async def _send_card_followup(
    interaction: discord.Interaction,
    card: discord.ui.LayoutView | discord.ui.View,
    *,
    wait: bool = False,
) -> discord.Message | None:
    make_file = getattr(card, "make_initial_file", None)
    initial_file = make_file() if callable(make_file) else None
    file_arg = (
        initial_file
        if isinstance(initial_file, discord.File)
        else discord.utils.MISSING
    )
    with contextlib.suppress(discord.HTTPException):
        if wait or hasattr(card, "message"):
            sent = await interaction.followup.send(
                view=card,
                file=file_arg,
                allowed_mentions=ui.NONE,
                wait=True,
            )
            if hasattr(card, "message"):
                _bind_attr(card, "message", sent)
            return sent
        await interaction.followup.send(
            view=card,
            file=file_arg,
            allowed_mentions=ui.NONE,
        )
    return None


async def _read_math_attachment(
    interaction: discord.Interaction,
    file: discord.Attachment | None,
) -> tuple[str, bool]:
    if file is None:
        return "", True
    if file.size > _MAX_MATH_FILE_BYTES:
        await _followup_ephemeral(
            interaction,
            f"File `{file.filename}` is too large (max 64 KB).",
        )
        return "", False
    try:
        return (await file.read()).decode("utf-8", "replace"), True
    except discord.HTTPException:
        return "", True


class SlashToolsMixin(commands.Cog):
    if TYPE_CHECKING:
        clips: Clips | None
        search: Search | None

        def _record_usage(
            self, interaction: discord.Interaction, *, ok: bool, fallback: str = ""
        ) -> None: ...

        async def _require(
            self,
            interaction: discord.Interaction,
            cog: _T | None,
            disabled_msg: str,
            *,
            guild_msg: str | None = None,
            check_channel: bool = False,
        ) -> _T | None: ...

        async def _run(
            self,
            interaction: discord.Interaction,
            runner: Callable[[commands.Context[commands.Bot]], Awaitable[None]],
            *,
            guild_only: bool = True,
            ack: str = "Done!",
            ephemeral: bool = False,
        ) -> None: ...

    async def _ctx_save_clip(
        self, interaction: discord.Interaction, message: discord.Message
    ) -> None:
        clips = await self._require(
            interaction, self.clips, "Clips are not enabled on this bot."
        )
        if clips is not None:
            await clips.open_save_modal_from_context_menu(interaction, message)

    async def _ctx_debug_render(
        self, interaction: discord.Interaction, message: discord.Message
    ) -> None:
        search = await self._require(
            interaction, self.search, "Math renderer is not enabled on this bot."
        )
        if search is not None:
            await search.open_debug_from_context_menu(interaction, message)

    async def _clip_autocomplete(
        self, interaction: discord.Interaction, current: str
    ) -> list[app_commands.Choice[str]]:
        clips = self.clips
        if clips is None or interaction.guild is None:
            return []
        try:
            hits = clips.store.autocomplete_clips(
                interaction.guild.id,
                current,
                include_nsfw=is_channel_nsfw(interaction.channel),
                limit=25,
            )
        except Exception:
            log.warning("Clip autocomplete failed", exc_info=True)
            return []
        return [
            app_commands.Choice(
                name=(
                    f"{h.display_name}{' [NSFW]' if h.source_is_nsfw else ''}"
                    f" ({h.use_count} uses)"
                )[:100],
                value=h.canonical_name[:100],
            )
            for h in hits[:25]
        ]

    async def _search_autocomplete(
        self, _interaction: discord.Interaction, current: str
    ) -> list[app_commands.Choice[str]]:
        if self.search is None:
            return []
        try:
            hits = self.search.autocomplete_queries(current, limit=25)
        except Exception:
            log.warning("Search autocomplete failed", exc_info=True)
            return []
        return [app_commands.Choice(name=h[:100], value=h[:100]) for h in hits[:25]]

    async def _require_clips_guild(
        self, interaction: discord.Interaction
    ) -> tuple["Clips", discord.Guild] | None:
        clips = await self._require(
            interaction,
            self.clips,
            "Clips are not enabled on this bot.",
            guild_msg="Use clips inside a server channel.",
            check_channel=True,
        )
        if clips is None or interaction.guild is None:
            return None
        return clips, interaction.guild

    @app_commands.command(
        name="c", description="Replay a saved server clip by name or alias."
    )
    @app_commands.describe(name="Clip name or alias")
    @app_commands.autocomplete(name=_clip_autocomplete)
    async def slash_clip_quick(
        self, interaction: discord.Interaction, name: str
    ) -> None:
        await self._run_clip_replay(interaction, name)

    async def _run_clip_replay(
        self, interaction: discord.Interaction, name: str
    ) -> None:
        resolved = await self._require_clips_guild(interaction)
        if resolved is None:
            return
        clips, guild = resolved
        try:
            await interaction.response.defer()
        except discord.HTTPException:
            return
        try:
            await clips.replay_clip_to_channel(
                guild=guild,
                channel=interaction.channel,
                member=interaction.user,
                raw_name=name,
                sender=interaction.followup.send,
                interaction=interaction,
            )
        except _CLIP_ERRORS as exc:
            self._record_usage(interaction, ok=False, fallback="c")
            await _followup_ephemeral(interaction, str(exc))
        except Exception:
            self._record_usage(interaction, ok=False, fallback="c")
            log.exception("Failed to replay clip %s via slash", name)
            await _followup_ephemeral(
                interaction, "Failed to replay that clip — try again."
            )
        else:
            self._record_usage(interaction, ok=True, fallback="c")

    clip_slash = app_commands.Group(
        name="clip", description="Save, search, and manage shared server clips."
    )

    @clip_slash.command(name="play", description="Replay a saved server clip.")
    @app_commands.describe(name="Clip name or alias")
    @app_commands.autocomplete(name=_clip_autocomplete)
    async def slash_clip_play(
        self, interaction: discord.Interaction, name: str
    ) -> None:
        await self._run_clip_replay(interaction, name)

    @clip_slash.command(
        name="save",
        description="Save a past message as a durable clip using a message link or ID.",
    )
    @app_commands.describe(
        name="Short clip name (1-32 chars)",
        message="Discord message link or message ID in this channel",
        overwrite="Overwrite an existing clip you own (or as a moderator)",
    )
    async def slash_clip_save(
        self,
        interaction: discord.Interaction,
        name: str,
        message: str,
        overwrite: bool = False,
    ) -> None:
        resolved = await self._require_clips_guild(interaction)
        if resolved is None:
            return
        clips, guild = resolved
        target = parse_message_target(
            message,
            current_guild_id=guild.id,
            current_channel_id=getattr(interaction.channel, "id", 0),
        )
        if target is None:
            await _ephemeral(
                interaction,
                "Pass a valid Discord message link or message ID (or right-click "
                "any message → **Apps → Save as Clip**).",
            )
            return
        try:
            await interaction.response.defer(ephemeral=True)
        except discord.HTTPException:
            return
        try:
            src_msg = await clips._fetch_target_message(
                guild=guild, member=interaction.user, target=target
            )
            clip, dedup = await clips.ingest_and_save_message(
                guild=guild,
                member=interaction.user,
                source_message=src_msg,
                raw_name=name,
                overwrite=overwrite,
                interaction=interaction,
            )
        except _CLIP_ERRORS as exc:
            self._record_usage(interaction, ok=False, fallback="clip save")
            await _followup_ephemeral(interaction, str(exc))
            return
        self._record_usage(interaction, ok=True, fallback="clip save")
        await _followup_ephemeral(
            interaction, clips.format_saved_summary(clip, dedup_count=dedup)
        )

    @clip_slash.command(name="list", description="List or search saved server clips.")
    @app_commands.describe(
        query="Optional search query (matches names, aliases, and text)",
        sort="Sort order when query is empty",
    )
    async def slash_clip_list(
        self,
        interaction: discord.Interaction,
        query: str = "",
        sort: Literal["popular", "recent", "alpha"] = "popular",
    ) -> None:
        resolved = await self._require_clips_guild(interaction)
        if resolved is None:
            return
        clips, guild = resolved
        card = clips.build_list_card(
            guild_id=guild.id,
            channel=interaction.channel,
            query=query,
            sort=sort,
        )
        await _send_ephemeral_card(interaction, card)
        self._record_usage(interaction, ok=True, fallback="clip list")

    @clip_slash.command(
        name="info",
        description="Show provenance, attachments, aliases, and usage for a clip.",
    )
    @app_commands.describe(name="Clip name or alias")
    @app_commands.autocomplete(name=_clip_autocomplete)
    async def slash_clip_info(
        self, interaction: discord.Interaction, name: str
    ) -> None:
        resolved = await self._require_clips_guild(interaction)
        if resolved is None:
            return
        clips, guild = resolved
        clip = clips.store.get_clip(guild.id, name)
        if clip is None:
            await _ephemeral(interaction, f"No clip named `{name}` exists.")
            return
        if clip.source_is_nsfw and not is_channel_nsfw(interaction.channel):
            await _ephemeral(
                interaction,
                "That clip is NSFW — view its info in an age-restricted channel.",
            )
            return
        await _send_ephemeral_card(interaction, clips.build_info_card(clip))
        self._record_usage(interaction, ok=True, fallback="clip info")

    @clip_slash.command(name="stats", description="Show server clip storage and quota.")
    async def slash_clip_stats(self, interaction: discord.Interaction) -> None:
        resolved = await self._require_clips_guild(interaction)
        if resolved is None:
            return
        clips, guild = resolved
        await _send_ephemeral_card(interaction, clips.build_stats_card(guild.id))
        self._record_usage(interaction, ok=True, fallback="clip stats")

    @clip_slash.command(
        name="delete", description="Soft-delete a clip (creator or moderator)."
    )
    @app_commands.describe(
        name="Clip name or alias",
        reason="Optional deletion reason for audit logs",
    )
    @app_commands.autocomplete(name=_clip_autocomplete)
    async def slash_clip_delete(
        self, interaction: discord.Interaction, name: str, reason: str = ""
    ) -> None:
        resolved = await self._require_clips_guild(interaction)
        if resolved is None:
            return
        clips, _guild = resolved
        await self._run(
            interaction,
            lambda ctx: call_cmd(clips.clip_delete, clips, ctx, name, reason=reason),
        )

    @app_commands.command(
        name="s",
        description=(
            "Search OEIS, LMFDB, π-Base, Stacks, nLab, SymPy CAS, Wiki, and more."
        ),
    )
    @app_commands.describe(
        query="Query, ID, sequence, trait formula, math expr, or !bang",
        source="Optional specific source (auto-routed by default)",
    )
    @app_commands.choices(source=_SEARCH_CHOICES)
    @app_commands.autocomplete(query=_search_autocomplete)
    async def slash_search(
        self,
        interaction: discord.Interaction,
        query: str,
        source: app_commands.Choice[str] | None = None,
    ) -> None:
        search = await self._require(
            interaction,
            self.search,
            "Search is not enabled on this bot.",
            check_channel=True,
        )
        if search is None:
            return
        try:
            await interaction.response.defer()
        except discord.HTTPException:
            return
        forced = source.value if source is not None and source.value else None
        card = await search.run_search_card(
            query,
            channel=interaction.channel,
            forced_source=forced,
            user_id=interaction.user.id,
        )
        await _send_card_followup(interaction, card)
        self._record_usage(interaction, ok=True, fallback="s")

    async def _run_slash_math(
        self,
        interaction: discord.Interaction,
        *,
        mode: str,
        formula: str,
        file: discord.Attachment | None,
        theme: app_commands.Choice[str] | None,
        math_font: app_commands.Choice[str] | None,
        text_font: app_commands.Choice[str] | None,
    ) -> None:
        search = await self._require(
            interaction,
            self.search,
            "Math renderer is not enabled on this bot.",
            check_channel=True,
        )
        if search is None:
            return
        try:
            await interaction.response.defer()
        except discord.HTTPException:
            return
        attached_text, ok = await _read_math_attachment(interaction, file)
        if not ok:
            self._record_usage(interaction, ok=False, fallback=mode)
            return
        out = await search.run_math_render(
            formula,
            mode=mode,
            user_id=interaction.user.id,
            theme=theme.value if theme is not None else None,
            math_font=math_font.value if math_font is not None else None,
            text_font=text_font.value if text_font is not None else None,
            attached_text=attached_text,
            raw_discord_content=formula,
        )
        sent_msg = await self._deliver_math_output(interaction, out)
        if out.trace is not None and sent_msg is not None:
            search.render_traces.bind_messages(out.trace, reply_message_id=sent_msg.id)
        self._record_usage(interaction, ok=True, fallback=mode)

    async def _deliver_math_output(
        self,
        interaction: discord.Interaction,
        out: "MathRenderOutput",
    ) -> discord.Message | None:
        with contextlib.suppress(discord.HTTPException):
            if out.png_pages:
                return await interaction.followup.send(
                    files=out.make_files(), allowed_mentions=ui.NONE, wait=True
                )
            if out.error is not None:
                return await interaction.followup.send(
                    out.error[:1950], allowed_mentions=ui.NONE, wait=True
                )
            if out.debug_view is not None:
                sent = await interaction.followup.send(
                    view=out.debug_view,
                    files=out.debug_view.make_initial_files(),
                    ephemeral=True,
                    allowed_mentions=ui.NONE,
                    wait=True,
                )
                if hasattr(out.debug_view, "message"):
                    out.debug_view.message = sent
                return sent
            if out.card is not None:
                return await _send_card_followup(interaction, out.card, wait=True)
        return None

    @app_commands.command(
        name="tex",
        description="Render LaTeX (text mode by default) directly as clean PNGs.",
    )
    @app_commands.describe(
        formula="LaTeX text + $...$ / environments (omit to open Style Studio)",
        file="Optional .tex file upload (up to 64 KB for long documents)",
        theme="Optional colour theme override",
        math_font="Optional OpenType math font",
        text_font="Optional prose font",
    )
    @app_commands.choices(
        theme=_MATH_THEME_CHOICES,
        math_font=_MATH_FONT_CHOICES,
        text_font=_TEXT_FONT_CHOICES,
    )
    async def slash_tex(
        self,
        interaction: discord.Interaction,
        formula: str = "",
        file: discord.Attachment | None = None,
        theme: app_commands.Choice[str] | None = None,
        math_font: app_commands.Choice[str] | None = None,
        text_font: app_commands.Choice[str] | None = None,
    ) -> None:
        await self._run_slash_math(
            interaction,
            mode="latex",
            formula=formula,
            file=file,
            theme=theme,
            math_font=math_font,
            text_font=text_font,
        )

    @app_commands.command(
        name="typst",
        description="Render Typst (text mode by default) directly as clean PNGs.",
    )
    @app_commands.describe(
        formula="Typst text + $...$ / markup (omit to open Style Studio)",
        file="Optional .typ file upload (up to 64 KB for long documents)",
        theme="Optional colour theme override",
        math_font="Optional OpenType math font",
        text_font="Optional prose font",
    )
    @app_commands.choices(
        theme=_MATH_THEME_CHOICES,
        math_font=_MATH_FONT_CHOICES,
        text_font=_TEXT_FONT_CHOICES,
    )
    async def slash_typst(
        self,
        interaction: discord.Interaction,
        formula: str = "",
        file: discord.Attachment | None = None,
        theme: app_commands.Choice[str] | None = None,
        math_font: app_commands.Choice[str] | None = None,
        text_font: app_commands.Choice[str] | None = None,
    ) -> None:
        await self._run_slash_math(
            interaction,
            mode="typst",
            formula=formula,
            file=file,
            theme=theme,
            math_font=math_font,
            text_font=text_font,
        )

    @app_commands.command(
        name="debug",
        description=(
            "Debug LaTeX or Typst renders privately: errors, warnings, layout, source."
        ),
    )
    @app_commands.describe(
        target="Optional trace ID (r-xxxxxxxx), message link, or message ID",
        mode="Optional engine mode when passing an inline formula",
        formula="Optional inline LaTeX/Typst snippet to debug-compile privately",
        visual="Open directly with visual bounding-box and overfull-rule overlay",
    )
    @app_commands.choices(mode=_DEBUG_MODE_CHOICES)
    async def slash_debug(
        self,
        interaction: discord.Interaction,
        target: str = "",
        mode: app_commands.Choice[str] | None = None,
        formula: str = "",
        visual: bool = False,
    ) -> None:
        search = await self._require(
            interaction, self.search, "Math renderer is not enabled on this bot."
        )
        if search is not None:
            await search.open_debug_from_slash(
                interaction,
                target=target,
                mode=mode.value if mode is not None else "",
                formula=formula,
                visual=visual,
            )
            self._record_usage(interaction, ok=True, fallback="debug")
