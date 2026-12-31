import contextlib
import logging
from collections.abc import Awaitable, Callable, Iterable
from typing import Any, Literal, TypeVar

import discord
from discord import app_commands
from discord.ext import commands

from friendbot import parody, ui
from friendbot.ask import Ask
from friendbot.capywordle import CAPYWORDLE_MODE_OPTIONS, CapyWordle
from friendbot.channel_governor import ChannelGovernor
from friendbot.clips import (
    ClipPermissionError,
    ClipRateLimitError,
    Clips,
    is_channel_nsfw,
    parse_message_target,
)
from friendbot.clips_media import MediaError
from friendbot.cryptic import CRYPTIC_TRICK_CHOICES, Cryptic
from friendbot.gameshow import GameShow
from friendbot.hub import Hub
from friendbot.imagegen import Draw
from friendbot.karaoke import Karaoke
from friendbot.limits import can_post
from friendbot.math_themes import MATH_FONTS, MATH_THEMES, TEXT_FONTS
from friendbot.music import Music
from friendbot.search import SEARCH_SOURCE_CHOICES, Search
from friendbot.storage_clips import ClipStorageError
from friendbot.tts import PRESETS, TTS
from friendbot.voice_filters import VOICE_FILTERS
from friendbot.wordle import PRESET_OPTIONS, Wordle
from friendbot.wordle_analyse import WordleAnalyse

log = logging.getLogger(__name__)
_T = TypeVar("_T")


def _choices(pairs: Iterable[tuple[str, str]]) -> list[app_commands.Choice[str]]:
    return [app_commands.Choice(name=name[:100], value=val) for name, val in pairs]


CAPY_CHOICES = _choices(
    (
        ("Grandpa (elder capybara)", "Grandpa"),
        ("Pip (young inventor)", "Pip"),
        ("Mabel (collector)", "Mabel"),
        ("Pebble (baby capybara)", "Pebble"),
        ("Karen (standards inspector)", "Karen"),
    )
)
FILTER_CHOICES = _choices(
    (
        ("Clean (no filter)", "clean"),
        *((f"{f.label} — {f.description}", f.key) for f in VOICE_FILTERS),
    )
)
OUTPUT_CHOICES = _choices(
    (
        ("Auto (VC if in one, else voice note)", "auto"),
        ("Voice note in text chat", "note"),
        ("Voice channel only", "vc"),
        ("Both VC and voice note", "both"),
    )
)
CHOIR_STYLE_CHOICES = _choices(
    (
        ("Cathedral Choir (default)", ""),
        ("Gospel Choir", "gospel"),
        ("Barbershop Quartet", "barbershop"),
        ("Sea Shanty", "sea shanty"),
        ("Grand Opera", "opera"),
        ("Soft Lullaby", "lullaby"),
    )
)
SING_STYLE_CHOICES = _choices(
    (
        ("Pop (default)", "pop"),
        ("T-Pain autotune", "tpain"),
        ("Opera", "opera"),
        ("Happy Birthday", "birthday"),
        ("Trap", "trap"),
        ("Robot", "robot"),
        ("Siren", "siren"),
    )
)
PARODY_SONG_CHOICES = _choices(
    (
        *((f"{s.emoji} {s.title} ({s.key_name})", s.key) for s in parody.PARODY_SONGS),
        ("🎲 Random Capy Parody", "random"),
    )
)
VOICE_PRESET_CHOICES = _choices((p.label, p.key) for p in PRESETS)
WORDLE_PRESET_CHOICES = _choices((label, key) for key, label, _, _, _ in PRESET_OPTIONS)
CAPYWORDLE_MODE_CHOICES = _choices(
    (label, key) for key, label, _, _ in CAPYWORDLE_MODE_OPTIONS
)
ANALYSE_HARD_CHOICES = _choices(
    (
        ("Auto-detect from guesses (default)", "auto"),
        ("Force Hard Mode", "hard"),
        ("Force Normal Mode", "normal"),
    )
)
_MATH_THEME_CHOICES = _choices((th.name, th.key) for th in MATH_THEMES.values())
_MATH_FONT_CHOICES = _choices((f.label, f.key) for f in MATH_FONTS.values())
_TEXT_FONT_CHOICES = _choices((f.label, f.key) for f in TEXT_FONTS.values())
_SEARCH_CHOICES = _choices(SEARCH_SOURCE_CHOICES)

POPULAR_LANGUAGES: tuple[str, ...] = (
    "English",
    "Cantonese",
    "Chinese",
    "Japanese",
    "Korean",
    "Spanish",
    "French",
    "German",
    "Italian",
    "Portuguese",
    "Russian",
    "Arabic",
    "Hindi",
    "Thai",
    "Vietnamese",
    "Indonesian",
    "Malay",
    "Dutch",
    "Swedish",
    "Klingon",
    "High Valyrian",
    "Dothraki",
    "Quenya",
    "Sindarin",
    "Na'vi",
    "Belter Creole",
    "Lojban",
)

_CLIP_ERRORS = (ClipPermissionError, ClipRateLimitError, ClipStorageError, MediaError)


def build_flag_prefix(
    filter_name: str | None = None,
    output: str | None = None,
) -> str:
    parts: list[str] = []
    if filter_name == "clean":
        parts.append("--clean")
    elif filter_name:
        parts.append(f"--{filter_name}")
    if output and output != "auto":
        parts.append(f"--{output}")
    return " ".join(parts)


def _with_flags(
    voice_filter: app_commands.Choice[str] | None,
    output: app_commands.Choice[str] | None,
    body: str,
) -> str:
    prefix = build_flag_prefix(
        voice_filter.value if voice_filter else None,
        output.value if output else None,
    )
    return f"{prefix} {body}".strip()


async def _ephemeral(interaction: discord.Interaction, msg: str) -> None:
    with contextlib.suppress(discord.NotFound, discord.HTTPException):
        await interaction.response.send_message(msg, ephemeral=True)


async def _followup_ephemeral(interaction: discord.Interaction, msg: str) -> None:
    with contextlib.suppress(discord.HTTPException):
        await interaction.followup.send(msg, ephemeral=True, allowed_mentions=ui.NONE)


async def _send_card_followup(
    interaction: discord.Interaction, card: Any, *, wait: bool = False
) -> discord.Message | None:
    make_file = getattr(card, "make_initial_file", None)
    initial_file = make_file() if callable(make_file) else None
    need_message = wait or hasattr(card, "message")
    kwargs: dict[str, Any] = {"view": card, "allowed_mentions": ui.NONE}
    if need_message:
        kwargs["wait"] = True
    if isinstance(initial_file, discord.File):
        kwargs["file"] = initial_file
    with contextlib.suppress(discord.HTTPException):
        sent = await interaction.followup.send(**kwargs)
        if sent is not None and hasattr(card, "message"):
            card.message = sent
        return sent
    return None


async def language_autocomplete(
    _interaction: discord.Interaction, current: str
) -> list[app_commands.Choice[str]]:
    needle = current.strip().casefold()
    matches = [
        lang for lang in POPULAR_LANGUAGES if not needle or needle in lang.casefold()
    ]
    return [app_commands.Choice(name=lang, value=lang) for lang in matches[:25]]


async def parody_song_autocomplete(
    _interaction: discord.Interaction, current: str
) -> list[app_commands.Choice[str]]:
    needle = current.strip().casefold()
    out: list[app_commands.Choice[str]] = []
    if not needle or needle in "random surprise any":
        out.append(app_commands.Choice(name="🎲 Random Capy Parody", value="random"))
    for song in parody.PARODY_SONGS:
        haystack = " ".join(
            (song.key, song.title, song.subtitle, *song.aliases)
        ).casefold()
        if not needle or needle in haystack:
            label = f"{song.emoji} {song.title} — {song.subtitle}"[:100]
            out.append(app_commands.Choice(name=label, value=song.key))
        if len(out) >= 25:
            break
    return out[:25]


async def call_cmd(
    cmd: Any,
    cog: Any,
    ctx: commands.Context[commands.Bot],
    *args: Any,
    **kwargs: Any,
) -> None:
    await cmd.callback(cog, ctx, *args, **kwargs)


class Slash(commands.Cog):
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
        self.bot.tree.on_error = self.on_app_command_error  # type: ignore[method-assign]

    async def cog_unload(self) -> None:
        if self.bot.tree.on_error == self.on_app_command_error:
            self.bot.tree.on_error = self._prev_tree_on_error  # type: ignore[method-assign]
        for menu in self._ctx_menus:
            self.bot.tree.remove_command(menu.name, type=menu.type)

    def _record_usage(
        self, interaction: discord.Interaction, *, ok: bool, fallback: str = ""
    ) -> None:
        cmd_obj = interaction.command
        cmd_name = (
            getattr(cmd_obj, "qualified_name", None)
            or getattr(cmd_obj, "name", None)
            or (str(cmd_obj) if cmd_obj else fallback)
        )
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
        cmd_obj = interaction.command
        cmd_name = (
            getattr(cmd_obj, "qualified_name", None)
            or getattr(cmd_obj, "name", None)
            or "slash"
        )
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

        if isinstance(error, app_commands.CommandOnCooldown):
            wait = max(1, round(error.retry_after))
            msg = f"Slow down — try again in {wait}s."
        elif isinstance(error, app_commands.CheckFailure):
            msg = str(error) or "You can't use that command here."
        elif isinstance(error, app_commands.TransformerError):
            msg = (
                "I couldn't read one of those options — check the values and try again."
            )
        else:
            log.error(
                "Slash command %s failed",
                cmd_name,
                exc_info=(type(original), original, original.__traceback__),
            )
            msg = "Something went wrong — please try again."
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
        gov = getattr(self.bot, "governor", None)
        decision = None
        if isinstance(gov, ChannelGovernor):
            cmd_obj = interaction.command
            cmd_name = (
                getattr(cmd_obj, "name", None) or str(cmd_obj) if cmd_obj else "slash"
            )
            ns = getattr(interaction, "namespace", None)
            raw_args = repr(ns) if ns is not None else ""
            decision = gov.admit_call(
                channel=interaction.channel,
                user_id=interaction.user.id,
                command_name=cmd_name,
                raw_args=raw_args,
            )
            if not decision.allowed:
                await _ephemeral(interaction, gov.rejection_message(decision))
                return
        try:
            if ephemeral:
                await interaction.response.defer(ephemeral=True)
            else:
                await interaction.response.defer()
        except discord.NotFound:
            if isinstance(gov, ChannelGovernor) and decision is not None:
                gov.finish_call(decision.mshr_key, succeeded=False)
            log.warning(
                "Slash interaction expired before defer: %s", interaction.command
            )
            return
        except discord.HTTPException:
            if isinstance(gov, ChannelGovernor) and decision is not None:
                gov.finish_call(decision.mshr_key, succeeded=False)
            log.warning(
                "Slash interaction failed to defer: %s",
                interaction.command,
                exc_info=True,
            )
            return
        ctx = await commands.Context.from_interaction(interaction)
        slot_key = decision.slot_key if decision is not None else None
        ctx._capy_slot_key = slot_key  # type: ignore[attr-defined]
        sent = False
        orig_send = ctx.send

        async def tracked_send(*args: Any, **kwargs: Any) -> discord.Message:
            nonlocal sent
            sent = True
            if ephemeral and "ephemeral" not in kwargs:
                kwargs["ephemeral"] = True
            msg = await orig_send(*args, **kwargs)
            if not ephemeral and isinstance(gov, ChannelGovernor) and msg is not None:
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

        ctx.send = tracked_send  # type: ignore[method-assign]
        succeeded = False
        try:
            await runner(ctx)
            succeeded = True
        except Exception:
            log.exception("Slash command %s failed", interaction.command)
            if not sent:
                with contextlib.suppress(discord.HTTPException):
                    fb = await interaction.followup.send(
                        view=ui.card("Something went wrong — try again!", ui.CAPY),
                        ephemeral=ephemeral,
                        allowed_mentions=ui.NONE,
                    )
                    if (
                        not ephemeral
                        and isinstance(gov, ChannelGovernor)
                        and fb is not None
                    ):
                        gov.track_bot_message(fb, is_error=True)
            return
        finally:
            if isinstance(gov, ChannelGovernor) and decision is not None:
                gov.finish_call(decision.mshr_key, succeeded=succeeded)
            self._record_usage(interaction, ok=succeeded)
        if not sent:
            with contextlib.suppress(discord.HTTPException):
                fb = await interaction.followup.send(
                    view=ui.card(ack, ui.CAPY),
                    ephemeral=ephemeral,
                    allowed_mentions=ui.NONE,
                )
                if (
                    not ephemeral
                    and isinstance(gov, ChannelGovernor)
                    and fb is not None
                ):
                    gov.track_bot_message(fb, is_error=True)

    @app_commands.command(
        name="menu", description="Open the interactive Capyslop Command Centre."
    )
    async def slash_menu(self, interaction: discord.Interaction) -> None:
        await self._run(
            interaction,
            lambda ctx: call_cmd(self.hub.menu, self.hub, ctx),
            guild_only=False,
            ephemeral=True,
        )

    @app_commands.command(name="ask", description="Chat with a capybara persona.")
    @app_commands.describe(
        question="What you want to ask or say",
        capy="Which capybara should answer (optional)",
    )
    @app_commands.choices(capy=CAPY_CHOICES)
    async def slash_ask(
        self,
        interaction: discord.Interaction,
        question: str,
        capy: app_commands.Choice[str] | None = None,
    ) -> None:
        text = f"{capy.value}, {question}" if capy is not None else question
        await self._run(
            interaction,
            lambda ctx: self.ask.run_ask(
                ctx, text=text, use_super=self.ask.use_super_default(ctx)
            ),
            guild_only=False,
        )

    @app_commands.command(
        name="draw", description="Draw a picture in a capybara's art style."
    )
    @app_commands.describe(
        prompt="What to draw",
        artist="Which capybara's art style to use (optional)",
    )
    @app_commands.choices(artist=CAPY_CHOICES)
    async def slash_draw(
        self,
        interaction: discord.Interaction,
        prompt: str,
        artist: app_commands.Choice[str] | None = None,
    ) -> None:
        text = f"{artist.value}, {prompt}" if artist is not None else prompt
        await self._run(
            interaction,
            lambda ctx: self.draw.run_draw(
                ctx,
                text=text,
                use_super=(
                    self.draw.super_default(ctx)
                    if self.draw.super_default is not None
                    else False
                ),
            ),
            guild_only=False,
        )

    @app_commands.command(
        name="tts",
        description="Speak aloud in VC or send a voice message in text chat.",
    )
    @app_commands.describe(
        message="Words to speak aloud",
        voice_filter="Optional audio effect",
        output="Where to send the audio",
    )
    @app_commands.choices(voice_filter=FILTER_CHOICES, output=OUTPUT_CHOICES)
    async def slash_tts(
        self,
        interaction: discord.Interaction,
        message: str,
        voice_filter: app_commands.Choice[str] | None = None,
        output: app_commands.Choice[str] | None = None,
    ) -> None:
        raw = _with_flags(voice_filter, output, message)
        await self._run(
            interaction,
            lambda ctx: self.tts._run_tts(ctx, raw, use_super=False),
            ack=f"🔊 Spoken: {message[:120]}",
        )

    @app_commands.command(
        name="choir",
        description="Sing lyrics as a rich choir in VC or as a voice message.",
    )
    @app_commands.describe(
        lyrics="Lyrics for the choir to sing",
        style="Choral style (defaults to cathedral choir)",
        voice_filter="Optional extra audio filter",
        output="Where to send the audio",
    )
    @app_commands.choices(
        style=CHOIR_STYLE_CHOICES, voice_filter=FILTER_CHOICES, output=OUTPUT_CHOICES
    )
    async def slash_choir(
        self,
        interaction: discord.Interaction,
        lyrics: str,
        style: app_commands.Choice[str] | None = None,
        voice_filter: app_commands.Choice[str] | None = None,
        output: app_commands.Choice[str] | None = None,
    ) -> None:
        styled = f"({style.value}) {lyrics}" if (style and style.value) else lyrics
        raw = _with_flags(voice_filter, output, styled)
        await self._run(
            interaction,
            lambda ctx: call_cmd(self.tts.choir, self.tts, ctx, text=raw),
            ack=f"🎼 Choir queued: {lyrics[:120]}",
        )

    @app_commands.command(
        name="sing", description="Sing lyrics in VC or send a singing voice message."
    )
    @app_commands.describe(
        lyrics="Lyrics to sing",
        style="Singing style",
        voice_filter="Optional audio filter",
        output="Where to send the audio",
    )
    @app_commands.choices(
        style=SING_STYLE_CHOICES, voice_filter=FILTER_CHOICES, output=OUTPUT_CHOICES
    )
    async def slash_sing(
        self,
        interaction: discord.Interaction,
        lyrics: str,
        style: app_commands.Choice[str] | None = None,
        voice_filter: app_commands.Choice[str] | None = None,
        output: app_commands.Choice[str] | None = None,
    ) -> None:
        styled = f"{style.value} {lyrics}" if style else lyrics
        raw = _with_flags(voice_filter, output, styled)
        await self._run(
            interaction,
            lambda ctx: self.tts._run_sing(ctx, raw, use_super=False),
            ack=f"🎵 Singing: {lyrics[:120]}",
        )

    @app_commands.command(
        name="parody",
        description=(
            "Play one of 30 on-key Capy kids' song parodies in VC or voice message."
        ),
    )
    @app_commands.describe(
        song="Which Capy parody song to play (type to search or 'random')",
        voice_filter="Optional audio filter",
        output="Where to send the audio",
    )
    @app_commands.autocomplete(song=parody_song_autocomplete)
    @app_commands.choices(voice_filter=FILTER_CHOICES, output=OUTPUT_CHOICES)
    async def slash_parody(
        self,
        interaction: discord.Interaction,
        song: str,
        voice_filter: app_commands.Choice[str] | None = None,
        output: app_commands.Choice[str] | None = None,
    ) -> None:
        raw = _with_flags(voice_filter, output, song)
        resolved = parody.resolve_parody_song(song)
        label = resolved.title if resolved is not None else song
        await self._run(
            interaction,
            lambda ctx: self.tts._run_parody(ctx, raw),
            ack=f"🎵 Playing parody: {label}",
        )

    @app_commands.command(
        name="translate",
        description=(
            "Translate between natural or fictional languages (text, IPA, voice)."
        ),
    )
    @app_commands.describe(
        text="Text to translate (in any language)",
        language="Target language (default: English)",
        from_language="Optional source language (auto-detected if omitted)",
        voice_filter="Optional audio filter",
        output="Where to send the audio",
    )
    @app_commands.autocomplete(
        language=language_autocomplete, from_language=language_autocomplete
    )
    @app_commands.choices(voice_filter=FILTER_CHOICES, output=OUTPUT_CHOICES)
    async def slash_translate(
        self,
        interaction: discord.Interaction,
        text: str,
        language: str = "English",
        from_language: str = "",
        voice_filter: app_commands.Choice[str] | None = None,
        output: app_commands.Choice[str] | None = None,
    ) -> None:
        lang_spec = (
            f"{from_language.strip()}->{language.strip()}"
            if from_language.strip()
            else language.strip()
        )
        raw = _with_flags(voice_filter, output, f"{lang_spec} {text}")
        await self._run(
            interaction,
            lambda ctx: self.tts._run_translate(ctx, raw, use_super=False),
            ack=f"🌐 Translating to {language}: {text[:100]}",
        )

    @app_commands.command(
        name="skit",
        description="Write and voice-act a short multi-capybara comedy skit.",
    )
    @app_commands.describe(
        topic="What the skit should be about",
        voice_filter="Optional audio filter",
        output="Where to send the audio",
    )
    @app_commands.choices(voice_filter=FILTER_CHOICES, output=OUTPUT_CHOICES)
    async def slash_skit(
        self,
        interaction: discord.Interaction,
        topic: str,
        voice_filter: app_commands.Choice[str] | None = None,
        output: app_commands.Choice[str] | None = None,
    ) -> None:
        raw = _with_flags(voice_filter, output, topic)
        await self._run(
            interaction, lambda ctx: self.tts._run_skit(ctx, raw, use_super=False)
        )

    @app_commands.command(
        name="play",
        description="Play or queue a song or playlist, or open the live VC controller.",
    )
    @app_commands.describe(
        song="Song name, YouTube URL/playlist, or leave empty to open controls",
        play_next="Insert at the front of the queue to play right after this song",
        pick="Show top matches so you can pick the exact version",
    )
    async def slash_play(
        self,
        interaction: discord.Interaction,
        song: str = "",
        play_next: bool = False,
        pick: bool = False,
    ) -> None:
        cleaned = song.strip()
        runner = (
            (
                lambda ctx: self.music.play_track(
                    ctx, cleaned, play_next=play_next, force_picker=pick
                )
            )
            if cleaned
            else (lambda ctx: self.music.open_controller(ctx))
        )
        await self._run(interaction, runner)

    @app_commands.command(
        name="playlist",
        description="Browse, save, edit, or play saved server music playlists.",
    )
    @app_commands.describe(
        action="What to do with playlists (leave default to open the interactive hub)",
        name="Playlist name",
        song_or_url="Optional song name or YouTube URL (for add / import)",
    )
    async def slash_playlist(
        self,
        interaction: discord.Interaction,
        action: Literal[
            "browse",
            "play",
            "shuffle",
            "save",
            "add",
            "import",
            "show",
            "create",
            "delete",
        ] = "browse",
        name: str = "",
        song_or_url: str = "",
    ) -> None:
        if action == "browse":
            raw = ""
        else:
            raw = " ".join(p for p in (action, name.strip(), song_or_url.strip()) if p)
        await self._run(
            interaction,
            lambda ctx: call_cmd(self.music.playlist, self.music, ctx, action=raw),
        )

    @app_commands.command(name="queue", description="Show the VC music queue.")
    async def slash_queue(self, interaction: discord.Interaction) -> None:
        await self._run(
            interaction, lambda ctx: call_cmd(self.music.queue, self.music, ctx)
        )

    @app_commands.command(
        name="loop",
        description="Loop the current song, the entire queue, or turn loop off.",
    )
    @app_commands.describe(mode="Loop mode: single song, all songs in queue, or off")
    async def slash_loop(
        self,
        interaction: discord.Interaction,
        mode: Literal["single", "all", "off"] = "single",
    ) -> None:
        await self._run(
            interaction,
            lambda ctx: call_cmd(self.music.loop, self.music, ctx, mode=mode),
            ack=f"🔁 Loop set to **{mode}**.",
        )

    @app_commands.command(
        name="shuffle", description="Shuffle the music queue or toggle shuffle mode."
    )
    @app_commands.describe(mode="Toggle/shuffle now, turn on, or turn off")
    async def slash_shuffle(
        self,
        interaction: discord.Interaction,
        mode: Literal["toggle", "on", "off"] = "toggle",
    ) -> None:
        arg = "" if mode == "toggle" else mode
        await self._run(
            interaction,
            lambda ctx: call_cmd(self.music.shuffle, self.music, ctx, mode=arg),
            ack="🔀 Updated shuffle.",
        )

    @app_commands.command(
        name="pause", description="Pause or resume the currently playing song."
    )
    async def slash_pause(self, interaction: discord.Interaction) -> None:
        await self._run(
            interaction,
            lambda ctx: call_cmd(self.music.pause, self.music, ctx),
            ack="⏯️ Updated playback.",
        )

    @app_commands.command(name="skip", description="Skip the current TTS line or song.")
    @app_commands.describe(clear_all="Also clear everything queued next")
    async def slash_skip(
        self, interaction: discord.Interaction, clear_all: bool = False
    ) -> None:
        mode = "all" if clear_all else ""
        await self._run(
            interaction,
            lambda ctx: call_cmd(self.tts.skip, self.tts, ctx, mode),
            ack=f"⏭️ **{interaction.user.display_name}** skipped!",
        )

    @app_commands.command(
        name="stop", description="Stop music playback and clear the queue."
    )
    async def slash_stop(self, interaction: discord.Interaction) -> None:
        await self._run(
            interaction,
            lambda ctx: call_cmd(self.music.stop, self.music, ctx),
            ack="⏹️ Stopped music and cleared the queue.",
        )

    @app_commands.command(
        name="gameshow",
        description=(
            "Host a live voice game show in VC "
            "(Trivia, WYR, Quiplash, Priorities; supports bots=N)."
        ),
    )
    @app_commands.describe(
        mode="Game mode to start (or stop)",
        rounds="Number of rounds (1 to 20; Trivia/WYR/Quiplash)",
        bots="Optional AI capybara bot players (0 to 5, e.g. bots=2)",
        topic="Optional trivia topic (Trivia mode only)",
    )
    async def slash_gameshow(
        self,
        interaction: discord.Interaction,
        mode: Literal["trivia", "wyr", "quip", "priorities", "stop", "menu"] = "menu",
        rounds: app_commands.Range[int, 1, 20] = 3,
        bots: app_commands.Range[int, 0, 5] | None = None,
        topic: str = "",
    ) -> None:
        if mode in ("menu", "stop"):
            args = "" if mode == "menu" else "stop"
        elif mode == "priorities":
            parts = ["priorities"]
            if bots is not None:
                parts.append(f"bots={bots}")
            args = " ".join(parts)
        else:
            parts = [mode, str(rounds)]
            if bots is not None:
                parts.append(f"bots={bots}")
            if cleaned_topic := " ".join(topic.split()).strip():
                parts.append(cleaned_topic)
            args = " ".join(parts)
        await self._run(
            interaction,
            lambda ctx: call_cmd(self.gameshow.gameshow, self.gameshow, ctx, args=args),
        )

    @app_commands.command(
        name="wordle",
        description="Open the interactive Bellman-optimal Wordle solver.",
    )
    @app_commands.describe(preset="Optional dictionary & strategy preset")
    @app_commands.choices(preset=WORDLE_PRESET_CHOICES)
    async def slash_wordle(
        self,
        interaction: discord.Interaction,
        preset: app_commands.Choice[str] | None = None,
    ) -> None:
        args = ""
        if preset is not None:
            for key, _label, dict_id, strat, hard in PRESET_OPTIONS:
                if key == preset.value:
                    parts = [strat]
                    if hard:
                        parts.append("hard")
                    if dict_id != "nyt-3209":
                        parts.append(dict_id)
                    args = " ".join(parts)
                    break
        await self._run(
            interaction,
            lambda ctx: call_cmd(self.wordle.wordle, self.wordle, ctx, args=args),
            guild_only=False,
        )

    @app_commands.command(
        name="cryptic",
        description="Play single-word cryptic clues with definition, trick, and rule.",
    )
    @app_commands.describe(
        trick="Optional trick to practice (defaults to adaptive difficulty)",
        answer="Optional answer guess for the active clue",
    )
    @app_commands.choices(trick=_choices(CRYPTIC_TRICK_CHOICES))
    async def slash_cryptic(
        self,
        interaction: discord.Interaction,
        trick: app_commands.Choice[str] | None = None,
        answer: str = "",
    ) -> None:
        if self.cryptic is None:
            await _ephemeral(interaction, "Cryptic clues are not enabled on this bot.")
            return
        cleaned_answer = answer.strip()
        if trick is not None and cleaned_answer:
            self._record_usage(interaction, ok=False, fallback="cryptic")
            await _ephemeral(
                interaction,
                "Choose either `trick` (to start a new clue) or `answer` "
                "(to guess the active clue), not both.",
            )
            return
        if trick is not None:
            args = trick.value
        elif cleaned_answer:
            args = cleaned_answer
        else:
            args = ""
        cr = self.cryptic
        await self._run(
            interaction,
            lambda ctx: call_cmd(cr.cryptic, cr, ctx, args=args),
            guild_only=False,
        )

    @app_commands.command(
        name="capywordle",
        description="Play Capybara Adversarial Wordle (Normal/Hard toggles + hints).",
    )
    @app_commands.describe(
        mode="Choose Adversarial or Classic, Normal or Hard Mode",
        guess="Optional 5-letter word to guess right away",
    )
    @app_commands.choices(mode=CAPYWORDLE_MODE_CHOICES)
    async def slash_capywordle(
        self,
        interaction: discord.Interaction,
        mode: app_commands.Choice[str] | None = None,
        guess: str = "",
    ) -> None:
        if self.capywordle is None:
            await _ephemeral(interaction, "CapyWordle is not enabled on this bot.")
            return
        parts: list[str] = []
        if mode is not None:
            for key, _label, adv, hard in CAPYWORDLE_MODE_OPTIONS:
                if key == mode.value:
                    parts.append("adversarial" if adv else "classic")
                    parts.append("hard" if hard else "normal")
                    break
        cleaned_guess = guess.strip()
        if cleaned_guess:
            parts.append(cleaned_guess)
        args = " ".join(parts)
        cw = self.capywordle
        await self._run(
            interaction,
            lambda ctx: call_cmd(cw.capywordle, cw, ctx, args=args),
            guild_only=False,
        )

    @app_commands.command(
        name="wordle_analyse",
        description="Grade a Wordle game with human and machine optimal scores.",
    )
    @app_commands.describe(
        words="Space-separated 5-letter guesses with the last word as the answer",
        adversarial="Score against adversarial dodging (Absurdle / CapyWordle)",
        hard_mode="Auto-detect Hard Mode from guesses, or force Hard / Normal",
        loss="Check if you ran out of guesses (last word is the missed answer)",
    )
    @app_commands.choices(hard_mode=ANALYSE_HARD_CHOICES)
    async def slash_wordle_analyse(
        self,
        interaction: discord.Interaction,
        words: str = "",
        adversarial: bool = False,
        hard_mode: app_commands.Choice[str] | None = None,
        loss: bool = False,
    ) -> None:
        if self.wordle_analyse is None:
            await _ephemeral(interaction, "Wordle analysis is not enabled on this bot.")
            return
        parts: list[str] = []
        if adversarial:
            parts.append("--adv")
        if hard_mode is not None and hard_mode.value in {"hard", "normal"}:
            parts.append(f"--{hard_mode.value}")
        if loss:
            parts.append("--loss")
        if words.strip():
            parts.append(words.strip())
        args = " ".join(parts)
        wa = self.wordle_analyse
        await self._run(
            interaction,
            lambda ctx: call_cmd(wa.wordle_analyse, wa, ctx, args=args),
            guild_only=False,
        )

    @app_commands.command(
        name="voice",
        description="Set your saved TTS voice and/or default audio filter.",
    )
    @app_commands.describe(
        preset="Pick a TTS voice",
        voice_filter="Pick a saved default filter (or Clean to clear)",
    )
    @app_commands.choices(preset=VOICE_PRESET_CHOICES, voice_filter=FILTER_CHOICES)
    async def slash_voice(
        self,
        interaction: discord.Interaction,
        preset: app_commands.Choice[str] | None = None,
        voice_filter: app_commands.Choice[str] | None = None,
    ) -> None:
        async def runner(ctx: commands.Context[commands.Bot]) -> None:
            if ctx.guild is not None and voice_filter is not None:
                val = "" if voice_filter.value == "clean" else voice_filter.value
                self.tts.set_filter_pref(ctx.guild.id, ctx.author.id, val)
            if preset is not None or voice_filter is None:
                await call_cmd(
                    self.tts.voice, self.tts, ctx, name=preset.value if preset else ""
                )
            else:
                choice = "off" if voice_filter.value == "clean" else voice_filter.value
                await call_cmd(self.tts.filters, self.tts, ctx, choice=choice)

        await self._run(interaction, runner)

    @app_commands.command(
        name="super",
        description="Turn Gemini Super Mode ON/OFF for all your commands.",
    )
    @app_commands.describe(mode="Toggle, turn on, turn off, or view Super Mode help")
    async def slash_super(
        self,
        interaction: discord.Interaction,
        mode: Literal["toggle", "on", "off", "status", "help"] = "toggle",
    ) -> None:
        raw = "" if mode == "help" else mode
        await self._run(
            interaction,
            lambda ctx: call_cmd(self.tts.super_voice, self.tts, ctx, text=raw),
        )

    @app_commands.command(
        name="intro", description="Set or clear your VC entrance greeting."
    )
    @app_commands.describe(line="Greeting line to speak when you join VC (or 'off')")
    async def slash_intro(
        self, interaction: discord.Interaction, line: str = ""
    ) -> None:
        await self._run(
            interaction, lambda ctx: self.tts._run_intro(ctx, line, use_super=False)
        )

    @app_commands.command(
        name="autotts",
        description="Toggle automatic TTS for your plain messages in VC chat.",
    )
    @app_commands.describe(mode="Toggle, turn off, or force super")
    async def slash_autotts(
        self,
        interaction: discord.Interaction,
        mode: Literal["toggle", "off", "super"] = "toggle",
    ) -> None:
        arg = "" if mode == "toggle" else mode
        await self._run(
            interaction, lambda ctx: self.tts._run_autotts(ctx, arg, use_super=False)
        )

    @app_commands.command(
        name="karaoke",
        description=(
            "Start synced karaoke with key/pitch control, melody guides, MP4, "
            "or VC stage."
        ),
    )
    @app_commands.describe(
        song="Song/URL, empty for live controls, or queue/skip/replay/pause/clear/stop",
        pitch="Transpose key in semitones (-12 to +12, default 0)",
        offset="Lyric sync offset in seconds (e.g. -0.5 or +0.5)",
        text_only="Render an inline karaoke .mp4 video in chat even if in VC",
        lyrics="Optional custom lyrics or LRC text",
    )
    async def slash_karaoke(
        self,
        interaction: discord.Interaction,
        song: str = "",
        pitch: app_commands.Range[int, -12, 12] = 0,
        offset: app_commands.Range[float, -15.0, 15.0] = 0.0,
        text_only: bool = False,
        lyrics: str | None = None,
    ) -> None:
        karaoke = await self._require(
            interaction, self.karaoke, "Karaoke is not enabled on this bot."
        )
        if karaoke is None:
            return
        parts = [song.strip()]
        if pitch != 0:
            parts.extend(["--pitch", str(pitch)])
        if abs(offset) >= 0.01:
            parts.extend(["--offset", f"{offset:+.2f}"])
        if text_only:
            parts.append("--text")
        if lyrics and lyrics.strip():
            parts.extend(["--lyrics", lyrics.strip()])
        raw = " ".join(p for p in parts if p)
        await self._run(
            interaction, lambda ctx: karaoke.start_karaoke(ctx, raw), guild_only=False
        )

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
        clips = await self._require(
            interaction,
            self.clips,
            "Clips are not enabled on this bot.",
            guild_msg="Use clips inside a server channel.",
            check_channel=True,
        )
        if clips is None or interaction.guild is None:
            return
        try:
            await interaction.response.defer()
        except discord.HTTPException:
            return
        try:
            await clips.replay_clip_to_channel(
                guild=interaction.guild,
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
        clips = await self._require(
            interaction,
            self.clips,
            "Clips are not enabled on this bot.",
            guild_msg="Use clips inside a server channel.",
            check_channel=True,
        )
        if clips is None or interaction.guild is None:
            return
        target = parse_message_target(
            message,
            current_guild_id=interaction.guild.id,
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
                guild=interaction.guild, member=interaction.user, target=target
            )
            clip, dedup = await clips.ingest_and_save_message(
                guild=interaction.guild,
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
        clips = await self._require(
            interaction,
            self.clips,
            "Clips are not enabled on this bot.",
            guild_msg="Use clips inside a server channel.",
            check_channel=True,
        )
        if clips is None or interaction.guild is None:
            return
        card = clips.build_list_card(
            guild_id=interaction.guild.id,
            channel=interaction.channel,
            query=query,
            sort=sort,
        )
        with contextlib.suppress(discord.HTTPException):
            await interaction.response.send_message(
                view=card, ephemeral=True, allowed_mentions=ui.NONE
            )
            if card.timeout is not None:
                with contextlib.suppress(discord.HTTPException):
                    card.message = await interaction.original_response()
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
        clips = await self._require(
            interaction,
            self.clips,
            "Clips are not enabled on this bot.",
            guild_msg="Use clips inside a server channel.",
            check_channel=True,
        )
        if clips is None or interaction.guild is None:
            return
        clip = clips.store.get_clip(interaction.guild.id, name)
        if clip is None:
            await _ephemeral(interaction, f"No clip named `{name}` exists.")
            return
        if clip.source_is_nsfw and not is_channel_nsfw(interaction.channel):
            await _ephemeral(
                interaction,
                "That clip is NSFW — view its info in an age-restricted channel.",
            )
            return
        card = clips.build_info_card(clip)
        with contextlib.suppress(discord.HTTPException):
            await interaction.response.send_message(
                view=card,
                ephemeral=True,
                allowed_mentions=ui.NONE,
            )
            if card.timeout is not None:
                with contextlib.suppress(discord.HTTPException):
                    card.message = await interaction.original_response()
        self._record_usage(interaction, ok=True, fallback="clip info")

    @clip_slash.command(name="stats", description="Show server clip storage and quota.")
    async def slash_clip_stats(self, interaction: discord.Interaction) -> None:
        clips = await self._require(
            interaction,
            self.clips,
            "Clips are not enabled on this bot.",
            guild_msg="Use clips inside a server channel.",
            check_channel=True,
        )
        if clips is None or interaction.guild is None:
            return
        card = clips.build_stats_card(interaction.guild.id)
        with contextlib.suppress(discord.HTTPException):
            await interaction.response.send_message(
                view=card,
                ephemeral=True,
                allowed_mentions=ui.NONE,
            )
            if card.timeout is not None:
                with contextlib.suppress(discord.HTTPException):
                    card.message = await interaction.original_response()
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
        clips = await self._require(
            interaction,
            self.clips,
            "Clips are not enabled on this bot.",
            guild_msg="Use clips inside a server channel.",
            check_channel=True,
        )
        if clips is None or interaction.guild is None:
            return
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
        attached_text = ""
        if file is not None:
            if file.size > 65_536:
                self._record_usage(interaction, ok=False, fallback=mode)
                with contextlib.suppress(discord.HTTPException):
                    await interaction.followup.send(
                        f"File `{file.filename}` is too large (max 64 KB).",
                        ephemeral=True,
                        allowed_mentions=ui.NONE,
                    )
                return
            try:
                attached_text = (await file.read()).decode("utf-8", "replace")
            except discord.HTTPException:
                attached_text = ""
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
        sent_msg: discord.Message | None = None
        with contextlib.suppress(discord.HTTPException):
            if out.png_pages:
                sent_msg = await interaction.followup.send(
                    files=out.make_files(), allowed_mentions=ui.NONE, wait=True
                )
            elif out.error is not None:
                sent_msg = await interaction.followup.send(
                    out.error[:1950], allowed_mentions=ui.NONE, wait=True
                )
            elif out.debug_view is not None:
                sent_msg = await interaction.followup.send(
                    view=out.debug_view,
                    files=out.debug_view.make_initial_files(),
                    ephemeral=True,
                    allowed_mentions=ui.NONE,
                    wait=True,
                )
                if sent_msg is not None and hasattr(out.debug_view, "message"):
                    out.debug_view.message = sent_msg
            elif out.card is not None:
                sent_msg = await _send_card_followup(interaction, out.card, wait=True)
        if out.trace is not None and sent_msg is not None:
            search.render_traces.bind_messages(out.trace, reply_message_id=sent_msg.id)
        self._record_usage(interaction, ok=True, fallback=mode)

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
    @app_commands.choices(mode=_choices((("LaTeX", "latex"), ("Typst", "typst"))))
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

    @commands.command(hidden=True, help="Sync Discord slash commands (owner only).")
    @commands.is_owner()
    async def sync(self, ctx: commands.Context[commands.Bot]) -> None:
        synced = await self.bot.tree.sync()
        await ui.show(
            ctx,
            ui.card(f"Synced **{len(synced)}** slash commands globally.", ui.OTHER),
        )
