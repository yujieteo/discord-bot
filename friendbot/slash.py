import contextlib
import logging
from collections.abc import Awaitable, Callable
from typing import Any, Literal

import discord
from discord import app_commands
from discord.ext import commands

from friendbot import parody, ui
from friendbot.adventure import Adventure
from friendbot.ask import Ask
from friendbot.clips import (
    ClipPermissionError,
    ClipRateLimitError,
    Clips,
    is_channel_nsfw,
    parse_message_target,
)
from friendbot.clips_media import MediaError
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

log = logging.getLogger(__name__)

CAPY_CHOICES: list[app_commands.Choice[str]] = [
    app_commands.Choice(name="Grandpa (elder capybara)", value="Grandpa"),
    app_commands.Choice(name="Pip (young inventor)", value="Pip"),
    app_commands.Choice(name="Mabel (collector)", value="Mabel"),
    app_commands.Choice(name="Pebble (baby capybara)", value="Pebble"),
    app_commands.Choice(name="Karen (standards inspector)", value="Karen"),
]

FILTER_CHOICES: list[app_commands.Choice[str]] = [
    app_commands.Choice(name="Clean (no filter)", value="clean"),
    *(
        app_commands.Choice(name=f"{f.label} — {f.description}", value=f.key)
        for f in VOICE_FILTERS
    ),
]

OUTPUT_CHOICES: list[app_commands.Choice[str]] = [
    app_commands.Choice(name="Auto (VC if in one, else voice note)", value="auto"),
    app_commands.Choice(name="Voice note in text chat", value="note"),
    app_commands.Choice(name="Voice channel only", value="vc"),
    app_commands.Choice(name="Both VC and voice note", value="both"),
]

CHOIR_STYLE_CHOICES: list[app_commands.Choice[str]] = [
    app_commands.Choice(name="Cathedral Choir (default)", value=""),
    app_commands.Choice(name="Gospel Choir", value="gospel"),
    app_commands.Choice(name="Barbershop Quartet", value="barbershop"),
    app_commands.Choice(name="Sea Shanty", value="sea shanty"),
    app_commands.Choice(name="Grand Opera", value="opera"),
    app_commands.Choice(name="Soft Lullaby", value="lullaby"),
]

SING_STYLE_CHOICES: list[app_commands.Choice[str]] = [
    app_commands.Choice(name="Pop (default)", value="pop"),
    app_commands.Choice(name="T-Pain autotune", value="tpain"),
    app_commands.Choice(name="Opera", value="opera"),
    app_commands.Choice(name="Happy Birthday", value="birthday"),
    app_commands.Choice(name="Trap", value="trap"),
    app_commands.Choice(name="Robot", value="robot"),
    app_commands.Choice(name="Siren", value="siren"),
]

PARODY_SONG_CHOICES: list[app_commands.Choice[str]] = [
    *(
        app_commands.Choice(
            name=f"{song.emoji} {song.title} ({song.key_name})",
            value=song.key,
        )
        for song in parody.PARODY_SONGS
    ),
    app_commands.Choice(name="🎲 Random Capy Parody", value="random"),
]

VOICE_PRESET_CHOICES: list[app_commands.Choice[str]] = [
    app_commands.Choice(name=preset.label, value=preset.key) for preset in PRESETS
]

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

WORDLE_PRESET_CHOICES: list[app_commands.Choice[str]] = [
    app_commands.Choice(name=label, value=key) for key, label, _, _, _ in PRESET_OPTIONS
]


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
        adventure: Adventure | None = None,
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
        self.adventure = adventure
        self.clips = clips
        self.search = search
        self._save_clip_ctx_menu: app_commands.ContextMenu | None = None
        if clips is not None:
            self._save_clip_ctx_menu = app_commands.ContextMenu(
                name="Save as Clip",
                callback=self._ctx_save_clip,
            )
            self.bot.tree.add_command(self._save_clip_ctx_menu)
        self._debug_render_ctx_menu: app_commands.ContextMenu | None = None
        if search is not None:
            self._debug_render_ctx_menu = app_commands.ContextMenu(
                name="Debug Render",
                callback=self._ctx_debug_render,
            )
            self.bot.tree.add_command(self._debug_render_ctx_menu)

    async def cog_unload(self) -> None:
        if self._save_clip_ctx_menu is not None:
            self.bot.tree.remove_command(
                self._save_clip_ctx_menu.name,
                type=self._save_clip_ctx_menu.type,
            )
        if self._debug_render_ctx_menu is not None:
            self.bot.tree.remove_command(
                self._debug_render_ctx_menu.name,
                type=self._debug_render_ctx_menu.type,
            )

    async def _ctx_save_clip(
        self, interaction: discord.Interaction, message: discord.Message
    ) -> None:
        clips = self.clips
        if clips is None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Clips are not enabled on this bot.", ephemeral=True
                )
            return
        await clips.open_save_modal_from_context_menu(interaction, message)

    async def _ctx_debug_render(
        self, interaction: discord.Interaction, message: discord.Message
    ) -> None:
        search = self.search
        if search is None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Math renderer is not enabled on this bot.", ephemeral=True
                )
            return
        await search.open_debug_from_context_menu(interaction, message)

    async def _clip_autocomplete(
        self, interaction: discord.Interaction, current: str
    ) -> list[app_commands.Choice[str]]:
        clips = self.clips
        if clips is None or interaction.guild is None:
            return []
        hits = clips.store.autocomplete_clips(
            interaction.guild.id,
            current,
            include_nsfw=is_channel_nsfw(interaction.channel),
            limit=25,
        )
        choices: list[app_commands.Choice[str]] = []
        for hit in hits[:25]:
            tag = " [NSFW]" if hit.source_is_nsfw else ""
            label = f"{hit.display_name}{tag} ({hit.use_count} uses)"
            choices.append(
                app_commands.Choice(name=label[:100], value=hit.canonical_name[:100])
            )
        return choices

    async def _search_autocomplete(
        self, interaction: discord.Interaction, current: str
    ) -> list[app_commands.Choice[str]]:
        del interaction
        search = self.search
        if search is None:
            return []
        hits = search.autocomplete_queries(current, limit=25)
        return [app_commands.Choice(name=h[:100], value=h[:100]) for h in hits[:25]]

    async def _run(
        self,
        interaction: discord.Interaction,
        runner: Callable[[commands.Context[commands.Bot]], Awaitable[None]],
        *,
        guild_only: bool = True,
        ack: str = "Done!",
    ) -> None:
        if guild_only and interaction.guild is None:
            with contextlib.suppress(discord.HTTPException):
                await interaction.response.send_message(
                    "Use this command inside a server channel.", ephemeral=True
                )
            return
        if not can_post(interaction.channel):
            with contextlib.suppress(discord.HTTPException):
                await interaction.response.send_message(
                    "Capyslop isn't enabled in this channel.", ephemeral=True
                )
            return
        try:
            await interaction.response.defer()
        except discord.NotFound:
            log.warning(
                "Slash interaction expired before defer: %s", interaction.command
            )
            return
        except discord.HTTPException:
            log.warning(
                "Slash interaction failed to defer: %s",
                interaction.command,
                exc_info=True,
            )
            return
        ctx = await commands.Context.from_interaction(interaction)
        sent = False
        orig_send = ctx.send

        async def tracked_send(*args: Any, **kwargs: Any) -> discord.Message:
            nonlocal sent
            sent = True
            return await orig_send(*args, **kwargs)

        ctx.send = tracked_send  # type: ignore[method-assign]
        try:
            await runner(ctx)
        except Exception:
            log.exception("Slash command %s failed", interaction.command)
            if not sent:
                with contextlib.suppress(discord.HTTPException):
                    await interaction.followup.send(
                        view=ui.card("Something went wrong — try again!", ui.CAPY),
                        allowed_mentions=ui.NONE,
                    )
            return
        if not sent:
            with contextlib.suppress(discord.HTTPException):
                await interaction.followup.send(
                    view=ui.card(ack, ui.CAPY),
                    allowed_mentions=ui.NONE,
                )

    @app_commands.command(
        name="menu", description="Open the interactive Capyslop command center."
    )
    async def slash_menu(self, interaction: discord.Interaction) -> None:
        await self._run(
            interaction,
            lambda ctx: call_cmd(self.hub.menu, self.hub, ctx),
            guild_only=False,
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
        prefix = build_flag_prefix(
            voice_filter.value if voice_filter else None,
            output.value if output else None,
        )
        raw = f"{prefix} {message}".strip()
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
        style=CHOIR_STYLE_CHOICES,
        voice_filter=FILTER_CHOICES,
        output=OUTPUT_CHOICES,
    )
    async def slash_choir(
        self,
        interaction: discord.Interaction,
        lyrics: str,
        style: app_commands.Choice[str] | None = None,
        voice_filter: app_commands.Choice[str] | None = None,
        output: app_commands.Choice[str] | None = None,
    ) -> None:
        prefix = build_flag_prefix(
            voice_filter.value if voice_filter else None,
            output.value if output else None,
        )
        styled = f"({style.value}) {lyrics}" if (style and style.value) else lyrics
        raw = f"{prefix} {styled}".strip()
        await self._run(
            interaction,
            lambda ctx: call_cmd(self.tts.choir, self.tts, ctx, text=raw),
            ack=f"🎼 Choir queued: {lyrics[:120]}",
        )

    @app_commands.command(
        name="sing",
        description="Sing lyrics in VC or send a singing voice message.",
    )
    @app_commands.describe(
        lyrics="Lyrics to sing",
        style="Singing style",
        voice_filter="Optional audio filter",
        output="Where to send the audio",
    )
    @app_commands.choices(
        style=SING_STYLE_CHOICES,
        voice_filter=FILTER_CHOICES,
        output=OUTPUT_CHOICES,
    )
    async def slash_sing(
        self,
        interaction: discord.Interaction,
        lyrics: str,
        style: app_commands.Choice[str] | None = None,
        voice_filter: app_commands.Choice[str] | None = None,
        output: app_commands.Choice[str] | None = None,
    ) -> None:
        prefix = build_flag_prefix(
            voice_filter.value if voice_filter else None,
            output.value if output else None,
        )
        styled = f"{style.value} {lyrics}" if style else lyrics
        raw = f"{prefix} {styled}".strip()
        await self._run(
            interaction,
            lambda ctx: self.tts._run_sing(ctx, raw, use_super=False),
            ack=f"🎵 Singing: {lyrics[:120]}",
        )

    @app_commands.command(
        name="parody",
        description="Play one of 30 on-key Capy kids' song parodies in VC or note.",
    )
    @app_commands.describe(
        song="Which Capy parody song to play (type to search or 'random')",
        voice_filter="Optional audio filter",
        output="Where to send the audio",
    )
    @app_commands.autocomplete(song=parody_song_autocomplete)
    @app_commands.choices(
        voice_filter=FILTER_CHOICES,
        output=OUTPUT_CHOICES,
    )
    async def slash_parody(
        self,
        interaction: discord.Interaction,
        song: str,
        voice_filter: app_commands.Choice[str] | None = None,
        output: app_commands.Choice[str] | None = None,
    ) -> None:
        prefix = build_flag_prefix(
            voice_filter.value if voice_filter else None,
            output.value if output else None,
        )
        raw = f"{prefix} {song}".strip()
        resolved = parody.resolve_parody_song(song)
        label = resolved.title if resolved is not None else song
        await self._run(
            interaction,
            lambda ctx: self.tts._run_parody(ctx, raw),
            ack=f"🎵 Playing parody: {label}",
        )

    @app_commands.command(
        name="translate",
        description="All-way translate any language to any language (text + voice).",
    )
    @app_commands.describe(
        text="Text to translate (in any language)",
        language="Target language (default: English)",
        from_language="Optional source language (auto-detected if omitted)",
        voice_filter="Optional audio filter",
        output="Where to send the audio",
    )
    @app_commands.autocomplete(
        language=language_autocomplete,
        from_language=language_autocomplete,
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
        prefix = build_flag_prefix(
            voice_filter.value if voice_filter else None,
            output.value if output else None,
        )
        lang_spec = (
            f"{from_language.strip()}->{language.strip()}"
            if from_language.strip()
            else language.strip()
        )
        raw = f"{prefix} {lang_spec} {text}".strip()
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
        prefix = build_flag_prefix(
            voice_filter.value if voice_filter else None,
            output.value if output else None,
        )
        raw = f"{prefix} {topic}".strip()
        await self._run(
            interaction,
            lambda ctx: self.tts._run_skit(ctx, raw, use_super=False),
        )

    @app_commands.command(
        name="play",
        description="Play/queue a song or playlist, or open the live VC controller.",
    )
    @app_commands.describe(
        song="Song name, YouTube URL/playlist, or leave empty to open controls",
        play_next="Insert at the front of the queue to play right after this song",
    )
    async def slash_play(
        self,
        interaction: discord.Interaction,
        song: str = "",
        play_next: bool = False,
    ) -> None:
        cleaned = song.strip()
        if not cleaned:
            await self._run(
                interaction,
                lambda ctx: self.music.open_controller(ctx),
            )
            return
        await self._run(
            interaction,
            lambda ctx: self.music.play_track(ctx, cleaned, play_next=play_next),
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
            ack="⏭️ Skipped!",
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
            "(Trivia, WYR, Quiplash; supports bots=N)."
        ),
    )
    @app_commands.describe(
        mode="Game mode to start (or stop)",
        rounds="Number of rounds (1 to 20)",
        bots="Optional AI capybara bot players (0 to 5, e.g. bots=2)",
        topic="Optional trivia topic (Trivia mode only)",
    )
    async def slash_gameshow(
        self,
        interaction: discord.Interaction,
        mode: Literal["trivia", "wyr", "quip", "stop", "menu"] = "menu",
        rounds: app_commands.Range[int, 1, 20] = 3,
        bots: app_commands.Range[int, 0, 5] | None = None,
        topic: str = "",
    ) -> None:
        if mode == "menu":
            args = ""
        elif mode == "stop":
            args = "stop"
        else:
            parts = [mode, str(rounds)]
            if bots is not None:
                parts.append(f"bots={bots}")
            cleaned_topic = " ".join(topic.split()).strip()
            if cleaned_topic:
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
            guild = ctx.guild
            if guild is not None and voice_filter is not None:
                val = "" if voice_filter.value == "clean" else voice_filter.value
                self.tts.set_filter_pref(guild.id, ctx.author.id, val)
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
        name="intro",
        description="Set or clear your VC entrance greeting.",
    )
    @app_commands.describe(line="Greeting line to speak when you join VC (or 'off')")
    async def slash_intro(
        self, interaction: discord.Interaction, line: str = ""
    ) -> None:
        await self._run(
            interaction,
            lambda ctx: self.tts._run_intro(ctx, line, use_super=False),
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
            interaction,
            lambda ctx: self.tts._run_autotts(ctx, arg, use_super=False),
        )

    @app_commands.command(
        name="karaoke",
        description=(
            "Synced karaoke with key/pitch control, melody guides, "
            "inline MP4, or VC teleprompter."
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
        karaoke = self.karaoke
        if karaoke is None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Karaoke is not enabled on this bot.", ephemeral=True
                )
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
            interaction,
            lambda ctx: karaoke.start_karaoke(ctx, raw),
            guild_only=False,
        )

    @app_commands.command(
        name="adventure",
        description=(
            "Play The Sunken Bell of Reedmire (visual CYOA with passcode saves)."
        ),
    )
    async def slash_adventure(self, interaction: discord.Interaction) -> None:
        adventure = self.adventure
        if adventure is None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Adventure is not enabled on this bot.", ephemeral=True
                )
            return
        await adventure.open_launcher_from_slash(interaction)

    @app_commands.command(
        name="c",
        description="Replay a saved server clip by name or alias.",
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
        clips = self.clips
        if clips is None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Clips are not enabled on this bot.", ephemeral=True
                )
            return
        if interaction.guild is None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Use clips inside a server channel.", ephemeral=True
                )
            return
        if not can_post(interaction.channel):
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Capyslop isn't enabled in this channel.", ephemeral=True
                )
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
        except (
            ClipPermissionError,
            ClipRateLimitError,
            ClipStorageError,
            MediaError,
        ) as exc:
            with contextlib.suppress(discord.HTTPException):
                await interaction.followup.send(
                    str(exc), ephemeral=True, allowed_mentions=ui.NONE
                )
        except Exception:
            log.exception("Failed to replay clip %s via slash", name)
            with contextlib.suppress(discord.HTTPException):
                await interaction.followup.send(
                    "Failed to replay that clip — try again.",
                    ephemeral=True,
                    allowed_mentions=ui.NONE,
                )

    clip_slash = app_commands.Group(
        name="clip",
        description="Save, search, and manage shared server clips.",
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
        clips = self.clips
        if clips is None or interaction.guild is None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Use clips inside a server channel.", ephemeral=True
                )
            return
        if not can_post(interaction.channel):
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Capyslop isn't enabled in this channel.", ephemeral=True
                )
            return
        target = parse_message_target(
            message,
            current_guild_id=interaction.guild.id,
            current_channel_id=getattr(interaction.channel, "id", 0),
        )
        if target is None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Pass a valid Discord message link or message ID (or right-click "
                    "any message → **Apps → Save as Clip**).",
                    ephemeral=True,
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
        except (
            ClipPermissionError,
            ClipRateLimitError,
            ClipStorageError,
            MediaError,
        ) as exc:
            with contextlib.suppress(discord.HTTPException):
                await interaction.followup.send(
                    str(exc), ephemeral=True, allowed_mentions=ui.NONE
                )
            return
        with contextlib.suppress(discord.HTTPException):
            await interaction.followup.send(
                clips.format_saved_summary(clip, dedup_count=dedup),
                ephemeral=True,
                allowed_mentions=ui.NONE,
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
        clips = self.clips
        if clips is None or interaction.guild is None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Use clips inside a server channel.", ephemeral=True
                )
            return
        if not can_post(interaction.channel):
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Capyslop isn't enabled in this channel.", ephemeral=True
                )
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

    @clip_slash.command(
        name="info",
        description="Show provenance, attachments, aliases, and usage for a clip.",
    )
    @app_commands.describe(name="Clip name or alias")
    @app_commands.autocomplete(name=_clip_autocomplete)
    async def slash_clip_info(
        self, interaction: discord.Interaction, name: str
    ) -> None:
        clips = self.clips
        if clips is None or interaction.guild is None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Use clips inside a server channel.", ephemeral=True
                )
            return
        clip = clips.store.get_clip(interaction.guild.id, name)
        if clip is None:
            with contextlib.suppress(discord.HTTPException):
                await interaction.response.send_message(
                    f"No clip named `{name}` exists.", ephemeral=True
                )
            return
        if clip.source_is_nsfw and not is_channel_nsfw(interaction.channel):
            with contextlib.suppress(discord.HTTPException):
                await interaction.response.send_message(
                    "That clip is NSFW — view its info in an age-restricted channel.",
                    ephemeral=True,
                )
            return
        with contextlib.suppress(discord.HTTPException):
            await interaction.response.send_message(
                view=clips.build_info_card(clip),
                ephemeral=True,
                allowed_mentions=ui.NONE,
            )

    @clip_slash.command(name="stats", description="Show server clip storage and quota.")
    async def slash_clip_stats(self, interaction: discord.Interaction) -> None:
        clips = self.clips
        if clips is None or interaction.guild is None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Use clips inside a server channel.", ephemeral=True
                )
            return
        with contextlib.suppress(discord.HTTPException):
            await interaction.response.send_message(
                view=clips.build_stats_card(interaction.guild.id),
                ephemeral=True,
                allowed_mentions=ui.NONE,
            )

    @clip_slash.command(
        name="delete", description="Soft-delete a clip (creator or moderator)."
    )
    @app_commands.describe(
        name="Clip name or alias",
        reason="Optional deletion reason for audit logs",
    )
    @app_commands.autocomplete(name=_clip_autocomplete)
    async def slash_clip_delete(
        self,
        interaction: discord.Interaction,
        name: str,
        reason: str = "",
    ) -> None:
        clips = self.clips
        if clips is None or interaction.guild is None:
            return
        await self._run(
            interaction,
            lambda ctx: call_cmd(clips.clip_delete, clips, ctx, name, reason=reason),
        )

    @app_commands.command(
        name="s",
        description=(
            "Free universal search: OEIS, LMFDB, pi-Base, Stacks, nLab, "
            "SymPy CAS, Wiki, and more."
        ),
    )
    @app_commands.describe(
        query="Query, ID, sequence, trait formula, math expr, or !bang",
        source="Optional specific source (auto-routed by default)",
    )
    @app_commands.choices(
        source=[
            app_commands.Choice(name=label[:100], value=val)
            for label, val in SEARCH_SOURCE_CHOICES
        ]
    )
    @app_commands.autocomplete(query=_search_autocomplete)
    async def slash_search(
        self,
        interaction: discord.Interaction,
        query: str,
        source: app_commands.Choice[str] | None = None,
    ) -> None:
        search = self.search
        if search is None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Search is not enabled on this bot.", ephemeral=True
                )
            return
        if not can_post(interaction.channel):
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Capyslop isn't enabled in this channel.", ephemeral=True
                )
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
        make_file = getattr(card, "make_initial_file", None)
        initial_file = make_file() if callable(make_file) else None
        send_kwargs: dict[str, Any] = {"view": card, "allowed_mentions": ui.NONE}
        if isinstance(initial_file, discord.File):
            send_kwargs["file"] = initial_file
        with contextlib.suppress(discord.HTTPException):
            await interaction.followup.send(**send_kwargs)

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
        search = self.search
        if search is None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Math renderer is not enabled on this bot.", ephemeral=True
                )
            return
        if not can_post(interaction.channel):
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Capyslop isn't enabled in this channel.", ephemeral=True
                )
            return
        try:
            await interaction.response.defer()
        except discord.HTTPException:
            return
        attached_text = ""
        if file is not None:
            if file.size > 65_536:
                with contextlib.suppress(discord.HTTPException):
                    await interaction.followup.send(
                        f"File `{file.filename}` is too large (max 64 KB).",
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
            elif out.card is not None:
                make_file = getattr(out.card, "make_initial_file", None)
                initial_file = make_file() if callable(make_file) else None
                send_kwargs: dict[str, Any] = {
                    "view": out.card,
                    "allowed_mentions": ui.NONE,
                    "wait": True,
                }
                if isinstance(initial_file, discord.File):
                    send_kwargs["file"] = initial_file
                sent_msg = await interaction.followup.send(**send_kwargs)
        if out.trace is not None and sent_msg is not None:
            search.render_traces.bind_messages(out.trace, reply_message_id=sent_msg.id)

    @app_commands.command(
        name="tex",
        description="Render LaTeX (text mode by default) directly as clean PNG(s)",
    )
    @app_commands.describe(
        formula="LaTeX text + $...$ / environments (omit to open Style Studio)",
        file="Optional .tex file upload (up to 64 KB for long documents)",
        theme="Optional colour theme override",
        math_font="Optional OpenType math font",
        text_font="Optional prose font",
    )
    @app_commands.choices(
        theme=[
            app_commands.Choice(name=th.name[:100], value=th.key)
            for th in MATH_THEMES.values()
        ],
        math_font=[
            app_commands.Choice(name=f.label[:100], value=f.key)
            for f in MATH_FONTS.values()
        ],
        text_font=[
            app_commands.Choice(name=f.label[:100], value=f.key)
            for f in TEXT_FONTS.values()
        ],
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
        description="Render Typst (text mode by default) directly as clean PNG(s)",
    )
    @app_commands.describe(
        formula="Typst text + $...$ / markup (omit to open Style Studio)",
        file="Optional .typ file upload (up to 64 KB for long documents)",
        theme="Optional colour theme override",
        math_font="Optional OpenType math font",
        text_font="Optional prose font",
    )
    @app_commands.choices(
        theme=[
            app_commands.Choice(name=th.name[:100], value=th.key)
            for th in MATH_THEMES.values()
        ],
        math_font=[
            app_commands.Choice(name=f.label[:100], value=f.key)
            for f in MATH_FONTS.values()
        ],
        text_font=[
            app_commands.Choice(name=f.label[:100], value=f.key)
            for f in TEXT_FONTS.values()
        ],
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
            "Ephemeral LaTeX/Typst render debugger: errors, warnings, bbox, source"
        ),
    )
    @app_commands.describe(
        target="Optional trace ID (r-xxxxxxxx), message link, or message ID",
        mode="Optional engine mode when passing an inline formula",
        formula="Optional inline LaTeX/Typst snippet to debug-compile privately",
        visual="Open directly with visual bounding-box and overfull-rule overlay",
    )
    @app_commands.choices(
        mode=[
            app_commands.Choice(name="LaTeX", value="latex"),
            app_commands.Choice(name="Typst", value="typst"),
        ]
    )
    async def slash_debug(
        self,
        interaction: discord.Interaction,
        target: str = "",
        mode: app_commands.Choice[str] | None = None,
        formula: str = "",
        visual: bool = False,
    ) -> None:
        search = self.search
        if search is None:
            with contextlib.suppress(discord.NotFound, discord.HTTPException):
                await interaction.response.send_message(
                    "Math renderer is not enabled on this bot.", ephemeral=True
                )
            return
        await search.open_debug_from_slash(
            interaction,
            target=target,
            mode=mode.value if mode is not None else "",
            formula=formula,
            visual=visual,
        )

    @commands.command(hidden=True, help="Sync Discord slash commands (owner only).")
    @commands.is_owner()
    async def sync(self, ctx: commands.Context[commands.Bot]) -> None:
        synced = await self.bot.tree.sync()
        await ui.show(
            ctx,
            ui.card(f"Synced **{len(synced)}** slash commands globally.", ui.OTHER),
        )
