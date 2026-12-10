import contextlib
import logging
from collections.abc import Awaitable, Callable
from typing import Any, Literal

import discord
from discord import app_commands
from discord.ext import commands

from friendbot import ui
from friendbot.adventure import Adventure
from friendbot.ask import Ask
from friendbot.gameshow import GameShow
from friendbot.hub import Hub
from friendbot.imagegen import Draw
from friendbot.karaoke import Karaoke
from friendbot.limits import can_post
from friendbot.music import Music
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

    @commands.command(hidden=True, help="Sync Discord slash commands (owner only).")
    @commands.is_owner()
    async def sync(self, ctx: commands.Context[commands.Bot]) -> None:
        synced = await self.bot.tree.sync()
        await ui.show(
            ctx,
            ui.card(f"Synced **{len(synced)}** slash commands globally.", ui.OTHER),
        )
