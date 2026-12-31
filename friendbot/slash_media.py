from collections.abc import Awaitable, Callable, Iterable
from typing import TYPE_CHECKING, Literal, Protocol, TypeVar

import discord
from discord import app_commands
from discord.ext import commands

from friendbot import parody
from friendbot.tts_presets import PRESETS
from friendbot.voice_filters import VOICE_FILTERS

if TYPE_CHECKING:
    from friendbot.karaoke import Karaoke
    from friendbot.music import Music
    from friendbot.tts import TTS

_T = TypeVar("_T")


class _CommandWithCallback(Protocol):
    @property
    def callback(self) -> Callable[..., Awaitable[object]]: ...


def make_choices(pairs: Iterable[tuple[str, str]]) -> list[app_commands.Choice[str]]:
    return [app_commands.Choice(name=name[:100], value=val) for name, val in pairs]


async def call_cmd(
    cmd: _CommandWithCallback,
    cog: object,
    ctx: commands.Context[commands.Bot],
    *args: object,
    **kwargs: object,
) -> None:
    await cmd.callback(cog, ctx, *args, **kwargs)


FILTER_CHOICES = make_choices(
    (
        ("Clean (no filter)", "clean"),
        *((f"{f.label} — {f.description}", f.key) for f in VOICE_FILTERS),
    )
)
OUTPUT_CHOICES = make_choices(
    (
        ("Auto (VC if in one, else voice note)", "auto"),
        ("Voice note in text chat", "note"),
        ("Voice channel only", "vc"),
        ("Both VC and voice note", "both"),
    )
)
CHOIR_STYLE_CHOICES = make_choices(
    (
        ("Cathedral Choir (default)", ""),
        ("Gospel Choir", "gospel"),
        ("Barbershop Quartet", "barbershop"),
        ("Sea Shanty", "sea shanty"),
        ("Grand Opera", "opera"),
        ("Soft Lullaby", "lullaby"),
    )
)
SING_STYLE_CHOICES = make_choices(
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
PARODY_SONG_CHOICES = make_choices(
    (
        *((f"{s.emoji} {s.title} ({s.key_name})", s.key) for s in parody.PARODY_SONGS),
        ("🎲 Random Capy Parody", "random"),
    )
)
VOICE_PRESET_CHOICES = make_choices((p.label, p.key) for p in PRESETS)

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


class SlashMediaMixin(commands.Cog):
    if TYPE_CHECKING:
        tts: TTS
        music: Music
        karaoke: Karaoke | None

        async def _run(
            self,
            interaction: discord.Interaction,
            runner: Callable[[commands.Context[commands.Bot]], Awaitable[None]],
            *,
            guild_only: bool = True,
            ack: str = "Done!",
            ephemeral: bool = False,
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
        raw = (
            ""
            if action == "browse"
            else " ".join(p for p in (action, name.strip(), song_or_url.strip()) if p)
        )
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
