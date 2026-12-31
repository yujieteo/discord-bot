from typing import TYPE_CHECKING

from discord.ext import commands

from friendbot import menus, ui
from friendbot.limits import can_use_super

if TYPE_CHECKING:
    from friendbot.tts import TTS


def menu_card(
    *,
    voice_label: str,
    filter_name: str,
    super_allowed: bool,
    super_on: bool,
) -> ui.Card:
    flt_text = f"`--{filter_name}`" if filter_name else "None (clean)"
    super_text = (
        f" · Super Mode: **{'ON ✨' if super_on else 'OFF'}**" if super_allowed else ""
    )
    status_line = f"-# Voice: **{voice_label}** · Filter: {flt_text}{super_text}"

    topics = [
        "✨ Quick Start",
        "🗣️ Voice & Music",
        "🧩 Games & Puzzles",
        "🦫 Capy, Clips & Tools",
    ]
    colours = [ui.CAPY, ui.FRIENDS, ui.ART, ui.CAPY]

    pages = [
        "\n".join(
            [
                "## 🦫 Capyslop Command Centre",
                "Pick a button below, switch sections with the menu, or type `/` "
                "for slash commands with pickers.",
                "",
                "- **💬 Ask (`?ask` / `/ask`) & 🎨 Draw (`?draw` / `/draw`)** — "
                "chat or draw with the five capybara personas",
                "- **🗣️ Voice & Music (`?tts`, `?play`, `?karaoke`)** — speak, "
                "sing, play YouTube tracks, or run synced karaoke in VC",
                "- **🧩 Games (`?capywordle`, `?cryptic`, `?wordle`, "
                "`?priorities`, `?gameshow`)** — puzzles and live VC game shows",
                "- **📎 Clips & Maths (`?clip`, `?s`, `?tex`, `?typst`)** — "
                "server clip vault, maths search, and LaTeX/Typst rendering",
                "",
                status_line,
            ]
        ),
        "\n".join(
            [
                "## 🗣️ Voice, Music & Karaoke",
                "Voice commands play in **VC** when you're in one, or send a "
                "**`.ogg` voice message** in text chat.",
                "",
                "- **🗣️ Speak (`?tts` / `/tts`) & 🎼 Choir (`?choir`)** — "
                "read text aloud or sing in choir, pop, opera, or parody styles",
                "- **🌐 Translate (`?translate`) & 🎭 Skit (`?skit`)** — "
                "translate & speak, or voice-act a capybara comedy skit",
                "- **🎵 Play (`?play <song>` / `/play`) & 🎤 Karaoke "
                "(`?karaoke`)** — YouTube music (ducks under TTS), playlists, "
                "and synced karaoke",
                "- **📜 Controls** — `?queue`, `?pause`, `?skip` (`?skip all`), "
                "`?stop`, `?voice`, `?filters` (`--clean` to bypass once), "
                "`?intro`, `?autotts`",
                "",
                status_line,
            ]
        ),
        "\n".join(
            [
                "## 🧩 Games, Puzzles & VC Game Show",
                "Solo word puzzles in text chat or hosted multiplayer rounds in VC.",
                "",
                "- **🦫 CapyWordle (`?cw` / `/capywordle`)** — adversarial "
                "Wordle vs. Capy with Normal/Hard toggles and hints",
                "- **🟩 Wordle Solver (`?wordle`) & 📊 Analyse "
                "(`?wordle_analyse`)** — exact Bellman solver and game grader",
                "- **🧩 Cryptic (`?cryptic` / `/cryptic`)** — single-word "
                "cryptic clues with Definition, Trick, and Rule hints",
                "- **🎴 Priorities (`?priorities`)** — cooperative ranking game",
                "- **🎤 Game Show (`?gameshow` / `/gameshow`)** — VC Trivia, "
                "Would You Rather, Quiplash & Priorities (`bots=N` for AI "
                "capy players, `?stage` for TV board)",
            ]
        ),
        "\n".join(
            [
                "## 🦫 Capy Pet, Clips & Maths Tools",
                "Look after the server capybara, replay saved clips, or search "
                "and typeset maths.",
                "",
                "- **🦫 Capy (`?capy`, `?givecapy`, `?play capy`)** — check "
                "HP & mood, feed gifts, build combos, or browse `?museum`",
                "- **💬 Ask (`?ask`) & 🎨 Draw (`?draw`)** — talk to Grandpa, "
                "Pip, Mabel, Pebble, or Karen",
                "- **📎 Clips (`?c <name>`, `?clip`)** — save, search, and "
                "replay server clips",
                "- **🔍 Search & Typeset (`?s`, `?tex`, `?typst`, `?debug`)** — "
                "OEIS, LMFDB, π-Base, Stacks, nLab, and LaTeX/Typst renders",
            ]
        ),
    ]

    super_btn = (
        ui.Action(
            "✨ Super: ON" if super_on else "✨ Super: OFF",
            "super toggle",
        )
        if super_allowed
        else ui.Action("🎙️ Voice & Filters", "voice")
    )

    ask_action = ui.Action(
        "💬 Ask Capy",
        "ask",
        (ui.Field("Message", "Pip, explain black holes", long=True),),
        main=True,
    )
    speak_action = ui.Action(
        "🗣️ Speak",
        "tts",
        (ui.Field("Message", "hello everyone!", long=True),),
    )
    play_song_action = ui.Action(
        "🎵 Play Song",
        "play",
        (ui.Field("Song name or URL", "lofi hip hop radio"),),
    )
    choir_action = ui.Action(
        "🎼 Choir",
        "choir",
        (ui.Field("Lyrics", "(sea shanty) soon may the capy come", long=True),),
    )
    draw_action = ui.Action(
        "🎨 Draw",
        "draw",
        (ui.Field("What to draw", "a cosy red lighthouse", long=True),),
    )
    give_action = ui.Action(
        "🎁 Give Gift",
        "givecapy",
        (ui.Field("Gift", "a giant watermelon", long=True),),
    )

    page_actions = [
        [
            ask_action,
            speak_action,
            play_song_action,
            ui.Action("🦫 CapyWordle", "capywordle"),
            super_btn,
        ],
        [
            ui.Action(
                "🗣️ Speak",
                "tts",
                (ui.Field("Message", "hello everyone!", long=True),),
                main=True,
            ),
            play_song_action,
            choir_action,
            ui.Action("📜 Queue", "queue"),
            menus.FILTERS,
        ],
        [
            ui.Action("🦫 CapyWordle", "capywordle", main=True),
            ui.Action("🧩 Cryptic", "cryptic"),
            ui.Action("🟩 Wordle Solver", "wordle"),
            ui.Action("🎴 Priorities", "priorities"),
            ui.Action("🎤 Game Show", "gameshow"),
        ],
        [
            ui.Action("🦫 Capy Status", "capy", main=True),
            give_action,
            ui.Action("🎲 Play Capy", "play capy"),
            draw_action,
            ui.Action("🏛️ Museum", "museum"),
        ],
    ]

    picks = [
        [
            draw_action,
            ui.Action("🎙️ Voice & Filter Studio", "voice"),
            ui.Action(
                "🎤 Start Karaoke",
                "karaoke",
                (ui.Field("Song or URL", "Bohemian Rhapsody"),),
            ),
            ui.Action("🎤 Live VC Game Show", "gameshow"),
            ui.Action("🧩 Cryptic Clue", "cryptic"),
            ui.Action("🟩 Wordle Solver", "wordle"),
            ui.Action("📎 Browse Clips", "clip"),
            ui.Action(
                "🔍 Search Maths & Wiki",
                "s",
                (ui.Field("Query", "oeis catalan numbers"),),
            ),
            ui.Action("🦫 Capy Status", "capy"),
        ],
        [
            ui.Action("🎙️ Pick TTS Voice", "voice"),
            ui.Action(
                "🎵 Sing",
                "sing",
                (ui.Field("Lyrics", "(pop) capybara in the hot spring", long=True),),
            ),
            ui.Action("🎶 Capy Parodies", "parody"),
            ui.Action(
                "🌐 Translate & Speak",
                "translate",
                (ui.Field("Language and text", "japanese good morning", long=True),),
            ),
            ui.Action(
                "🎭 Capybara Voice Skit",
                "skit",
                (ui.Field("Topic", "Karen inspecting Pip's toaster", long=True),),
            ),
            ui.Action(
                "🎤 Start Karaoke",
                "karaoke",
                (ui.Field("Song or URL", "Bohemian Rhapsody"),),
            ),
            ui.Action("📑 Playlists", "playlist"),
            ui.Action("⏸️ Pause / Resume", "pause"),
            ui.Action("⏭️ Skip Song / TTS", "skip"),
            menus.SKIP_ALL,
            ui.Action("⏹️ Stop Music", "stop"),
            ui.Action(
                "🚪 Set VC Intro",
                "intro",
                (ui.Field("Greeting (or off)", "the legend has arrived"),),
            ),
            menus.AUTOTTS,
            ui.Action("🔊 Join VC", "join"),
            ui.Action("👋 Leave VC", "leave"),
        ],
        [
            ui.Action("🔥 CapyWordle (Hard Mode)", "capywordle hard"),
            ui.Action(
                "📊 Analyse a Wordle Game",
                "wordle_analyse",
                (ui.Field("Words (last = answer)", "CRANE SLOTH DUMPY CRISP"),),
            ),
            ui.Action("🟩 Wordle (Fastest Avg)", "wordle"),
            ui.Action("🛡️ Wordle (Strict Minimax)", "wordle adv"),
            ui.Action("🧠 Wordle (Bayes Opponent)", "wordle bayes"),
            ui.Action("🧠 Start VC Trivia (3 rounds)", "gameshow trivia 3"),
            ui.Action("🤔 Start VC Would You Rather", "gameshow wyr 3"),
            ui.Action("🎭 Start VC Quiplash", "gameshow quip 3"),
            ui.Action("🎴 Start VC Priorities", "gameshow priorities"),
            menus.STAGE,
        ],
        [
            ask_action,
            ui.Action("✨ Capy's Wish", "wants"),
            menus.REMIX,
            ui.Action("🛠️ Capy Project", "capyproject"),
            ui.Action("📎 Browse Clips", "clip"),
            ui.Action(
                "🔍 Search Maths & Wiki",
                "s",
                (ui.Field("Query", "oeis catalan numbers"),),
            ),
            ui.Action(
                "📐 Render LaTeX",
                "tex",
                (
                    ui.Field(
                        "Formula or text", r"\int_0^\infty e^{-x^2}\,dx", long=True
                    ),
                ),
            ),
            ui.Action(
                "📝 Render Typst",
                "typst",
                (ui.Field("Typst markup", "$sum_(k=1)^n k = n(n+1)/2$", long=True),),
            ),
            ui.Action("🔧 Debug Render", "debug"),
            ui.Action("✨ Super Mode Settings", "super"),
        ],
    ]

    return ui.Card(
        pages,
        ui.CAPY,
        topics=topics,
        colours=colours,
        page_actions=page_actions,
        picks=picks,
        pick="More actions in this category…",
    )


class Hub(commands.Cog):
    def __init__(self, tts: "TTS") -> None:
        super().__init__()
        self.tts = tts

    @commands.command(
        aliases=("m", "start", "hub"),
        help="Open the interactive Capyslop Command Centre with buttons and menus.",
    )
    async def menu(self, ctx: commands.Context[commands.Bot]) -> None:
        guild = ctx.guild
        if guild is not None:
            voice_label, _ = self.tts.voice_for(guild.id, ctx.author.id)
            filter_name = self.tts.filter_for(guild.id, ctx.author.id)
            super_allowed = can_use_super(guild.id)
            super_on = self.tts.super_default_for(guild.id, ctx.author.id)
        else:
            voice_label = "Heart · warm female (default)"
            filter_name = ""
            super_allowed = False
            super_on = False
        await ui.show(
            ctx,
            menu_card(
                voice_label=voice_label,
                filter_name=filter_name,
                super_allowed=super_allowed,
                super_on=super_on,
            ),
        )
