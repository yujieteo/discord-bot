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
        "🗣️ Voice & Choir",
        "🎵 Music & VC Party",
        "💬 AI, Art & Wordle",
        "🦫 Capy Pet & Games",
    ]
    colours = [ui.CAPY, ui.CAPY, ui.FRIENDS, ui.ART, ui.CAPY]

    pages = [
        "\n".join(
            [
                "## 🦫 Capyslop Command Centre",
                "Click any button below, switch tabs with the dropdown, or type `/` "
                "for slash commands with built-in pickers.",
                "",
                "- **🗣️ Speak / 🎼 Choir / 🌐 Translate** — plays in VC or posts a "
                "voice note in text chat",
                "- **💬 Ask / 🎨 Draw / 🎭 Skit** — chat, draw, or act out a skit "
                "with the 5 capybaras",
                "- **🎵 Play Music / 🎤 Game Show** — YouTube music + live VC Trivia, "
                "WYR & Quiplash",
                "- **🦫 CapyWordle (`?cw` / `/capywordle`)** — play Adversarial Wordle "
                "vs. Capy with Normal/Hard toggles & friendly hints\n"
                "- **🟩 Wordle Solver (`?wordle`)** — Bellman-optimal Wordle helper",
                "",
                status_line,
            ]
        ),
        "\n".join(
            [
                "## 🗣️ Voice, Singing & Filters",
                "All voice commands auto-play in **VC** if you're in one, or send a "
                "**`.ogg` voice message** in normal text chat.",
                "",
                "- **🗣️ Speak (`?tts` / `/tts`)** — read text aloud",
                "- **🎼 Choir (`?choir` / `/choir`)** — rich choral singing "
                "(try `(sea shanty)`, `(gospel)`, `(barbershop)`)",
                "- **🎵 Sing (`?sing` / `/sing`)** — pop, opera, or T-Pain singing",
                "- **🌐 Translate (`?translate` / `/translate`)** — translate & speak",
                "- **🎭 Skit (`?skit` / `/skit`)** — multi-capybara voice-acted comedy",
                "- **🎙️ Voice (`?voice`) & 🎛️ Filters (`?filters`)** — pick a saved "
                "voice or default effect (use `--clean` to bypass once)",
                "- **🎙️ Auto-TTS (`?autotts`)** — read your VC chat aloud "
                "(`?autotts off` to stop)",
                "",
                status_line,
            ]
        ),
        "\n".join(
            [
                "## 🎵 Music & Live VC Game Show",
                "Play songs in VC (music ducks softly whenever TTS speaks!) "
                "or start a live voice-hosted game show.",
                "",
                "- **🎵 Play (`?play <song>` / `/play`)** — YouTube search or URL",
                "- **🎤 Karaoke (`?karaoke <song>` / `/karaoke`)** — synced lyrics, "
                "key/pitch control, melody guides, inline `.mp4`, & VC teleprompter",
                "- **📜 Queue / ⏸️ Pause / ⏭️ Skip (`?skip` or `?skip all`) / ⏹️ Stop** "
                "— live player & TTS queue controls",
                "- **🎤 Game Show (`?gameshow` / `/gameshow`)** — Trivia, Would You "
                "Rather, Quiplash & Priorities (add `bots=N` for AI capy players, "
                "`?stage` for TV board)",
                "- **🚪 VC Intro (`?intro`) & 🎙️ Auto-TTS (`?autotts`)** — custom join "
                "greeting & auto-read VC chat (`?autotts off` to stop)",
            ]
        ),
        "\n".join(
            [
                "## 💬 AI, Art, Court & Wordle",
                "Chat with the 5 capybara personas, generate drawings, hold court, "
                "or solve Wordle with optimal trees.",
                "",
                "- **💬 Ask (`?ask` / `/ask`)** — talk to Grandpa, Pip, Mabel, "
                "Pebble, or Karen",
                "- **🎨 Draw (`?draw` / `/draw`)** — draw anything in a capy's style",
                "- **🦫 CapyWordle (`?cw` / `/capywordle`)** — play Adversarial Wordle "
                "vs. Capy (Normal/Hard toggles + friendly Capy clues)\n"
                "- **🧩 Cryptic (`?cryptic` / `/cryptic`)** — single-word cryptic "
                "clues with Definition, Trick, Rule & trick picker\n"
                "- **📐 Maths Games (`?mathgame` / `/mathgame`)** — 1-tap advanced "
                "maths MCQs with probes & charts\n"
                "- **🟩 Wordle Solver (`?wordle` / `/wordle`)** — Bellman-optimal "
                "solver + Bayes adversary tracker",
                "- **⚖️ Court (`?court @friend <claim>`)** — put a friend on trial",
                "- **♟️ Review (`?review`)** — reply to a message to grade it",
            ]
        ),
        "\n".join(
            [
                "## 🦫 Capy Pet & Chat Games",
                "Care for the server's capybara, build a museum of gifts, or play "
                "quick multiplayer games in chat.",
                "",
                "- **🦫 Capy (`?capy`)** — check HP, level, mood & leaderboards",
                "- **🎁 Give Gift (`?givecapy`)** — feed capy & build gift combos",
                "- **🏛️ Museum (`?museum`)** — browse the funniest server gifts",
                "- **🎲 Board & Story Games** — Adventure (`?adventure`), "
                "Four in a Row (`?four`), Hanabi (`?hanabi`)\n"
                "- **🎉 Party & Fortunes** — Quip (`?quip`), "
                "Would You Rather (`?wyr`), Tarot (`?tarot`)",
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

    page_actions = [
        [
            ui.Action(
                "💬 Ask Capy",
                "ask",
                (ui.Field("Message", "Pip, explain black holes", long=True),),
                main=True,
            ),
            ui.Action(
                "🗣️ Speak",
                "tts",
                (ui.Field("Message", "hello everyone!", long=True),),
            ),
            ui.Action(
                "🎼 Choir",
                "choir",
                (ui.Field("Lyrics", "capybara in the warm spring", long=True),),
            ),
            ui.Action(
                "🎨 Draw",
                "draw",
                (ui.Field("What to draw", "a cozy red lighthouse", long=True),),
            ),
            super_btn,
        ],
        [
            ui.Action(
                "🗣️ Speak",
                "tts",
                (ui.Field("Message", "hello everyone!", long=True),),
                main=True,
            ),
            ui.Action(
                "🎼 Choir",
                "choir",
                (ui.Field("Lyrics", "(sea shanty) soon may the capy come", long=True),),
            ),
            ui.Action("🌐 Translate", "translate"),
            ui.Action("🎭 Skit", "skit"),
            ui.Action("🎛️ Filters", "filters"),
        ],
        [
            ui.Action(
                "🎵 Play Song",
                "play",
                (ui.Field("Song name or URL", "lofi hip hop radio"),),
                main=True,
            ),
            ui.Action("📜 Queue", "queue"),
            ui.Action("⏸️ Pause", "pause"),
            ui.Action("🎤 Game Show", "gameshow"),
            ui.Action("🚪 VC Intro", "intro"),
        ],
        [
            ui.Action(
                "💬 Ask Capy",
                "ask",
                (ui.Field("Message", "Grandpa, tell me a story", long=True),),
                main=True,
            ),
            ui.Action("🎨 Draw", "draw"),
            ui.Action("🦫 CapyWordle", "capywordle"),
            ui.Action("🟩 Wordle Solver", "wordle"),
            ui.Action("🔮 Tarot", "tarot"),
        ],
        [
            ui.Action("🦫 Capy Status", "capy", main=True),
            ui.Action(
                "🎁 Give Gift",
                "givecapy",
                (ui.Field("Gift", "a giant watermelon", long=True),),
            ),
            ui.Action("🎲 Play Capy", "play"),
            ui.Action("🏛️ Museum", "museum"),
            ui.Action("🃏 Hanabi", "hanabi"),
        ],
    ]

    picks = [
        [
            ui.Action("🎙️ Voice & Filter Studio", "voice"),
            ui.Action("🌐 Voice Translator", "translate"),
            ui.Action("🎭 Capybara Voice Skit", "skit"),
            ui.Action("🎵 Play Music in VC", "queue"),
            ui.Action("🎤 Live VC Game Show", "gameshow"),
            ui.Action("🟩 Wordle Solver", "wordle"),
            ui.Action("🦫 Capy Pet Status", "capy"),
        ],
        [
            ui.Action("🎙️ Pick TTS Voice", "voice"),
            ui.Action("🎛️ Pick Default Filter", "filters"),
            ui.Action("🎵 Sing (Pop / T-Pain / Opera)", "sing"),
            ui.Action("🚪 Set VC Intro", "intro"),
            ui.Action("🎙️ Toggle Auto-TTS", "autotts"),
            ui.Action("🔊 Join VC", "join"),
            ui.Action("👋 Leave VC", "leave"),
        ],
        [
            ui.Action("🧠 Start VC Trivia (3 rounds)", "gameshow trivia 3"),
            ui.Action("🤔 Start VC Would You Rather", "gameshow wyr 3"),
            ui.Action("🎭 Start VC Quiplash", "gameshow quip 3"),
            ui.Action("🎴 Start VC Priorities", "gameshow priorities"),
            menus.STAGE,
            ui.Action("⏭️ Skip Song / TTS", "skip"),
            menus.SKIP_ALL,
            ui.Action("⏹️ Stop Music", "stop"),
            menus.AUTOTTS,
        ],
        [
            ui.Action("🦫 Play CapyWordle (Adversarial)", "capywordle"),
            ui.Action("🧩 Play Cryptic Clue", "cryptic"),
            ui.Action("🔥 Play CapyWordle (Hard Mode)", "capywordle hard"),
            ui.Action(
                "📊 Analyse a Wordle Game",
                "wordle_analyse",
                (ui.Field("Words (last = answer)", "CRANE SLOTH DUMPY CRISP"),),
            ),
            ui.Action("🟩 Wordle (Fastest Avg)", "wordle"),
            ui.Action("🛡️ Wordle (Strict Minimax)", "wordle adv"),
            ui.Action("🧠 Wordle (Bayes Opponent)", "wordle bayes"),
            ui.Action("🎨 Procedural Art", "art"),
            ui.Action("🔮 Daily Fortune", "fortune"),
            ui.Action("✨ Super Mode Settings", "super"),
        ],
        [
            ui.Action("🔔 Reedmire Adventure", "adventure"),
            ui.Action("🔴 Four in a Row", "four"),
            ui.Action("🎭 Chat Quip", "quip"),
            ui.Action("🤔 Chat Would You Rather", "wyr"),
            ui.Action("🦆 Duck Race", "ducks"),
            ui.Action("🍉 Nibble Word", "nibble"),
            ui.Action("✨ Capy's Wish", "wants"),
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
