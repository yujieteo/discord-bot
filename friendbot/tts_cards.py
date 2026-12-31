from __future__ import annotations

from friendbot import parody, ui
from friendbot.autotune import SING_STYLES
from friendbot.message_text import plural
from friendbot.storage import Store
from friendbot.tts_presets import PRESETS, PRESETS_BY_KEY, VoiceTarget
from friendbot.voice_filters import VOICE_FILTERS, filter_help_text


def super_help_card(
    current_voice: str,
    gemini_voice: str,
    *,
    ready: bool,
    sticky: bool = False,
) -> ui.Card:
    toggle_line = (
        "✨ **Your Super Mode is ON** — normal commands (`?ask`, `?draw`, "
        "`?givecapy`, `?tts`, `?autotts`, `?sing`, `?choir`, `?translate`, "
        "`?skit`, `?gameshow`) automatically use Gemini! "
        "Run `?super off` to switch back to local."
        if sticky
        else "💡 Tip: Run **`?super on`** (or click below) so normal commands "
        "automatically use Gemini without typing `?super` every time!"
    )
    status = (
        f"Ready (Gemini Free tier · voice: **{gemini_voice}**, "
        f"mapped from **{current_voice}**, auto-falls back to local models)."
        if ready
        else "Super mode is not configured on this bot yet."
    )
    body = "\n".join(
        [
            "✨ **Super Mode (Gemini Free tier + local fallback)**",
            toggle_line,
            "",
            "Or prefix any single command with `?super`:",
            "- `?super ?ask <question>` — smarter reply + vision + voice note",
            "- `?super ?draw <prompt>` / `?super ?givecapy <gift>` — "
            "art-directed HQ art",
            "- `?super ?tts` / `?super ?sing` / `?super ?translate <lang> <text>`",
            "- `?choir <lyrics>` — rich choral singing (VC & text chat)",
            "- `?super ?skit <topic>` — multi-capybara voice-acted comedy skit",
            "- `?super ?intro <line>` / `?super ?autotts` / `?super ?gameshow`",
            "",
            status,
        ]
    )
    toggle_label = "🌙 Turn Super OFF" if sticky else "✨ Turn Super ON"
    toggle_cmd = "super off" if sticky else "super on"
    actions = (
        ui.Action(toggle_label, toggle_cmd, main=True),
        ui.Action(
            "💬 Super Ask",
            "super ?ask",
            (ui.Field("Question", "Pip, explain quantum tunneling", long=True),),
        ),
        ui.Action(
            "🎼 Choir",
            "choir",
            (ui.Field("Lyrics", "capybara in the warm spring", long=True),),
        ),
        ui.Action(
            "🎭 Super Skit",
            "super ?skit",
            (ui.Field("Topic", "Karen inspecting Pip's toaster", long=True),),
        ),
        ui.Action(
            "🌐 Translate",
            "super ?translate",
            (ui.Field("Language + text", "japanese hello everyone!", long=True),),
        ),
    )
    return ui.Card([body], ui.CAPY, actions=actions)


def choir_help_card(*, ready: bool) -> ui.Card:
    status = (
        "Ready — uses Gemini choral singing by default (with local chorus fallback). "
        "Add a style cue like `(barbershop)`, `(gospel)`, `(sea shanty)`, "
        "or a filter like `--cavern`."
        if ready
        else "Using local choral singing + chorus reverb."
    )
    body = "\n".join(
        [
            "🎼 **Choir Singing**",
            "Works in **VC** and **normal text channels** (sends a `.ogg` voice note):",
            "- `?choir happy birthday to you` (default cathedral choir)",
            "- `?choir (gospel) we finally fixed the bug`",
            "- `?choir (sea shanty) soon may the capybara come`",
            "",
            status,
        ]
    )
    actions = (
        ui.Action(
            "⛪ Cathedral",
            "choir",
            (ui.Field("Lyrics", "capybara of the warm hot spring", long=True),),
            main=True,
        ),
        ui.Action(
            "🙌 Gospel",
            "choir (gospel)",
            (ui.Field("Lyrics", "hallelujah the build finally passed", long=True),),
        ),
        ui.Action(
            "💈 Barbershop",
            "choir (barbershop)",
            (ui.Field("Lyrics", "good evening friends in voice chat", long=True),),
        ),
        ui.Action(
            "⚓ Sea Shanty",
            "choir (sea shanty)",
            (ui.Field("Lyrics", "soon may the capybara come", long=True),),
        ),
    )
    return ui.Card([body], ui.CAPY, actions=actions)


def translate_help_card(*, use_super: bool = False) -> ui.Card:
    prefix = "super ?translate" if use_super else "translate"
    body = (
        "🌐 **All-Way Voice & Text Translator (Natural + Fictional Languages)**\n"
        "Translate **any language to any language**:\n"
        "- `?translate 喉糖` or `?translate nuqneH` — auto-detects -> **English**\n"
        "- `?translate japanese hello everyone!` — any language -> **Japanese**\n"
        "- `?translate klingon today is a good day to die` — "
        "canonical lexicon + IPA + gloss\n"
        "- `?translate high valyrian -> klingon Valar morghulis` — "
        "explicit source -> target\n"
        "- Reply to any message with `?translate` (or `?translate <language>`)!\n"
        "Fictional languages (native phonology + gloss): **Klingon**, "
        "**High Valyrian**, **Dothraki**, **Quenya**, **Sindarin**, "
        "**Na'vi**, **Belter Creole**, **Lojban**.\n"
        "Plays in VC if you're in one, or posts a `.ogg` voice note in text chat."
    )
    actions = (
        ui.Action(
            "🇬🇧 To English",
            f"{prefix} english",
            (ui.Field("Text to translate", "喉糖", long=True),),
            main=True,
        ),
        ui.Action(
            "🇯🇵 Japanese",
            f"{prefix} japanese",
            (ui.Field("Text to translate", "hello everyone!", long=True),),
        ),
        ui.Action(
            "🖖 Klingon",
            f"{prefix} klingon",
            (ui.Field("Text to translate", "Today is a good day to die.", long=True),),
        ),
        ui.Action(
            "🐉 High Valyrian",
            f"{prefix} high valyrian",
            (ui.Field("Text to translate", "All men must die.", long=True),),
        ),
        ui.Action(
            "🌿 Na'vi",
            f"{prefix} navi",
            (ui.Field("Text to translate", "I see you, my friend.", long=True),),
        ),
    )
    return ui.Card([body], ui.CAPY, actions=actions)


def skit_help_card(*, use_super: bool = False) -> ui.Card:
    prefix = "super ?skit" if use_super else "skit"
    body = (
        "🎭 **Capybara Voice Skit**\n"
        "Pick a quick skit below or write your own topic!\n"
        "Works in VC and text chat (posts a multi-voice `.ogg` voice note)."
    )
    actions = (
        ui.Action(
            "✏️ Custom Skit",
            prefix,
            (ui.Field("Topic", "Karen inspecting Pip's toaster", long=True),),
            main=True,
        ),
        ui.Action("🔥 Karen vs Toaster", f"{prefix} Karen inspecting Pip's toaster"),
        ui.Action(
            "💰 Grandpa & Bitcoin", f"{prefix} Grandpa explaining Bitcoin to Pebble"
        ),
        ui.Action("🦆 Mabel's Duck Heist", f"{prefix} Mabel finding a suspicious duck"),
    )
    return ui.Card([body], ui.CAPY, actions=actions)


def filter_picker_card(current_filter: str = "") -> ui.Card:
    active = f"**`--{current_filter}`**" if current_filter else "**None (clean)**"
    body = (
        f"{filter_help_text()}\n\n"
        f"**Your saved default filter:** {active}\n"
        "Pick a filter from the dropdown below to apply it automatically "
        "(use `--clean` on any message to skip it once)."
    )
    choices = [
        ui.Action("✨ None (clean voice)", "filters off"),
        *(
            ui.Action(f"🎛️ {f.label} — {f.description}", f"filters {f.key}")
            for f in VOICE_FILTERS
        ),
    ]
    actions = (
        ui.Action(
            "🗣️ Test Speak",
            "tts",
            (ui.Field("Message", "testing my voice filter!", long=True),),
            main=True,
        ),
        ui.Action("🎙️ Voices", "voice"),
        ui.Action("🔇 Clear Filter", "filters off"),
    )
    return ui.Card(
        [body],
        ui.CAPY,
        actions=actions,
        picks=[choices],
        pick="Choose a default voice filter",
    )


def sing_help_card(current_voice: str) -> ui.Card:
    lines = [
        "🎵 **Singing mode (DSP pitch-contour autotune)**",
        "Use `?sing <lyrics>`, `?sing <style> <lyrics>`, or explicit notes "
        "like `?sing C4:hap D4:py E4:birth C4:day`.",
        "Works in VC and text channels (posts a voice note when not in VC; "
        "supports `--note`, `--both`, and `--filter` flags).",
        f"Your current voice: **{current_voice}**.",
        "",
        *(
            f"- `{style.key}` — {style.label.split(' · ', 1)[1]}"
            for style in SING_STYLES
        ),
    ]
    actions = (
        ui.Action(
            "🎤 Sing Pop",
            "sing pop",
            (ui.Field("Lyrics", "capybara in the warm spring", long=True),),
            main=True,
        ),
        ui.Action(
            "🤖 T-Pain",
            "sing tpain",
            (ui.Field("Lyrics", "yeah I am singing in voice chat", long=True),),
        ),
        ui.Action(
            "🎭 Opera",
            "sing opera",
            (ui.Field("Lyrics", "bring me another watermelon", long=True),),
        ),
        ui.Action(
            "🎂 Birthday",
            "sing birthday",
            (ui.Field("Lyrics", "happy birthday to you", long=True),),
        ),
    )
    return ui.Card(["\n".join(lines)], ui.CAPY, actions=actions)


def parody_picker_card(*, unknown: str = "") -> ui.Card:
    per_page = 15
    songs = parody.PARODY_SONGS
    pages: list[str] = []
    page_actions: list[tuple[ui.Action, ...]] = []
    for start in range(0, len(songs), per_page):
        chunk = songs[start : start + per_page]
        lines = [f"🎵 **On-key Capy Parodies** ({plural(len(songs), 'song')})"]
        if unknown and start == 0:
            lines.append(f"Unknown parody `{unknown}` — pick one below:")
        elif start == 0:
            lines.append(
                "Use `?parody <song>` (or `?clubhouse`, `?spongebob`, "
                "`?babyshark`, `?pokemon`) to play an on-key Capy parody in VC "
                "or as a voice note. Supports `--vc`, `--note`, `--both`, "
                "and `--filter`."
            )
        lines.append("")
        for song in chunk:
            aliases = ", ".join(f"`{a}`" for a in song.aliases[:2])
            lines.append(
                f"- {song.emoji} `?parody {song.key}` — **{song.title}** "
                f"({song.subtitle}; also {aliases})"
            )
        pages.append("\n".join(lines))
        page_actions.append(
            (
                *(
                    ui.Action(
                        f"{song.emoji} {song.title}"[:80],
                        f"parody {song.key}",
                        main=song.key == "clubhouse",
                    )
                    for song in chunk
                ),
                ui.Action("🎲 Surprise me", "parody random"),
            )
        )
    return ui.Card(pages, ui.CAPY, page_actions=page_actions)


def parody_now_playing_card(
    song: parody.ParodySong,
    *,
    channel: VoiceTarget | None,
    voice_label: str,
    has_vocals: bool,
    filter_name: str = "",
    is_studio: bool = False,
) -> ui.Card:
    meta = (
        f"{song.subtitle}"
        if is_studio
        else f"{song.key_name} · {round(song.bpm)} BPM · {song.subtitle}"
    )
    if filter_name:
        meta += f" · filter `{filter_name}`"
    if channel is not None:
        status = f"🔊 Playing on-key in <#{channel.id}> — {song.hype_cta}"
    else:
        status = f"🎙️ Sent as voice message — {song.hype_cta}"
    if is_studio:
        singer_note = "-# Mastered from the original track · on-key vocal splice"
    elif has_vocals:
        singer_name = voice_label.split(" · ", 1)[0]
        singer_note = f"-# Sung by {singer_name} (pitch-locked to {song.key_name})"
    else:
        singer_note = (
            f"-# Instrumental melody ({song.key_name}; voice worker unavailable)"
        )
    lines = [
        f"## {song.emoji} {song.title}",
        f"*{meta}*",
        status,
        "",
        song.lyrics_block,
        "",
        singer_note,
    ]
    songs = parody.PARODY_SONGS
    idx = next((i for i, s in enumerate(songs) if s.key == song.key), 0)
    up_next = [
        songs[(idx + step) % len(songs)]
        for step in (1, 2)
        if songs[(idx + step) % len(songs)].key != song.key
    ]
    actions = [
        ui.Action("🔁 Replay", f"parody {song.key}", main=True),
        *(
            ui.Action(f"{other.emoji} {other.title}"[:80], f"parody {other.key}")
            for other in up_next
        ),
        ui.Action("🎲 Surprise me", "parody random"),
        ui.Action("📜 All Parodies", "parody"),
    ]
    return ui.Card(["\n".join(lines)], ui.CAPY, actions=tuple(actions))


def voice_picker_card(
    body: str,
    *,
    show_super: bool = False,
    super_on: bool = False,
) -> ui.Card:
    picks = [[ui.Action(preset.label, f"voice {preset.key}") for preset in PRESETS]]
    actions: list[ui.Action] = [
        ui.Action(
            "🗣️ Speak",
            "tts",
            (ui.Field("Message", "hello everyone", long=True),),
            main=True,
        ),
        ui.Action("🎛️ Filters", "filters"),
    ]
    if show_super:
        actions.append(
            ui.Action(
                "✨ Super: ON" if super_on else "✨ Super: OFF",
                "super toggle",
            )
        )
    actions.extend([ui.Action("⏭️ Skip", "skip"), ui.Action("👋 Leave", "leave")])
    return ui.Card(
        [body],
        ui.CAPY,
        actions=actions,
        picks=picks,
        pick="Choose a TTS voice",
    )


def voice_stats_text(store: Store | None, guild_id: int) -> str:
    if store is None:
        return "📊 Voice telemetry is unavailable without storage."
    rows = store.voice_stats(guild_id, limit=15)
    if not rows:
        return (
            "📊 **Voice Telemetry**\n"
            "No voice plays recorded yet. Try `?voice random` or pick a "
            "character voice below to start tracking completion vs. `brit`."
        )
    lines = ["📊 **Voice Telemetry (vs. `brit` benchmark)**"]
    for rank, row in enumerate(rows, start=1):
        preset = PRESETS_BY_KEY.get(row.preset_key)
        name = preset.label if preset is not None else f"`{row.preset_key}`"
        pct = round(row.completion_rate * 100)
        avg_s = (row.total_ms / row.plays / 1000.0) if row.plays else 0.0
        badge = " ⭐" if row.preset_key == "brit" else ""
        lines.append(
            f"{rank}. **{name}**{badge} — {row.plays} plays · "
            f"{pct}% finished · {avg_s:.1f}s avg"
        )
    return "\n".join(lines)
