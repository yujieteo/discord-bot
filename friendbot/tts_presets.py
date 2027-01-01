from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import discord
from discord.ext import commands

from friendbot.autotune import SingStyle
from friendbot.gemini_live import StreamingPCMSource, needs_live_delivery
from friendbot.personas import Voice, persona_of
from friendbot.speech import speech_text
from friendbot.voice_filters import OutputMode

MAX_TTS_CHARS = 500
MAX_SING_CHARS = 240
MAX_INTRO_CHARS = 160
MAX_SKIT_TOPIC = 140
MAX_CLAUSE_CHARS = 70
MIN_CLAUSE_CHARS = 20
MAX_QUEUE = 12
MAX_AUTOTTS_PER_USER = 3
IDLE_SECONDS = 900.0
INTRO_COOLDOWN_SECONDS = 60.0
FRAME_BYTES = 3840
PCM_BYTES_PER_SEC = 48000 * 4
SPEAK_EMOJI = "🔊"
SING_EMOJI = "🎵"
SUPER_EMOJI = "✨"
SKIP_EMOJI = "⏭️"
NOTE_EMOJI = "🎙️"
TRIM_EMOJI = "✂️"
BUSY_EMOJI = "⏳"
SUPER_SPEAK_PREFIX = re.compile(r"^\??(?:tts|say|speak)\b\s*", re.IGNORECASE)
SUPER_SING_PREFIX = re.compile(r"^\??(?:sing|autotune)\b\s*", re.IGNORECASE)
SUPER_COMMAND_PATTERN = re.compile(r"^\??([a-zA-Z]+)(?:\s+(.*))?$", re.DOTALL)


def alias_map(groups: dict[str, str]) -> dict[str, str]:
    """Expand `{canonical: 'alias1 alias2 ...'}` into `{alias: canonical}`."""
    return {
        alias: canon for canon, aliases in groups.items() for alias in aliases.split()
    }


SUPER_SUBCOMMANDS: dict[str, str] = alias_map(
    {
        "ask": "ask",
        "review": "review",
        "court": "court",
        "draw": "draw paint sketch",
        "givecapy": "givecapy give",
        "remix": "remix",
        "translate": "translate trans tr",
        "choir": "choir",
        "skit": "skit",
        "intro": "intro",
        "autotts": "autotts",
        "gameshow": "gameshow host show",
        "sing": "sing autotune",
        "tts": "tts say speak",
        "on": "on enable true yes live gemini",
        "off": "off disable false no local",
        "toggle": "toggle",
        "status": "status",
        "voice": "voice voices",
    }
)
DEFAULT_PRESET = "adam"
GRANDPA_VOICE = Voice("am_onyx", -2, 0.8)
GAMESHOW_HOST_VOICE = Voice("am_puck", 0, 1.0)
SENTENCE_SPLIT = re.compile(
    r"(?:(?<!\bDr\.)(?<!\bMr\.)(?<!\bMs\.)(?<!\bSt\.)(?<!\bvs\.)(?<!\bMrs\.)"
    r"(?<!\bProf\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<=[.!?])\s+|(?<=[\u3002\uff01\uff1f])\s*)"
)
CLAUSE_SPLIT = re.compile(r"(?:(?<=[;:,])\s+|(?<=[\uff0c\u3001\uff1b\uff1a])\s*)")
THINK_TAG = re.compile(r"<think>.*?</think>", re.DOTALL)

type VoiceTarget = discord.VoiceChannel | discord.StageChannel


@dataclass(frozen=True, slots=True)
class Preset:
    key: str
    label: str
    voice: Voice


_PRESET_ROWS: tuple[tuple[str, str, str, int, float, str, str, str], ...] = (
    (
        "adam",
        "Adam · normal guy in a madhouse (default)",
        "am_adam",
        0,
        1.0,
        "",
        "",
        "",
    ),
    (
        "brit",
        "Alistair · 2am velvet British seducer",
        "bm_daniel",
        -2,
        0.92,
        "en-gb-podcaster-1",
        "en-GB",
        "unmistakably Southern British RP, low velvety breathy close-mic "
        "masculine voice, unhurried and subtly seductive",
    ),
    (
        "scot",
        "Callum · furious Glasgow pub uncle",
        "bm_lewis",
        1,
        1.08,
        "en-gb-podcaster-5",
        "en-GB",
        "maximum exaggerated thick fiery Glasgow Scottish brogue, booming "
        "indignant pub-rant energy, aggressively rolled R sounds, sharp "
        "glottal T stops, wildly expressive Scottish vowels",
    ),
    (
        "ital",
        "Lorenzo · dramatic Italian opera chef",
        "im_nicola",
        1,
        1.05,
        "it-it-storyteller-2",
        "",
        "maximum exaggerated theatrical Italian-accented English, passionately "
        "animated hand-waving opera-chef energy, heavy rolled R sounds, "
        "dramatic melodic sing-song pitch swings, exaggerated open vowels",
    ),
    (
        "paris",
        "Colette · judgmental Parisian snob",
        "ff_siwis",
        2,
        1.04,
        "fr-fr-assistant-6",
        "",
        "maximum exaggerated haughty snobby Parisian French-accented English, "
        "dramatic theatrical scoffing flair, heavy guttural French R sounds, "
        "dropped H sounds, Z-for-TH coloration, soaring nasal Parisian melody",
    ),
    (
        "desi",
        "Priya · scolding Indian auntie",
        "hf_alpha",
        2,
        1.1,
        "en-in-csagent-2",
        "en-IN",
        "maximum exaggerated dramatic Indian auntie English accent, rapid-fire "
        "scolding bouncy syllable-timed cadence, heavy retroflex T and D "
        "consonants, rolled R sounds, huge expressive pitch swings",
    ),
    (
        "oz",
        "Shazza · unhinged Aussie bogan",
        "bf_lily",
        1,
        1.08,
        "en-au-training-1",
        "en-AU",
        "maximum exaggerated broad Australian bogan Strine accent, super "
        "bright fast cheeky high-energy delivery, wildly stretched Aussie "
        "diphthongs, dramatic upward inflection on every clause",
    ),
    (
        "cn",
        "Auntie Mei · fierce HK Cantonese ESL",
        "zf_xiaoni",
        1,
        1.02,
        "yue-hk-advisor-1",
        "",
        "maximum exaggerated thick Hong Kong Chinese-accented English, sharp "
        "staccato Cantonese tonal bounces on English words, clipped endings, "
        "dramatic scolding auntie cadence",
    ),
    (
        "jp",
        "Kenji · hyper anime Japanese ESL",
        "jm_kumo",
        2,
        1.08,
        "ja-jp-csagent-10",
        "",
        "maximum exaggerated thick Japanese-accented English, heavy Japanese "
        "flap R and L on English words, crisp mora-timed rhythm, extra vowel "
        "releases, hyper-energetic dramatic anime delivery",
    ),
    (
        "kr",
        "Minho · fiery Busan Korean ESL",
        "am_puck",
        1,
        1.06,
        "ko-kr-csagent-2",
        "",
        "maximum exaggerated thick Busan Korean-accented English, sharp "
        "aspirated Korean consonants on English words, heavy P-for-F and "
        "B-for-V coloration, punchy dramatic Korean cadence",
    ),
    (
        "george",
        "George · lively Atlanta barbershop bro",
        "am_fenrir",
        1,
        1.04,
        "en-us-commercial-17",
        "en-US",
        "expressive charismatic African American Southern male, lively "
        "Atlanta barbershop cadence, rich soulful rhythm, punchy emphatic "
        "stress and warm swagger",
    ),
    (
        "german",
        "Helga · ruthless German commander",
        "bf_emma",
        -1,
        1.04,
        "de-de-assistant-7",
        "",
        "maximum exaggerated thick German-accented English woman, sharp "
        "clipped staccato consonants, heavy guttural German R sounds, hard "
        "V-for-W and Z-for-TH coloration, dramatic intense German cadence",
    ),
)
PRESETS: tuple[Preset, ...] = tuple(
    Preset(k, lbl, Voice(v, st, sp, gv, lc, cue))
    for k, lbl, v, st, sp, gv, lc, cue in _PRESET_ROWS
)
PRESETS_BY_KEY: dict[str, Preset] = {preset.key: preset for preset in PRESETS}
PRESET_KEY_BY_VOICE: dict[Voice, str] = {preset.voice: preset.key for preset in PRESETS}
CHARACTER_PRESETS: tuple[Preset, ...] = tuple(
    preset for preset in PRESETS if needs_live_delivery(preset.voice)
)
VOICE_ALIASES: dict[str, str] = alias_map(
    {
        "adam": "default clean neutral",
        "brit": "alistair british sexybrit sexybritish uk",
        "scot": "callum scottish glasgow scots",
        "ital": "lorenzo italian mario chef opera don mafia",
        "paris": "colette french parisian snobby madame",
        "desi": "priya indian auntie aunty guru",
        "oz": "shazza aussie australian bogan strine",
        "cn": "mei auntiemei chinese cantonese mandarin hk china",
        "jp": "kenji japanese japan anime tokyo",
        "kr": "minho korean korea konglish busan seoul",
        "george": "atlanta barbershop soul",
        "german": "helga de deutsch klaus professor herzog",
    }
)
KOKORO_VOICES: frozenset[str] = frozenset(
    f"{prefix}_{name}"
    for prefix, names in (
        ("af", "alloy aoede bella heart jessica kore nicole nova river sarah sky"),
        ("am", "adam echo eric fenrir liam michael onyx puck santa"),
        ("bf", "alice emma isabella lily"),
        ("bm", "daniel fable george lewis"),
        ("ef", "dora"),
        ("em", "alex santa"),
        ("ff", "siwis"),
        ("hf", "alpha beta"),
        ("hm", "omega psi"),
        ("if", "sara"),
        ("im", "nicola"),
        ("jf", "alpha gongitsune nezumi tebukuro"),
        ("jm", "kumo"),
        ("pf", "dora"),
        ("pm", "alex santa"),
        ("zf", "xiaobei xiaoni xiaoxiao xiaoyi"),
        ("zm", "yunjian yunxi yunxia yunyang"),
    )
    for name in names.split()
)


class PcmWorker(Protocol):
    async def start(self) -> None: ...
    async def synthesize_pcm(self, text: str, voice: Voice) -> bytes: ...
    async def synthesize_sing_pcm(
        self,
        text: str,
        voice: Voice,
        style: SingStyle,
        notes: Sequence[int] | None = None,
    ) -> bytes: ...


class SuperWorker(Protocol):
    def available(self) -> bool: ...
    async def stream_into(
        self,
        source: StreamingPCMSource,
        text: str,
        voice: Voice,
        *,
        sing: bool = False,
        translate_to: str = "",
        choir: bool = False,
        filter_name: str = "",
    ) -> float: ...
    async def close(self) -> None: ...


class AskLike(Protocol):
    lock: asyncio.Lock

    async def request(
        self,
        chat: list[dict[str, str]],
        max_tokens: int = ...,
        temperature: float | None = None,
    ) -> str: ...

    async def request_gemini(
        self,
        chat: list[dict[str, str]],
        max_tokens: int = ...,
        temperature: float | None = None,
    ) -> str | None: ...


type SuperCommandHandler = Callable[
    [commands.Context[commands.Bot], str], Awaitable[None]
]


@dataclass(frozen=True, slots=True)
class SuperHandlers:
    """Typed dispatch table for `?super` subcommands owned by peer cogs."""

    ask: SuperCommandHandler | None = None
    draw: SuperCommandHandler | None = None
    givecapy: SuperCommandHandler | None = None
    remix: SuperCommandHandler | None = None
    gameshow: SuperCommandHandler | None = None

    def for_mode(self, mode: str) -> SuperCommandHandler | None:
        return {
            "ask": self.ask,
            "draw": self.draw,
            "givecapy": self.givecapy,
            "remix": self.remix,
            "gameshow": self.gameshow,
        }.get(mode)


@dataclass(frozen=True, slots=True)
class Utterance:
    text: str
    voice: Voice
    ctx: commands.Context[commands.Bot] | None
    enqueued_at: float
    sing_style: SingStyle | None = None
    sing_notes: tuple[int, ...] | None = None
    use_super: bool = False
    super_sing: bool = False
    translate_to: str = ""
    choir: bool = False
    filter_name: str = ""
    author_id: int = 0
    lang: str | None = None
    pronunciation_ipa: str = ""
    pronunciation_lang: str = ""


class GuildQueue:
    def __init__(self) -> None:
        self.items: asyncio.Queue[Utterance] = asyncio.Queue(maxsize=MAX_QUEUE)
        self.worker: asyncio.Task[None] | None = None
        self.speaking = False
        self.skip_requested = False
        self.active_stream: StreamingPCMSource | None = None
        self.queued_by_user: dict[int, int] = {}

    def pending_for(self, user_id: int) -> int:
        return self.queued_by_user.get(user_id, 0)

    def put_nowait(self, item: Utterance) -> None:
        self.items.put_nowait(item)
        if item.author_id:
            self.queued_by_user[item.author_id] = (
                self.queued_by_user.get(item.author_id, 0) + 1
            )

    def mark_dequeued(self, item: Utterance) -> None:
        if item.author_id:
            remaining = self.queued_by_user.get(item.author_id, 0) - 1
            if remaining > 0:
                self.queued_by_user[item.author_id] = remaining
            else:
                self.queued_by_user.pop(item.author_id, None)


def trim_autotts_text(text: str, limit: int = MAX_TTS_CHARS) -> tuple[str, bool]:
    """Trim an overlong autotts message cleanly instead of silently dropping it."""
    if len(text) <= limit:
        return text, False
    head = text[:limit]
    if " " in head:
        cut = head.rsplit(" ", 1)[0].rstrip(" ,;:-")
        if len(cut) >= limit // 2:
            return cut, True
    return head.rstrip(), True


def resolve_voice(name: str) -> tuple[str, Voice] | None:
    key = name.strip().casefold()
    key = VOICE_ALIASES.get(key, key)
    if key in PRESETS_BY_KEY:
        preset = PRESETS_BY_KEY[key]
        return preset.label, preset.voice
    if key in KOKORO_VOICES:
        return key, Voice(key, 0, 1.0)
    return None


def preset_key_for(voice: Voice) -> str:
    found = PRESET_KEY_BY_VOICE.get(voice)
    if found is not None:
        return found
    for preset in PRESETS:
        if voice.gemini_voice and preset.voice.gemini_voice == voice.gemini_voice:
            return preset.key
    return voice.name


def persona_voice(persona_key: str) -> Voice:
    found = persona_of(persona_key).voice
    if found is not None:
        return found
    return GRANDPA_VOICE


def pad_pcm(pcm: bytes) -> bytes:
    remainder = len(pcm) % FRAME_BYTES
    if remainder:
        return pcm + b"\x00" * (FRAME_BYTES - remainder)
    return pcm


def split_clauses(text: str, *, max_clause: int = MAX_CLAUSE_CHARS) -> tuple[str, ...]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return ()
    if len(cleaned) <= max_clause:
        return (cleaned,)
    raw_parts: list[str] = []
    for sentence in SENTENCE_SPLIT.split(cleaned):
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) <= max_clause:
            raw_parts.append(sentence)
            continue
        for clause in CLAUSE_SPLIT.split(sentence):
            clause = clause.strip()
            if clause:
                raw_parts.append(clause)
    merged: list[str] = []
    for part in raw_parts:
        if (
            merged
            and (len(merged[-1]) < MIN_CLAUSE_CHARS or len(part) < MIN_CLAUSE_CHARS)
            and len(merged[-1]) + 1 + len(part) <= max_clause
        ):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return tuple(merged) or (cleaned,)


def target_channel(ctx: commands.Context[commands.Bot]) -> VoiceTarget | None:
    if isinstance(ctx.author, discord.Member):
        state = ctx.author.voice
        if state is not None and state.channel is not None:
            return state.channel
    if isinstance(ctx.channel, discord.VoiceChannel | discord.StageChannel):
        return ctx.channel
    return None


def in_voice_text_channel(ctx: commands.Context[commands.Bot]) -> bool:
    ch = getattr(ctx, "channel", None)
    if isinstance(ch, (discord.VoiceChannel, discord.StageChannel)):
        return True
    ch_type = getattr(ch, "type", None)
    if ch_type in (discord.ChannelType.voice, discord.ChannelType.stage_voice):
        return True
    ch_id = getattr(ch, "id", None)
    if ch_id is not None:
        voice = getattr(ctx.author, "voice", None)
        vch = getattr(voice, "channel", None)
        if vch is not None and getattr(vch, "id", None) == ch_id:
            return True
        vc = getattr(ctx.guild, "voice_client", None)
        bch = getattr(vc, "channel", None)
        if bch is not None and getattr(bch, "id", None) == ch_id:
            return True
    return False


def clean_say(text: str, names: dict[str, str] | None = None) -> str:
    return speech_text(text, names or {})


def resolve_targets(channel: VoiceTarget | None, mode: OutputMode) -> tuple[bool, bool]:
    if mode == "note":
        return False, True
    if mode == "vc":
        return True, False
    if mode == "both":
        return channel is not None, True
    return (True, False) if channel is not None else (False, True)


def can_speak_in(guild: discord.Guild, channel: VoiceTarget) -> bool:
    permissions = channel.permissions_for(guild.me)
    return bool(permissions.view_channel and permissions.connect and permissions.speak)


def guild_voice_client(guild: discord.Guild) -> discord.VoiceClient | None:
    client = guild.voice_client
    return client if isinstance(client, discord.VoiceClient) else None


def dave_telemetry(vc: discord.VoiceClient) -> tuple[int, bool]:
    conn = getattr(vc, "_connection", None)
    if conn is None:
        return 0, False
    version = int(getattr(conn, "dave_protocol_version", 0) or 0)
    can_encrypt = bool(getattr(conn, "can_encrypt", False))
    return version, can_encrypt


def parse_super_input(raw: str) -> tuple[bool, str]:
    stripped = raw.strip()
    if not stripped:
        return False, ""
    if SUPER_SING_PREFIX.match(stripped):
        return True, SUPER_SING_PREFIX.sub("", stripped, count=1).strip()
    if SUPER_SPEAK_PREFIX.match(stripped):
        return False, SUPER_SPEAK_PREFIX.sub("", stripped, count=1).strip()
    return False, stripped


def parse_super_command(raw: str) -> tuple[str, str]:
    stripped = raw.strip()
    if not stripped:
        return "help", ""
    match = SUPER_COMMAND_PATTERN.match(stripped)
    if match is not None:
        token = match.group(1).casefold()
        mapped = SUPER_SUBCOMMANDS.get(token)
        if mapped is not None:
            return mapped, (match.group(2) or "").strip()
    return "tts", stripped
