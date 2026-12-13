"""On-key Capy parody song scores, accompaniment synthesizer, and vocal renderer.

All three built-in parodies (Capyslop Clubhouse, Barney "I Love You", and the
Barney Theme Song) are encoded as exact beat-grid MIDI scores in their target
major keys. Each phrase is pitch-locked onto the exact transposed F0 contour via
``friendbot.autotune.warp_and_pitch_wav`` (integer-octave tessitura fit so pitch
classes stay 100% on key), mixed over a synthesized stereo backing track in the
same key and tempo, and loudness-mastered for Discord 48 kHz stereo VC and Ogg
Opus voice notes.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import math
import os
import random
import sys
import wave
from array import array
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from friendbot import autotune, fast, kokoro_audio, voice_filters
from friendbot.kokoro import process_audio, resolve_voice_and_lang
from friendbot.personas import Voice
from friendbot.speech import Clip
from friendbot.voice_filters import ParsedVoiceFlags, parse_voice_flags

log = logging.getLogger(__name__)

SYNTH_RATE = 24000
CONTOUR_HOP_SEC = 0.012
VOCAL_REVERB = 0.14
VOCAL_GLIDE_MS = 16.0
PARODY_TARGET_LUFS = -14.0
PARODY_BACKING_GAIN = 0.44
PARODY_BACKING_POCKET_GAIN = 0.27
PARODY_VOCAL_GAIN = 0.92
PARODY_INSTRUMENTAL_ONLY_GAIN = 0.85
PARODY_CACHE_MAX = 16
DEFAULT_PARODY_AUDIO_DIR = "~/.local/share/discord-bot/parodies"
STUDIO_DECODE_TIMEOUT = 25.0

# Precomputed 4096-entry sine lookup table for fast pure-Python synthesis
_LUT_SIZE = 4096
_LUT_MASK = _LUT_SIZE - 1
_SINE_LUT: tuple[float, ...] = tuple(
    math.sin(2.0 * math.pi * i / _LUT_SIZE) for i in range(_LUT_SIZE)
)
_SINE_LUT_F32: array[float] = array("f", _SINE_LUT)

GrooveKind = Literal["pop", "sway", "march"]

# Pitch-class sets (midi % 12) for major keys
_C_MAJOR_PCS = frozenset({0, 2, 4, 5, 7, 9, 11})
_D_MAJOR_PCS = frozenset({2, 4, 6, 7, 9, 11, 1})
_F_MAJOR_PCS = frozenset({5, 7, 9, 10, 0, 2, 4})


@dataclass(frozen=True)
class NoteEvent:
    """Single melodic note (or rest when ``midi == 0``) measured in beats."""

    midi: int
    beats: float


@dataclass(frozen=True)
class WordSlot:
    """One spoken/sung word mapped onto its exact sequence of syllable notes."""

    text: str
    notes: tuple[NoteEvent, ...]

    @property
    def beats(self) -> float:
        return sum(n.beats for n in self.notes)


@dataclass(frozen=True)
class ParodyPhrase:
    """One bar-anchored lyrical phrase with exact word-to-note timing."""

    start_beat: float
    words: tuple[WordSlot, ...]
    display_line: str

    @property
    def beats(self) -> float:
        return sum(w.beats for w in self.words)

    @property
    def end_beat(self) -> float:
        return self.start_beat + self.beats

    @property
    def spoken_text(self) -> str:
        return " ".join(w.text for w in self.words)


@dataclass(frozen=True)
class ChordBar:
    """Harmonic accompaniment span in beats."""

    start_beat: float
    beats: float
    chord_midi: tuple[int, ...]
    bass_midi: int
    bass_alt_midi: int


@dataclass(frozen=True)
class ParodySong:
    """Complete musical score and metadata for one Capy parody song."""

    key: str
    title: str
    subtitle: str
    original_ref: str
    aliases: tuple[str, ...]
    key_name: str
    scale_pcs: frozenset[int]
    bpm: float
    total_beats: float
    groove: GrooveKind
    chords: tuple[ChordBar, ...]
    phrases: tuple[ParodyPhrase, ...]
    hype_cta: str
    emoji: str
    studio_lyrics: tuple[str, ...] = ()

    @property
    def sec_per_beat(self) -> float:
        return 60.0 / self.bpm

    @property
    def duration_sec(self) -> float:
        return self.total_beats * self.sec_per_beat

    @property
    def lyrics_block(self) -> str:
        lines = self.studio_lyrics or tuple(p.display_line for p in self.phrases)
        return "\n".join(f"> {line}" for line in lines)


def _n(midi: int, beats: float) -> NoteEvent:
    return NoteEvent(midi=midi, beats=beats)


def _w(text: str, *notes: tuple[int, float]) -> WordSlot:
    return WordSlot(text=text, notes=tuple(_n(m, b) for m, b in notes))


# ---------------------------------------------------------------------------
# 1. Capyslop Clubhouse — D Major (parody of Mickey Mouse Clubhouse Theme)
#    Reference: https://www.youtube.com/watch?v=57oU-xqiXek
#    D Major: D=62, E=64, F#=66, G=67, A=69, B=71, C#=73, D5=74
# ---------------------------------------------------------------------------
_CLUBHOUSE_SPELLING_WORDS: tuple[WordSlot, ...] = (
    _w("C", (62, 0.5)),
    _w("A", (64, 0.5)),
    _w("P", (66, 0.5)),
    _w("Y", (69, 0.75)),
    _w("S", (71, 0.5)),
    _w("L", (69, 0.5)),
    _w("O", (67, 0.5)),
    _w("P", (66, 0.75)),
    _w("Capyslop", (64, 0.5), (66, 0.5), (62, 1.5)),
)

CLUBHOUSE_SONG = ParodySong(
    key="clubhouse",
    title="Capyslop Clubhouse",
    subtitle="Mickey Mouse Clubhouse Theme parody",
    original_ref="https://www.youtube.com/watch?v=57oU-xqiXek",
    aliases=("mickey", "club", "capyslop", "mmch"),
    key_name="D Major",
    scale_pcs=_D_MAJOR_PCS,
    bpm=126.0,
    total_beats=46.0,
    groove="pop",
    chords=(
        # Intro vamp (4 beats)
        ChordBar(0.0, 4.0, (50, 54, 57), 38, 45),
        # Magic words (beats 4..12): D -> A -> D
        ChordBar(4.0, 4.0, (50, 54, 57), 38, 45),
        ChordBar(8.0, 2.0, (45, 49, 52, 55), 33, 40),
        ChordBar(10.0, 2.0, (50, 54, 57), 38, 45),
        # Spelling hook 1 (beats 12..20): D -> G -> A -> D
        ChordBar(12.0, 2.0, (50, 54, 57), 38, 45),
        ChordBar(14.0, 2.0, (55, 59, 62), 43, 38),
        ChordBar(16.0, 2.0, (45, 49, 52, 55), 33, 40),
        ChordBar(18.0, 2.0, (50, 54, 57), 38, 45),
        # Chorus 1 (beats 20..28): G -> D -> A -> D
        ChordBar(20.0, 2.0, (55, 59, 62), 43, 38),
        ChordBar(22.0, 2.0, (50, 54, 57), 38, 45),
        ChordBar(24.0, 2.0, (45, 49, 52, 55), 33, 40),
        ChordBar(26.0, 2.0, (50, 54, 57), 38, 45),
        # Chorus 2 (beats 28..36): G -> D -> A -> D
        ChordBar(28.0, 2.0, (55, 59, 62), 43, 38),
        ChordBar(30.0, 2.0, (50, 54, 57), 38, 45),
        ChordBar(32.0, 2.0, (45, 49, 52, 55), 33, 40),
        ChordBar(34.0, 2.0, (50, 54, 57), 38, 45),
        # Outro spelling reprise (beats 36..46): D -> G -> A -> D
        ChordBar(36.0, 2.0, (50, 54, 57), 38, 45),
        ChordBar(38.0, 2.0, (55, 59, 62), 43, 38),
        ChordBar(40.0, 2.0, (45, 49, 52, 55), 33, 40),
        ChordBar(42.0, 4.0, (50, 54, 57, 62), 38, 45),
    ),
    phrases=(
        ParodyPhrase(
            start_beat=4.0,
            words=(
                _w("Cappa", (69, 0.75), (66, 0.75)),
                _w("Sloppa", (69, 0.75), (66, 0.75)),
                _w("Capyslop", (66, 0.75), (64, 0.75), (62, 1.5)),
            ),
            display_line="Cappa, Sloppa, Capyslop!",
        ),
        ParodyPhrase(
            start_beat=12.0,
            words=_CLUBHOUSE_SPELLING_WORDS,
            display_line="C-A-P-Y, S-L-O-P, Capyslop!",
        ),
        ParodyPhrase(
            start_beat=20.0,
            words=(
                _w("It's", (62, 0.5)),
                _w("the", (64, 0.5)),
                _w("Capyslop", (67, 0.5), (71, 0.5), (69, 0.5)),
                _w("Clubhouse", (66, 0.5), (62, 1.0)),
            ),
            display_line="It's the Capyslop Clubhouse!",
        ),
        ParodyPhrase(
            start_beat=24.0,
            words=(
                _w("Join", (64, 0.5)),
                _w("the", (66, 0.5)),
                _w("call", (67, 0.75)),
                _w("it's", (64, 0.25)),
                _w("fun", (66, 0.5)),
                _w("inside", (64, 0.5), (62, 1.0)),
            ),
            display_line="Join the call, it's fun inside!",
        ),
        ParodyPhrase(
            start_beat=28.0,
            words=(
                _w("It's", (62, 0.5)),
                _w("the", (64, 0.5)),
                _w("Capyslop", (67, 0.5), (71, 0.5), (69, 0.5)),
                _w("Clubhouse", (66, 0.5), (62, 1.0)),
            ),
            display_line="It's the Capyslop Clubhouse!",
        ),
        ParodyPhrase(
            start_beat=32.0,
            words=(
                _w("Come", (64, 0.5)),
                _w("play", (66, 0.5)),
                _w("Capyslop", (67, 0.5), (69, 0.5), (67, 0.5)),
                _w("tonight", (66, 0.5), (62, 1.0)),
            ),
            display_line="Come play Capyslop tonight!",
        ),
        ParodyPhrase(
            start_beat=36.0,
            words=_CLUBHOUSE_SPELLING_WORDS,
            display_line="C-A-P-Y, S-L-O-P, Capyslop!",
        ),
    ),
    hype_cta="Come inside the Capyslop Clubhouse — hop in VC and play!",
    emoji="🏠",
    studio_lyrics=(
        "Hey everybody! It's me, Capyslop! Wanna come inside my Clubhouse?",
        "Cappa, Sloppa, Capyslop! • C-A-P-Y, S-L-O-P! (That's me!)",
        "It's the Capyslop Clubhouse — come inside, it's fun inside!",
        "Roll call: Grandpa, Pip, Mabel, Pebble, Karen & Capyslop!",
        "Hop in voice, come play tonight!",
    ),
)

# ---------------------------------------------------------------------------
# 2. Barney "I Love You" (Capy Edition) — C Major (tune: This Old Man)
#    C Major: C4=60, D4=62, E4=64, F4=65, G4=67, A4=69, B4=71
# ---------------------------------------------------------------------------
ILOVEYOU_SONG = ParodySong(
    key="iloveyou",
    title="I Love You (Capy Edition)",
    subtitle='Barney "I Love You" parody',
    original_ref='Barney & Friends — "I Love You" (This Old Man)',
    aliases=("ily", "love", "barney-love", "barneylove"),
    key_name="C Major",
    scale_pcs=_C_MAJOR_PCS,
    bpm=108.0,
    total_beats=38.0,
    groove="sway",
    chords=(
        # Intro (4 beats): C
        ChordBar(0.0, 4.0, (48, 52, 55), 36, 43),
        # Bar 1-2 (beats 4..12): C -> C
        ChordBar(4.0, 4.0, (48, 52, 55), 36, 43),
        ChordBar(8.0, 4.0, (48, 52, 55), 36, 43),
        # Bar 3-4 (beats 12..20): F -> C/E -> G7
        ChordBar(12.0, 2.0, (53, 57, 60), 41, 48),
        ChordBar(14.0, 2.0, (52, 55, 60), 40, 43),
        ChordBar(16.0, 4.0, (47, 50, 53, 55), 43, 38),
        # Bar 5-6 (beats 20..28): C -> C -> F -> G
        ChordBar(20.0, 4.0, (48, 52, 55), 36, 43),
        ChordBar(24.0, 2.0, (48, 52, 55), 36, 43),
        ChordBar(26.0, 1.0, (53, 57, 60), 41, 41),
        ChordBar(27.0, 1.0, (47, 50, 55), 43, 43),
        # Bar 7-8 + resolve (beats 28..38): G7 -> G7 -> C
        ChordBar(28.0, 4.0, (47, 50, 53, 55), 43, 38),
        ChordBar(32.0, 2.0, (47, 50, 53, 55), 43, 38),
        ChordBar(34.0, 4.0, (48, 52, 55, 60), 36, 43),
    ),
    phrases=(
        ParodyPhrase(
            start_beat=4.0,
            words=(
                _w("I", (67, 1.0)),
                _w("love", (64, 1.0)),
                _w("you", (67, 2.0)),
                _w("capy", (67, 1.0), (64, 1.0)),
                _w("too", (67, 2.0)),
            ),
            display_line="I love you, capy too,",
        ),
        ParodyPhrase(
            start_beat=12.0,
            words=(
                _w("We're", (69, 1.0)),
                _w("a", (67, 1.0)),
                _w("capy", (65, 1.0), (64, 1.0)),
                _w("family", (62, 1.0), (64, 1.0), (65, 2.0)),
            ),
            display_line="We're a capy family,",
        ),
        ParodyPhrase(
            start_beat=20.0,
            words=(
                _w("With", (64, 0.5)),
                _w("a", (65, 0.5)),
                _w("great", (67, 1.0)),
                _w("big", (60, 1.0)),
                _w("boop", (60, 1.0)),
                _w("and", (60, 0.5)),
                _w("an", (60, 0.5)),
                _w("orange", (60, 0.5), (62, 0.5)),
                _w("just", (64, 0.5)),
                _w("for", (65, 0.5)),
                _w("you", (67, 1.0)),
            ),
            display_line="With a great big boop and an orange just for you,",
        ),
        ParodyPhrase(
            start_beat=28.0,
            words=(
                _w("Won't", (67, 1.0)),
                _w("you", (62, 1.0)),
                _w("love", (62, 1.0)),
                _w("this", (65, 1.0)),
                _w("capy", (64, 1.0), (62, 1.0)),
                _w("too", (60, 2.0)),
            ),
            display_line="Won't you love this capy too!",
        ),
    ),
    hype_cta="Warm pond vibes — come hang out with the capy family in VC!",
    emoji="💜",
    studio_lyrics=(
        "I love Capy, Capy loves me — we're a warm pond family,",
        "With a great big boop and an orange just for you,",
        "Capy loves you, you love me — best pond friends like friends should be,",
        "With a cozy soak and a melon just for you, won't you love this Capy too!",
    ),
)

# ---------------------------------------------------------------------------
# 3. Barney Theme Song (Capy Edition) — F Major (tune: Yankee Doodle)
#    F Major: A3=57, Bb3=58, C4=60, D4=62, E4=64, F4=65, G4=67, A4=69, Bb4=70
# ---------------------------------------------------------------------------
BARNEY_THEME_SONG = ParodySong(
    key="barney",
    title="Barney Theme (Capy Edition)",
    subtitle="Barney Theme Song parody",
    original_ref="Barney & Friends Theme Song (Yankee Doodle)",
    aliases=("barney-theme", "theme", "dinosaur", "dino"),
    key_name="F Major",
    scale_pcs=_F_MAJOR_PCS,
    bpm=114.0,
    total_beats=38.0,
    groove="march",
    chords=(
        # Intro march (4 beats): F
        ChordBar(0.0, 4.0, (53, 57, 60), 41, 48),
        # Bar 1 (beats 4..8): F -> C7
        ChordBar(4.0, 2.0, (53, 57, 60), 41, 48),
        ChordBar(6.0, 2.0, (48, 52, 55, 58), 36, 43),
        # Bar 2 (beats 8..12): F -> C7
        ChordBar(8.0, 2.0, (53, 57, 60), 41, 48),
        ChordBar(10.0, 2.0, (48, 52, 55, 58), 36, 43),
        # Bar 3 (beats 12..16): F -> Bb
        ChordBar(12.0, 2.0, (53, 57, 60), 41, 48),
        ChordBar(14.0, 2.0, (46, 50, 53), 34, 41),
        # Bar 4 (beats 16..20): C7 -> F
        ChordBar(16.0, 2.0, (48, 52, 55, 58), 36, 43),
        ChordBar(18.0, 2.0, (53, 57, 60), 41, 48),
        # Bar 5 (beats 20..24): Bb
        ChordBar(20.0, 4.0, (46, 50, 53), 34, 41),
        # Bar 6 (beats 24..28): F
        ChordBar(24.0, 4.0, (53, 57, 60), 41, 48),
        # Bar 7 (beats 28..32): Bb
        ChordBar(28.0, 4.0, (46, 50, 53), 34, 41),
        # Bar 8 + resolve (beats 32..38): C7 -> F
        ChordBar(32.0, 2.0, (48, 52, 55, 58), 36, 43),
        ChordBar(34.0, 4.0, (53, 57, 60, 65), 41, 48),
    ),
    phrases=(
        ParodyPhrase(
            start_beat=4.0,
            words=(
                _w("Capy", (65, 0.5), (65, 0.5)),
                _w("is", (67, 0.5)),
                _w("a", (69, 0.5)),
                _w("water", (65, 0.5), (69, 0.5)),
                _w("pig", (67, 0.5)),
                _w("from", (60, 0.5)),
                _w("our", (65, 0.5)),
                _w(
                    "imagination",
                    (65, 0.5),
                    (67, 0.5),
                    (69, 0.5),
                    (65, 1.0),
                    (64, 0.5),
                ),
            ),
            display_line="Capy is a water pig from our imagination,",
        ),
        ParodyPhrase(
            start_beat=11.5,
            words=(
                _w("And", (60, 0.5)),
                _w("when", (65, 0.5)),
                _w("he's", (65, 0.5)),
                _w("chill", (67, 0.5)),
                _w("he's", (69, 0.5)),
                _w("what", (70, 0.5)),
                _w("we", (69, 0.5)),
                _w("call", (67, 0.5)),
                _w("a", (65, 0.5)),
                _w("capyslop", (64, 0.5), (60, 0.5), (62, 0.5)),
                _w("sensation", (64, 0.5), (65, 1.0), (65, 1.0)),
            ),
            display_line="And when he's chill he's what we call a capyslop sensation!",
        ),
        ParodyPhrase(
            start_beat=20.0,
            words=(
                _w("Capy", (62, 0.75), (64, 0.25)),
                _w("comes", (62, 0.5)),
                _w("to", (60, 0.5)),
                _w("play", (62, 0.5)),
                _w("with", (64, 0.5)),
                _w("us", (65, 1.0)),
                _w("whenever", (60, 0.5), (62, 0.5), (60, 0.5)),
                _w("we", (58, 0.5)),
                _w("may", (57, 0.5)),
                _w("need", (60, 0.5)),
                _w("him", (60, 1.0)),
            ),
            display_line="Capy comes to play with us whenever we may need him,",
        ),
        ParodyPhrase(
            start_beat=28.0,
            words=(
                _w("Capy", (62, 0.75), (64, 0.25)),
                _w("can", (62, 0.5)),
                _w("be", (60, 0.5)),
                _w("your", (62, 0.5)),
                _w("friend", (64, 0.5)),
                _w("too", (65, 0.5)),
                _w("if", (62, 0.5)),
                _w("you", (60, 0.5)),
                _w("just", (65, 0.5)),
                _w("play", (64, 0.5)),
                _w("capyslop", (67, 0.5), (65, 1.0), (65, 1.0)),
            ),
            display_line="Capy can be your friend too if you just play capyslop!",
        ),
    ),
    hype_cta="A capyslop sensation — jump in VC and play with Capy!",
    emoji="🦕",
    studio_lyrics=(
        "Capy is a water pig from our imagination — a Capyslop sensation!",
        "Capy's friends are big and small, they hop in voice to hang out,",
        "Capy shows us lots of games, Wordles, art, and cozy Discord chatter!",
        "Capy comes to play with us whenever we may need him — come and feed him!",
    ),
)

PARODY_SONGS: tuple[ParodySong, ...] = (
    CLUBHOUSE_SONG,
    ILOVEYOU_SONG,
    BARNEY_THEME_SONG,
)
PARODY_BY_KEY: dict[str, ParodySong] = {song.key: song for song in PARODY_SONGS}
PARODY_ALIASES: dict[str, str] = {
    alias: song.key for song in PARODY_SONGS for alias in (song.key, *song.aliases)
}


def resolve_parody_song(
    name: str, *, rng: random.Random | None = None
) -> ParodySong | None:
    """Resolve a song name, alias, or 'random' to a ``ParodySong``."""
    cleaned = " ".join(name.strip().casefold().split())
    if not cleaned:
        return None
    if cleaned in ("random", "any", "surprise"):
        chooser = rng if rng is not None else random
        return chooser.choice(PARODY_SONGS)
    compact = cleaned.replace(" ", "").replace("_", "").replace("-", "")
    for candidate in (cleaned, cleaned.replace(" ", "-"), compact):
        key = PARODY_ALIASES.get(candidate)
        if key is not None:
            return PARODY_BY_KEY[key]
    # Soft substring matching for multi-word queries like "i love you" or "barney theme"
    if "club" in compact or "mickey" in compact:
        return CLUBHOUSE_SONG
    if "loveyou" in compact or "ily" in compact:
        return ILOVEYOU_SONG
    if "barney" in compact or "dino" in compact:
        return BARNEY_THEME_SONG
    return None


@dataclass(frozen=True)
class ParsedParodyArgs:
    song: ParodySong | None
    raw_song: str
    flags: ParsedVoiceFlags


def parse_parody_input(
    raw: str,
    *,
    default_song: str = "",
    rng: random.Random | None = None,
) -> ParsedParodyArgs:
    """Parse ``?parody [flags] <song>`` supporting standard voice flags."""
    flags = parse_voice_flags(raw)
    query = flags.text.strip() or default_song.strip()
    song = resolve_parody_song(query, rng=rng) if query else None
    return ParsedParodyArgs(song=song, raw_song=query, flags=flags)


# ---------------------------------------------------------------------------
# Fast Pure-Python Polyphonic Accompaniment Synthesizer
# ---------------------------------------------------------------------------
_BACKING_CACHE: dict[str, tuple[Sequence[float], Sequence[float]]] = {}


def _synth_epiano_note(midi: int, seconds: float, rate: int, amp: float) -> list[float]:
    """Warm electric-piano / Rhodes-like harmonic tone with smooth ADSR."""
    n = max(1, round(seconds * rate))
    freq = autotune.midi_to_hz(midi)
    native = fast.synth_note("epiano", _SINE_LUT_F32, n, rate, freq, seconds, amp)
    if native is not None:
        return native
    step1 = freq * _LUT_SIZE / rate
    step2 = step1 * 2.0
    step3 = step1 * 3.0
    att = max(1, min(n // 8, round(rate * 0.012)))
    rel = max(1, min(n // 3, round(rate * 0.08)))
    decay_k = 2.4 / max(0.25, seconds)
    lut = _SINE_LUT
    mask = _LUT_MASK
    out = [0.0] * n
    p1 = 0.0
    p2 = 0.0
    p3 = 0.0
    for i in range(n):
        t = i / rate
        env = math.exp(-decay_k * t)
        if i < att:
            env *= i / att
        elif i >= n - rel:
            env *= (n - i) / rel
        s = (
            lut[int(p1) & mask]
            + 0.34 * lut[int(p2) & mask] * math.exp(-5.0 * t)
            + 0.12 * lut[int(p3) & mask] * math.exp(-9.0 * t)
        )
        out[i] = s * amp * env
        p1 += step1
        p2 += step2
        p3 += step3
    return out


def _synth_bass_note(midi: int, seconds: float, rate: int, amp: float) -> list[float]:
    """Warm punchy upright/electric bass note."""
    n = max(1, round(seconds * rate))
    freq = autotune.midi_to_hz(midi)
    native = fast.synth_note("bass", _SINE_LUT_F32, n, rate, freq, seconds, amp)
    if native is not None:
        return native
    step1 = freq * _LUT_SIZE / rate
    step2 = step1 * 2.0
    att = max(1, min(n // 8, round(rate * 0.008)))
    rel = max(1, min(n // 3, round(rate * 0.045)))
    lut = _SINE_LUT
    mask = _LUT_MASK
    out = [0.0] * n
    p1 = 0.0
    p2 = 0.0
    for i in range(n):
        t = i / rate
        env = math.exp(-2.8 * t)
        if i < att:
            env *= i / att
        elif i >= n - rel:
            env *= (n - i) / rel
        out[i] = (
            (lut[int(p1) & mask] + 0.28 * lut[int(p2) & mask] * math.exp(-6.0 * t))
            * amp
            * env
        )
        p1 += step1
        p2 += step2
    return out


def _synth_bell_guide(midi: int, seconds: float, rate: int, amp: float) -> list[float]:
    """Soft bell/marimba melody guide that supports the vocal on key."""
    n = max(1, round(seconds * rate))
    freq = autotune.midi_to_hz(midi)
    native = fast.synth_note("bell", _SINE_LUT_F32, n, rate, freq, seconds, amp)
    if native is not None:
        return native
    step1 = freq * _LUT_SIZE / rate
    step2 = step1 * 2.0
    att = max(1, min(n // 10, round(rate * 0.006)))
    rel = max(1, min(n // 3, round(rate * 0.05)))
    lut = _SINE_LUT
    mask = _LUT_MASK
    out = [0.0] * n
    p1 = 0.0
    p2 = 0.0
    for i in range(n):
        t = i / rate
        env = math.exp(-4.2 * t)
        if i < att:
            env *= i / att
        elif i >= n - rel:
            env *= (n - i) / rel
        out[i] = (lut[int(p1) & mask] + 0.18 * lut[int(p2) & mask]) * amp * env
        p1 += step1
        p2 += step2
    return out


_PERC_CACHE: dict[tuple[str, int, float, int], list[float]] = {}


def _synth_kick(rate: int, amp: float) -> list[float]:
    key = ("kick", rate, amp, 0)
    cached = _PERC_CACHE.get(key)
    if cached is not None:
        return cached
    n = max(1, round(rate * 0.14))
    out = [0.0] * n
    phase = 0.0
    lut = _SINE_LUT
    mask = _LUT_MASK
    for i in range(n):
        t = i / rate
        freq = 54.0 + 96.0 * math.exp(-28.0 * t)
        env = math.exp(-18.0 * t)
        if i < 48:
            env *= i / 48.0
        out[i] = lut[int(phase) & mask] * amp * env
        phase += freq * _LUT_SIZE / rate
    _PERC_CACHE[key] = out
    return out


def _synth_snare(rate: int, amp: float, *, seed: int = 17) -> list[float]:
    key = ("snare", rate, amp, seed)
    cached = _PERC_CACHE.get(key)
    if cached is not None:
        return cached
    rng = random.Random(seed)
    n = max(1, round(rate * 0.11))
    out = [0.0] * n
    phase = 0.0
    lut = _SINE_LUT
    mask = _LUT_MASK
    tone_step = 190.0 * _LUT_SIZE / rate
    prev = 0.0
    for i in range(n):
        t = i / rate
        noise = rng.random() * 2.0 - 1.0
        hp = noise - 0.65 * prev
        prev = noise
        body = lut[int(phase) & mask] * math.exp(-32.0 * t)
        phase += tone_step
        env = math.exp(-24.0 * t)
        out[i] = (0.65 * hp * env + 0.35 * body) * amp
    _PERC_CACHE[key] = out
    return out


def _synth_hat(rate: int, amp: float, *, seed: int = 29) -> list[float]:
    key = ("hat", rate, amp, seed)
    cached = _PERC_CACHE.get(key)
    if cached is not None:
        return cached
    rng = random.Random(seed)
    n = max(1, round(rate * 0.04))
    out = [0.0] * n
    prev = 0.0
    for i in range(n):
        t = i / rate
        noise = rng.random() * 2.0 - 1.0
        hp = noise - 0.85 * prev
        prev = noise
        out[i] = hp * amp * math.exp(-75.0 * t)
    _PERC_CACHE[key] = out
    return out


def _mix_into(
    left: list[float] | array[float],
    right: list[float] | array[float],
    buf: Sequence[float],
    offset: int,
    *,
    pan: float = 0.0,
    gain: float = 1.0,
) -> None:
    """Overlap-add a mono buffer into stereo float buffers with constant-power pan."""
    n_total = len(left)
    if offset >= n_total or not buf:
        return
    theta = (max(-1.0, min(1.0, pan)) + 1.0) * (math.pi * 0.25)
    gl = math.cos(theta) * gain
    gr = math.sin(theta) * gain
    if (
        isinstance(left, array)
        and isinstance(right, array)
        and isinstance(buf, array)
        and left.typecode == "f"
        and right.typecode == "f"
        and buf.typecode == "f"
        and fast.mix_into_stereo(left, right, buf, offset, gl, gr)
    ):
        return
    start = max(0, offset)
    end = min(n_total, offset + len(buf))
    src_shift = start - offset
    for idx in range(start, end):
        v = buf[idx - start + src_shift]
        left[idx] += v * gl
        right[idx] += v * gr


def render_backing_stereo(
    song: ParodySong, *, rate: int = SYNTH_RATE
) -> tuple[Sequence[float], Sequence[float]]:
    """Synthesize and cache the song's stereo backing track at ``rate`` Hz."""
    if rate == SYNTH_RATE:
        cached = _BACKING_CACHE.get(song.key)
        if cached is not None:
            return cached

    spb = song.sec_per_beat
    total_samples = max(1, round(song.duration_sec * rate))
    use_fast_arr = fast.is_available()
    left: list[float] | array[float] = (
        array("f", [0.0]) * total_samples if use_fast_arr else [0.0] * total_samples
    )
    right: list[float] | array[float] = (
        array("f", [0.0]) * total_samples if use_fast_arr else [0.0] * total_samples
    )

    note_cache: dict[tuple[str, int, int], list[float] | array[float]] = {}

    def get_note(
        kind: str, midi: int, dur_sec: float, amp: float
    ) -> list[float] | array[float]:
        dur_ms = max(25, round(dur_sec * 1000.0))
        key = (kind, midi, dur_ms)
        hit = note_cache.get(key)
        if hit is not None:
            return hit
        if use_fast_arr:
            n_samp = max(1, round((dur_ms / 1000.0) * rate))
            freq = autotune.midi_to_hz(midi)
            arr_note = fast.synth_note_array(
                kind, _SINE_LUT_F32, n_samp, rate, freq, dur_ms / 1000.0, amp
            )
            if arr_note is not None:
                note_cache[key] = arr_note
                return arr_note
        if kind == "epiano":
            hit = _synth_epiano_note(midi, dur_ms / 1000.0, rate, amp)
        elif kind == "bass":
            hit = _synth_bass_note(midi, dur_ms / 1000.0, rate, amp)
        else:
            hit = _synth_bell_guide(midi, dur_ms / 1000.0, rate, amp)
        note_cache[key] = hit
        return hit

    # 1. Chords + Bass
    for bar in song.chords:
        beat = bar.start_beat
        end = bar.start_beat + bar.beats
        # Chord hits every 1 or 2 beats depending on groove
        chord_step = 2.0 if song.groove == "sway" else 1.0
        b = beat
        toggle = False
        while b < end - 1e-6:
            seg_beats = min(chord_step, end - b)
            off = round(b * spb * rate)
            chord_amp = 0.14 / max(1, len(bar.chord_midi)) ** 0.5
            if song.groove == "pop" and toggle:
                chord_amp *= 0.68
            elif song.groove == "march" and toggle:
                chord_amp *= 0.78
            for idx, m in enumerate(bar.chord_midi):
                pan = -0.32 + 0.64 * (idx / max(1, len(bar.chord_midi) - 1))
                buf = get_note("epiano", m, seg_beats * spb * 0.96, chord_amp)
                _mix_into(left, right, buf, off, pan=pan)
            # Alternating root / fifth bass
            bass_m = bar.bass_alt_midi if toggle else bar.bass_midi
            bass_buf = get_note("bass", bass_m, seg_beats * spb * 0.92, 0.24)
            _mix_into(left, right, bass_buf, off, pan=0.0)
            b += seg_beats
            toggle = not toggle

    # 2. Groove percussion
    kick_raw = _synth_kick(rate, 0.28 if song.groove == "pop" else 0.20)
    snare_raw = _synth_snare(rate, 0.18 if song.groove != "sway" else 0.08)
    hat_raw = _synth_hat(rate, 0.075 if song.groove != "sway" else 0.045)
    kick: list[float] | array[float] = (
        array("f", kick_raw) if use_fast_arr else kick_raw
    )
    snare: list[float] | array[float] = (
        array("f", snare_raw) if use_fast_arr else snare_raw
    )
    hat: list[float] | array[float] = array("f", hat_raw) if use_fast_arr else hat_raw
    total_whole_beats = int(song.total_beats)
    for b_idx in range(total_whole_beats):
        # Leave the final sustain tail clean after last phrase ends
        if b_idx >= total_whole_beats - 2:
            break
        off = round(b_idx * spb * rate)
        in_bar = b_idx % 4
        if song.groove == "pop":
            if in_bar in (0, 2):
                _mix_into(left, right, kick, off, pan=0.0)
            else:
                _mix_into(left, right, snare, off, pan=0.08)
            _mix_into(left, right, hat, off, pan=-0.22)
            _mix_into(left, right, hat, round((b_idx + 0.5) * spb * rate), pan=-0.22)
        elif song.groove == "march":
            if in_bar in (0, 2):
                _mix_into(left, right, kick, off, pan=0.0)
            if in_bar in (1, 3):
                _mix_into(left, right, snare, off, pan=0.10)
            _mix_into(left, right, hat, round((b_idx + 0.5) * spb * rate), pan=-0.18)
        else:  # sway
            if in_bar == 0:
                _mix_into(left, right, kick, off, pan=0.0)
            elif in_bar == 2:
                _mix_into(left, right, snare, off, pan=0.12)
            _mix_into(left, right, hat, off, pan=0.20)

    # 3. Gentle melody guide bell/pluck (keeps melody unmistakable and 100% on key)
    for phrase in song.phrases:
        cursor = phrase.start_beat
        for word in phrase.words:
            for note in word.notes:
                if note.midi > 0:
                    off = round(cursor * spb * rate)
                    bell = get_note("bell", note.midi, note.beats * spb * 0.92, 0.14)
                    _mix_into(left, right, bell, off, pan=0.18)
                cursor += note.beats

    # Smooth 200 ms tail fade out
    fade_n = min(total_samples // 6, round(rate * 0.20))
    if fade_n > 1:
        for k in range(fade_n):
            g = 0.5 * (1.0 + math.cos(math.pi * (k + 1) / fade_n))
            idx = total_samples - fade_n + k
            left[idx] *= g
            right[idx] *= g

    if rate == SYNTH_RATE:
        _BACKING_CACHE[song.key] = (left, right)
    return left, right


# ---------------------------------------------------------------------------
# Phrase Melody Contour Builder & On-Key Vocal Renderer
# ---------------------------------------------------------------------------
def build_phrase_contour(
    phrase: ParodyPhrase,
    sec_per_beat: float,
    *,
    hop_sec: float = CONTOUR_HOP_SEC,
) -> tuple[list[tuple[float, float]], list[float], float]:
    """Build phrase-local word spans, target F0 contour (Hz), and duration (s)."""
    duration_sec = max(0.08, phrase.beats * sec_per_beat)
    n_frames = max(1, math.ceil(duration_sec / hop_sec) + 1)
    contour = [0.0] * n_frames
    word_spans: list[tuple[float, float]] = []

    cursor_beat = 0.0
    for word in phrase.words:
        w_start = cursor_beat * sec_per_beat
        w_end = (cursor_beat + word.beats) * sec_per_beat
        word_spans.append((w_start, max(w_start + 0.04, w_end)))
        note_cursor = cursor_beat
        for note in word.notes:
            s_sec = note_cursor * sec_per_beat
            e_sec = (note_cursor + note.beats) * sec_per_beat
            hz = autotune.midi_to_hz(note.midi) if note.midi > 0 else 0.0
            i0 = max(0, int(s_sec / hop_sec))
            i1 = min(n_frames, max(i0 + 1, math.ceil(e_sec / hop_sec)))
            for idx in range(i0, i1):
                contour[idx] = hz
            note_cursor += note.beats
        cursor_beat += word.beats

    return word_spans, contour, duration_sec


def render_phrase_vocal_wav(
    spoken_wav: bytes,
    phrase: ParodyPhrase,
    sec_per_beat: float,
) -> bytes:
    """Warp and pitch-lock a single spoken phrase WAV onto the phrase's exact melody."""
    word_spans, contour, dur_sec = build_phrase_contour(phrase, sec_per_beat)
    words = [w.text for w in phrase.words]
    return autotune.warp_and_pitch_wav(
        spoken_wav,
        words,
        word_spans,
        contour,
        CONTOUR_HOP_SEC,
        dur_sec,
        reverb=VOCAL_REVERB,
        glide_ms=VOCAL_GLIDE_MS,
    )


def _wav_to_mono_floats(wav_bytes: bytes) -> tuple[int, list[float]]:
    rate, raw = kokoro_audio.pcm(wav_bytes)
    if not raw:
        return rate, []
    samps = array("h")
    samps.frombytes(raw)
    if sys.byteorder != "little":
        samps.byteswap()
    scale = 1.0 / 32768.0
    return rate, [v * scale for v in samps]


def _resample_linear(
    samples: Sequence[float], src_rate: int, dst_rate: int
) -> list[float]:
    if src_rate == dst_rate or not samples:
        return list(samples)
    out_len = max(1, round(len(samples) * dst_rate / src_rate))
    ratio = src_rate / dst_rate
    n = len(samples)
    out = [0.0] * out_len
    for i in range(out_len):
        pos = i * ratio
        lo = min(n - 1, int(pos))
        hi = min(n - 1, lo + 1)
        frac = pos - lo
        out[i] = samples[lo] + frac * (samples[hi] - samples[lo])
    return out


def _normalize_and_pack_stereo(
    left_24k: Sequence[float],
    right_24k: Sequence[float],
    *,
    rate: int = SYNTH_RATE,
    target_lufs: float = PARODY_TARGET_LUFS,
) -> tuple[bytes, bytes]:
    """Loudness-normalize stereo floats, upsample 2x to 48 kHz PCM, and pack WAV."""
    n = min(len(left_24k), len(right_24k))
    if n == 0:
        return b"", b""

    if rate * 2 == kokoro_audio.VOICE_RATE and fast.is_available():
        bq1, bq2 = kokoro_audio._k_weight_biquads(rate)
        fused = fast.normalize_pack_stereo_2x(
            left_24k,
            right_24k,
            n,
            rate,
            target_lufs=target_lufs,
            dual_mono_offset=kokoro_audio.DUAL_MONO_LUFS_OFFSET,
            bq1=bq1,
            bq2=bq2,
            ceiling=kokoro_audio.LIMITER_CEILING,
            hb_taps_f32=kokoro_audio._HB_TAPS_F32,
        )
        if fused is not None:
            rc, pcm_bytes = fused
            if rc == 1:
                zeros = b"\x00" * kokoro_audio.VOICE_FRAME_BYTES
                return zeros, _stereo_pcm48_to_wav(zeros)
            rem = len(pcm_bytes) % kokoro_audio.VOICE_FRAME_BYTES
            if rem:
                pcm_bytes += b"\x00" * (kokoro_audio.VOICE_FRAME_BYTES - rem)
            return pcm_bytes, _stereo_pcm48_to_wav(pcm_bytes)

    # Measure integrated LUFS via mono sum (BS.1770-4 stereo power = +3.01 dB over mono)
    peak = max(
        max((abs(v) for v in left_24k[:n]), default=0.0),
        max((abs(v) for v in right_24k[:n]), default=0.0),
    )
    if peak < 1e-6:
        zeros = b"\x00" * kokoro_audio.VOICE_FRAME_BYTES
        return zeros, _stereo_pcm48_to_wav(zeros)

    # Pre-scale to safe int16 range for exact BS.1770-4 loudness measurement
    pre = min(1.0, 0.85 / peak)
    mono_i16 = array(
        "h",
        (
            max(
                -32768,
                min(32767, round(0.5 * (left_24k[i] + right_24k[i]) * pre * 32767.0)),
            )
            for i in range(n)
        ),
    )
    measured_mono = kokoro_audio.measure_lufs_mono(mono_i16, rate)
    measured_stereo = measured_mono + kokoro_audio.DUAL_MONO_LUFS_OFFSET
    gain_db = max(-18.0, min(18.0, target_lufs - measured_stereo))
    gain = pre * (10.0 ** (gain_db / 20.0))

    # Apply zero-latency offline lookahead true-peak limiting on both channels
    lim_l = kokoro_audio.LookaheadLimiter(rate)
    lim_r = kokoro_audio.LookaheadLimiter(rate)
    limited_l = lim_l.process_offline([left_24k[i] * gain * 32767.0 for i in range(n)])
    limited_r = lim_r.process_offline([right_24k[i] * gain * 32767.0 for i in range(n)])
    scaled_l = array("h", (max(-32768, min(32767, round(v))) for v in limited_l))
    scaled_r = array("h", (max(-32768, min(32767, round(v))) for v in limited_r))

    # Upsample 24 kHz -> 48 kHz using exact Kaiser half-band FIR from kokoro_audio
    if rate * 2 == kokoro_audio.VOICE_RATE:
        up_l = kokoro_audio.HalfBandUpsampler2x().process_offline(scaled_l)
        up_r = kokoro_audio.HalfBandUpsampler2x().process_offline(scaled_r)
    elif rate == kokoro_audio.VOICE_RATE:
        up_l = scaled_l
        up_r = scaled_r
    else:
        up_l = array(
            "h",
            (
                max(-32768, min(32767, round(v)))
                for v in _resample_linear(
                    [float(x) for x in scaled_l], rate, kokoro_audio.VOICE_RATE
                )
            ),
        )
        up_r = array(
            "h",
            (
                max(-32768, min(32767, round(v)))
                for v in _resample_linear(
                    [float(x) for x in scaled_r], rate, kokoro_audio.VOICE_RATE
                )
            ),
        )

    m = min(len(up_l), len(up_r))
    stereo = array("h", (0,)) * (m * 2)
    stereo[0::2] = up_l[:m]
    stereo[1::2] = up_r[:m]
    if sys.byteorder != "little":
        stereo.byteswap()
    pcm48 = stereo.tobytes()
    rem = len(pcm48) % kokoro_audio.VOICE_FRAME_BYTES
    if rem:
        pcm48 += b"\x00" * (kokoro_audio.VOICE_FRAME_BYTES - rem)
    return pcm48, _stereo_pcm48_to_wav(pcm48)


def _stereo_pcm48_to_wav(pcm48: bytes) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(kokoro_audio.PCM_BYTES)
        wf.setframerate(kokoro_audio.VOICE_RATE)
        wf.writeframes(pcm48)
    return buf.getvalue()


def mix_parody_tracks(
    song: ParodySong,
    phrase_wavs: Sequence[bytes | None],
    *,
    rate: int = SYNTH_RATE,
) -> tuple[bytes, bytes, bool]:
    """Mix pitch-locked phrase vocals over the song's stereo backing track.

    Returns ``(pcm48_stereo, wav48_stereo, has_vocals)``.
    """
    back_l, back_r = render_backing_stereo(song, rate=rate)
    total_samples = len(back_l)
    spb = song.sec_per_beat
    has_vocals = False
    if (
        fast.is_available()
        and isinstance(back_l, array)
        and isinstance(back_r, array)
        and back_l.typecode == "f"
        and back_r.typecode == "f"
    ):
        vocal_bus_arr = array("f", [0.0]) * total_samples
        vocal_env_arr = array("f", [0.0]) * total_samples
        for phrase, spoken_wav in zip(song.phrases, phrase_wavs, strict=True):
            if not spoken_wav:
                continue
            tuned_wav = render_phrase_vocal_wav(spoken_wav, phrase, spb)
            v_rate, v_raw = kokoro_audio.pcm(tuned_wav)
            if not v_raw:
                continue
            off = round(phrase.start_beat * spb * rate)
            if v_rate == rate:
                added = fast.parody_add_vocal_phrase(
                    vocal_bus_arr, vocal_env_arr, v_raw, off, target_peak=0.78
                )
                if added and added > 0:
                    has_vocals = True
                continue
            # Rare non-matching sample rate fallback
            _, v_samples = _wav_to_mono_floats(tuned_wav)
            if not v_samples:
                continue
            v_samples = _resample_linear(v_samples, v_rate, rate)
            v_peak = max((abs(v) for v in v_samples), default=0.0)
            if v_peak < 1e-4:
                continue
            norm_g = 0.78 / v_peak
            end = min(total_samples, off + len(v_samples))
            for idx in range(max(0, off), end):
                val = v_samples[idx - off] * norm_g
                vocal_bus_arr[idx] += val
                if abs(val) > 0.015:
                    vocal_env_arr[idx] = 1.0
            has_vocals = True

        attack = 1.0 - math.exp(-1.0 / max(1.0, rate * 0.012))
        release = 1.0 - math.exp(-1.0 / max(1.0, rate * 0.065))
        mixed = fast.parody_mix_vocal_pocket(
            back_l,
            back_r,
            vocal_bus_arr if has_vocals else None,
            vocal_env_arr if has_vocals else None,
            has_vocals=has_vocals,
            attack=attack,
            release=release,
            bg_hi=PARODY_BACKING_GAIN,
            bg_lo=PARODY_BACKING_POCKET_GAIN,
            vg=PARODY_VOCAL_GAIN,
            inst_gain=PARODY_INSTRUMENTAL_ONLY_GAIN,
        )
        if mixed is not None:
            pcm48, wav48 = _normalize_and_pack_stereo(mixed[0], mixed[1], rate=rate)
            return pcm48, wav48, has_vocals

    vocal_bus = [0.0] * total_samples
    vocal_env = [0.0] * total_samples
    has_vocals = False

    for phrase, spoken_wav in zip(song.phrases, phrase_wavs, strict=True):
        if not spoken_wav:
            continue
        tuned_wav = render_phrase_vocal_wav(spoken_wav, phrase, spb)
        v_rate, v_samples = _wav_to_mono_floats(tuned_wav)
        if not v_samples:
            continue
        if v_rate != rate:
            v_samples = _resample_linear(v_samples, v_rate, rate)
        # Peak-normalize each vocal phrase gently so loud/quiet TTS lines sit evenly
        v_peak = max((abs(v) for v in v_samples), default=0.0)
        if v_peak < 1e-4:
            continue
        norm_g = 0.78 / v_peak
        off = round(phrase.start_beat * spb * rate)
        end = min(total_samples, off + len(v_samples))
        for idx in range(max(0, off), end):
            val = v_samples[idx - off] * norm_g
            vocal_bus[idx] += val
            if abs(val) > 0.015:
                vocal_env[idx] = 1.0
        has_vocals = True

    # Smooth vocal pocket (~40 ms release) so backing steps back for lyrics
    mix_l = [0.0] * total_samples
    mix_r = [0.0] * total_samples
    if has_vocals:
        attack = 1.0 - math.exp(-1.0 / max(1.0, rate * 0.012))
        release = 1.0 - math.exp(-1.0 / max(1.0, rate * 0.065))
        env = 0.0
        bg_hi = PARODY_BACKING_GAIN
        bg_lo = PARODY_BACKING_POCKET_GAIN
        vg = PARODY_VOCAL_GAIN
        for i in range(total_samples):
            target = vocal_env[i]
            env += (attack if target > env else release) * (target - env)
            bg = bg_hi + (bg_lo - bg_hi) * env
            v = vocal_bus[i] * vg
            mix_l[i] = back_l[i] * bg + v
            mix_r[i] = back_r[i] * bg + v
    else:
        g = PARODY_INSTRUMENTAL_ONLY_GAIN
        for i in range(total_samples):
            mix_l[i] = back_l[i] * g
            mix_r[i] = back_r[i] * g

    pcm48, wav48 = _normalize_and_pack_stereo(mix_l, mix_r, rate=rate)
    return pcm48, wav48, has_vocals


@dataclass(frozen=True)
class RenderedParody:
    song: ParodySong
    pcm48: bytes
    wav48: bytes
    has_vocals: bool
    source: Literal["studio", "synth"] = "synth"
    ogg_bytes: bytes = b""


_RENDER_CACHE: OrderedDict[tuple[str, ...], RenderedParody] = OrderedDict()


def clear_parody_cache() -> None:
    _RENDER_CACHE.clear()


def parody_audio_dir() -> Path:
    raw = os.environ.get("CAPY_PARODY_DIR", DEFAULT_PARODY_AUDIO_DIR).strip()
    return Path(raw or DEFAULT_PARODY_AUDIO_DIR).expanduser()


def parody_audio_path(song_key: str, *, audio_dir: Path | None = None) -> Path:
    base = audio_dir if audio_dir is not None else parody_audio_dir()
    return base / f"{song_key}.ogg"


async def _decode_studio_ogg(
    path: Path,
    *,
    filter_name: str = "",
    encoder: str = "ffmpeg",
) -> tuple[bytes, bytes, bytes]:
    raw_ogg = await asyncio.to_thread(path.read_bytes)
    args = [
        encoder,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-f",
        "s16le",
        "-ar",
        str(kokoro_audio.VOICE_RATE),
        "-ac",
        "2",
        "pipe:1",
    ]
    proc = await asyncio.create_subprocess_exec(
        *args,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(), STUDIO_DECODE_TIMEOUT)
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.communicate()
    if proc.returncode != 0 or not out:
        msg = err.decode("utf-8", errors="replace").strip() or "ffmpeg decode failed"
        raise RuntimeError(f"Failed to decode studio parody {path}: {msg}")
    rem = len(out) % kokoro_audio.VOICE_FRAME_BYTES
    pcm48 = out + b"\x00" * (kokoro_audio.VOICE_FRAME_BYTES - rem) if rem else out
    if filter_name:
        pcm48 = await voice_filters.apply_filter_pcm48_stereo(
            pcm48, filter_name, encoder
        )
        rem_f = len(pcm48) % kokoro_audio.VOICE_FRAME_BYTES
        if rem_f:
            pcm48 += b"\x00" * (kokoro_audio.VOICE_FRAME_BYTES - rem_f)
    wav48 = await asyncio.to_thread(_stereo_pcm48_to_wav, pcm48)
    passthrough_ogg = (
        raw_ogg if (not filter_name and raw_ogg.startswith(b"OggS")) else b""
    )
    return pcm48, wav48, passthrough_ogg


PhraseSynthFn = Callable[[str, Voice], Awaitable[bytes]]


async def render_parody_song(
    song: ParodySong,
    voice: Voice,
    *,
    worker: object | None = None,
    synth_phrase_wav: PhraseSynthFn | None = None,
    filter_name: str = "",
    encoder: str = "ffmpeg",
    audio_dir: Path | None = None,
) -> RenderedParody:
    """Load pre-mastered studio parody audio if installed, else synthesize on key."""
    asset = parody_audio_path(song.key, audio_dir=audio_dir)
    if asset.is_file() and synth_phrase_wav is None:
        try:
            mtime = str(asset.stat().st_mtime_ns)
            studio_key = ("studio", song.key, str(asset), mtime, filter_name)
            cached = _RENDER_CACHE.get(studio_key)
            if cached is not None:
                _RENDER_CACHE.move_to_end(studio_key)
                return cached
            pcm48, wav48, passthrough_ogg = await _decode_studio_ogg(
                asset, filter_name=filter_name, encoder=encoder
            )
            result = RenderedParody(
                song=song,
                pcm48=pcm48,
                wav48=wav48,
                has_vocals=True,
                source="studio",
                ogg_bytes=passthrough_ogg,
            )
            _RENDER_CACHE[studio_key] = result
            while len(_RENDER_CACHE) > PARODY_CACHE_MAX:
                _RENDER_CACHE.popitem(last=False)
            return result
        except Exception:
            log.warning(
                "Studio parody asset %s failed; falling back to synth",
                asset,
                exc_info=True,
            )

    cache_key = ("synth", song.key, voice.name, filter_name)
    cached = _RENDER_CACHE.get(cache_key)
    if cached is not None:
        _RENDER_CACHE.move_to_end(cache_key)
        return cached

    phrase_wavs: list[bytes | None] = []
    if synth_phrase_wav is not None:
        for phrase in song.phrases:
            try:
                phrase_wavs.append(await synth_phrase_wav(phrase.spoken_text, voice))
            except Exception:
                log.warning(
                    "Parody vocal phrase synthesis failed song=%s phrase=%r",
                    song.key,
                    phrase.spoken_text,
                    exc_info=True,
                )
                phrase_wavs.append(None)
    elif worker is not None:
        req_wav = cast(
            Callable[..., Awaitable[dict[str, Any]]] | None,
            getattr(worker, "request_wav", None),
        )
        if req_wav is not None:
            for phrase in song.phrases:
                try:
                    resolved_voice, resolved_lang = resolve_voice_and_lang(
                        phrase.spoken_text, voice
                    )
                    data = await req_wav(
                        phrase.spoken_text,
                        resolved_voice.name,
                        max(0.75, min(1.15, resolved_voice.speed)),
                        lang=resolved_lang,
                    )
                    wav = base64.b64decode(data["wav_base64"], validate=True)
                    phrase_wavs.append(wav)
                except Exception:
                    log.warning(
                        "Parody Kokoro failed song=%s; using instrumental fallback",
                        song.key,
                        exc_info=True,
                    )
                    phrase_wavs = [None] * len(song.phrases)
                    break
        else:
            phrase_wavs = [None] * len(song.phrases)
    else:
        phrase_wavs = [None] * len(song.phrases)

    pcm48, wav48, has_vocals = await asyncio.to_thread(
        mix_parody_tracks, song, phrase_wavs
    )
    if filter_name:
        filtered_wav = await voice_filters.apply_filter_wav(wav48, filter_name, encoder)
        with wave.open(io.BytesIO(filtered_wav), "rb") as wf:
            raw_f = wf.readframes(wf.getnframes())
            ch = wf.getnchannels()
            fr = wf.getframerate()
        if ch == 2 and fr == kokoro_audio.VOICE_RATE:
            rem = len(raw_f) % kokoro_audio.VOICE_FRAME_BYTES
            pcm48 = (
                raw_f + b"\x00" * (kokoro_audio.VOICE_FRAME_BYTES - rem)
                if rem
                else raw_f
            )
            wav48 = filtered_wav
        else:
            pcm48 = kokoro_audio.to_voice_pcm(filtered_wav)
            wav48 = _stereo_pcm48_to_wav(pcm48)

    result = RenderedParody(
        song=song,
        pcm48=pcm48,
        wav48=wav48,
        has_vocals=has_vocals,
    )
    if has_vocals or worker is None:
        _RENDER_CACHE[cache_key] = result
        while len(_RENDER_CACHE) > PARODY_CACHE_MAX:
            _RENDER_CACHE.popitem(last=False)
    return result


def _stereo_pcm48_to_mono_wav(pcm48: bytes) -> bytes:
    """Fold 48 kHz stereo PCM16 down to mono WAV for Discord voice-note waveform."""
    samps = array("h")
    samps.frombytes(pcm48)
    if sys.byteorder != "little":
        samps.byteswap()
    n_pairs = len(samps) // 2
    mono = array("h", ((samps[2 * i] + samps[2 * i + 1]) // 2 for i in range(n_pairs)))
    if sys.byteorder != "little":
        mono.byteswap()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(kokoro_audio.PCM_BYTES)
        wf.setframerate(kokoro_audio.VOICE_RATE)
        wf.writeframes(mono.tobytes())
    return buf.getvalue()


async def encode_parody_clip(
    rendered: RenderedParody,
    *,
    encoder: str = "ffmpeg",
) -> Clip:
    """Encode (or pass through) a 48 kHz stereo parody to a Discord Ogg/Opus clip."""
    mono_wav = await asyncio.to_thread(_stereo_pcm48_to_mono_wav, rendered.pcm48)
    duration, levels = await asyncio.to_thread(kokoro_audio.waveform, mono_wav)
    if rendered.ogg_bytes and rendered.ogg_bytes.startswith(b"OggS"):
        return Clip(rendered.ogg_bytes, duration, levels)
    data = await process_audio(
        rendered.wav48,
        [
            "-ac",
            "2",
            "-ar",
            str(kokoro_audio.VOICE_RATE),
            "-c:a",
            "libopus",
            "-vbr",
            "on",
            "-application",
            "audio",
            "-b:a",
            "96k",
            "-f",
            "ogg",
        ],
        encoder,
    )
    if not data.startswith(b"OggS"):
        msg = "Parody Opus encoding failed"
        raise RuntimeError(msg)
    return Clip(data, duration, levels)


def measure_phrase_pitch_error_cents(
    tuned_wav: bytes,
    phrase: ParodyPhrase,
    sec_per_beat: float,
) -> float:
    """Measure median absolute pitch error in cents modulo octave against ``phrase``.

    Used by automated acoustic tests to verify the rendered vocal sits tightly
    on key relative to the score's target MIDI pitches.
    """
    rate, samples = _wav_to_mono_floats(tuned_wav)
    if not samples:
        return float("inf")
    f0s, hop = autotune.estimate_f0_track(samples, rate)
    _, target_contour, _ = build_phrase_contour(phrase, sec_per_beat)
    errors: list[float] = []
    for idx, hz in enumerate(f0s):
        if hz <= 0.0:
            continue
        t_sec = idx * hop / rate
        c_idx = int(t_sec / CONTOUR_HOP_SEC)
        if not (0 <= c_idx < len(target_contour)):
            continue
        tgt_hz = target_contour[c_idx]
        if tgt_hz <= 0.0:
            continue
        diff_semi = (autotune.hz_to_midi(hz) - autotune.hz_to_midi(tgt_hz)) % 12.0
        if diff_semi > 6.0:
            diff_semi -= 12.0
        errors.append(abs(diff_semi) * 100.0)
    if not errors:
        return float("inf")
    errors.sort()
    return errors[len(errors) // 2]
