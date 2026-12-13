"""On-key Capy parody song scores, accompaniment synthesizer, and vocal renderer.

All 30 built-in children's song parodies are encoded as exact beat-grid MIDI
scores in their target major keys. Each phrase is pitch-locked onto the exact
transposed F0 contour via ``friendbot.autotune.warp_and_pitch_wav``
(integer-octave tessitura fit so pitch classes stay 100% on key), mixed over a
synthesized stereo backing track in the same key and tempo, and
loudness-mastered for Discord 48 kHz stereo VC and Ogg Opus voice notes.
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
_G_MAJOR_PCS = frozenset({7, 9, 11, 0, 2, 4, 6})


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

# ---------------------------------------------------------------------------
# 4. Capyslop Pondpants — G Major (SpongeBob SquarePants Theme / Blow the Man Down)
#    G Major: D4=62, E4=64, F#4=66, G4=67, A4=69, B4=71, C5=72, D5=74
# ---------------------------------------------------------------------------
SPONGEBOB_SONG = ParodySong(
    key="spongebob",
    title="Capyslop Pondpants",
    subtitle="SpongeBob SquarePants Theme parody",
    original_ref="SpongeBob SquarePants Theme Song (Blow the Man Down)",
    aliases=("sponge", "squarepants", "pondpants", "pineapple"),
    key_name="G Major",
    scale_pcs=_G_MAJOR_PCS,
    bpm=118.0,
    total_beats=46.0,
    groove="march",
    chords=(
        # Shanty intro stomp (4 beats): G
        ChordBar(0.0, 4.0, (55, 59, 62), 43, 50),
        # Line 1 + shout (beats 4..14): G -> D7 -> G
        ChordBar(4.0, 4.0, (55, 59, 62), 43, 50),
        ChordBar(8.0, 2.5, (50, 54, 57, 60), 50, 45),
        ChordBar(10.5, 3.5, (55, 59, 62), 43, 50),
        # Line 2 + shout (beats 14..23.5): G -> D7 -> D7
        ChordBar(14.0, 4.0, (55, 59, 62), 43, 50),
        ChordBar(18.0, 5.5, (50, 54, 57, 60), 50, 45),
        # Line 3 + shout (beats 23.5..34): G -> C -> D7 -> G
        ChordBar(23.5, 3.5, (55, 59, 62), 43, 50),
        ChordBar(27.0, 3.0, (50, 54, 57, 60), 50, 45),
        ChordBar(30.0, 4.0, (55, 59, 62), 43, 50),
        # Line 4 + finale shout (beats 34..46): G -> C -> D7 -> G
        ChordBar(34.0, 3.0, (55, 59, 62), 43, 50),
        ChordBar(37.0, 2.0, (48, 52, 55), 48, 43),
        ChordBar(39.0, 1.5, (50, 54, 57, 60), 50, 45),
        ChordBar(40.5, 5.5, (55, 59, 62, 67), 43, 50),
    ),
    phrases=(
        ParodyPhrase(
            start_beat=4.0,
            words=(
                _w("Who", (62, 0.5)),
                _w("soaks", (67, 0.75)),
                _w("in", (69, 0.25)),
                _w("a", (71, 0.5)),
                _w("hot", (67, 0.5)),
                _w("spring", (64, 0.5)),
                _w("right", (67, 0.5)),
                _w("under", (69, 0.5), (66, 0.5)),
                _w("the", (62, 0.5)),
                _w("tree", (67, 1.5)),
            ),
            display_line="Who soaks in a hot spring right under the tree?",
        ),
        ParodyPhrase(
            start_beat=10.5,
            words=(
                _w("Capyslop", (71, 0.5), (69, 0.5), (67, 0.5)),
                _w("Pondpants", (69, 0.75), (67, 1.25)),
            ),
            display_line="Capyslop Pondpants!",
        ),
        ParodyPhrase(
            start_beat=14.0,
            words=(
                _w("Round", (62, 0.5)),
                _w("and", (67, 0.5)),
                _w("brown", (69, 0.5)),
                _w("and", (71, 0.5)),
                _w("sleepy", (69, 0.5), (67, 0.5)),
                _w("is", (66, 0.5)),
                _w("he", (62, 1.5)),
            ),
            display_line="Round and brown and sleepy is he!",
        ),
        ParodyPhrase(
            start_beat=19.5,
            words=(
                _w("Capyslop", (69, 0.5), (67, 0.5), (66, 0.5)),
                _w("Pondpants", (67, 0.75), (62, 1.25)),
            ),
            display_line="Capyslop Pondpants!",
        ),
        ParodyPhrase(
            start_beat=23.5,
            words=(
                _w("If", (62, 0.5)),
                _w("cozy", (67, 0.5), (69, 0.5)),
                _w("pond", (71, 0.5)),
                _w("nonsense", (71, 0.5), (69, 0.5)),
                _w("be", (67, 0.5)),
                _w("something", (69, 0.5), (66, 0.5)),
                _w("you", (62, 0.5)),
                _w("wish", (67, 1.5)),
            ),
            display_line="If cozy pond nonsense be something you wish!",
        ),
        ParodyPhrase(
            start_beat=30.0,
            words=(
                _w("Capyslop", (71, 0.5), (69, 0.5), (67, 0.5)),
                _w("Pondpants", (69, 0.75), (67, 1.25)),
            ),
            display_line="Capyslop Pondpants!",
        ),
        ParodyPhrase(
            start_beat=34.0,
            words=(
                _w("Then", (62, 0.5)),
                _w("hop", (67, 0.5)),
                _w("in", (69, 0.5)),
                _w("the", (71, 0.5)),
                _w("voice", (72, 0.5)),
                _w("chat", (71, 0.5)),
                _w("and", (69, 0.5)),
                _w("flop", (67, 0.5)),
                _w("like", (66, 0.5)),
                _w("a", (69, 0.5)),
                _w("fish", (67, 1.5)),
            ),
            display_line="Then hop in the voice chat and flop like a fish!",
        ),
        ParodyPhrase(
            start_beat=40.5,
            words=(
                _w("Capyslop", (71, 0.5), (69, 0.5), (67, 0.5)),
                _w("Pondpants", (74, 0.75), (67, 1.25)),
            ),
            display_line="Capyslop Pondpants!",
        ),
    ),
    hype_cta="Aye-aye, Grandpa — drop anchor in VC with Capyslop Pondpants!",
    emoji="🧽",
    studio_lyrics=(
        "Are ya ready, chat?! (Aye-aye, Grandpa!) "
        "I can't hear you! (AYE-AYE, GRANDPA!)",
        "Who soaks in a hot spring right under the tree? CAPYSLOP PONDPANTS!",
        "Round and brown and sleepy is he! CAPYSLOP PONDPANTS!",
        "If cozy pond nonsense be something you wish — "
        "hop in the voice chat and flop like a fish!",
        "Capyslop Pondpants! Capyslop Pondpants! Capyslop... PONDPANTS!",
    ),
)

# ---------------------------------------------------------------------------
# 5. Capy Shark — G Major (Baby Shark parody)
#    G Major: D4=62, E4=64, F#4=66, G4=67
# ---------------------------------------------------------------------------
BABYSHARK_SONG = ParodySong(
    key="babyshark",
    title="Capy Shark",
    subtitle="Baby Shark parody",
    original_ref="Baby Shark (Campfire / Pinkfong tune)",
    aliases=("shark", "doodoo", "capyshark", "baby-shark"),
    key_name="G Major",
    scale_pcs=_G_MAJOR_PCS,
    bpm=116.0,
    total_beats=38.0,
    groove="pop",
    chords=(
        # Intro bounce (4 beats): G
        ChordBar(0.0, 4.0, (55, 59, 62), 43, 50),
        # Verse 1 (beats 4..12): G -> C
        ChordBar(4.0, 4.0, (55, 59, 62), 43, 50),
        ChordBar(8.0, 4.0, (48, 52, 55), 48, 43),
        # Verse 2 (beats 12..20): Em -> D
        ChordBar(12.0, 4.0, (52, 55, 59), 40, 47),
        ChordBar(16.0, 4.0, (50, 54, 57), 50, 45),
        # Verse 3 (beats 20..28): G -> C
        ChordBar(20.0, 4.0, (55, 59, 62), 43, 50),
        ChordBar(24.0, 4.0, (48, 52, 55), 48, 43),
        # Finale (beats 28..38): Em -> D -> G
        ChordBar(28.0, 3.0, (52, 55, 59), 40, 47),
        ChordBar(31.0, 3.0, (50, 54, 57), 50, 45),
        ChordBar(34.0, 4.0, (55, 59, 62, 67), 43, 50),
    ),
    phrases=(
        ParodyPhrase(
            start_beat=4.0,
            words=(
                _w("Pebble", (62, 0.5), (64, 0.5)),
                _w("Capy", (67, 0.5), (67, 0.5)),
                _w("doo", (67, 0.5)),
                _w("doo", (67, 0.5)),
                _w("doo", (67, 0.5)),
                _w("doo", (67, 0.5)),
                _w("doo", (67, 0.5)),
                _w("doo", (67, 1.5)),
            ),
            display_line="Pebble Capy, doo-doo, doo-doo, doo-doo!",
        ),
        ParodyPhrase(
            start_beat=12.0,
            words=(
                _w("Mabel", (62, 0.5), (64, 0.5)),
                _w("Capy", (67, 0.5), (67, 0.5)),
                _w("doo", (67, 0.5)),
                _w("doo", (67, 0.5)),
                _w("doo", (67, 0.5)),
                _w("doo", (67, 0.5)),
                _w("doo", (67, 0.5)),
                _w("doo", (67, 1.5)),
            ),
            display_line="Mabel Capy, doo-doo, doo-doo, doo-doo!",
        ),
        ParodyPhrase(
            start_beat=20.0,
            words=(
                _w("Grandpa", (62, 0.5), (64, 0.5)),
                _w("Capy", (67, 0.5), (67, 0.5)),
                _w("doo", (67, 0.5)),
                _w("doo", (67, 0.5)),
                _w("doo", (67, 0.5)),
                _w("doo", (67, 0.5)),
                _w("doo", (67, 0.5)),
                _w("doo", (67, 1.5)),
            ),
            display_line="Grandpa Capy, doo-doo, doo-doo, doo-doo!",
        ),
        ParodyPhrase(
            start_beat=28.0,
            words=(
                _w("Capyslop", (62, 0.5), (64, 0.5), (67, 0.5)),
                _w("in", (67, 0.5)),
                _w("voice", (67, 0.5)),
                _w("chat", (67, 0.5)),
                _w("boop", (67, 0.5)),
                _w("that", (67, 0.5)),
                _w("nose", (66, 0.5)),
                _w("now", (67, 1.5)),
            ),
            display_line="Capyslop in voice chat, boop that nose now!",
        ),
    ),
    hype_cta="Doo-doo doo-doo — swim into VC with the Capy family!",
    emoji="🦈",
    studio_lyrics=(
        "Pebble Capy, doo-doo, doo-doo, doo-doo! (Eep, eep!)",
        "Mabel Capy, doo-doo, doo-doo, doo-doo! • "
        "Pip the Maker, doo-doo, doo-doo, doo-doo!",
        "Karen Inspector, doo-doo, doo-doo, doo-doo! • "
        "Grandpa Capy, doo-doo, doo-doo, doo-doo!",
        "Let's go soak! Boop the nose! Capyslop in voice chat — that's the end!",
    ),
)

# ---------------------------------------------------------------------------
# 6. The Capys in the Pond — F Major (The Wheels on the Bus parody)
#    F Major: C4=60, D4=62, E4=64, F4=65, G4=67, A4=69, Bb4=70, C5=72
# ---------------------------------------------------------------------------
WHEELS_SONG = ParodySong(
    key="wheels",
    title="The Capys in the Pond",
    subtitle="The Wheels on the Bus parody",
    original_ref="The Wheels on the Bus",
    aliases=("bus", "wheelsonthebus", "pond-bus"),
    key_name="F Major",
    scale_pcs=_F_MAJOR_PCS,
    bpm=112.0,
    total_beats=38.0,
    groove="march",
    chords=(
        # Intro (4 beats): F
        ChordBar(0.0, 4.0, (53, 57, 60), 41, 48),
        # Phrase 1 (beats 4..12): F -> C7
        ChordBar(4.0, 6.0, (53, 57, 60), 41, 48),
        ChordBar(10.0, 2.0, (48, 52, 55, 58), 36, 43),
        # Phrase 2 (beats 12..20): C7 -> F
        ChordBar(12.0, 4.0, (48, 52, 55, 58), 36, 43),
        ChordBar(16.0, 4.0, (53, 57, 60), 41, 48),
        # Phrase 3 (beats 20..28): F -> C7
        ChordBar(20.0, 6.0, (53, 57, 60), 41, 48),
        ChordBar(26.0, 2.0, (48, 52, 55, 58), 36, 43),
        # Phrase 4 + resolve (beats 28..38): C7 -> F
        ChordBar(28.0, 4.0, (48, 52, 55, 58), 36, 43),
        ChordBar(32.0, 6.0, (53, 57, 60, 65), 41, 48),
    ),
    phrases=(
        ParodyPhrase(
            start_beat=4.0,
            words=(
                _w("The", (60, 0.5)),
                _w("capys", (65, 0.5), (65, 0.5)),
                _w("in", (65, 0.5)),
                _w("the", (69, 0.5)),
                _w("pond", (72, 0.5)),
                _w("go", (69, 0.5)),
                _w("splash", (65, 1.0)),
                _w("splash", (67, 1.0)),
                _w("splash", (64, 1.5)),
            ),
            display_line="The capys in the pond go splash, splash, splash,",
        ),
        ParodyPhrase(
            start_beat=12.0,
            words=(
                _w("Splash", (67, 1.0)),
                _w("splash", (64, 1.0)),
                _w("splash", (60, 1.0)),
                _w("splash", (69, 1.0)),
                _w("splash", (67, 1.0)),
                _w("splash", (65, 1.0)),
            ),
            display_line="Splash, splash, splash! Splash, splash, splash!",
        ),
        ParodyPhrase(
            start_beat=20.0,
            words=(
                _w("The", (60, 0.5)),
                _w("orange", (65, 0.5), (65, 0.5)),
                _w("on", (65, 0.5)),
                _w("his", (69, 0.5)),
                _w("head", (72, 0.5)),
                _w("goes", (69, 0.5)),
                _w("bob", (65, 1.0)),
                _w("bob", (67, 1.0)),
                _w("bob", (64, 1.5)),
            ),
            display_line="The orange on his head goes bob, bob, bob,",
        ),
        ParodyPhrase(
            start_beat=28.0,
            words=(
                _w("All", (67, 1.0)),
                _w("through", (64, 1.0)),
                _w("the", (60, 1.0)),
                _w("voice", (69, 1.0)),
                _w("chat", (65, 2.0)),
            ),
            display_line="All through the voice chat!",
        ),
    ),
    hype_cta="Splash, splash, splash — climb aboard the Capyslop pond bus!",
    emoji="🚌",
    studio_lyrics=(
        "The capys in the pond go splash, splash, splash — all through the voice chat!",
        "The orange on his head goes bob, bob, bob — never gonna drop!",
        "Pip's brass gears go clank, clank, clank • "
        "Pebble's tiny paws go eep, eep, eep!",
        "Karen with her clipboard goes check, check, check • "
        "Grandpa in the tub goes zzz, zzz, zzz!",
    ),
)

# ---------------------------------------------------------------------------
# 7. Pip the Capy — C Major (Bob the Builder Theme Song parody)
#    C Major: C4=60, D4=62, E4=64, F4=65, G4=67, A4=69, B4=71
# ---------------------------------------------------------------------------
BOB_SONG = ParodySong(
    key="bob",
    title="Pip the Capy",
    subtitle="Bob the Builder Theme parody",
    original_ref="Bob the Builder — Can We Fix It?",
    aliases=("builder", "pip", "canwefixit", "bobthebuilder"),
    key_name="C Major",
    scale_pcs=_C_MAJOR_PCS,
    bpm=128.0,
    total_beats=40.0,
    groove="pop",
    chords=(
        # Intro brass stomp (4 beats): C
        ChordBar(0.0, 4.0, (48, 52, 55), 36, 43),
        # Call 1 (beats 4..10): C -> F -> G7
        ChordBar(4.0, 2.0, (48, 52, 55), 36, 43),
        ChordBar(6.0, 2.0, (53, 57, 60), 41, 48),
        ChordBar(8.0, 2.0, (47, 50, 53, 55), 43, 38),
        # Response 1 (beats 10..16): C -> G7 -> C
        ChordBar(10.0, 2.0, (48, 52, 55), 36, 43),
        ChordBar(12.0, 2.0, (47, 50, 53, 55), 43, 38),
        ChordBar(14.0, 2.0, (48, 52, 55), 36, 43),
        # Roll call (beats 16..24): F -> C -> G7
        ChordBar(16.0, 4.0, (53, 57, 60), 41, 48),
        ChordBar(20.0, 4.0, (47, 50, 53, 55), 43, 38),
        # Bridge (beats 24..32): C -> F -> G7 -> C
        ChordBar(24.0, 4.0, (48, 52, 55), 36, 43),
        ChordBar(28.0, 4.0, (53, 57, 60), 41, 48),
        # Outro cheer (beats 32..40): G7 -> C
        ChordBar(32.0, 4.0, (47, 50, 53, 55), 43, 38),
        ChordBar(36.0, 4.0, (48, 52, 55, 60), 36, 43),
    ),
    phrases=(
        ParodyPhrase(
            start_beat=4.0,
            words=(
                _w("Pip", (67, 0.5)),
                _w("the", (64, 0.5)),
                _w("Capy", (60, 0.75), (62, 0.75)),
                _w("can", (64, 0.5)),
                _w("we", (65, 0.5)),
                _w("build", (67, 0.75)),
                _w("it", (64, 1.25)),
            ),
            display_line="Pip the Capy — can we build it?",
        ),
        ParodyPhrase(
            start_beat=10.0,
            words=(
                _w("Pip", (67, 0.5)),
                _w("the", (64, 0.5)),
                _w("Capy", (60, 0.75), (62, 0.75)),
                _w("yes", (64, 0.5)),
                _w("we", (62, 0.5)),
                _w("can", (60, 1.5)),
            ),
            display_line="Pip the Capy — yes we can!",
        ),
        ParodyPhrase(
            start_beat=16.0,
            words=(
                _w("Grandpa", (65, 0.5), (67, 0.5)),
                _w("Mabel", (69, 0.5), (67, 0.5)),
                _w("Pebble", (65, 0.5), (64, 0.5)),
                _w("Karen", (62, 0.5), (64, 0.5)),
                _w("too", (67, 2.0)),
            ),
            display_line="Grandpa, Mabel, Pebble, Karen too!",
        ),
        ParodyPhrase(
            start_beat=24.0,
            words=(
                _w("Hop", (64, 0.5)),
                _w("in", (65, 0.5)),
                _w("voice", (67, 0.5)),
                _w("chat", (69, 0.5)),
                _w("with", (67, 0.5)),
                _w("the", (65, 0.5)),
                _w("capy", (64, 0.5), (62, 0.5)),
                _w("crew", (60, 2.0)),
            ),
            display_line="Hop in voice chat with the capy crew!",
        ),
        ParodyPhrase(
            start_beat=32.0,
            words=(
                _w("Capyslop", (67, 0.5), (69, 0.5), (67, 0.5)),
                _w("crew", (64, 1.0)),
                _w("yes", (62, 0.5)),
                _w("we", (64, 0.5)),
                _w("can", (60, 2.0)),
            ),
            display_line="Capyslop crew — yes we can!",
        ),
    ),
    hype_cta="Can we build a cozier pond? Yes we can — hop in VC!",
    emoji="🔧",
    studio_lyrics=(
        "Pip the Capy! Can we build it? Pip the Capy! YES WE CAN!",
        "Grandpa, Mabel, Pebble, Karen too — building hot tubs with the Capyslop crew!",
        "Brass goggles gleaming and a soggy sketch pad, "
        "tinkering contraptions till the pond's super rad!",
        "Pip the Capy! Can we fix it? Pip the Capy! YES WE CAN!",
    ),
)

# ---------------------------------------------------------------------------
# 8. Old Capyslop Had a Pond — G Major (Old MacDonald Had a Farm parody)
#    G Major: D4=62, E4=64, F#4=66, G4=67, A4=69, B4=71
# ---------------------------------------------------------------------------
OLDMACDONALD_SONG = ParodySong(
    key="oldmacdonald",
    title="Old Capyslop Had a Pond",
    subtitle="Old MacDonald Had a Farm parody",
    original_ref="Old MacDonald Had a Farm",
    aliases=("macdonald", "farm", "eieio", "old-macdonald"),
    key_name="G Major",
    scale_pcs=_G_MAJOR_PCS,
    bpm=116.0,
    total_beats=38.0,
    groove="march",
    chords=(
        # Intro banjo stomp (4 beats): G
        ChordBar(0.0, 4.0, (55, 59, 62), 43, 50),
        # Phrase 1 (beats 4..12): G -> C -> G -> D7 -> G
        ChordBar(4.0, 2.0, (55, 59, 62), 43, 50),
        ChordBar(6.0, 2.0, (48, 52, 55), 48, 43),
        ChordBar(8.0, 2.0, (50, 54, 57, 60), 50, 45),
        ChordBar(10.0, 2.0, (55, 59, 62), 43, 50),
        # Phrase 2 (beats 12..20): G -> C -> D7 -> G
        ChordBar(12.0, 2.0, (55, 59, 62), 43, 50),
        ChordBar(14.0, 2.0, (48, 52, 55), 48, 43),
        ChordBar(16.0, 2.0, (50, 54, 57, 60), 50, 45),
        ChordBar(18.0, 2.0, (55, 59, 62), 43, 50),
        # Phrase 3 (beats 20..28): G
        ChordBar(20.0, 8.0, (55, 59, 62), 43, 50),
        # Phrase 4 + resolve (beats 28..38): G -> C -> D7 -> G
        ChordBar(28.0, 2.0, (55, 59, 62), 43, 50),
        ChordBar(30.0, 2.0, (48, 52, 55), 48, 43),
        ChordBar(32.0, 2.0, (50, 54, 57, 60), 50, 45),
        ChordBar(34.0, 4.0, (55, 59, 62, 67), 43, 50),
    ),
    phrases=(
        ParodyPhrase(
            start_beat=4.0,
            words=(
                _w("Old", (67, 0.5)),
                _w("Capyslop", (67, 0.5), (67, 0.5), (62, 0.5)),
                _w("had", (64, 0.5)),
                _w("a", (64, 0.5)),
                _w("pond", (62, 1.0)),
                _w("E", (71, 0.5)),
                _w("I", (71, 0.5)),
                _w("E", (69, 0.5)),
                _w("I", (69, 0.5)),
                _w("O", (67, 1.5)),
            ),
            display_line="Old Capyslop had a pond, E-I-E-I-O!",
        ),
        ParodyPhrase(
            start_beat=12.0,
            words=(
                _w("And", (62, 0.5)),
                _w("in", (67, 0.5)),
                _w("that", (67, 0.5)),
                _w("pond", (67, 0.5)),
                _w("he", (62, 0.5)),
                _w("had", (64, 0.5)),
                _w("some", (64, 0.5)),
                _w("slop", (62, 1.0)),
                _w("E", (71, 0.5)),
                _w("I", (71, 0.5)),
                _w("E", (69, 0.5)),
                _w("I", (69, 0.5)),
                _w("O", (67, 1.0)),
            ),
            display_line="And in that pond he had some slop, E-I-E-I-O!",
        ),
        ParodyPhrase(
            start_beat=20.0,
            words=(
                _w("With", (62, 0.5)),
                _w("a", (62, 0.5)),
                _w("boop", (67, 0.5)),
                _w("boop", (67, 0.5)),
                _w("here", (67, 1.0)),
                _w("and", (62, 0.5)),
                _w("a", (62, 0.5)),
                _w("splash", (67, 0.5)),
                _w("splash", (67, 0.5)),
                _w("there", (67, 1.0)),
            ),
            display_line="With a boop-boop here and a splash-splash there!",
        ),
        ParodyPhrase(
            start_beat=28.0,
            words=(
                _w("Old", (67, 0.5)),
                _w("Capyslop", (67, 0.5), (67, 0.5), (62, 0.5)),
                _w("had", (64, 0.5)),
                _w("a", (64, 0.5)),
                _w("pond", (62, 1.0)),
                _w("E", (71, 0.5)),
                _w("I", (71, 0.5)),
                _w("E", (69, 0.5)),
                _w("I", (69, 0.5)),
                _w("O", (67, 1.5)),
            ),
            display_line="Old Capyslop had a pond, E-I-E-I-O!",
        ),
    ),
    hype_cta="E-I-E-I-O — come visit Old Capyslop's pond in VC!",
    emoji="🌾",
    studio_lyrics=(
        "Old Capyslop had a pond, E-I-E-I-O! "
        "And in that pond he had some slop, E-I-E-I-O!",
        "With a boop-boop here and a splash-splash there, "
        "here a boop, there a splash, orange in the air!",
        "And in that pond he had a Pebble (eep-eep!), "
        "a Pip (clank-clank!), and Karen (hmph-hmph!)",
        "Old Capyslop had a pond, E-I-E-I-O — hop in voice and say hello!",
    ),
)

# ---------------------------------------------------------------------------
# 9. 104 Days of Capy Vacation — D Major (Phineas and Ferb Theme parody)
#    D Major: D4=62, E4=64, F#4=66, G4=67, A4=69, B4=71, C#5=73, D5=74
# ---------------------------------------------------------------------------
PHINEAS_SONG = ParodySong(
    key="phineas",
    title="104 Days of Capy Vacation",
    subtitle="Phineas and Ferb Theme parody",
    original_ref="Phineas and Ferb — Today Is Gonna Be a Great Day",
    aliases=("ferb", "summer", "104days", "vacation"),
    key_name="D Major",
    scale_pcs=_D_MAJOR_PCS,
    bpm=156.0,
    total_beats=48.0,
    groove="pop",
    chords=(
        # Driving pop-punk intro (4 beats): D
        ChordBar(0.0, 4.0, (50, 54, 57), 38, 45),
        # Line 1 (beats 4..14): D -> G -> A
        ChordBar(4.0, 4.0, (50, 54, 57), 38, 45),
        ChordBar(8.0, 3.0, (55, 59, 62), 43, 38),
        ChordBar(11.0, 3.0, (45, 49, 52, 55), 33, 40),
        # Line 2 (beats 14..24): D -> Bm -> G -> A
        ChordBar(14.0, 4.0, (50, 54, 57), 38, 45),
        ChordBar(18.0, 3.0, (47, 50, 54), 35, 42),
        ChordBar(21.0, 3.0, (55, 59, 62), 43, 38),
        # Line 3 ("Like maybe!"): D -> G -> A
        ChordBar(24.0, 4.0, (45, 49, 52, 55), 33, 40),
        ChordBar(28.0, 4.0, (50, 54, 57), 38, 45),
        ChordBar(32.0, 4.0, (55, 59, 62), 43, 38),
        # Finale (beats 36..48): A -> G -> D
        ChordBar(36.0, 4.0, (45, 49, 52, 55), 33, 40),
        ChordBar(40.0, 4.0, (55, 59, 62), 43, 38),
        ChordBar(44.0, 4.0, (50, 54, 57, 62), 38, 45),
    ),
    phrases=(
        ParodyPhrase(
            start_beat=4.0,
            words=(
                _w("There's", (62, 0.5)),
                _w("a", (64, 0.5)),
                _w("hundred", (66, 0.5), (67, 0.5)),
                _w("and", (69, 0.5)),
                _w("four", (69, 0.5)),
                _w("days", (71, 0.5)),
                _w("of", (69, 0.5)),
                _w("capy", (67, 0.5), (66, 0.5)),
                _w("vacation", (64, 0.5), (66, 0.5), (62, 1.5)),
            ),
            display_line="There's a hundred and four days of capy vacation,",
        ),
        ParodyPhrase(
            start_beat=14.0,
            words=(
                _w("And", (62, 0.5)),
                _w("work", (66, 0.5)),
                _w("comes", (67, 0.5)),
                _w("along", (69, 0.5), (71, 0.5)),
                _w("just", (69, 0.5)),
                _w("to", (67, 0.5)),
                _w("end", (66, 0.75)),
                _w("it", (64, 1.25)),
            ),
            display_line="And work comes along just to end it,",
        ),
        ParodyPhrase(
            start_beat=24.0,
            words=(
                _w("Like", (69, 0.75)),
                _w("maybe", (71, 0.75), (74, 1.5)),
                _w("building", (71, 0.5), (69, 0.5)),
                _w("a", (67, 0.5)),
                _w("hot", (66, 0.5)),
                _w("tub", (67, 1.0)),
                _w("or", (64, 0.5)),
                _w("booping", (66, 0.5), (67, 0.5)),
                _w("a", (69, 0.5)),
                _w("nose", (66, 1.5)),
            ),
            display_line="Like maybe building a hot tub or booping a nose!",
        ),
        ParodyPhrase(
            start_beat=36.0,
            words=(
                _w("Stick", (64, 0.5)),
                _w("with", (66, 0.5)),
                _w("Capyslop", (67, 0.5), (69, 0.5), (71, 0.5)),
                _w("we're", (69, 0.5)),
                _w("gonna", (67, 0.5), (66, 0.5)),
                _w("soak", (64, 0.5)),
                _w("it", (66, 0.5)),
                _w("all", (62, 2.0)),
            ),
            display_line="Stick with Capyslop, we're gonna soak it all!",
        ),
    ),
    hype_cta="Karen, Pip and Capyslop are making a title sequence — hop in VC!",
    emoji="🚀",
    studio_lyrics=(
        "There's a hundred and four days of capy vacation, "
        "and chores come along just to end it!",
        "Like maybe building a hot tub, or juggling an orange, "
        "or climbing up Grandpa's big chair!",
        "Finding a pebble that doesn't exist, or giving a melon a glare!",
        "So stick with us 'cause Pip and Capyslop are gonna soak it all! (GRANDPA!)",
    ),
)

# ---------------------------------------------------------------------------
# 10. Gotta Boop 'Em All — C Major (Pokemon Theme Song parody)
#     C Major: C4=60, D4=62, E4=64, F4=65, G4=67, A4=69, B4=71, C5=72
# ---------------------------------------------------------------------------
POKEMON_SONG = ParodySong(
    key="pokemon",
    title="Gotta Boop 'Em All",
    subtitle="Pokémon Theme Song parody",
    original_ref="Pokémon Theme (Gotta Catch 'Em All)",
    aliases=("poke", "boopemall", "gottacatch", "pikachu"),
    key_name="C Major",
    scale_pcs=_C_MAJOR_PCS,
    bpm=144.0,
    total_beats=44.0,
    groove="pop",
    chords=(
        # Anthem rock intro (4 beats): Am
        ChordBar(0.0, 4.0, (45, 48, 52), 33, 40),
        # Verse 1 (beats 4..14): Am -> G -> F -> G
        ChordBar(4.0, 4.0, (45, 48, 52), 33, 40),
        ChordBar(8.0, 3.0, (47, 50, 55), 43, 38),
        ChordBar(11.0, 3.0, (53, 57, 60), 41, 48),
        # Pre-chorus (beats 14..24): F -> G -> Am -> G
        ChordBar(14.0, 4.0, (53, 57, 60), 41, 48),
        ChordBar(18.0, 3.0, (47, 50, 55), 43, 38),
        ChordBar(21.0, 3.0, (45, 48, 52), 33, 40),
        # Chorus (beats 24..34): C -> G -> Am -> F
        ChordBar(24.0, 4.0, (48, 52, 55), 36, 43),
        ChordBar(28.0, 3.0, (47, 50, 55), 43, 38),
        ChordBar(31.0, 3.0, (53, 57, 60), 41, 48),
        # Finale (beats 34..44): F -> G -> C
        ChordBar(34.0, 3.0, (53, 57, 60), 41, 48),
        ChordBar(37.0, 3.0, (47, 50, 55), 43, 38),
        ChordBar(40.0, 4.0, (48, 52, 55, 60), 36, 43),
    ),
    phrases=(
        ParodyPhrase(
            start_beat=4.0,
            words=(
                _w("I", (64, 0.5)),
                _w("wanna", (64, 0.5), (64, 0.5)),
                _w("be", (64, 0.5)),
                _w("the", (64, 0.5)),
                _w("very", (62, 0.5), (60, 0.5)),
                _w("chill", (64, 1.5)),
                _w("like", (60, 0.5)),
                _w("no", (62, 0.5)),
                _w("pig", (64, 0.5)),
                _w("ever", (65, 0.5), (64, 0.5)),
                _w("was", (62, 1.5)),
            ),
            display_line="I wanna be the very chill, like no pig ever was,",
        ),
        ParodyPhrase(
            start_beat=14.0,
            words=(
                _w("To", (65, 0.5)),
                _w("boop", (67, 0.5)),
                _w("them", (69, 0.5)),
                _w("is", (67, 0.5)),
                _w("my", (65, 0.5)),
                _w("real", (64, 0.75)),
                _w("test", (62, 1.25)),
                _w("to", (64, 0.5)),
                _w("soak", (65, 0.5)),
                _w("them", (67, 0.5)),
                _w("is", (64, 0.5)),
                _w("my", (62, 0.5)),
                _w("cause", (60, 1.5)),
            ),
            display_line="To boop them is my real test, to soak them is my cause!",
        ),
        ParodyPhrase(
            start_beat=24.0,
            words=(
                _w("Capyslop", (67, 0.75), (69, 0.75), (72, 1.5)),
                _w("gotta", (69, 0.5), (67, 0.5)),
                _w("boop", (64, 0.5)),
                _w("em", (65, 0.5)),
                _w("all", (67, 2.0)),
            ),
            display_line="Capyslop! Gotta boop 'em all!",
        ),
        ParodyPhrase(
            start_beat=34.0,
            words=(
                _w("It's", (65, 0.5)),
                _w("you", (67, 0.5)),
                _w("and", (69, 0.5)),
                _w("me", (67, 1.0)),
                _w("in", (65, 0.5)),
                _w("the", (64, 0.5)),
                _w("pond", (62, 0.5)),
                _w("with", (64, 0.5)),
                _w("Capyslop", (67, 0.5), (69, 0.5), (72, 2.0)),
            ),
            display_line="It's you and me in the pond with Capyslop!",
        ),
    ),
    hype_cta="I choose you, Capyslop — jump in VC and boop 'em all!",
    emoji="⚡",
    studio_lyrics=(
        "I wanna be the very chill, like no pig ever was — "
        "to boop them is my real test, to soak them is my cause!",
        "I will wander through the pond, searching far and wide — "
        "every orange on my head, the warmth that is inside!",
        "CAPYSLOP! Gotta boop 'em all! It's you and me, in the voice chat destiny!",
        "CAPYSLOP! Oh, you're my best friend in a warm spring we defend — "
        "gotta boop 'em all!",
    ),
)

# ---------------------------------------------------------------------------
# 11. Capy the Explorer — G Major (Dora the Explorer Theme parody)
#     G Major: D4=62, E4=64, F#4=66, G4=67, A4=69, B4=71, C5=72, D5=74
# ---------------------------------------------------------------------------
DORA_SONG = ParodySong(
    key="dora",
    title="Capy the Explorer",
    subtitle="Dora the Explorer Theme parody",
    original_ref="Dora the Explorer Theme Song",
    aliases=("explorer", "backpack", "swiper", "doratheexplorer"),
    key_name="G Major",
    scale_pcs=_G_MAJOR_PCS,
    bpm=124.0,
    total_beats=40.0,
    groove="pop",
    chords=(
        # Latin-pop percussion intro (4 beats): G
        ChordBar(0.0, 4.0, (55, 59, 62), 43, 50),
        # Chant 1 (beats 4..12): G -> C -> D
        ChordBar(4.0, 4.0, (55, 59, 62), 43, 50),
        ChordBar(8.0, 2.0, (48, 52, 55), 48, 43),
        ChordBar(10.0, 2.0, (50, 54, 57), 50, 45),
        # Title hook (beats 12..20): G -> C -> D -> G
        ChordBar(12.0, 2.0, (55, 59, 62), 43, 50),
        ChordBar(14.0, 2.0, (48, 52, 55), 48, 43),
        ChordBar(16.0, 2.0, (50, 54, 57), 50, 45),
        ChordBar(18.0, 2.0, (55, 59, 62), 43, 50),
        # Crew line (beats 20..30): C -> G -> D
        ChordBar(20.0, 4.0, (48, 52, 55), 48, 43),
        ChordBar(24.0, 3.0, (55, 59, 62), 43, 50),
        ChordBar(27.0, 3.0, (50, 54, 57), 50, 45),
        # Outro cheer (beats 30..40): C -> D -> G
        ChordBar(30.0, 3.0, (48, 52, 55), 48, 43),
        ChordBar(33.0, 3.0, (50, 54, 57), 50, 45),
        ChordBar(36.0, 4.0, (55, 59, 62, 67), 43, 50),
    ),
    phrases=(
        ParodyPhrase(
            start_beat=4.0,
            words=(
                _w("Ca", (67, 0.5)),
                _w("Ca", (67, 0.5)),
                _w("Ca", (69, 0.5)),
                _w("Ca", (71, 0.5)),
                _w("Capyslop", (74, 0.5), (71, 0.5), (67, 1.5)),
                _w("Ca", (67, 0.5)),
                _w("Ca", (69, 0.5)),
                _w("Capyslop", (71, 0.5), (69, 0.5), (67, 1.0)),
            ),
            display_line="Ca-Ca-Ca-Ca-Capyslop! Ca-Ca-Capyslop!",
        ),
        ParodyPhrase(
            start_beat=12.0,
            words=(
                _w("Capy", (71, 0.75), (69, 0.75)),
                _w("Capy", (67, 0.75), (64, 0.75)),
                _w("Capy", (67, 0.5), (69, 0.5)),
                _w("the", (71, 0.5)),
                _w("Explorer", (72, 0.5), (71, 0.5), (67, 1.5)),
            ),
            display_line="Capy! Capy! Capy the Explorer!",
        ),
        ParodyPhrase(
            start_beat=20.0,
            words=(
                _w("Mabel's", (64, 0.5), (67, 0.5)),
                _w("satchel", (69, 0.5), (67, 0.5)),
                _w("packed", (71, 0.5)),
                _w("with", (69, 0.5)),
                _w("melons", (67, 0.5), (64, 0.5)),
                _w("come", (67, 0.5)),
                _w("on", (69, 0.5)),
                _w("vamanos", (71, 0.5), (69, 0.5), (66, 1.5)),
            ),
            display_line="Mabel's satchel packed with melons — come on, vamanos!",
        ),
        ParodyPhrase(
            start_beat=30.0,
            words=(
                _w("Everybody", (67, 0.5), (69, 0.5), (71, 0.5), (69, 0.5)),
                _w("let's", (67, 0.5)),
                _w("go", (69, 1.0)),
                _w("in", (66, 0.5)),
                _w("the", (67, 0.5)),
                _w("pond", (71, 0.5)),
                _w("with", (69, 0.5)),
                _w("Capyslop", (67, 0.5), (69, 0.5), (67, 1.5)),
            ),
            display_line="Everybody let's go in the pond with Capyslop!",
        ),
    ),
    hype_cta="Come on, vamanos — grab Mabel's satchel and hop in VC!",
    emoji="🎒",
    studio_lyrics=(
        "Ca-Ca-Ca-Ca-Capyslop! Capy! Capy! Capy the Explorer!",
        "Mabel's satchel packed with melons, Pip's got gadgets, "
        "Pebble's ready — come on, vamanos!",
        "Everybody let's go! Come on let's get to it, I know that we can soak it!",
        "Where are we going? (THE HOT SPRING!) Say it louder! (CAPYSLOP!)",
    ),
)

# ---------------------------------------------------------------------------
# 12. Let It Soak — F Major (Frozen "Let It Go" parody)
#     F Major: C4=60, D4=62, E4=64, F4=65, G4=67, A4=69, Bb4=70, C5=72
# ---------------------------------------------------------------------------
LETITGO_SONG = ParodySong(
    key="letitgo",
    title="Let It Soak",
    subtitle='Frozen "Let It Go" parody',
    original_ref='Frozen — "Let It Go"',
    aliases=("frozen", "elsa", "letitsoak", "let-it-go"),
    key_name="F Major",
    scale_pcs=_F_MAJOR_PCS,
    bpm=132.0,
    total_beats=44.0,
    groove="sway",
    chords=(
        # Sparkling piano intro (4 beats): F
        ChordBar(0.0, 4.0, (53, 57, 60), 41, 48),
        # Chorus 1 (beats 4..14): F -> C -> Dm -> Bb
        ChordBar(4.0, 4.0, (53, 57, 60), 41, 48),
        ChordBar(8.0, 3.0, (48, 52, 55), 36, 43),
        ChordBar(11.0, 3.0, (50, 53, 57), 38, 45),
        # Chorus 2 (beats 14..24): Bb -> F -> C
        ChordBar(14.0, 4.0, (46, 50, 53), 34, 41),
        ChordBar(18.0, 3.0, (53, 57, 60), 41, 48),
        ChordBar(21.0, 3.0, (48, 52, 55), 36, 43),
        # Soaring line (beats 24..34): Dm -> Bb -> C
        ChordBar(24.0, 4.0, (50, 53, 57), 38, 45),
        ChordBar(28.0, 3.0, (46, 50, 53), 34, 41),
        ChordBar(31.0, 3.0, (48, 52, 55), 36, 43),
        # Big finale (beats 34..44): Bb -> C -> F
        ChordBar(34.0, 3.0, (46, 50, 53), 34, 41),
        ChordBar(37.0, 3.0, (48, 52, 55), 36, 43),
        ChordBar(40.0, 4.0, (53, 57, 60, 65), 41, 48),
    ),
    phrases=(
        ParodyPhrase(
            start_beat=4.0,
            words=(
                _w("Let", (65, 0.75)),
                _w("it", (67, 0.75)),
                _w("soak", (69, 2.0)),
                _w("let", (65, 0.75)),
                _w("it", (67, 0.75)),
                _w("soak", (72, 2.5)),
            ),
            display_line="Let it soak, let it soak!",
        ),
        ParodyPhrase(
            start_beat=14.0,
            words=(
                _w("Can't", (69, 0.75)),
                _w("hold", (67, 0.75)),
                _w("this", (65, 0.5)),
                _w("capy", (67, 0.75), (69, 0.75)),
                _w("back", (70, 1.0)),
                _w("anymore", (69, 0.75), (67, 0.75), (65, 2.0)),
            ),
            display_line="Can't hold this capy back anymore!",
        ),
        ParodyPhrase(
            start_beat=24.0,
            words=(
                _w("Let", (65, 0.75)),
                _w("it", (67, 0.75)),
                _w("soak", (72, 2.0)),
                _w("balance", (70, 0.75), (69, 0.75)),
                _w("that", (67, 0.5)),
                _w("orange", (65, 0.75), (67, 0.75)),
                _w("by", (69, 0.5)),
                _w("the", (67, 0.5)),
                _w("shore", (65, 1.5)),
            ),
            display_line="Let it soak — balance that orange by the shore!",
        ),
        ParodyPhrase(
            start_beat=34.0,
            words=(
                _w("The", (62, 0.5)),
                _w("warm", (65, 0.75)),
                _w("pond", (67, 0.75)),
                _w("never", (69, 0.5), (70, 0.5)),
                _w("bothered", (69, 0.75), (67, 0.75)),
                _w("Capyslop", (65, 0.5), (64, 0.5), (62, 0.5)),
                _w("anyway", (64, 0.5), (65, 1.5), (65, 1.0)),
            ),
            display_line="The warm pond never bothered Capyslop anyway!",
        ),
    ),
    hype_cta="The warm pond never bothered Capyslop anyway — belt it out in VC!",
    emoji="❄️",
    studio_lyrics=(
        "Let it soak, let it soak! Can't hold this capy back anymore!",
        "Let it soak, let it soak! Balance that orange and chill by the shore!",
        "I don't care what Karen's clipboard's going to say — let the bubbles rage on!",
        "The warm pond never bothered Capyslop anyway!",
    ),
)

# ---------------------------------------------------------------------------
# 13. Twinkle, Twinkle, Capyslop — C Major (Twinkle, Twinkle, Little Star)
#     C Major: C4=60, D4=62, E4=64, F4=65, G4=67, A4=69
# ---------------------------------------------------------------------------
TWINKLE_SONG = ParodySong(
    key="twinkle",
    title="Twinkle, Twinkle, Capyslop",
    subtitle="Twinkle, Twinkle, Little Star parody",
    original_ref="Twinkle, Twinkle, Little Star",
    aliases=("star", "lullaby", "twinklestar", "bedtime"),
    key_name="C Major",
    scale_pcs=_C_MAJOR_PCS,
    bpm=102.0,
    total_beats=38.0,
    groove="sway",
    chords=(
        # Music-box intro (4 beats): C
        ChordBar(0.0, 4.0, (48, 52, 55), 36, 43),
        # Line 1 (beats 4..12): C -> F -> C
        ChordBar(4.0, 4.0, (48, 52, 55), 36, 43),
        ChordBar(8.0, 2.0, (53, 57, 60), 41, 48),
        ChordBar(10.0, 2.0, (48, 52, 55), 36, 43),
        # Line 2 (beats 12..20): F -> C -> G7 -> C
        ChordBar(12.0, 2.0, (53, 57, 60), 41, 48),
        ChordBar(14.0, 2.0, (48, 52, 55), 36, 43),
        ChordBar(16.0, 2.0, (47, 50, 53, 55), 43, 38),
        ChordBar(18.0, 2.0, (48, 52, 55), 36, 43),
        # Line 3 (beats 20..28): C -> F -> C -> G7
        ChordBar(20.0, 2.0, (48, 52, 55), 36, 43),
        ChordBar(22.0, 2.0, (53, 57, 60), 41, 48),
        ChordBar(24.0, 2.0, (48, 52, 55), 36, 43),
        ChordBar(26.0, 2.0, (47, 50, 53, 55), 43, 38),
        # Reprise + resolve (beats 28..38): C -> F -> G7 -> C
        ChordBar(28.0, 2.0, (48, 52, 55), 36, 43),
        ChordBar(30.0, 2.0, (53, 57, 60), 41, 48),
        ChordBar(32.0, 2.0, (47, 50, 53, 55), 43, 38),
        ChordBar(34.0, 4.0, (48, 52, 55, 60), 36, 43),
    ),
    phrases=(
        ParodyPhrase(
            start_beat=4.0,
            words=(
                _w("Twinkle", (60, 1.0), (60, 1.0)),
                _w("twinkle", (67, 1.0), (67, 1.0)),
                _w("Capyslop", (69, 1.0), (69, 1.0), (67, 2.0)),
            ),
            display_line="Twinkle, twinkle, Capyslop,",
        ),
        ParodyPhrase(
            start_beat=12.0,
            words=(
                _w("With", (65, 1.0)),
                _w("an", (65, 1.0)),
                _w("orange", (64, 1.0), (64, 1.0)),
                _w("right", (62, 1.0)),
                _w("on", (62, 1.0)),
                _w("top", (60, 2.0)),
            ),
            display_line="With an orange right on top!",
        ),
        ParodyPhrase(
            start_beat=20.0,
            words=(
                _w("Soaking", (67, 1.0), (67, 1.0)),
                _w("warm", (65, 1.0)),
                _w("inside", (65, 1.0), (64, 1.0)),
                _w("the", (64, 1.0)),
                _w("stream", (62, 2.0)),
            ),
            display_line="Soaking warm inside the stream,",
        ),
        ParodyPhrase(
            start_beat=28.0,
            words=(
                _w("Floating", (60, 1.0), (60, 1.0)),
                _w("in", (67, 1.0)),
                _w("a", (67, 1.0)),
                _w("melon", (69, 1.0), (69, 1.0)),
                _w("dream", (60, 2.0)),
            ),
            display_line="Floating in a melon dream!",
        ),
    ),
    hype_cta="Cozy bedtime pond vibes — drift into VC with Capyslop!",
    emoji="⭐",
    studio_lyrics=(
        "Twinkle, twinkle, Capyslop — with an orange right on top!",
        "Soaking warm inside the stream, floating in a melon dream!",
        "Grandpa snores and Pebble peeps, Mabel's shiny button sleeps,",
        "Twinkle, twinkle, Capyslop — please don't let the citrus drop!",
    ),
)

# ---------------------------------------------------------------------------
# 14. Capy Patrol — G Major (PAW Patrol Theme Song parody)
#     G Major: D4=62, E4=64, F#4=66, G4=67, A4=69, B4=71, C5=72, D5=74
# ---------------------------------------------------------------------------
PAWPATROL_SONG = ParodySong(
    key="pawpatrol",
    title="Capy Patrol",
    subtitle="PAW Patrol Theme parody",
    original_ref="PAW Patrol Theme Song",
    aliases=("paw", "patrol", "capypatrol", "paw-patrol"),
    key_name="G Major",
    scale_pcs=_G_MAJOR_PCS,
    bpm=148.0,
    total_beats=44.0,
    groove="pop",
    chords=(
        ChordBar(0.0, 4.0, (55, 59, 62), 43, 50),
        ChordBar(4.0, 4.0, (55, 59, 62), 43, 50),
        ChordBar(8.0, 4.0, (48, 52, 55), 48, 43),
        ChordBar(12.0, 4.0, (50, 54, 57), 50, 45),
        ChordBar(16.0, 4.0, (55, 59, 62), 43, 50),
        ChordBar(20.0, 4.0, (48, 52, 55), 48, 43),
        ChordBar(24.0, 4.0, (52, 55, 59), 40, 47),
        ChordBar(28.0, 4.0, (50, 54, 57), 50, 45),
        ChordBar(32.0, 4.0, (48, 52, 55), 48, 43),
        ChordBar(36.0, 4.0, (50, 54, 57), 50, 45),
        ChordBar(40.0, 4.0, (55, 59, 62, 67), 43, 50),
    ),
    phrases=(
        ParodyPhrase(
            start_beat=4.0,
            words=(
                _w("Capy", (67, 0.5), (69, 0.5)),
                _w("Patrol", (71, 0.5), (74, 1.0)),
                _w("Capy", (67, 0.5), (69, 0.5)),
                _w("Patrol", (71, 0.5), (74, 1.0)),
                _w("we'll", (72, 0.5)),
                _w("be", (71, 0.5)),
                _w("there", (69, 0.5)),
                _w("on", (67, 0.5)),
                _w("the", (69, 0.5)),
                _w("double", (71, 0.5), (67, 1.0)),
            ),
            display_line="Capy Patrol, Capy Patrol, we'll be there on the double!",
        ),
        ParodyPhrase(
            start_beat=14.0,
            words=(
                _w("No", (67, 0.5)),
                _w("pond's", (69, 0.5)),
                _w("too", (71, 0.5)),
                _w("big", (74, 1.0)),
                _w("no", (72, 0.5)),
                _w("pig's", (71, 0.5)),
                _w("too", (69, 0.5)),
                _w("small", (67, 1.5)),
            ),
            display_line="No pond's too big, no pig's too small!",
        ),
        ParodyPhrase(
            start_beat=22.0,
            words=(
                _w("Grandpa", (64, 0.5), (67, 0.5)),
                _w("Pip", (69, 0.5)),
                _w("Mabel", (71, 0.5), (69, 0.5)),
                _w("Pebble", (67, 0.5), (66, 0.5)),
                _w("Karen", (67, 0.5), (69, 0.5)),
                _w("too", (71, 1.5)),
            ),
            display_line="Grandpa, Pip, Mabel, Pebble, Karen too!",
        ),
        ParodyPhrase(
            start_beat=32.0,
            words=(
                _w("Capyslop", (67, 0.5), (69, 0.5), (71, 0.5)),
                _w("Patrol", (74, 0.75), (71, 0.75)),
                _w("we're", (69, 0.5)),
                _w("on", (67, 0.5)),
                _w("a", (69, 0.5)),
                _w("roll", (67, 2.0)),
            ),
            display_line="Capyslop Patrol, we're on a roll!",
        ),
    ),
    hype_cta="No pond's too big, no pig's too small — roll into VC!",
    emoji="🐾",
    studio_lyrics=(
        "Capy Patrol, Capy Patrol, we'll be there on the double!",
        "Whenever there's a chilly tub right in the voice chat — "
        "Grandpa and his capy crew will splash in and fix that!",
        "Pip, Mabel, Pebble, Karen, Capyslop too — "
        "no pond's too big, no pig's too small!",
        "Capy Patrol, we're on a roll!",
    ),
)

# ---------------------------------------------------------------------------
# 15. Capy the Pond Engine — F Major (Thomas & Friends Roll Call parody)
#     F Major: C4=60, D4=62, E4=64, F4=65, G4=67, A4=69, Bb4=70, C5=72
# ---------------------------------------------------------------------------
THOMAS_SONG = ParodySong(
    key="thomas",
    title="Capy the Pond Engine",
    subtitle="Thomas & Friends Roll Call parody",
    original_ref="Thomas & Friends — Engine Roll Call",
    aliases=("train", "engine", "choochoo", "thomasandfriends"),
    key_name="F Major",
    scale_pcs=_F_MAJOR_PCS,
    bpm=130.0,
    total_beats=42.0,
    groove="march",
    chords=(
        ChordBar(0.0, 4.0, (53, 57, 60), 41, 48),
        ChordBar(4.0, 4.0, (53, 57, 60), 41, 48),
        ChordBar(8.0, 4.0, (46, 50, 53), 34, 41),
        ChordBar(12.0, 4.0, (48, 52, 55, 58), 36, 43),
        ChordBar(16.0, 4.0, (53, 57, 60), 41, 48),
        ChordBar(20.0, 4.0, (46, 50, 53), 34, 41),
        ChordBar(24.0, 4.0, (53, 57, 60), 41, 48),
        ChordBar(28.0, 4.0, (48, 52, 55, 58), 36, 43),
        ChordBar(32.0, 4.0, (46, 50, 53), 34, 41),
        ChordBar(36.0, 6.0, (53, 57, 60, 65), 41, 48),
    ),
    phrases=(
        ParodyPhrase(
            start_beat=4.0,
            words=(
                _w("They're", (60, 0.5)),
                _w("two", (65, 0.5)),
                _w("they're", (65, 0.5)),
                _w("four", (67, 0.5)),
                _w("they're", (67, 0.5)),
                _w("six", (69, 0.5)),
                _w("they're", (69, 0.5)),
                _w("eight", (70, 1.5)),
            ),
            display_line="They're two, they're four, they're six, they're eight,",
        ),
        ParodyPhrase(
            start_beat=11.0,
            words=(
                _w("Soaking", (69, 0.5), (67, 0.5)),
                _w("hot", (65, 0.5)),
                _w("tubs", (64, 0.5)),
                _w("feeling", (67, 0.5), (69, 0.5)),
                _w("great", (65, 2.0)),
            ),
            display_line="Soaking hot tubs, feeling great!",
        ),
        ParodyPhrase(
            start_beat=18.0,
            words=(
                _w("Orange", (65, 0.5), (67, 0.5)),
                _w("and", (69, 0.5)),
                _w("melon", (70, 0.5), (69, 0.5)),
                _w("steam", (67, 0.5)),
                _w("and", (65, 0.5)),
                _w("chat", (69, 1.5)),
            ),
            display_line="Orange and melon, steam and chat,",
        ),
        ParodyPhrase(
            start_beat=28.0,
            words=(
                _w("Round", (67, 0.5)),
                _w("and", (65, 0.5)),
                _w("chill", (64, 0.5)),
                _w("and", (62, 0.5)),
                _w("cozy", (65, 0.5), (67, 0.5)),
                _w("too", (69, 1.0)),
                _w("Capyslop", (72, 0.5), (69, 0.5), (65, 2.0)),
            ),
            display_line="Round and chill and cozy too — Capyslop!",
        ),
    ),
    hype_cta="All aboard the Capyslop express — toot-toot into VC!",
    emoji="🚂",
    studio_lyrics=(
        "They're two, they're four, they're six, they're eight — "
        "soaking hot tubs, feeling great!",
        "Orange and melon, steam and chat — "
        "all with different snacks to grab!",
        "Grandpa's the wise one, Pip makes the steam, "
        "Mabel keeps stones shining clean!",
        "Pebble squeaks and Karen checks the crew — "
        "Capyslop and his friends, toot-toot!",
    ),
)

# ---------------------------------------------------------------------------
# 16. Capy! (Pond Dance) — C Major (Bluey Theme Song parody)
#     C Major: C4=60, D4=62, E4=64, F4=65, G4=67, A4=69, B4=71, C5=72
# ---------------------------------------------------------------------------
BLUEY_SONG = ParodySong(
    key="bluey",
    title="Capy! (Pond Dance)",
    subtitle="Bluey Theme Song parody",
    original_ref="Bluey Theme Song (Freeze Dance)",
    aliases=("dance", "freeze", "heeler", "bluey-theme"),
    key_name="C Major",
    scale_pcs=_C_MAJOR_PCS,
    bpm=128.0,
    total_beats=40.0,
    groove="pop",
    chords=(
        ChordBar(0.0, 4.0, (48, 52, 55), 36, 43),
        ChordBar(4.0, 4.0, (53, 57, 60), 41, 48),
        ChordBar(8.0, 4.0, (48, 52, 55), 36, 43),
        ChordBar(12.0, 4.0, (47, 50, 55), 43, 38),
        ChordBar(16.0, 4.0, (48, 52, 55), 36, 43),
        ChordBar(20.0, 4.0, (53, 57, 60), 41, 48),
        ChordBar(24.0, 4.0, (48, 52, 55), 36, 43),
        ChordBar(28.0, 4.0, (47, 50, 55), 43, 38),
        ChordBar(32.0, 4.0, (53, 57, 60), 41, 48),
        ChordBar(36.0, 4.0, (48, 52, 55, 60), 36, 43),
    ),
    phrases=(
        ParodyPhrase(
            start_beat=4.0,
            words=(
                _w("Grandpa", (67, 0.75), (64, 1.25)),
                _w("Karen", (69, 0.75), (65, 1.25)),
            ),
            display_line="Grandpa! ... Karen!",
        ),
        ParodyPhrase(
            start_beat=12.0,
            words=(
                _w("Mabel", (67, 0.75), (64, 1.25)),
                _w("Pip", (72, 2.0)),
            ),
            display_line="Mabel! ... Pip!",
        ),
        ParodyPhrase(
            start_beat=20.0,
            words=(
                _w("Pebble", (69, 0.75), (67, 1.25)),
                _w("Orange", (64, 0.75), (67, 1.25)),
            ),
            display_line="Pebble! ... Orange!",
        ),
        ParodyPhrase(
            start_beat=30.0,
            words=(
                _w("Capyslop", (67, 0.75), (69, 0.75), (72, 2.5)),
            ),
            display_line="CAPYSLOP!",
        ),
    ),
    hype_cta="Freeze! Don't move until you hop into VC with Capyslop!",
    emoji="🟦",
    studio_lyrics=(
        "GRANDPA! ... KAREN! ... MABEL! ... PIP!",
        "PEBBLE! ... ORANGE! ... MELON!",
        "CAPYSLOP!",
    ),
)

# ---------------------------------------------------------------------------
# 17. Capyslop the Water Pig — G Major (Peppa Pig / Muddy Puddles parody)
#     G Major: D4=62, E4=64, F#4=66, G4=67, A4=69, B4=71, C5=72, D5=74
# ---------------------------------------------------------------------------
PEPPA_SONG = ParodySong(
    key="peppa",
    title="Capyslop the Water Pig",
    subtitle="Peppa Pig Theme parody",
    original_ref="Peppa Pig Theme & Muddy Puddles",
    aliases=("pig", "puddles", "peppapig", "waterpig"),
    key_name="G Major",
    scale_pcs=_G_MAJOR_PCS,
    bpm=122.0,
    total_beats=40.0,
    groove="march",
    chords=(
        ChordBar(0.0, 4.0, (55, 59, 62), 43, 50),
        ChordBar(4.0, 4.0, (55, 59, 62), 43, 50),
        ChordBar(8.0, 4.0, (48, 52, 55), 48, 43),
        ChordBar(12.0, 4.0, (50, 54, 57), 50, 45),
        ChordBar(16.0, 4.0, (55, 59, 62), 43, 50),
        ChordBar(20.0, 4.0, (48, 52, 55), 48, 43),
        ChordBar(24.0, 4.0, (50, 54, 57), 50, 45),
        ChordBar(28.0, 4.0, (55, 59, 62), 43, 50),
        ChordBar(32.0, 4.0, (50, 54, 57), 50, 45),
        ChordBar(36.0, 4.0, (55, 59, 62, 67), 43, 50),
    ),
    phrases=(
        ParodyPhrase(
            start_beat=4.0,
            words=(
                _w("I'm", (67, 0.5)),
                _w("Capyslop", (71, 0.5), (69, 0.5), (67, 0.5)),
                _w("the", (64, 0.5)),
                _w("water", (67, 0.5), (69, 0.5)),
                _w("pig", (71, 1.5)),
            ),
            display_line="I'm Capyslop the water pig!",
        ),
        ParodyPhrase(
            start_beat=12.0,
            words=(
                _w("This", (69, 0.5)),
                _w("is", (67, 0.5)),
                _w("little", (66, 0.5), (64, 0.5)),
                _w("Pebble", (62, 0.75), (67, 1.25)),
                _w("and", (69, 0.5)),
                _w("Grandpa", (71, 0.5), (67, 1.0)),
            ),
            display_line="This is little Pebble and Grandpa!",
        ),
        ParodyPhrase(
            start_beat=20.0,
            words=(
                _w("Jumping", (67, 0.5), (69, 0.5)),
                _w("up", (71, 0.5)),
                _w("and", (69, 0.5)),
                _w("down", (67, 0.5)),
                _w("in", (64, 0.5)),
                _w("warm", (67, 0.5)),
                _w("hot", (69, 0.5)),
                _w("springs", (71, 1.5)),
            ),
            display_line="Jumping up and down in warm hot springs!",
        ),
        ParodyPhrase(
            start_beat=30.0,
            words=(
                _w("Everyone", (71, 0.5), (69, 0.5), (67, 0.5)),
                _w("loves", (69, 0.5)),
                _w("soaking", (67, 0.5), (66, 0.5)),
                _w("in", (64, 0.5)),
                _w("Capyslop", (67, 0.5), (69, 0.5), (67, 1.5)),
            ),
            display_line="Everyone loves soaking in Capyslop!",
        ),
    ),
    hype_cta="Put on your orange and jump in warm hot springs in VC!",
    emoji="🐷",
    studio_lyrics=(
        "Hello! I'm Capyslop the water pig! This is little Pebble, "
        "this is Mabel, this is Pip, and this is Grandpa!",
        "Jumping up and down in warm hot springs — splash, splash, splash!",
        "If you jump in warm hot springs, you must wear an orange on your head!",
        "Everyone loves jumping up and down in Capyslop's pond!",
    ),
)

# ---------------------------------------------------------------------------
# 18. Row, Row, Row Your Tub — C Major (Row, Row, Row Your Boat parody)
#     C Major: C4=60, D4=62, E4=64, F4=65, G4=67, C5=72
# ---------------------------------------------------------------------------
ROWBOAT_SONG = ParodySong(
    key="rowboat",
    title="Row, Row, Row Your Tub",
    subtitle="Row, Row, Row Your Boat parody",
    original_ref="Row, Row, Row Your Boat",
    aliases=("row", "boat", "tub", "rowyourboat"),
    key_name="C Major",
    scale_pcs=_C_MAJOR_PCS,
    bpm=118.0,
    total_beats=38.0,
    groove="sway",
    chords=(
        ChordBar(0.0, 4.0, (48, 52, 55), 36, 43),
        ChordBar(4.0, 8.0, (48, 52, 55), 36, 43),
        ChordBar(12.0, 4.0, (48, 52, 55), 36, 43),
        ChordBar(16.0, 4.0, (47, 50, 53, 55), 43, 38),
        ChordBar(20.0, 8.0, (48, 52, 55), 36, 43),
        ChordBar(28.0, 4.0, (47, 50, 53, 55), 43, 38),
        ChordBar(32.0, 6.0, (48, 52, 55, 60), 36, 43),
    ),
    phrases=(
        ParodyPhrase(
            start_beat=4.0,
            words=(
                _w("Row", (60, 1.5)),
                _w("row", (60, 1.5)),
                _w("row", (60, 1.0)),
                _w("your", (62, 0.5)),
                _w("tub", (64, 1.5)),
            ),
            display_line="Row, row, row your tub,",
        ),
        ParodyPhrase(
            start_beat=11.0,
            words=(
                _w("Gently", (64, 1.0), (62, 0.5)),
                _w("down", (64, 1.0)),
                _w("the", (65, 0.5)),
                _w("stream", (67, 2.5)),
            ),
            display_line="Gently down the stream!",
        ),
        ParodyPhrase(
            start_beat=18.0,
            words=(
                _w("Merrily", (72, 0.5), (72, 0.5), (72, 0.5)),
                _w("merrily", (67, 0.5), (67, 0.5), (67, 0.5)),
                _w("Capyslop", (64, 0.5), (64, 0.5), (64, 0.5)),
                _w("floating", (60, 0.75), (60, 0.75)),
            ),
            display_line="Merrily, merrily, Capyslop floating,",
        ),
        ParodyPhrase(
            start_beat=26.0,
            words=(
                _w("Life", (67, 1.0)),
                _w("is", (65, 0.5)),
                _w("a", (64, 0.5)),
                _w("melon", (62, 1.0), (64, 0.5)),
                _w("dream", (60, 2.5)),
            ),
            display_line="Life is a melon dream!",
        ),
    ),
    hype_cta="Merrily, merrily — float down the voice chat stream!",
    emoji="🚣",
    studio_lyrics=(
        "Row, row, row your tub, gently down the stream!",
        "Merrily, merrily, merrily, merrily, life is a melon dream!",
        "Row, row, row your tub, right past Grandpa's dock — "
        "if you see a Capyslop, don't forget to boop!",
        "Row, row, row your tub, into the voice chat stream!",
    ),
)

# ---------------------------------------------------------------------------
# 19. If You're Capy and You Know It — F Major (If You're Happy and You Know It)
#     F Major: C4=60, D4=62, E4=64, F4=65, G4=67, A4=69, Bb4=70
# ---------------------------------------------------------------------------
HAPPY_SONG = ParodySong(
    key="happy",
    title="If You're Capy and You Know It",
    subtitle="If You're Happy and You Know It parody",
    original_ref="If You're Happy and You Know It",
    aliases=("clap", "knowit", "capyhappy", "boopnose"),
    key_name="F Major",
    scale_pcs=_F_MAJOR_PCS,
    bpm=120.0,
    total_beats=40.0,
    groove="march",
    chords=(
        ChordBar(0.0, 4.0, (53, 57, 60), 41, 48),
        ChordBar(4.0, 4.0, (53, 57, 60), 41, 48),
        ChordBar(8.0, 4.0, (48, 52, 55, 58), 36, 43),
        ChordBar(12.0, 4.0, (48, 52, 55, 58), 36, 43),
        ChordBar(16.0, 4.0, (53, 57, 60), 41, 48),
        ChordBar(20.0, 4.0, (46, 50, 53), 34, 41),
        ChordBar(24.0, 4.0, (53, 57, 60), 41, 48),
        ChordBar(28.0, 4.0, (48, 52, 55, 58), 36, 43),
        ChordBar(32.0, 8.0, (53, 57, 60, 65), 41, 48),
    ),
    phrases=(
        ParodyPhrase(
            start_beat=4.0,
            words=(
                _w("If", (60, 0.5)),
                _w("you're", (60, 0.5)),
                _w("capy", (65, 0.5), (65, 0.5)),
                _w("and", (65, 0.5)),
                _w("you", (65, 0.5)),
                _w("know", (65, 0.5)),
                _w("it", (65, 0.5)),
                _w("boop", (64, 0.5)),
                _w("your", (65, 0.5)),
                _w("nose", (67, 1.5)),
            ),
            display_line="If you're capy and you know it, boop your nose!",
        ),
        ParodyPhrase(
            start_beat=12.0,
            words=(
                _w("If", (60, 0.5)),
                _w("you're", (60, 0.5)),
                _w("capy", (67, 0.5), (67, 0.5)),
                _w("and", (67, 0.5)),
                _w("you", (67, 0.5)),
                _w("know", (67, 0.5)),
                _w("it", (67, 0.5)),
                _w("splash", (65, 0.5)),
                _w("the", (67, 0.5)),
                _w("pond", (69, 1.5)),
            ),
            display_line="If you're capy and you know it, splash the pond!",
        ),
        ParodyPhrase(
            start_beat=20.0,
            words=(
                _w("If", (69, 0.5)),
                _w("you're", (69, 0.5)),
                _w("capy", (70, 0.5), (70, 0.5)),
                _w("and", (70, 0.5)),
                _w("you", (70, 0.5)),
                _w("know", (62, 0.5)),
                _w("it", (62, 0.5)),
                _w("then", (70, 0.5)),
                _w("your", (70, 0.5)),
                _w("orange", (69, 0.5), (67, 0.5)),
                _w("will", (65, 0.5)),
                _w("show", (69, 0.5)),
                _w("it", (65, 1.0)),
            ),
            display_line=(
                "If you're capy and you know it, then your orange will show it,"
            ),
        ),
        ParodyPhrase(
            start_beat=30.0,
            words=(
                _w("Hop", (67, 0.5)),
                _w("in", (67, 0.5)),
                _w("voice", (67, 0.5)),
                _w("chat", (67, 0.5)),
                _w("and", (65, 0.5)),
                _w("shout", (64, 0.5)),
                _w("Capyslop", (67, 0.5), (65, 1.0), (65, 1.5)),
            ),
            display_line="Hop in voice chat and shout Capyslop!",
        ),
    ),
    hype_cta="Boop, boop! Splash, splash! Hop in VC and clap along!",
    emoji="👏",
    studio_lyrics=(
        "If you're capy and you know it, boop your nose! Boop, boop!",
        "If you're capy and you know it, splash the pond! Splash, splash!",
        "If you're capy and you know it, balance an orange on your head — "
        "and shout CAPYSLOP!",
        "If you're capy and you know it, do all three: boop, splash, CAPYSLOP!",
    ),
)

# ---------------------------------------------------------------------------
# 20. C-A-P-Y-O — D Major (BINGO parody)
#     D Major: A3=57, D4=62, E4=64, F#4=66, G4=67, A4=69, B4=71
# ---------------------------------------------------------------------------
BINGO_SONG = ParodySong(
    key="bingo",
    title="C-A-P-Y-O",
    subtitle="BINGO parody",
    original_ref="B-I-N-G-O (Traditional)",
    aliases=("capyo", "b-i-n-g-o", "spell", "clapsong"),
    key_name="D Major",
    scale_pcs=_D_MAJOR_PCS,
    bpm=124.0,
    total_beats=40.0,
    groove="march",
    chords=(
        ChordBar(0.0, 4.0, (50, 54, 57), 38, 45),
        ChordBar(4.0, 4.0, (50, 54, 57), 38, 45),
        ChordBar(8.0, 4.0, (55, 59, 62), 43, 38),
        ChordBar(12.0, 4.0, (50, 54, 57), 38, 45),
        ChordBar(16.0, 4.0, (55, 59, 62), 43, 38),
        ChordBar(20.0, 4.0, (45, 49, 52, 55), 33, 40),
        ChordBar(24.0, 4.0, (50, 54, 57), 38, 45),
        ChordBar(28.0, 4.0, (55, 59, 62), 43, 38),
        ChordBar(32.0, 4.0, (45, 49, 52, 55), 33, 40),
        ChordBar(36.0, 4.0, (50, 54, 57, 62), 38, 45),
    ),
    phrases=(
        ParodyPhrase(
            start_beat=4.0,
            words=(
                _w("There", (57, 0.5)),
                _w("was", (62, 0.5)),
                _w("a", (62, 0.5)),
                _w("pond", (62, 0.5)),
                _w("that", (57, 0.5)),
                _w("had", (59, 0.5)),
                _w("a", (59, 0.5)),
                _w("pig", (57, 1.0)),
                _w("and", (62, 0.5)),
                _w("Capy", (66, 0.5), (66, 0.5)),
                _w("was", (64, 0.5)),
                _w("his", (64, 0.5)),
                _w("name-o", (62, 0.75), (62, 1.25)),
            ),
            display_line="There was a pond that had a pig, and Capy was his name-o!",
        ),
        ParodyPhrase(
            start_beat=14.0,
            words=(
                _w("C", (66, 1.0)),
                _w("A", (66, 1.0)),
                _w("P", (67, 0.5)),
                _w("Y", (67, 0.5)),
                _w("O", (67, 1.5)),
            ),
            display_line="C-A-P-Y-O!",
        ),
        ParodyPhrase(
            start_beat=20.0,
            words=(
                _w("C", (64, 1.0)),
                _w("A", (64, 1.0)),
                _w("P", (66, 0.5)),
                _w("Y", (66, 0.5)),
                _w("O", (66, 1.5)),
            ),
            display_line="C-A-P-Y-O!",
        ),
        ParodyPhrase(
            start_beat=28.0,
            words=(
                _w("And", (64, 0.5)),
                _w("Capyslop", (66, 0.5), (67, 0.5), (69, 0.5)),
                _w("was", (67, 0.5)),
                _w("his", (66, 0.5)),
                _w("name-o", (64, 1.0), (62, 2.0)),
            ),
            display_line="And Capyslop was his name-o!",
        ),
    ),
    hype_cta="Clap along to C-A-P-Y-O — hop in VC!",
    emoji="🥁",
    studio_lyrics=(
        "There was a pond that had a pig, and Capy was his name-o!",
        "C-A-P-Y-O! C-A-P-Y-O! C-A-P-Y-O! And Capy was his name-o!",
        "(Clap)-A-P-Y-O! (Clap-clap)-P-Y-O! (Clap-clap-clap)-Y-O!",
        "And Capyslop was his name-o!",
    ),
)

# ---------------------------------------------------------------------------
# 21. Capyslop, Where Are You? — G Major (Scooby-Doo Theme parody)
# ---------------------------------------------------------------------------
SCOOBY_SONG = ParodySong(
    key="scooby",
    title="Capyslop, Where Are You?",
    subtitle="Scooby-Doo Theme parody",
    original_ref="Scooby-Doo, Where Are You!",
    aliases=("scoob", "scoobydoo", "mystery", "capysnack"),
    key_name="G Major",
    scale_pcs=_G_MAJOR_PCS,
    bpm=142.0,
    total_beats=44.0,
    groove="pop",
    chords=(
        ChordBar(0.0, 4.0, (55, 59, 62), 43, 50),
        ChordBar(4.0, 4.0, (55, 59, 62), 43, 50),
        ChordBar(8.0, 4.0, (48, 52, 55), 48, 43),
        ChordBar(12.0, 4.0, (50, 54, 57), 50, 45),
        ChordBar(16.0, 4.0, (55, 59, 62), 43, 50),
        ChordBar(20.0, 4.0, (48, 52, 55), 48, 43),
        ChordBar(24.0, 4.0, (52, 55, 59), 40, 47),
        ChordBar(28.0, 4.0, (50, 54, 57), 50, 45),
        ChordBar(32.0, 4.0, (48, 52, 55), 48, 43),
        ChordBar(36.0, 8.0, (55, 59, 62, 67), 43, 50),
    ),
    phrases=(
        ParodyPhrase(
            start_beat=4.0,
            words=(
                _w("Capyslop", (67, 0.5), (69, 0.5), (71, 1.0)),
                _w("where", (74, 0.75)),
                _w("are", (71, 0.75)),
                _w("you", (67, 1.5)),
            ),
            display_line="Capyslop, where are you?",
        ),
        ParodyPhrase(
            start_beat=11.0,
            words=(
                _w("We", (64, 0.5)),
                _w("got", (67, 0.5)),
                _w("some", (69, 0.5)),
                _w("soaking", (71, 0.5), (69, 0.5)),
                _w("to", (67, 0.5)),
                _w("do", (66, 0.75)),
                _w("now", (67, 1.25)),
            ),
            display_line="We got some soaking to do now!",
        ),
        ParodyPhrase(
            start_beat=19.0,
            words=(
                _w("Come", (67, 0.5)),
                _w("on", (69, 0.5)),
                _w("Capyslop", (71, 0.5), (72, 0.5), (71, 0.5)),
                _w("I", (69, 0.5)),
                _w("see", (67, 0.75)),
                _w("you", (64, 1.25)),
            ),
            display_line="Come on Capyslop, I see you,",
        ),
        ParodyPhrase(
            start_beat=28.0,
            words=(
                _w("You'll", (67, 0.5)),
                _w("get", (69, 0.5)),
                _w("a", (71, 0.5)),
                _w("melon", (74, 0.5), (71, 0.5)),
                _w("capy", (69, 0.5), (67, 0.5)),
                _w("snack", (67, 2.0)),
            ),
            display_line="You'll get a melon capy snack!",
        ),
    ),
    hype_cta="Would you hop in VC for a Capy Snack? Zoinks!",
    emoji="🐕",
    studio_lyrics=(
        "Capyslop, where are you? We got some soaking to do now!",
        "Come on Capyslop, I see you, pretending you got a shiver — "
        "but you're not fooling me 'cause I can see that orange on your nose!",
        "Grandpa, Pip, Mabel, Pebble, Karen are right behind you!",
        "If you hop right in voice chat, you'll get a melon Capy Snack!",
    ),
)

# ---------------------------------------------------------------------------
# 22. When There's Slop — D Major (Teen Titans Theme parody)
# ---------------------------------------------------------------------------
TEENTITANS_SONG = ParodySong(
    key="teentitans",
    title="When There's Slop",
    subtitle="Teen Titans Theme parody",
    original_ref="Teen Titans Theme Song",
    aliases=("titans", "teen", "teentitan", "whotocall"),
    key_name="D Major",
    scale_pcs=_D_MAJOR_PCS,
    bpm=152.0,
    total_beats=44.0,
    groove="pop",
    chords=(
        ChordBar(0.0, 4.0, (50, 54, 57), 38, 45),
        ChordBar(4.0, 4.0, (50, 54, 57), 38, 45),
        ChordBar(8.0, 4.0, (47, 50, 54), 35, 42),
        ChordBar(12.0, 4.0, (55, 59, 62), 43, 38),
        ChordBar(16.0, 4.0, (45, 49, 52, 55), 33, 40),
        ChordBar(20.0, 4.0, (50, 54, 57), 38, 45),
        ChordBar(24.0, 4.0, (47, 50, 54), 35, 42),
        ChordBar(28.0, 4.0, (55, 59, 62), 43, 38),
        ChordBar(32.0, 4.0, (45, 49, 52, 55), 33, 40),
        ChordBar(36.0, 8.0, (50, 54, 57, 62), 38, 45),
    ),
    phrases=(
        ParodyPhrase(
            start_beat=4.0,
            words=(
                _w("When", (62, 0.5)),
                _w("there's", (64, 0.5)),
                _w("slop", (66, 0.5)),
                _w("you", (67, 0.5)),
                _w("know", (69, 0.5)),
                _w("who", (69, 0.5)),
                _w("to", (71, 0.5)),
                _w("call", (74, 1.5)),
            ),
            display_line="When there's slop, you know who to call — CAPYSLOP!",
        ),
        ParodyPhrase(
            start_beat=12.0,
            words=(
                _w("From", (67, 0.5)),
                _w("their", (69, 0.5)),
                _w("pond", (71, 0.5)),
                _w("they", (69, 0.5)),
                _w("can", (67, 0.5)),
                _w("see", (66, 0.5)),
                _w("it", (64, 0.5)),
                _w("all", (69, 1.5)),
            ),
            display_line="From their pond they can see it all — CAPYSLOP!",
        ),
        ParodyPhrase(
            start_beat=22.0,
            words=(
                _w("You", (66, 0.5)),
                _w("can", (67, 0.5)),
                _w("rest", (69, 0.5)),
                _w("knowing", (71, 0.5), (69, 0.5)),
                _w("they", (67, 0.5)),
                _w("got", (66, 0.5)),
                _w("your", (64, 0.5)),
                _w("back", (62, 1.5)),
            ),
            display_line="You can rest knowing they got your back!",
        ),
        ParodyPhrase(
            start_beat=32.0,
            words=(
                _w("Capyslop", (69, 0.5), (71, 0.5), (74, 1.0)),
                _w("let's", (71, 0.5)),
                _w("go", (62, 2.0)),
            ),
            display_line="CAPYSLOP! LET'S GO!",
        ),
    ),
    hype_cta="One, two, three, four — Capyslop, GO into VC!",
    emoji="💥",
    studio_lyrics=(
        "When there's slop you know who to call — CAPYSLOP!",
        "From their pond they can see it all — CAPYSLOP!",
        "When there's boredom on the attack, "
        "you can rest knowing they got your back!",
        "One, two, three, four — CAPYSLOP! GO!",
    ),
)

# ---------------------------------------------------------------------------
# 23. What a Wonderful Kind of Pond — C Major (Arthur Theme parody)
# ---------------------------------------------------------------------------
ARTHUR_SONG = ParodySong(
    key="arthur",
    title="What a Wonderful Kind of Pond",
    subtitle="Arthur Theme parody",
    original_ref="Arthur — Believe in Yourself",
    aliases=("hey", "wonderful", "believe", "arthur-theme"),
    key_name="C Major",
    scale_pcs=_C_MAJOR_PCS,
    bpm=114.0,
    total_beats=40.0,
    groove="sway",
    chords=(
        ChordBar(0.0, 4.0, (48, 52, 55), 36, 43),
        ChordBar(4.0, 4.0, (48, 52, 55), 36, 43),
        ChordBar(8.0, 4.0, (53, 57, 60), 41, 48),
        ChordBar(12.0, 4.0, (47, 50, 55), 43, 38),
        ChordBar(16.0, 4.0, (48, 52, 55), 36, 43),
        ChordBar(20.0, 4.0, (53, 57, 60), 41, 48),
        ChordBar(24.0, 4.0, (48, 52, 55), 36, 43),
        ChordBar(28.0, 4.0, (47, 50, 55), 43, 38),
        ChordBar(32.0, 8.0, (48, 52, 55, 60), 36, 43),
    ),
    phrases=(
        ParodyPhrase(
            start_beat=4.0,
            words=(
                _w("And", (60, 0.5)),
                _w("I", (64, 0.5)),
                _w("say", (67, 0.5)),
                _w("hey", (72, 1.5)),
                _w("what", (69, 0.5)),
                _w("a", (67, 0.5)),
                _w("wonderful", (69, 0.5), (67, 0.5), (64, 0.5)),
                _w("pond", (65, 1.5)),
            ),
            display_line="And I say HEY! What a wonderful kind of pond!",
        ),
        ParodyPhrase(
            start_beat=13.0,
            words=(
                _w("Where", (62, 0.5)),
                _w("we", (64, 0.5)),
                _w("can", (65, 0.5)),
                _w("learn", (67, 0.5)),
                _w("to", (64, 0.5)),
                _w("soak", (67, 0.75)),
                _w("and", (65, 0.5)),
                _w("play", (64, 1.25)),
            ),
            display_line="Where we can learn to soak and play,",
        ),
        ParodyPhrase(
            start_beat=21.0,
            words=(
                _w("And", (60, 0.5)),
                _w("get", (64, 0.5)),
                _w("along", (67, 0.5), (69, 0.5)),
                _w("with", (67, 0.5)),
                _w("Capyslop", (65, 0.5), (64, 0.5), (62, 1.5)),
            ),
            display_line="And get along with Capyslop!",
        ),
        ParodyPhrase(
            start_beat=29.0,
            words=(
                _w("Listen", (64, 0.5), (65, 0.5)),
                _w("to", (67, 0.5)),
                _w("the", (69, 0.5)),
                _w("rhythm", (67, 0.5), (64, 0.5)),
                _w("of", (62, 0.5)),
                _w("the", (64, 0.5)),
                _w("pond", (60, 2.0)),
            ),
            display_line="Listen to the rhythm of the pond!",
        ),
    ),
    hype_cta="And I say HEY — what a wonderful kind of VC!",
    emoji="👓",
    studio_lyrics=(
        "Every day when you're walking down the stream, "
        "every capy that you meet has an orange gleam!",
        "And I say HEY! What a wonderful kind of pond — "
        "where we can learn to soak and play and get along with each other!",
        "You gotta listen to your Grandpa, listen to the splash, "
        "listen to the rhythm of the warm hot spring!",
        "What a wonderful kind of pond — Capyslop!",
    ),
)

# ---------------------------------------------------------------------------
# 24. Pip the Science Pig — F Major (Bill Nye the Science Guy Theme parody)
# ---------------------------------------------------------------------------
BILLNYE_SONG = ParodySong(
    key="billnye",
    title="Pip the Science Pig",
    subtitle="Bill Nye the Science Guy Theme parody",
    original_ref="Bill Nye the Science Guy Theme",
    aliases=("science", "nye", "pipscience", "bill-nye"),
    key_name="F Major",
    scale_pcs=_F_MAJOR_PCS,
    bpm=134.0,
    total_beats=40.0,
    groove="pop",
    chords=(
        ChordBar(0.0, 4.0, (53, 57, 60), 41, 48),
        ChordBar(4.0, 4.0, (53, 57, 60), 41, 48),
        ChordBar(8.0, 4.0, (46, 50, 53), 34, 41),
        ChordBar(12.0, 4.0, (48, 52, 55, 58), 36, 43),
        ChordBar(16.0, 4.0, (53, 57, 60), 41, 48),
        ChordBar(20.0, 4.0, (46, 50, 53), 34, 41),
        ChordBar(24.0, 4.0, (48, 52, 55, 58), 36, 43),
        ChordBar(28.0, 4.0, (53, 57, 60), 41, 48),
        ChordBar(32.0, 8.0, (53, 57, 60, 65), 41, 48),
    ),
    phrases=(
        ParodyPhrase(
            start_beat=4.0,
            words=(
                _w("Pip", (65, 0.5)),
                _w("the", (65, 0.5)),
                _w("Science", (69, 0.5), (67, 0.5)),
                _w("Pig", (65, 1.5)),
                _w("Pip", (65, 0.5)),
                _w("the", (65, 0.5)),
                _w("Science", (69, 0.5), (67, 0.5)),
                _w("Pig", (65, 1.5)),
            ),
            display_line="Pip the Science Pig! Pip the Science Pig!",
        ),
        ParodyPhrase(
            start_beat=13.0,
            words=(
                _w("Pip", (65, 0.75)),
                _w("Pip", (67, 0.75)),
                _w("Pip", (69, 0.75)),
                _w("Pip", (70, 0.75)),
                _w("Pip", (69, 0.75)),
                _w("Pip", (65, 1.25)),
            ),
            display_line="PIP! PIP! PIP! PIP! PIP! PIP!",
        ),
        ParodyPhrase(
            start_beat=21.0,
            words=(
                _w("Warm", (65, 0.75)),
                _w("water", (67, 0.5), (69, 0.5)),
                _w("rules", (70, 1.5)),
                _w("Capyslop", (69, 0.5), (67, 0.5), (65, 1.5)),
            ),
            display_line="Warm water rules — Capyslop!",
        ),
        ParodyPhrase(
            start_beat=30.0,
            words=(
                _w("Pip", (65, 0.5)),
                _w("the", (65, 0.5)),
                _w("Science", (69, 0.5), (67, 0.5)),
                _w("Pig", (65, 2.0)),
            ),
            display_line="Pip the Science Pig!",
        ),
    ),
    hype_cta="Warm water rules — run experiments in VC with Pip!",
    emoji="🧪",
    studio_lyrics=(
        "Pip the Science Pig! Pip the Science Pig! PIP! PIP! PIP! PIP! PIP! PIP!",
        "Warm water rules! Buoyancy is a property of oranges!",
        "Brass goggles on, soggy notebook out — Capyslop science is what it's about!",
        "PIP! PIP! PIP! PIP! Pip the Science Pig!",
    ),
)

# ---------------------------------------------------------------------------
# 25. Hakuna Capybara — F Major (Hakuna Matata parody)
# ---------------------------------------------------------------------------
HAKUNA_SONG = ParodySong(
    key="hakuna",
    title="Hakuna Capybara",
    subtitle="Hakuna Matata parody",
    original_ref="The Lion King — Hakuna Matata",
    aliases=("matata", "lionking", "noworries", "capybara"),
    key_name="F Major",
    scale_pcs=_F_MAJOR_PCS,
    bpm=126.0,
    total_beats=42.0,
    groove="pop",
    chords=(
        ChordBar(0.0, 4.0, (53, 57, 60), 41, 48),
        ChordBar(4.0, 4.0, (53, 57, 60), 41, 48),
        ChordBar(8.0, 4.0, (46, 50, 53), 34, 41),
        ChordBar(12.0, 4.0, (48, 52, 55, 58), 36, 43),
        ChordBar(16.0, 4.0, (53, 57, 60), 41, 48),
        ChordBar(20.0, 4.0, (46, 50, 53), 34, 41),
        ChordBar(24.0, 4.0, (53, 57, 60), 41, 48),
        ChordBar(28.0, 4.0, (48, 52, 55, 58), 36, 43),
        ChordBar(32.0, 10.0, (53, 57, 60, 65), 41, 48),
    ),
    phrases=(
        ParodyPhrase(
            start_beat=4.0,
            words=(
                _w("Hakuna", (60, 0.5), (65, 0.5), (69, 0.5)),
                _w("Capybara", (67, 0.5), (65, 0.5), (67, 0.5), (69, 1.5)),
            ),
            display_line="Hakuna Capybara!",
        ),
        ParodyPhrase(
            start_beat=10.0,
            words=(
                _w("What", (65, 0.5)),
                _w("a", (67, 0.5)),
                _w("wonderful", (69, 0.5), (70, 0.5), (69, 0.5)),
                _w("phrase", (67, 1.5)),
            ),
            display_line="What a wonderful phrase!",
        ),
        ParodyPhrase(
            start_beat=18.0,
            words=(
                _w("It", (65, 0.5)),
                _w("means", (67, 0.5)),
                _w("no", (69, 0.5)),
                _w("worries", (70, 0.75), (69, 0.75)),
                _w("for", (67, 0.5)),
                _w("the", (65, 0.5)),
                _w("rest", (67, 0.5)),
                _w("of", (69, 0.5)),
                _w("your", (67, 0.5)),
                _w("days", (65, 1.5)),
            ),
            display_line="It means no worries for the rest of your days!",
        ),
        ParodyPhrase(
            start_beat=28.0,
            words=(
                _w("It's", (60, 0.5)),
                _w("our", (62, 0.5)),
                _w("Capyslop", (65, 0.5), (67, 0.5), (69, 0.5)),
                _w("philosophy", (70, 0.5), (69, 0.5), (67, 0.5), (65, 2.0)),
            ),
            display_line="It's our Capyslop philosophy — Hakuna Capybara!",
        ),
    ),
    hype_cta="No worries for the rest of your days — soak in VC!",
    emoji="🦁",
    studio_lyrics=(
        "Hakuna Capybara! Best soak of your days! "
        "Hakuna Capybara! Warm hot-spring craze!",
        "Drop all your stress in the bubbly warm stream — "
        "just float with an orange and live the pond dream!",
        "Grandpa naps, Pebble peeps, melons floating in the stream!",
        "Hakuna Capybara! Capyslop!",
    ),
)

# ---------------------------------------------------------------------------
# 26. Capyslop Time — G Major (Adventure Time Theme parody)
# ---------------------------------------------------------------------------
ADVENTURETIME_SONG = ParodySong(
    key="adventuretime",
    title="Capyslop Time",
    subtitle="Adventure Time Theme parody",
    original_ref="Adventure Time Theme Song",
    aliases=("adventure", "capytime", "grabfriends", "advtime"),
    key_name="G Major",
    scale_pcs=_G_MAJOR_PCS,
    bpm=126.0,
    total_beats=38.0,
    groove="pop",
    chords=(
        ChordBar(0.0, 4.0, (55, 59, 62), 43, 50),
        ChordBar(4.0, 4.0, (55, 59, 62), 43, 50),
        ChordBar(8.0, 4.0, (50, 54, 57), 50, 45),
        ChordBar(12.0, 4.0, (48, 52, 55), 48, 43),
        ChordBar(16.0, 4.0, (50, 54, 57), 50, 45),
        ChordBar(20.0, 4.0, (55, 59, 62), 43, 50),
        ChordBar(24.0, 4.0, (48, 52, 55), 48, 43),
        ChordBar(28.0, 4.0, (50, 54, 57), 50, 45),
        ChordBar(32.0, 6.0, (55, 59, 62, 67), 43, 50),
    ),
    phrases=(
        ParodyPhrase(
            start_beat=4.0,
            words=(
                _w("Capyslop", (67, 0.5), (69, 0.5), (71, 0.5)),
                _w("Time", (74, 1.0)),
                _w("come", (71, 0.5)),
                _w("on", (69, 0.5)),
                _w("grab", (67, 0.5)),
                _w("your", (69, 0.5)),
                _w("friends", (66, 1.5)),
            ),
            display_line="Capyslop Time, come on grab your friends!",
        ),
        ParodyPhrase(
            start_beat=12.0,
            words=(
                _w("We'll", (64, 0.5)),
                _w("soak", (67, 0.5)),
                _w("to", (69, 0.5)),
                _w("very", (71, 0.5), (69, 0.5)),
                _w("cozy", (67, 0.5), (64, 0.5)),
                _w("ponds", (66, 1.5)),
            ),
            display_line="We'll soak to very cozy ponds!",
        ),
        ParodyPhrase(
            start_beat=20.0,
            words=(
                _w("With", (67, 0.5)),
                _w("Pebble", (69, 0.5), (71, 0.5)),
                _w("the", (69, 0.5)),
                _w("Baby", (67, 0.5), (64, 0.5)),
                _w("and", (67, 0.5)),
                _w("Grandpa", (69, 0.5), (71, 0.5)),
                _w("the", (69, 0.5)),
                _w("Elder", (67, 0.5), (66, 1.0)),
            ),
            display_line="With Pebble the Baby and Grandpa the Elder,",
        ),
        ParodyPhrase(
            start_beat=28.0,
            words=(
                _w("The", (64, 0.5)),
                _w("fun", (67, 0.5)),
                _w("will", (69, 0.5)),
                _w("never", (71, 0.5), (69, 0.5)),
                _w("end", (66, 1.0)),
                _w("Capyslop", (67, 0.5), (69, 0.5), (71, 0.5)),
                _w("Time", (67, 1.5)),
            ),
            display_line="The fun will never end — it's Capyslop Time!",
        ),
    ),
    hype_cta="Come on grab your friends — it's Capyslop Time in VC!",
    emoji="⚔️",
    studio_lyrics=(
        "Capyslop Time, come on grab your friends — we'll soak to very cozy ponds!",
        "With Pebble the Baby and Grandpa the Elder, "
        "the fun will never end, it's Capyslop Time!",
        "Pip builds a raft, Mabel brings the stones, Karen checks the stream!",
        "Grab an orange, hop in voice — it's Capyslop Time!",
    ),
)

# ---------------------------------------------------------------------------
# 27. Under the Pond — C Major (Under the Sea parody)
# ---------------------------------------------------------------------------
UNDERTHESEA_SONG = ParodySong(
    key="underthesea",
    title="Under the Pond",
    subtitle="Under the Sea parody",
    original_ref="The Little Mermaid — Under the Sea",
    aliases=("sea", "mermaid", "calypso", "under-the-sea"),
    key_name="C Major",
    scale_pcs=_C_MAJOR_PCS,
    bpm=138.0,
    total_beats=44.0,
    groove="pop",
    chords=(
        ChordBar(0.0, 4.0, (48, 52, 55), 36, 43),
        ChordBar(4.0, 4.0, (48, 52, 55), 36, 43),
        ChordBar(8.0, 4.0, (47, 50, 55), 43, 38),
        ChordBar(12.0, 4.0, (53, 57, 60), 41, 48),
        ChordBar(16.0, 4.0, (48, 52, 55), 36, 43),
        ChordBar(20.0, 4.0, (53, 57, 60), 41, 48),
        ChordBar(24.0, 4.0, (48, 52, 55), 36, 43),
        ChordBar(28.0, 4.0, (47, 50, 55), 43, 38),
        ChordBar(32.0, 4.0, (53, 57, 60), 41, 48),
        ChordBar(36.0, 8.0, (48, 52, 55, 60), 36, 43),
    ),
    phrases=(
        ParodyPhrase(
            start_beat=4.0,
            words=(
                _w("Under", (67, 0.5), (64, 0.5)),
                _w("the", (60, 0.5)),
                _w("pond", (64, 1.5)),
                _w("under", (67, 0.5), (65, 0.5)),
                _w("the", (62, 0.5)),
                _w("pond", (67, 1.5)),
            ),
            display_line="Under the pond! Under the pond!",
        ),
        ParodyPhrase(
            start_beat=12.0,
            words=(
                _w("Darling", (69, 0.5), (67, 0.5)),
                _w("it's", (65, 0.5)),
                _w("better", (64, 0.5), (65, 0.5)),
                _w("down", (67, 0.5)),
                _w("where", (64, 0.5)),
                _w("it's", (62, 0.5)),
                _w("warmer", (64, 0.5), (60, 1.5)),
            ),
            display_line="Darling it's better down where it's warmer!",
        ),
        ParodyPhrase(
            start_beat=20.0,
            words=(
                _w("While", (65, 0.5)),
                _w("we're", (67, 0.5)),
                _w("devoting", (69, 0.5), (67, 0.5), (65, 0.5)),
                _w("full", (64, 0.5)),
                _w("time", (67, 0.75)),
                _w("to", (64, 0.5)),
                _w("floating", (62, 0.75), (67, 1.0)),
            ),
            display_line="While we're devoting full time to floating,",
        ),
        ParodyPhrase(
            start_beat=30.0,
            words=(
                _w("Under", (67, 0.5), (65, 0.5)),
                _w("the", (64, 0.5)),
                _w("pond", (62, 1.0)),
                _w("with", (64, 0.5)),
                _w("Capyslop", (67, 0.5), (69, 0.5), (72, 2.0)),
            ),
            display_line="Under the pond with Capyslop!",
        ),
    ),
    hype_cta="Darling it's better down where it's warmer — calypso in VC!",
    emoji="🦀",
    studio_lyrics=(
        "Under the pond! Under the pond! "
        "Darling it's better down where it's warmer, take it from me!",
        "Up on the dry land they work all day, out in the sun they type away — "
        "while we're devoting full time to floating under the pond!",
        "The melons play flute, the oranges groove, "
        "even Grandpa's whiskers start to move!",
        "Under the pond with Capyslop!",
    ),
)

# ---------------------------------------------------------------------------
# 28. The Capy Pokey — G Major (The Hokey Pokey parody)
# ---------------------------------------------------------------------------
HOKEYPOKEY_SONG = ParodySong(
    key="hokeypokey",
    title="The Capy Pokey",
    subtitle="The Hokey Pokey parody",
    original_ref="The Hokey Pokey",
    aliases=("pokey", "hokey", "capypokey", "shakeit"),
    key_name="G Major",
    scale_pcs=_G_MAJOR_PCS,
    bpm=122.0,
    total_beats=40.0,
    groove="march",
    chords=(
        ChordBar(0.0, 4.0, (55, 59, 62), 43, 50),
        ChordBar(4.0, 8.0, (55, 59, 62), 43, 50),
        ChordBar(12.0, 8.0, (50, 54, 57, 60), 50, 45),
        ChordBar(20.0, 8.0, (55, 59, 62), 43, 50),
        ChordBar(28.0, 4.0, (48, 52, 55), 48, 43),
        ChordBar(32.0, 4.0, (50, 54, 57, 60), 50, 45),
        ChordBar(36.0, 4.0, (55, 59, 62, 67), 43, 50),
    ),
    phrases=(
        ParodyPhrase(
            start_beat=4.0,
            words=(
                _w("You", (62, 0.5)),
                _w("put", (67, 0.5)),
                _w("your", (67, 0.5)),
                _w("right", (67, 0.5)),
                _w("paw", (67, 0.5)),
                _w("in", (69, 1.0)),
                _w("you", (62, 0.5)),
                _w("take", (67, 0.5)),
                _w("your", (67, 0.5)),
                _w("right", (67, 0.5)),
                _w("paw", (67, 0.5)),
                _w("out", (66, 1.0)),
            ),
            display_line="You put your right paw in, you take your right paw out,",
        ),
        ParodyPhrase(
            start_beat=12.0,
            words=(
                _w("You", (62, 0.5)),
                _w("put", (66, 0.5)),
                _w("your", (66, 0.5)),
                _w("right", (66, 0.5)),
                _w("paw", (66, 0.5)),
                _w("in", (69, 0.75)),
                _w("and", (66, 0.5)),
                _w("splash", (69, 0.5)),
                _w("it", (66, 0.5)),
                _w("all", (67, 0.5)),
                _w("about", (69, 0.5), (67, 1.25)),
            ),
            display_line="You put your right paw in and you splash it all about!",
        ),
        ParodyPhrase(
            start_beat=20.0,
            words=(
                _w("You", (62, 0.5)),
                _w("do", (67, 0.5)),
                _w("the", (67, 0.5)),
                _w("Capy", (67, 0.5), (69, 0.5)),
                _w("Pokey", (71, 0.5), (69, 0.5)),
                _w("and", (67, 0.5)),
                _w("you", (64, 0.5)),
                _w("boop", (67, 0.5)),
                _w("around", (69, 0.5), (67, 1.5)),
            ),
            display_line="You do the Capy Pokey and you boop around!",
        ),
        ParodyPhrase(
            start_beat=28.0,
            words=(
                _w("That's", (64, 0.5)),
                _w("what", (67, 0.5)),
                _w("Capyslop", (69, 0.5), (71, 0.5), (69, 0.5)),
                _w("is", (66, 0.5)),
                _w("all", (69, 0.5)),
                _w("about", (67, 0.5), (67, 2.0)),
            ),
            display_line="That's what Capyslop is all about!",
        ),
    ),
    hype_cta="Do the Capy Pokey and splash it all about in VC!",
    emoji="💃",
    studio_lyrics=(
        "You put your right paw in, you take your right paw out — "
        "you put your right paw in and you splash it all about!",
        "You do the Capy Pokey and you boop your nose around — "
        "that's what it's all about!",
        "You put your orange in! You put your whole capy self in!",
        "Oh, do the Capy Pokey — hop in voice chat, that's what it's all about!",
    ),
)

# ---------------------------------------------------------------------------
# 29. Orange, Whiskers, Paws and Toes — C Major (Head, Shoulders, Knees & Toes)
# ---------------------------------------------------------------------------
HEADSHOULDERS_SONG = ParodySong(
    key="headshoulders",
    title="Orange, Whiskers, Paws and Toes",
    subtitle="Head, Shoulders, Knees and Toes parody",
    original_ref="Head, Shoulders, Knees and Toes",
    aliases=("knees", "toes", "shoulders", "whiskers"),
    key_name="C Major",
    scale_pcs=_C_MAJOR_PCS,
    bpm=124.0,
    total_beats=38.0,
    groove="march",
    chords=(
        ChordBar(0.0, 4.0, (48, 52, 55), 36, 43),
        ChordBar(4.0, 4.0, (48, 52, 55), 36, 43),
        ChordBar(8.0, 4.0, (47, 50, 53, 55), 43, 38),
        ChordBar(12.0, 4.0, (48, 52, 55), 36, 43),
        ChordBar(16.0, 4.0, (47, 50, 53, 55), 43, 38),
        ChordBar(20.0, 4.0, (53, 57, 60), 41, 48),
        ChordBar(24.0, 4.0, (48, 52, 55), 36, 43),
        ChordBar(28.0, 4.0, (47, 50, 53, 55), 43, 38),
        ChordBar(32.0, 6.0, (48, 52, 55, 60), 36, 43),
    ),
    phrases=(
        ParodyPhrase(
            start_beat=4.0,
            words=(
                _w("Orange", (67, 0.5), (67, 0.5)),
                _w("whiskers", (69, 0.5), (67, 0.5)),
                _w("paws", (64, 0.75)),
                _w("and", (62, 0.25)),
                _w("toes", (60, 1.5)),
                _w("paws", (64, 0.75)),
                _w("and", (62, 0.25)),
                _w("toes", (60, 1.5)),
            ),
            display_line="Orange, whiskers, paws and toes, paws and toes!",
        ),
        ParodyPhrase(
            start_beat=12.0,
            words=(
                _w("Orange", (67, 0.5), (67, 0.5)),
                _w("whiskers", (69, 0.5), (67, 0.5)),
                _w("paws", (64, 0.75)),
                _w("and", (62, 0.25)),
                _w("toes", (60, 1.5)),
                _w("paws", (64, 0.75)),
                _w("and", (62, 0.25)),
                _w("toes", (60, 1.5)),
            ),
            display_line="Orange, whiskers, paws and toes, paws and toes!",
        ),
        ParodyPhrase(
            start_beat=20.0,
            words=(
                _w("And", (65, 0.5)),
                _w("round", (65, 0.5)),
                _w("ears", (69, 1.0)),
                _w("and", (67, 0.5)),
                _w("a", (65, 0.5)),
                _w("boop", (64, 0.5)),
                _w("able", (62, 0.5), (64, 0.5)),
                _w("nose", (67, 1.5)),
            ),
            display_line="And round little ears and a boopable nose!",
        ),
        ParodyPhrase(
            start_beat=28.0,
            words=(
                _w("Capyslop", (67, 0.5), (69, 0.5), (67, 0.5)),
                _w("whiskers", (65, 0.5), (64, 0.5)),
                _w("paws", (62, 0.75)),
                _w("and", (64, 0.25)),
                _w("toes", (60, 2.0)),
            ),
            display_line="Capyslop — orange, whiskers, paws and toes!",
        ),
    ),
    hype_cta="Speed it up — orange, whiskers, paws and toes in VC!",
    emoji="🍊",
    studio_lyrics=(
        "Orange, whiskers, paws and toes, paws and toes!",
        "Round little ears and a boopable nose — "
        "orange, whiskers, paws and toes!",
        "Faster now! Grandpa, Pip, Mabel, Pebble, Karen go!",
        "Super fast! Orange, whiskers, paws and toes — Capyslop!",
    ),
)

# ---------------------------------------------------------------------------
# 30. Itsy Bitsy Pebble — G Major (The Itsy Bitsy Spider parody)
# ---------------------------------------------------------------------------
SPIDER_SONG = ParodySong(
    key="spider",
    title="Itsy Bitsy Pebble",
    subtitle="The Itsy Bitsy Spider parody",
    original_ref="The Itsy Bitsy Spider",
    aliases=("itsy", "bitsy", "itsybitsy", "spout"),
    key_name="G Major",
    scale_pcs=_G_MAJOR_PCS,
    bpm=110.0,
    total_beats=38.0,
    groove="sway",
    chords=(
        ChordBar(0.0, 4.0, (55, 59, 62), 43, 50),
        ChordBar(4.0, 6.0, (55, 59, 62), 43, 50),
        ChordBar(10.0, 2.0, (50, 54, 57, 60), 50, 45),
        ChordBar(12.0, 4.0, (55, 59, 62), 43, 50),
        ChordBar(16.0, 4.0, (50, 54, 57, 60), 50, 45),
        ChordBar(20.0, 4.0, (55, 59, 62), 43, 50),
        ChordBar(24.0, 4.0, (48, 52, 55), 48, 43),
        ChordBar(28.0, 4.0, (50, 54, 57, 60), 50, 45),
        ChordBar(32.0, 6.0, (55, 59, 62, 67), 43, 50),
    ),
    phrases=(
        ParodyPhrase(
            start_beat=4.0,
            words=(
                _w("The", (62, 0.5)),
                _w("itsy", (67, 0.5), (67, 0.5)),
                _w("bitsy", (67, 0.5), (69, 0.5)),
                _w("Pebble", (71, 0.75), (71, 0.75)),
                _w("wobbled", (71, 0.5), (69, 0.5)),
                _w("up", (67, 0.5)),
                _w("the", (69, 0.5)),
                _w("spout", (71, 0.75)),
                _w("now", (67, 0.75)),
            ),
            display_line="The itsy bitsy Pebble wobbled up the warm pond spout!",
        ),
        ParodyPhrase(
            start_beat=12.0,
            words=(
                _w("Down", (71, 0.75)),
                _w("came", (72, 0.5)),
                _w("the", (74, 0.75)),
                _w("bubbles", (74, 0.75), (72, 0.5)),
                _w("and", (71, 0.5)),
                _w("splashed", (72, 0.5)),
                _w("him", (74, 0.75)),
                _w("out", (71, 1.5)),
            ),
            display_line="Down came the bubbles and splashed little Pebble out!",
        ),
        ParodyPhrase(
            start_beat=20.0,
            words=(
                _w("Out", (67, 0.75)),
                _w("came", (67, 0.5)),
                _w("the", (69, 0.5)),
                _w("orange", (71, 0.75), (71, 0.5)),
                _w("and", (69, 0.5)),
                _w("warmed", (67, 0.75)),
                _w("the", (69, 0.5)),
                _w("stream", (67, 1.5)),
            ),
            display_line="Out came the orange and warmed up all the stream,",
        ),
        ParodyPhrase(
            start_beat=28.0,
            words=(
                _w("And", (62, 0.5)),
                _w("Pebble", (67, 0.5), (67, 0.5)),
                _w("and", (69, 0.5)),
                _w("Capyslop", (71, 0.5), (69, 0.5), (67, 0.5)),
                _w("splashed", (69, 0.5)),
                _w("again", (66, 0.5), (67, 2.0)),
            ),
            display_line="And Pebble and Capyslop splashed in the pond again!",
        ),
    ),
    hype_cta="Eep, eep! Wobble up the spout with Pebble in VC!",
    emoji="🕷️",
    studio_lyrics=(
        "The itsy bitsy Pebble wobbled up the warm pond spout — eep, eep!",
        "Down came the bubbles and splashed little Pebble out!",
        "Out came the orange and warmed up all the rain, "
        "and the itsy bitsy Pebble wobbled up the spout again!",
        "With Grandpa, Mabel, Pip, Karen, and Capyslop — splash again!",
    ),
)

PARODY_SONGS: tuple[ParodySong, ...] = (
    CLUBHOUSE_SONG,
    ILOVEYOU_SONG,
    BARNEY_THEME_SONG,
    SPONGEBOB_SONG,
    BABYSHARK_SONG,
    WHEELS_SONG,
    BOB_SONG,
    OLDMACDONALD_SONG,
    PHINEAS_SONG,
    POKEMON_SONG,
    DORA_SONG,
    LETITGO_SONG,
    TWINKLE_SONG,
    PAWPATROL_SONG,
    THOMAS_SONG,
    BLUEY_SONG,
    PEPPA_SONG,
    ROWBOAT_SONG,
    HAPPY_SONG,
    BINGO_SONG,
    SCOOBY_SONG,
    TEENTITANS_SONG,
    ARTHUR_SONG,
    BILLNYE_SONG,
    HAKUNA_SONG,
    ADVENTURETIME_SONG,
    UNDERTHESEA_SONG,
    HOKEYPOKEY_SONG,
    HEADSHOULDERS_SONG,
    SPIDER_SONG,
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
    # Soft substring matching for multi-word queries like "spongebob" or "baby shark"
    if "club" in compact or "mickey" in compact:
        return CLUBHOUSE_SONG
    if "loveyou" in compact or "ily" in compact:
        return ILOVEYOU_SONG
    if "barney" in compact or "dino" in compact:
        return BARNEY_THEME_SONG
    if "sponge" in compact or "squarepants" in compact or "pondpants" in compact:
        return SPONGEBOB_SONG
    if "shark" in compact or "doodoo" in compact:
        return BABYSHARK_SONG
    if "wheel" in compact or "bus" in compact:
        return WHEELS_SONG
    if "builder" in compact or "canwefix" in compact or compact.startswith("bob"):
        return BOB_SONG
    if "macdonald" in compact or "mcdonald" in compact or "eieio" in compact:
        return OLDMACDONALD_SONG
    if "phineas" in compact or "ferb" in compact or "104" in compact:
        return PHINEAS_SONG
    if "poke" in compact or "pikachu" in compact or "boopem" in compact:
        return POKEMON_SONG
    if "dora" in compact or "explor" in compact or "swiper" in compact:
        return DORA_SONG
    if "frozen" in compact or "elsa" in compact or "letit" in compact:
        return LETITGO_SONG
    if "twinkle" in compact or "lullaby" in compact or "star" in compact:
        return TWINKLE_SONG
    if "paw" in compact or "patrol" in compact:
        return PAWPATROL_SONG
    if "thomas" in compact or "train" in compact or "engine" in compact:
        return THOMAS_SONG
    if "bluey" in compact or "heeler" in compact or "freeze" in compact:
        return BLUEY_SONG
    if "peppa" in compact or "puddle" in compact:
        return PEPPA_SONG
    if "row" in compact or "boat" in compact:
        return ROWBOAT_SONG
    if "happy" in compact or "knowit" in compact:
        return HAPPY_SONG
    if "bingo" in compact or "capyo" in compact:
        return BINGO_SONG
    if "scoob" in compact or "mystery" in compact:
        return SCOOBY_SONG
    if "titan" in compact:
        return TEENTITANS_SONG
    if "arthur" in compact or "wonderful" in compact:
        return ARTHUR_SONG
    if "billnye" in compact or "science" in compact:
        return BILLNYE_SONG
    if "hakuna" in compact or "matata" in compact or "lion" in compact:
        return HAKUNA_SONG
    if "adventure" in compact or "capytime" in compact:
        return ADVENTURETIME_SONG
    if "underthe" in compact or "mermaid" in compact or "calypso" in compact:
        return UNDERTHESEA_SONG
    if "hokey" in compact or "pokey" in compact:
        return HOKEYPOKEY_SONG
    if "shoulder" in compact or "knees" in compact or "whiskers" in compact:
        return HEADSHOULDERS_SONG
    if "spider" in compact or "itsy" in compact or "bitsy" in compact:
        return SPIDER_SONG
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
