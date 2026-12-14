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
import struct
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


@dataclass(frozen=True, slots=True)
class NoteEvent:
    """Single melodic note (or rest when ``midi == 0``) measured in beats."""

    midi: int
    beats: float


@dataclass(frozen=True, slots=True)
class WordSlot:
    """One spoken/sung word mapped onto its exact sequence of syllable notes."""

    text: str
    notes: tuple[NoteEvent, ...]

    @property
    def beats(self) -> float:
        return sum(n.beats for n in self.notes)


@dataclass(frozen=True, slots=True)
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


@dataclass(frozen=True, slots=True)
class ChordBar:
    """Harmonic accompaniment span in beats."""

    start_beat: float
    beats: float
    chord_midi: tuple[int, ...]
    bass_midi: int
    bass_alt_midi: int


@dataclass(frozen=True, slots=True)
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


_MAJOR_SCALES: dict[str, frozenset[int]] = {
    "C Major": _C_MAJOR_PCS,
    "D Major": _D_MAJOR_PCS,
    "F Major": _F_MAJOR_PCS,
    "G Major": _G_MAJOR_PCS,
}

# Shared 24-voicing harmonic palette: name -> (chord_midi, bass_midi, bass_alt_midi)
_CHORDS: dict[str, tuple[tuple[int, ...], int, int]] = {
    "F": ((53, 57, 60), 41, 48),
    "C": ((48, 52, 55), 36, 43),
    "G": ((55, 59, 62), 43, 50),
    "Ch": ((48, 52, 55), 48, 43),
    "D": ((50, 54, 57), 38, 45),
    "C7": ((48, 52, 55, 58), 36, 43),
    "Dh": ((50, 54, 57), 50, 45),
    "G7": ((47, 50, 53, 55), 43, 38),
    "Bb": ((46, 50, 53), 34, 41),
    "Gl": ((55, 59, 62), 43, 38),
    "A7": ((45, 49, 52, 55), 33, 40),
    "D7": ((50, 54, 57, 60), 50, 45),
    "G8": ((55, 59, 62, 67), 43, 50),
    "Ginv": ((47, 50, 55), 43, 38),
    "C8": ((48, 52, 55, 60), 36, 43),
    "F8": ((53, 57, 60, 65), 41, 48),
    "D8": ((50, 54, 57, 62), 38, 45),
    "Em": ((52, 55, 59), 40, 47),
    "Bm": ((47, 50, 54), 35, 42),
    "Am": ((45, 48, 52), 33, 40),
    "Dm": ((50, 53, 57), 38, 45),
    "Cinv": ((52, 55, 60), 40, 43),
    "Fp": ((53, 57, 60), 41, 41),
    "Gp": ((47, 50, 55), 43, 43),
}


def _parse_score(
    score: str,
) -> tuple[tuple[ChordBar, ...], tuple[ParodyPhrase, ...], tuple[str, ...]]:
    """Compile a lead-sheet block into frozen ChordBars, Phrases, and lyrics."""
    chord_tokens: list[str] = []
    phrases: list[ParodyPhrase] = []
    studio_lyrics: list[str] = []
    cur_start: float | None = None
    cur_display: list[str] = []
    cur_words: list[str] = []
    section = ""

    def flush_phrase() -> None:
        nonlocal cur_start
        if cur_start is None:
            return
        slots = tuple(
            WordSlot(
                text=text,
                notes=tuple(
                    NoteEvent(int(m), float(b))
                    for item in notes_s.split(",")
                    for m, b in (item.split("/"),)
                ),
            )
            for tok in " ".join(cur_words).split()
            for text, notes_s in (tok.rsplit(":", 1),)
        )
        phrases.append(ParodyPhrase(cur_start, slots, " ".join(cur_display)))
        cur_start = None
        cur_display.clear()
        cur_words.clear()

    for raw_line in score.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("chords:"):
            section = "chords"
            chord_tokens.extend(line[7:].split())
        elif line.startswith("@"):
            flush_phrase()
            section = "display"
            beat_s, _, rest = line[1:].partition(" ")
            cur_start = float(beat_s)
            if rest:
                cur_display.append(rest.strip())
        elif line.startswith("notes:"):
            section = "notes"
            cur_words.append(line[6:].strip())
        elif line.startswith(">"):
            flush_phrase()
            section = "lyric"
            studio_lyrics.append(line[1:].strip())
        elif section == "chords":
            chord_tokens.extend(line.split())
        elif section == "display":
            cur_display.append(line)
        elif section == "notes":
            cur_words.append(line)
        elif section == "lyric" and studio_lyrics:
            studio_lyrics[-1] = f"{studio_lyrics[-1]} {line}"
    flush_phrase()

    bars: list[ChordBar] = []
    beat = 0.0
    for tok in chord_tokens:
        name, dur_s = tok.split("*")
        dur = float(dur_s)
        midi, bass, alt = _CHORDS[name]
        bars.append(ChordBar(beat, dur, midi, bass, alt))
        beat += dur
    return tuple(bars), tuple(phrases), tuple(studio_lyrics)


def _song(
    key: str,
    title: str,
    subtitle: str,
    original_ref: str,
    aliases: tuple[str, ...],
    key_name: str,
    bpm: float,
    total_beats: float,
    groove: GrooveKind,
    emoji: str,
    hype_cta: str,
    score: str,
) -> ParodySong:
    chords, phrases, studio_lyrics = _parse_score(score)
    return ParodySong(
        key=key,
        title=title,
        subtitle=subtitle,
        original_ref=original_ref,
        aliases=aliases,
        key_name=key_name,
        scale_pcs=_MAJOR_SCALES[key_name],
        bpm=bpm,
        total_beats=total_beats,
        groove=groove,
        chords=chords,
        phrases=phrases,
        hype_cta=hype_cta,
        emoji=emoji,
        studio_lyrics=studio_lyrics,
    )


CLUBHOUSE_SONG = _song(
    "clubhouse",
    "Capyslop Clubhouse",
    "Mickey Mouse Clubhouse Theme parody",
    "https://www.youtube.com/watch?v=57oU-xqiXek",
    ("mickey", "club", "capyslop", "mmch"),
    "D Major",
    126.0,
    46.0,
    "pop",
    "🏠",
    "Come inside the Capyslop Clubhouse — hop in VC and play!",
    """
    chords: D*4 D*4 A7*2 D*2 D*2 Gl*2 A7*2 D*2 Gl*2 D*2 A7*2 D*2 Gl*2 D*2 A7*2 D*2
      D*2 Gl*2 A7*2 D8*4
    @4 Cappa, Sloppa, Capyslop!
    notes: Cappa:69/.75,66/.75 Sloppa:69/.75,66/.75 Capyslop:66/.75,64/.75,62/1.5
    @12 C-A-P-Y, S-L-O-P, Capyslop!
    notes: C:62/.5 A:64/.5 P:66/.5 Y:69/.75 S:71/.5 L:69/.5 O:67/.5 P:66/.75
      Capyslop:64/.5,66/.5,62/1.5
    @20 It's the Capyslop Clubhouse!
    notes: It's:62/.5 the:64/.5 Capyslop:67/.5,71/.5,69/.5 Clubhouse:66/.5,62/1
    @24 Join the call, it's fun inside!
    notes: Join:64/.5 the:66/.5 call:67/.75 it's:64/.25 fun:66/.5 inside:64/.5,62/1
    @28 It's the Capyslop Clubhouse!
    notes: It's:62/.5 the:64/.5 Capyslop:67/.5,71/.5,69/.5 Clubhouse:66/.5,62/1
    @32 Come play Capyslop tonight!
    notes: Come:64/.5 play:66/.5 Capyslop:67/.5,69/.5,67/.5 tonight:66/.5,62/1
    @36 C-A-P-Y, S-L-O-P, Capyslop!
    notes: C:62/.5 A:64/.5 P:66/.5 Y:69/.75 S:71/.5 L:69/.5 O:67/.5 P:66/.75
      Capyslop:64/.5,66/.5,62/1.5
    > Hey everybody! It's me, Capyslop! Wanna come inside my Clubhouse?
    > Cappa, Sloppa, Capyslop! • C-A-P-Y, S-L-O-P! (That's me!)
    > It's the Capyslop Clubhouse — come inside, it's fun inside!
    > Roll call: Grandpa, Pip, Mabel, Pebble, Karen & Capyslop!
    > Hop in voice, come play tonight!
    """,
)

ILOVEYOU_SONG = _song(
    "iloveyou",
    "I Love You (Capy Edition)",
    'Barney "I Love You" parody',
    'Barney & Friends — "I Love You" (This Old Man)',
    ("ily", "love", "barney-love", "barneylove"),
    "C Major",
    108.0,
    38.0,
    "sway",
    "💜",
    "Warm pond vibes — come hang out with the capy family in VC!",
    """
    chords: C*4 C*4 C*4 F*2 Cinv*2 G7*4 C*4 C*2 Fp*1 Gp*1 G7*4 G7*2 C8*4
    @4 I love you, capy too,
    notes: I:67/1 love:64/1 you:67/2 capy:67/1,64/1 too:67/2
    @12 We're a capy family,
    notes: We're:69/1 a:67/1 capy:65/1,64/1 family:62/1,64/1,65/2
    @20 With a great big boop and an orange just for you,
    notes: With:64/.5 a:65/.5 great:67/1 big:60/1 boop:60/1 and:60/.5 an:60/.5
      orange:60/.5,62/.5 just:64/.5 for:65/.5 you:67/1
    @28 Won't you love this capy too!
    notes: Won't:67/1 you:62/1 love:62/1 this:65/1 capy:64/1,62/1 too:60/2
    > I love Capy, Capy loves me — we're a warm pond family,
    > With a great big boop and an orange just for you,
    > Capy loves you, you love me — best pond friends like friends should be,
    > With a cozy soak and a melon just for you, won't you love this Capy too!
    """,
)

BARNEY_THEME_SONG = _song(
    "barney",
    "Barney Theme (Capy Edition)",
    "Barney Theme Song parody",
    "Barney & Friends Theme Song (Yankee Doodle)",
    ("barney-theme", "theme", "dinosaur", "dino"),
    "F Major",
    114.0,
    38.0,
    "march",
    "🦕",
    "A capyslop sensation — jump in VC and play with Capy!",
    """
    chords: F*4 F*2 C7*2 F*2 C7*2 F*2 Bb*2 C7*2 F*2 Bb*4 F*4 Bb*4 C7*2 F8*4
    @4 Capy is a water pig from our imagination,
    notes: Capy:65/.5,65/.5 is:67/.5 a:69/.5 water:65/.5,69/.5 pig:67/.5 from:60/.5
      our:65/.5 imagination:65/.5,67/.5,69/.5,65/1,64/.5
    @11.5 And when he's chill he's what we call a capyslop sensation!
    notes: And:60/.5 when:65/.5 he's:65/.5 chill:67/.5 he's:69/.5 what:70/.5
      we:69/.5 call:67/.5 a:65/.5 capyslop:64/.5,60/.5,62/.5
      sensation:64/.5,65/1,65/1
    @20 Capy comes to play with us whenever we may need him,
    notes: Capy:62/.75,64/.25 comes:62/.5 to:60/.5 play:62/.5 with:64/.5 us:65/1
      whenever:60/.5,62/.5,60/.5 we:58/.5 may:57/.5 need:60/.5 him:60/1
    @28 Capy can be your friend too if you just play capyslop!
    notes: Capy:62/.75,64/.25 can:62/.5 be:60/.5 your:62/.5 friend:64/.5 too:65/.5
      if:62/.5 you:60/.5 just:65/.5 play:64/.5 capyslop:67/.5,65/1,65/1
    > Capy is a water pig from our imagination — a Capyslop sensation!
    > Capy's friends are big and small, they hop in voice to hang out,
    > Capy shows us lots of games, Wordles, art, and cozy Discord chatter!
    > Capy comes to play with us whenever we may need him — come and feed him!
    """,
)

SPONGEBOB_SONG = _song(
    "spongebob",
    "Capyslop Pondpants",
    "SpongeBob SquarePants Theme parody",
    "SpongeBob SquarePants Theme Song (Blow the Man Down)",
    ("sponge", "squarepants", "pondpants", "pineapple"),
    "G Major",
    118.0,
    46.0,
    "march",
    "🧽",
    "Aye-aye, Grandpa — drop anchor in VC with Capyslop Pondpants!",
    """
    chords: G*4 G*4 D7*2.5 G*3.5 G*4 D7*5.5 G*3.5 D7*3 G*4 G*3 Ch*2 D7*1.5 G8*5.5
    @4 Who soaks in a hot spring right under the tree?
    notes: Who:62/.5 soaks:67/.75 in:69/.25 a:71/.5 hot:67/.5 spring:64/.5
      right:67/.5 under:69/.5,66/.5 the:62/.5 tree:67/1.5
    @10.5 Capyslop Pondpants!
    notes: Capyslop:71/.5,69/.5,67/.5 Pondpants:69/.75,67/1.25
    @14 Round and brown and sleepy is he!
    notes: Round:62/.5 and:67/.5 brown:69/.5 and:71/.5 sleepy:69/.5,67/.5 is:66/.5
      he:62/1.5
    @19.5 Capyslop Pondpants!
    notes: Capyslop:69/.5,67/.5,66/.5 Pondpants:67/.75,62/1.25
    @23.5 If cozy pond nonsense be something you wish!
    notes: If:62/.5 cozy:67/.5,69/.5 pond:71/.5 nonsense:71/.5,69/.5 be:67/.5
      something:69/.5,66/.5 you:62/.5 wish:67/1.5
    @30 Capyslop Pondpants!
    notes: Capyslop:71/.5,69/.5,67/.5 Pondpants:69/.75,67/1.25
    @34 Then hop in the voice chat and flop like a fish!
    notes: Then:62/.5 hop:67/.5 in:69/.5 the:71/.5 voice:72/.5 chat:71/.5 and:69/.5
      flop:67/.5 like:66/.5 a:69/.5 fish:67/1.5
    @40.5 Capyslop Pondpants!
    notes: Capyslop:71/.5,69/.5,67/.5 Pondpants:74/.75,67/1.25
    > Are ya ready, chat?! (Aye-aye, Grandpa!) I can't hear you! (AYE-AYE, GRANDPA!)
    > Who soaks in a hot spring right under the tree? CAPYSLOP PONDPANTS!
    > Round and brown and sleepy is he! CAPYSLOP PONDPANTS!
    > If cozy pond nonsense be something you wish — hop in the voice chat and flop
      like a fish!
    > Capyslop Pondpants! Capyslop Pondpants! Capyslop... PONDPANTS!
    """,
)

BABYSHARK_SONG = _song(
    "babyshark",
    "Capy Shark",
    "Baby Shark parody",
    "Baby Shark (Campfire / Pinkfong tune)",
    ("shark", "doodoo", "capyshark", "baby-shark"),
    "G Major",
    116.0,
    38.0,
    "pop",
    "🦈",
    "Doo-doo doo-doo — swim into VC with the Capy family!",
    """
    chords: G*4 G*4 Ch*4 Em*4 Dh*4 G*4 Ch*4 Em*3 Dh*3 G8*4
    @4 Pebble Capy, doo-doo, doo-doo, doo-doo!
    notes: Pebble:62/.5,64/.5 Capy:67/.5,67/.5 doo:67/.5 doo:67/.5 doo:67/.5
      doo:67/.5 doo:67/.5 doo:67/1.5
    @12 Mabel Capy, doo-doo, doo-doo, doo-doo!
    notes: Mabel:62/.5,64/.5 Capy:67/.5,67/.5 doo:67/.5 doo:67/.5 doo:67/.5
      doo:67/.5 doo:67/.5 doo:67/1.5
    @20 Grandpa Capy, doo-doo, doo-doo, doo-doo!
    notes: Grandpa:62/.5,64/.5 Capy:67/.5,67/.5 doo:67/.5 doo:67/.5 doo:67/.5
      doo:67/.5 doo:67/.5 doo:67/1.5
    @28 Capyslop in voice chat, boop that nose now!
    notes: Capyslop:62/.5,64/.5,67/.5 in:67/.5 voice:67/.5 chat:67/.5 boop:67/.5
      that:67/.5 nose:66/.5 now:67/1.5
    > Pebble Capy, doo-doo, doo-doo, doo-doo! (Eep, eep!)
    > Mabel Capy, doo-doo, doo-doo, doo-doo! • Pip the Maker, doo-doo, doo-doo,
      doo-doo!
    > Karen Inspector, doo-doo, doo-doo, doo-doo! • Grandpa Capy, doo-doo, doo-doo,
      doo-doo!
    > Let's go soak! Boop the nose! Capyslop in voice chat — that's the end!
    """,
)

WHEELS_SONG = _song(
    "wheels",
    "The Capys in the Pond",
    "The Wheels on the Bus parody",
    "The Wheels on the Bus",
    ("bus", "wheelsonthebus", "pond-bus"),
    "F Major",
    112.0,
    38.0,
    "march",
    "🚌",
    "Splash, splash, splash — climb aboard the Capyslop pond bus!",
    """
    chords: F*4 F*6 C7*2 C7*4 F*4 F*6 C7*2 C7*4 F8*6
    @4 The capys in the pond go splash, splash, splash,
    notes: The:60/.5 capys:65/.5,65/.5 in:65/.5 the:69/.5 pond:72/.5 go:69/.5
      splash:65/1 splash:67/1 splash:64/1.5
    @12 Splash, splash, splash! Splash, splash, splash!
    notes: Splash:67/1 splash:64/1 splash:60/1 splash:69/1 splash:67/1 splash:65/1
    @20 The orange on his head goes bob, bob, bob,
    notes: The:60/.5 orange:65/.5,65/.5 on:65/.5 his:69/.5 head:72/.5 goes:69/.5
      bob:65/1 bob:67/1 bob:64/1.5
    @28 All through the voice chat!
    notes: All:67/1 through:64/1 the:60/1 voice:69/1 chat:65/2
    > The capys in the pond go splash, splash, splash — all through the voice chat!
    > The orange on his head goes bob, bob, bob — never gonna drop!
    > Pip's brass gears go clank, clank, clank • Pebble's tiny paws go eep, eep,
      eep!
    > Karen with her clipboard goes check, check, check • Grandpa in the tub goes
      zzz, zzz, zzz!
    """,
)

BOB_SONG = _song(
    "bob",
    "Pip the Capy",
    "Bob the Builder Theme parody",
    "Bob the Builder — Can We Fix It?",
    ("builder", "pip", "canwefixit", "bobthebuilder"),
    "C Major",
    128.0,
    40.0,
    "pop",
    "🔧",
    "Can we build a cozier pond? Yes we can — hop in VC!",
    """
    chords: C*4 C*2 F*2 G7*2 C*2 G7*2 C*2 F*4 G7*4 C*4 F*4 G7*4 C8*4
    @4 Pip the Capy — can we build it?
    notes: Pip:67/.5 the:64/.5 Capy:60/.75,62/.75 can:64/.5 we:65/.5 build:67/.75
      it:64/1.25
    @10 Pip the Capy — yes we can!
    notes: Pip:67/.5 the:64/.5 Capy:60/.75,62/.75 yes:64/.5 we:62/.5 can:60/1.5
    @16 Grandpa, Mabel, Pebble, Karen too!
    notes: Grandpa:65/.5,67/.5 Mabel:69/.5,67/.5 Pebble:65/.5,64/.5
      Karen:62/.5,64/.5 too:67/2
    @24 Hop in voice chat with the capy crew!
    notes: Hop:64/.5 in:65/.5 voice:67/.5 chat:69/.5 with:67/.5 the:65/.5
      capy:64/.5,62/.5 crew:60/2
    @32 Capyslop crew — yes we can!
    notes: Capyslop:67/.5,69/.5,67/.5 crew:64/1 yes:62/.5 we:64/.5 can:60/2
    > Pip the Capy! Can we build it? Pip the Capy! YES WE CAN!
    > Grandpa, Mabel, Pebble, Karen too — building hot tubs with the Capyslop crew!
    > Brass goggles gleaming and a soggy sketch pad, tinkering contraptions till the
      pond's super rad!
    > Pip the Capy! Can we fix it? Pip the Capy! YES WE CAN!
    """,
)

OLDMACDONALD_SONG = _song(
    "oldmacdonald",
    "Old Capyslop Had a Pond",
    "Old MacDonald Had a Farm parody",
    "Old MacDonald Had a Farm",
    ("macdonald", "farm", "eieio", "old-macdonald"),
    "G Major",
    116.0,
    38.0,
    "march",
    "🌾",
    "E-I-E-I-O — come visit Old Capyslop's pond in VC!",
    """
    chords: G*4 G*2 Ch*2 D7*2 G*2 G*2 Ch*2 D7*2 G*2 G*8 G*2 Ch*2 D7*2 G8*4
    @4 Old Capyslop had a pond, E-I-E-I-O!
    notes: Old:67/.5 Capyslop:67/.5,67/.5,62/.5 had:64/.5 a:64/.5 pond:62/1 E:71/.5
      I:71/.5 E:69/.5 I:69/.5 O:67/1.5
    @12 And in that pond he had some slop, E-I-E-I-O!
    notes: And:62/.5 in:67/.5 that:67/.5 pond:67/.5 he:62/.5 had:64/.5 some:64/.5
      slop:62/1 E:71/.5 I:71/.5 E:69/.5 I:69/.5 O:67/1
    @20 With a boop-boop here and a splash-splash there!
    notes: With:62/.5 a:62/.5 boop:67/.5 boop:67/.5 here:67/1 and:62/.5 a:62/.5
      splash:67/.5 splash:67/.5 there:67/1
    @28 Old Capyslop had a pond, E-I-E-I-O!
    notes: Old:67/.5 Capyslop:67/.5,67/.5,62/.5 had:64/.5 a:64/.5 pond:62/1 E:71/.5
      I:71/.5 E:69/.5 I:69/.5 O:67/1.5
    > Old Capyslop had a pond, E-I-E-I-O! And in that pond he had some slop,
      E-I-E-I-O!
    > With a boop-boop here and a splash-splash there, here a boop, there a splash,
      orange in the air!
    > And in that pond he had a Pebble (eep-eep!), a Pip (clank-clank!), and Karen
      (hmph-hmph!)
    > Old Capyslop had a pond, E-I-E-I-O — hop in voice and say hello!
    """,
)

PHINEAS_SONG = _song(
    "phineas",
    "104 Days of Capy Vacation",
    "Phineas and Ferb Theme parody",
    "Phineas and Ferb — Today Is Gonna Be a Great Day",
    ("ferb", "summer", "104days", "vacation"),
    "D Major",
    156.0,
    48.0,
    "pop",
    "🚀",
    "Karen, Pip and Capyslop are making a title sequence — hop in VC!",
    """
    chords: D*4 D*4 Gl*3 A7*3 D*4 Bm*3 Gl*3 A7*4 D*4 Gl*4 A7*4 Gl*4 D8*4
    @4 There's a hundred and four days of capy vacation,
    notes: There's:62/.5 a:64/.5 hundred:66/.5,67/.5 and:69/.5 four:69/.5 days:71/.5
      of:69/.5 capy:67/.5,66/.5 vacation:64/.5,66/.5,62/1.5
    @14 And work comes along just to end it,
    notes: And:62/.5 work:66/.5 comes:67/.5 along:69/.5,71/.5 just:69/.5 to:67/.5
      end:66/.75 it:64/1.25
    @24 Like maybe building a hot tub or booping a nose!
    notes: Like:69/.75 maybe:71/.75,74/1.5 building:71/.5,69/.5 a:67/.5 hot:66/.5
      tub:67/1 or:64/.5 booping:66/.5,67/.5 a:69/.5 nose:66/1.5
    @36 Stick with Capyslop, we're gonna soak it all!
    notes: Stick:64/.5 with:66/.5 Capyslop:67/.5,69/.5,71/.5 we're:69/.5
      gonna:67/.5,66/.5 soak:64/.5 it:66/.5 all:62/2
    > There's a hundred and four days of capy vacation, and chores come along just
      to end it!
    > Like maybe building a hot tub, or juggling an orange, or climbing up Grandpa's
      big chair!
    > Finding a pebble that doesn't exist, or giving a melon a glare!
    > So stick with us 'cause Pip and Capyslop are gonna soak it all! (GRANDPA!)
    """,
)

POKEMON_SONG = _song(
    "pokemon",
    "Gotta Boop 'Em All",
    "Pokémon Theme Song parody",
    "Pokémon Theme (Gotta Catch 'Em All)",
    ("poke", "boopemall", "gottacatch", "pikachu"),
    "C Major",
    144.0,
    44.0,
    "pop",
    "⚡",
    "I choose you, Capyslop — jump in VC and boop 'em all!",
    """
    chords: Am*4 Am*4 Ginv*3 F*3 F*4 Ginv*3 Am*3 C*4 Ginv*3 F*3 F*3 Ginv*3 C8*4
    @4 I wanna be the very chill, like no pig ever was,
    notes: I:64/.5 wanna:64/.5,64/.5 be:64/.5 the:64/.5 very:62/.5,60/.5
      chill:64/1.5 like:60/.5 no:62/.5 pig:64/.5 ever:65/.5,64/.5 was:62/1.5
    @14 To boop them is my real test, to soak them is my cause!
    notes: To:65/.5 boop:67/.5 them:69/.5 is:67/.5 my:65/.5 real:64/.75 test:62/1.25
      to:64/.5 soak:65/.5 them:67/.5 is:64/.5 my:62/.5 cause:60/1.5
    @24 Capyslop! Gotta boop 'em all!
    notes: Capyslop:67/.75,69/.75,72/1.5 gotta:69/.5,67/.5 boop:64/.5 em:65/.5
      all:67/2
    @34 It's you and me in the pond with Capyslop!
    notes: It's:65/.5 you:67/.5 and:69/.5 me:67/1 in:65/.5 the:64/.5 pond:62/.5
      with:64/.5 Capyslop:67/.5,69/.5,72/2
    > I wanna be the very chill, like no pig ever was — to boop them is my real
      test, to soak them is my cause!
    > I will wander through the pond, searching far and wide — every orange on my
      head, the warmth that is inside!
    > CAPYSLOP! Gotta boop 'em all! It's you and me, in the voice chat destiny!
    > CAPYSLOP! Oh, you're my best friend in a warm spring we defend — gotta boop
      'em all!
    """,
)

DORA_SONG = _song(
    "dora",
    "Capy the Explorer",
    "Dora the Explorer Theme parody",
    "Dora the Explorer Theme Song",
    ("explorer", "backpack", "swiper", "doratheexplorer"),
    "G Major",
    124.0,
    40.0,
    "pop",
    "🎒",
    "Come on, vamanos — grab Mabel's satchel and hop in VC!",
    """
    chords: G*4 G*4 Ch*2 Dh*2 G*2 Ch*2 Dh*2 G*2 Ch*4 G*3 Dh*3 Ch*3 Dh*3 G8*4
    @4 Ca-Ca-Ca-Ca-Capyslop! Ca-Ca-Capyslop!
    notes: Ca:67/.5 Ca:67/.5 Ca:69/.5 Ca:71/.5 Capyslop:74/.5,71/.5,67/1.5 Ca:67/.5
      Ca:69/.5 Capyslop:71/.5,69/.5,67/1
    @12 Capy! Capy! Capy the Explorer!
    notes: Capy:71/.75,69/.75 Capy:67/.75,64/.75 Capy:67/.5,69/.5 the:71/.5
      Explorer:72/.5,71/.5,67/1.5
    @20 Mabel's satchel packed with melons — come on, vamanos!
    notes: Mabel's:64/.5,67/.5 satchel:69/.5,67/.5 packed:71/.5 with:69/.5
      melons:67/.5,64/.5 come:67/.5 on:69/.5 vamanos:71/.5,69/.5,66/1.5
    @30 Everybody let's go in the pond with Capyslop!
    notes: Everybody:67/.5,69/.5,71/.5,69/.5 let's:67/.5 go:69/1 in:66/.5 the:67/.5
      pond:71/.5 with:69/.5 Capyslop:67/.5,69/.5,67/1.5
    > Ca-Ca-Ca-Ca-Capyslop! Capy! Capy! Capy the Explorer!
    > Mabel's satchel packed with melons, Pip's got gadgets, Pebble's ready — come
      on, vamanos!
    > Everybody let's go! Come on let's get to it, I know that we can soak it!
    > Where are we going? (THE HOT SPRING!) Say it louder! (CAPYSLOP!)
    """,
)

LETITGO_SONG = _song(
    "letitgo",
    "Let It Soak",
    'Frozen "Let It Go" parody',
    'Frozen — "Let It Go"',
    ("frozen", "elsa", "letitsoak", "let-it-go"),
    "F Major",
    132.0,
    44.0,
    "sway",
    "❄️",
    "The warm pond never bothered Capyslop anyway — belt it out in VC!",
    """
    chords: F*4 F*4 C*3 Dm*3 Bb*4 F*3 C*3 Dm*4 Bb*3 C*3 Bb*3 C*3 F8*4
    @4 Let it soak, let it soak!
    notes: Let:65/.75 it:67/.75 soak:69/2 let:65/.75 it:67/.75 soak:72/2.5
    @14 Can't hold this capy back anymore!
    notes: Can't:69/.75 hold:67/.75 this:65/.5 capy:67/.75,69/.75 back:70/1
      anymore:69/.75,67/.75,65/2
    @24 Let it soak — balance that orange by the shore!
    notes: Let:65/.75 it:67/.75 soak:72/2 balance:70/.75,69/.75 that:67/.5
      orange:65/.75,67/.75 by:69/.5 the:67/.5 shore:65/1.5
    @34 The warm pond never bothered Capyslop anyway!
    notes: The:62/.5 warm:65/.75 pond:67/.75 never:69/.5,70/.5
      bothered:69/.75,67/.75 Capyslop:65/.5,64/.5,62/.5 anyway:64/.5,65/1.5,65/1
    > Let it soak, let it soak! Can't hold this capy back anymore!
    > Let it soak, let it soak! Balance that orange and chill by the shore!
    > I don't care what Karen's clipboard's going to say — let the bubbles rage on!
    > The warm pond never bothered Capyslop anyway!
    """,
)

TWINKLE_SONG = _song(
    "twinkle",
    "Twinkle, Twinkle, Capyslop",
    "Twinkle, Twinkle, Little Star parody",
    "Twinkle, Twinkle, Little Star",
    ("star", "lullaby", "twinklestar", "bedtime"),
    "C Major",
    102.0,
    38.0,
    "sway",
    "⭐",
    "Cozy bedtime pond vibes — drift into VC with Capyslop!",
    """
    chords: C*4 C*4 F*2 C*2 F*2 C*2 G7*2 C*2 C*2 F*2 C*2 G7*2 C*2 F*2 G7*2 C8*4
    @4 Twinkle, twinkle, Capyslop,
    notes: Twinkle:60/1,60/1 twinkle:67/1,67/1 Capyslop:69/1,69/1,67/2
    @12 With an orange right on top!
    notes: With:65/1 an:65/1 orange:64/1,64/1 right:62/1 on:62/1 top:60/2
    @20 Soaking warm inside the stream,
    notes: Soaking:67/1,67/1 warm:65/1 inside:65/1,64/1 the:64/1 stream:62/2
    @28 Floating in a melon dream!
    notes: Floating:60/1,60/1 in:67/1 a:67/1 melon:69/1,69/1 dream:60/2
    > Twinkle, twinkle, Capyslop — with an orange right on top!
    > Soaking warm inside the stream, floating in a melon dream!
    > Grandpa snores and Pebble peeps, Mabel's shiny button sleeps,
    > Twinkle, twinkle, Capyslop — please don't let the citrus drop!
    """,
)

PAWPATROL_SONG = _song(
    "pawpatrol",
    "Capy Patrol",
    "PAW Patrol Theme parody",
    "PAW Patrol Theme Song",
    ("paw", "patrol", "capypatrol", "paw-patrol"),
    "G Major",
    148.0,
    44.0,
    "pop",
    "🐾",
    "No pond's too big, no pig's too small — roll into VC!",
    """
    chords: G*4 G*4 Ch*4 Dh*4 G*4 Ch*4 Em*4 Dh*4 Ch*4 Dh*4 G8*4
    @4 Capy Patrol, Capy Patrol, we'll be there on the double!
    notes: Capy:67/.5,69/.5 Patrol:71/.5,74/1 Capy:67/.5,69/.5 Patrol:71/.5,74/1
      we'll:72/.5 be:71/.5 there:69/.5 on:67/.5 the:69/.5 double:71/.5,67/1
    @14 No pond's too big, no pig's too small!
    notes: No:67/.5 pond's:69/.5 too:71/.5 big:74/1 no:72/.5 pig's:71/.5 too:69/.5
      small:67/1.5
    @22 Grandpa, Pip, Mabel, Pebble, Karen too!
    notes: Grandpa:64/.5,67/.5 Pip:69/.5 Mabel:71/.5,69/.5 Pebble:67/.5,66/.5
      Karen:67/.5,69/.5 too:71/1.5
    @32 Capyslop Patrol, we're on a roll!
    notes: Capyslop:67/.5,69/.5,71/.5 Patrol:74/.75,71/.75 we're:69/.5 on:67/.5
      a:69/.5 roll:67/2
    > Capy Patrol, Capy Patrol, we'll be there on the double!
    > Whenever there's a chilly tub right in the voice chat — Grandpa and his capy
      crew will splash in and fix that!
    > Pip, Mabel, Pebble, Karen, Capyslop too — no pond's too big, no pig's too
      small!
    > Capy Patrol, we're on a roll!
    """,
)

THOMAS_SONG = _song(
    "thomas",
    "Capy the Pond Engine",
    "Thomas & Friends Roll Call parody",
    "Thomas & Friends — Engine Roll Call",
    ("train", "engine", "choochoo", "thomasandfriends"),
    "F Major",
    130.0,
    42.0,
    "march",
    "🚂",
    "All aboard the Capyslop express — toot-toot into VC!",
    """
    chords: F*4 F*4 Bb*4 C7*4 F*4 Bb*4 F*4 C7*4 Bb*4 F8*6
    @4 They're two, they're four, they're six, they're eight,
    notes: They're:60/.5 two:65/.5 they're:65/.5 four:67/.5 they're:67/.5 six:69/.5
      they're:69/.5 eight:70/1.5
    @11 Soaking hot tubs, feeling great!
    notes: Soaking:69/.5,67/.5 hot:65/.5 tubs:64/.5 feeling:67/.5,69/.5 great:65/2
    @18 Orange and melon, steam and chat,
    notes: Orange:65/.5,67/.5 and:69/.5 melon:70/.5,69/.5 steam:67/.5 and:65/.5
      chat:69/1.5
    @28 Round and chill and cozy too — Capyslop!
    notes: Round:67/.5 and:65/.5 chill:64/.5 and:62/.5 cozy:65/.5,67/.5 too:69/1
      Capyslop:72/.5,69/.5,65/2
    > They're two, they're four, they're six, they're eight — soaking hot tubs,
      feeling great!
    > Orange and melon, steam and chat — all with different snacks to grab!
    > Grandpa's the wise one, Pip makes the steam, Mabel keeps stones shining clean!
    > Pebble squeaks and Karen checks the crew — Capyslop and his friends,
      toot-toot!
    """,
)

BLUEY_SONG = _song(
    "bluey",
    "Capy! (Pond Dance)",
    "Bluey Theme Song parody",
    "Bluey Theme Song (Freeze Dance)",
    ("dance", "freeze", "heeler", "bluey-theme"),
    "C Major",
    128.0,
    40.0,
    "pop",
    "🟦",
    "Freeze! Don't move until you hop into VC with Capyslop!",
    """
    chords: C*4 F*4 C*4 Ginv*4 C*4 F*4 C*4 Ginv*4 F*4 C8*4
    @4 Grandpa! ... Karen!
    notes: Grandpa:67/.75,64/1.25 Karen:69/.75,65/1.25
    @12 Mabel! ... Pip!
    notes: Mabel:67/.75,64/1.25 Pip:72/2
    @20 Pebble! ... Orange!
    notes: Pebble:69/.75,67/1.25 Orange:64/.75,67/1.25
    @30 CAPYSLOP!
    notes: Capyslop:67/.75,69/.75,72/2.5
    > GRANDPA! ... KAREN! ... MABEL! ... PIP!
    > PEBBLE! ... ORANGE! ... MELON!
    > CAPYSLOP!
    """,
)

PEPPA_SONG = _song(
    "peppa",
    "Capyslop the Water Pig",
    "Peppa Pig Theme parody",
    "Peppa Pig Theme & Muddy Puddles",
    ("pig", "puddles", "peppapig", "waterpig"),
    "G Major",
    122.0,
    40.0,
    "march",
    "🐷",
    "Put on your orange and jump in warm hot springs in VC!",
    """
    chords: G*4 G*4 Ch*4 Dh*4 G*4 Ch*4 Dh*4 G*4 Dh*4 G8*4
    @4 I'm Capyslop the water pig!
    notes: I'm:67/.5 Capyslop:71/.5,69/.5,67/.5 the:64/.5 water:67/.5,69/.5
      pig:71/1.5
    @12 This is little Pebble and Grandpa!
    notes: This:69/.5 is:67/.5 little:66/.5,64/.5 Pebble:62/.75,67/1.25 and:69/.5
      Grandpa:71/.5,67/1
    @20 Jumping up and down in warm hot springs!
    notes: Jumping:67/.5,69/.5 up:71/.5 and:69/.5 down:67/.5 in:64/.5 warm:67/.5
      hot:69/.5 springs:71/1.5
    @30 Everyone loves soaking in Capyslop!
    notes: Everyone:71/.5,69/.5,67/.5 loves:69/.5 soaking:67/.5,66/.5 in:64/.5
      Capyslop:67/.5,69/.5,67/1.5
    > Hello! I'm Capyslop the water pig! This is little Pebble, this is Mabel, this
      is Pip, and this is Grandpa!
    > Jumping up and down in warm hot springs — splash, splash, splash!
    > If you jump in warm hot springs, you must wear an orange on your head!
    > Everyone loves jumping up and down in Capyslop's pond!
    """,
)

ROWBOAT_SONG = _song(
    "rowboat",
    "Row, Row, Row Your Tub",
    "Row, Row, Row Your Boat parody",
    "Row, Row, Row Your Boat",
    ("row", "boat", "tub", "rowyourboat"),
    "C Major",
    118.0,
    38.0,
    "sway",
    "🚣",
    "Merrily, merrily — float down the voice chat stream!",
    """
    chords: C*4 C*8 C*4 G7*4 C*8 G7*4 C8*6
    @4 Row, row, row your tub,
    notes: Row:60/1.5 row:60/1.5 row:60/1 your:62/.5 tub:64/1.5
    @11 Gently down the stream!
    notes: Gently:64/1,62/.5 down:64/1 the:65/.5 stream:67/2.5
    @18 Merrily, merrily, Capyslop floating,
    notes: Merrily:72/.5,72/.5,72/.5 merrily:67/.5,67/.5,67/.5
      Capyslop:64/.5,64/.5,64/.5 floating:60/.75,60/.75
    @26 Life is a melon dream!
    notes: Life:67/1 is:65/.5 a:64/.5 melon:62/1,64/.5 dream:60/2.5
    > Row, row, row your tub, gently down the stream!
    > Merrily, merrily, merrily, merrily, life is a melon dream!
    > Row, row, row your tub, right past Grandpa's dock — if you see a Capyslop,
      don't forget to boop!
    > Row, row, row your tub, into the voice chat stream!
    """,
)

HAPPY_SONG = _song(
    "happy",
    "If You're Capy and You Know It",
    "If You're Happy and You Know It parody",
    "If You're Happy and You Know It",
    ("clap", "knowit", "capyhappy", "boopnose"),
    "F Major",
    120.0,
    40.0,
    "march",
    "👏",
    "Boop, boop! Splash, splash! Hop in VC and clap along!",
    """
    chords: F*4 F*4 C7*4 C7*4 F*4 Bb*4 F*4 C7*4 F8*8
    @4 If you're capy and you know it, boop your nose!
    notes: If:60/.5 you're:60/.5 capy:65/.5,65/.5 and:65/.5 you:65/.5 know:65/.5
      it:65/.5 boop:64/.5 your:65/.5 nose:67/1.5
    @12 If you're capy and you know it, splash the pond!
    notes: If:60/.5 you're:60/.5 capy:67/.5,67/.5 and:67/.5 you:67/.5 know:67/.5
      it:67/.5 splash:65/.5 the:67/.5 pond:69/1.5
    @20 If you're capy and you know it, then your orange will show it,
    notes: If:69/.5 you're:69/.5 capy:70/.5,70/.5 and:70/.5 you:70/.5 know:62/.5
      it:62/.5 then:70/.5 your:70/.5 orange:69/.5,67/.5 will:65/.5 show:69/.5
      it:65/1
    @30 Hop in voice chat and shout Capyslop!
    notes: Hop:67/.5 in:67/.5 voice:67/.5 chat:67/.5 and:65/.5 shout:64/.5
      Capyslop:67/.5,65/1,65/1.5
    > If you're capy and you know it, boop your nose! Boop, boop!
    > If you're capy and you know it, splash the pond! Splash, splash!
    > If you're capy and you know it, balance an orange on your head — and shout
      CAPYSLOP!
    > If you're capy and you know it, do all three: boop, splash, CAPYSLOP!
    """,
)

BINGO_SONG = _song(
    "bingo",
    "C-A-P-Y-O",
    "BINGO parody",
    "B-I-N-G-O (Traditional)",
    ("capyo", "b-i-n-g-o", "spell", "clapsong"),
    "D Major",
    124.0,
    40.0,
    "march",
    "🥁",
    "Clap along to C-A-P-Y-O — hop in VC!",
    """
    chords: D*4 D*4 Gl*4 D*4 Gl*4 A7*4 D*4 Gl*4 A7*4 D8*4
    @4 There was a pond that had a pig, and Capy was his name-o!
    notes: There:57/.5 was:62/.5 a:62/.5 pond:62/.5 that:57/.5 had:59/.5 a:59/.5
      pig:57/1 and:62/.5 Capy:66/.5,66/.5 was:64/.5 his:64/.5 name-o:62/.75,62/1.25
    @14 C-A-P-Y-O!
    notes: C:66/1 A:66/1 P:67/.5 Y:67/.5 O:67/1.5
    @20 C-A-P-Y-O!
    notes: C:64/1 A:64/1 P:66/.5 Y:66/.5 O:66/1.5
    @28 And Capyslop was his name-o!
    notes: And:64/.5 Capyslop:66/.5,67/.5,69/.5 was:67/.5 his:66/.5 name-o:64/1,62/2
    > There was a pond that had a pig, and Capy was his name-o!
    > C-A-P-Y-O! C-A-P-Y-O! C-A-P-Y-O! And Capy was his name-o!
    > (Clap)-A-P-Y-O! (Clap-clap)-P-Y-O! (Clap-clap-clap)-Y-O!
    > And Capyslop was his name-o!
    """,
)

SCOOBY_SONG = _song(
    "scooby",
    "Capyslop, Where Are You?",
    "Scooby-Doo Theme parody",
    "Scooby-Doo, Where Are You!",
    ("scoob", "scoobydoo", "mystery", "capysnack"),
    "G Major",
    142.0,
    44.0,
    "pop",
    "🐕",
    "Would you hop in VC for a Capy Snack? Zoinks!",
    """
    chords: G*4 G*4 Ch*4 Dh*4 G*4 Ch*4 Em*4 Dh*4 Ch*4 G8*8
    @4 Capyslop, where are you?
    notes: Capyslop:67/.5,69/.5,71/1 where:74/.75 are:71/.75 you:67/1.5
    @11 We got some soaking to do now!
    notes: We:64/.5 got:67/.5 some:69/.5 soaking:71/.5,69/.5 to:67/.5 do:66/.75
      now:67/1.25
    @19 Come on Capyslop, I see you,
    notes: Come:67/.5 on:69/.5 Capyslop:71/.5,72/.5,71/.5 I:69/.5 see:67/.75
      you:64/1.25
    @28 You'll get a melon capy snack!
    notes: You'll:67/.5 get:69/.5 a:71/.5 melon:74/.5,71/.5 capy:69/.5,67/.5
      snack:67/2
    > Capyslop, where are you? We got some soaking to do now!
    > Come on Capyslop, I see you, pretending you got a shiver — but you're not
      fooling me 'cause I can see that orange on your nose!
    > Grandpa, Pip, Mabel, Pebble, Karen are right behind you!
    > If you hop right in voice chat, you'll get a melon Capy Snack!
    """,
)

TEENTITANS_SONG = _song(
    "teentitans",
    "When There's Slop",
    "Teen Titans Theme parody",
    "Teen Titans Theme Song",
    ("titans", "teen", "teentitan", "whotocall"),
    "D Major",
    152.0,
    44.0,
    "pop",
    "💥",
    "One, two, three, four — Capyslop, GO into VC!",
    """
    chords: D*4 D*4 Bm*4 Gl*4 A7*4 D*4 Bm*4 Gl*4 A7*4 D8*8
    @4 When there's slop, you know who to call — CAPYSLOP!
    notes: When:62/.5 there's:64/.5 slop:66/.5 you:67/.5 know:69/.5 who:69/.5
      to:71/.5 call:74/1.5
    @12 From their pond they can see it all — CAPYSLOP!
    notes: From:67/.5 their:69/.5 pond:71/.5 they:69/.5 can:67/.5 see:66/.5 it:64/.5
      all:69/1.5
    @22 You can rest knowing they got your back!
    notes: You:66/.5 can:67/.5 rest:69/.5 knowing:71/.5,69/.5 they:67/.5 got:66/.5
      your:64/.5 back:62/1.5
    @32 CAPYSLOP! LET'S GO!
    notes: Capyslop:69/.5,71/.5,74/1 let's:71/.5 go:62/2
    > When there's slop you know who to call — CAPYSLOP!
    > From their pond they can see it all — CAPYSLOP!
    > When there's boredom on the attack, you can rest knowing they got your back!
    > One, two, three, four — CAPYSLOP! GO!
    """,
)

ARTHUR_SONG = _song(
    "arthur",
    "What a Wonderful Kind of Pond",
    "Arthur Theme parody",
    "Arthur — Believe in Yourself",
    ("hey", "wonderful", "believe", "arthur-theme"),
    "C Major",
    114.0,
    40.0,
    "sway",
    "👓",
    "And I say HEY — what a wonderful kind of VC!",
    """
    chords: C*4 C*4 F*4 Ginv*4 C*4 F*4 C*4 Ginv*4 C8*8
    @4 And I say HEY! What a wonderful kind of pond!
    notes: And:60/.5 I:64/.5 say:67/.5 hey:72/1.5 what:69/.5 a:67/.5
      wonderful:69/.5,67/.5,64/.5 pond:65/1.5
    @13 Where we can learn to soak and play,
    notes: Where:62/.5 we:64/.5 can:65/.5 learn:67/.5 to:64/.5 soak:67/.75 and:65/.5
      play:64/1.25
    @21 And get along with Capyslop!
    notes: And:60/.5 get:64/.5 along:67/.5,69/.5 with:67/.5
      Capyslop:65/.5,64/.5,62/1.5
    @29 Listen to the rhythm of the pond!
    notes: Listen:64/.5,65/.5 to:67/.5 the:69/.5 rhythm:67/.5,64/.5 of:62/.5
      the:64/.5 pond:60/2
    > Every day when you're walking down the stream, every capy that you meet has an
      orange gleam!
    > And I say HEY! What a wonderful kind of pond — where we can learn to soak and
      play and get along with each other!
    > You gotta listen to your Grandpa, listen to the splash, listen to the rhythm
      of the warm hot spring!
    > What a wonderful kind of pond — Capyslop!
    """,
)

BILLNYE_SONG = _song(
    "billnye",
    "Pip the Science Pig",
    "Bill Nye the Science Guy Theme parody",
    "Bill Nye the Science Guy Theme",
    ("science", "nye", "pipscience", "bill-nye"),
    "F Major",
    134.0,
    40.0,
    "pop",
    "🧪",
    "Warm water rules — run experiments in VC with Pip!",
    """
    chords: F*4 F*4 Bb*4 C7*4 F*4 Bb*4 C7*4 F*4 F8*8
    @4 Pip the Science Pig! Pip the Science Pig!
    notes: Pip:65/.5 the:65/.5 Science:69/.5,67/.5 Pig:65/1.5 Pip:65/.5 the:65/.5
      Science:69/.5,67/.5 Pig:65/1.5
    @13 PIP! PIP! PIP! PIP! PIP! PIP!
    notes: Pip:65/.75 Pip:67/.75 Pip:69/.75 Pip:70/.75 Pip:69/.75 Pip:65/1.25
    @21 Warm water rules — Capyslop!
    notes: Warm:65/.75 water:67/.5,69/.5 rules:70/1.5 Capyslop:69/.5,67/.5,65/1.5
    @30 Pip the Science Pig!
    notes: Pip:65/.5 the:65/.5 Science:69/.5,67/.5 Pig:65/2
    > Pip the Science Pig! Pip the Science Pig! PIP! PIP! PIP! PIP! PIP! PIP!
    > Warm water rules! Buoyancy is a property of oranges!
    > Brass goggles on, soggy notebook out — Capyslop science is what it's about!
    > PIP! PIP! PIP! PIP! Pip the Science Pig!
    """,
)

HAKUNA_SONG = _song(
    "hakuna",
    "Hakuna Capybara",
    "Hakuna Matata parody",
    "The Lion King — Hakuna Matata",
    ("matata", "lionking", "noworries", "capybara"),
    "F Major",
    126.0,
    42.0,
    "pop",
    "🦁",
    "No worries for the rest of your days — soak in VC!",
    """
    chords: F*4 F*4 Bb*4 C7*4 F*4 Bb*4 F*4 C7*4 F8*10
    @4 Hakuna Capybara!
    notes: Hakuna:60/.5,65/.5,69/.5 Capybara:67/.5,65/.5,67/.5,69/1.5
    @10 What a wonderful phrase!
    notes: What:65/.5 a:67/.5 wonderful:69/.5,70/.5,69/.5 phrase:67/1.5
    @18 It means no worries for the rest of your days!
    notes: It:65/.5 means:67/.5 no:69/.5 worries:70/.75,69/.75 for:67/.5 the:65/.5
      rest:67/.5 of:69/.5 your:67/.5 days:65/1.5
    @28 It's our Capyslop philosophy — Hakuna Capybara!
    notes: It's:60/.5 our:62/.5 Capyslop:65/.5,67/.5,69/.5
      philosophy:70/.5,69/.5,67/.5,65/2
    > Hakuna Capybara! Best soak of your days! Hakuna Capybara! Warm hot-spring
      craze!
    > Drop all your stress in the bubbly warm stream — just float with an orange and
      live the pond dream!
    > Grandpa naps, Pebble peeps, melons floating in the stream!
    > Hakuna Capybara! Capyslop!
    """,
)

ADVENTURETIME_SONG = _song(
    "adventuretime",
    "Capyslop Time",
    "Adventure Time Theme parody",
    "Adventure Time Theme Song",
    ("adventure", "capytime", "grabfriends", "advtime"),
    "G Major",
    126.0,
    38.0,
    "pop",
    "⚔️",
    "Come on grab your friends — it's Capyslop Time in VC!",
    """
    chords: G*4 G*4 Dh*4 Ch*4 Dh*4 G*4 Ch*4 Dh*4 G8*6
    @4 Capyslop Time, come on grab your friends!
    notes: Capyslop:67/.5,69/.5,71/.5 Time:74/1 come:71/.5 on:69/.5 grab:67/.5
      your:69/.5 friends:66/1.5
    @12 We'll soak to very cozy ponds!
    notes: We'll:64/.5 soak:67/.5 to:69/.5 very:71/.5,69/.5 cozy:67/.5,64/.5
      ponds:66/1.5
    @20 With Pebble the Baby and Grandpa the Elder,
    notes: With:67/.5 Pebble:69/.5,71/.5 the:69/.5 Baby:67/.5,64/.5 and:67/.5
      Grandpa:69/.5,71/.5 the:69/.5 Elder:67/.5,66/1
    @28 The fun will never end — it's Capyslop Time!
    notes: The:64/.5 fun:67/.5 will:69/.5 never:71/.5,69/.5 end:66/1
      Capyslop:67/.5,69/.5,71/.5 Time:67/1.5
    > Capyslop Time, come on grab your friends — we'll soak to very cozy ponds!
    > With Pebble the Baby and Grandpa the Elder, the fun will never end, it's
      Capyslop Time!
    > Pip builds a raft, Mabel brings the stones, Karen checks the stream!
    > Grab an orange, hop in voice — it's Capyslop Time!
    """,
)

UNDERTHESEA_SONG = _song(
    "underthesea",
    "Under the Pond",
    "Under the Sea parody",
    "The Little Mermaid — Under the Sea",
    ("sea", "mermaid", "calypso", "under-the-sea"),
    "C Major",
    138.0,
    44.0,
    "pop",
    "🦀",
    "Darling it's better down where it's warmer — calypso in VC!",
    """
    chords: C*4 C*4 Ginv*4 F*4 C*4 F*4 C*4 Ginv*4 F*4 C8*8
    @4 Under the pond! Under the pond!
    notes: Under:67/.5,64/.5 the:60/.5 pond:64/1.5 under:67/.5,65/.5 the:62/.5
      pond:67/1.5
    @12 Darling it's better down where it's warmer!
    notes: Darling:69/.5,67/.5 it's:65/.5 better:64/.5,65/.5 down:67/.5 where:64/.5
      it's:62/.5 warmer:64/.5,60/1.5
    @20 While we're devoting full time to floating,
    notes: While:65/.5 we're:67/.5 devoting:69/.5,67/.5,65/.5 full:64/.5 time:67/.75
      to:64/.5 floating:62/.75,67/1
    @30 Under the pond with Capyslop!
    notes: Under:67/.5,65/.5 the:64/.5 pond:62/1 with:64/.5
      Capyslop:67/.5,69/.5,72/2
    > Under the pond! Under the pond! Darling it's better down where it's warmer,
      take it from me!
    > Up on the dry land they work all day, out in the sun they type away — while
      we're devoting full time to floating under the pond!
    > The melons play flute, the oranges groove, even Grandpa's whiskers start to
      move!
    > Under the pond with Capyslop!
    """,
)

HOKEYPOKEY_SONG = _song(
    "hokeypokey",
    "The Capy Pokey",
    "The Hokey Pokey parody",
    "The Hokey Pokey",
    ("pokey", "hokey", "capypokey", "shakeit"),
    "G Major",
    122.0,
    40.0,
    "march",
    "💃",
    "Do the Capy Pokey and splash it all about in VC!",
    """
    chords: G*4 G*8 D7*8 G*8 Ch*4 D7*4 G8*4
    @4 You put your right paw in, you take your right paw out,
    notes: You:62/.5 put:67/.5 your:67/.5 right:67/.5 paw:67/.5 in:69/1 you:62/.5
      take:67/.5 your:67/.5 right:67/.5 paw:67/.5 out:66/1
    @12 You put your right paw in and you splash it all about!
    notes: You:62/.5 put:66/.5 your:66/.5 right:66/.5 paw:66/.5 in:69/.75 and:66/.5
      splash:69/.5 it:66/.5 all:67/.5 about:69/.5,67/1.25
    @20 You do the Capy Pokey and you boop around!
    notes: You:62/.5 do:67/.5 the:67/.5 Capy:67/.5,69/.5 Pokey:71/.5,69/.5 and:67/.5
      you:64/.5 boop:67/.5 around:69/.5,67/1.5
    @28 That's what Capyslop is all about!
    notes: That's:64/.5 what:67/.5 Capyslop:69/.5,71/.5,69/.5 is:66/.5 all:69/.5
      about:67/.5,67/2
    > You put your right paw in, you take your right paw out — you put your right
      paw in and you splash it all about!
    > You do the Capy Pokey and you boop your nose around — that's what it's all
      about!
    > You put your orange in! You put your whole capy self in!
    > Oh, do the Capy Pokey — hop in voice chat, that's what it's all about!
    """,
)

HEADSHOULDERS_SONG = _song(
    "headshoulders",
    "Orange, Whiskers, Paws and Toes",
    "Head, Shoulders, Knees and Toes parody",
    "Head, Shoulders, Knees and Toes",
    ("knees", "toes", "shoulders", "whiskers"),
    "C Major",
    124.0,
    38.0,
    "march",
    "🍊",
    "Speed it up — orange, whiskers, paws and toes in VC!",
    """
    chords: C*4 C*4 G7*4 C*4 G7*4 F*4 C*4 G7*4 C8*6
    @4 Orange, whiskers, paws and toes, paws and toes!
    notes: Orange:67/.5,67/.5 whiskers:69/.5,67/.5 paws:64/.75 and:62/.25
      toes:60/1.5 paws:64/.75 and:62/.25 toes:60/1.5
    @12 Orange, whiskers, paws and toes, paws and toes!
    notes: Orange:67/.5,67/.5 whiskers:69/.5,67/.5 paws:64/.75 and:62/.25
      toes:60/1.5 paws:64/.75 and:62/.25 toes:60/1.5
    @20 And round little ears and a boopable nose!
    notes: And:65/.5 round:65/.5 ears:69/1 and:67/.5 a:65/.5 boop:64/.5
      able:62/.5,64/.5 nose:67/1.5
    @28 Capyslop — orange, whiskers, paws and toes!
    notes: Capyslop:67/.5,69/.5,67/.5 whiskers:65/.5,64/.5 paws:62/.75 and:64/.25
      toes:60/2
    > Orange, whiskers, paws and toes, paws and toes!
    > Round little ears and a boopable nose — orange, whiskers, paws and toes!
    > Faster now! Grandpa, Pip, Mabel, Pebble, Karen go!
    > Super fast! Orange, whiskers, paws and toes — Capyslop!
    """,
)

SPIDER_SONG = _song(
    "spider",
    "Itsy Bitsy Pebble",
    "The Itsy Bitsy Spider parody",
    "The Itsy Bitsy Spider",
    ("itsy", "bitsy", "itsybitsy", "spout"),
    "G Major",
    110.0,
    38.0,
    "sway",
    "🕷️",
    "Eep, eep! Wobble up the spout with Pebble in VC!",
    """
    chords: G*4 G*6 D7*2 G*4 D7*4 G*4 Ch*4 D7*4 G8*6
    @4 The itsy bitsy Pebble wobbled up the warm pond spout!
    notes: The:62/.5 itsy:67/.5,67/.5 bitsy:67/.5,69/.5 Pebble:71/.75,71/.75
      wobbled:71/.5,69/.5 up:67/.5 the:69/.5 spout:71/.75 now:67/.75
    @12 Down came the bubbles and splashed little Pebble out!
    notes: Down:71/.75 came:72/.5 the:74/.75 bubbles:74/.75,72/.5 and:71/.5
      splashed:72/.5 him:74/.75 out:71/1.5
    @20 Out came the orange and warmed up all the stream,
    notes: Out:67/.75 came:67/.5 the:69/.5 orange:71/.75,71/.5 and:69/.5
      warmed:67/.75 the:69/.5 stream:67/1.5
    @28 And Pebble and Capyslop splashed in the pond again!
    notes: And:62/.5 Pebble:67/.5,67/.5 and:69/.5 Capyslop:71/.5,69/.5,67/.5
      splashed:69/.5 again:66/.5,67/2
    > The itsy bitsy Pebble wobbled up the warm pond spout — eep, eep!
    > Down came the bubbles and splashed little Pebble out!
    > Out came the orange and warmed up all the rain, and the itsy bitsy Pebble
      wobbled up the spout again!
    > With Grandpa, Mabel, Pip, Karen, and Capyslop — splash again!
    """,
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


_SUBSTRING_HINTS: tuple[tuple[ParodySong, tuple[str, ...]], ...] = (
    (CLUBHOUSE_SONG, ("club", "mickey")),
    (ILOVEYOU_SONG, ("loveyou", "ily")),
    (BARNEY_THEME_SONG, ("barney", "dino")),
    (SPONGEBOB_SONG, ("sponge", "squarepants", "pondpants")),
    (BABYSHARK_SONG, ("shark", "doodoo")),
    (WHEELS_SONG, ("wheel", "bus")),
    (BOB_SONG, ("builder", "canwefix")),
    (OLDMACDONALD_SONG, ("macdonald", "mcdonald", "eieio")),
    (PHINEAS_SONG, ("phineas", "ferb", "104")),
    (POKEMON_SONG, ("poke", "pikachu", "boopem")),
    (DORA_SONG, ("dora", "explor", "swiper")),
    (LETITGO_SONG, ("frozen", "elsa", "letit")),
    (TWINKLE_SONG, ("twinkle", "lullaby", "star")),
    (PAWPATROL_SONG, ("paw", "patrol")),
    (THOMAS_SONG, ("thomas", "train", "engine")),
    (BLUEY_SONG, ("bluey", "heeler", "freeze")),
    (PEPPA_SONG, ("peppa", "puddle")),
    (ROWBOAT_SONG, ("row", "boat")),
    (HAPPY_SONG, ("happy", "knowit")),
    (BINGO_SONG, ("bingo", "capyo")),
    (SCOOBY_SONG, ("scoob", "mystery")),
    (TEENTITANS_SONG, ("titan",)),
    (ARTHUR_SONG, ("arthur", "wonderful")),
    (BILLNYE_SONG, ("billnye", "science")),
    (HAKUNA_SONG, ("hakuna", "matata", "lion")),
    (ADVENTURETIME_SONG, ("adventure", "capytime")),
    (UNDERTHESEA_SONG, ("underthe", "mermaid", "calypso")),
    (HOKEYPOKEY_SONG, ("hokey", "pokey")),
    (HEADSHOULDERS_SONG, ("shoulder", "knees", "whiskers")),
    (SPIDER_SONG, ("spider", "itsy", "bitsy")),
)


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
    for song, needles in _SUBSTRING_HINTS:
        if any(n in compact for n in needles) or (
            song is BOB_SONG and compact.startswith("bob")
        ):
            return song
    return None


@dataclass(frozen=True, slots=True)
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


def _synth_harmonic(
    kind: str,
    midi: int,
    seconds: float,
    rate: int,
    amp: float,
    *,
    att_sec: float,
    att_div: int,
    rel_sec: float,
    decay_k: float,
    c2: float,
    d2: float = 0.0,
    c3: float = 0.0,
    d3: float = 0.0,
) -> list[float]:
    n = max(1, round(seconds * rate))
    freq = autotune.midi_to_hz(midi)
    native = fast.synth_note(kind, _SINE_LUT_F32, n, rate, freq, seconds, amp)
    if native is not None:
        return native
    step1 = freq * _LUT_SIZE / rate
    step2, step3 = step1 * 2.0, step1 * 3.0
    att = max(1, min(n // att_div, round(rate * att_sec)))
    rel = max(1, min(n // 3, round(rate * rel_sec)))
    lut, mask = _SINE_LUT, _LUT_MASK
    out = [0.0] * n
    p1 = p2 = p3 = 0.0
    for i in range(n):
        t = i / rate
        env = math.exp(-decay_k * t)
        if i < att:
            env *= i / att
        elif i >= n - rel:
            env *= (n - i) / rel
        s = lut[int(p1) & mask] + c2 * lut[int(p2) & mask] * (
            math.exp(-d2 * t) if d2 else 1.0
        )
        if c3:
            s += c3 * lut[int(p3) & mask] * math.exp(-d3 * t)
        out[i] = s * amp * env
        p1 += step1
        p2 += step2
        p3 += step3
    return out


def _synth_epiano_note(midi: int, seconds: float, rate: int, amp: float) -> list[float]:
    """Warm electric-piano / Rhodes-like harmonic tone with smooth ADSR."""
    return _synth_harmonic(
        "epiano",
        midi,
        seconds,
        rate,
        amp,
        att_sec=0.012,
        att_div=8,
        rel_sec=0.08,
        decay_k=2.4 / max(0.25, seconds),
        c2=0.34,
        d2=5.0,
        c3=0.12,
        d3=9.0,
    )


def _synth_bass_note(midi: int, seconds: float, rate: int, amp: float) -> list[float]:
    """Warm punchy upright/electric bass note."""
    return _synth_harmonic(
        "bass",
        midi,
        seconds,
        rate,
        amp,
        att_sec=0.008,
        att_div=8,
        rel_sec=0.045,
        decay_k=2.8,
        c2=0.28,
        d2=6.0,
    )


def _synth_bell_guide(midi: int, seconds: float, rate: int, amp: float) -> list[float]:
    """Soft bell/marimba melody guide that supports the vocal on key."""
    return _synth_harmonic(
        "bell",
        midi,
        seconds,
        rate,
        amp,
        att_sec=0.006,
        att_div=10,
        rel_sec=0.05,
        decay_k=4.2,
        c2=0.18,
    )


_PERC_CACHE: dict[tuple[str, int, float, int], list[float]] = {}
_PERC_F32_CACHE: dict[tuple[str, int, float, int], array[float]] = {}


def _perc_f32(key: tuple[str, int, float, int], raw: list[float]) -> array[float]:
    cached = _PERC_F32_CACHE.get(key)
    if cached is not None:
        return cached
    arr = array("f", raw)
    _PERC_F32_CACHE[key] = arr
    return arr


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
    pending_kinds: array[int] = array("i")
    pending_ns: array[int] = array("i")
    pending_freqs: array[float] = array("d")
    pending_secs: array[float] = array("d")
    pending_amps: array[float] = array("d")
    pending_ptrs: array[int] = array("Q")
    ev_ptrs: array[int] = array("Q")
    ev_lens: array[int] = array("i")
    ev_offs: array[int] = array("i")
    ev_gls: array[float] = array("f")
    ev_grs: array[float] = array("f")
    pan_cache: dict[float, tuple[float, float]] = {}
    ptr_cache: dict[int, tuple[int, int]] = {}
    ev_ptrs_append = ev_ptrs.append
    ev_lens_append = ev_lens.append
    ev_offs_append = ev_offs.append
    ev_gls_append = ev_gls.append
    ev_grs_append = ev_grs.append

    def queue_mix(buf: Sequence[float], offset: int, pan: float = 0.0) -> None:
        if offset >= total_samples or not buf:
            return
        if use_fast_arr:
            bid = id(buf)
            meta = ptr_cache.get(bid)
            if meta is None:
                if isinstance(buf, array) and buf.typecode == "f":
                    meta = (buf.buffer_info()[0], len(buf))
                    ptr_cache[bid] = meta
                else:
                    _mix_into(left, right, buf, offset, pan=pan)
                    return
            gains = pan_cache.get(pan)
            if gains is None:
                theta = (max(-1.0, min(1.0, pan)) + 1.0) * (math.pi * 0.25)
                gains = (math.cos(theta), math.sin(theta))
                pan_cache[pan] = gains
            ev_ptrs_append(meta[0])
            ev_lens_append(meta[1])
            ev_offs_append(offset)
            ev_gls_append(gains[0])
            ev_grs_append(gains[1])
            return
        _mix_into(left, right, buf, offset, pan=pan)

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
            arr_note = array("f", [0.0]) * n_samp
            kid = 0 if kind == "epiano" else (1 if kind == "bass" else 2)
            pending_kinds.append(kid)
            pending_ns.append(n_samp)
            pending_freqs.append(autotune.midi_to_hz(midi))
            pending_secs.append(dur_ms / 1000.0)
            pending_amps.append(amp)
            pending_ptrs.append(arr_note.buffer_info()[0])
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
                queue_mix(buf, off, pan=pan)
            # Alternating root / fifth bass
            bass_m = bar.bass_alt_midi if toggle else bar.bass_midi
            bass_buf = get_note("bass", bass_m, seg_beats * spb * 0.92, 0.24)
            queue_mix(bass_buf, off, pan=0.0)
            b += seg_beats
            toggle = not toggle

    # 2. Groove percussion
    k_amp = 0.28 if song.groove == "pop" else 0.20
    s_amp = 0.18 if song.groove != "sway" else 0.08
    h_amp = 0.075 if song.groove != "sway" else 0.045
    kick_raw = _synth_kick(rate, k_amp)
    snare_raw = _synth_snare(rate, s_amp)
    hat_raw = _synth_hat(rate, h_amp)
    kick: list[float] | array[float] = (
        _perc_f32(("kick", rate, k_amp, 0), kick_raw) if use_fast_arr else kick_raw
    )
    snare: list[float] | array[float] = (
        _perc_f32(("snare", rate, s_amp, 17), snare_raw) if use_fast_arr else snare_raw
    )
    hat: list[float] | array[float] = (
        _perc_f32(("hat", rate, h_amp, 29), hat_raw) if use_fast_arr else hat_raw
    )
    total_whole_beats = int(song.total_beats)
    for b_idx in range(total_whole_beats):
        # Leave the final sustain tail clean after last phrase ends
        if b_idx >= total_whole_beats - 2:
            break
        off = round(b_idx * spb * rate)
        in_bar = b_idx % 4
        if song.groove == "pop":
            if in_bar in (0, 2):
                queue_mix(kick, off, pan=0.0)
            else:
                queue_mix(snare, off, pan=0.08)
            queue_mix(hat, off, pan=-0.22)
            queue_mix(hat, round((b_idx + 0.5) * spb * rate), pan=-0.22)
        elif song.groove == "march":
            if in_bar in (0, 2):
                queue_mix(kick, off, pan=0.0)
            if in_bar in (1, 3):
                queue_mix(snare, off, pan=0.10)
            queue_mix(hat, round((b_idx + 0.5) * spb * rate), pan=-0.18)
        else:  # sway
            if in_bar == 0:
                queue_mix(kick, off, pan=0.0)
            elif in_bar == 2:
                queue_mix(snare, off, pan=0.12)
            queue_mix(hat, off, pan=0.20)

    # 3. Gentle melody guide bell/pluck (keeps melody unmistakable and 100% on key)
    for phrase in song.phrases:
        cursor = phrase.start_beat
        for word in phrase.words:
            for note in word.notes:
                if note.midi > 0:
                    off = round(cursor * spb * rate)
                    bell = get_note("bell", note.midi, note.beats * spb * 0.92, 0.14)
                    queue_mix(bell, off, pan=0.18)
                cursor += note.beats

    if use_fast_arr and pending_kinds:
        fast.synth_notes_batch(
            _SINE_LUT_F32,
            pending_kinds,
            pending_ns,
            rate,
            pending_freqs,
            pending_secs,
            pending_amps,
            pending_ptrs,
        )

    if (
        use_fast_arr
        and ev_ptrs
        and isinstance(left, array)
        and isinstance(right, array)
    ):
        fast.mix_into_stereo_batch(
            left, right, ev_ptrs, ev_lens, ev_offs, ev_gls, ev_grs
        )

    # Smooth 200 ms tail fade out
    fade_n = min(total_samples // 6, round(rate * 0.20))
    if fade_n > 1 and (
        not use_fast_arr
        or not isinstance(left, array)
        or not isinstance(right, array)
        or not fast.stereo_cosine_fade_tail(left, right, fade_n)
    ):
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
    n = len(pcm48)
    sr = kokoro_audio.VOICE_RATE
    sw = kokoro_audio.PCM_BYTES
    ch = 2
    hdr = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + n,
        b"WAVE",
        b"fmt ",
        16,
        1,
        ch,
        sr,
        sr * ch * sw,
        ch * sw,
        sw * 8,
        b"data",
        n,
    )
    return hdr + pcm48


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
        if rate * 2 == kokoro_audio.VOICE_RATE:
            bq1, bq2 = kokoro_audio._k_weight_biquads(rate)
            fused_all = fast.parody_pocket_and_master_2x(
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
                rate=rate,
                target_lufs=PARODY_TARGET_LUFS,
                dual_mono_offset=kokoro_audio.DUAL_MONO_LUFS_OFFSET,
                bq1=bq1,
                bq2=bq2,
                ceiling=kokoro_audio.LIMITER_CEILING,
                hb_taps_f32=kokoro_audio._HB_TAPS_F32,
            )
            if fused_all is not None:
                rc, pcm_bytes = fused_all
                if rc == 1:
                    zeros = b"\x00" * kokoro_audio.VOICE_FRAME_BYTES
                    return zeros, _stereo_pcm48_to_wav(zeros), has_vocals
                rem = len(pcm_bytes) % kokoro_audio.VOICE_FRAME_BYTES
                if rem:
                    pcm_bytes += b"\x00" * (kokoro_audio.VOICE_FRAME_BYTES - rem)
                return pcm_bytes, _stereo_pcm48_to_wav(pcm_bytes), has_vocals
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


@dataclass(frozen=True, slots=True)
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
