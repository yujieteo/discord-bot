"""Musical score models, lead-sheet parser, harmonic palette, and songs 1-14."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

GrooveKind = Literal["pop", "sway", "march"]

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


def _compile_phrase(
    start_beat: float, display_parts: list[str], word_parts: list[str]
) -> ParodyPhrase:
    slots = tuple(
        WordSlot(
            text=text,
            notes=tuple(
                NoteEvent(int(m), float(b))
                for item in notes_s.split(",")
                for m, b in (item.split("/"),)
            ),
        )
        for tok in " ".join(word_parts).split()
        for text, notes_s in (tok.rsplit(":", 1),)
    )
    return ParodyPhrase(start_beat, slots, " ".join(display_parts))


def _compile_chords(chord_tokens: list[str]) -> tuple[ChordBar, ...]:
    bars: list[ChordBar] = []
    beat = 0.0
    for tok in chord_tokens:
        name, dur_s = tok.split("*")
        dur = float(dur_s)
        midi, bass, alt = _CHORDS[name]
        bars.append(ChordBar(beat, dur, midi, bass, alt))
        beat += dur
    return tuple(bars)


def _append_continuation(
    section: str,
    line: str,
    chord_tokens: list[str],
    cur_display: list[str],
    cur_words: list[str],
    studio_lyrics: list[str],
) -> None:
    if section == "chords":
        chord_tokens.extend(line.split())
    elif section == "display":
        cur_display.append(line)
    elif section == "notes":
        cur_words.append(line)
    elif section == "lyric" and studio_lyrics:
        studio_lyrics[-1] = f"{studio_lyrics[-1]} {line}"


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

    def flush() -> None:
        nonlocal cur_start
        if cur_start is not None:
            phrases.append(_compile_phrase(cur_start, cur_display, cur_words))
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
            flush()
            section = "display"
            beat_s, _, rest = line[1:].partition(" ")
            cur_start = float(beat_s)
            if rest:
                cur_display.append(rest.strip())
        elif line.startswith("notes:"):
            section = "notes"
            cur_words.append(line[6:].strip())
        elif line.startswith(">"):
            flush()
            section = "lyric"
            studio_lyrics.append(line[1:].strip())
        else:
            _append_continuation(
                section, line, chord_tokens, cur_display, cur_words, studio_lyrics
            )
    flush()
    return _compile_chords(chord_tokens), tuple(phrases), tuple(studio_lyrics)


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
