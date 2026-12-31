"""On-key Capy parody song scores, accompaniment synthesizer, and vocal renderer."""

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
from typing import Literal

from friendbot import autotune, fast, kokoro_audio, voice_filters
from friendbot.kokoro import process_audio, resolve_voice_and_lang
from friendbot.parody_catalog import (
    _CHORDS,
    _MAJOR_SCALES,
    BABYSHARK_SONG,
    BARNEY_THEME_SONG,
    BOB_SONG,
    CLUBHOUSE_SONG,
    DORA_SONG,
    ILOVEYOU_SONG,
    LETITGO_SONG,
    OLDMACDONALD_SONG,
    PHINEAS_SONG,
    POKEMON_SONG,
    SPONGEBOB_SONG,
    WHEELS_SONG,
    ChordBar,
    GrooveKind,
    NoteEvent,
    ParodyPhrase,
    ParodySong,
    WordSlot,
    _parse_score,
    _song,
)
from friendbot.parody_synth import (
    _BACKING_CACHE,
    _LUT_MASK,
    _LUT_SIZE,
    _PERC_CACHE,
    _PERC_F32_CACHE,
    _SINE_LUT,
    _SINE_LUT_F32,
    CONTOUR_HOP_SEC,
    PARODY_BACKING_GAIN,
    PARODY_BACKING_POCKET_GAIN,
    PARODY_INSTRUMENTAL_ONLY_GAIN,
    PARODY_TARGET_LUFS,
    PARODY_VOCAL_GAIN,
    SYNTH_RATE,
    VOCAL_GLIDE_MS,
    VOCAL_REVERB,
    _add_resamp_phrase,
    _mix_into,
    _normalize_and_pack_stereo,
    _pad_and_wrap_pcm48,
    _perc_f32,
    _resample_linear,
    _stereo_pcm48_to_wav,
    _synth_bass_note,
    _synth_bell_guide,
    _synth_epiano_note,
    _synth_harmonic,
    _synth_hat,
    _synth_kick,
    _synth_snare,
    _wav_to_mono_floats,
    render_backing_stereo,
)
from friendbot.personas import Voice
from friendbot.speech import Clip
from friendbot.voice_filters import ParsedVoiceFlags, parse_voice_flags

log = logging.getLogger(__name__)

PARODY_CACHE_MAX = 16
DEFAULT_PARODY_AUDIO_DIR = "~/.local/share/discord-bot/parodies"
STUDIO_DECODE_TIMEOUT = 25.0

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


def _mix_parody_fast(
    song: ParodySong,
    phrase_wavs: Sequence[bytes | None],
    back_l: array[float],
    back_r: array[float],
    rate: int,
) -> tuple[bytes, bytes, bool] | None:
    total_samples = len(back_l)
    spb = song.sec_per_beat
    vocal_bus_arr = array("f", [0.0]) * total_samples
    vocal_env_arr = array("f", [0.0]) * total_samples
    has_vocals = False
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
        elif _add_resamp_phrase(
            vocal_bus_arr, vocal_env_arr, tuned_wav, v_rate, rate, off
        ):
            has_vocals = True

    attack = 1.0 - math.exp(-1.0 / max(1.0, rate * 0.012))
    release = 1.0 - math.exp(-1.0 / max(1.0, rate * 0.065))
    vb = vocal_bus_arr if has_vocals else None
    ve = vocal_env_arr if has_vocals else None
    if rate * 2 == kokoro_audio.VOICE_RATE:
        bq1, bq2 = kokoro_audio._k_weight_biquads(rate)
        fused_all = fast.parody_pocket_and_master_2x(
            back_l,
            back_r,
            vb,
            ve,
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
            pcm48, wav48 = _pad_and_wrap_pcm48(pcm_bytes, is_silent=rc == 1)
            return pcm48, wav48, has_vocals
    mixed = fast.parody_mix_vocal_pocket(
        back_l,
        back_r,
        vb,
        ve,
        has_vocals=has_vocals,
        attack=attack,
        release=release,
        bg_hi=PARODY_BACKING_GAIN,
        bg_lo=PARODY_BACKING_POCKET_GAIN,
        vg=PARODY_VOCAL_GAIN,
        inst_gain=PARODY_INSTRUMENTAL_ONLY_GAIN,
    )
    if mixed is None:
        return None
    pcm48, wav48 = _normalize_and_pack_stereo(mixed[0], mixed[1], rate=rate)
    return pcm48, wav48, has_vocals


def mix_parody_tracks(
    song: ParodySong,
    phrase_wavs: Sequence[bytes | None],
    *,
    rate: int = SYNTH_RATE,
) -> tuple[bytes, bytes, bool]:
    """Mix pitch-locked phrase vocals over the song's stereo backing track."""
    back_l, back_r = render_backing_stereo(song, rate=rate)
    if (
        fast.is_available()
        and isinstance(back_l, array)
        and isinstance(back_r, array)
        and back_l.typecode == "f"
        and back_r.typecode == "f"
    ):
        fast_out = _mix_parody_fast(song, phrase_wavs, back_l, back_r, rate)
        if fast_out is not None:
            return fast_out

    total_samples = len(back_l)
    spb = song.sec_per_beat
    vocal_bus = [0.0] * total_samples
    vocal_env = [0.0] * total_samples
    has_vocals = False
    for phrase, spoken_wav in zip(song.phrases, phrase_wavs, strict=True):
        if not spoken_wav:
            continue
        tuned_wav = render_phrase_vocal_wav(spoken_wav, phrase, spb)
        v_rate, _ = kokoro_audio.pcm(tuned_wav)
        off = round(phrase.start_beat * spb * rate)
        if _add_resamp_phrase(vocal_bus, vocal_env, tuned_wav, v_rate, rate, off):
            has_vocals = True

    mix_l = [0.0] * total_samples
    mix_r = [0.0] * total_samples
    if has_vocals:
        attack = 1.0 - math.exp(-1.0 / max(1.0, rate * 0.012))
        release = 1.0 - math.exp(-1.0 / max(1.0, rate * 0.065))
        env = 0.0
        for i in range(total_samples):
            target = vocal_env[i]
            env += (attack if target > env else release) * (target - env)
            bg = (
                PARODY_BACKING_GAIN
                + (PARODY_BACKING_POCKET_GAIN - PARODY_BACKING_GAIN) * env
            )
            v = vocal_bus[i] * PARODY_VOCAL_GAIN
            mix_l[i] = back_l[i] * bg + v
            mix_r[i] = back_r[i] * bg + v
    else:
        g = PARODY_INSTRUMENTAL_ONLY_GAIN
        for i in range(total_samples):
            mix_l[i] = back_l[i] * g
            mix_r[i] = back_r[i] * g

    pcm48, wav48 = _normalize_and_pack_stereo(mix_l, mix_r, rate=rate)
    return pcm48, wav48, has_vocals


def measure_phrase_pitch_error_cents(
    tuned_wav: bytes,
    phrase: ParodyPhrase,
    sec_per_beat: float,
) -> float:
    """Measure median absolute pitch error in cents modulo octave against ``phrase``."""
    rate, samples = _wav_to_mono_floats(tuned_wav)
    if not samples:
        return float("inf")
    f0s, hop = autotune.estimate_f0_track(samples, rate)
    _, target_contour, _ = build_phrase_contour(phrase, sec_per_beat)
    errors: list[float] = []
    for idx, hz in enumerate(f0s):
        if hz <= 0.0:
            continue
        c_idx = int((idx * hop / rate) / CONTOUR_HOP_SEC)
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


def _cache_put(key: tuple[str, ...], value: RenderedParody) -> None:
    _RENDER_CACHE[key] = value
    while len(_RENDER_CACHE) > PARODY_CACHE_MAX:
        _RENDER_CACHE.popitem(last=False)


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


async def _try_load_studio_parody(
    song: ParodySong,
    asset: Path,
    *,
    filter_name: str,
    encoder: str,
) -> RenderedParody | None:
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
        _cache_put(studio_key, result)
        return result
    except Exception:
        log.warning(
            "Studio parody asset %s failed; falling back to synth",
            asset,
            exc_info=True,
        )
        return None


async def _synth_phrases_from_worker(
    song: ParodySong, voice: Voice, worker: object
) -> list[bytes | None]:
    req_wav = getattr(worker, "request_wav", None)
    if not callable(req_wav):
        return [None] * len(song.phrases)
    phrase_wavs: list[bytes | None] = []
    for phrase in song.phrases:
        try:
            resolved_voice, resolved_lang = resolve_voice_and_lang(
                phrase.spoken_text, voice
            )
            pending = req_wav(
                phrase.spoken_text,
                resolved_voice.name,
                max(0.75, min(1.15, resolved_voice.speed)),
                lang=resolved_lang,
            )
            if not isinstance(pending, Awaitable):
                return [None] * len(song.phrases)
            data = await pending
            if not isinstance(data, dict) or not isinstance(
                data.get("wav_base64"), str
            ):
                return [None] * len(song.phrases)
            wav = base64.b64decode(data["wav_base64"], validate=True)
            phrase_wavs.append(wav)
        except Exception:
            log.warning(
                "Parody Kokoro failed song=%s; using instrumental fallback",
                song.key,
                exc_info=True,
            )
            return [None] * len(song.phrases)
    return phrase_wavs


async def _synth_song_phrases(
    song: ParodySong,
    voice: Voice,
    *,
    worker: object | None,
    synth_phrase_wav: PhraseSynthFn | None,
) -> list[bytes | None]:
    if synth_phrase_wav is not None:
        out: list[bytes | None] = []
        for phrase in song.phrases:
            try:
                out.append(await synth_phrase_wav(phrase.spoken_text, voice))
            except Exception:
                log.warning(
                    "Parody vocal phrase synthesis failed song=%s phrase=%r",
                    song.key,
                    phrase.spoken_text,
                    exc_info=True,
                )
                out.append(None)
        return out
    if worker is not None:
        return await _synth_phrases_from_worker(song, voice, worker)
    return [None] * len(song.phrases)


async def _apply_wav_filter(
    wav48: bytes, filter_name: str, encoder: str
) -> tuple[bytes, bytes]:
    filtered_wav = await voice_filters.apply_filter_wav(wav48, filter_name, encoder)
    with wave.open(io.BytesIO(filtered_wav), "rb") as wf:
        raw_f = wf.readframes(wf.getnframes())
        ch = wf.getnchannels()
        fr = wf.getframerate()
    if ch == 2 and fr == kokoro_audio.VOICE_RATE:
        rem = len(raw_f) % kokoro_audio.VOICE_FRAME_BYTES
        pcm48 = (
            raw_f + b"\x00" * (kokoro_audio.VOICE_FRAME_BYTES - rem) if rem else raw_f
        )
        return pcm48, filtered_wav
    pcm48 = kokoro_audio.to_voice_pcm(filtered_wav)
    return pcm48, _stereo_pcm48_to_wav(pcm48)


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
        studio = await _try_load_studio_parody(
            song, asset, filter_name=filter_name, encoder=encoder
        )
        if studio is not None:
            return studio

    cache_key = ("synth", song.key, voice.name, filter_name)
    cached = _RENDER_CACHE.get(cache_key)
    if cached is not None:
        _RENDER_CACHE.move_to_end(cache_key)
        return cached

    phrase_wavs = await _synth_song_phrases(
        song, voice, worker=worker, synth_phrase_wav=synth_phrase_wav
    )
    pcm48, wav48, has_vocals = await asyncio.to_thread(
        mix_parody_tracks, song, phrase_wavs
    )
    if filter_name:
        pcm48, wav48 = await _apply_wav_filter(wav48, filter_name, encoder)

    result = RenderedParody(
        song=song,
        pcm48=pcm48,
        wav48=wav48,
        has_vocals=has_vocals,
    )
    if has_vocals or worker is None:
        _cache_put(cache_key, result)
    return result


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


__all__ = [
    "ADVENTURETIME_SONG",
    "ARTHUR_SONG",
    "BABYSHARK_SONG",
    "BARNEY_THEME_SONG",
    "BILLNYE_SONG",
    "BINGO_SONG",
    "BLUEY_SONG",
    "BOB_SONG",
    "CLUBHOUSE_SONG",
    "CONTOUR_HOP_SEC",
    "DEFAULT_PARODY_AUDIO_DIR",
    "DORA_SONG",
    "HAKUNA_SONG",
    "HAPPY_SONG",
    "HEADSHOULDERS_SONG",
    "HOKEYPOKEY_SONG",
    "ILOVEYOU_SONG",
    "LETITGO_SONG",
    "OLDMACDONALD_SONG",
    "PARODY_ALIASES",
    "PARODY_BACKING_GAIN",
    "PARODY_BACKING_POCKET_GAIN",
    "PARODY_BY_KEY",
    "PARODY_CACHE_MAX",
    "PARODY_INSTRUMENTAL_ONLY_GAIN",
    "PARODY_SONGS",
    "PARODY_TARGET_LUFS",
    "PARODY_VOCAL_GAIN",
    "PAWPATROL_SONG",
    "PEPPA_SONG",
    "PHINEAS_SONG",
    "POKEMON_SONG",
    "ROWBOAT_SONG",
    "SCOOBY_SONG",
    "SPIDER_SONG",
    "SPONGEBOB_SONG",
    "STUDIO_DECODE_TIMEOUT",
    "SYNTH_RATE",
    "TEENTITANS_SONG",
    "THOMAS_SONG",
    "TWINKLE_SONG",
    "UNDERTHESEA_SONG",
    "VOCAL_GLIDE_MS",
    "VOCAL_REVERB",
    "WHEELS_SONG",
    "_BACKING_CACHE",
    "_CHORDS",
    "_LUT_MASK",
    "_LUT_SIZE",
    "_MAJOR_SCALES",
    "_PERC_CACHE",
    "_PERC_F32_CACHE",
    "_SINE_LUT",
    "_SINE_LUT_F32",
    "ChordBar",
    "GrooveKind",
    "NoteEvent",
    "ParodyPhrase",
    "ParodySong",
    "ParsedParodyArgs",
    "PhraseSynthFn",
    "RenderedParody",
    "WordSlot",
    "_mix_into",
    "_normalize_and_pack_stereo",
    "_parse_score",
    "_perc_f32",
    "_resample_linear",
    "_song",
    "_stereo_pcm48_to_mono_wav",
    "_stereo_pcm48_to_wav",
    "_synth_bass_note",
    "_synth_bell_guide",
    "_synth_epiano_note",
    "_synth_harmonic",
    "_synth_hat",
    "_synth_kick",
    "_synth_snare",
    "_wav_to_mono_floats",
    "build_phrase_contour",
    "clear_parody_cache",
    "encode_parody_clip",
    "measure_phrase_pitch_error_cents",
    "mix_parody_tracks",
    "parody_audio_dir",
    "parody_audio_path",
    "parse_parody_input",
    "render_backing_stereo",
    "render_parody_song",
    "render_phrase_vocal_wav",
    "resolve_parody_song",
]
